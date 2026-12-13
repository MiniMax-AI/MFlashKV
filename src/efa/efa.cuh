#pragma once
#include "mflashkv/efa_link.hpp"
#include <cerrno>

// GPU-side EFA SRD datapath. The layouts below are the EFA device ABI from
// rdma-core providers/efa/efa_io_defs.h (struct efa_io_tx_wqe and
// struct efa_io_cdesc_common); libefa is bypassed for posting and polling.
namespace mflashkv::efa::detail {
struct __attribute__((packed)) TxMeta {
    uint16_t req_id;
    uint8_t ctrl1; // 3:0 op_type, 7 meta_desc
    uint8_t ctrl2; // 0 phase, 2 first, 3 last, 4 comp_req
    uint16_t dest_qp_num;
    uint16_t length; // number of local buffers
    uint32_t immediate_data;
    uint16_t ah;
    uint8_t ctrl3;
    uint8_t reserved;
    uint32_t qkey;
    uint8_t reserved2[6];
    uint16_t req_id_ex[3];
};
struct __attribute__((packed)) MemDesc {
    uint32_t length, key, addr_lo, addr_hi;
};
struct __attribute__((packed, aligned(16))) TxWqe {
    TxMeta meta;
    MemDesc remote, local;
};
struct __attribute__((packed)) Cqe {
    uint16_t req_id;
    uint8_t status;
    uint8_t flags; // 0 phase
    uint16_t qp_num;
};
// struct efa_io_rx_cdesc: an unsolicited RDMA write with immediate.
struct __attribute__((packed)) RxCqe {
    Cqe common;
    uint16_t length;
    uint16_t ah;
    uint16_t src_qp_num;
    uint32_t imm;
};
static_assert(sizeof(TxMeta) == 32 && sizeof(TxWqe) == 64 && sizeof(RxCqe) == 16);
inline constexpr uint8_t kRdmaWrite = 2;
// CQE words are loaded in one access so the phase bit and the fields come from the same NIC write:
// word 0 holds req_id, status (bits 16-23) and flags (bit 24 = phase).
__device__ inline uint32_t load_cqe_word0(const void* p) {
    return *reinterpret_cast<const volatile uint32_t*>(p);
}
__device__ inline uint4 load_rx_cqe(const void* p) { // 16-byte aligned; .w is the immediate
    uint4 v;
    asm volatile("ld.volatile.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
}

struct Lanes {
    unsigned mask;
    uint32_t rank, size;
};
__device__ __forceinline__ Lanes group() {
    uint32_t lane;
    asm("mov.u32 %0, %%laneid;" : "=r"(lane));
    const uint32_t size = blockDim.x >= 32 ? 32u : blockDim.x;
    return {size == 32 ? 0xffffffffu : (1u << size) - 1u, lane, size};
}
__device__ __forceinline__ void sync(const Lanes& L) {
    __syncwarp(L.mask);
}
__device__ __forceinline__ int bcast(const Lanes& L, int v) {
    sync(L);
    return __shfl_sync(L.mask, v, 0);
}
__device__ __forceinline__ uint64_t bcast(const Lanes& L, uint64_t v) {
    sync(L);
    return __shfl_sync(L.mask, (unsigned long long)v, 0);
}
__device__ inline uint64_t now_ns() {
    uint64_t v;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v));
    return v;
}
__device__ __forceinline__ void store16(uint8_t* p, uint4 v) {
    asm volatile("st.volatile.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}
// In-flight WQEs are bounded by kSqEntries (PostedWqe slots) even if the device SQ is larger.
__device__ __forceinline__ uint32_t sq_free(const DeviceLink* q) {
    return min(q->nic.sq_entries, kSqEntries) - (q->state.nic.sq_pc - q->state.nic.cq_ci);
}
// Leader only. Publishes every WQE posted since the last doorbell.
__device__ inline void ring(DeviceLink* q) {
    if (q->state.nic.sq_pc == q->state.nic.sq_rung)
        return;
    __threadfence_system();
    *reinterpret_cast<volatile uint32_t*>(q->nic.sq_doorbell) = q->state.nic.sq_pc & 0xffff;
    q->state.nic.sq_rung = q->state.nic.sq_pc;
}
// Leader only. Writes one signaled WQE into the LLQ at the next producer index
// and rings its doorbell. GPU stores reach the LLQ as peer-to-peer PCIe
// writes; publishing several WQEs behind one doorbell (as libefa does from the
// CPU) stalled the send queue in testing, while a doorbell
// per WQE is reliable and costs one posted 4-byte write.
__device__ inline void post(DeviceLink* q, uint8_t op, uint64_t remote, uint32_t rkey, const void* local,
                            uint32_t lkey, uint32_t bytes) {
    auto& n = q->nic;
    const uint32_t pc = q->state.nic.sq_pc;
    TxWqe w{};
    w.meta.req_id = uint16_t(pc & (n.sq_entries - 1));
    w.meta.ctrl1 = uint8_t(op | 0x80);
    w.meta.ctrl2 = uint8_t(((pc / n.sq_entries) & 1) | 0x4 | 0x8 | 0x10);
    w.meta.dest_qp_num = uint16_t(n.remote_qpn);
    w.meta.length = 1;
    w.meta.ah = n.ah;
    w.meta.qkey = n.qkey;
    w.remote = {bytes, rkey, uint32_t(remote), uint32_t(remote >> 32)};
    const uint64_t l = reinterpret_cast<uint64_t>(local);
    w.local = {bytes, lkey & 0xffffffu, uint32_t(l), uint32_t(l >> 32)};
    uint8_t* slot = n.sq_ring + size_t(pc & (n.sq_entries - 1)) * n.sq_entry_size;
    const uint4* src = reinterpret_cast<const uint4*>(&w);
    for (int k = 0; k < 4; ++k)
        store16(slot + 16 * k, src[k]);
    for (uint32_t k = 4; k < n.sq_entry_size / 16; ++k)
        store16(slot + 16 * k, make_uint4(0, 0, 0, 0));
    const uint64_t t = now_ns();
    q->posted[pc & (kSqEntries - 1)] = {remote, l, t, rkey, lkey, bytes, op};
    if (!q->state.nic.first_post_ns)
        q->state.nic.first_post_ns = t;
    q->state.nic.sq_pc = pc + 1;
    ++q->statistics.rdma_ops;
    ring(q);
}
// EFA completion status: 13 unresponsive remote, 14 unknown peer, 15 unreachable remote.
__device__ __forceinline__ bool retryable(DeviceLink* q, uint32_t status) {
    return status >= 13 && status <= 15 && now_ns() - q->state.nic.first_post_ns < kRetryWindowNs;
}
// All lanes. Waits until every posted WQE completed. False on error or deadline.
__device__ inline bool drain(DeviceLink* q, const Lanes& L, uint64_t deadline) {
    int ok = 1;
    if (!L.rank) {
        ring(q);
        auto& n = q->nic;
        while (q->state.nic.cq_ci != q->state.nic.sq_pc) {
            const uint32_t ci = q->state.nic.cq_ci;
            const uint32_t w = load_cqe_word0(n.cq_ring + size_t(ci & (n.cq_entries - 1)) * n.cq_entry_size);
            const uint32_t phase = ((ci / n.cq_entries) & 1) ^ 1;
            if (((w >> 24) & 1) == phase) {
                const uint32_t status = (w >> 16) & 0xff;
                q->state.nic.cq_ci = ci + 1;
                if (status && ok && retryable(q, status)) {
                    // Consuming the CQE freed the slot the retry needs. The req_id is the failed
                    // WQE's producer index. The backoff runs from that WQE's own post, so a whole
                    // wave of failures waits once rather than once per WQE.
                    const PostedWqe p = q->posted[(w & 0xffff) & (kSqEntries - 1)];
                    for (const uint64_t until = min(p.posted_ns + kRetryBackoffNs, deadline); now_ns() < until;)
                        ;
                    post(q, uint8_t(p.op), p.remote, p.rkey, reinterpret_cast<const void*>(p.local), p.lkey,
                         p.bytes);
                    ++q->statistics.retries;
                } else if (status) {
                    ok = 0;
                    q->state.nic_error = status;
                }
                continue;
            }
            if (now_ns() > deadline) {
                ok = 0;
                q->state.nic_error = 0xffff;
                break;
            }
        }
    }
    return bcast(L, ok);
}
} // namespace mflashkv::efa::detail

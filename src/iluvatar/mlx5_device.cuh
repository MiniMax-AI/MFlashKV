#pragma once
#include "mflashkv/iluvatar_link.hpp"
#include <cuda_runtime.h>
#include <cerrno>
#include <cstdint>

namespace mflashkv::iluvatar::detail {

inline constexpr uint32_t kReadSge = 16;
inline constexpr uint32_t kCtaThreads = 32;

inline constexpr uint32_t kMlx5OpcodeRdmaWrite = 0x08;
inline constexpr uint32_t kMlx5OpcodeRdmaRead = 0x10;
inline constexpr uint8_t kMlx5WqeCtrlCqUpdate = 8;
inline constexpr uint8_t kMlx5WqeCtrlFence = 4 << 5;
inline constexpr uint8_t kMlx5CqeReq = 0x0;
inline constexpr uint8_t kMlx5CqeReqErr = 0xd;
inline constexpr uint8_t kMlx5CqeRespErr = 0xe;
inline constexpr uint8_t kMlx5CqeInvalid = 0xf;

__device__ __forceinline__ uint32_t bswap32(uint32_t v) {
    return __builtin_bswap32(v);
}
__device__ __forceinline__ uint64_t bswap64(uint64_t v) {
    return __builtin_bswap64(v);
}

__device__ __forceinline__ uint64_t now_ns(const DeviceLink* q) {
    // Scale the remainder separately so long GPU uptimes do not overflow ticks * 10^6.
    const uint64_t ticks = clock64(), rate = q->clock_rate_khz;
    return (ticks / rate) * 1000000ULL + (ticks % rate) * 1000000ULL / rate;
}

// CTA-level collective helpers (independent of BI-V150 warpSize=64 vs NVIDIA 32).
struct CtaGroup {
    uint32_t rank;
    uint32_t size;
    uint32_t* s_u32;
    uint64_t* s_u64;
};

__device__ __forceinline__ void cta_sync() {
    __syncthreads();
}

__device__ __forceinline__ int cta_bcast_int(const CtaGroup& g, int v) {
    if (g.rank == 0)
        g.s_u32[0] = uint32_t(v);
    __syncthreads();
    int out = int(g.s_u32[0]);
    __syncthreads();
    return out;
}

__device__ __forceinline__ uint64_t cta_bcast_u64(const CtaGroup& g, uint64_t v) {
    if (g.rank == 0)
        g.s_u64[0] = v;
    __syncthreads();
    uint64_t out = g.s_u64[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ uint32_t cta_ballot(const CtaGroup& g, bool pred) {
    if (g.rank == 0)
        g.s_u32[0] = 0;
    __syncthreads();
    if (pred)
        atomicOr(&g.s_u32[0], 1u << g.rank);
    __syncthreads();
    uint32_t mask = g.s_u32[0];
    __syncthreads();
    return mask;
}

__device__ __forceinline__ bool cta_any(const CtaGroup& g, bool pred) {
    return cta_ballot(g, pred) != 0;
}

__device__ __forceinline__ bool cta_all(const CtaGroup& g, bool pred) {
    const uint32_t full = g.size == 32 ? 0xffffffffu : ((1u << g.size) - 1u);
    return cta_ballot(g, pred) == full;
}

__device__ __forceinline__ void store_seg(volatile uint32_t* sq_buf, uint32_t sq_mask, uint64_t pi,
                                          uint32_t seg_idx, uint32_t w0, uint32_t w1, uint32_t w2,
                                          uint32_t w3) {
    const uint32_t wqe_idx = uint32_t((pi + seg_idx / 4) & sq_mask);
    volatile uint32_t* dst = sq_buf + wqe_idx * 16 + (seg_idx & 3) * 4;
    dst[0] = w0;
    dst[1] = w1;
    dst[2] = w2;
    dst[3] = w3;
}

// Single-SGE RDMA Write or Read (3 segments = 1 WQEBB).
__device__ inline void prepare_one(DeviceLink* q, uint64_t pi, bool write, mflashkv_region r, uint32_t off,
                                   const void* local, uint32_t lkey, uint32_t bytes, bool signal = true,
                                   bool fence = false) {
    auto* nic = q->remote.nic;
    const uint32_t opcode = write ? kMlx5OpcodeRdmaWrite : kMlx5OpcodeRdmaRead;
    const uint32_t op = bswap32((uint32_t(uint16_t(pi)) << 8) | opcode);
    const uint32_t qp_ds = bswap32((nic->qpn << 8) | 3u);
    const uint8_t fm_ce = (signal ? kMlx5WqeCtrlCqUpdate : 0u) | (fence ? kMlx5WqeCtrlFence : 0u);
    const uint32_t ctrl2 = bswap32(uint32_t(fm_ce));
    const uint64_t raddr = r.addr + off;
    const uint64_t laddr = reinterpret_cast<uint64_t>(local);
    store_seg(nic->sq_buf, nic->sq_wqe_mask, pi, 0, op, qp_ds, ctrl2, 0);
    store_seg(nic->sq_buf, nic->sq_wqe_mask, pi, 1, bswap32(uint32_t(raddr >> 32)), bswap32(uint32_t(raddr)),
              bswap32(r.rkey), 0);
    store_seg(nic->sq_buf, nic->sq_wqe_mask, pi, 2, bswap32(bytes), bswap32(lkey),
              bswap32(uint32_t(laddr >> 32)), bswap32(uint32_t(laddr)));
}

__device__ inline void enqueue(DeviceLink* q, const CtaGroup& g, bool write, mflashkv_region r, uint32_t off,
                               const void* local, uint32_t lkey, uint32_t bytes, bool signal,
                               bool fence = false) {
    if (g.rank == 0) {
        prepare_one(q, q->state.nic.sq_reclaim_index + q->state.nic.sq_pending_blocks, write, r, off, local,
                    lkey, bytes, signal, fence);
        q->statistics.rdma_ops++;
        ++q->state.nic.sq_pending_blocks;
    }
}

// Multi-SGE RDMA Write or Read covering `n` consecutive 4 KiB remote data slots.
__device__ inline uint32_t prepare_sgl(const CtaGroup& g, DeviceLink* q, uint64_t pi, const IoRequest* reqs,
                                       uint32_t first, uint32_t n, bool signal, bool write,
                                       bool fence = false) {
    auto* nic = q->remote.nic;
    const uint32_t ds = 2 + n;
    for (uint32_t s = g.rank; s < ds; s += g.size) {
        if (s == 0) {
            const uint32_t opcode = write ? kMlx5OpcodeRdmaWrite : kMlx5OpcodeRdmaRead;
            const uint32_t op = bswap32((uint32_t(uint16_t(pi)) << 8) | opcode);
            const uint32_t qp_ds = bswap32((nic->qpn << 8) | ds);
            const uint8_t fm_ce = (signal ? kMlx5WqeCtrlCqUpdate : 0u) | (fence ? kMlx5WqeCtrlFence : 0u);
            store_seg(nic->sq_buf, nic->sq_wqe_mask, pi, 0, op, qp_ds, bswap32(uint32_t(fm_ce)), 0);
        } else if (s == 1) {
            const uint64_t raddr = q->remote.memory.data.addr + uint64_t(first) * kBlockBytes;
            store_seg(nic->sq_buf, nic->sq_wqe_mask, pi, 1, bswap32(uint32_t(raddr >> 32)),
                      bswap32(uint32_t(raddr)), bswap32(q->remote.memory.data.rkey), 0);
        } else {
            const auto& req = reqs[first + s - 2];
            const uint64_t laddr = reinterpret_cast<uint64_t>(req.address);
            store_seg(nic->sq_buf, nic->sq_wqe_mask, pi, s, bswap32(kBlockBytes), bswap32(req.lkey),
                      bswap32(uint32_t(laddr >> 32)), bswap32(uint32_t(laddr)));
        }
    }
    if (g.rank == 0)
        q->statistics.rdma_ops++;
    return (ds + 3) / 4;
}

__device__ inline void ring(DeviceLink* q, const CtaGroup& g) {
    cta_sync();
    if (g.rank == 0) {
        auto* nic = q->remote.nic;
        const uint64_t next_pi = q->state.nic.sq_reclaim_index + q->state.nic.sq_pending_blocks;
        // Mirrors the IVCORE branch of COREX NVSHMEM IBGDA_MEMBAR.
        __threadfence();
        *nic->sq_dbrec = bswap32(uint32_t(next_pi & 0xffffu));
        __threadfence();
        *nic->uar =
            uint64_t(bswap32(uint32_t(next_pi & 0xffffu) << 8)) | (uint64_t(bswap32(nic->qpn << 8)) << 32);
        __threadfence();
    }
    cta_sync();
}

// Non-blocking check for one mlx5 CQE. Returns 0 on success, EBUSY if empty, EIO on error CQE.
__device__ inline int poll_nic_once(DeviceLink* q, const CtaGroup& g) {
    int rc = EBUSY;
    if (g.rank == 0) {
        auto* nic = q->remote.nic;
        const uint32_t ci = nic->cq_ci;
        const uint32_t owner = (ci / nic->cq_cqe_num) & 1u;
        volatile uint8_t* cqe = nic->cq_buf + (ci & nic->cq_cqe_mask) * 64u;
        const uint8_t op_own = cqe[63];
        const uint8_t opcode = op_own >> 4;
        if ((op_own & 1u) == owner && opcode != kMlx5CqeInvalid) {
            __threadfence();
            const uint32_t next_ci = ci + 1;
            nic->cq_ci = next_ci;
            *nic->cq_dbrec = bswap32(next_ci & 0xffffffu);
            __threadfence();
            if (opcode == kMlx5CqeReqErr || opcode == kMlx5CqeRespErr) {
                nic->last_cqe_syndrome = (uint32_t(cqe[54]) << 8) | cqe[55];
                rc = EIO;
            } else if (opcode == kMlx5CqeReq) {
                const uint32_t n = q->state.nic.sq_pending_blocks;
                q->state.nic.sq_reclaim_index += n;
                q->state.nic.sq_pending_blocks = 0;
                rc = 0;
            } else {
                nic->last_cqe_syndrome = op_own;
                rc = EIO;
            }
        }
    }
    return cta_bcast_int(g, rc);
}

__device__ inline void publish_nvme_sq(DeviceLink* q, const CtaGroup& g, unsigned char* sq, uint32_t count,
                                       uint32_t first) {
    enqueue(q, g, true, q->remote.memory.sq, q->state.nvme.sq_tail * 64, sq, q->local.lkey, first * 64,
            false);
    if (count > first)
        enqueue(q, g, true, q->remote.memory.sq, 0, sq + first * 64, q->local.lkey, (count - first) * 64,
                false);
    const uint32_t last_off = ((q->state.nvme.sq_tail + count - 1) % q->remote.nvme.depth) * 64;
    enqueue(q, g, false, q->remote.memory.sq, last_off, &q->local.storage->ordering_scratch, q->local.lkey,
            sizeof(q->local.storage->ordering_scratch), false);
    enqueue(q, g, true, q->remote.memory.sqdb, 0, &q->local.storage->sq_doorbell_value, q->local.lkey, 4,
            false, true);
    ring(q, g);
}

} // namespace mflashkv::iluvatar::detail

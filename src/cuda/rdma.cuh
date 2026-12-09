#pragma once
#include "rdma_queue.hpp"
#include "mflashkv/batch.hpp"
#include <doca_gpunetio_dev_verbs_qp.cuh>
#include <doca_gpunetio_dev_verbs_cq.cuh>
#include <cerrno>

namespace mflashkv::cuda::detail {
// Each CTA dedicates a warp to one link; its leader rings and retires NIC work.
struct Lanes {
    unsigned mask;
    uint32_t rank, size, leader;
};
__device__ __forceinline__ Lanes group() {
    uint32_t lane;
    asm("mov.u32 %0, %%laneid;" : "=r"(lane));
    const uint32_t size = blockDim.x >= 32 ? 32u : blockDim.x;
    return {size == 32 ? 0xffffffffu : (1u << size) - 1u, lane, size, 0u};
}
__device__ __forceinline__ void sync(const Lanes& L) {
    __syncwarp(L.mask);
}
// A broadcast is also a memory barrier among the lanes: the leader's queue
// updates that precede it are visible to the others afterwards (a shuffle
// alone orders execution, not memory).
__device__ __forceinline__ int bcast(const Lanes& L, int v) {
    sync(L);
    return __shfl_sync(L.mask, v, L.leader);
}
__device__ __forceinline__ uint64_t bcast(const Lanes& L, uint64_t v) {
    sync(L);
    return __shfl_sync(L.mask, (unsigned long long)v, L.leader);
}
__device__ inline uint64_t now_ns() {
    uint64_t v;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v));
    return v;
}
// IoLink stores native-order keys. DOCA may expect its caller to swap them.
__device__ inline uint32_t doca_mkey(uint32_t key) {
#if DOCA_GPUNETIO_VERBS_MKEY_SWAPPED == 1
    return doca_gpu_dev_verbs_bswap32(key);
#else
    return key;
#endif
}
// Writes one WQE at SQ entry `pi`; the caller accounts stats.rdma_ops and
// submits. signal=false posts an unsignaled WQE (a CQE is generated only on
// error); the caller retires it with the signaled WQE that ends the window.
__device__ inline void prepare(DeviceLink* q, uint64_t pi, bool write, mflashkv_region r, uint32_t off,
                               void* local, uint32_t key, uint32_t bytes, bool signal = true,
                               bool fence = false) {
    auto* n = &q->remote.connection->nic;
    auto* w = doca_gpu_dev_verbs_get_wqe_ptr(n, pi);
    const auto completion =
        signal ? DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE : DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_ERROR_UPDATE;
    const auto flags = static_cast<doca_gpu_dev_verbs_wqe_ctrl_flags>(
        completion | (fence ? DOCA_GPUNETIO_MLX5_WQE_CTRL_FENCE : 0));
    const auto rkey = doca_mkey(r.rkey), lkey = doca_mkey(key);
    if (write)
        doca_gpu_dev_verbs_wqe_prepare_write(n, w, pi, MLX5_OPCODE_RDMA_WRITE, flags, 0, r.addr + off, rkey,
                                             (uint64_t)local, lkey, bytes);
    else
        doca_gpu_dev_verbs_wqe_prepare_read(n, w, pi, flags, r.addr + off, rkey, (uint64_t)local, lkey,
                                            bytes);
}
// Leader only: the doorbell orders every lane's WQE stores that happened
// before the sync preceding it (the release fence is cumulative).
__device__ inline void submit_wqes(DeviceLink* q, uint64_t pi) {
    doca_gpu_dev_verbs_submit<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE,
                              DOCA_GPUNETIO_VERBS_SYNC_SCOPE_SYS,
                              DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_DB>(&q->remote.connection->nic, pi);
}
// Leader: one WQE at the next free SQ entry (pi + posted). An unsignaled
// entry is retired by the CQE of the next signaled one; the caller rings.
__device__ inline void enqueue(DeviceLink* q, const Lanes& L, bool write, mflashkv_region r, uint32_t off,
                               void* local, uint32_t key, uint32_t bytes, bool signal, bool fence = false) {
    if (L.rank == 0) {
        prepare(q, q->state.nic.sq_reclaim_index + q->state.nic.sq_pending_blocks, write, r, off, local, key,
                bytes, signal, fence);
        q->statistics.rdma_ops++;
        ++q->state.nic.sq_pending_blocks;
    }
}
__device__ inline void ring(DeviceLink* q, const Lanes& L) {
    if (L.rank == 0)
        submit_wqes(q, q->state.nic.sq_reclaim_index + q->state.nic.sq_pending_blocks);
    sync(L);
}
// Pre-Hopper GPUs cannot flush GPUDirect RDMA writes to the owner, so a CQE may
// arrive before the read data is visible to the kernel. A Dump WQE posted after
// the reads makes the NIC order them: its CQE implies the data is present (DOCA
// GPUNetIO MCST). The dump address is GPU memory so that the NIC read orders the
// writes which landed there. One WQEBB, always signaled: it retires the chain.
__device__ inline void enqueue_mcst_dump(DeviceLink* q, const Lanes& L) {
    if (L.rank == 0) {
        auto* n = &q->remote.connection->nic;
        const uint64_t pi = q->state.nic.sq_reclaim_index + q->state.nic.sq_pending_blocks;
        auto* w = doca_gpu_dev_verbs_get_wqe_ptr(n, pi);
        const auto lkey = doca_mkey(q->remote.connection->lkey);
        doca_gpu_dev_verbs_wqe_prepare_dump(
            n, w, uint16_t(pi),
            static_cast<doca_gpu_dev_verbs_wqe_ctrl_flags>(DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE),
            (uint64_t)&q->remote.connection->ordering_scratch, lkey, 1);
        ++q->state.nic.sq_pending_blocks;
        ++q->statistics.rdma_ops;
    }
}
// One WQE covers consecutive remote slots. Each local SGE carries its own address and key.
__device__ inline uint32_t prepare_sgl(const Lanes& L, DeviceLink* q, uint64_t pi, const IoRequest* reqs,
                                       uint32_t first, uint32_t n, bool signal, bool write,
                                       bool fence = false) {
    static_assert(sizeof(doca_gpu_dev_verbs_wqe_ctrl_seg) == 16 && sizeof(mlx5_wqe_raddr_seg) == 16 &&
                      sizeof(mlx5_wqe_data_seg) == 16,
                  "16 B WQE segments");
    auto* nic = &q->remote.connection->nic;
    const uint32_t ds = 2 + n;
    for (uint32_t s = L.rank; s < ds; s += L.size) {
        uint64_t seg[2];
        if (s == 0) {
            doca_gpu_dev_verbs_wqe_ctrl_seg cseg{};
            cseg.opmod_idx_opcode = doca_gpu_dev_verbs_bswap32(
                (uint32_t(uint16_t(pi)) << DOCA_GPUNETIO_VERBS_WQE_IDX_SHIFT) |
                (write ? uint32_t(MLX5_OPCODE_RDMA_WRITE) : uint32_t(DOCA_GPUNETIO_MLX5_OPCODE_RDMA_READ)));
            cseg.qpn_ds = doca_gpu_dev_verbs_bswap32(__ldg(&nic->sq_num_shift8) | ds);
            cseg.fm_ce_se =
                signal ? DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_UPDATE : DOCA_GPUNETIO_MLX5_WQE_CTRL_CQ_ERROR_UPDATE;
            if (fence)
                cseg.fm_ce_se |= DOCA_GPUNETIO_MLX5_WQE_CTRL_FENCE;
            memcpy(seg, &cseg, 16);
        } else if (s == 1) {
            mlx5_wqe_raddr_seg rseg{};
            rseg.raddr = doca_gpu_dev_verbs_bswap64(q->remote.memory.data.addr + uint64_t(first) * 4096);
            rseg.rkey = doca_gpu_dev_verbs_bswap32(q->remote.memory.data.rkey);
            memcpy(seg, &rseg, 16);
        } else {
            const auto& req = reqs[first + s - 2];
            mlx5_wqe_data_seg dseg{};
            dseg.byte_count = doca_gpu_dev_verbs_bswap32(4096);
            dseg.lkey = doca_gpu_dev_verbs_bswap32(req.lkey);
            dseg.addr = doca_gpu_dev_verbs_bswap64(uint64_t(req.address));
            memcpy(seg, &dseg, 16);
        }
        auto* w = doca_gpu_dev_verbs_get_wqe_ptr(nic, uint16_t(pi + s / 4));
        doca_gpu_dev_verbs_store_wqe_seg((uint64_t*)&w->dseg0 + 2 * (s % 4), seg);
    }
    if (L.rank == 0)
        q->statistics.rdma_ops++;
    return (ds + 3) / 4;
}
// One CQE at DOCA's own consumer index. Before Hopper, DOCA also requires the
// CQE's WQE counter to equal that index, which an unsignaled WQE batched
// before a signaled one does not meet, so the chain is never retired. There
// only the owner bit is checked; this assumes the non-collapsed 64B CQ with
// cqe_rsvd == 0 configured in host.cc.
__device__ inline int poll_one_cq(struct doca_gpu_dev_verbs_cq* cq) {
    const uint64_t cons_index = cq->cqe_ci;
#if __CUDA_ARCH__ >= 900
    return doca_gpu_dev_verbs_poll_one_cq_at<DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE>(cq, cons_index);
#else
    uint8_t* cqe = (uint8_t*)__ldg((uintptr_t*)&cq->cqe_daddr);
    const uint32_t cqe_num = __ldg(&cq->cqe_num);
    const uint32_t idx = cons_index & (cqe_num - 1);
    auto* cqe64 = (struct mlx5_cqe64*)(cqe + (idx * DOCA_GPUNETIO_VERBS_CQE_SIZE));
    const uint8_t opown = doca_gpu_dev_verbs_load_relaxed_sys_global((uint8_t*)&cqe64->op_own);
    if ((opown & MLX5_CQE_OWNER_MASK) ^ !!(cons_index & cqe_num))
        return EBUSY;
    doca_gpu_dev_verbs_fence_acquire_nvidia_nic();
    const uint8_t opcode = opown >> DOCA_GPUNETIO_VERBS_MLX5_CQE_OPCODE_SHIFT;
    if (opcode == MLX5_CQE_REQ_ERR) {
#if DOCA_GPUNETIO_VERBS_ENABLE_DEBUG == 1
        doca_gpu_dev_verbs_cq_print_cqe_err(cqe64);
#endif
        return -EIO;
    }
    cq->cqe_ci = cons_index + 1;
    return 0;
#endif
}
// Exactly one nonblocking RNIC CQ check by the leader, result broadcast. No
// unbounded poll_cq helper is used. One CQE retires `wqes` SQ entries, or
// everything posted when wqes is 0: the signaled WQE plus the unsignaled
// ones posted before it (one RC QP completes in order).
__device__ inline int finish(DeviceLink* q, const Lanes& L, uint32_t wqes = 0) {
    int rc = 0;
    if (L.rank == 0) {
        // Poll at DOCA's own consumer index: cq_update_dbrec stores it back
        // masked to 24 bits, so a separate 64-bit counter stops matching it
        // after 2^24 completions and every later poll returns EBUSY.
        auto* cq = &q->remote.connection->nic.cq_sq;
        rc = poll_one_cq(cq);
        if (!rc)
            doca_gpu_dev_verbs_cq_update_dbrec<false>(cq, 0);
        if (!rc) {
            const uint32_t n = wqes ? wqes : q->state.nic.sq_pending_blocks;
            q->state.nic.sq_reclaim_index += n;
            q->state.nic.sq_pending_blocks -= n;
        }
    }
    return bcast(L, rc);
}
// Queue SQ publication without waiting on the GPU. Ordered target MRs and
// their peer-DMA visibility contract are still required: the small Read is
// the PCIe ordering round trip, and the fenced doorbell waits for it on NIC.
// No success CQE is requested here. The first finish publication ends in a
// signaled WQE and retires this entire chain, including any unsignaled error.
__device__ inline void publish_nvme_sq(DeviceLink* q, const Lanes& L, unsigned char* sq, uint32_t count,
                                       uint32_t first) {
    enqueue(q, L, true, q->remote.memory.sq, q->state.nvme.sq_tail * 64, sq, q->local.lkey, first * 64,
            false);
    if (count > first)
        enqueue(q, L, true, q->remote.memory.sq, 0, sq + first * 64, q->local.lkey, (count - first) * 64,
                false);
    const uint32_t last_off = ((q->state.nvme.sq_tail + count - 1) % q->remote.nvme.depth) * 64;
    auto* backend = q->remote.connection;
    enqueue(q, L, false, q->remote.memory.sq, last_off, &backend->ordering_scratch, backend->lkey,
            sizeof(backend->ordering_scratch), false);
    enqueue(q, L, true, q->remote.memory.sqdb, 0, &q->local.storage->sq_doorbell_value, q->local.lkey, 4,
            false, true);
    ring(q, L);
}
} // namespace mflashkv::cuda::detail

#pragma once
#include "queue.cuh"

namespace mflashkv::cuda::detail {
inline constexpr unsigned kLocalReadWarps = 16;
inline constexpr unsigned kFinishThreads = 32 * kLocalReadWarps;

struct LocalReadScratch {
    alignas(128) uint8_t pages[kLocalReadWarps][kBlockBytes];
    uint64_t barriers[kLocalReadWarps];
    uint32_t slots[32], count, completed;
    const IoRequest* requests;
};

__device__ inline uint8_t* slot_address(const DeviceLink* q, uint32_t slot) {
    return reinterpret_cast<uint8_t*>(q->remote.memory.data.addr) + slot * kBlockBytes;
}

// The application page can begin at any byte address.
__device__ inline void copy_page(const Lanes& lanes, uint8_t* dst, const uint8_t* src) {
    if (((uintptr_t(dst) | uintptr_t(src)) & (alignof(uint4) - 1)) == 0) {
        for (uint32_t i = lanes.rank; i < kBlockBytes / sizeof(uint4); i += lanes.size)
            reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
    } else {
        for (uint32_t i = lanes.rank; i < kBlockBytes; i += lanes.size)
            dst[i] = src[i];
    }
}

// Called by the leader after all SQ/data stores (or CQ reads) have joined the warp.
__device__ inline void nvme_doorbell(uint64_t addr, uint32_t value) {
    asm volatile("fence.acq_rel.sys;\n\tst.global.mmio.relaxed.sys.u32 [%0], %1;" ::"l"(addr), "r"(value)
                 : "memory");
}

__device__ inline bool post_local(DeviceLink* q, const Lanes& lanes, Operation op, const IoRequest* req,
                                  uint32_t n, IoStatus* results, uint32_t tail) {
    const auto& nv = q->remote.nvme;
    bool bad = false;
    for (uint32_t i = lanes.rank; i < n; i += lanes.size)
        bad |= req[i].block_id >= nv.block_count;
    if (__any_sync(lanes.mask, bad) || q->state.fault)
        return false;
    const bool write = op == Operation::Write;
    if (write)
        for (uint32_t i = 0; i < n; ++i)
            copy_page(lanes, slot_address(q, i), req[i].address);
    auto* sq = reinterpret_cast<nvme::Command*>(q->remote.memory.sq.addr);
    for (uint32_t i = lanes.rank; i < n; i += lanes.size) {
        const uint32_t pos = nvme::ring_advance(q->state.nvme.sq_tail, i, nv.depth);
        sq[pos] = block_command(q, op, i, req[i].block_id);
        results[i] = {IoCode::Pending};
    }
    sync(lanes);
    if (!lanes.rank)
        nvme_doorbell(q->remote.memory.sqdb.addr, tail);
    return true;
}

// Hopper+ (sm_90+) uses TMA/mbarrier PTX and dynamic LocalReadScratch.
// Pre-Hopper (< sm_90) uses the isolated path in local_nvme_mcst.cuh.
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
__device__ inline LocalReadScratch& local_read_scratch() {
    extern __shared__ LocalReadScratch scratch[];
    return scratch[0];
}

__device__ inline void init_read_barriers(LocalReadScratch& scratch) {
    if (threadIdx.x < kLocalReadWarps) {
        const uint32_t barrier = __cvta_generic_to_shared(&scratch.barriers[threadIdx.x]);
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n\tfence.proxy.async.shared::cta;"
                     :: "r"(barrier) : "memory");
    }
    __syncthreads();
}

// The queue owner and copy workers arrive from different instruction sites.
template <unsigned Id> __device__ inline void read_barrier() {
    asm volatile("barrier.sync %0, %1;" :: "n"(Id), "n"(kFinishThreads) : "memory");
}

template <bool Pipelined>
__device__ inline void copy_slots(DeviceLink* q, const Lanes& lanes, LocalReadScratch& scratch,
                                  const uint32_t* seen) {
    const unsigned warp = threadIdx.x / 32;
    const uint32_t page = __cvta_generic_to_shared(scratch.pages[warp]);
    const uint32_t barrier = __cvta_generic_to_shared(&scratch.barriers[warp]);
    const bool skip_completed = !Pipelined && scratch.completed != 0;
    for (unsigned i = warp; i < scratch.count; i += kLocalReadWarps) {
        if (skip_completed && (seen[i / 32] & (1u << (i % 32))))
            continue;
        const uint32_t slot = Pipelined ? scratch.slots[i] : i;
        if (!lanes.rank) {
            uint64_t token;
            asm volatile("fence.proxy.async;\n\t"
                         "mbarrier.arrive.expect_tx.shared::cta.b64 %0, [%1], %2;\n\t"
                         "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
                         "[%3], [%4], %2, [%1];"
                         : "=&l"(token) : "r"(barrier), "r"(kBlockBytes), "r"(page), "l"(slot_address(q, slot))
                         : "memory");
            uint32_t done;
            do {
                asm volatile("{ .reg .pred p; mbarrier.try_wait.shared::cta.b64 p, [%1], %2; "
                             "selp.u32 %0, 1, 0, p; }"
                             : "=r"(done) : "r"(barrier), "l"(token) : "memory");
            } while (!done);
        }
        sync(lanes);
        copy_page(lanes, scratch.requests[slot].address, scratch.pages[warp]);
        sync(lanes);
    }
}

template <bool Pipelined>
__device__ inline void local_read_worker(DeviceLink* q, LocalReadScratch& scratch, const uint32_t* seen) {
    const auto lanes = group();
    for (;;) {
        read_barrier<1>(); // The owner publishes the next copy count, or zero to stop.
        if (!scratch.count)
            return;
        copy_slots<Pipelined>(q, lanes, scratch, seen);
        read_barrier<2>(); // Every destination is ready before the owner publishes success.
    }
}

template <bool Pipelined>
__device__ inline void dispatch_slots(DeviceLink* q, const Lanes& lanes, LocalReadScratch& scratch,
                                      const IoRequest* req, unsigned count, const uint32_t* seen = nullptr,
                                      unsigned completed = 0) {
    if (!lanes.rank) {
        scratch.count = count;
        scratch.completed = completed;
        scratch.requests = req;
        q->statistics.data_reads += count - completed;
    }
    read_barrier<1>();
    copy_slots<Pipelined>(q, lanes, scratch, seen);
    read_barrier<2>();
}

template <bool Pipelined>
__device__ inline WaveResult finish_local(DeviceLink* q, const Lanes& lanes, const SubmitState& wave,
                                          const IoRequest* req, IoStatus* results, uint32_t* seen) {
    LocalReadScratch& scratch = local_read_scratch();
    const bool read = wave.op == Operation::Read;
    const auto* cq = reinterpret_cast<const nvme::Completion*>(q->remote.memory.cq.addr);
    __shared__ uint64_t snapshot[kQueueDepth]; // Fused uses the status/CID half of each CQE.
    for (uint32_t i = lanes.rank; i < (wave.count + 31) / 32; i += lanes.size)
        seen[i] = 0;
    sync(lanes);
    uint32_t completed = 0, errors = 0;
    while (completed < wave.count) {
        if (bcast(lanes, now_ns()) > wave.deadline_ns)
            return WaveResult::TransportError;
        const uint32_t head = q->state.nvme.cq_head;
        if (!lanes.rank)
            ++q->statistics.cq_reads;
        auto acquire_cqe = [&](uint32_t pos) {
            const auto* cqe = cq + nvme::ring_advance(head, pos, q->remote.nvme.depth);
            uint64_t entry;
            asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                         : "=l"(entry)
                         : "l"(reinterpret_cast<const uint64_t*>(cqe) + 1)
                         : "memory");
            return entry;
        };
        if (!Pipelined && read) {
            // Copy the slots still pending from the previous snapshot before consuming this one.
            for (uint32_t i = lanes.rank; i < wave.count - completed; i += lanes.size)
                snapshot[i] = acquire_cqe(i);
            dispatch_slots<false>(q, lanes, scratch, req, wave.count, seen, completed);
        }
        auto load = [&](uint32_t pos) { return !Pipelined && read ? snapshot[pos] : acquire_cqe(pos); };
        auto complete = [&](uint32_t slot, bool success) {
            if (Pipelined && read) {
                const unsigned ready = __ballot_sync(lanes.mask, success);
                if (ready) {
                    if (success)
                        scratch.slots[__popc(ready & ((1u << lanes.rank) - 1))] = slot;
                    dispatch_slots<true>(q, lanes, scratch, req, __popc(ready));
                }
            }
            if (success)
                results[slot] = {IoCode::Success};
        };
        if (!consume_cq(q, lanes, wave, seen, results, completed, errors, load, complete))
            return WaveResult::TransportError;
    }
    if (!lanes.rank) {
        nvme_doorbell(q->remote.memory.cqdb.addr, q->state.nvme.cq_head);
        ++q->statistics.cq_doorbells;
    }
    sync(lanes);
    return errors ? WaveResult::NvmeError : WaveResult::Success;
}
#endif
} // namespace mflashkv::cuda::detail

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
#include "local_nvme_mcst.cuh"
#endif

#pragma once
#include "queue.cuh"

// Pre-Hopper (< sm_90) local NVMe completion path, included by local.cuh when
// compiling for architectures without TMA/mbarrier or GPUDirect RDMA write ordering.
//
// Differences from the Hopper+ path in local.cuh:
// - Uses a static shared control block instead of ~64 KiB dynamic LocalReadScratch.
// - Copies staging pages directly through registers via cache-volatile loads
//   (ld.global.cv) to bypass L1/L2 stale lines on reused staging slots.
// - On HBM staging (q->mcst != 0), issues one reserved standard-range I/O opcode
//   (0x7F) from the HBM SQ after wave CQEs arrive so the SSD's 64 B SQE fetch
//   from GPU BAR1 flushes all prior SSD->HBM data writes before workers read them.
namespace mflashkv::cuda::detail {
// Shared handoff state between warp 0 (CQ owner) and warps 1..15 (copy workers).
struct LocalReadControl {
    uint32_t slots[32], count, completed;
    uint32_t mcst_copy;
    const IoRequest* requests;
    IoStatus* results;
};

__shared__ LocalReadControl g_local_read_ctrl;

// Return the static shared control block (zero dynamic shared memory required).
__device__ inline LocalReadControl& local_read_scratch() {
    return g_local_read_ctrl;
}

// Synchronize CTA entry before warps split into owner (warp 0) and workers (1..15).
// No mbarrier initialization is needed because pre-Hopper does not use TMA.
__device__ inline void init_read_barriers(LocalReadControl&) {
    __syncthreads();
}

// Named CTA barrier synchronizing the queue owner and copy workers across
// different instruction sites (Id=1: work published, Id=2: copy complete).
template <unsigned Id> __device__ inline void read_barrier() {
    asm volatile("barrier.sync %0, %1;" :: "n"(Id), "n"(kFinishThreads) : "memory");
}

// Load 16 B with cache-volatile semantics (bypass L1/L2) from a DMA staging slot.
__device__ inline uint4 load_u4_cv(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr)
                 : "memory");
    return v;
}

// Warp-cooperative 4 KiB copy from a DMA staging slot (src, always 4 KiB aligned)
// to an application HBM page (dst, arbitrary byte alignment). Uses ld.global.cv so
// GPU caches never return stale lines from a previous wave on the same staging slot.
__device__ inline void copy_page_cv(const Lanes& lanes, uint8_t* dst, const uint8_t* src) {
    if ((uintptr_t(dst) & (alignof(uint4) - 1)) == 0) {
        auto* d4 = reinterpret_cast<uint4*>(dst);
        const auto* s4 = reinterpret_cast<const uint4*>(src);
        constexpr uint32_t kVecs = kBlockBytes / sizeof(uint4); // 256
        // 4x unrolled per lane: 32 lanes * 4 * 16 B = 2048 B in-flight per warp.
        for (uint32_t base = 0; base < kVecs; base += 128) {
            const uint32_t i0 = base + lanes.rank;
            const uint4 v0 = load_u4_cv(s4 + i0);
            const uint4 v1 = load_u4_cv(s4 + i0 + 32);
            const uint4 v2 = load_u4_cv(s4 + i0 + 64);
            const uint4 v3 = load_u4_cv(s4 + i0 + 96);
            d4[i0] = v0;
            d4[i0 + 32] = v1;
            d4[i0 + 64] = v2;
            d4[i0 + 96] = v3;
        }
    } else {
        for (uint32_t i = lanes.rank; i < kBlockBytes; i += lanes.size) {
            uint32_t b;
            asm volatile("ld.global.cv.u8 %0, [%1];" : "=r"(b) : "l"(src + i) : "memory");
            dst[i] = uint8_t(b);
        }
    }
}

// Stride across ctrl.count slots using all kLocalReadWarps warps in the CTA.
// Supports three dispatch modes:
// - ctrl.mcst_copy != 0: post-fence sweep of slots still Pending (marks Success after copy).
// - Pipelined: copy the compact ready-slot list in ctrl.slots[0..count).
// - Fused (!Pipelined): copy slots not yet marked completed in the seen bitmap.
template <bool Pipelined>
__device__ inline void copy_slots(DeviceLink* q, const Lanes& lanes, LocalReadControl& ctrl,
                                  const uint32_t* seen) {
    const unsigned warp = threadIdx.x / 32;
    const bool skip_completed = !Pipelined && !ctrl.mcst_copy && ctrl.completed != 0;
    for (unsigned i = warp; i < ctrl.count; i += kLocalReadWarps) {
        if (ctrl.mcst_copy) {
            if (ctrl.results[i].code != IoCode::Pending)
                continue;
        } else if (skip_completed && (seen[i / 32] & (1u << (i % 32)))) {
            continue;
        }
        const uint32_t slot = (Pipelined && !ctrl.mcst_copy) ? ctrl.slots[i] : i;
        copy_page_cv(lanes, ctrl.requests[slot].address, slot_address(q, slot));
        sync(lanes);
        if (ctrl.mcst_copy && !lanes.rank)
            ctrl.results[slot] = {IoCode::Success};
    }
}

// Worker loop executed by warps 1..15 for the lifetime of finish().
// Waits for warp 0 to publish a copy batch on barrier 1, executes copy_slots,
// signals completion on barrier 2, and exits once warp 0 publishes count == 0.
template <bool Pipelined>
__device__ inline void local_read_worker(DeviceLink* q, LocalReadControl& ctrl, const uint32_t* seen) {
    const auto lanes = group();
    for (;;) {
        read_barrier<1>(); // The owner publishes the next copy count, or zero to stop.
        if (!ctrl.count)
            return;
        copy_slots<Pipelined>(q, lanes, ctrl, seen);
        read_barrier<2>(); // Every destination is ready before the owner publishes success.
    }
}

// Called by warp 0 (owner) to publish a copy batch into ctrl, release worker warps,
// participate in copying as warp 0, and wait until all warps finish before returning.
template <bool Pipelined>
__device__ inline void dispatch_slots(DeviceLink* q, const Lanes& lanes, LocalReadControl& ctrl,
                                      const IoRequest* req, unsigned count, const uint32_t* seen = nullptr,
                                      unsigned completed = 0, IoStatus* results = nullptr,
                                      uint32_t mcst_copy = 0) {
    if (!lanes.rank) {
        ctrl.count = count;
        ctrl.completed = completed;
        ctrl.mcst_copy = mcst_copy;
        ctrl.requests = req;
        ctrl.results = results;
        q->statistics.data_reads += count - completed;
    }
    read_barrier<1>();
    copy_slots<Pipelined>(q, lanes, ctrl, seen);
    read_barrier<2>();
}

// System-scope acquire load of the upper 64 bits of an NVMe CQE
// (bits 15:0 SQHD, 31:16 SQID, 47:32 CID, 63:48 Status/Phase).
__device__ inline uint64_t acquire_cqe_word(const nvme::Completion* cqe) {
    uint64_t entry;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                 : "=l"(entry)
                 : "l"(reinterpret_cast<const uint64_t*>(cqe) + 1)
                 : "memory");
    return entry;
}

// Standard-range reserved NVM I/O opcode (outside 0x80..0xFF vendor-specific).
// Fetching the 64 B SQE from GPU BAR1 flushes all prior SSD->HBM data writes,
// and front-end decode rejects 0x7F with SCT=0/SC=0x01 without touching FTL/cache.
inline constexpr uint8_t kMcstFenceOpcode = 0x7F;
inline constexpr uint16_t kStatusInvalidOpcode = 0x0001; // SCT=0 (Generic), SC=0x01
inline constexpr uint16_t kStatusCodeMask = 0x07FF;      // SCT (10:8) | SC (7:0) after phase shift

// Execute one wave-level MCST fence on warp 0 after all data CQEs have arrived.
// When a full wave (depth - 1) filled the CQ, rings CQ head doorbell first so the
// fence CQE has a free slot. Submits one 0x7F SQE in HBM SQ and polls until its
// matching SC=0x01 CQE arrives (proving the SSD fetched the SQE from GPU BAR1 and
// flushed all prior SSD->HBM posted writes) or returns false on timeout/mismatch.
__device__ inline bool local_mcst_fence(DeviceLink* q, const Lanes& lanes, uint64_t deadline_ns,
                                        uint32_t wave_count) {
    auto& state = q->state.nvme;
    const auto& nv = q->remote.nvme;
    const uint32_t depth = nv.depth;
    if (wave_count >= depth - 1) {
        if (!lanes.rank) {
            nvme_doorbell(q->remote.memory.cqdb.addr, state.cq_head);
            ++q->statistics.cq_doorbells;
        }
        sync(lanes);
    }
    const uint16_t fence_cid = state.next_cid;
    const uint32_t sq_pos = state.sq_tail;
    const uint32_t new_tail = nvme::ring_advance(sq_pos, 1, depth);
    if (!lanes.rank) {
        auto* sq = reinterpret_cast<nvme::Command*>(q->remote.memory.sq.addr);
        nvme::Command cmd{};
        cmd.opcode = kMcstFenceOpcode;
        cmd.cid = fence_cid;
        cmd.nsid = nv.nsid;
        sq[sq_pos] = cmd;
        state.next_cid = nvme::advance_cid(fence_cid, 1);
        state.sq_tail = new_tail;
        nvme_doorbell(q->remote.memory.sqdb.addr, new_tail);
        ++q->statistics.sq_doorbells;
    }
    sync(lanes);

    const auto* cq = reinterpret_cast<const nvme::Completion*>(q->remote.memory.cq.addr);
    const uint32_t head = state.cq_head, phase = state.cq_phase;
    int ok = 0;
    for (;;) {
        if (bcast(lanes, now_ns()) > deadline_ns)
            return false;
        int ready_flag = 0;
        if (!lanes.rank) {
            const uint64_t entry = acquire_cqe_word(cq + head);
            const uint32_t status = uint32_t(entry >> 48);
            if ((status & 1u) == phase) {
                ready_flag = 1;
                const uint16_t sqid = uint16_t(entry >> 16);
                const uint16_t cid = uint16_t(entry >> 32);
                const uint32_t sc = (status >> 1) & kStatusCodeMask;
                ok = (sqid == nv.qid && cid == fence_cid && sc == kStatusInvalidOpcode) ? 1 : 0;
                state.cq_head = nvme::ring_advance(head, 1, depth);
                state.cq_phase = phase ^ (head + 1 >= depth);
                ++q->statistics.cq_reads;
            }
        }
        if (bcast(lanes, ready_flag))
            return bcast(lanes, ok) != 0;
    }
}

// Complete one submitted local NVMe wave on warp 0.
// - Writes and non-MCST reads (mapped host DRAM staging) copy/complete as CQEs arrive.
// - HBM reads with q->mcst != 0 drain all wave CQEs first (leaving successful slots
//   Pending), run one local_mcst_fence() to flush GPU BAR1 inbound writes, then dispatch
//   all 16 warps once to copy successful pages and publish IoCode::Success.
template <bool Pipelined>
__device__ inline WaveResult finish_local(DeviceLink* q, const Lanes& lanes, const SubmitState& wave,
                                          const IoRequest* req, IoStatus* results, uint32_t* seen) {
    LocalReadControl& ctrl = local_read_scratch();
    const bool read = wave.op == Operation::Read;
    const bool mcst_read = read && q->mcst != 0;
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
            return acquire_cqe_word(cq + nvme::ring_advance(head, pos, q->remote.nvme.depth));
        };
        if (!Pipelined && read && !mcst_read) {
            for (uint32_t i = lanes.rank; i < wave.count - completed; i += lanes.size)
                snapshot[i] = acquire_cqe(i);
            dispatch_slots<false>(q, lanes, ctrl, req, wave.count, seen, completed);
        }
        auto load = [&](uint32_t pos) {
            return (!Pipelined && read && !mcst_read) ? snapshot[pos] : acquire_cqe(pos);
        };
        auto complete = [&](uint32_t slot, bool success) {
            if (mcst_read)
                return; // Keep successful slots Pending until after the wave MCST fence + copy.
            if (Pipelined && read) {
                const unsigned ready = __ballot_sync(lanes.mask, success);
                if (ready) {
                    if (success)
                        ctrl.slots[__popc(ready & ((1u << lanes.rank) - 1))] = slot;
                    dispatch_slots<true>(q, lanes, ctrl, req, __popc(ready));
                }
            }
            if (success)
                results[slot] = {IoCode::Success};
        };
        if (!consume_cq(q, lanes, wave, seen, results, completed, errors, load, complete))
            return WaveResult::TransportError;
    }
    if (mcst_read && errors < wave.count) {
        if (!local_mcst_fence(q, lanes, wave.deadline_ns, wave.count))
            return WaveResult::TransportError;
        dispatch_slots<Pipelined>(q, lanes, ctrl, req, wave.count, seen, errors, results, 1u);
    }
    if (!lanes.rank) {
        nvme_doorbell(q->remote.memory.cqdb.addr, q->state.nvme.cq_head);
        ++q->statistics.cq_doorbells;
    }
    sync(lanes);
    return errors ? WaveResult::NvmeError : WaveResult::Success;
}
} // namespace mflashkv::cuda::detail

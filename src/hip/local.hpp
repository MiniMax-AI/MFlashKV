#pragma once
// Device-side transport of a local link: the lanes own one NVMe queue pair of a
// target on the same host. The SQ, the CQ, the DRAM staging slots and the SSD's
// doorbell page are target memory mapped into the GPU's address space.
#include "lanes.hpp"
#include "mflashkv/hip_link.hpp"

namespace mflashkv::hip::detail {
// Lanes of a finish block once the process has opened a local link: 16 groups of
// kLanes, each copying one staging slot at a time.
inline constexpr uint32_t kFinishLanes = 16 * kLanes;
__device__ inline uint8_t* slot_address(const DeviceLink* q, uint32_t slot) {
    return reinterpret_cast<uint8_t*>(q->remote.memory.data.addr) + size_t(slot) * kBlockBytes;
}
// All lanes call this together. The application page can begin at any byte address.
// A load from a staging slot is a round trip to host memory, so a lane issues all
// of its loads before it waits for any: the round trips of one page then overlap.
__device__ inline void copy_page(const Lanes& L, uint8_t* dst, const uint8_t* src) {
    constexpr uint32_t kWords = kBlockBytes / sizeof(uint64_t), kPerLane = kWords / kLanes;
    if (((uintptr_t(dst) | uintptr_t(src)) & (alignof(uint64_t) - 1)) != 0) {
        for (uint32_t i = L.rank; i < kBlockBytes; i += L.size)
            dst[i] = src[i];
    } else if (L.size == kLanes) {
        const auto* from = reinterpret_cast<const uint64_t*>(src) + L.rank;
        auto* to = reinterpret_cast<uint64_t*>(dst) + L.rank;
        uint64_t word[kPerLane];
#pragma unroll
        for (uint32_t k = 0; k < kPerLane; ++k)
            word[k] = from[k * kLanes];
#pragma unroll
        for (uint32_t k = 0; k < kPerLane; ++k)
            to[k * kLanes] = word[k];
    } else {
        for (uint32_t i = L.rank; i < kWords; i += L.size)
            reinterpret_cast<uint64_t*>(dst)[i] = reinterpret_cast<const uint64_t*>(src)[i];
    }
}
// Leader only, after the SQ and data stores (or CQ reads) of every lane.
__device__ inline void nvme_doorbell(uint64_t addr, uint32_t value) {
    __threadfence_system();
    __hip_atomic_store(reinterpret_cast<uint32_t*>(addr), value, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}
// The half of a CQE that carries SQ head, SQ ID, CID and status, as the SSD last wrote it.
__device__ inline uint64_t cqe_word(const nvme::Completion* cqe) {
    return __hip_atomic_load(reinterpret_cast<const uint64_t*>(cqe) + 1, __ATOMIC_ACQUIRE,
                             __HIP_MEMORY_SCOPE_SYSTEM);
}

// Request i of a wave uses staging slot i. On rejection no command has been written.
__device__ inline bool submit_local(DeviceLink* q, const Lanes& L, Operation op, const IoRequest* req,
                                    uint32_t n, IoStatus* results) {
    const auto& nv = q->remote.nvme;
    bool bad = false;
    for (uint32_t i = L.rank; i < n; i += L.size)
        bad |= req[i].block_id >= nv.block_count;
    if (any(L, bad) || q->state.fault)
        return false;
    const bool write = op == Operation::Write;
    if (write)
        for (uint32_t i = 0; i < n; ++i)
            copy_page(L, slot_address(q, i), req[i].address);
    auto* sq = reinterpret_cast<nvme::Command*>(q->remote.memory.sq.addr);
    const uint32_t sq_tail = q->state.nvme.sq_tail;
    const uint16_t cid = q->state.nvme.next_cid;
    for (uint32_t i = L.rank; i < n; i += L.size) {
        nvme::Command cmd{};
        nvme::fill_rw(cmd, write ? nvme::kWrite : nvme::kRead, nvme::advance_cid(cid, i), nv.nsid,
                      q->remote.memory.data_dma[i], nv.first_block + req[i].block_id, kBlockBytes / nv.lba_bytes);
        sq[nvme::ring_advance(sq_tail, i, nv.depth)] = cmd;
        results[i] = {IoCode::Pending, 0, 0, 0};
    }
    sync();
    if (!L.rank) {
        const uint32_t tail = nvme::ring_advance(sq_tail, n, nv.depth);
        nvme_doorbell(q->remote.memory.sqdb.addr, tail);
        q->state.nvme.next_cid = nvme::advance_cid(cid, n);
        q->state.nvme.sq_tail = tail;
        q->state.submit = {n, cid, op, now_ns(q->wall_clock_hz) + q->timeout_ns};
        q->statistics.nvme_submitted += n;
        ++q->statistics.sq_doorbells;
        ++q->statistics.batches;
    }
    sync();
    return true;
}

// The lanes scan the completion queue together; CIDs, including wrapped ones,
// identify request slots independently of completion order. The SSD has
// finished a request's DMA before it posts the CQE, so a read's slot is copied
// to the application page once its CQE reports success.
__device__ inline WaveResult finish_local(DeviceLink* q, const Lanes& L, const SubmitState& wave,
                                          const IoRequest* req, IoStatus* results, uint32_t* seen) {
    const auto& nv = q->remote.nvme;
    const auto* cq = reinterpret_cast<const nvme::Completion*>(q->remote.memory.cq.addr);
    const uint32_t depth = nv.depth;
    const bool read = wave.op == Operation::Read;
    for (uint32_t i = L.rank; i < (wave.count + 31) / 32; i += L.size)
        seen[i] = 0;
    if (!L.rank)
        L.shared->errors = 0;
    sync();
    uint32_t completed = 0;
    while (completed < wave.count) {
        if (bcast(L, now_ns(q->wall_clock_hz)) > wave.deadline_ns)
            return WaveResult::TransportError;
        const uint32_t span = wave.count - completed;
        const uint32_t head = q->state.nvme.cq_head, phase = q->state.nvme.cq_phase;
        if (!L.rank) {
            L.shared->prefix = span;
            ++q->statistics.cq_reads;
        }
        sync();
        // New entries end at the first one whose phase tag is still the old one.
        uint32_t stale = span;
        for (uint32_t pos = L.rank; pos < span; pos += L.size) {
            const uint32_t status = uint32_t(cqe_word(cq + (head + pos) % depth) >> 48);
            if ((status & 1u) != (phase ^ (head + pos >= depth))) {
                stale = pos;
                break;
            }
        }
        atomicMin(&L.shared->prefix, stale);
        sync();
        const uint32_t prefix = L.shared->prefix;
        sync();
        bool bad = false;
        for (uint32_t pos = L.rank; pos < prefix; pos += L.size) {
            const uint64_t entry = cqe_word(cq + (head + pos) % depth);
            const uint32_t status = uint32_t(entry >> 48);
            const uint32_t i = nvme::cid_slot(uint16_t(entry >> 32), wave.base_cid);
            bad = uint16_t(entry >> 16) != nv.qid || uint16_t(entry) >= depth || i >= wave.count;
            if (!bad) {
                const uint32_t bit = 1u << (i % 32);
                bad = (atomicOr(&seen[i / 32], bit) & bit) != 0;
            }
            if (bad)
                break;
            if (status >> 1) {
                results[i] = {IoCode::NvmeError, uint8_t((status >> 9) & 7), uint8_t(status >> 1), 0};
                atomicAdd(&L.shared->errors, 1u);
            } else if (!read)
                results[i] = {IoCode::Success, 0, 0, 0};
        }
        if (any(L, bad))
            return WaveResult::TransportError;
        if (read) {
            // Each group of kLanes lanes copies one page at a time, so a block of
            // kFinishLanes copies kFinishLanes / kLanes pages at once.
            const uint32_t groups = L.size / kLanes;
            const Lanes page{L.rank % kLanes, kLanes, L.shared};
            for (uint32_t pos = L.rank / kLanes; pos < prefix; pos += groups) {
                const uint64_t entry = cqe_word(cq + (head + pos) % depth);
                if (uint32_t(entry >> 48) >> 1)
                    continue;
                const uint32_t i = nvme::cid_slot(uint16_t(entry >> 32), wave.base_cid);
                copy_page(page, req[i].address, slot_address(q, i));
                if (!page.rank)
                    results[i] = {IoCode::Success, 0, 0, 0};
            }
        }
        sync();
        if (!L.rank) {
            q->state.nvme.cq_head = nvme::ring_advance(head, prefix, depth);
            q->state.nvme.cq_phase = phase ^ (head + prefix >= depth);
            if (read)
                q->statistics.data_reads += prefix;
        }
        completed += prefix;
        sync();
    }
    if (!L.rank) {
        nvme_doorbell(q->remote.memory.cqdb.addr, q->state.nvme.cq_head);
        ++q->statistics.cq_doorbells;
    }
    sync();
    const uint32_t errors = L.shared->errors;
    sync();
    return errors ? WaveResult::NvmeError : WaveResult::Success;
}
} // namespace mflashkv::hip::detail

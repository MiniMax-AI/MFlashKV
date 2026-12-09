#pragma once
// Device-side transport of mflashkv::hip::direct: the lanes own one NVMe queue pair.
#include "lanes.hpp"
#include "mflashkv/hip_direct_link.hpp"
#include <nvme-ep.h>
#include <xio.h>

namespace mflashkv::hip::direct::detail {
using namespace mflashkv::hip::detail;

// Leader only. rocm-xio fences the stores that precede the doorbell.
__device__ inline void ring(const DeviceLink* q, uint32_t offset, uint32_t value) {
    xio::nvme_ep::nvmeDoorbellParams params{};
    params.doorbellOffset = offset;
    params.nvmeTargetBdf = q->doorbell.bdf;
    params.shadowBufferVirt = q->doorbell.bridge;
    params.nvmeBar0Gpu = q->doorbell.bar0;
    params.usePciMmioBridge = q->doorbell.use_bridge != 0;
    xio::nvme_ep::ringDoorbell(uint16_t(value), params, offset);
}
// The bus address of one 4 KiB page of a registration, or 0 when the request
// does not name such a page. rocm-xio maps a registration at one linear bus
// range, as its own PRP construction assumes.
__device__ inline uint64_t page_dma(const DeviceLink* q, const IoRequest& r) {
    if (r.lkey >= kMaxBuffers)
        return 0;
    const BufferMap m = q->buffers[r.lkey];
    const uint64_t address = uint64_t(uintptr_t(r.address)), base = uint64_t(uintptr_t(m.base));
    if (m.bytes < kBlockBytes || address < base || address - base > m.bytes - kBlockBytes)
        return 0;
    const uint64_t dma = m.dma + (address - base);
    return dma & (kBlockBytes - 1) ? 0 : dma;
}

// On rejection no command has been written. Write block uniqueness is a caller invariant.
__device__ inline bool submit_wave(DeviceLink* q, const Lanes& L, Operation op, const IoRequest* req,
                                   uint32_t n, IoStatus* results) {
    const auto& nvme = q->queue;
    bool bad = false;
    for (uint32_t i = L.rank; i < n; i += L.size)
        bad |= req[i].block_id >= nvme.block_count || !page_dma(q, req[i]);
    if (any(L, bad) || q->state.fault != Fault::None)
        return false;
    const uint32_t lbas = kBlockBytes / nvme.lba_bytes, sq_tail = q->state.nvme.sq_tail;
    const uint16_t cid = q->state.nvme.next_cid;
    const uint8_t opcode = op == Operation::Write ? nvme::kWrite : nvme::kRead;
    for (uint32_t i = L.rank; i < n; i += L.size) {
        nvme::Command cmd{};
        nvme::fill_rw(cmd, opcode, nvme::advance_cid(cid, i), nvme.nsid, page_dma(q, req[i]),
                      nvme.first_block + req[i].block_id, lbas);
        xio::XioComEnqueue<sizeof(nvme::Command)>(&cmd, &nvme.sq[(sq_tail + i) % nvme.depth]);
        results[i] = {IoCode::Pending, 0, 0, 0};
    }
    sync();
    if (!L.rank) {
        const uint32_t tail = nvme::ring_advance(sq_tail, n, nvme.depth);
        ring(q, q->doorbell.sq_offset, tail);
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

enum class WaveResult { Success, NvmeError, TransportError };

// The lanes scan the completion queue together; CIDs, including wrapped ones,
// identify request slots independently of completion order. The SSD has
// finished a request's DMA before it posts the CQE.
__device__ inline WaveResult finish_wave(DeviceLink* q, const Lanes& L, const SubmitState& wave,
                                         IoStatus* results, uint32_t* seen) {
    const auto& nvme = q->queue;
    const uint32_t depth = nvme.depth;
    for (uint32_t i = L.rank; i < (wave.count + 31) / 32; i += L.size)
        seen[i] = 0;
    if (!L.rank)
        L.shared->errors = 0;
    sync();
    uint32_t completed = 0;
    while (completed < wave.count) {
        if (bcast(L, now_ns(q->wall_clock_hz)) > wave.deadline_ns) {
            if (!L.rank)
                q->state.fault = Fault::Timeout;
            return WaveResult::TransportError;
        }
        const uint32_t span = wave.count - completed;
        const uint32_t head = q->state.nvme.cq_head, phase = q->state.nvme.cq_phase;
        if (!L.rank) {
            L.shared->prefix = span;
            ++q->statistics.cq_polls;
        }
        sync();
        // New entries end at the first one whose phase tag is still the old one.
        uint32_t stale = span;
        for (uint32_t pos = L.rank; pos < span; pos += L.size) {
            nvme::Completion cqe;
            xio::XioComDequeue<sizeof(nvme::Completion)>(&nvme.cq[(head + pos) % depth], &cqe);
            if ((cqe.status & 1u) != (phase ^ (head + pos >= depth))) {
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
            nvme::Completion cqe;
            xio::XioComDequeue<sizeof(nvme::Completion)>(&nvme.cq[(head + pos) % depth], &cqe);
            const uint32_t i = nvme::cid_slot(cqe.cid, wave.base_cid);
            bad = cqe.sq_id != nvme.qid || cqe.sq_head >= depth || i >= wave.count;
            const uint32_t bit = 1u << (i % 32);
            bad = bad || (atomicOr(&seen[i / 32], bit) & bit) != 0;
            if (bad) {
                q->state.rejected = cqe; // any one rejected entry serves as the record
                break;
            }
            if (cqe.status >> 1) {
                results[i] = {IoCode::NvmeError, uint8_t((cqe.status >> 9) & 7), uint8_t(cqe.status >> 1), 0};
                atomicAdd(&L.shared->errors, 1u);
            } else
                results[i] = {IoCode::Success, 0, 0, 0};
        }
        if (any(L, bad)) {
            if (!L.rank)
                q->state.fault = Fault::InvalidCompletion;
            return WaveResult::TransportError;
        }
        if (!L.rank && prefix) {
            q->state.nvme.cq_head = nvme::ring_advance(head, prefix, depth);
            q->state.nvme.cq_phase = phase ^ (head + prefix >= depth);
            ring(q, q->doorbell.cq_offset, q->state.nvme.cq_head);
            ++q->statistics.cq_doorbells;
        }
        completed += prefix;
        sync();
    }
    const uint32_t errors = L.shared->errors;
    sync();
    return errors ? WaveResult::NvmeError : WaveResult::Success;
}
} // namespace mflashkv::hip::direct::detail

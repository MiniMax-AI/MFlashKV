#pragma once
#include "efa.cuh"

// Wave protocol over SRD. SRD may deliver and complete WQEs in any order, so
// every dependency is either drained explicitly or validated by the target
// relay (both CID copies of each command record before it is forwarded). Completions come back
// as target-initiated RDMA writes with immediate data; see efa_uapi.h.
namespace mflashkv::efa::detail {

// Write payload must be in the target slots before the NVMe command can be
// fetched, so writes drain their page WQEs before publishing commands.
__device__ inline bool push_pages(DeviceLink* q, const Lanes& L, const IoRequest* req, uint32_t n,
                                  uint64_t deadline) {
    uint32_t i = 0;
    while (i < n) {
        if (!L.rank)
            for (uint32_t room = sq_free(q); i < n && room; ++i, --room)
                post(q, kRdmaWrite, q->memory.data.addr + uint64_t(i) * kBlockBytes, q->memory.data.rkey,
                     req[i].address, req[i].lkey, kBlockBytes);
        i = bcast(L, int(i));
        if (!drain(q, L, deadline))
            return false;
    }
    return true;
}

// On rejection no command has been published.
__device__ inline bool submit_wave(DeviceLink* q, const Lanes& L, Operation op, const IoRequest* req,
                                   uint32_t n, IoStatus* results) {
    const bool write = op == Operation::Write;
    bool bad = false;
    for (uint32_t i = L.rank; i < n; i += L.size)
        bad |= req[i].block_id >= q->nvme.block_count;
    if (__any_sync(L.mask, bad) || q->state.fault)
        return false;
    const uint64_t deadline = now_ns() + q->timeout_ns;
    if (write && !push_pages(q, L, req, n, deadline)) {
        if (!L.rank)
            q->state.fault = 1;
        sync(L);
        return false;
    }
    const auto& nvme = q->nvme;
    const uint32_t tail = q->state.nvme.sq_tail;
    const uint32_t lbas = kBlockBytes / nvme.lba_bytes;
    const uint16_t cid = q->state.nvme.next_cid;
    auto* storage = q->storage;
    for (uint32_t i = L.rank; i < n; i += L.size) {
        const uint16_t c = nvme::advance_cid(cid, i);
        nvme::Command cmd{};
        nvme::fill_rw(cmd, write ? nvme::kWrite : nvme::kRead, c, nvme.nsid, q->memory.data_dma[i],
                      nvme.first_block + req[i].block_id, lbas);
        auto& record = reinterpret_cast<mflashkv_efa_command&>(cmd);
        record.route_addr = write ? reinterpret_cast<uint64_t>(&storage->write_ack)
                                  : reinterpret_cast<uint64_t>(req[i].address);
        record.route_key = write ? q->storage_key : req[i].lkey;
        record.slot = i;
        record.cid_check = c;
        reinterpret_cast<nvme::Command&>(storage->commands[i]) = cmd;
        results[i] = {IoCode::Pending, 0, 0, 0};
    }
    // GPU stores to the staging page must reach memory before the EFA reads it.
    __threadfence_system();
    sync(L);
    if (!L.rank) {
        // One write per wave (two at the ring wrap). The relay forwards each
        // record once both of its CID copies match, so no tail is published.
        const auto& ring = q->memory.cmd;
        const uint32_t first = min(n, nvme.depth - tail);
        post(q, kRdmaWrite, ring.addr + uint64_t(tail) * 64, ring.rkey, storage->commands, q->storage_key,
             first * 64);
        if (first < n)
            post(q, kRdmaWrite, ring.addr, ring.rkey, storage->commands + first, q->storage_key,
                 (n - first) * 64);
        q->state.nvme.next_cid = nvme::advance_cid(cid, n);
        q->state.nvme.sq_tail = nvme::ring_advance(tail, n, nvme.depth);
        q->state.submit = {n, cid, op, now_ns() + q->timeout_ns};
        q->statistics.nvme_submitted += n;
        ++q->statistics.batches;
    }
    sync(L);
    return true;
}

enum class WaveResult { Success, NvmeError, TransportError };

// Consumes the wave's pushed completions from the local receive CQ. A read's
// data is in place once its completion is visible (write-with-immediate).
__device__ inline WaveResult finish_wave(DeviceLink* q, const Lanes& L, const SubmitState& wave,
                                         IoStatus* results, uint32_t* seen) {
    for (uint32_t i = L.rank; i < (wave.count + 31) / 32; i += L.size)
        seen[i] = 0;
    sync(L);
    const auto& n = q->nic;
    uint32_t completed = 0, errors = 0;
    while (completed < wave.count) {
        const uint32_t ci = q->state.nic.rx_ci, span = min(wave.count - completed, L.size);
        const uint32_t pos = ci + L.rank;
        uint4 cqe{};
        if (L.rank < span)
            cqe = load_rx_cqe(n.rx_ring + size_t(pos & (n.rx_entries - 1)) * n.rx_entry_size);
        const uint32_t nic_status = (cqe.x >> 16) & 0xff;
        const bool here = L.rank < span && ((cqe.x >> 24) & 1) == (((pos / n.rx_entries) & 1) ^ 1);
        const unsigned live = __ballot_sync(L.mask, here);
        const unsigned prefix = ~live ? __ffs(~live) - 1 : 32u;
        if (!prefix) {
            if (bcast(L, now_ns()) > wave.deadline_ns) {
                if (!L.rank)
                    q->state.nic_error = 0xffff;
                return WaveResult::TransportError;
            }
            continue;
        }
        const bool take = L.rank < prefix;
        bool bad = false;
        uint32_t nvme_status = 0;
        if (take) {
            const uint32_t imm = cqe.w;
            const uint32_t i = nvme::cid_slot(uint16_t(imm), wave.base_cid);
            nvme_status = imm >> 16;
            bad = nic_status != 0 || i >= wave.count;
            if (!bad) {
                const uint32_t bit = 1u << (i % 32);
                bad = (atomicOr(&seen[i / 32], bit) & bit) != 0;
            }
            if (!bad)
                results[i] = nvme_status ? IoStatus{IoCode::NvmeError, uint8_t((nvme_status >> 8) & 7),
                                                    uint8_t(nvme_status), 0}
                                         : IoStatus{IoCode::Success, 0, 0, 0};
            if (nic_status && !q->state.nic_error)
                q->state.nic_error = nic_status;
        }
        if (__any_sync(L.mask, bad)) {
            sync(L); // results[] written above are read by other lanes in finish()
            return WaveResult::TransportError;
        }
        errors += __popc(__ballot_sync(L.mask, take && nvme_status));
        completed += prefix;
        sync(L);
        if (!L.rank) {
            q->state.nic.rx_ci = ci + prefix;
            q->statistics.completions += prefix;
        }
        sync(L);
    }
    // Retire this wave's submit chain from the send CQ.
    if (!drain(q, L, wave.deadline_ns))
        return WaveResult::TransportError;
    return errors ? WaveResult::NvmeError : WaveResult::Success;
}
} // namespace mflashkv::efa::detail

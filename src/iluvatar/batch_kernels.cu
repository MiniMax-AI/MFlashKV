#include "mflashkv/iluvatar.hpp"
#include "mlx5_device.cuh"
#include <cuda_runtime.h>

namespace mflashkv::iluvatar {
namespace detail {

__device__ inline uint32_t scatter_blocks(uint32_t n) {
    const uint32_t full = n / kReadSge, tail = n % kReadSge;
    return full * ((2 + kReadSge + 3) / 4) + (tail ? (2 + tail + 3) / 4 : 0);
}

__device__ inline void scatter_pages(DeviceLink* q, const CtaGroup& g, const IoRequest* req, uint32_t begin,
                                     uint32_t end, bool write) {
    uint64_t pi = q->state.nic.sq_reclaim_index + q->state.nic.sq_pending_blocks;
    for (uint32_t j = begin; j < end; j += kReadSge) {
        const uint32_t n = min(kReadSge, end - j);
        pi += prepare_sgl(g, q, pi, req, j, n, !write && j + n == end, write, !write && j == begin);
    }
    cta_sync();
    if (g.rank == 0) {
        q->state.nic.sq_pending_blocks = uint32_t(pi - q->state.nic.sq_reclaim_index);
        if (!write)
            q->statistics.data_reads += end - begin;
    }
    cta_sync();
}

__device__ inline bool submit_wave(DeviceLink* q, const CtaGroup& g, Operation op, const IoRequest* req,
                                   uint32_t n, IoStatus* results) {
    const bool write = op == Operation::Write;
    bool bad = false, contiguous = true;
    for (uint32_t i = g.rank; i < n; i += g.size) {
        bad |= req[i].block_id >= q->remote.nvme.block_count;
        if (write)
            contiguous &= req[i].lkey == req[0].lkey &&
                          uintptr_t(req[i].address) - uintptr_t(req[0].address) == uint64_t(i) * kBlockBytes;
    }
    if (cta_any(g, bad) || q->state.fault)
        return false;
    contiguous = write && cta_all(g, contiguous);

    const auto& nvme = q->remote.nvme;
    const auto* nic = q->remote.nic;
    const auto& state = q->state.nvme;
    const uint32_t first = min(n, nvme.depth - state.sq_tail);
    const uint32_t sq_writes = 1 + (first < n), cq_reads = 1 + (n > nvme.depth - state.cq_head);
    const uint32_t required = sq_writes + 2 + cq_reads + (contiguous ? 1 : scatter_blocks(n));
    if (required + q->state.nic.sq_pending_blocks > min(nic->sq_wqe_num, nic->cq_cqe_num))
        return false;

    if (contiguous)
        enqueue(q, g, true, q->remote.memory.data, 0, req[0].address, req[0].lkey, n * kBlockBytes, false);
    else if (write)
        scatter_pages(q, g, req, 0, n, true);

    const uint32_t lbas = kBlockBytes / nvme.lba_bytes;
    const uint16_t cid = state.next_cid;
    for (uint32_t i = g.rank; i < n; i += g.size) {
        nvme::Command cmd{};
        nvme::fill_rw(cmd, write ? nvme::kWrite : nvme::kRead, nvme::advance_cid(cid, i), nvme.nsid,
                      q->remote.memory.data_dma[i], nvme.first_block + req[i].block_id, lbas);
        q->local.storage->nvme_sq_staging[i] = cmd;
        results[i] = {IoCode::Pending, 0, 0, 0};
    }
    const uint32_t tail = nvme::ring_advance(state.sq_tail, n, nvme.depth);
    if (g.rank == 0)
        q->local.storage->sq_doorbell_value = tail;
    cta_sync();

    auto* sq = reinterpret_cast<unsigned char*>(q->local.storage->nvme_sq_staging);
    publish_nvme_sq(q, g, sq, n, first);

    if (g.rank == 0) {
        q->state.nvme.next_cid = nvme::advance_cid(cid, n);
        q->state.nvme.sq_tail = tail;
        q->state.submit = {n, cid, op, now_ns(q) + q->timeout_ns};
        q->statistics.nvme_submitted += n;
        ++q->statistics.sq_doorbells;
        ++q->statistics.batches;
    }
    cta_sync();
    return true;
}

__device__ inline bool await_nic(DeviceLink* q, const CtaGroup& g, uint64_t deadline) {
    int rc;
    do {
        if (cta_bcast_u64(g, now_ns(q)) > deadline)
            return false;
        rc = poll_nic_once(q, g);
    } while (rc == EBUSY);
    return rc == 0;
}

__device__ inline bool consume_cq(DeviceLink* q, const CtaGroup& g, const SubmitState& wave, uint32_t* seen,
                                  IoStatus* results, bool pipelined, uint32_t& completed, uint32_t& errors) {
    auto& state = q->state.nvme;
    const uint32_t depth = q->remote.nvme.depth, head = state.cq_head, phase = state.cq_phase;
    const auto* snapshot = q->local.storage->nvme_cq_snapshot;
    uint32_t advance = 0;
    const uint32_t span = wave.count - completed;
    for (uint32_t round = 0; round < span; round += g.size) {
        const uint32_t pos = round + g.rank;
        uint64_t cqe = 0;
        if (pos < span)
            cqe = *reinterpret_cast<const volatile uint64_t*>(reinterpret_cast<const char*>(snapshot + pos) +
                                                              8);
        const uint32_t status = uint32_t(cqe >> 48);
        const uint32_t live =
            cta_ballot(g, pos < span && (status & 1u) == (phase ^ (head + pos >= depth ? 1u : 0u)));
        const uint32_t prefix = ~live ? uint32_t(__ffs(~live) - 1) : 32u;
        const bool take = g.rank < prefix;
        const uint32_t i = nvme::cid_slot(uint16_t(cqe >> 32), wave.base_cid);
        bool bad =
            take && (uint16_t(cqe >> 16) != q->remote.nvme.qid || uint16_t(cqe) >= depth || i >= wave.count);
        if (take && !bad) {
            const uint32_t bit = 1u << (i % 32);
            bad = (atomicOr(&seen[i / 32], bit) & bit) != 0;
        }
        if (cta_any(g, bad))
            return false;
        if (take) {
            if (status >> 1)
                results[i] = {IoCode::NvmeError, uint8_t((status >> 9) & 7), uint8_t(status >> 1), 0};
            else if (!pipelined)
                results[i] = {IoCode::Success, 0, 0, 0};
        }
        errors += uint32_t(__popc(cta_ballot(g, take && (status >> 1))));
        advance += prefix;
        if (prefix < g.size)
            break;
    }
    completed += advance;
    cta_sync();
    if (g.rank == 0) {
        state.cq_head = nvme::ring_advance(head, advance, depth);
        state.cq_phase = phase ^ (head + advance >= depth ? 1u : 0u);
    }
    cta_sync();
    return true;
}

__device__ inline bool ready(const uint32_t* seen, const IoStatus* results, uint32_t i) {
    return (seen[i / 32] & (1u << (i % 32))) && results[i].code == IoCode::Pending;
}

__device__ inline bool fetch_ready(DeviceLink* q, const CtaGroup& g, const SubmitState& wave,
                                   const IoRequest* req, IoStatus* results, const uint32_t* seen) {
    const auto* nic = q->remote.nic;
    const uint32_t room = min(nic->sq_wqe_num, nic->cq_cqe_num);
    uint32_t i = 0;
    while (i < wave.count && !ready(seen, results, i))
        ++i;
    while (i < wave.count) {
        const uint32_t begin = i, budget = room - q->state.nic.sq_pending_blocks;
        uint32_t used = 0, pages = 0;
        uint64_t pi = q->state.nic.sq_reclaim_index + q->state.nic.sq_pending_blocks;
        do {
            const uint32_t limit = min(kReadSge, (budget - used) * 4 - 2);
            const uint32_t first = i++;
            while (i < wave.count && i - first < limit && ready(seen, results, i))
                ++i;
            const uint32_t n = i - first;
            while (i < wave.count && !ready(seen, results, i))
                ++i;
            used += prepare_sgl(g, q, pi + used, req, first, n,
                                i == wave.count || used + scatter_blocks(n) == budget, false);
            pages += n;
        } while (i < wave.count && used < budget);
        cta_sync();
        if (g.rank == 0) {
            q->state.nic.sq_pending_blocks += used;
            q->statistics.data_reads += pages;
        }
        ring(q, g);
        if (!await_nic(q, g, wave.deadline_ns))
            return false;
        for (uint32_t j = begin + g.rank; j < i; j += g.size)
            if (ready(seen, results, j))
                results[j] = {IoCode::Success, 0, 0, 0};
        cta_sync();
    }
    return true;
}

enum class WaveResult { Success, NvmeError, TransportError };

template <bool Pipelined>
__device__ inline WaveResult finish_wave(DeviceLink* q, const CtaGroup& g, const SubmitState& wave,
                                         const IoRequest* req, IoStatus* results, uint32_t* seen) {
    const bool read = wave.op == Operation::Read, pipelined = Pipelined && read;
    for (uint32_t i = g.rank; i < (wave.count + 31) / 32; i += g.size)
        seen[i] = 0;
    cta_sync();
    uint32_t completed = 0, errors = 0;
    while (completed < wave.count) {
        if (cta_bcast_u64(g, now_ns(q)) > wave.deadline_ns)
            return WaveResult::TransportError;
        const uint32_t span = wave.count - completed, head = q->state.nvme.cq_head;
        const uint32_t first = min(span, q->remote.nvme.depth - head);
        auto* cq = reinterpret_cast<char*>(q->local.storage->nvme_cq_snapshot);
        const bool cq_only = !read || pipelined;
        enqueue(q, g, false, q->remote.memory.cq, head * 16, cq, q->local.lkey, first * 16,
                cq_only && first == span);
        if (first < span)
            enqueue(q, g, false, q->remote.memory.cq, 0, cq + first * 16, q->local.lkey, (span - first) * 16,
                    cq_only);
        cta_sync();
        if (!cq_only) {
            uint32_t begin = 0, end = wave.count;
            if (completed) {
                begin = wave.count;
                end = 0;
                for (uint32_t j = 0; j < wave.count; j += g.size) {
                    const uint32_t i = j + g.rank;
                    const uint32_t pending =
                        cta_ballot(g, i < wave.count && results[i].code == IoCode::Pending);
                    if (pending) {
                        begin = min(begin, j + uint32_t(__ffs(pending) - 1));
                        end = max(end, j + uint32_t(32 - __clz(pending)));
                    }
                }
            }
            scatter_pages(q, g, req, begin, end, false);
        }
        if (g.rank == 0)
            ++q->statistics.cq_reads;
        ring(q, g);
        if (!await_nic(q, g, wave.deadline_ns) ||
            !consume_cq(q, g, wave, seen, results, pipelined, completed, errors))
            return WaveResult::TransportError;
        if (pipelined && !fetch_ready(q, g, wave, req, results, seen))
            return WaveResult::TransportError;
    }
    const auto* nic = q->remote.nic;
    const bool ack =
        errors == wave.count || min(nic->sq_wqe_num, nic->cq_cqe_num) <= q->state.nic.sq_pending_blocks;
    if (g.rank == 0) {
        q->local.storage->cq_doorbell_value = q->state.nvme.cq_head;
        ++q->statistics.cq_doorbells;
    }
    enqueue(q, g, true, q->remote.memory.cqdb, 0, &q->local.storage->cq_doorbell_value, q->local.lkey, 4,
            ack);
    ring(q, g);
    if (ack && !await_nic(q, g, wave.deadline_ns))
        return WaveResult::TransportError;
    return errors ? WaveResult::NvmeError : WaveResult::Success;
}

} // namespace detail

namespace {

__global__ void issue_kernel(const IoBatch* batches, Operation op) {
    __shared__ uint32_t s_u32[1];
    __shared__ uint64_t s_u64[1];
    const detail::CtaGroup g{threadIdx.x, blockDim.x, s_u32, s_u64};
    const auto b = batches[blockIdx.x];
    auto* q = static_cast<DeviceLink*>(b.link);
    const uint32_t count = *b.requests.count;
    const uint32_t wave = nvme::wave_size(count, q->remote.nvme.depth);
    if (g.rank == 0)
        q->state.submit.count = 0;
    detail::cta_sync();
    uint32_t issued = 0;
    if (wave && count <= b.requests.capacity &&
        detail::submit_wave(q, g, op, b.requests.items, wave, b.results))
        issued = wave;
    const auto code = q->state.fault ? IoCode::TransportError : IoCode::NotCompleted;
    for (size_t i = size_t(issued) + g.rank; i < min(count, b.requests.capacity); i += g.size)
        b.results[i] = {code, 0, 0, 0};
}

template <bool Pipelined> __global__ void finish_kernel(const IoBatch* batches) {
    __shared__ uint32_t s_u32[1];
    __shared__ uint64_t s_u64[1];
    __shared__ uint32_t seen[(kQueueDepth + 31) / 32];
    const detail::CtaGroup g{threadIdx.x, blockDim.x, s_u32, s_u64};
    const auto b = batches[blockIdx.x];
    auto* q = static_cast<DeviceLink*>(b.link);
    SubmitState wave = q->state.submit;
    if (!wave.count)
        return;
    const uint32_t total = *b.requests.count;
    uint32_t first = 0;
    for (;;) {
        auto* results = b.results + first;
        const auto status =
            detail::finish_wave<Pipelined>(q, g, wave, b.requests.items + first, results, seen);
        if (status == detail::WaveResult::TransportError) {
            if (g.rank == 0) {
                q->state.fault = 1;
                ++q->statistics.failures;
            }
            detail::cta_sync();
            for (uint32_t i = g.rank; i < wave.count; i += g.size)
                if (results[i].code == IoCode::Pending)
                    results[i] = {IoCode::TransportError, 0, 0, 0};
        }
        first += wave.count;
        if (status != detail::WaveResult::Success || first == total)
            break;
        const uint32_t next = nvme::wave_size(total - first, q->remote.nvme.depth);
        if (!detail::submit_wave(q, g, wave.op, b.requests.items + first, next, b.results + first))
            break;
        wave = q->state.submit;
    }
    if (g.rank == 0)
        q->state.submit.count = 0;
}

int launch_status(cudaError_t e) {
    if (e == cudaSuccess)
        return 0;
    return -EIO;
}

} // namespace

int submit_batches(const IoBatch* batches, uint32_t n, cudaStream_t stream, Operation op) {
    if (!n)
        return 0;
    if (!batches || (op != Operation::Read && op != Operation::Write))
        return -EINVAL;
    issue_kernel<<<n, detail::kCtaThreads, 0, stream>>>(batches, op);
    return launch_status(cudaGetLastError());
}

int finish_batches(const IoBatch* batches, uint32_t n, cudaStream_t stream, ReadPolicy policy) {
    if (!n)
        return 0;
    if (!batches)
        return -EINVAL;
    switch (policy) {
    case ReadPolicy::Fused:
        finish_kernel<false><<<n, detail::kCtaThreads, 0, stream>>>(batches);
        break;
    case ReadPolicy::Pipelined:
        finish_kernel<true><<<n, detail::kCtaThreads, 0, stream>>>(batches);
        break;
    default:
        return -EINVAL;
    }
    return launch_status(cudaGetLastError());
}

} // namespace mflashkv::iluvatar

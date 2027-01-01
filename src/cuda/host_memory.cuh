#pragma once
#include "queue.cuh"

namespace mflashkv::detail {
// Host memory links have no queue: submit validates and claims the batch with the issue CTA, and finish moves
// every page with the whole CTA while the link's mapped DRAM is read or written over PCIe.
__device__ inline void issue_host_memory(const IoBatch& b, Operation op) {
    const IssueBlock lanes{threadIdx.x};
    auto* q = static_cast<DeviceLink*>(b.link);
    const uint32_t count = *b.requests.count;
    bool bad = count > b.requests.capacity;
    for (uint32_t i = lanes.rank; !bad && i < count; i += lanes.size)
        bad |= b.requests.items[i].block_id >= q->remote.nvme.block_count;
    bad = lanes.any(bad);
    const uint32_t visible = min(count, b.requests.capacity);
    const auto code = bad ? IoCode::NotCompleted : IoCode::Pending;
    for (uint32_t i = lanes.rank; i < visible; i += lanes.size)
        b.results[i] = {code, 0, 0, 0};
    if (!lanes.rank) {
        q->state.submit = {bad ? 0 : count, 0, op, 0};
        if (!bad && count)
            ++q->statistics.batches;
    }
    sync(lanes);
}

// Each lane keeps its whole share of the page in flight before storing it, so one warp
// overlaps 8 PCIe round trips instead of serializing them.
__device__ inline void copy_block(uint32_t lane, uint8_t* dst, const uint8_t* src) {
    constexpr uint32_t kVectors = kBlockBytes / sizeof(uint4) / 32;
    if (((uintptr_t(dst) | uintptr_t(src)) & (alignof(uint4) - 1)) == 0) {
        uint4 v[kVectors];
#pragma unroll
        for (uint32_t k = 0; k < kVectors; ++k)
            v[k] = reinterpret_cast<const uint4*>(src)[k * 32 + lane];
#pragma unroll
        for (uint32_t k = 0; k < kVectors; ++k)
            reinterpret_cast<uint4*>(dst)[k * 32 + lane] = v[k];
    } else {
        for (uint32_t i = lane; i < kBlockBytes; i += 32)
            dst[i] = src[i];
    }
}

__device__ inline void finish_host_memory(const IoBatch& b) {
    auto* q = static_cast<DeviceLink*>(b.link);
    const SubmitState wave = q->state.submit;
    if (!wave.count)
        return;
    auto* blocks = reinterpret_cast<uint8_t*>(q->remote.memory.data.addr);
    const bool write = wave.op == Operation::Write;
    const uint32_t lane = threadIdx.x % 32, warps = blockDim.x / 32;
    for (uint32_t i = threadIdx.x / 32; i < wave.count; i += warps) {
        const IoRequest& r = b.requests.items[i];
        uint8_t* block = blocks + r.block_id * kBlockBytes;
        if (write)
            copy_block(lane, block, r.address);
        else
            copy_block(lane, r.address, block);
    }
    // Written pages reach host memory before any thread reports them complete.
    if (write)
        __threadfence_system();
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < wave.count; i += blockDim.x)
        b.results[i] = {IoCode::Success, 0, 0, 0};
    if (!threadIdx.x) {
        if (!write)
            q->statistics.data_reads += wave.count;
        q->state.submit.count = 0;
    }
}
} // namespace mflashkv::detail

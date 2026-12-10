#include "mflashkv/cuda.hpp"
#include "local.cuh"
#ifndef MFLASHKV_CUDA_LOCAL_ONLY
#include "batch.cuh"
#endif
#include <atomic>
#include <cuda_runtime.h>

namespace mflashkv::cuda {
namespace {
template <auto Post>
__device__ bool submit_wave(DeviceLink* q, const detail::Lanes& lanes, Operation op, const IoRequest* items,
                            uint32_t n, IoStatus* results) {
    auto& state = q->state.nvme;
    const uint32_t tail = nvme::ring_advance(state.sq_tail, n, q->remote.nvme.depth);
    if (!Post(q, lanes, op, items, n, results, tail))
        return false;
    if (!lanes.rank) {
        const uint16_t cid = state.next_cid;
        state.next_cid = nvme::advance_cid(cid, n);
        state.sq_tail = tail;
        q->state.submit = {n, cid, op, detail::now_ns() + q->timeout_ns};
        q->statistics.nvme_submitted += n;
        ++q->statistics.sq_doorbells;
        ++q->statistics.batches;
    }
    detail::sync(lanes);
    return true;
}

template <auto Post> __device__ void issue_link(const IoBatch& b, Operation op) {
    const auto lanes = detail::group();
    auto* q = static_cast<DeviceLink*>(b.link);
    const uint32_t count = *b.requests.count;
    const uint32_t wave = nvme::wave_size(count, q->remote.nvme.depth);
    if (!lanes.rank)
        q->state.submit.count = 0;
    uint32_t issued = 0;
    if (wave && count <= b.requests.capacity &&
        submit_wave<Post>(q, lanes, op, b.requests.items, wave, b.results))
        issued = wave;
    const auto code = q->state.fault ? IoCode::TransportError : IoCode::NotCompleted;
    for (size_t i = size_t(issued) + lanes.rank; i < min(count, b.requests.capacity); i += lanes.size)
        b.results[i] = {code, 0, 0, 0};
}

template <auto Post, auto Complete>
__device__ void finish_link(const IoBatch& b, uint32_t* seen) {
    const auto lanes = detail::group();
    auto* q = static_cast<DeviceLink*>(b.link);
    SubmitState wave = q->state.submit;
    if (!wave.count)
        return;
    const uint32_t total = *b.requests.count;
    uint32_t first = 0;
    for (;;) {
        auto* results = b.results + first;
        const auto status =
            Complete(q, lanes, wave, b.requests.items + first, results, seen);
        if (status == detail::WaveResult::TransportError) {
            if (!lanes.rank) {
                q->state.fault = 1;
                ++q->statistics.failures;
            }
            for (uint32_t i = lanes.rank; i < wave.count; i += lanes.size)
                if (results[i].code == IoCode::Pending)
                    results[i] = {IoCode::TransportError, 0, 0, 0};
        }
        first += wave.count;
        if (status != detail::WaveResult::Success || first == total)
            break;
        const uint32_t next = nvme::wave_size(total - first, q->remote.nvme.depth);
        if (!submit_wave<Post>(q, lanes, wave.op, b.requests.items + first, next, b.results + first))
            break;
        wave = q->state.submit;
    }
    if (!lanes.rank)
        q->state.submit.count = 0;
}

__global__ void issue(const IoBatch* batches, Operation op) {
    const auto b = batches[blockIdx.x];
#ifndef MFLASHKV_CUDA_LOCAL_ONLY
    if (static_cast<DeviceLink*>(b.link)->transport == LinkTransport::RoCE) {
        issue_link<detail::post_roce>(b, op);
        return;
    }
#endif
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
    issue_link<detail::post_local>(b, op);
#else
    (void)b;
    (void)op;
#endif
}

template <bool Pipelined>
__global__ void __launch_bounds__(detail::kFinishThreads) finish(const IoBatch* batches) {
    __shared__ uint32_t seen[(kQueueDepth + 31) / 32];
    const auto b = batches[blockIdx.x];
#ifndef MFLASHKV_CUDA_LOCAL_ONLY
    if (static_cast<DeviceLink*>(b.link)->transport == LinkTransport::RoCE) {
        if (threadIdx.x < 32)
            finish_link<detail::post_roce, detail::finish_roce<Pipelined>>(b, seen);
        return;
    }
#endif
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
    auto& scratch = detail::local_read_scratch();
    detail::init_read_barriers(scratch);
    if (threadIdx.x >= 32) {
        detail::local_read_worker<Pipelined>(static_cast<DeviceLink*>(b.link), scratch, seen);
        return;
    }
    finish_link<detail::post_local, detail::finish_local<Pipelined>>(b, seen);
    if (!threadIdx.x)
        scratch.count = 0;
    detail::read_barrier<1>();
#else
    (void)b;
    (void)seen;
#endif
}

int launch_status(cudaError_t e) {
    if (e == cudaSuccess)
        return 0;
    if (e == cudaErrorStreamCaptureInvalidated || e == cudaErrorStreamCaptureUnsupported)
        return -ECANCELED;
    return -EIO;
}

// Cache GPU compute capability across calls: homogeneous hosts take a single
// atomic load without invoking CUDA APIs; mixed hosts look up per-device cache.
cudaError_t current_device_is_hopper(bool& hopper) {
    constexpr int kMaxCachedDevices = 64;
    static std::atomic<int> mode_cache{0}; // 0=uninit, 1=all <9, 2=all >=9, 3=mixed
    static std::atomic<int> per_dev_major[kMaxCachedDevices]{};

    int mode = mode_cache.load(std::memory_order_acquire);
    if (mode == 1 || mode == 2) {
        hopper = (mode == 2);
        return cudaSuccess;
    }
    if (mode == 0) {
        int count = 0;
        if (auto e = cudaGetDeviceCount(&count); e != cudaSuccess)
            return e;
        bool any_hopper = false, any_pre = false;
        for (int i = 0; i < count; ++i) {
            int major = 0;
            if (auto e = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, i);
                e != cudaSuccess)
                return e;
            if (i < kMaxCachedDevices)
                per_dev_major[i].store(major, std::memory_order_relaxed);
            if (major >= 9)
                any_hopper = true;
            else
                any_pre = true;
        }
        if (count > 0) {
            mode = (any_hopper && any_pre) ? 3 : (any_hopper ? 2 : 1);
            mode_cache.store(mode, std::memory_order_release);
            if (mode != 3) {
                hopper = (mode == 2);
                return cudaSuccess;
            }
        }
    }
    int dev = 0, major = 0;
    if (auto e = cudaGetDevice(&dev); e != cudaSuccess)
        return e;
    if (dev >= 0 && dev < kMaxCachedDevices)
        major = per_dev_major[dev].load(std::memory_order_relaxed);
    if (!major) {
        if (auto e = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
            e != cudaSuccess)
            return e;
        if (dev >= 0 && dev < kMaxCachedDevices)
            per_dev_major[dev].store(major, std::memory_order_relaxed);
    }
    hopper = (major >= 9);
    return cudaSuccess;
}
} // namespace

namespace detail {
cudaError_t configure_finish_kernels() {
    constexpr int bytes = sizeof(LocalReadScratch);
    const auto status = cudaFuncSetAttribute(finish<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (status != cudaSuccess)
        return status;
    return cudaFuncSetAttribute(finish<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
}
} // namespace detail

int submit_batches(const IoBatch* batches, uint32_t n, cudaStream_t stream, Operation op) {
    if (!n)
        return 0;
    if (!batches || (op != Operation::Read && op != Operation::Write))
        return -EINVAL;
    issue<<<n, 32, 0, stream>>>(batches, op);
    return launch_status(cudaGetLastError());
}

int finish_batches(const IoBatch* batches, uint32_t n, cudaStream_t stream, ReadPolicy policy) {
    if (!n)
        return 0;
    if (!batches || (policy != ReadPolicy::Fused && policy != ReadPolicy::Pipelined))
        return -EINVAL;
    bool hopper = false;
    if (auto e = current_device_is_hopper(hopper); e != cudaSuccess)
        return launch_status(e);
    // Pre-Hopper GPUs only support RoCE (1 warp, no LocalReadScratch), avoiding
    // >64 KiB dynamic shared memory requirements on Turing and wasted warps on pre-Hopper.
    const unsigned threads = hopper ? detail::kFinishThreads : 32u;
    const size_t smem = hopper ? sizeof(detail::LocalReadScratch) : 0u;
    if (policy == ReadPolicy::Fused)
        finish<false><<<n, threads, smem, stream>>>(batches);
    else
        finish<true><<<n, threads, smem, stream>>>(batches);
    return launch_status(cudaGetLastError());
}
} // namespace mflashkv::cuda

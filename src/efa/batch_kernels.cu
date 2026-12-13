#include "mflashkv/efa.hpp"
#include "batch.cuh"
#include <cuda_runtime.h>

namespace mflashkv::efa {
namespace {
__global__ void issue(const IoBatch* batches, Operation op) {
    const auto b = batches[blockIdx.x];
    const auto lanes = detail::group();
    auto* q = static_cast<DeviceLink*>(b.link);
    const uint32_t count = *b.requests.count;
    const uint32_t wave = nvme::wave_size(count, q->nvme.depth);
    if (!lanes.rank) {
        q->state.submit.count = 0;
        q->state.issued_ns = detail::now_ns();
    }
    uint32_t issued = 0;
    if (wave && count <= b.requests.capacity &&
        detail::submit_wave(q, lanes, op, b.requests.items, wave, b.results))
        issued = wave;
    const auto code = q->state.fault ? IoCode::TransportError : IoCode::NotCompleted;
    for (size_t i = size_t(issued) + lanes.rank; i < min(count, b.requests.capacity); i += lanes.size)
        b.results[i] = {code, 0, 0, 0};
}

__global__ void finish(const IoBatch* batches) {
    __shared__ uint32_t seen[(kQueueDepth + 31) / 32];
    const auto b = batches[blockIdx.x];
    const auto lanes = detail::group();
    auto* q = static_cast<DeviceLink*>(b.link);
    SubmitState wave = q->state.submit;
    if (!wave.count)
        return;
    const uint32_t total = *b.requests.count;
    uint32_t first = 0;
    for (;;) {
        auto* results = b.results + first;
        const auto status = detail::finish_wave(q, lanes, wave, results, seen);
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
        const uint32_t next = nvme::wave_size(total - first, q->nvme.depth);
        if (!detail::submit_wave(q, lanes, wave.op, b.requests.items + first, next, b.results + first))
            break;
        wave = q->state.submit;
    }
    if (!lanes.rank) {
        q->state.submit.count = 0;
        q->state.finished_ns = detail::now_ns();
    }
}

int launch_status(cudaError_t e) {
    if (e == cudaSuccess)
        return 0;
    if (e == cudaErrorStreamCaptureInvalidated || e == cudaErrorStreamCaptureUnsupported)
        return -ECANCELED;
    return -EIO;
}
} // namespace

int submit_batches(const IoBatch* batches, uint32_t n, cudaStream_t stream, Operation op) {
    if (!n)
        return 0;
    if (!batches || (op != Operation::Read && op != Operation::Write))
        return -EINVAL;
    issue<<<n, 32, 0, stream>>>(batches, op);
    return launch_status(cudaGetLastError());
}

int finish_batches(const IoBatch* batches, uint32_t n, cudaStream_t stream) {
    if (!n)
        return 0;
    if (!batches)
        return -EINVAL;
    finish<<<n, 32, 0, stream>>>(batches);
    return launch_status(cudaGetLastError());
}
} // namespace mflashkv::efa

#include "schedule.muh"

namespace mflashkv::musa {
namespace {
__global__ void issue(const IoBatch* batches, Operation op) {
    __shared__ detail::Scratch scratch;
    detail::issue_link(batches[blockIdx.x], detail::group(&scratch), op);
}
__global__ void finish(const IoBatch* batches, ReadPolicy policy) {
    __shared__ detail::Scratch scratch;
    detail::finish_link(batches[blockIdx.x], detail::group(&scratch), policy);
}
int launch_status(musaError_t e) {
    if (e == musaSuccess)
        return 0;
    if (e == musaErrorStreamCaptureInvalidated || e == musaErrorStreamCaptureUnsupported)
        return -ECANCELED;
    return -EIO;
}
} // namespace

int submit_batches(const IoBatch* batches, uint32_t n, musaStream_t stream, Operation op) {
    if (!n)
        return 0;
    if (!batches || (op != Operation::Read && op != Operation::Write))
        return -EINVAL;
    issue<<<n, detail::kLanes, 0, stream>>>(batches, op);
    return launch_status(musaGetLastError());
}
int finish_batches(const IoBatch* batches, uint32_t n, musaStream_t stream, ReadPolicy policy) {
    if (!n)
        return 0;
    if (!batches || (policy != ReadPolicy::Fused && policy != ReadPolicy::Pipelined))
        return -EINVAL;
    finish<<<n, detail::kLanes, 0, stream>>>(batches, policy);
    return launch_status(musaGetLastError());
}
} // namespace mflashkv::musa

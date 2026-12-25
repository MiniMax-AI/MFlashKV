#include "local.muh"
#ifndef MFLASHKV_MUSA_LOCAL_ONLY
#include "batch.muh"
static_assert(mflashkv::musa::kLanes == 32u && mflashkv::musa::detail::kCtaThreads >= mflashkv::musa::kLanes,
              "RoCE runs on warp 0 within the CTA");
#endif
#include <cerrno>

namespace mflashkv::musa {
using namespace detail;
namespace {
#ifndef MFLASHKV_MUSA_LOCAL_ONLY
__device__ void issue_roce(const IoBatch& b, Operation op) {
    auto& d = *static_cast<DeviceLink*>(b.link);
    uint32_t go_val = 0;
    if (leader()) {
        const unsigned total = *b.requests.count;
        d.count = 0;
        for (unsigned i = 0; i < total && i < b.requests.capacity; ++i)
            b.results[i] = {d.state.fault ? IoCode::TransportError : IoCode::NotCompleted};
        d.op = op;
        go_val = total && total <= b.requests.capacity && !d.state.fault;
        __threadfence_block();
    }
    const bool go = bcast(go_val) != 0;
    bool posted = true;
    if (go)
        posted = issue_wave(d, b.requests.items, b.results, *b.requests.count);
    // A false return after count is recorded means a WQE was refused. An
    // out-of-range wave returns earlier and leaves count at zero.
    if (!posted) {
        const bool had_count = bcast(d.count != 0) != 0;
        if (had_count) {
            fail(d);
            if (leader()) {
                fail_pending(b.results, d.count);
                d.count = 0;
                __threadfence_block();
            }
            sync_lanes();
        }
    }
}

__device__ void finish_roce(const IoBatch& b, ReadPolicy policy) {
    auto& d = *static_cast<DeviceLink*>(b.link);
    if (leader()) {
        d.policy = policy;
        __threadfence_block();
    }
    uint32_t active = bcast(d.count);
    unsigned first = 0;
    PendingReads pending{d.local->pending_slots};
    while (active) {
        const unsigned count = active; // stable across all lanes until next wave
        const bool final = first + count >= *b.requests.count;
        bool nvme_error = false, error = false;
        if (!finish_wave(d, b.requests.items + first, b.results + first, pending, nvme_error, final)) {
            fail(d);
            if (leader()) {
                pending.settle(IoCode::TransportError); // may belong to the preceding wave
                fail_pending(b.results + first, count);
            }
            error = true;
        }
        first += count;
        uint32_t more_val = 0;
        if (leader()) {
            d.count = 0;
            more_val = !error && !nvme_error && first < *b.requests.count;
            __threadfence_block();
        }
        const bool more = bcast(more_val) != 0;
        if (!more)
            break; // an NVMe error ends the batch after draining its wave
        const bool posted =
            issue_wave(d, b.requests.items + first, b.results + first, *b.requests.count - first);
        if (!posted) {
            const bool had_count = bcast(d.count != 0) != 0;
            if (had_count) {
                fail(d);
                if (leader())
                    fail_pending(b.results + first, d.count);
            } else {
                // Validation rejected the next wave before posting anything.
                // Retire the preceding wave's unsignaled ACK and page reads.
                const bool ok = enqueue_one(d, false, d.cq, 0, &d.local->scratch, d.key, 4, 0x80) && flush(d);
                if (!ok)
                    fail(d);
                if (leader() && ok)
                    pending.settle(IoCode::Success);
            }
            sync_lanes();
            if (leader()) {
                pending.settle(IoCode::TransportError);
                d.count = 0;
                __threadfence_block();
            }
        }
        active = bcast(d.count);
    }
}
#endif

__global__ void issue(const IoBatch* batches, Operation op) {
    const auto b = batches[blockIdx.x];
    auto* d = static_cast<DeviceLink*>(b.link);
    if (!d)
        return;
#ifndef MFLASHKV_MUSA_LOCAL_ONLY
    if (d->transport == LinkTransport::RoCE) {
        if (threadIdx.x < kLanes)
            issue_roce(b, op);
        return;
    }
#endif
    if (d->transport == LinkTransport::Local)
        local::issue_local(b, op);
}

template <bool Pipelined> __global__ void finish(const IoBatch* batches) {
    const auto b = batches[blockIdx.x];
    auto* d = static_cast<DeviceLink*>(b.link);
    if (!d)
        return;
#ifndef MFLASHKV_MUSA_LOCAL_ONLY
    if (d->transport == LinkTransport::RoCE) {
        if (threadIdx.x < kLanes)
            finish_roce(b, Pipelined ? ReadPolicy::Pipelined : ReadPolicy::Fused);
        return;
    }
#endif
    if (d->transport == LinkTransport::Local)
        local::finish_local<Pipelined>(b);
}

// The kernels read the batch array themselves, so it must live in device memory.
__host__ bool on_device(const void* p) {
    musaPointerAttributes a{};
    if (musaPointerGetAttributes(&a, p) != musaSuccess) {
        (void)musaGetLastError();
        return false;
    }
    return a.type == musaMemoryTypeDevice;
}
} // namespace

int submit_batches(const IoBatch* b, uint32_t n, musaStream_t s, Operation op) {
    if (!n)
        return 0;
    if (!on_device(b) || (op != Operation::Read && op != Operation::Write))
        return -EINVAL;
    issue<<<n, kCtaThreads, 0, s>>>(b, op);
    return musaGetLastError() == musaSuccess ? 0 : -EIO;
}

int finish_batches(const IoBatch* b, uint32_t n, musaStream_t s, ReadPolicy policy) {
    if (!n)
        return 0;
    if (!on_device(b))
        return -EINVAL;
    switch (policy) {
    case ReadPolicy::Fused:
        finish<false><<<n, kCtaThreads, 0, s>>>(b);
        break;
    case ReadPolicy::Pipelined:
        finish<true><<<n, kCtaThreads, 0, s>>>(b);
        break;
    default:
        return -EINVAL;
    }
    return musaGetLastError() == musaSuccess ? 0 : -EIO;
}
} // namespace mflashkv::musa

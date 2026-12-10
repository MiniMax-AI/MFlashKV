#pragma once
#include "efa_link.hpp"
#include <cuda_runtime_api.h>
#include <cerrno>
#include <cstddef>
#include <type_traits>

// AWS EFA (SRD) initiator. A GPU warp builds EFA work requests itself, writes
// them to the EFA LLQ and rings the EFA doorbell, so submit/finish stay inside
// CUDA Graphs exactly like mflashkv::cuda. The target pushes each completed
// command back with RDMA write-with-immediate (read data straight into the
// caller's buffer), so finish only polls a receive CQ in local GPU memory.
namespace mflashkv::efa {
namespace detail {
struct BufferResources;
} // namespace detail

struct ContextOptions {
    int gpu = 0;
    const char* device = nullptr; // local EFA device, e.g. "rdmap85s0"
    uint64_t timeout_ns = 5000000000ULL;
};
struct LinkOptions {
    uint32_t ssd_id = 0;
    mflashkv_efa_endpoint endpoint{}; // exported by target/efa
    uint64_t first_block = 0, block_count = 0;
};

struct BufferView {
    uint8_t* address = nullptr;
    uint64_t bytes = 0;
    uint32_t lkey = 0;
};
static_assert(std::is_trivially_copyable_v<BufferView>);

// Registration only: the allocation remains owned by the caller. The target
// writes read data into registered buffers remotely.
struct IoBuffer {
    IoContext* context = nullptr;
    BufferView view{};
    detail::BufferResources* resources = nullptr;
    IoBuffer() = default;
    IoBuffer(const IoBuffer&) = delete;
    IoBuffer& operator=(const IoBuffer&) = delete;
};

// Host calls on one context are serialized by the caller. Return 0 / -errno.
// Experimental prototype. Mapping the EFA send queue into the GPU
// (cudaHostRegisterIoMemory) needs CAP_SYS_ADMIN with the default NVIDIA
// driver configuration; this root requirement is a known design problem.
[[nodiscard]] int create_context(const ContextOptions&, IoContext**);
[[nodiscard]] int register_buffer(IoContext*, void* gpu_address, size_t bytes, IoBuffer*);
[[nodiscard]] int unregister_buffer(IoBuffer*);
// Writes the initiator's identity to local_peer; hand it to the target's connect step.
[[nodiscard]] int prepare_link(IoContext*, const LinkOptions&, IoLink*, mflashkv_efa_endpoint* local_peer);
// Call only after the target has acknowledged the peer.
[[nodiscard]] int activate_link(IoLink*);
[[nodiscard]] int query_link_state(const IoLink*, LinkLifecycle*);
[[nodiscard]] int close_link(IoLink*);
inline constexpr int kProcessExitRequired = -EOWNERDEAD;
[[nodiscard]] int close_context(IoContext**);

// One CTA (one warp) per device descriptor, same contract as mflashkv::cuda.
[[nodiscard]] int submit_batches(const IoBatch* d_batches, uint32_t num_batches, cudaStream_t stream,
                                 Operation op);
[[nodiscard]] int finish_batches(const IoBatch* d_batches, uint32_t num_batches, cudaStream_t stream);
} // namespace mflashkv::efa

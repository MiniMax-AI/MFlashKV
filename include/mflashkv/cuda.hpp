#pragma once
#include "cuda_link.hpp"
#include <cuda_runtime_api.h>
#include <cerrno>
#include <cstddef>
#include <type_traits>

namespace mflashkv::cuda {
// Fused fetches payload with each CQ snapshot. Pipelined fetches confirmed reads.
// With local HBM staging on Ampere and Ada, both copy whole waves after an ordering read.
enum class ReadPolicy : uint32_t { Fused, Pipelined };

namespace detail {
struct BufferResources;
} // namespace detail

struct ContextOptions {
    int gpu = 0;
    const char* hca = nullptr; // caller selects the local RoCE device and GID
    int gid_index = -1;
    uint64_t timeout_ns = 5000000000ULL;
    uint32_t rd_atomic = 16; // target must use the same limit
    uint32_t port = 1;
    uint32_t path_mtu = 0; // bytes; zero uses the port's active MTU as the local limit
    uint32_t traffic_class = 0;
};
struct LocalLinkOptions {
    int gpu = 0;
    const char* target_device = "/dev/mflashkv_target";
    uint32_t index = 0, qid = 1;
    uint64_t first_block = 0, block_count = 0;
    uint64_t timeout_ns = 5000000000ULL;
};
// Caller-owned host DRAM holding block_count consecutive 4 KiB blocks; block_id 0 is at address.
// The range stays allocated until close_link and is not resized or remapped while the link is open.
struct HostMemoryLinkOptions {
    int gpu = 0;
    void* address = nullptr; // 16-byte aligned
    uint64_t block_count = 0;
};
struct LinkOptions {
    uint32_t ssd_id = 0;
    mflashkv_endpoint endpoint{};
    uint64_t first_block = 0, block_count = 0;
};

// Borrowed GPU memory, registered in the same IoContext/PD as the link.
// The caller uses this range and its lkey to construct individual requests.
struct BufferView {
    uint8_t* address = nullptr;
    uint64_t bytes = 0;
    uint32_t lkey = 0;
};
static_assert(std::is_trivially_copyable_v<BufferView>);

// Registration only: the allocation remains owned by the caller.
struct IoBuffer {
    IoContext* context = nullptr;
    BufferView view{};
    detail::BufferResources* resources = nullptr;
    IoBuffer() = default;
    IoBuffer(const IoBuffer&) = delete;
    IoBuffer& operator=(const IoBuffer&) = delete;
};

// Host calls on one context are serialized by the caller. Return 0 / -errno.
[[nodiscard]] int create_context(const ContextOptions&, IoContext**);
// Keep the allocation alive until successful unregister_buffer/close_context.
// Retire graph references and complete all DMA before unregistering.
[[nodiscard]] int register_buffer(IoContext*, void* gpu_address, size_t bytes, IoBuffer*);
[[nodiscard]] int unregister_buffer(IoBuffer*);
[[nodiscard]] int prepare_link(IoContext*, const LinkOptions&, IoLink*, mflashkv_endpoint* local_peer);
// Claim a local target queue. Local requests use an application GPU address and lkey = 0.
[[nodiscard]] int open_local_link(const LocalLinkOptions&, IoLink*);
// Serve reads and writes from host DRAM over PCIe, without an SSD, target module or RDMA NIC.
// Requests use an application GPU address and lkey = 0. Memory already pinned with CUDA, including
// any range inside a cudaHostAlloc or cudaHostRegister allocation such as a view of a pinned
// PyTorch tensor, is used as is and stays pinned after close_link.
[[nodiscard]] int open_host_memory_link(const HostMemoryLinkOptions&, IoLink*);
// Call only after the target has acknowledged peer connection.
[[nodiscard]] int activate_link(IoLink*);
[[nodiscard]] int query_link_state(const IoLink*, LinkLifecycle*);
[[nodiscard]] int close_link(IoLink*);

// Retire external graphs and stop all submissions first. Isolates every NIC QP before CUDA
// cleanup. A successful close invalidates every child IoLink and IoBuffer.
// On error resources remain owned; retry except for -EOWNERDEAD.
inline constexpr int kProcessExitRequired = -EOWNERDEAD;
[[nodiscard]] int close_context(IoContext**);

// One CTA per device descriptor. The caller exclusively owns each link through finish
// and keeps descriptors, inputs, outputs and every referenced registration live.
[[nodiscard]] int submit_batches(const IoBatch* d_batches, uint32_t num_batches, cudaStream_t stream,
                                 Operation op);
[[nodiscard]] int finish_batches(const IoBatch* d_batches, uint32_t num_batches, cudaStream_t stream,
                                 ReadPolicy policy = ReadPolicy::Fused);
} // namespace mflashkv::cuda


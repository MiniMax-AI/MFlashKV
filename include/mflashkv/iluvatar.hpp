#pragma once
#include "iluvatar_link.hpp"
#include <cuda_runtime_api.h>
#include <cerrno>
#include <cstddef>
#include <type_traits>

namespace mflashkv::iluvatar {
// Fused posts CQ and payload together. Pipelined reads payload after a successful NVMe CQE.
enum class ReadPolicy : uint32_t { Fused, Pipelined };

namespace detail {
struct RegisteredBuffer;
} // namespace detail

struct ContextOptions {
    int gpu = 0;
    const char* hca = nullptr; // caller selects the local RoCE device and GID
    int gid_index = 1;
    uint64_t timeout_ns = 5000000000ULL;
    uint32_t rd_atomic = 16; // target must use the same limit
    uint32_t port = 1;
    uint32_t path_mtu = 0; // bytes; zero uses the port's active MTU as the local limit
    uint32_t traffic_class = 0;
};
struct LinkOptions {
    uint32_t ssd_id = 0;
    mflashkv_endpoint endpoint{};
    uint64_t first_block = 0, block_count = 0;
};

// A caller-owned GPU range registered in the same PD as the link.
// The caller uses this range and its lkey to construct individual requests.
struct BufferView {
    uint8_t* address = nullptr;
    uint64_t bytes = 0;
    uint32_t lkey = 0;
};
static_assert(std::is_trivially_copyable_v<BufferView>);

// As on the CUDA backend the caller owns the GPU allocation; this handle only
// tracks the mlx5 registration. Keep the allocation live until
// unregister_buffer or close_context succeeds (retain it on failure), and do
// not modify pages while an in-flight I/O operation accesses them.
struct IoBuffer {
    IoContext* context = nullptr;
    BufferView view{};
    detail::RegisteredBuffer* resources = nullptr;
    IoBuffer() = default;
    IoBuffer(const IoBuffer&) = delete;
    IoBuffer& operator=(const IoBuffer&) = delete;
};

// If GPU synchronization fails, retain resources until process exit.
inline constexpr int kProcessExitRequired = -EOWNERDEAD;

// Host calls on one context are serialized by the caller. Return 0 / -errno.
[[nodiscard]] int create_context(const ContextOptions&, IoContext**);
// Registers caller-owned GPU memory for RDMA payloads via DMA-BUF export. address
// and bytes must be 4 KiB aligned and lie within a single GPU allocation.
[[nodiscard]] int register_buffer(IoContext*, void* gpu_address, size_t bytes, IoBuffer*);
// Retire graph references and complete all DMA before unregistering. The caller's
// GPU allocation is left intact; free it only after unregister_buffer or
// close_context succeeds.
[[nodiscard]] int unregister_buffer(IoBuffer*);
[[nodiscard]] int prepare_link(IoContext*, const LinkOptions&, IoLink*, mflashkv_endpoint* local_peer);
// Call only after the target has acknowledged peer connection.
[[nodiscard]] int activate_link(IoLink*);
[[nodiscard]] int query_link_state(const IoLink*, LinkLifecycle*);
[[nodiscard]] int close_link(IoLink*);

// Retire external graphs and stop all submissions first. On success releases every
// child IoLink and unregisters every IoBuffer, leaving caller GPU allocations intact.
// After a failed close, retry only close_context
// unless kProcessExitRequired was returned. Child handles must not be reused.
[[nodiscard]] int close_context(IoContext**);

// One CTA per device descriptor. The caller exclusively owns each link through finish
// and keeps descriptors, inputs, outputs and every referenced registration live.
[[nodiscard]] int submit_batches(const IoBatch* d_batches, uint32_t num_batches, cudaStream_t stream,
                                 Operation op);
[[nodiscard]] int finish_batches(const IoBatch* d_batches, uint32_t num_batches, cudaStream_t stream,
                                 ReadPolicy policy = ReadPolicy::Fused);
} // namespace mflashkv::iluvatar

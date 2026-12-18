#pragma once
#include "kunlunxin_link.hpp"
#include <cuda_runtime_api.h>
#include <cerrno>
#include <cstddef>
#include <type_traits>

namespace mflashkv::kunlunxin {
// Fused fetches payload with each CQ snapshot. Pipelined fetches confirmed reads.
enum class ReadPolicy : uint32_t { Fused, Pipelined };

namespace detail {
struct BufferResources;
} // namespace detail

struct ContextOptions {
    int gpu = 0;               // Kunlunxin device ordinal (matches cudaSetDevice)
    const char* hca = nullptr; // local RoCEv2 or native InfiniBand mlx5 HCA
    int gid_index = -1;        // RoCEv2 GID index; -1 for native InfiniBand
    uint64_t timeout_ns = 5000000000ULL;
    // Match the target limit (1..16). DevX rounds down to a power of two.
    // The BKCL fallback is available only for the default limit of 16.
    uint32_t rd_atomic = 16;
    uint32_t port = 1;
    uint32_t path_mtu = 0; // bytes; zero uses the port's active MTU as the local limit
    uint32_t traffic_class = 0;
    uint32_t sl = 0; // Initiator service level (0..15). Native IB target replies use SL 0.
    // When traffic_class == 0 on RoCEv2, read the cluster default from
    // /sys/class/infiniband/<hca>/tc/<port>/traffic_class if present.
    bool auto_traffic_class = true;
};

struct LinkOptions {
    uint32_t ssd_id = 0;
    mflashkv_endpoint endpoint{};
    uint64_t first_block = 0, block_count = 0;
};

// Borrowed Kunlunxin HBM memory, registered in the same IoContext/PD as the link via Kunlun PeerMem.
// `address` carries the PeerMem RDMA-visible address for IoRequest::address; the caller continues
// to use its original Kunlunxin device pointer with kernels and cudaMemcpy.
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
// Set CUDA_ENABLE_P2P_NO_UVA=1 before Kunlunxin runtime init so PeerMem exposes RDMA addresses.
[[nodiscard]] int create_context(const ContextOptions&, IoContext**);
// Keep the allocation alive until successful unregister_buffer/close_context.
[[nodiscard]] int register_buffer(IoContext*, void* device_address, size_t bytes, IoBuffer*);
[[nodiscard]] int unregister_buffer(IoBuffer*);
[[nodiscard]] int prepare_link(IoContext*, const LinkOptions&, IoLink*, mflashkv_endpoint* local_peer);
// Call only after the target has acknowledged peer connection.
[[nodiscard]] int activate_link(IoLink*);
// Host lifecycle only. Check link.device->state.fault after stream synchronization.
[[nodiscard]] int query_link_state(const IoLink*, LinkLifecycle*);
[[nodiscard]] int close_link(IoLink*);

// Retire external graphs and stop all submissions first. Destroys every IBGDA QP before releasing
// registrations. A successful close invalidates every child IoLink and IoBuffer.
// On error resources remain owned; retry except for -EOWNERDEAD.
inline constexpr int kProcessExitRequired = -EOWNERDEAD;
[[nodiscard]] int close_context(IoContext**);

// Submit and finish distribute links across available device workers and stride
// over excess batches.
// Keep device descriptors, registrations and each link exclusive through finish.
[[nodiscard]] int submit_batches(const IoBatch* d_batches, uint32_t num_batches, cudaStream_t stream,
                                 Operation op);
[[nodiscard]] int finish_batches(const IoBatch* d_batches, uint32_t num_batches, cudaStream_t stream,
                                 ReadPolicy policy = ReadPolicy::Fused);
} // namespace mflashkv::kunlunxin

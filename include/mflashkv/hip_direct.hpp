#pragma once
#include "hip_direct_link.hpp"
#include <hip/hip_runtime_api.h>
#include <cerrno>
#include <cstddef>
#include <type_traits>

// AMD GPU initiator for an SSD in the same host. The GPU writes NVMe commands
// into a queue pair of its own, rings the SSD's doorbells and reads the
// completion queue itself, and the SSD moves payload to and from GPU memory
// by peer-to-peer DMA. There is no NIC. The queue pair comes from one of two
// owners of the controller:
// - ROCm/rocm-xio's nvme-ep kernel module, which adds it beside the native NVMe
//   driver (ContextOptions::controller), or
// - the MFlashKV target module, which owns the SSD and hands this GPU some of
//   its QIDs while the others serve remote initiators (ContextOptions::target).
namespace mflashkv::hip::direct {
namespace detail {
struct BufferResources;
} // namespace detail

enum class DoorbellPath : uint32_t {
    Auto,       // MmioBridge for an emulated controller, otherwise Bar0
    Bar0,       // GPU stores to the controller's mapped BAR0
    MmioBridge, // rocm-xio PCI MMIO bridge device (QEMU)
};

struct ContextOptions {
    int gpu = 0;
    const char* controller = nullptr;            // NVMe controller, e.g. /dev/nvme0
    const char* kernel_module = "/dev/rocm-xio"; // rocm-xio device node
    // Set instead of `controller` to take local queues of the MFlashKV target
    // module: its device node, e.g. /dev/mflashkv_target. The target fixes
    // nsid and each QID's depth, and DoorbellPath is Bar0.
    const char* target = nullptr;
    uint32_t target_index = 0; // SSD index in the target
    uint32_t nsid = 1;
    uint64_t timeout_ns = 5000000000ULL;
    uint32_t queue_depth = 256; // entries of each link's NVMe queue pair
    // Queue ID of the first link; later links count down from it. Zero uses
    // the controller's highest I/O queue ID, or the target's highest QID.
    uint32_t queue_id = 0;
    DoorbellPath doorbells = DoorbellPath::Auto;
};
struct LinkOptions {
    uint32_t ssd_id = 0;
    uint64_t first_block = 0, block_count = 0; // 4 KiB blocks; zero count runs to the end
};

// Borrowed GPU memory registered for DMA by the SSD. Requests name this
// registration by `lkey`, an index, and any 4 KiB-aligned page inside it by
// address.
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
// The range starts on a 4 KiB boundary. Keep the allocation alive until
// successful unregister_buffer/close_context and complete all I/O first.
[[nodiscard]] int register_buffer(IoContext*, void* gpu_address, size_t bytes, IoBuffer*);
[[nodiscard]] int unregister_buffer(IoBuffer*);
// Creates one NVMe I/O queue pair on the controller for this link.
[[nodiscard]] int prepare_link(IoContext*, const LinkOptions&, IoLink*);
// There is no peer to wait for; kept so callers share one sequence with mflashkv::hip.
[[nodiscard]] int activate_link(IoLink*);
[[nodiscard]] int query_link_state(const IoLink*, LinkLifecycle*);
[[nodiscard]] int close_link(IoLink*);
// Stop all submissions first. Deletes every queue pair and registration. On
// error resources remain owned and the call can be retried.
[[nodiscard]] int close_context(IoContext**);

// One block of 32 lanes per device descriptor. The caller exclusively owns each
// link through finish and keeps descriptors, inputs, outputs and every
// referenced registration live.
[[nodiscard]] int submit_batches(const IoBatch* d_batches, uint32_t num_batches, hipStream_t stream,
                                 Operation op);
[[nodiscard]] int finish_batches(const IoBatch* d_batches, uint32_t num_batches, hipStream_t stream);
} // namespace mflashkv::hip::direct

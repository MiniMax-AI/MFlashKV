#pragma once
#include "batch.hpp"
#include "target_uapi.h"
#include <cerrno>
#include <cstddef>

#if (defined(MFLASHKV_BACKEND_CUDA) + defined(MFLASHKV_BACKEND_HIP) + defined(MFLASHKV_BACKEND_MUSA)) != 1
#error "Select one GPU backend with MFLASHKV_BACKEND_CUDA, MFLASHKV_BACKEND_HIP or MFLASHKV_BACKEND_MUSA"
#endif

#if defined(MFLASHKV_BACKEND_CUDA)
#include <cuda_runtime_api.h>
namespace mflashkv {
using Stream = cudaStream_t;
struct BackendContextOptions {
    int gid_index = -1;
    uint32_t port = 1;
    uint32_t path_mtu = 0; // bytes, zero selects the active port MTU
    uint64_t timeout_ns = 5000000000ULL; // NVMe completion deadline per wave
};
struct BackendLinkOptions {};
} // namespace mflashkv
#elif defined(MFLASHKV_BACKEND_HIP)
#include <hip/hip_runtime_api.h>
namespace mflashkv {
using Stream = hipStream_t;
struct BackendContextOptions {
    const char* provider = nullptr; // XIO probes the available providers
    uint32_t nic_queue_depth = 256; // RNIC SQ and CQ entries
    uint64_t timeout_ns = 5000000000ULL; // NVMe completion deadline per wave
};
struct BackendLinkOptions {};
} // namespace mflashkv
#elif defined(MFLASHKV_BACKEND_MUSA)
#include <musa_runtime_api.h>
namespace mflashkv {
using Stream = musaStream_t;
struct BackendContextOptions {
    int gid_index = -1;
    uint32_t port = 1;
    uint32_t path_mtu = 0; // bytes, zero selects the active port MTU
};
struct BackendLinkOptions {
    uint32_t max_polls = 10000000; // RNIC completion polls per wave
};
} // namespace mflashkv
#endif

#ifndef MFLASHKV_IO_DEPTH
#define MFLASHKV_IO_DEPTH 2048
#endif

namespace mflashkv {
struct IoContext;
namespace detail {
struct LinkResources;
struct BufferResources;
} // namespace detail

inline constexpr uint32_t kQueueDepth = MFLASHKV_IO_DEPTH;
inline constexpr uint32_t kMaxWaveRequests = kQueueDepth - 1;
inline constexpr int kProcessExitRequired = -EOWNERDEAD;

enum class ReadPolicy : uint32_t { Fused, Pipelined };
enum class LinkTransport : uint32_t { None, RoCE, Local, HostMemory };
enum class LinkLifecycle : uint32_t { Empty, Prepared, Ready, Closing, RecoveryRequired };

struct ContextOptions {
    int gpu = 0;
    const char* hca = nullptr;
    uint32_t rd_atomic = 16; // match the target setting
    uint32_t traffic_class = 0;
    BackendContextOptions backend{};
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
    uint64_t first_block = 0, block_count = 0; // zero count selects the remaining blocks
    BackendLinkOptions backend{};
};

struct BufferView {
    uint8_t* address = nullptr;
    uint64_t bytes = 0;
    uint32_t lkey = 0;
};
static_assert(std::is_trivially_copyable_v<BufferView>);

// Registration only. The application owns the allocation.
struct IoBuffer {
    IoContext* context = nullptr;
    BufferView view{};
    detail::BufferResources* resources = nullptr;
    IoBuffer() = default;
    IoBuffer(const IoBuffer&) = delete;
    IoBuffer& operator=(const IoBuffer&) = delete;
};

struct RemoteNvme {
    uint32_t ssd_id = 0, nsid = 0, qid = 0, lba_bytes = 0;
    uint64_t ns_lbas = 0;
    uint32_t depth = 0, buffer_slots = 0;
    uint64_t first_block = 0, block_count = 0;
};
struct RemoteMemory {
    // GPU addresses on local links and RNIC addresses and keys on remote links.
    // Host memory links use only data.addr: the CUDA address of block 0 of the mapped host range.
    mflashkv_region sq{}, cq{}, data{}, sqdb{}, cqdb{};
    uint64_t data_dma[kQueueDepth]{}; // SSD DMA addresses of the staging slots
    uint32_t buffer_kind = 0;
};
struct LinkRemote {
    RemoteNvme nvme{};
    RemoteMemory memory{};
};

struct LinkStatistics {
    uint64_t nvme_submitted = 0, cq_reads = 0, data_reads = 0;
    uint64_t sq_doorbells = 0, cq_doorbells = 0, rdma_ops = 0, batches = 0, failures = 0;
};
// Borrowed device addresses. Read after finish and before releasing the link.
struct LinkDiagnostics {
    const uint32_t* fault = nullptr;
    const LinkStatistics* statistics = nullptr;
};

// Library-managed host handle. Only device goes into IoBatch.
// A host memory link owns only its CUDA registration of the caller's range.
struct IoLink {
    IoContext* context = nullptr; // nullptr for local and host memory links
    uint64_t link_id = 0;
    LinkTransport transport = LinkTransport::None;
    LinkRemote remote{};
    IoLinkDevice* device = nullptr;
    LinkDiagnostics diagnostics{};
    detail::LinkResources* resources = nullptr;
    IoLink() = default;
    IoLink(const IoLink&) = delete;
    IoLink& operator=(const IoLink&) = delete;
};

// Serialize host operations on one context. Host functions return zero or -errno.
// Register each payload in the context of the link that uses it.
[[nodiscard]] int create_context(const ContextOptions&, IoContext**);
[[nodiscard]] int register_buffer(IoContext*, void* gpu_address, size_t bytes, IoBuffer*);
[[nodiscard]] int unregister_buffer(IoBuffer*);
[[nodiscard]] int prepare_link(IoContext*, const LinkOptions&, IoLink*, mflashkv_endpoint* local_peer);
// Activate after the target acknowledges peer connection.
[[nodiscard]] int activate_link(IoLink*);
#if defined(MFLASHKV_BACKEND_CUDA) || defined(MFLASHKV_BACKEND_HIP)
// Local links are ready on open. Requests use application GPU addresses and zero lkeys.
[[nodiscard]] int open_local_link(const LocalLinkOptions&, IoLink*);
// Serve reads and writes from host DRAM over PCIe, without an SSD, target module or RDMA NIC.
// Requests use application GPU addresses and zero lkeys. Memory already pinned with CUDA, including
// any range inside a cudaHostAlloc or cudaHostRegister allocation such as a view of a pinned
// PyTorch tensor, is used as is and stays pinned after close_link.
[[nodiscard]] int open_host_memory_link(const HostMemoryLinkOptions&, IoLink*);
#endif
[[nodiscard]] int query_link_state(const IoLink*, LinkLifecycle*);
// Retire graph references and finish all DMA before closing or unregistering.
// Close local links individually. Closing a context releases its links and registrations.
[[nodiscard]] int close_link(IoLink*);
[[nodiscard]] int close_context(IoContext**);

// Pair submit and finish on an ordered stream. A link belongs to one batch until finish.
[[nodiscard]] int submit_batches(const IoBatch* batches, uint32_t count, Stream stream, Operation op);
[[nodiscard]] int finish_batches(const IoBatch* batches, uint32_t count, Stream stream,
                                 ReadPolicy policy = ReadPolicy::Fused);
} // namespace mflashkv

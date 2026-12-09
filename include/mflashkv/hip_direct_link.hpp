#pragma once
#include "batch.hpp"
#include "nvme.hpp"
#include <cstdint>

// Compile-time capacity. Each link uses the depth its context was opened with.
#ifndef MFLASHKV_IO_DEPTH
#define MFLASHKV_IO_DEPTH 2048
#endif

namespace mflashkv::hip::direct {
struct IoContext;
namespace detail {
struct LinkResources;
} // namespace detail

inline constexpr uint32_t kQueueDepth = MFLASHKV_IO_DEPTH;
// Maximum requests in one device submit on one queue. IoBatch may issue several waves.
inline constexpr uint32_t kMaxWaveRequests = kQueueDepth - 1;
static_assert(kQueueDepth == 256 || kQueueDepth == 512 || kQueueDepth == 1024 || kQueueDepth == 2048,
              "NVMe queue depths 256, 512, 1024 and 2048 are supported.");
#if defined(__HIP__)
__attribute__((host)) __attribute__((device))
#endif
inline constexpr bool valid_queue_depth(uint32_t depth) {
    return (depth == 256 || depth == 512 || depth == 1024 || depth == 2048) && depth <= kQueueDepth;
}
// Payload registrations one context can hold. A request names its
// registration by this index in IoRequest::lkey.
inline constexpr uint32_t kMaxBuffers = 64;

struct LinkStatistics {
    uint64_t nvme_submitted = 0;
    uint64_t cq_polls = 0; // completion queue scans, including empty ones
    uint64_t sq_doorbells = 0;
    uint64_t cq_doorbells = 0;
    uint64_t batches = 0;
    uint64_t failures = 0;
};

// One registered range and the bus address the SSD uses for its first byte.
struct BufferMap {
    uint8_t* base = nullptr;
    uint64_t bytes = 0; // zero marks a free entry
    uint64_t dma = 0;
};
struct NvmeQueue {
    volatile nvme::Command* sq = nullptr;
    volatile nvme::Completion* cq = nullptr;
    uint32_t ssd_id = 0; // application-assigned identity of one SSD/namespace
    uint32_t nsid = 0;
    uint32_t qid = 0;
    uint32_t depth = 0;
    uint32_t lba_bytes = 0;
    uint64_t ns_lbas = 0;
    uint64_t first_block = 0;
    uint64_t block_count = 0;
};
// The SSD's doorbells, reached through its GPU-mapped BAR0 or, for an
// emulated controller, through rocm-xio's PCI MMIO bridge.
struct Doorbell {
    void* bar0 = nullptr;
    void* bridge = nullptr;
    uint32_t bdf = 0;
    uint32_t sq_offset = 0, cq_offset = 0;
    uint32_t use_bridge = 0;
};
struct NvmeState {
    uint32_t sq_tail = 0, cq_head = 0, cq_phase = 1;
    uint16_t next_cid = 0;
};
struct SubmitState {
    uint32_t count = 0; // zero when no wave is in flight
    uint16_t base_cid = 0;
    Operation op = Operation::Read;
    uint64_t deadline_ns = 0;
};
// Why a link stopped. The link takes no further I/O once this is set.
enum class Fault : uint32_t { None, Timeout, InvalidCompletion };
struct LinkStateDevice {
    NvmeState nvme{};
    SubmitState submit{};
    Fault fault = Fault::None;
    nvme::Completion rejected{}; // the entry behind Fault::InvalidCompletion
};
struct DeviceLink : IoLinkDevice {
    uint64_t link_id = 0, timeout_ns = 0;
    uint64_t wall_clock_hz = 0; // rate of wall_clock64() on this GPU
    NvmeQueue queue{};
    Doorbell doorbell{};
    const BufferMap* buffers = nullptr; // kMaxBuffers entries owned by the context
    LinkStateDevice state{};
    LinkStatistics statistics{};
};

enum class LinkLifecycle : uint32_t { Empty, Prepared, Ready, Closing, RecoveryRequired };
// Host descriptor, not a GPU object. Fields are inspectable but library-managed.
struct IoLink {
    IoContext* context = nullptr;
    uint64_t link_id = 0;
    NvmeQueue queue{};
    DeviceLink* device = nullptr;
    detail::LinkResources* resources = nullptr; // implementation-owned identity
    IoLink() = default;
    IoLink(const IoLink&) = delete;
    IoLink& operator=(const IoLink&) = delete;
};
} // namespace mflashkv::hip::direct

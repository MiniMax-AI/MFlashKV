#pragma once
#include "batch.hpp"
#include "nvme.hpp"
#include "efa_uapi.h"
#include <cstdint>

struct ibv_mr;
struct ibv_qp;
struct ibv_cq;

// Compile-time capacity. Each link uses the depth reported by its endpoint.
#ifndef MFLASHKV_IO_DEPTH
#define MFLASHKV_IO_DEPTH 2048
#endif

namespace mflashkv::efa {
struct IoContext;
namespace detail {
struct LinkResources;
} // namespace detail

inline constexpr uint32_t kQueueDepth = MFLASHKV_IO_DEPTH;
inline constexpr uint32_t kMaxWaveRequests = kQueueDepth - 1;
static_assert(kQueueDepth == 128 || kQueueDepth == 256 || kQueueDepth == 512 || kQueueDepth == 1024 ||
                  kQueueDepth == 2048,
              "EFA links support NVMe queue depths 128, 256, 512, 1024 and 2048.");
// EC2 instance-store controllers report MQES=128, so EFA links also accept depth 128.
#if defined(__CUDACC__)
__host__ __device__
#endif
    inline constexpr bool valid_queue_depth(uint32_t depth) {
    return depth >= 128 && depth <= 2048 && !(depth & (depth - 1)) && depth <= kQueueDepth;
}
// EFA send-queue entries per link. Every EFA WQE is signaled; a wave never
// keeps more than this many in flight.
inline constexpr uint32_t kSqEntries = 1024;
inline constexpr uint32_t kCqEntries = 2048;
// Receive CQ entries: one unsolicited write-with-immediate per NVMe command.
inline constexpr uint32_t kRxEntries = 4096;
// Writes that fail with an unresponsive, unknown or unreachable peer (EFA status 13, 14, 15) within
// this window after a link's first post are re-posted, each at most once per backoff: the target
// may not have created its address handle for this initiator yet.
inline constexpr uint64_t kRetryWindowNs = 1000000000ull, kRetryBackoffNs = 10000000ull;
static_assert(kRxEntries >= kQueueDepth);
static_assert(sizeof(mflashkv_efa_command) == 64);

struct LinkStatistics {
    uint64_t nvme_submitted = 0;
    uint64_t completions = 0; // target pushes observed on the receive CQ
    uint64_t rdma_ops = 0;    // EFA WQEs posted by the GPU
    uint64_t batches = 0;
    uint64_t failures = 0;
    uint64_t retries = 0; // WQEs re-posted within kRetryWindowNs
};

struct alignas(4096) LocalStorage {
    mflashkv_efa_command commands[kQueueDepth];
    uint32_t write_ack; // target writes here to complete write commands
};
struct RemoteNvme {
    uint32_t ssd_id = 0;
    uint32_t nsid = 0;
    uint32_t qid = 0;
    uint32_t lba_bytes = 0;
    uint64_t ns_blocks = 0;
    uint32_t depth = 0;
    uint32_t buffer_slots = 0;
    uint64_t first_block = 0;
    uint64_t block_count = 0;
};
// The command ring lives in target DRAM (current EC2 instances do not allow EFA
// MRs over NVMe BAR space); the target relay forwards records to the SQ.
struct RemoteMemory {
    mflashkv_region cmd{}, data{};
    uint64_t data_dma[kQueueDepth]{};
};
// GPU-visible view of the link's EFA SRD queue pair: the send queue's LLQ ring
// and doorbell in the EFA BAR (mapped with cudaHostRegisterIoMemory) and both
// CQs, which live in GPU memory (EFADV_CQ_INIT_FLAGS_EXT_MEM_DMABUF).
struct EfaQueue {
    uint8_t* sq_ring = nullptr;
    uint32_t* sq_doorbell = nullptr;
    const uint8_t* cq_ring = nullptr;
    const uint8_t* rx_ring = nullptr;
    uint32_t sq_entries = 0, sq_entry_size = 0;
    uint32_t cq_entries = 0, cq_entry_size = 0;
    uint32_t rx_entries = 0, rx_entry_size = 0;
    uint32_t remote_qpn = 0, qkey = 0; // the target QP and its QKEY
    uint16_t ah = 0;
};
struct NvmeState {
    uint32_t sq_tail = 0;
    uint16_t next_cid = 0;
};
struct NicState {
    uint32_t sq_pc = 0;   // WQEs posted
    uint32_t sq_rung = 0; // WQEs covered by the last doorbell
    uint32_t cq_ci = 0;   // send CQEs consumed
    uint32_t rx_ci = 0;   // receive CQEs consumed
    uint64_t first_post_ns = 0;
};
// Parameters of an in-flight WQE, kept so a retryable failure can be re-posted.
struct PostedWqe {
    uint64_t remote = 0, local = 0, posted_ns = 0;
    uint32_t rkey = 0, lkey = 0, bytes = 0, op = 0;
};
struct SubmitState {
    uint32_t count = 0;
    uint16_t base_cid = 0;
    Operation op = Operation::Read;
    uint64_t deadline_ns = 0;
};
struct LinkStateDevice {
    NvmeState nvme{};
    NicState nic{};
    SubmitState submit{};
    uint32_t fault = 0;
    uint32_t nic_error = 0;                  // last failing EFA completion status, 0xffff for a timeout
    uint64_t issued_ns = 0, finished_ns = 0; // %globaltimer at the last submit and finish
};
struct DeviceLink : IoLinkDevice {
    uint64_t link_id = 0, timeout_ns = 0;
    LocalStorage* storage = nullptr;
    uint32_t storage_key = 0; // lkey == rkey on EFA
    RemoteNvme nvme{};
    RemoteMemory memory{};
    EfaQueue nic{};
    LinkStateDevice state{};
    LinkStatistics statistics{};
    PostedWqe posted[kSqEntries]{};
};

enum class LinkLifecycle : uint32_t { Empty, Prepared, Ready, Closing, RecoveryRequired };
struct NicPeer {
    uint32_t qpn = 0;
    uint8_t gid[16]{};
};
// Host descriptor, not a GPU object. Fields are inspectable but library-managed.
struct IoLink {
    IoContext* context = nullptr;
    uint64_t link_id = 0;
    RemoteNvme nvme{};
    NicPeer self{}, peer{};
    DeviceLink* device = nullptr;
    detail::LinkResources* resources = nullptr;
    IoLink() = default;
    IoLink(const IoLink&) = delete;
    IoLink& operator=(const IoLink&) = delete;
};
} // namespace mflashkv::efa

#pragma once
#include "batch.hpp"
#include "nvme.hpp"
#include "target_uapi.h"
#include <cstdint>

struct ibv_mr;

// Compile-time capacity. Each link uses the depth reported by its endpoint.
#ifndef MFLASHKV_IO_DEPTH
#define MFLASHKV_IO_DEPTH 2048
#endif

namespace mflashkv::kunlunxin {
struct IoContext;
namespace detail {
struct LinkResources;
struct RdmaQueue {
    uint32_t qpn = 0;
    uint32_t cqn = 0;
    uint32_t sq_depth = 0;
    uint32_t cq_depth = 0;
    uint64_t sq_base = 0;
    uint64_t sq_dbrec = 0;
    uint64_t sq_dbreg = 0;
    uint64_t cq_base = 0;
    uint64_t cq_dbrec = 0;
    uint64_t ordering_scratch_rdma_addr = 0;
    uint32_t ordering_scratch_lkey = 0;
    uint32_t reserved = 0;
};
} // namespace detail

inline constexpr uint32_t kQueueDepth = MFLASHKV_IO_DEPTH;
// Maximum requests in one device submit on one QP. IoBatch may issue several waves.
inline constexpr uint32_t kMaxWaveRequests = kQueueDepth - 1;
static_assert(kQueueDepth == 256 || kQueueDepth == 512 || kQueueDepth == 1024 || kQueueDepth == 2048,
              "The target supports NVMe queue depths 256, 512, 1024 and 2048.");

#if defined(__xpu__)
__host__ __device__
#endif
inline constexpr bool valid_queue_depth(uint32_t depth) {
    return (depth == 256 || depth == 512 || depth == 1024 || depth == 2048) && depth <= kQueueDepth;
}

struct LinkStatistics {
    uint64_t nvme_submitted = 0;
    uint64_t cq_reads = 0;   // snapshot rounds; a wrapped snapshot has two WQEs
    uint64_t data_reads = 0; // payload blocks (4 or 8 KiB) fetched, including retries
    uint64_t sq_doorbells = 0;
    uint64_t cq_doorbells = 0;
    uint64_t rdma_ops = 0;
    uint64_t batches = 0;
    uint64_t failures = 0;    // waves that failed during transport completion
    uint64_t nvme_errors = 0; // validated NVMe CQEs with nonzero status
};

struct alignas(4096) LocalStorage {
    nvme::Command nvme_sq_staging[kQueueDepth];
    nvme::Completion nvme_cq_snapshot[kQueueDepth];
    uint32_t sq_doorbell_value;
    uint32_t cq_doorbell_value;
    uint64_t ordering_scratch;
};

struct RemoteNvme {
    uint32_t ssd_id = 0;
    uint32_t nsid = 0;
    uint32_t qid = 0;
    uint32_t lba_bytes = 0;
    uint64_t ns_lbas = 0;
    uint32_t depth = 0;
    uint32_t buffer_slots = 0;
    uint32_t block_bytes = kBlockBytes; // 4096 (single-page PRP1) or 8192 (2-page PRP2)
    uint32_t reserved = 0;
    uint64_t first_block = 0;
    uint64_t block_count = 0;
};

struct RemoteMemory {
    mflashkv_region sq{}, cq{}, data{}, sqdb{}, cqdb{};
    uint64_t data_dma[kQueueDepth]{};
    uint32_t buffer_kind = 0;
};

struct NicPeer {
    uint32_t qpn = 0;
    uint8_t gid[16]{};
};

#if defined(__xpu__)
#define MFLASHKV_KUNLUNXIN_GM __global_ptr__
#else
#define MFLASHKV_KUNLUNXIN_GM
#endif

struct LinkLocalDevice {
    MFLASHKV_KUNLUNXIN_GM LocalStorage* storage = nullptr; // Kunlunxin HBM device pointer for GM2LM/LM2GM
    uint64_t storage_rdma_addr = 0;                  // Kunlun PeerMem RDMA address for mlx5 DMA
    uint32_t lkey = 0;
    uint32_t reserved = 0;
};

struct LinkRemoteDevice {
    RemoteNvme nvme{};
    RemoteMemory memory{};
    MFLASHKV_KUNLUNXIN_GM detail::RdmaQueue* connection = nullptr;
};

struct NvmeState {
    uint32_t sq_tail = 0, cq_head = 0, cq_phase = 1;
    uint16_t next_cid = 0;
    uint16_t reserved = 0;
};

struct NicState {
    uint32_t sq_pi = 0;
    uint32_t sq_pending_blocks = 0;
    uint32_t last_cqe_wqe = 0xFFFFFFFFu;
    uint32_t reserved = 0;
};

struct SubmitState {
    uint32_t count = 0; // zero when no wave is in flight
    uint16_t base_cid = 0;
    uint16_t reserved = 0;
    Operation op = Operation::Read;
    uint32_t pad = 0;
    uint64_t start_cycles = 0;
    uint64_t timeout_cycles = 0;
};

struct LinkStateDevice {
    NvmeState nvme{};
    NicState nic{};
    SubmitState submit{};
    uint32_t fault = 0;
    uint32_t fused_cooldown = 0; // adaptive Fused cooldown (remaining CQ-first waves)
};

struct DeviceLink : IoLinkDevice {
    uint64_t link_id = 0;
    uint64_t timeout_ns = 0;
    LinkLocalDevice local{};
    LinkRemoteDevice remote{};
    detail::RdmaQueue qp_inline{};
    LinkStateDevice state{};
    LinkStatistics statistics{};
};

enum class LinkLifecycle : uint32_t { Empty, Prepared, Ready, Closing, RecoveryRequired };

struct LinkLocal {
    LocalStorage* storage = nullptr; // library-owned Kunlunxin HBM command/completion staging
    uint64_t storage_rdma_addr = 0;  // PeerMem RDMA address for control storage
    ibv_mr* mr = nullptr;            // registration for control storage, not payload
};

struct LinkConnection {
    NicPeer peer{}, self{};
};

struct LinkRemote {
    LinkConnection connection{};
    RemoteNvme nvme{};
    RemoteMemory memory{};
};

// Host descriptor, not a Kunlunxin device object. Fields are inspectable but library-managed.
// Explicit close is required; the context retains cleanup records on failures.
struct IoLink {
    IoContext* context = nullptr;
    uint64_t link_id = 0;
    LinkLocal local{};
    LinkRemote remote{};
    DeviceLink* device = nullptr;
    detail::LinkResources* resources = nullptr;
    IoLink() = default;
    IoLink(const IoLink&) = delete;
    IoLink& operator=(const IoLink&) = delete;
};
} // namespace mflashkv::kunlunxin

#undef MFLASHKV_KUNLUNXIN_GM

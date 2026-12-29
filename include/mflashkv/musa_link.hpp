#pragma once
#include "batch.hpp"
#include "nvme.hpp"
#include "target_uapi.h"

struct ibv_mr;

#ifndef MFLASHKV_IO_DEPTH
#define MFLASHKV_IO_DEPTH 2048
#endif

namespace mflashkv::musa {
struct IoContext;
inline constexpr uint32_t kQueueDepth = MFLASHKV_IO_DEPTH;
inline constexpr uint32_t kMaxWaveRequests = kQueueDepth - 1;
#if defined(__MUSACC__)
__host__ __device__
#endif
inline constexpr bool valid_queue_depth(uint32_t depth) {
    return (depth == 256 || depth == 512 || depth == 1024 || depth == 2048) && depth <= kQueueDepth;
}
static_assert(valid_queue_depth(kQueueDepth), "DEPTH must be 256, 512, 1024 or 2048");

enum class ReadPolicy : uint32_t { Fused, Pipelined };
enum class LinkLifecycle : uint32_t { Empty, Prepared, Ready, Closing, RecoveryRequired };
enum class LinkTransport : uint32_t { None, RoCE, Local };
struct LinkStatistics {
    uint64_t nvme_submitted = 0, cq_reads = 0, data_reads = 0;
    uint64_t sq_doorbells = 0, cq_doorbells = 0, rdma_ops = 0, batches = 0, failures = 0;
};
struct RemoteNvme {
    uint32_t ssd_id = 0, nsid = 0, qid = 0, lba_bytes = 0;
    uint64_t ns_lbas = 0;
    uint32_t depth = 0, buffer_slots = 0;
    uint64_t first_block = 0, block_count = 0;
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
namespace detail {
// Two control segments plus six payload segments fit in two 64-byte blocks.
inline constexpr unsigned kMaxSge = 6;
struct LinkResources;
struct RdmaQueue {
    volatile uint32_t* sq;
    volatile uint8_t* cq;
    volatile uint32_t *send_db, *cq_db;
    volatile uint64_t* uar;
    uint32_t sq_size, cq_size, qpn;
    uint32_t bf_stride;
};
} // namespace detail
struct alignas(4096) LocalStorage {
    nvme::Command nvme_sq_staging[kQueueDepth];
    nvme::Completion nvme_cq_snapshot[kQueueDepth];
    uint32_t sq_doorbell_value, cq_doorbell_value, ordering_scratch;
    uint8_t seen[kQueueDepth];
    uint16_t pending_slots[kQueueDepth];
    detail::RdmaQueue connection;
};
struct LinkLocalDevice {
    LocalStorage* storage = nullptr;
    uint32_t lkey = 0;
};
struct LinkRemoteDevice {
    RemoteNvme nvme{};
    RemoteMemory memory{};
    detail::RdmaQueue* connection = nullptr;
};
struct NvmeState {
    uint32_t sq_tail = 0, cq_head = 0, cq_phase = 1;
    uint16_t next_cid = 0;
};
struct NicState {
    // Producer and pending count 64-byte blocks; consumer counts CQEs.
    uint32_t producer = 0, consumer = 0, pending = 0;
    uint32_t signal = 0, bf_offset = 0, polls = 0;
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
};
struct ClockOffsets {
    uint64_t ticks[8]{};
};
// GPU-side serialization for local NVMe doorbell writes. All queues of a local
// controller share one serializer; the leader thread of each queue CTA takes the
// lock, writes one 32-bit doorbell, drains it with __threadfence_system(), and
// releases the lock before another queue can write.
struct DoorbellSerializer {
    uint32_t lock = 0;
};
struct DeviceLink : IoLinkDevice {
    ClockOffsets offsets{};
    uint64_t link_id = 0, timeout_ns = 0;
    uint32_t ticks_per_us = 0, max_polls = 0;
    LinkLocalDevice local{};
    LinkRemoteDevice remote{};
    LinkStateDevice state{};
    LinkStatistics statistics{};
    DoorbellSerializer* doorbell_serializer = nullptr;
    uint32_t doorbell_mode = 0; // 0=lock+fence, 1=atomic pre-only, 2=atomic pre+post, 3=atomic pre-only+stride8
    LinkTransport transport = LinkTransport::RoCE;
    bool read_only = false;
};

struct LinkLocal {
    LocalStorage* storage = nullptr;
    ibv_mr* mr = nullptr; // control storage registration, not payload
};
struct LinkConnection {
    NicPeer peer{}, self{};
    uint32_t path_mtu = 0;
};
struct LinkRemote {
    LinkConnection connection{};
    RemoteNvme nvme{};
    RemoteMemory memory{};
};
// The context owns RoCE resources; local links own their controller mappings.
struct IoLink {
    IoContext* context = nullptr;
    uint64_t link_id = 0;
    LinkLocal local{};
    LinkRemote remote{};
    DeviceLink* device = nullptr;
    detail::LinkResources* resources = nullptr;
    LinkTransport transport = LinkTransport::None;
    IoLink() = default;
    IoLink(const IoLink&) = delete;
    IoLink& operator=(const IoLink&) = delete;
};
} // namespace mflashkv::musa

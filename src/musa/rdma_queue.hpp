#pragma once
#include "mflashkv/musa.hpp"
#include "mflashkv/nvme.hpp"

namespace mflashkv::musa::detail {
// Payload segments per WQE: (2 + 6) segments fill exactly two 64-byte blocks.
inline constexpr unsigned kMaxSge = 6;
// Candidate pages fetched together with one snapshot in Fused mode.
inline constexpr unsigned kFusedWindow = 64;
inline constexpr unsigned kLanes = 32;
struct LinkCounters {
    uint64_t nvme_submitted, cq_reads, data_reads;
    uint64_t sq_doorbells, cq_doorbells, rdma_ops, waves, failures;
};
struct Queue {
    volatile uint32_t* sq;
    volatile uint8_t* cq;
    volatile uint32_t *send_db, *cq_db;
    volatile uint64_t* uar;
    uint32_t sq_size, cq_size, qpn;
    // producer counts 64-byte blocks, consumer counts CQEs; pending blocks are
    // posted and not yet reclaimed by a completion.
    uint32_t producer, consumer, pending;
    uint32_t signal; // NIC block of the WQE that requests the next completion
    uint32_t bf_stride, bf_offset;
};
struct alignas(4096) Storage {
    nvme::Command cmd[kQueueDepth];
    nvme::Completion cqe[kQueueDepth];
    uint32_t sq_tail, cq_head, scratch;
    uint8_t seen[kQueueDepth];
    uint64_t dma[kQueueDepth];
};
struct DeviceLink : IoLinkDevice {
    Queue nic;
    Storage* local;
    uint32_t key, qid, nsid, lbas, depth, ssd_id;
    const uint64_t* dma;
    mflashkv_region sq, cq, data, sqdb, cqdb;
    uint64_t first, blocks;
    uint32_t max_polls, polls;
    uint32_t tail, head, phase, count, fault;
    // Requests whose page reads were posted but not yet covered by a completion
    // run from `unconfirmed`; `wave` is the first request of the current wave.
    uint32_t wave, unconfirmed;
    uint16_t cid, base;
    Operation op;
    ReadPolicy policy;
    LinkCounters stats;
};
} // namespace mflashkv::musa::detail

#pragma once
#include "batch.hpp"
#include "target_uapi.h"
#include <cerrno>
#include <cstddef>
#include <musa_runtime_api.h>
#include <type_traits>

namespace mflashkv::musa {
// Build-time capacity. Each link uses the depth reported by its endpoint.
#ifndef MFLASHKV_MUSA_DEPTH
#define MFLASHKV_MUSA_DEPTH 2048
#endif
inline constexpr uint32_t kQueueDepth = MFLASHKV_MUSA_DEPTH;
inline constexpr bool valid_queue_depth(uint32_t depth) {
    return (depth == 256 || depth == 512 || depth == 1024 || depth == 2048) && depth <= kQueueDepth;
}
// mp_31 has no device clock that is comparable across kernel launches, so a
// wave cannot have an elapsed-time deadline. LinkOptions::deadline_us is
// rejected with -ENOTSUP; max_polls bounds finish polling only.
inline constexpr bool kElapsedDeadlines = false;

// Pipelined reads each NVMe CQ snapshot first and fetches only successful
// pages. Fused posts the snapshot and the candidate pages in one NIC submission.
enum class ReadPolicy : uint32_t { Fused, Pipelined };
enum class LinkLifecycle : uint32_t { Empty, Prepared, Ready, Closing, RecoveryRequired };
struct LinkStatistics {
    uint64_t nvme_submitted = 0;
    uint64_t cq_reads = 0;   // CQ snapshot rounds; a wrapped snapshot has two WQEs
    uint64_t data_reads = 0; // 4 KiB page fetches, including retries; not WQEs
    uint64_t sq_doorbells = 0;
    uint64_t cq_doorbells = 0;
    uint64_t rdma_ops = 0;   // WQEs posted to the local NIC, excluding ring padding
    uint64_t waves = 0;
    uint64_t failures = 0;
};
struct LinkState {
    LinkLifecycle lifecycle = LinkLifecycle::Empty;
    uint32_t fault = 0;      // device fault word: nonzero means the link stopped
    uint32_t depth = 0;      // negotiated NVMe queue depth
    uint32_t path_mtu = 0;   // negotiated RoCE path MTU in bytes
    uint32_t ssd_id = 0;
    LinkStatistics statistics{};
};
static_assert(std::is_trivially_copyable_v<LinkState>);
// The registered range of one IoBuffer. Requests use its address and lkey.
struct BufferView {
    uint8_t* address = nullptr;
    uint64_t bytes = 0;
    uint32_t lkey = 0;
};
static_assert(std::is_trivially_copyable_v<BufferView>);

struct IoContext;
struct IoLink;
struct IoBuffer;
struct ContextOptions {
    int gpu = 0;
    const char* hca = nullptr;
    int gid_index = -1;
    unsigned port = 1, rd_atomic = 16;
    uint32_t path_mtu = 0;     // local MTU limit in bytes; zero uses the port's active MTU
    uint32_t traffic_class = 0;
};
struct LinkOptions {
    mflashkv_endpoint endpoint{};
    uint64_t first_block = 0, block_count = 0;
    uint32_t ssd_id = 0;       // application-assigned identity of the SSD or namespace
    // Rejected while !kElapsedDeadlines.
    uint32_t deadline_us = 0;
    // Bounds RNIC polls per wave. This does not include the gap between the
    // two launches.
    uint32_t max_polls = 10000000;
};
// Serialize host calls. Retire graphs and stop submissions before cleanup.
int create_context(const ContextOptions&, IoContext**);
int register_buffer(IoContext*, void* address, size_t bytes, IoBuffer**);
uint32_t local_key(const IoBuffer*);
int local_view(const IoBuffer*, BufferView*);
int unregister_buffer(IoBuffer**);
// Smaller endpoints than kQueueDepth are accepted; larger ones, other depths,
// HBM targets and deadlines are rejected before any queue pair is created.
int prepare_link(IoContext*, const LinkOptions&, IoLink**, mflashkv_endpoint* peer);
int activate_link(IoLink*);
IoLinkDevice* device_handle(const IoLink*);
// Query only after stream synchronization. Returns -EIO on a poisoned link.
int check_link(const IoLink*);
// Copies the lifecycle, fault, negotiated depth and MTU, and cumulative
// statistics. Call only after stream synchronization.
int query_link_state(const IoLink*, LinkState*);
int submit_batches(const IoBatch*, uint32_t, musaStream_t, Operation);
// The policy is read at launch or capture and applies to all waves and links.
// A write never fetches payload. Fused is the default.
int finish_batches(const IoBatch*, uint32_t, musaStream_t, ReadPolicy policy = ReadPolicy::Fused);
int close_link(IoLink**);
// Also closes remaining children. Retain memory on failure; -EOWNERDEAD
// requires process recovery. Successful close invalidates child handles.
int close_context(IoContext**);
} // namespace mflashkv::musa

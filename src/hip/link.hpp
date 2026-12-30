#pragma once
#include "mflashkv/io.hpp"
#include "mflashkv/nvme.hpp"

namespace xio::rdma_ep {
class QueuePair;
}

namespace mflashkv {
inline constexpr bool valid_queue_depth(uint32_t depth) {
    return (depth == 256 || depth == 512 || depth == 1024 || depth == 2048) && depth <= kQueueDepth;
}
static_assert(valid_queue_depth(kQueueDepth), "DEPTH must be 256, 512, 1024 or 2048");

struct alignas(4096) LocalStorage {
    nvme::Command nvme_sq_staging[kQueueDepth];
    nvme::Completion nvme_cq_snapshot[kQueueDepth];
    uint32_t sq_doorbell_value;
    uint32_t cq_doorbell_value;
    // Destination of the ordering Read; its value is never inspected.
    uint64_t ordering_scratch;
};
struct LinkLocalDevice {
    LocalStorage* storage = nullptr;
    uint32_t lkey = 0;
};
struct LinkRemoteDevice {
    RemoteNvme nvme{};
    RemoteMemory memory{};
    // rocm-xio's GPU-resident queue pair, dedicated to this remote.
    xio::rdma_ep::QueuePair* connection = nullptr;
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
struct NicState {
    uint32_t unrung = 0;          // WQEs written since the last NIC doorbell
    uint32_t reads_in_flight = 0; // RDMA Reads posted since the last drain
};
struct LinkStateDevice {
    NvmeState nvme{};
    NicState nic{};
    SubmitState submit{};
    uint32_t fault = 0;
};
struct DeviceLink : IoLinkDevice {
    uint64_t link_id = 0, timeout_ns = 0;
    uint64_t wall_clock_hz = 0; // rate of wall_clock64() on this GPU
    uint32_t rd_atomic = 0;     // outstanding RDMA Reads the target accepts
    LinkLocalDevice local{};
    LinkRemoteDevice remote{};
    LinkStateDevice state{};
    LinkStatistics statistics{};
};
} // namespace mflashkv

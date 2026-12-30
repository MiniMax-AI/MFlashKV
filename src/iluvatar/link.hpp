#pragma once
#include "mflashkv/io.hpp"
#include "mflashkv/nvme.hpp"
#include <cstdint>

namespace mflashkv {

#if defined(__CUDACC__)
__host__ __device__
#endif
    inline constexpr bool valid_queue_depth(uint32_t depth) {
    return (depth == 256 || depth == 512 || depth == 1024 || depth == 2048) && depth <= kQueueDepth;
}
static_assert(valid_queue_depth(kQueueDepth),
              "The target supports NVMe queue depths 256, 512, 1024 and 2048.");

struct alignas(4096) LocalStorage {
    nvme::Command nvme_sq_staging[kQueueDepth];
    nvme::Completion nvme_cq_snapshot[kQueueDepth];
    uint32_t sq_doorbell_value;
    uint32_t cq_doorbell_value;
    // Target of the read-back that orders a doorbell against later device stores.
    uint64_t ordering_scratch;
};

// Device-visible mlx5 RC QP/CQ handle. The host maps each doorbell record, the
// UAR page and both queue buffers so a GPU CTA can post and reap WQEs directly.
struct Mlx5DeviceQp {
    volatile uint32_t* sq_buf = nullptr;
    volatile uint32_t* sq_dbrec = nullptr;
    volatile uint64_t* uar = nullptr;
    volatile uint8_t* cq_buf = nullptr;
    volatile uint32_t* cq_dbrec = nullptr;
    uint32_t qpn = 0;
    uint32_t sq_wqe_num = 0;
    uint32_t sq_wqe_mask = 0;
    uint32_t cq_cqe_num = 0;
    uint32_t cq_cqe_mask = 0;
    uint32_t cq_ci = 0;
    uint32_t last_cqe_syndrome = 0;
};

struct LinkLocalDevice {
    LocalStorage* storage = nullptr;
    uint32_t lkey = 0;
};

struct LinkRemoteDevice {
    RemoteNvme nvme{};
    RemoteMemory memory{};
    // Physically local NIC QP, logically dedicated to this remote.
    Mlx5DeviceQp* nic = nullptr;
};

struct NvmeState {
    uint32_t sq_tail = 0, cq_head = 0, cq_phase = 1;
    uint16_t next_cid = 0;
};

struct NicState {
    uint64_t sq_reclaim_index = 0;
    uint32_t sq_pending_blocks = 0; // WQEBBs, not the number of WQEs
};

struct SubmitState {
    uint32_t count = 0; // zero when no wave is in flight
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

struct DeviceLink : IoLinkDevice {
    uint64_t link_id = 0, timeout_ns = 0;
    // Converts clock64() to nanoseconds; queried per device at context creation.
    uint64_t clock_rate_khz = 500000;
    LinkLocalDevice local{};
    LinkRemoteDevice remote{};
    LinkStateDevice state{};
    LinkStatistics statistics{};
};

} // namespace mflashkv

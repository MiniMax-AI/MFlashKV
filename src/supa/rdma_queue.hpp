#pragma once

#include "mflashkv/io.hpp"
#include "mflashkv/nvme.hpp"

struct doca_gpu_dev_verbs_qp;

namespace mflashkv::detail {
static_assert(kQueueDepth == 256 || kQueueDepth == 512 || kQueueDepth == 1024 || kQueueDepth == 2048,
              "The target supports NVMe queue depths 256, 512, 1024 and 2048.");
// A link's actual depth: one the target supports and this build can hold.
inline constexpr bool valid_queue_depth(uint32_t depth) {
    return (depth == 256 || depth == 512 || depth == 1024 || depth == 2048) && depth <= kQueueDepth;
}

struct alignas(4096) LocalStorage {
    nvme::Command nvme_sq_staging[kQueueDepth];
    nvme::Completion nvme_cq_snapshot[kQueueDepth];
    uint32_t sq_doorbell_value;
    uint32_t cq_doorbell_value;
};
struct NvmeState {
    uint32_t sq_tail = 0, cq_head = 0, cq_phase = 1;
    uint16_t next_cid = 0;
};

// One in-flight batch owns this device descriptor and its RC queue pair.
struct GpuLink : IoLinkDevice {
    LocalStorage* storage = nullptr;
    uint32_t lkey = 0;
    RemoteNvme nvme{};
    RemoteMemory memory{};
    doca_gpu_dev_verbs_qp* qp = nullptr;
    uint32_t poll_budget = 0, burst_limit = 0;
    uint64_t cq_ci = 0; // statistics.rdma_ops is the SQ producer index
    NvmeState state{};
    uint32_t active = 0;
    Operation op = Operation::Read;
    uint32_t fault = 0;
    LinkStatistics statistics{};
    alignas(8) uint32_t seen[(kQueueDepth + 31) / 32]{};
};
static_assert(std::is_trivially_copyable_v<GpuLink>);
static_assert(alignof(LocalStorage) == 4096);
} // namespace mflashkv::detail

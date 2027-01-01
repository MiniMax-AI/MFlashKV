#pragma once
#include "link.hpp"

struct ibv_mr;

namespace mflashkv::detail {
struct GpuAllocation {
    void* base = nullptr;
    void* address = nullptr;
    size_t bytes = 0;
};
struct HostMapping {
    void* host = nullptr;
    size_t bytes = 0;
    bool registered = false;
};
struct LinkResources {
    LinkLifecycle lifecycle = LinkLifecycle::Empty;
    DeviceLink* device = nullptr;
    // RoCE links belong to their context.
    GpuAllocation storage{};
    ibv_mr* storage_mr = nullptr;
    // Local links own the target claim and mappings.
    int gpu = 0, target_fd = -1;
    HostMapping doorbells{}, queues{}, data{};
    void* hbm = nullptr;
};

int hip_failure(hipError_t);
int wall_clock_rate(int gpu, uint64_t& hz);
int import_geometry(LinkRemoteDevice&, const mflashkv_endpoint&, uint32_t ssd_id, uint64_t first,
                    uint64_t count);
int import_slots(RemoteMemory&, const mflashkv_endpoint&);
int query_roce_link(const IoLink*, LinkLifecycle*);
int close_roce_link(IoLink*);
} // namespace mflashkv::detail

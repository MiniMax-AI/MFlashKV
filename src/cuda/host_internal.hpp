#pragma once
#include "mflashkv/cuda.hpp"
#include <cuda.h>
#include <infiniband/verbs.h>
#include <doca_verbs.h>
#include <memory>
#include <string>
#include <vector>
#include <map>

namespace mflashkv::cuda::detail {
struct GpuAllocation {
    void* base = nullptr;
    void* address = nullptr;
    size_t bytes = 0;
};
struct HostMapping {
    void* gpu = nullptr;
    uint32_t references = 0;
    bool mmio = false;
};
struct LinkResources {
    IoContext* context = nullptr;
    uint64_t id = 0;
    LinkLifecycle lifecycle = LinkLifecycle::Empty;
    DeviceLink* device = nullptr;
    GpuAllocation storage{}, backend{};
    ibv_mr* storage_mr = nullptr;
    ibv_mr* backend_mr = nullptr;
    doca_verbs_qp* qp = nullptr;
    doca_verbs_cq* cq = nullptr;
    NicPeer self{}, peer{};
    std::vector<uintptr_t> mappings;
};
struct BufferResources {
    ibv_mr* mr = nullptr;
};
} // namespace mflashkv::cuda::detail

namespace mflashkv::cuda {
struct IoContext {
    ContextOptions options{};
    std::string hca;
    doca_verbs_context* verbs = nullptr;
    doca_verbs_pd* verbs_pd = nullptr;
    // Borrowed ibverbs views; their owners are the DOCA objects above.
    ibv_context* nic = nullptr;
    uint32_t max_path_mtu = 0;
    bool ooo_reads = false;
    bool mcst = false; // software memory consistency for GPUs without RDMA write ordering
    ibv_pd* pd = nullptr;
    bool closing = false, process_exit_required = false;
    uint64_t next_link_id = 1;
    std::map<uintptr_t, detail::HostMapping> mappings;
    std::vector<std::unique_ptr<detail::LinkResources>> links;
    std::vector<std::unique_ptr<detail::BufferResources>> buffers;
};
} // namespace mflashkv::cuda

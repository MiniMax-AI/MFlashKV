#pragma once
#include "mflashkv/musa.hpp"
#include <cstddef>
#include <vector>
#ifndef MFLASHKV_MUSA_LOCAL_ONLY
#include <infiniband/verbs.h>
#endif

namespace mflashkv::musa {
namespace detail {
#ifndef MFLASHKV_MUSA_LOCAL_ONLY
int close_roce_link(IoLink*);
int query_roce_link(const IoLink*, LinkLifecycle*);

struct Mapping {
    void* base{};
    void* device{};
    size_t bytes{};
    unsigned refs{};
    bool mmio{};
    Mapping* next{};
};
#endif

struct LocalMapping {
    void* host = nullptr;
    size_t bytes = 0;
    bool registered = false;
};

struct LinkResources {
#ifndef MFLASHKV_MUSA_LOCAL_ONLY
    IoContext* ctx{};
    LinkResources* next{};
    ibv_qp* qp{};
    ibv_cq* cq{};
    ibv_td* td{};
    ibv_pd* parent{};
    Mapping* mappings[5]{};
    unsigned nmaps{};
    ibv_mr* mr{};
    LocalStorage* local{};
    bool isolated{}, connected{};
    uint32_t peer_qpn{};
    ibv_gid peer_gid{};
#endif
    DeviceLink* device{};
    LinkLifecycle lifecycle = LinkLifecycle::Empty;
    // Local links have no IoContext; retain the GPU, target fd, DMA table and mapped regions.
    int gpu = 0;
    int target_fd = -1;
    void* hbm_ipc_ptr = nullptr;
    uint64_t* dma_table = nullptr;
    std::vector<LocalMapping> local_mappings;
};

#ifndef MFLASHKV_MUSA_LOCAL_ONLY
struct BufferResources {
    BufferResources* next{};
    ibv_mr* mr{};
};
#endif
} // namespace detail

#ifndef MFLASHKV_MUSA_LOCAL_ONLY
struct IoContext {
    ContextOptions options{};
    ibv_context* nic{};
    ibv_pd* pd{};
    detail::LinkResources* links{};
    detail::BufferResources* buffers{};
    detail::Mapping* maps{};
    uint64_t next_link_id = 1;
    bool closing{}, process_exit_required{};
};
#endif
} // namespace mflashkv::musa

#pragma once
#include "mflashkv/kunlunxin.hpp"
#include "ibgda_extern.h"
#include <infiniband/verbs.h>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mflashkv::kunlunxin {
namespace detail {
namespace xshm = baidu::xpu::bkcl::xshmem;

struct KunlunxinAllocation {
    void* base = nullptr;
    void* address = nullptr;
    void* peer_address = nullptr;
    size_t bytes = 0;
};

struct BufferResources {
    ibv_mr* mr = nullptr;
};

struct LinkResources {
    IoContext* context = nullptr;
    uint64_t id = 0;
    LinkLifecycle lifecycle = LinkLifecycle::Empty;
    NicPeer peer{}, self{};
    uint16_t peer_lid = 0;

    uint32_t path_mtu = 0;

    KunlunxinAllocation cq_alloc{};
    KunlunxinAllocation wq_alloc{};
    KunlunxinAllocation cq_dbr_alloc{};
    KunlunxinAllocation qp_dbr_alloc{};
    xshm::ibgda_mem_object_t cq_mem{};
    xshm::ibgda_mem_object_t wq_mem{};
    xshm::ibgda_mem_object_t cq_dbr_mem{};
    xshm::ibgda_mem_object_t qp_dbr_mem{};
    void* uar = nullptr;
    void* uar_hptr = nullptr;
    void* uar_dptr = nullptr;
    uint32_t uar_size = 0;
    xshm::ibgda_cq_t send_cq{};
    xshm::ibgda_cq_t recv_cq{};
    xshm::ibgda_qp_t qp{};
    bool send_cq_created = false;
    bool recv_cq_created = false;
    bool qp_created = false;

    KunlunxinAllocation storage{};
    ibv_mr* storage_mr = nullptr;
    RdmaQueue* backend = nullptr;
    DeviceLink* device = nullptr;
};
} // namespace detail

struct IoContext {
    ContextOptions options{};
    std::string hca;
    ibv_context* nic = nullptr;
    ibv_pd* pd = nullptr;
    uint32_t max_path_mtu = 0;
    uint8_t link_layer = 0;
    uint16_t lid = 0;
    uint64_t next_link_id = 1;
    bool closing = false;
    bool process_exit_required = false;
    std::vector<std::unique_ptr<detail::LinkResources>> links;
    std::vector<std::unique_ptr<detail::BufferResources>> buffers;
};
} // namespace mflashkv::kunlunxin

#pragma once
#include "mflashkv/musa.hpp"
#ifndef MFLASHKV_MUSA_LOCAL_ONLY
#include <infiniband/verbs.h>
#endif

namespace mflashkv::musa {
namespace detail {
int calibrate_clock(uint32_t& ticks_per_us, ClockOffsets& offsets, uint64_t timeout_ns);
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
struct LocalController;
struct LinkResources {
    DeviceLink* device{};
    LinkLifecycle lifecycle = LinkLifecycle::Empty;
    LocalController* controller{};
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
};
struct BufferResources {
    BufferResources* next{};
    ibv_mr* mr{};
};
} // namespace detail

#ifndef MFLASHKV_MUSA_LOCAL_ONLY
struct IoContext {
    ContextOptions options{};
    ClockOffsets offsets{};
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

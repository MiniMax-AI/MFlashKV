#pragma once
#include "rdma_queue.hpp"
#include <infiniband/verbs.h>

namespace mflashkv::musa {
using namespace detail;
struct Mapping {
    void* base{};
    void* device{};
    size_t bytes{};
    unsigned refs{};
    bool mmio{};
    Mapping* next{};
};
struct IoContext {
    ContextOptions options{};
    ibv_context* nic{};
    ibv_pd* pd{};
    IoLink* links{};
    IoBuffer* buffers{};
    Mapping* maps{};
    bool closing{};
};
struct IoLink {
    IoContext* ctx{};
    IoLink* next{};
    ibv_qp* qp{};
    ibv_cq* cq{};
    ibv_td* td{};
    ibv_pd* parent{};
    Mapping* mappings[5]{};
    unsigned nmaps{};
    ibv_mr* mr{};
    Storage* local{};
    DeviceLink* device{};
    bool prepared{}, active{}, isolated{}, connected{};
    uint32_t peer_qpn{}, depth{}, mtu{}, ssd_id{};
    ibv_gid peer_gid{};
};
struct IoBuffer {
    IoContext* ctx{};
    IoBuffer* next{};
    ibv_mr* mr{};
    BufferView view{};
};
} // namespace mflashkv::musa

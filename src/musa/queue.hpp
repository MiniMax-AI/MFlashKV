#pragma once
#include "mflashkv/musa.hpp"
#include "mflashkv/nvme.hpp"

namespace mflashkv::musa::detail {
inline constexpr unsigned depth = 256;
struct Queue {
    volatile uint32_t* sq;
    volatile uint8_t* cq;
    volatile uint32_t *send_db, *cq_db;
    volatile uint64_t* uar;
    uint32_t sq_size, cq_size, qpn, producer, consumer;
    uint32_t bf_stride, bf_offset;
};
struct alignas(4096) Storage {
    nvme::Command cmd[depth];
    nvme::Completion cqe;
    uint32_t sq_tail, cq_head, scratch;
};
struct DeviceLink : IoLinkDevice {
    Queue nic;
    Storage* local;
    uint32_t key, qid, nsid, lbas;
    mflashkv_region sq, cq, data, sqdb, cqdb;
    uint64_t dma[depth], first, blocks;
    uint32_t max_polls, polls;
    uint32_t tail, head, phase, count, fault;
    uint16_t cid, base;
    Operation op;
};
} // namespace mflashkv::musa::detail

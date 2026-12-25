#pragma once
#include "mflashkv/musa_link.hpp"
#include <cerrno>

namespace mflashkv::musa::detail {
inline int validate_roce_endpoint(const mflashkv_endpoint& endpoint, mflashkv_buffer_kind expected) {
    const auto depth = endpoint.depth;
    const bool hbm = endpoint.buffer_kind == MFLASHKV_BUFFER_HBM;
    if ((!hbm && endpoint.buffer_kind != MFLASHKV_BUFFER_DRAM) || endpoint.buffer_kind != expected ||
        !valid_queue_depth(depth))
        return -ENOTSUP;
    if (endpoint.abi != MFLASHKV_ABI || !mflashkv_valid_path_mtu(endpoint.path_mtu) || !endpoint.qpn ||
        !endpoint.nsid || !endpoint.qid || endpoint.qid > MFLASHKV_QPS || endpoint.buffer_slots != depth ||
        endpoint.lba_bytes < 512 || endpoint.lba_bytes > kBlockBytes ||
        (endpoint.lba_bytes & (endpoint.lba_bytes - 1)))
        return -EINVAL;

    auto region = [](const mflashkv_region& mr, uint32_t bytes) {
        return mr.addr && mr.rkey && mr.bytes >= bytes && mr.addr <= UINT64_MAX - mr.bytes;
    };
    if (!region(endpoint.sq, depth * sizeof(nvme::Command)) ||
        !region(endpoint.cq, depth * sizeof(nvme::Completion)) ||
        !region(endpoint.data, depth * kBlockBytes) || !region(endpoint.sqdb, 4) ||
        !region(endpoint.cqdb, 4) || endpoint.sqdb.bytes != 4 || endpoint.cqdb.bytes != 4)
        return -EINVAL;
    if (hbm && (endpoint.sq.bytes != MFLASHKV_SQ_BYTES || endpoint.cq.bytes != MFLASHKV_CQ_BYTES ||
                endpoint.data.bytes != MFLASHKV_DATA_BYTES ||
                ((endpoint.sq.addr | endpoint.cq.addr | endpoint.data.addr) & (kBlockBytes - 1))))
        return -EINVAL;

    uint8_t gid = 0;
    for (uint8_t byte : endpoint.gid)
        gid |= byte;
    if (!gid)
        return -EINVAL;
    for (uint32_t slot = 0; slot < depth; ++slot)
        if (!endpoint.data_dma[slot] || (endpoint.data_dma[slot] & (kBlockBytes - 1)))
            return -EINVAL;
    return 0;
}
}

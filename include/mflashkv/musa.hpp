#pragma once
#include "batch.hpp"
#include "target_uapi.h"
#include <musa_runtime_api.h>
#include <cstddef>

namespace mflashkv::musa {
struct IoContext;
struct IoLink;
struct IoBuffer;
struct ContextOptions {
    int gpu = 0;
    const char* hca = nullptr;
    int gid_index = -1;
    unsigned port = 1, rd_atomic = 16;
};
struct LinkOptions {
    mflashkv_endpoint endpoint{};
    uint64_t first_block = 0, block_count = 0;
    // mp_31 lacks an across-kernel global timer. Bound total RNIC polls per
    // wave instead; this does not include the gap between the two launches.
    uint32_t max_polls = 10000000;
};
// Serialize host calls. Retire graphs and stop submissions before cleanup.
int create_context(const ContextOptions&, IoContext**);
int register_buffer(IoContext*, void* address, size_t bytes, IoBuffer**);
uint32_t local_key(const IoBuffer*);
int unregister_buffer(IoBuffer**);
int prepare_link(IoContext*, const LinkOptions&, IoLink**, mflashkv_endpoint* peer);
int activate_link(IoLink*);
IoLinkDevice* device_handle(const IoLink*);
// Query only after stream synchronization. Returns -EIO on a poisoned link.
int check_link(const IoLink*);
int submit_batches(const IoBatch*, uint32_t, musaStream_t, Operation);
int finish_batches(const IoBatch*, uint32_t, musaStream_t);
int close_link(IoLink**);
// Also closes remaining children. Retain memory on failure; -EOWNERDEAD
// requires process recovery. Successful close invalidates child handles.
int close_context(IoContext**);
} // namespace mflashkv::musa

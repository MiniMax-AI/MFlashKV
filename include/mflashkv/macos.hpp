#pragma once
#include "batch.hpp"
#if !defined(__OBJC__) || !defined(__cplusplus)
#error "Include mflashkv/macos.hpp from Objective-C++ (.mm) sources"
#endif
#if !__has_feature(objc_arc)
#error "Compile the macOS backend and its callers with -fobjc-arc"
#endif
#import <Metal/Metal.h>
#include <cstddef>

namespace mflashkv::macos {
struct IoContext;
namespace detail {
struct LinkResources;
struct BufferResources;
} // namespace detail

struct ContextOptions {
    id<MTLDevice> device = nil; // nil selects the system default Metal device
    uint64_t timeout_ns = 5000000000ULL; // host completion wait; timeout retains active work
    uint32_t worker_threads = 4; // 1..64 dedicated host workers, independent of Metal's thread pool
};
struct LinkOptions {
    const char* path = nullptr; // existing regular file, sized in whole 4 KiB blocks
    uint64_t first_block = 0;
    uint64_t block_count = 0; // zero selects the rest of the file
    uint32_t queue_depth = 256; // 2..2048; at most depth - 1 requests per wave
    bool writable = false;
    bool sync_writes = true; // fsync each write wave before reporting Success
};
struct BufferView {
    uint8_t* address = nullptr; // MTLBuffer.contents, for constructing IoRequest
    size_t bytes = 0;
};
struct IoBuffer {
    IoContext* context = nullptr;
    BufferView view{};
    detail::BufferResources* resources = nullptr;
    IoBuffer() = default;
    IoBuffer(const IoBuffer&) = delete;
    IoBuffer& operator=(const IoBuffer&) = delete;
};
struct IoLink {
    IoContext* context = nullptr;
    IoLinkDevice* device = nullptr; // host handle for IoBatch::link; never dereference in a shader
    uint64_t block_count = 0;
    detail::LinkResources* resources = nullptr;
    IoLink() = default;
    IoLink(const IoLink&) = delete;
    IoLink& operator=(const IoLink&) = delete;
};
struct LinkState {
    bool faulted = false;
    int last_error = 0; // negative errno; zero when healthy
    uint64_t batches = 0, waves = 0;
    uint64_t read_bytes = 0, write_bytes = 0;
};

// macOS 14+, compiled with ARC. Serialize host calls on each context.
[[nodiscard]] int create_context(const ContextOptions&, IoContext**);
// Caller-owned buffers must use MTLStorageModeShared on the context's device.
// The context retains each registration until unregister_buffer or close_context.
[[nodiscard]] int register_buffer(IoContext*, id<MTLBuffer>, IoBuffer*);
[[nodiscard]] int unregister_buffer(IoBuffer*);
[[nodiscard]] int open_link(IoContext*, const LinkOptions&, IoLink*);
[[nodiscard]] int query_link_state(const IoLink*, LinkState*);
[[nodiscard]] int close_link(IoLink*);
// Returns -EBUSY while any submitted batch awaits finish_batches. On success
// invalidates all child handles, including registrations still owned by the context.
// The shared device I/O queue remains cached for the lifetime of the process.
[[nodiscard]] int close_context(IoContext**);

// Host-side descriptors/counts/results; lkey must be zero. Preflight snapshots all
// requests before starting I/O. Validation failure leaves results untouched.
// Complete GPU producers before submit; enqueue GPU consumers after finish.
// Independent links execute concurrently; one outstanding batch per link.
[[nodiscard]] int submit_batches(IoContext*, const IoBatch*, uint32_t num_batches, Operation);
// Waits for every outstanding batch in this context and reports the first I/O
// error. -ETIMEDOUT takes precedence and leaves unfinished work/resources live:
// keep result arrays and payloads alive and retry finish before releasing them.
[[nodiscard]] int finish_batches(IoContext*);
} // namespace mflashkv::macos

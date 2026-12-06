#include "mflashkv/macos.hpp"
#import <Foundation/Foundation.h>
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

using namespace mflashkv;
namespace io = mflashkv::macos;

namespace {
void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}
void check(int rc, const char* message) {
    if (rc)
        throw std::runtime_error(std::string(message) + ": " + std::strerror(-rc));
}
struct File {
    std::string path;
    int fd = -1;
    explicit File(size_t blocks = 64) {
        const char* temp = std::getenv("TMPDIR");
        path = std::string(temp ? temp : "/tmp/") + "/mflashkv-test-XXXXXX";
        fd = mkstemp(path.data());
        require(fd >= 0, "create temporary file");
        require(ftruncate(fd, off_t(blocks * kBlockBytes)) == 0, "size temporary file");
    }
    ~File() {
        if (fd >= 0)
            close(fd);
        unlink(path.c_str());
    }
};
struct Session {
    File file;
    io::IoContext* context = nullptr;
    io::IoLink link;
    io::IoBuffer registration;
    id<MTLBuffer> buffer = nil;
    explicit Session(id<MTLDevice> device, unsigned pages = 8, bool writable = true,
                     uint64_t timeout = 5000000000ULL, unsigned depth = 4)
        : file(std::max(size_t(64), size_t(pages) + 3)) {
        io::ContextOptions options;
        options.device = device;
        options.timeout_ns = timeout;
        check(io::create_context(options, &context), "create context");
        io::LinkOptions target;
        target.path = file.path.c_str();
        target.first_block = 3;
        target.block_count = std::max(32u, pages);
        target.queue_depth = depth;
        target.writable = writable;
        check(io::open_link(context, target, &link), "open link");
        buffer = [device newBufferWithLength:pages * kBlockBytes options:MTLResourceStorageModeShared];
        check(io::register_buffer(context, buffer, &registration), "register buffer");
    }
    ~Session() {
        if (context) {
            while (io::finish_batches(context) == -ETIMEDOUT)
                usleep(1000);
            if (io::close_context(&context))
                std::abort();
        }
    }
};
struct Batch {
    std::vector<IoRequest> requests;
    std::vector<IoStatus> results;
    uint32_t count;
    IoBatch descriptor;
    Batch(Session& s, unsigned n) : requests(n), results(n), count(n) {
        for (unsigned i = 0; i < n; ++i)
            requests[i] = {i, s.registration.view.address + i * kBlockBytes, 0};
        descriptor = {s.link.device, {requests.data(), &count, n}, results.data()};
    }
    void success() const {
        for (const auto& r : results)
            require(r.code == IoCode::Success, "request must succeed");
    }
};
void run(Session& s, Batch& b, Operation op) {
    check(io::submit_batches(s.context, &b.descriptor, 1, op), "submit batch");
    check(io::finish_batches(s.context), "finish batch");
    b.success();
}

void round_trip(id<MTLDevice> device) {
    Session s(device);
    Batch b(s, 8);
    for (unsigned i = 0; i < b.count * kBlockBytes; ++i)
        s.registration.view.address[i] = uint8_t(i * 13 + 7);
    run(s, b, Operation::Write);
    std::memset(s.buffer.contents, 0, s.buffer.length);
    run(s, b, Operation::Read);
    for (unsigned i = 0; i < b.count * kBlockBytes; ++i)
        require(s.registration.view.address[i] == uint8_t(i * 13 + 7), "round-trip bytes");
    uint8_t byte = 1;
    require(pread(s.file.fd, &byte, 1, 0) == 1 && byte == 0, "first_block leaves prefix intact");
    require(pread(s.file.fd, &byte, 1, 3 * kBlockBytes) == 1 && byte == 7, "first_block offset");
    io::LinkState state;
    check(io::query_link_state(&s.link, &state), "query state");
    require(!state.faulted && state.batches == 2 && state.waves == 6 &&
                state.read_bytes == s.buffer.length && state.write_bytes == s.buffer.length,
            "statistics across waves and replay");
    // Reuse the same open Metal file handle after another write.
    std::memset(s.buffer.contents, 0xd3, s.buffer.length);
    run(s, b, Operation::Write);
    std::memset(s.buffer.contents, 0, s.buffer.length);
    run(s, b, Operation::Read);
    for (unsigned i = 0; i < s.buffer.length; ++i)
        require(s.registration.view.address[i] == 0xd3, "replayed reads observe new writes");
}
void validation(id<MTLDevice> device) {
    Session s(device, 1);
    Batch b(s, 1);
    b.results[0].code = IoCode::Success;
    auto reject = [&](int expected) {
        require(io::submit_batches(s.context, &b.descriptor, 1, Operation::Read) == expected,
                "invalid batch rejected");
        require(b.results[0].code == IoCode::Success, "preflight leaves results untouched");
    };
    b.count = 2;
    reject(-EINVAL);
    b.count = 1;
    b.requests[0].block_id = s.link.block_count;
    reject(-ERANGE);
    b.requests[0].block_id = 0;
    b.requests[0].address++;
    reject(-EINVAL);
    b.requests[0].address--;
    b.requests[0].lkey = 1;
    reject(-EINVAL);
    b.requests[0].lkey = 0;
    auto* saved_count = b.descriptor.requests.count;
    b.descriptor.requests.count = nullptr;
    reject(-EINVAL);
    b.descriptor.requests.count = saved_count;
    IoBatch duplicates[] = {b.descriptor, b.descriptor};
    require(io::submit_batches(s.context, duplicates, 2, Operation::Write) == -EINVAL,
            "duplicate link rejected");
    require(b.results[0].code == IoCode::Success, "duplicate rejection has no side effects");
    uint32_t zero = 0;
    IoBatch empty{s.link.device, {nullptr, &zero, 0}, nullptr};
    check(io::submit_batches(s.context, &empty, 1, Operation::Read), "empty link");
    check(io::submit_batches(s.context, nullptr, 0, Operation::Read), "empty descriptor list");
    check(io::finish_batches(s.context), "finish empty batches");
    io::IoBuffer duplicate;
    require(io::register_buffer(s.context, s.buffer, &duplicate) == -EEXIST, "duplicate registration");
    id<MTLBuffer> private_buffer = [device newBufferWithLength:kBlockBytes
                                                     options:MTLResourceStorageModePrivate];
    require(io::register_buffer(s.context, private_buffer, &duplicate) == -EINVAL,
            "reject GPU-private memory");
    IoLinkDevice foreign;
    b.descriptor.link = &foreign;
    reject(-EINVAL);
}
void wave_boundaries(id<MTLDevice> device) {
    Session s(device, 512, true, 5000000000ULL, 256);
    for (unsigned n : {1u, 254u, 255u, 256u, 257u, 512u}) {
        Batch b(s, n);
        for (unsigned i = 0; i < n; ++i)
            std::memset(b.requests[i].address, int(i % 251 + 1), kBlockBytes);
        run(s, b, Operation::Write);
        std::memset(s.buffer.contents, 0, s.buffer.length);
        run(s, b, Operation::Read);
        for (unsigned i = 0; i < n; ++i)
            for (unsigned j = 0; j < kBlockBytes; ++j)
                require(b.requests[i].address[j] == i % 251 + 1, "wave boundary data");
    }
}
void lifecycle(id<MTLDevice> device) {
    Session s(device, 1);
    Batch b(s, 1);
    check(io::submit_batches(s.context, &b.descriptor, 1, Operation::Read), "submit");
    require(io::submit_batches(s.context, &b.descriptor, 1, Operation::Read) == -EBUSY,
            "exclusive link use");
    require(io::close_link(&s.link) == -EBUSY, "retain active link");
    require(io::unregister_buffer(&s.registration) == -EBUSY, "retain active buffer");
    require(io::close_context(&s.context) == -EBUSY, "retain active context");
    io::LinkState state;
    require(io::query_link_state(&s.link, &state) == -EBUSY, "do not race live statistics");
    // Metadata is snapshotted by submit, and registered MTLBuffers are retained.
    b.count = 0;
    b.requests[0] = {};
    s.buffer = nil;
    check(io::finish_batches(s.context), "finish snapshotted work");
    b.success();
    check(io::unregister_buffer(&s.registration), "unregister");
    check(io::unregister_buffer(&s.registration), "repeat unregister");
    check(io::close_link(&s.link), "close link");
    check(io::close_link(&s.link), "repeat close link");
    check(io::close_context(&s.context), "close context");
    check(io::close_context(&s.context), "repeat close context");
}
void multiple_links(id<MTLDevice> device) {
    Session s(device, 2);
    File other;
    io::IoLink link;
    io::LinkOptions options;
    options.path = other.path.c_str();
    options.writable = true;
    check(io::open_link(s.context, options, &link), "second link");
    id<MTLBuffer> second = [device newBufferWithLength:kBlockBytes options:MTLResourceStorageModeShared];
    io::IoBuffer registered;
    check(io::register_buffer(s.context, second, &registered), "second registration");
    std::memset(s.buffer.contents, 0x31, s.buffer.length);
    std::memset(second.contents, 0x72, second.length);
    IoRequest requests[] = {{0, s.registration.view.address, 0}, {1, registered.view.address, 0}};
    IoStatus results[2];
    uint32_t count = 2;
    IoBatch batch{s.link.device, {requests, &count, 2}, results};
    check(io::submit_batches(s.context, &batch, 1, Operation::Write), "scattered write");
    check(io::finish_batches(s.context), "finish scattered write");
    require(results[0].code == IoCode::Success && results[1].code == IoCode::Success, "scatter status");
    IoStatus other_result;
    uint32_t one = 1;
    IoRequest other_request{0, s.registration.view.address + kBlockBytes, 0};
    IoBatch other_batch{link.device, {&other_request, &one, 1}, &other_result};
    std::memset(s.buffer.contents, 0, s.buffer.length);
    std::memset(second.contents, 0, second.length);
    IoBatch both[] = {batch, other_batch};
    check(io::submit_batches(s.context, both, 2, Operation::Read), "concurrent links");
    check(io::finish_batches(s.context), "finish concurrent links");
    require(static_cast<uint8_t*>(s.buffer.contents)[0] == 0x31 &&
                static_cast<uint8_t*>(second.contents)[0] == 0x72 &&
                static_cast<uint8_t*>(s.buffer.contents)[kBlockBytes] == 0,
            "scattered destinations and independent links");
    // Reject an invalid descriptor before any valid sibling is submitted.
    other_request.block_id = link.block_count;
    results[0].code = IoCode::Success;
    require(io::submit_batches(s.context, both, 2, Operation::Read) == -ERANGE,
            "array-wide preflight");
    require(results[0].code == IoCode::Success, "array rejection preserves results");
    io::LinkState state;
    check(io::query_link_state(&s.link, &state), "no sibling enqueued after failed preflight");
}
void read_only_and_geometry(id<MTLDevice> device) {
    Session s(device, 1, false);
    Batch b(s, 1);
    require(io::submit_batches(s.context, &b.descriptor, 1, Operation::Write) == -EACCES,
            "read-only link rejects writes");
    run(s, b, Operation::Read);
    io::IoLink link;
    io::LinkOptions options;
    options.path = s.file.path.c_str();
    options.first_block = 64;
    require(io::open_link(s.context, options, &link) == -ERANGE, "invalid first block");
    options.first_block = 0;
    options.queue_depth = 1;
    require(io::open_link(s.context, options, &link) == -EINVAL, "invalid depth");
    options.queue_depth = 256;
    options.path = "/dev/null";
    require(io::open_link(s.context, options, &link) == -ENOTSUP, "reject device files");
    options.path = s.file.path.c_str();
    require(ftruncate(s.file.fd, 17) == 0, "truncate file");
    require(io::open_link(s.context, options, &link) == -EINVAL, "whole-block file geometry");
}
void worker_pool(id<MTLDevice> device) {
    constexpr unsigned n = 12;
    Session s(device, n);
    std::vector<std::unique_ptr<io::IoLink>> links;
    IoRequest requests[n];
    IoStatus results[n];
    IoBatch batches[n];
    const uint32_t one = 1;
    for (unsigned i = 0; i < n; ++i) {
        auto link = std::make_unique<io::IoLink>();
        io::LinkOptions options;
        options.path = s.file.path.c_str();
        options.first_block = 48 + i;
        options.block_count = 1;
        options.writable = true;
        check(io::open_link(s.context, options, link.get()), "open pool link");
        requests[i] = {0, s.registration.view.address + i * kBlockBytes, 0};
        std::memset(requests[i].address, int(i + 1), kBlockBytes);
        batches[i] = {link->device, {&requests[i], &one, 1}, &results[i]};
        links.push_back(std::move(link));
    }
    check(io::submit_batches(s.context, batches, n, Operation::Write), "queue more links than workers");
    check(io::finish_batches(s.context), "finish pooled writes");
    for (const auto& result : results)
        require(result.code == IoCode::Success, "pooled write status");
    std::memset(s.buffer.contents, 0, s.buffer.length);
    check(io::submit_batches(s.context, batches, n, Operation::Read), "queue pooled reads");
    check(io::finish_batches(s.context), "finish pooled reads");
    for (unsigned i = 0; i < n; ++i) {
        require(results[i].code == IoCode::Success, "pooled read status");
        for (unsigned j = 0; j < kBlockBytes; ++j)
            require(requests[i].address[j] == i + 1, "pooled payload bytes");
    }
}
void timeout_and_file_identity(id<MTLDevice> device) {
    Session s(device, 32, true, 1);
    Batch b(s, 32);
    std::memset(s.buffer.contents, 0x45, s.buffer.length);
    check(io::submit_batches(s.context, &b.descriptor, 1, Operation::Write), "submit timeout workload");
    int rc = io::finish_batches(s.context);
    if (rc == -ETIMEDOUT)
        require(io::close_context(&s.context) == -EBUSY, "timeout retains context");
    while (rc == -ETIMEDOUT) {
        usleep(1000);
        rc = io::finish_batches(s.context);
    }
    check(rc, "drain after timeout");
    b.success();
    const std::string moved = s.file.path + ".moved";
    require(rename(s.file.path.c_str(), moved.c_str()) == 0, "rename backing file");
    int replacement = open(s.file.path.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    require(replacement >= 0 && ftruncate(replacement, 64 * kBlockBytes) == 0, "replace original path");
    close(replacement);
    std::memset(s.buffer.contents, 0, s.buffer.length);
    check(io::submit_batches(s.context, &b.descriptor, 1, Operation::Read), "read original inode");
    do {
        rc = io::finish_batches(s.context);
        if (rc == -ETIMEDOUT)
            usleep(1000);
    } while (rc == -ETIMEDOUT);
    unlink(moved.c_str());
    check(rc, "finish original inode read");
    b.success();
    for (unsigned i = 0; i < s.buffer.length; ++i)
        require(s.registration.view.address[i] == 0x45, "Metal reads retain original file identity");
}
void io_failure(id<MTLDevice> device) {
    Session s(device);
    Batch b(s, 8);
    // The file is no longer large enough for the geometry captured by open.
    require(ftruncate(s.file.fd, 0) == 0, "truncate backing storage");
    check(io::submit_batches(s.context, &b.descriptor, 1, Operation::Read), "submit failing read");
    require(io::finish_batches(s.context) != 0, "surface asynchronous read error");
    io::LinkState state;
    check(io::query_link_state(&s.link, &state), "query faulted link");
    require(state.faulted && state.last_error < 0, "publish link failure");
    for (unsigned i = 0; i < 8; ++i)
        require(b.results[i].code == (i < 3 ? IoCode::TransportError : IoCode::NotCompleted),
                "failed first wave leaves later waves unsubmitted");
    require(io::submit_batches(s.context, &b.descriptor, 1, Operation::Read) == -EIO,
            "faulted link rejects reuse");
    File healthy;
    io::IoLink other;
    io::LinkOptions options;
    options.path = healthy.path.c_str();
    check(io::open_link(s.context, options, &other), "open independent healthy link");
    b.descriptor.link = other.device;
    run(s, b, Operation::Read);
}
void gpu_interop(id<MTLDevice> device) {
    Session s(device, 8);
    Batch b(s, 8);
    NSString* source = @"#include <metal_stdlib>\n"
                       "using namespace metal;\n"
                       "kernel void fill(device uchar* p [[buffer(0)]], uint i [[thread_position_in_grid]]) {"
                       "p[i] = uchar(i * 13 + 7); }\n"
                       "kernel void verify(device const uchar* p [[buffer(0)]],"
                       "device atomic_uint* errors [[buffer(1)]], uint i [[thread_position_in_grid]]) {"
                       "if (p[i] != uchar(i * 13 + 7)) atomic_fetch_add_explicit(errors, 1u, memory_order_relaxed); }";
    NSError* error = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:source options:nil error:&error];
    require(library != nil, "compile Metal test kernels");
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLBuffer> errors = [device newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
    auto compute = [&](NSString* name) {
        id<MTLComputePipelineState> pipeline =
            [device newComputePipelineStateWithFunction:[library newFunctionWithName:name] error:&error];
        require(pipeline != nil, "create compute pipeline");
        id<MTLCommandBuffer> commands = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:s.buffer offset:0 atIndex:0];
        if ([name isEqualToString:@"verify"])
            [encoder setBuffer:errors offset:0 atIndex:1];
        [encoder dispatchThreads:MTLSizeMake(s.buffer.length, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(pipeline.threadExecutionWidth, 1, 1)];
        [encoder endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        require(commands.status == MTLCommandBufferStatusCompleted, "Metal compute completion");
    };
    compute(@"fill");
    run(s, b, Operation::Write);
    std::memset(s.buffer.contents, 0, s.buffer.length);
    run(s, b, Operation::Read);
    *static_cast<uint32_t*>(errors.contents) = 0;
    compute(@"verify");
    require(*static_cast<uint32_t*>(errors.contents) == 0, "GPU producer/storage/GPU consumer round trip");
}
} // namespace

int main() {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            std::fprintf(stderr, "SKIP: Metal device unavailable (GPU access may require running outside a sandbox)\n");
            return 77;
        }
        std::printf("Device: %s\n", device.name.UTF8String);
        struct Test {
            const char* name;
            void (*run)(id<MTLDevice>);
        } tests[] = {{"round trip, waves, replay and statistics", round_trip},
                     {"default-depth wave boundaries through 512 requests", wave_boundaries},
                     {"descriptor and registration validation", validation},
                     {"lifecycle, ownership and metadata snapshots", lifecycle},
                     {"multiple links and scattered allocations", multiple_links},
                     {"read-only links and file geometry", read_only_and_geometry},
                     {"more active links than worker threads", worker_pool},
                     {"timeout retention and file identity", timeout_and_file_identity},
                     {"asynchronous I/O failure and link isolation", io_failure},
                     {"Metal GPU producer and consumer", gpu_interop}};
        unsigned failed = 0;
        for (const auto& test : tests) {
            @autoreleasepool {
                try {
                    test.run(device);
                    std::printf("PASS: %s\n", test.name);
                } catch (const std::exception& error) {
                    ++failed;
                    std::fprintf(stderr, "FAIL: %s: %s\n", test.name, error.what());
                }
            }
        }
        return failed ? 1 : 0;
    }
}

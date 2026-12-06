#include "mflashkv/macos.hpp"
#import <Foundation/Foundation.h>
#include <algorithm>
#include <cerrno>
#include <climits>
#include <chrono>
#include <condition_variable>
#include <fcntl.h>
#include <list>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <system_error>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace mflashkv::macos::detail {
struct BufferResources {
    id<MTLBuffer> buffer = nil;
};
struct Request {
    id<MTLBuffer> buffer = nil;
    size_t offset = 0;
    off_t file_offset = 0;
};
struct Work {
    std::vector<Request> requests;
    IoStatus* results = nullptr;
    Operation op = Operation::Read;
};
struct LinkResources {
    IoLinkDevice device;
    int fd = -1;
    id<MTLIOFileHandle> file = nil;
    std::mutex mutex;
    std::condition_variable completion;
    bool done = false;
    off_t file_bytes = 0;
    uint64_t first_block = 0, block_count = 0;
    uint32_t queue_depth = 0;
    bool writable = false, sync_writes = true, busy = false;
    LinkState state{};
    std::unique_ptr<Work> work;
    ~LinkResources() {
        if (fd >= 0)
            close(fd);
    }
};
} // namespace mflashkv::macos::detail

namespace mflashkv::macos {
struct IoContext {
    id<MTLDevice> device = nil;
    id<MTLIOCommandQueue> io = nil;
    uint64_t timeout_ns = 0;
    std::vector<std::unique_ptr<detail::LinkResources>> links;
    std::vector<std::unique_ptr<detail::BufferResources>> buffers;
    std::mutex mutex;
    std::condition_variable ready;
    std::list<detail::LinkResources*> tasks;
    bool stopping = false;
    std::vector<std::thread> workers;
    ~IoContext() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
        }
        ready.notify_all();
        for (auto& worker : workers)
            worker.join();
    }
};

namespace {
using detail::LinkResources;

id<MTLIOCommandQueue> shared_io_queue(id<MTLDevice> device) {
    struct Entry {
        id<MTLDevice> device;
        id<MTLIOCommandQueue> queue;
    };
    static std::mutex mutex;
    static std::vector<Entry> queues;
    std::lock_guard<std::mutex> lock(mutex);
    for (const auto& entry : queues)
        if (entry.device == device)
            return entry.queue;
    // Metal starts persistent I/O service threads for each queue. Keep one
    // process-lifetime queue per device instead of exhausting the system work
    // pool when applications repeatedly create and close contexts.
    auto* descriptor = [MTLIOCommandQueueDescriptor new];
    descriptor.type = MTLIOCommandQueueTypeConcurrent;
    descriptor.priority = MTLIOPriorityNormal;
    descriptor.maxCommandsInFlight = 16;
    descriptor.maxCommandBufferCount = 64;
    NSError* error = nil;
    id<MTLIOCommandQueue> queue = [device newIOCommandQueueWithDescriptor:descriptor error:&error];
    if (queue)
        queues.push_back({device, queue});
    return queue;
}
bool busy(const IoContext* c) {
    return std::any_of(c->links.begin(), c->links.end(), [](const auto& r) { return r->busy; });
}
LinkResources* find_link(const IoContext* c, const IoLinkDevice* device) {
    for (const auto& r : c->links)
        if (&r->device == device)
            return r.get();
    return nullptr;
}
bool known_link(const IoLink* link) {
    return link && link->context && link->resources &&
           find_link(link->context, link->device) == link->resources;
}
int posix_error(NSError* error) {
    if ([error.domain isEqualToString:NSPOSIXErrorDomain] && error.code > 0 && error.code <= INT_MAX)
        return -int(error.code);
    return -EIO;
}
void fail(LinkResources* link, int error) {
    link->state.faulted = true;
    link->state.last_error = error;
}
int write_page(int fd, const uint8_t* data, off_t offset) {
    size_t done = 0;
    while (done < kBlockBytes) {
        const ssize_t n = pwrite(fd, data + done, kBlockBytes - done, offset + off_t(done));
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            return n < 0 ? -errno : -EIO;
        done += size_t(n);
    }
    return 0;
}
int sync_file(int fd) {
    int rc;
    do {
        rc = fsync(fd);
    } while (rc && errno == EINTR);
    return rc ? -errno : 0;
}
void read_wave(IoContext* c, LinkResources* link, size_t first, size_t n) {
    auto& w = *link->work;
    id<MTLIOCommandBuffer> commands = [c->io commandBuffer];
    if (!commands) {
        fail(link, -ENOMEM);
        return;
    }
    for (size_t i = first; i < first + n; ++i) {
        const auto& r = w.requests[i];
        [commands loadBuffer:r.buffer offset:r.offset size:kBlockBytes
                    sourceHandle:link->file sourceHandleOffset:NSUInteger(r.file_offset)];
        w.results[i] = {IoCode::Pending, 0, 0, 0};
    }
    [commands commit];
    [commands waitUntilCompleted];
    const bool ok = commands.status == MTLIOStatusComplete;
    for (size_t i = first; i < first + n; ++i)
        w.results[i] = {ok ? IoCode::Success : IoCode::TransportError, 0, 0, 0};
    if (ok)
        link->state.read_bytes += n * kBlockBytes;
    else
        fail(link, posix_error(commands.error));
}
void write_wave(LinkResources* link, size_t first, size_t n) {
    auto& w = *link->work;
    size_t done = 0;
    for (; done < n; ++done) {
        const size_t i = first + done;
        const auto& r = w.requests[i];
        w.results[i] = {IoCode::Pending, 0, 0, 0};
        const auto* data = static_cast<const uint8_t*>(r.buffer.contents) + r.offset;
        if (int rc = write_page(link->fd, data, r.file_offset)) {
            w.results[i] = {IoCode::TransportError, 0, 0, 0};
            fail(link, rc);
            break;
        }
    }
    const int sync_error = done && link->sync_writes ? sync_file(link->fd) : 0;
    for (size_t i = first; i < first + done; ++i)
        w.results[i] = {sync_error ? IoCode::TransportError : IoCode::Success, 0, 0, 0};
    if (sync_error)
        fail(link, sync_error);
    else
        link->state.write_bytes += done * kBlockBytes;
}
void execute(IoContext* c, LinkResources* link) {
    @autoreleasepool {
        auto& w = *link->work;
        ++link->state.batches;
        for (size_t first = 0; first < w.requests.size() && !link->state.faulted;) {
            const size_t n = std::min(size_t(link->queue_depth - 1), w.requests.size() - first);
            ++link->state.waves;
            // Metal I/O may accept a short source without reporting a command
            // error. Check the fixed file geometry before each wave so a
            // truncated backing file cannot be reported as a successful read.
            struct stat st{};
            const int stat_error = fstat(link->fd, &st) ? -errno : 0;
            if (stat_error || st.st_size != link->file_bytes) {
                for (size_t i = first; i < first + n; ++i)
                    w.results[i] = {IoCode::TransportError, 0, 0, 0};
                fail(link, stat_error ? stat_error : -ESTALE);
                break;
            }
            if (w.op == Operation::Read)
                read_wave(c, link, first, n);
            else
                write_wave(link, first, n);
            first += n;
        }
    }
}
void worker_loop(IoContext* c) {
    for (;;) {
        LinkResources* link;
        {
            std::unique_lock<std::mutex> lock(c->mutex);
            c->ready.wait(lock, [c] { return c->stopping || !c->tasks.empty(); });
            if (c->stopping && c->tasks.empty())
                return;
            link = c->tasks.front();
            c->tasks.pop_front();
        }
        execute(c, link);
        // Notify before dropping the lock: a waiter may destroy the link as
        // soon as it observes done, so no worker may touch it after unlocking.
        std::lock_guard<std::mutex> lock(link->mutex);
        link->done = true;
        link->completion.notify_all();
    }
}
int prepare_work(IoContext* c, LinkResources* link, const IoBatch& batch, Operation op, detail::Work& w) {
    if (link->busy)
        return -EBUSY;
    if (link->state.faulted)
        return -EIO;
    if (!batch.requests.count)
        return -EINVAL;
    const uint32_t count = *batch.requests.count;
    if (count > batch.requests.capacity ||
        (count && (!batch.requests.items || !batch.results || uintptr_t(batch.results) % alignof(IoStatus))))
        return -EINVAL;
    if (count && op == Operation::Write && !link->writable)
        return -EACCES;
    w.results = batch.results;
    w.op = op;
    w.requests.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        const auto& r = batch.requests.items[i];
        if (r.block_id >= link->block_count)
            return -ERANGE;
        if (!r.address || r.lkey)
            return -EINVAL;
        bool found = false;
        for (const auto& registered : c->buffers) {
            const auto buffer = registered->buffer;
            const auto base = uintptr_t(buffer.contents), address = uintptr_t(r.address);
            if (address >= base && address - base <= buffer.length - kBlockBytes) {
                w.requests.push_back({buffer, size_t(address - base),
                                      off_t((link->first_block + r.block_id) * kBlockBytes)});
                found = true;
                break;
            }
        }
        if (!found)
            return -EINVAL;
    }
    return 0;
}
} // namespace

int create_context(const ContextOptions& options, IoContext** out) {
    if (!out || *out || !options.timeout_ns || options.timeout_ns > INT64_MAX ||
        !options.worker_threads || options.worker_threads > 64)
        return -EINVAL;
    @autoreleasepool {
        try {
            auto c = std::make_unique<IoContext>();
            c->device = options.device ? options.device : MTLCreateSystemDefaultDevice();
            if (!c->device)
                return -ENODEV;
            c->io = shared_io_queue(c->device);
            if (!c->io)
                return -ENOTSUP;
            c->timeout_ns = options.timeout_ns;
            c->workers.reserve(options.worker_threads);
            for (uint32_t i = 0; i < options.worker_threads; ++i)
                c->workers.emplace_back([context = c.get()] { worker_loop(context); });
            *out = c.release();
            return 0;
        } catch (const std::bad_alloc&) {
            return -ENOMEM;
        } catch (const std::system_error&) {
            return -EAGAIN;
        }
    }
}
int register_buffer(IoContext* c, id<MTLBuffer> buffer, IoBuffer* out) {
    if (!c || !out || out->context || out->resources || !buffer || buffer.device != c->device ||
        buffer.storageMode != MTLStorageModeShared || buffer.length < kBlockBytes || !buffer.contents)
        return -EINVAL;
    const uintptr_t address = uintptr_t(buffer.contents);
    if (buffer.length > UINTPTR_MAX - address)
        return -EINVAL;
    for (const auto& r : c->buffers) {
        const uintptr_t base = uintptr_t(r->buffer.contents);
        if (address < base + r->buffer.length && base < address + buffer.length)
            return -EEXIST;
    }
    try {
        auto r = std::make_unique<detail::BufferResources>();
        r->buffer = buffer;
        auto* identity = r.get();
        c->buffers.push_back(std::move(r));
        out->context = c;
        out->resources = identity;
        out->view = {static_cast<uint8_t*>(buffer.contents), buffer.length};
        return 0;
    } catch (const std::bad_alloc&) {
        return -ENOMEM;
    }
}
int unregister_buffer(IoBuffer* buffer) {
    if (!buffer)
        return -EINVAL;
    if (!buffer->context && !buffer->resources)
        return 0;
    auto* c = buffer->context;
    if (!c)
        return -EINVAL;
    const auto it = std::find_if(c->buffers.begin(), c->buffers.end(),
                                 [buffer](const auto& r) { return r.get() == buffer->resources; });
    if (it == c->buffers.end())
        return -EINVAL;
    if (busy(c))
        return -EBUSY;
    c->buffers.erase(it);
    buffer->context = nullptr;
    buffer->resources = nullptr;
    buffer->view = {};
    return 0;
}
int open_link(IoContext* c, const LinkOptions& options, IoLink* out) {
    if (!c || !out || out->context || out->resources || !options.path || !*options.path ||
        options.queue_depth < 2 || options.queue_depth > 2048)
        return -EINVAL;
    @autoreleasepool {
        try {
            auto r = std::make_unique<LinkResources>();
            r->fd = open(options.path, (options.writable ? O_RDWR : O_RDONLY) | O_CLOEXEC | O_NONBLOCK);
            if (r->fd < 0)
                return -errno;
            struct stat st{};
            if (fstat(r->fd, &st))
                return -errno;
            if (!S_ISREG(st.st_mode))
                return -ENOTSUP;
            if (st.st_size <= 0 || st.st_size % kBlockBytes)
                return -EINVAL;
            const uint64_t blocks = uint64_t(st.st_size) / kBlockBytes;
            if (options.first_block >= blocks || options.block_count > blocks - options.first_block)
                return -ERANGE;
            // Opening through our descriptor binds Metal reads and POSIX writes
            // to the same inode, even if the original path is later replaced.
            NSString* path = [NSString stringWithFormat:@"/dev/fd/%d", r->fd];
            NSError* error = nil;
            r->file = [c->device newIOFileHandleWithURL:[NSURL fileURLWithPath:path] error:&error];
            if (!r->file)
                return posix_error(error);
            r->first_block = options.first_block;
            r->file_bytes = st.st_size;
            r->block_count = options.block_count ? options.block_count : blocks - options.first_block;
            r->queue_depth = options.queue_depth;
            r->writable = options.writable;
            r->sync_writes = options.sync_writes;
            auto* identity = r.get();
            c->links.push_back(std::move(r));
            out->context = c;
            out->resources = identity;
            out->device = &identity->device;
            out->block_count = identity->block_count;
            return 0;
        } catch (const std::bad_alloc&) {
            return -ENOMEM;
        }
    }
}
int query_link_state(const IoLink* link, LinkState* out) {
    if (!out || !known_link(link))
        return -EINVAL;
    if (link->resources->busy)
        return -EBUSY;
    *out = link->resources->state;
    return 0;
}
int close_link(IoLink* link) {
    if (!link)
        return -EINVAL;
    if (!link->context && !link->resources)
        return 0;
    if (!known_link(link))
        return -EINVAL;
    if (link->resources->busy)
        return -EBUSY;
    @autoreleasepool {
        auto& links = link->context->links;
        links.erase(std::find_if(links.begin(), links.end(),
                                 [link](const auto& r) { return r.get() == link->resources; }));
    }
    link->context = nullptr;
    link->resources = nullptr;
    link->device = nullptr;
    link->block_count = 0;
    return 0;
}
int close_context(IoContext** holder) {
    if (!holder)
        return -EINVAL;
    if (!*holder)
        return 0;
    if (busy(*holder))
        return -EBUSY;
    @autoreleasepool {
        delete *holder;
    }
    *holder = nullptr;
    return 0;
}
int submit_batches(IoContext* c, const IoBatch* batches, uint32_t n, Operation op) {
    if (!c || (op != Operation::Read && op != Operation::Write) || (n && !batches))
        return -EINVAL;
    struct Prepared {
        LinkResources* link;
        std::unique_ptr<detail::Work> work;
    };
    try {
        std::vector<Prepared> prepared;
        std::list<LinkResources*> scheduled;
        prepared.reserve(n);
        for (uint32_t i = 0; i < n; ++i) {
            auto* link = find_link(c, batches[i].link);
            if (!link || std::any_of(prepared.begin(), prepared.end(),
                                     [link](const auto& p) { return p.link == link; }))
                return -EINVAL;
            auto w = std::make_unique<detail::Work>();
            if (int rc = prepare_work(c, link, batches[i], op, *w))
                return rc;
            if (!w->requests.empty())
                scheduled.push_back(link);
            prepared.push_back({link, std::move(w)});
        }
        // All allocation/validation precedes side effects on any link.
        for (auto& p : prepared) {
            if (p.work->requests.empty())
                continue;
            auto* link = p.link;
            for (size_t i = 0; i < p.work->requests.size(); ++i)
                p.work->results[i] = {IoCode::NotCompleted, 0, 0, 0};
            link->work = std::move(p.work);
            link->busy = true;
            link->done = false;
        }
        {
            std::lock_guard<std::mutex> lock(c->mutex);
            c->tasks.splice(c->tasks.end(), scheduled);
        }
        c->ready.notify_all();
        return 0;
    } catch (const std::bad_alloc&) {
        return -ENOMEM;
    }
}
int finish_batches(IoContext* c) {
    if (!c)
        return -EINVAL;
    using Clock = std::chrono::steady_clock;
    const auto now = Clock::now();
    const auto timeout = std::chrono::nanoseconds(c->timeout_ns);
    const auto deadline = timeout < Clock::time_point::max() - now ? now + timeout : Clock::time_point::max();
    int error = 0;
    bool timed_out = false;
    for (const auto& r : c->links) {
        if (!r->busy)
            continue;
        std::unique_lock<std::mutex> lock(r->mutex);
        if (!r->completion.wait_until(lock, deadline, [&r] { return r->done; })) {
            timed_out = true;
            continue;
        }
        if (!error)
            error = r->state.last_error;
        r->work.reset();
        r->busy = false;
    }
    return timed_out ? -ETIMEDOUT : error;
}
} // namespace mflashkv::macos

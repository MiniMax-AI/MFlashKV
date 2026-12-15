// Host side of a local link: claim one queue of the target on this host and map
// its doorbell page, its queues and its DRAM staging slots into the GPU.
#include "local_host.hpp"
#include "mflashkv/local_uapi.h"
#include <hip/hip_runtime.h>
#include <atomic>
#include <cstring>
#include <memory>
#include <new>
#include <vector>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace mflashkv::hip::detail {
namespace {
struct Mapping {
    void* host = nullptr;
    size_t bytes = 0;
    bool registered = false;
};
// IoLink::resources of a local link points to one of these.
struct LocalResources {
    int gpu = 0;
    int target_fd = -1;
    LinkLifecycle lifecycle = LinkLifecycle::Empty;
    DeviceLink* device = nullptr;
    void* hbm = nullptr; // the owner's queue and slot allocation, opened through HIP IPC
    std::vector<Mapping> mappings;
};
LocalResources* local(const IoLink* link) {
    return reinterpret_cast<LocalResources*>(link->resources);
}
int hip_failure(hipError_t e) {
    if (e == hipSuccess)
        return 0;
    return e == hipErrorOutOfMemory ? -ENOMEM : -EIO;
}
// Maps one target resource and returns the address the GPU uses for it.
int map_local(LocalResources& r, off_t offset, size_t bytes, unsigned flags, uint8_t** device) {
    void* host = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, r.target_fd, offset);
    if (host == MAP_FAILED)
        return -errno;
    r.mappings.push_back({host, bytes, false});
    if (int rc = hip_failure(hipHostRegister(host, bytes, hipHostRegisterMapped | flags)))
        return rc;
    r.mappings.back().registered = true;
    void* address = nullptr;
    if (int rc = hip_failure(hipHostGetDevicePointer(&address, host, 0)))
        return rc;
    *device = static_cast<uint8_t*>(address);
    return 0;
}
int import_geometry(LinkRemoteDevice& remote, const mflashkv_endpoint& e, uint32_t ssd_id, uint64_t first,
                    uint64_t count) {
    if (e.abi != MFLASHKV_ABI || !e.qid || e.qid > MFLASHKV_QPS || !e.nsid || !valid_queue_depth(e.depth) ||
        e.buffer_slots != e.depth ||
        (e.lba_bytes != 512 && e.lba_bytes != 1024 && e.lba_bytes != 2048 && e.lba_bytes != 4096))
        return -EINVAL;
    if (e.buffer_kind != MFLASHKV_BUFFER_DRAM && e.buffer_kind != MFLASHKV_BUFFER_HBM)
        return -ENOTSUP;
    const uint64_t total = e.ns_blocks / (kBlockBytes / e.lba_bytes);
    if (first >= total || count > total - first)
        return -EINVAL;
    remote.nvme = {ssd_id, e.nsid, e.qid, e.lba_bytes, e.ns_blocks, e.depth,
                   e.buffer_slots, first, count ? count : total - first};
    remote.memory.buffer_kind = e.buffer_kind;
    return 0;
}
} // namespace

static std::atomic<bool> g_local_links_used{false};
bool local_links_used() {
    return g_local_links_used.load(std::memory_order_relaxed);
}

int query_local_link(const IoLink* link, LinkLifecycle* out) {
    *out = link->resources ? local(link)->lifecycle : LinkLifecycle::Empty;
    return 0;
}

int close_local_link(IoLink* link) {
    auto* r = local(link);
    if (!r)
        return -EINVAL;
    r->lifecycle = LinkLifecycle::Closing;
    if (int rc = hip_failure(hipSetDevice(r->gpu)))
        return rc;
    if (int rc = hip_failure(hipDeviceSynchronize()))
        return rc;
    if (r->device) {
        if (int rc = hip_failure(hipFree(r->device)))
            return rc;
        r->device = nullptr;
        link->device = nullptr;
    }
    if (r->hbm) {
        if (int rc = hip_failure(hipIpcCloseMemHandle(r->hbm)))
            return rc;
        r->hbm = nullptr;
    }
    while (!r->mappings.empty()) {
        auto& m = r->mappings.back();
        if (m.registered) {
            if (int rc = hip_failure(hipHostUnregister(m.host)))
                return rc;
            m.registered = false;
        }
        if (munmap(m.host, m.bytes))
            return -errno;
        r->mappings.pop_back();
    }
    const int rc = r->target_fd >= 0 && close(r->target_fd) ? -errno : 0;
    delete r;
    link->resources = nullptr;
    link->remote = {};
    link->link_id = 0;
    link->transport = LinkTransport::None;
    return rc;
}
} // namespace mflashkv::hip::detail

namespace mflashkv::hip {
#ifdef MFLASHKV_HIP_LOCAL_ONLY
// The full build defines these in host.cc, where they also serve RoCE links.
int activate_link(IoLink* link) {
    return link && link->transport == LinkTransport::Local ? 0 : -EINVAL;
}
int query_link_state(const IoLink* link, LinkLifecycle* out) {
    if (!link || !out)
        return -EINVAL;
    if (link->transport == LinkTransport::Local)
        return detail::query_local_link(link, out);
    *out = LinkLifecycle::Empty;
    return 0;
}
int close_link(IoLink* link) {
    if (!link)
        return -EINVAL;
    return link->transport == LinkTransport::Local ? detail::close_local_link(link) : 0;
}
#endif

int open_local_link(const LocalLinkOptions& o, IoLink* link) {
    if (!link || link->transport != LinkTransport::None || link->context || link->resources ||
        !o.target_device || o.gpu < 0 || !o.timeout_ns || o.timeout_ns > INT64_MAX)
        return -EINVAL;
    if (int rc = detail::hip_failure(hipSetDevice(o.gpu)))
        return rc;
    int rate = 0;
    if (int rc = detail::hip_failure(hipDeviceGetAttribute(&rate, hipDeviceAttributeWallClockRate, o.gpu)))
        return rc;
    if (rate <= 0)
        return -ENOTSUP;
    std::unique_ptr<detail::LocalResources> owner;
    std::unique_ptr<mflashkv_local_claim> claim;
    std::unique_ptr<DeviceLink> initial;
    try {
        owner = std::make_unique<detail::LocalResources>();
        claim = std::make_unique<mflashkv_local_claim>();
        initial = std::make_unique<DeviceLink>();
        // The doorbell, queue and data mappings, reserved before the QID is claimed.
        // GPU-memory staging maps the doorbell only and opens the rest through HIP IPC.
        owner->mappings.reserve(3);
    } catch (const std::bad_alloc&) {
        return -ENOMEM;
    }
    auto* r = owner.get();
    r->gpu = o.gpu;
    r->target_fd = open(o.target_device, O_RDWR | O_CLOEXEC);
    if (r->target_fd < 0)
        return -errno;
    link->transport = LinkTransport::Local;
    link->resources = reinterpret_cast<detail::LinkResources*>(owner.release());
    r->lifecycle = LinkLifecycle::Prepared;
    const auto fail = [&](int rc) {
        const int cleanup = close_link(link);
        return cleanup ? cleanup : rc;
    };
    claim->target.index = o.index;
    claim->target.qid = o.qid;
    if (ioctl(r->target_fd, MFLASHKV_LOCAL_QUERY, claim.get()))
        return fail(-errno);
    initial->transport = LinkTransport::Local;
    initial->timeout_ns = o.timeout_ns;
    initial->wall_clock_hz = uint64_t(rate) * 1000; // HIP reports kHz
    if (int rc = detail::import_geometry(initial->remote, claim->target.endpoint, o.index, o.first_block,
                                         o.block_count))
        return fail(rc);
    const bool hbm = claim->target.endpoint.buffer_kind == MFLASHKV_BUFFER_HBM;
    if (hbm) {
        // The owner allocated the queue on one GPU; only that GPU can open it.
        hipUUID uuid{};
        static_assert(sizeof(uuid.bytes) == sizeof(claim->ipc.gpu_uuid));
        if (int rc = detail::hip_failure(hipDeviceGetUuid(&uuid, o.gpu)))
            return fail(rc);
        if (memcmp(uuid.bytes, claim->ipc.gpu_uuid, sizeof(uuid.bytes)))
            return fail(-EXDEV);
    }
    // A claim consumes the QID. Only the successful claim owns the current slot addresses.
    if (ioctl(r->target_fd, MFLASHKV_LOCAL_CLAIM, claim.get()))
        return fail(-errno);
    const auto& e = claim->target.endpoint;
    auto& memory = initial->remote.memory;
    for (uint32_t i = 0; i < e.depth; ++i) {
        if (!e.data_dma[i] || (e.data_dma[i] & (kBlockBytes - 1)))
            return fail(-EINVAL);
        memory.data_dma[i] = e.data_dma[i];
    }
    const uint32_t sq_bytes = e.depth * sizeof(nvme::Command), cq_bytes = e.depth * sizeof(nvme::Completion);
    const uint32_t pool_bytes = e.depth * kBlockBytes;
    uint8_t *doorbells = nullptr, *queues = nullptr, *pool = nullptr;
    if (int rc = detail::map_local(*r, MFLASHKV_LOCAL_DB_OFFSET, e.sqdb.bytes, hipHostRegisterIoMemory, &doorbells))
        return fail(rc);
    size_t cq_offset = sq_bytes;
    if (hbm) {
        hipIpcMemHandle_t handle;
        static_assert(sizeof(handle) == sizeof(claim->ipc.ipc_handle));
        memcpy(&handle, claim->ipc.ipc_handle, sizeof(handle));
        if (int rc = detail::hip_failure(hipIpcOpenMemHandle(&r->hbm, handle, hipIpcMemLazyEnablePeerAccess)))
            return fail(rc);
        // The target's fixed layout: the SQ, the CQ after the largest SQ, then the slots.
        queues = static_cast<uint8_t*>(r->hbm);
        cq_offset = MFLASHKV_SQ_BYTES;
        pool = queues + MFLASHKV_QUEUE_BYTES;
    } else {
        if (int rc = detail::map_local(*r, MFLASHKV_LOCAL_QUEUE_OFFSET, sq_bytes + cq_bytes, 0, &queues))
            return fail(rc);
        if (int rc = detail::map_local(*r, MFLASHKV_LOCAL_DATA_OFFSET, pool_bytes, 0, &pool))
            return fail(rc);
    }
    memory.sqdb = {reinterpret_cast<uintptr_t>(doorbells + e.sqdb.addr), 0, sizeof(uint32_t)};
    memory.cqdb = {reinterpret_cast<uintptr_t>(doorbells + e.cqdb.addr), 0, sizeof(uint32_t)};
    memory.sq = {reinterpret_cast<uintptr_t>(queues), 0, sq_bytes};
    memory.cq = {reinterpret_cast<uintptr_t>(queues + cq_offset), 0, cq_bytes};
    memory.data = {reinterpret_cast<uintptr_t>(pool), 0, pool_bytes};
    void* device = nullptr;
    if (int rc = detail::hip_failure(hipMalloc(&device, sizeof(DeviceLink))))
        return fail(rc);
    r->device = static_cast<DeviceLink*>(device);
    if (int rc = detail::hip_failure(hipMemcpy(r->device, initial.get(), sizeof(DeviceLink), hipMemcpyHostToDevice)))
        return fail(rc);
    if (int rc = detail::hip_failure(hipDeviceSynchronize()))
        return fail(rc);
    link->remote = {{}, initial->remote.nvme, initial->remote.memory};
    link->device = r->device;
    r->lifecycle = LinkLifecycle::Ready;
    detail::g_local_links_used.store(true, std::memory_order_relaxed);
    return 0;
}
} // namespace mflashkv::hip

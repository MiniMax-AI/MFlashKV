#include "host_internal.hpp"
#include "mflashkv/local_uapi.h"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <new>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace mflashkv::detail {
int hip_failure(hipError_t e) {
    if (e == hipSuccess)
        return 0;
    std::fprintf(stderr, "mflashkv HIP: %s\n", hipGetErrorString(e));
    return e == hipErrorOutOfMemory ? -ENOMEM : -EIO;
}

int wall_clock_rate(int gpu, uint64_t& hz) {
    int rate = 0;
    if (int rc = hip_failure(hipDeviceGetAttribute(&rate, hipDeviceAttributeWallClockRate, gpu)))
        return rc;
    if (rate <= 0)
        return -ENOTSUP;
    hz = uint64_t(rate) * 1000; // HIP reports kHz
    return 0;
}

int import_geometry(LinkRemoteDevice& remote, const mflashkv_endpoint& e, uint32_t ssd_id, uint64_t first,
                    uint64_t count) {
    if (e.abi != MFLASHKV_ABI || !e.qid || e.qid > MFLASHKV_QPS || !e.nsid || !valid_queue_depth(e.depth) ||
        e.buffer_slots != e.depth || e.buffer_kind > MFLASHKV_BUFFER_HBM ||
        (e.lba_bytes != 512 && e.lba_bytes != 1024 && e.lba_bytes != 2048 && e.lba_bytes != 4096))
        return -EINVAL;
    const uint64_t total = e.ns_blocks / (kBlockBytes / e.lba_bytes);
    if (first >= total || count > total - first)
        return -EINVAL;
    remote.nvme = {ssd_id,         e.nsid,      e.qid,
                   e.lba_bytes,    e.ns_blocks, e.depth,
                   e.buffer_slots, first,       count ? count : total - first};
    remote.memory.buffer_kind = e.buffer_kind;
    return 0;
}

int import_slots(RemoteMemory& memory, const mflashkv_endpoint& e) {
    for (uint32_t i = 0; i < e.depth; ++i) {
        if (!e.data_dma[i] || (e.data_dma[i] & (kBlockBytes - 1)))
            return -EINVAL;
        memory.data_dma[i] = e.data_dma[i];
    }
    return 0;
}

static int map_local(int fd, HostMapping& m, off_t offset, size_t bytes, unsigned flags, uint8_t** device) {
    void* host = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, offset);
    if (host == MAP_FAILED)
        return -errno;
    m = {host, bytes, false};
    if (int rc = hip_failure(hipHostRegister(host, bytes, hipHostRegisterMapped | flags)))
        return rc;
    m.registered = true;
    void* address = nullptr;
    if (int rc = hip_failure(hipHostGetDevicePointer(&address, host, 0)))
        return rc;
    *device = static_cast<uint8_t*>(address);
    return 0;
}

static int map_staging(LinkResources& r, RemoteMemory& memory, const mflashkv_local_claim& claim) {
    const auto& e = claim.target.endpoint;
    uint8_t *db, *queues, *data;
    if (int rc = map_local(r.target_fd, r.doorbells, MFLASHKV_LOCAL_DB_OFFSET, e.sqdb.bytes,
                           hipHostRegisterIoMemory, &db))
        return rc;

    const uint32_t sq_bytes = MFLASHKV_SQ_BYTES(e.depth), cq_bytes = MFLASHKV_CQ_BYTES(e.depth);
    const uint32_t data_bytes = MFLASHKV_DATA_BYTES(e.depth);
    if (e.buffer_kind == MFLASHKV_BUFFER_HBM) {
        hipIpcMemHandle_t handle;
        static_assert(sizeof(handle) == sizeof(claim.ipc.ipc_handle));
        std::memcpy(&handle, claim.ipc.ipc_handle, sizeof(handle));
        if (int rc = hip_failure(hipIpcOpenMemHandle(&r.hbm, handle, hipIpcMemLazyEnablePeerAccess)))
            return rc;
        queues = static_cast<uint8_t*>(r.hbm);
        data = queues + MFLASHKV_QUEUE_BYTES(e.depth);
    } else {
        if (int rc = map_local(r.target_fd, r.queues, MFLASHKV_LOCAL_QUEUE_OFFSET, sq_bytes + cq_bytes, 0,
                               &queues))
            return rc;
        if (int rc = map_local(r.target_fd, r.data, MFLASHKV_LOCAL_DATA_OFFSET, data_bytes, 0, &data))
            return rc;
    }
    memory.sqdb = {reinterpret_cast<uintptr_t>(db + e.sqdb.addr), 0, sizeof(uint32_t)};
    memory.cqdb = {reinterpret_cast<uintptr_t>(db + e.cqdb.addr), 0, sizeof(uint32_t)};
    memory.sq = {reinterpret_cast<uintptr_t>(queues), 0, sq_bytes};
    memory.cq = {reinterpret_cast<uintptr_t>(queues + sq_bytes), 0, cq_bytes};
    memory.data = {reinterpret_cast<uintptr_t>(data), 0, data_bytes};
    return 0;
}
} // namespace mflashkv::detail

namespace mflashkv {
int open_local_link(const LocalLinkOptions& o, IoLink* link) {
    if (!link || link->transport != LinkTransport::None || !o.target_device || o.gpu < 0 || !o.timeout_ns ||
        o.timeout_ns > INT64_MAX)
        return -EINVAL;
    if (int rc = detail::hip_failure(hipSetDevice(o.gpu)))
        return rc;
    DeviceLink initial{};
    initial.timeout_ns = o.timeout_ns;
    if (int rc = detail::wall_clock_rate(o.gpu, initial.wall_clock_hz))
        return rc;

    std::unique_ptr<detail::LinkResources> owner(new (std::nothrow) detail::LinkResources);
    auto* r = owner.get();
    if (!r)
        return -ENOMEM;
    r->gpu = o.gpu;
    r->target_fd = open(o.target_device, O_RDWR | O_CLOEXEC);
    if (r->target_fd < 0)
        return -errno;
    link->transport = LinkTransport::Local;
    link->resources = owner.release();
    r->lifecycle = LinkLifecycle::Prepared;
    const auto fail = [&](int rc) {
        const int cleanup = close_link(link);
        return cleanup ? cleanup : rc;
    };
    mflashkv_local_claim claim{};
    claim.target.index = o.index;
    claim.target.qid = o.qid;
    if (ioctl(r->target_fd, MFLASHKV_LOCAL_QUERY, &claim))
        return fail(-errno);
    const auto& e = claim.target.endpoint;
    if (e.buffer_kind == MFLASHKV_BUFFER_SHARED)
        return fail(-ENOTSUP);
    if (int rc = detail::import_geometry(initial.remote, e, o.index, o.first_block, o.block_count))
        return fail(rc);
    if (e.buffer_kind == MFLASHKV_BUFFER_HBM) {
        hipUUID uuid{};
        static_assert(sizeof(uuid.bytes) == sizeof(claim.ipc.gpu_uuid));
        if (int rc = detail::hip_failure(hipDeviceGetUuid(&uuid, o.gpu)))
            return fail(rc);
        if (std::memcmp(uuid.bytes, claim.ipc.gpu_uuid, sizeof(uuid.bytes)))
            return fail(-EXDEV);
    }

    // Only CLAIM supplies the current DMA addresses and the HBM IPC handle.
    if (ioctl(r->target_fd, MFLASHKV_LOCAL_CLAIM, &claim))
        return fail(-errno);
    if (int rc = detail::import_slots(initial.remote.memory, e))
        return fail(rc);
    if (int rc = detail::map_staging(*r, initial.remote.memory, claim))
        return fail(rc);
    if (int rc = detail::hip_failure(hipMalloc(&r->device, sizeof(initial))))
        return fail(rc);
    if (int rc = detail::hip_failure(hipMemcpy(r->device, &initial, sizeof(initial), hipMemcpyHostToDevice)))
        return fail(rc);
    if (int rc = detail::hip_failure(hipDeviceSynchronize()))
        return fail(rc);
    link->remote = {initial.remote.nvme, initial.remote.memory};
    link->device = r->device;
    link->diagnostics = {&r->device->state.fault, &r->device->statistics};
    r->lifecycle = LinkLifecycle::Ready;
    return 0;
}

int query_link_state(const IoLink* link, LinkLifecycle* out) {
    if (!link || !out)
        return -EINVAL;
#ifndef MFLASHKV_HIP_LOCAL_ONLY
    if (link->transport == LinkTransport::RoCE)
        return detail::query_roce_link(link, out);
#endif
    *out = link->transport == LinkTransport::Local ? link->resources->lifecycle : LinkLifecycle::Empty;
    return 0;
}

int close_link(IoLink* link) {
    if (!link)
        return -EINVAL;
#ifndef MFLASHKV_HIP_LOCAL_ONLY
    if (link->transport == LinkTransport::RoCE)
        return detail::close_roce_link(link);
#endif
    if (link->transport == LinkTransport::None)
        return 0;
    auto* r = link->resources;
    r->lifecycle = LinkLifecycle::Closing;
    if (int rc = detail::hip_failure(hipSetDevice(r->gpu)))
        return rc;
    if (r->device) {
        if (int rc = detail::hip_failure(hipDeviceSynchronize()))
            return rc;
        if (int rc = detail::hip_failure(hipFree(r->device)))
            return rc;
        r->device = nullptr;
        link->device = nullptr;
        link->diagnostics = {};
    }
    if (r->hbm) {
        if (int rc = detail::hip_failure(hipIpcCloseMemHandle(r->hbm)))
            return rc;
        r->hbm = nullptr;
    }
    for (auto* m : {&r->data, &r->queues, &r->doorbells}) {
        if (m->registered) {
            if (int rc = detail::hip_failure(hipHostUnregister(m->host)))
                return rc;
            m->registered = false;
        }
        if (m->host && munmap(m->host, m->bytes))
            return -errno;
        m->host = nullptr;
    }
    const int rc = close(r->target_fd) ? -errno : 0;
    delete r;
    link->resources = nullptr;
    link->remote = {};
    link->transport = LinkTransport::None;
    return rc;
}
} // namespace mflashkv

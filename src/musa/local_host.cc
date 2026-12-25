#include "host_internal.hpp"
#include "mflashkv/local_uapi.h"
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <musa_runtime.h>
#include <new>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace mflashkv::musa {
namespace {
int map_musa_err(musaError_t e) {
    if (e == musaSuccess)
        return 0;
    if (e == musaErrorMemoryAllocation)
        return -ENOMEM;
    if (e == musaErrorNotSupported)
        return -ENOTSUP;
    if (e == musaErrorInvalidDevice) {
        (void)musaGetLastError();
        return -ENODEV;
    }
    return -EIO;
}

int map_local_region(detail::LinkResources& r, off_t offset, size_t bytes, unsigned int flags,
                     uint64_t* out_dev) {
    void* host = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, r.target_fd, offset);
    if (host == MAP_FAILED)
        return -errno;
    r.local_mappings.push_back({host, bytes, false});
    musaError_t rc = musaHostRegister(host, bytes, musaHostRegisterMapped | flags);
    if (rc != musaSuccess)
        return map_musa_err(rc);
    r.local_mappings.back().registered = true;
    void* dev = nullptr;
    rc = musaHostGetDevicePointer(&dev, host, 0);
    if (rc != musaSuccess)
        return map_musa_err(rc);
    *out_dev = reinterpret_cast<uintptr_t>(dev);
    return 0;
}
} // namespace

int open_local_link(const LocalLinkOptions& o, IoLink* link) {
    if (!link || link->transport != LinkTransport::None || link->context || link->resources ||
        !o.target_device || o.gpu < 0 || !o.qid || o.qid > MFLASHKV_QPS || !o.max_polls)
        return -EINVAL;

    if (int rc = map_musa_err(musaSetDevice(o.gpu)))
        return rc;
    musaDeviceProp gpu{};
    if (int rc = map_musa_err(musaGetDeviceProperties(&gpu, o.gpu)))
        return rc;
    if (gpu.major != 3 || gpu.minor != 1)
        return -ENOTSUP;

    auto owner = std::unique_ptr<detail::LinkResources>(new (std::nothrow) detail::LinkResources{});
    if (!owner)
        return -ENOMEM;
    detail::LinkResources* r = owner.get();
    // Reserve doorbell, queue and data mappings before claiming the QID.
    try {
        r->local_mappings.reserve(3);
    } catch (const std::bad_alloc&) {
        return -ENOMEM;
    }
    r->gpu = o.gpu;
    r->target_fd = open(o.target_device, O_RDWR | O_CLOEXEC);
    if (r->target_fd < 0)
        return -errno;

    link->transport = LinkTransport::Local;
    link->resources = owner.release();
    r->lifecycle = LinkLifecycle::Prepared;

    auto fail_cleanup = [&](int rc) {
        if (rc == kProcessExitRequired) {
            r->lifecycle = LinkLifecycle::RecoveryRequired;
            return kProcessExitRequired;
        }
        const int cleanup = close_link(link);
        if (cleanup == kProcessExitRequired)
            return kProcessExitRequired;
        return cleanup ? cleanup : rc;
    };

    mflashkv_local_claim claim{};
    claim.target.index = o.index;
    claim.target.qid = o.qid;
    if (ioctl(r->target_fd, MFLASHKV_LOCAL_QUERY, &claim) != 0)
        return fail_cleanup(-errno);

    const auto& qe = claim.target.endpoint;
    if (qe.buffer_kind == MFLASHKV_BUFFER_SHARED)
        return fail_cleanup(-ENOTSUP);
    if (qe.abi != MFLASHKV_ABI || !valid_queue_depth(qe.depth) || qe.buffer_slots != qe.depth ||
        qe.buffer_kind > MFLASHKV_BUFFER_HBM || !qe.nsid || !qe.qid || qe.qid > MFLASHKV_QPS ||
        qe.qid != o.qid ||
        (qe.lba_bytes != 512 && qe.lba_bytes != 1024 && qe.lba_bytes != 2048 && qe.lba_bytes != 4096))
        return fail_cleanup(-EINVAL);

    const uint32_t queried_depth = qe.depth;
    const uint32_t queried_buffer_kind = qe.buffer_kind;
    const uint32_t queried_lba_bytes = qe.lba_bytes;
    const uint32_t queried_nsid = qe.nsid;
    const uint32_t queried_qid = qe.qid;
    const uint64_t queried_ns_blocks = qe.ns_blocks;
    const uint32_t lbas = kBlockBytes / queried_lba_bytes;
    const uint64_t total_blocks = queried_ns_blocks / lbas;
    if (o.first_block >= total_blocks || o.block_count > total_blocks - o.first_block)
        return fail_cleanup(-EINVAL);

    if (queried_buffer_kind == MFLASHKV_BUFFER_HBM) {
        if (std::memcmp(gpu.uuid.bytes, claim.ipc.gpu_uuid, sizeof(gpu.uuid.bytes)) != 0)
            return fail_cleanup(-EXDEV);
    }

    // A claim consumes the QID. Only the successful claim owns the current slot addresses.
    if (ioctl(r->target_fd, MFLASHKV_LOCAL_CLAIM, &claim) != 0)
        return fail_cleanup(-errno);

    const auto& e = claim.target.endpoint;
    // Per local_uapi.h, sqdb.bytes is the length of the BAR0 mapping covering both SQ and CQ doorbells.
    if (e.abi != MFLASHKV_ABI || e.depth != queried_depth || e.buffer_slots != e.depth ||
        e.buffer_kind != queried_buffer_kind || e.lba_bytes != queried_lba_bytes || e.nsid != queried_nsid ||
        e.qid != queried_qid || e.ns_blocks != queried_ns_blocks || e.sqdb.bytes < sizeof(uint32_t) ||
        ((e.sqdb.addr | e.cqdb.addr) & (sizeof(uint32_t) - 1)) != 0 ||
        e.sqdb.addr > e.sqdb.bytes - sizeof(uint32_t) || e.cqdb.addr > e.sqdb.bytes - sizeof(uint32_t))
        return fail_cleanup(-EINVAL);
    const uint64_t link_blocks = o.block_count ? o.block_count : (total_blocks - o.first_block);

    DeviceLink initial{};
    initial.transport = LinkTransport::Local;
    initial.qid = e.qid;
    initial.nsid = e.nsid;
    initial.lbas = lbas;
    initial.depth = e.depth;
    initial.ssd_id = o.index;
    initial.first = o.first_block;
    initial.blocks = link_blocks;
    initial.max_polls = o.max_polls;
    initial.phase = 1;

    for (uint32_t i = 0; i < e.depth; ++i) {
        if (!e.data_dma[i] || (e.data_dma[i] & (kBlockBytes - 1)))
            return fail_cleanup(-EINVAL);
    }

    // Populate host-visible target geometry before mapping staging regions.
    auto& remote = link->remote;
    remote = {};
    remote.nvme = {o.index, e.nsid, e.qid, e.lba_bytes, e.ns_blocks, e.depth, e.buffer_slots, o.first_block,
                   link_blocks};
    remote.memory.buffer_kind = e.buffer_kind;
    std::copy_n(e.data_dma, e.depth, remote.memory.data_dma);

    // Map BAR0 Doorbell page via musaHostRegisterIoMemory.
    uint64_t db_base = 0;
    if (int rc =
            map_local_region(*r, MFLASHKV_LOCAL_DB_OFFSET, e.sqdb.bytes, musaHostRegisterIoMemory, &db_base))
        return fail_cleanup(rc);
    remote.memory.sqdb = {db_base + e.sqdb.addr, 0, sizeof(uint32_t)};
    remote.memory.cqdb = {db_base + e.cqdb.addr, 0, sizeof(uint32_t)};

    const uint32_t sq_bytes = e.depth * sizeof(nvme::Command);
    const uint32_t cq_bytes = e.depth * sizeof(nvme::Completion);
    const uint32_t pool_bytes = e.depth * kBlockBytes;

    if (e.buffer_kind == MFLASHKV_BUFFER_HBM) {
        musaIpcMemHandle_t handle{};
        static_assert(sizeof(handle) == sizeof(claim.ipc.ipc_handle), "MUSA IPC handle size mismatch");
        std::memcpy(&handle, claim.ipc.ipc_handle, sizeof(handle));
        void* hbm_ptr = nullptr;
        if (int rc = map_musa_err(musaIpcOpenMemHandle(&hbm_ptr, handle, musaIpcMemLazyEnablePeerAccess)))
            return fail_cleanup(rc);
        r->hbm_ipc_ptr = hbm_ptr;
        const auto base = reinterpret_cast<uintptr_t>(hbm_ptr);
        remote.memory.sq = {base, 0, sq_bytes};
        remote.memory.cq = {base + MFLASHKV_SQ_BYTES, 0, cq_bytes};
        remote.memory.data = {base + MFLASHKV_QUEUE_BYTES, 0, pool_bytes};
    } else {
        uint64_t q_dev = 0;
        uint64_t d_dev = 0;
        if (int rc = map_local_region(*r, MFLASHKV_LOCAL_QUEUE_OFFSET, sq_bytes + cq_bytes, 0, &q_dev))
            return fail_cleanup(rc);
        if (int rc = map_local_region(*r, MFLASHKV_LOCAL_DATA_OFFSET, pool_bytes, 0, &d_dev))
            return fail_cleanup(rc);
        remote.memory.sq = {q_dev, 0, sq_bytes};
        remote.memory.cq = {q_dev + sq_bytes, 0, cq_bytes};
        remote.memory.data = {d_dev, 0, pool_bytes};
    }

    initial.sq = remote.memory.sq;
    initial.cq = remote.memory.cq;
    initial.data = remote.memory.data;
    initial.sqdb = remote.memory.sqdb;
    initial.cqdb = remote.memory.cqdb;

    const size_t dma_bytes = size_t(e.depth) * sizeof(uint64_t);
    if (int rc = map_musa_err(musaMalloc(reinterpret_cast<void**>(&r->dma_table), dma_bytes)))
        return fail_cleanup(rc);
    if (int rc = map_musa_err(musaMemcpy(r->dma_table, e.data_dma, dma_bytes, musaMemcpyHostToDevice)))
        return fail_cleanup(rc);
    initial.dma = r->dma_table;

    if (int rc = map_musa_err(musaMalloc(reinterpret_cast<void**>(&r->device), sizeof(initial))))
        return fail_cleanup(rc);
    if (int rc = map_musa_err(musaMemcpy(r->device, &initial, sizeof(initial), musaMemcpyHostToDevice)))
        return fail_cleanup(rc);
    if (musaStreamSynchronize(nullptr) != musaSuccess)
        return fail_cleanup(kProcessExitRequired);

    link->device = r->device;
    r->lifecycle = LinkLifecycle::Ready;
    return 0;
}

int query_link_state(const IoLink* link, LinkLifecycle* out) {
    if (!link || !out)
        return -EINVAL;
#ifndef MFLASHKV_MUSA_LOCAL_ONLY
    if (link->transport == LinkTransport::RoCE)
        return detail::query_roce_link(link, out);
#endif
    if (link->transport == LinkTransport::Local) {
        if (!link->resources)
            return -EINVAL;
        *out = link->resources->lifecycle;
        return 0;
    }
    if (link->transport == LinkTransport::None) {
        if (link->context || link->resources)
            return -EINVAL;
        *out = LinkLifecycle::Empty;
        return 0;
    }
    return -EINVAL;
}

int close_link(IoLink* link) {
    if (!link)
        return -EINVAL;
#ifndef MFLASHKV_MUSA_LOCAL_ONLY
    if (link->transport == LinkTransport::RoCE)
        return detail::close_roce_link(link);
#endif
    if (link->transport == LinkTransport::None)
        return (!link->context && !link->resources) ? 0 : -EINVAL;
    if (link->transport != LinkTransport::Local || !link->resources)
        return -EINVAL;

    auto* r = link->resources;
    if (r->lifecycle == LinkLifecycle::RecoveryRequired)
        return kProcessExitRequired;
    r->lifecycle = LinkLifecycle::Closing;

    // 1. Ensure all GPU work touching mapped doorbells/queues/slots has stopped.
    //    If device sync fails, mappings and target_fd MUST remain alive until process exit.
    if (r->device || r->dma_table || !r->local_mappings.empty() || r->hbm_ipc_ptr) {
        if (musaSetDevice(r->gpu) != musaSuccess || musaDeviceSynchronize() != musaSuccess) {
            r->lifecycle = LinkLifecycle::RecoveryRequired;
            return kProcessExitRequired;
        }
    }
    if (r->device) {
        if (musaFree(r->device) != musaSuccess) {
            r->lifecycle = LinkLifecycle::RecoveryRequired;
            return kProcessExitRequired;
        }
        r->device = nullptr;
        link->device = nullptr;
    }
    if (r->dma_table) {
        if (musaFree(r->dma_table) != musaSuccess) {
            r->lifecycle = LinkLifecycle::RecoveryRequired;
            return kProcessExitRequired;
        }
        r->dma_table = nullptr;
    }

    // 2. Unregister MUSA host mappings and unmap VMAs before closing target_fd.
    //    On failure, retain link->resources and target_fd and require process exit.
    while (!r->local_mappings.empty()) {
        auto& m = r->local_mappings.back();
        if (m.registered) {
            if (musaHostUnregister(m.host) != musaSuccess) {
                r->lifecycle = LinkLifecycle::RecoveryRequired;
                return kProcessExitRequired;
            }
            m.registered = false;
        }
        if (m.host) {
            if (munmap(m.host, m.bytes) != 0) {
                r->lifecycle = LinkLifecycle::RecoveryRequired;
                return kProcessExitRequired;
            }
            m.host = nullptr;
        }
        r->local_mappings.pop_back();
    }

    if (r->hbm_ipc_ptr) {
        if (musaIpcCloseMemHandle(r->hbm_ipc_ptr) != musaSuccess) {
            r->lifecycle = LinkLifecycle::RecoveryRequired;
            return kProcessExitRequired;
        }
        r->hbm_ipc_ptr = nullptr;
    }

    if (r->target_fd >= 0) {
        if (close(r->target_fd) != 0) {
            r->lifecycle = LinkLifecycle::RecoveryRequired;
            return kProcessExitRequired;
        }
        r->target_fd = -1;
    }

    delete r;
    link->resources = nullptr;
    link->remote = {};
    link->transport = LinkTransport::None;
    return 0;
}
} // namespace mflashkv::musa

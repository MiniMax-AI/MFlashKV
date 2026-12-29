#include "host_internal.hpp"
#include "mflashkv/local_uapi.h"
#include <cuda_runtime.h>
#include <cstring>
#include <memory>
#include <new>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace mflashkv::detail {
static int import_range(LinkRemoteDevice& remote, const mflashkv_endpoint& e, uint32_t ssd_id,
                        uint64_t first, uint64_t count) {
    if (e.abi != MFLASHKV_ABI || !e.qid || !e.nsid || e.buffer_slots != e.depth ||
        (e.lba_bytes != 512 && e.lba_bytes != 1024 && e.lba_bytes != 2048 && e.lba_bytes != 4096))
        return -EINVAL;
    const uint64_t total = e.ns_blocks / (kBlockBytes / e.lba_bytes);
    if (first >= total || count > total - first)
        return -EINVAL;
    remote.nvme = {ssd_id, e.nsid, e.qid, e.lba_bytes, e.ns_blocks, e.depth,
                   e.buffer_slots, first, count ? count : total - first};
    remote.memory.buffer_kind = e.buffer_kind;
    return 0;
}

int import_geometry(LinkRemoteDevice& remote, const mflashkv_endpoint& e, uint32_t ssd_id, uint64_t first,
                    uint64_t count) {
    if (e.qid > MFLASHKV_QPS || !valid_queue_depth(e.depth) || e.buffer_kind > MFLASHKV_BUFFER_HBM)
        return -EINVAL;
    return import_range(remote, e, ssd_id, first, count);
}

int import_slots(LinkRemoteDevice& remote, const mflashkv_endpoint& e) {
    for (uint32_t i = 0; i < remote.nvme.depth; ++i) {
        if (!e.data_dma[i] || (e.data_dma[i] & (kBlockBytes - 1)))
            return -EINVAL;
        remote.memory.data_dma[i] = e.data_dma[i];
    }
    return 0;
}

// The runtime and driver APIs use the same codes for terminal device errors.
bool cuda_process_exit_required(int error) {
    switch (error) {
    case cudaErrorIllegalAddress:
    case cudaErrorAssert:
    case cudaErrorLaunchFailure:
    case cudaErrorLaunchTimeout:
    case cudaErrorHardwareStackError:
    case cudaErrorIllegalInstruction:
    case cudaErrorMisalignedAddress:
    case cudaErrorInvalidAddressSpace:
    case cudaErrorInvalidPc:
    case cudaErrorECCUncorrectable:
    case cudaErrorContextIsDestroyed:
        return true;
    default:
        return false;
    }
}

static int cuda_error(cudaError_t e) {
    if (e == cudaSuccess)
        return 0;
    if (e == cudaErrorMemoryAllocation)
        return -ENOMEM;
    if (e == cudaErrorNotSupported)
        return -ENOTSUP;
    if (e == cudaErrorInvalidDevice) {
        (void)cudaGetLastError();
        return -ENODEV;
    }
    return cuda_process_exit_required(e) ? kProcessExitRequired : -EIO;
}
static int cuda_error(CUresult e) {
    if (e == CUDA_SUCCESS)
        return 0;
    return cuda_process_exit_required(e) ? kProcessExitRequired : -EIO;
}
static void checked(cudaError_t e) {
    if (int rc = cuda_error(e))
        throw rc;
}
static uint8_t* map_local(LinkResources& r, off_t offset, uint32_t bytes, unsigned int flags = 0) {
    void* host = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, r.target_fd, offset);
    if (host == MAP_FAILED)
        throw -errno;
    r.mappings.push_back({host, bytes, false});
    checked(cudaHostRegister(host, bytes, cudaHostRegisterMapped | flags));
    r.mappings.back().registered = true;
    void* device = nullptr;
    checked(cudaHostGetDevicePointer(&device, host, 0));
    return static_cast<uint8_t*>(device);
}

// Memory the caller pinned (cudaHostAlloc, cudaHostRegister, framework pinned allocators and views
// into them) is used in place. cudaHostRegister rejects such ranges with an error that depends on
// how they were pinned, so look up the pinned allocation holding the range instead.
static bool pinned_by_caller(const void* address, size_t bytes) {
    CUmemorytype type{};
    CUdeviceptr start = 0;
    size_t size = 0;
    CUpointer_attribute attributes[] = {CU_POINTER_ATTRIBUTE_MEMORY_TYPE, CU_POINTER_ATTRIBUTE_RANGE_START_ADDR,
                                        CU_POINTER_ATTRIBUTE_RANGE_SIZE};
    void* values[] = {&type, &start, &size};
    const auto p = reinterpret_cast<CUdeviceptr>(address);
    if (cuPointerGetAttributes(3, attributes, values, p) != CUDA_SUCCESS || type != CU_MEMORYTYPE_HOST)
        return false;
    return p >= start && p - start <= size && bytes <= size - (p - start);
}

static void map_staging(LinkResources& r, RemoteMemory& memory, const mflashkv_local_claim& claim) {
    const auto& e = claim.target.endpoint;
    auto* db = map_local(r, MFLASHKV_LOCAL_DB_OFFSET, e.sqdb.bytes, cudaHostRegisterIoMemory);
    memory.sqdb = {reinterpret_cast<uintptr_t>(db + e.sqdb.addr), 0, sizeof(uint32_t)};
    memory.cqdb = {reinterpret_cast<uintptr_t>(db + e.cqdb.addr), 0, sizeof(uint32_t)};
    const uint32_t sq_bytes = e.depth * sizeof(nvme::Command);
    const uint32_t cq_bytes = e.depth * sizeof(nvme::Completion);
    const uint32_t pool_bytes = e.depth * kBlockBytes;
    uint8_t *sq, *cq, *pool;
    if (e.buffer_kind == MFLASHKV_BUFFER_HBM) {
        CUipcMemHandle handle;
        static_assert(sizeof(handle) == sizeof(claim.ipc.ipc_handle));
        memcpy(&handle, claim.ipc.ipc_handle, sizeof(handle));
        CUdeviceptr ptr;
        if (int rc = cuda_error(cuIpcOpenMemHandle(&ptr, handle, CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS)))
            throw rc;
        sq = reinterpret_cast<uint8_t*>(ptr);
        cq = sq + sq_bytes;
        pool = cq + cq_bytes;
    } else {
        if (e.buffer_kind == MFLASHKV_BUFFER_SHARED) {
            auto ring = [&](off_t offset, uint32_t bytes, uint32_t flag) {
                const unsigned flags = (claim.shared.flags & flag) ? cudaHostRegisterIoMemory : 0;
                return map_local(r, offset, (bytes + 4095u) & ~4095u, flags);
            };
            sq = ring(MFLASHKV_LOCAL_QUEUE_OFFSET, sq_bytes, MFLASHKV_SHARED_SQ_IO);
            cq = ring(MFLASHKV_LOCAL_CQ_OFFSET, cq_bytes, MFLASHKV_SHARED_CQ_IO);
        } else {
            sq = map_local(r, MFLASHKV_LOCAL_QUEUE_OFFSET, sq_bytes + cq_bytes);
            cq = sq + sq_bytes;
        }
        pool = map_local(r, MFLASHKV_LOCAL_DATA_OFFSET, pool_bytes);
    }
    memory.sq = {reinterpret_cast<uintptr_t>(sq), 0, sq_bytes};
    memory.cq = {reinterpret_cast<uintptr_t>(cq), 0, cq_bytes};
    memory.data = {reinterpret_cast<uintptr_t>(pool), 0, pool_bytes};
}

static int return_shared_queue(const IoLink& link) {
    const int fd = link.resources->target_fd;
    if (!link.device) // Open failed before the queue was published.
        return ioctl(fd, MFLASHKV_LOCAL_CANCEL, nullptr) ? -errno : 0;
    LinkStateDevice state;
    const auto* device = link.resources->device;
    if (int rc = cuda_error(cudaMemcpy(&state, &device->state, sizeof(state), cudaMemcpyDeviceToHost)))
        return rc;
    if (state.fault)
        return -EIO;
    if (state.submit.count)
        return -EBUSY;
    const auto& n = state.nvme;
    mflashkv_shared_queue final{n.sq_tail, n.cq_head, n.cq_phase, 0, 0};
    return ioctl(fd, MFLASHKV_LOCAL_RETURN, &final) ? -errno : 0;
}
} // namespace mflashkv::detail

namespace mflashkv {
int open_local_link(const LocalLinkOptions& o, IoLink* link) {
    if (!link || link->transport != LinkTransport::None || !o.target_device || !o.timeout_ns ||
        o.timeout_ns > INT64_MAX)
        return -EINVAL;
    cudaDeviceProp gpu{};
    if (int rc = detail::cuda_error(cudaSetDevice(o.gpu)))
        return rc;
    if (int rc = detail::cuda_error(cudaGetDeviceProperties(&gpu, o.gpu)))
        return rc;
    if (gpu.major < 8)
        return -ENOTSUP;
    if (int rc = detail::cuda_error(detail::configure_finish_kernels()))
        return rc;
    try {
        auto owner = std::make_unique<detail::LinkResources>();
        auto* r = owner.get();
        // Reserve the doorbell, queue and data mappings before claiming the QID.
        r->mappings.reserve(4);
        r->gpu = o.gpu;
        r->target_fd = open(o.target_device, O_RDWR | O_CLOEXEC);
        if (r->target_fd < 0)
            return -errno;
        link->transport = LinkTransport::Local;
        link->resources = owner.release();
        r->lifecycle = LinkLifecycle::Prepared;
        mflashkv_local_claim claim{};
        claim.target.index = o.index;
        claim.target.qid = o.qid;
        if (ioctl(r->target_fd, MFLASHKV_LOCAL_QUERY, &claim))
            throw -errno;
        DeviceLink initial{};
        initial.transport = LinkTransport::Local;
        initial.timeout_ns = o.timeout_ns;
        const auto& e = claim.target.endpoint;
        if (e.buffer_kind == MFLASHKV_BUFFER_SHARED) {
            if (e.depth < 2 || e.depth > kQueueDepth)
                throw -EINVAL;
            if (int rc = detail::import_range(initial.remote, e, o.index, o.first_block, o.block_count))
                throw rc;
        } else if (int rc = detail::import_geometry(initial.remote, e, o.index, o.first_block, o.block_count)) {
            throw rc;
        }
        if (e.buffer_kind == MFLASHKV_BUFFER_HBM) {
            if (memcmp(gpu.uuid.bytes, claim.ipc.gpu_uuid, sizeof(gpu.uuid.bytes)))
                throw -EXDEV;
            if (gpu.major >= 9 && gpu.gpuDirectRDMAWritesOrdering < cudaGPUDirectRDMAWritesOrderingOwner)
                throw -ENOTSUP;
        }
        // A claim consumes the QID. Only the successful claim owns the current slot addresses.
        if (ioctl(r->target_fd, MFLASHKV_LOCAL_CLAIM, &claim))
            throw -errno;
        link->remote.memory.buffer_kind = e.buffer_kind;
        if (int rc = detail::import_slots(initial.remote, e))
            throw rc;
        detail::map_staging(*r, initial.remote.memory, claim);
        link->remote = {initial.remote.nvme, initial.remote.memory};
        if (e.buffer_kind == MFLASHKV_BUFFER_SHARED) {
            const auto& s = claim.shared;
            initial.remote.nvme.first_block += s.partition_start;
            initial.state.nvme = {s.sq_tail, s.cq_head, s.cq_phase, MFLASHKV_SHARED_CID_BASE};
        }
        detail::checked(cudaMalloc(&r->device, sizeof(initial)));
        detail::checked(cudaMemcpy(r->device, &initial, sizeof(initial), cudaMemcpyHostToDevice));
        detail::checked(cudaStreamSynchronize(nullptr));
        link->device = r->device;
        link->diagnostics = {&r->device->state.fault, &r->device->statistics};
        r->lifecycle = LinkLifecycle::Ready;
        return 0;
    } catch (const std::bad_alloc&) {
        return -ENOMEM;
    } catch (int rc) {
        if (rc == kProcessExitRequired) {
            if (link->remote.memory.buffer_kind == MFLASHKV_BUFFER_SHARED)
                (void)detail::return_shared_queue(*link);
            return rc;
        }
        const int cleanup = close_link(link);
        return cleanup ? cleanup : rc;
    }
}

int open_host_memory_link(const HostMemoryLinkOptions& o, IoLink* link) {
    if (!link || link->transport != LinkTransport::None || !o.address ||
        (reinterpret_cast<uintptr_t>(o.address) & (alignof(uint4) - 1)) || !o.block_count ||
        o.block_count > SIZE_MAX / kBlockBytes)
        return -EINVAL;
    if (int rc = detail::cuda_error(cudaSetDevice(o.gpu)))
        return rc;
    int can_map = 0;
    if (int rc = detail::cuda_error(cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, o.gpu)))
        return rc;
    if (!can_map)
        return -ENOTSUP;
    int major = 0;
    if (int rc = detail::cuda_error(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, o.gpu)))
        return rc;
    // Ampere and newer launch finish with the local read scratch, as for local and RoCE links.
    if (major >= 8)
        if (int rc = detail::cuda_error(detail::configure_finish_kernels()))
            return rc;
    try {
        auto owner = std::make_unique<detail::LinkResources>();
        auto* r = owner.get();
        r->gpu = o.gpu;
        link->transport = LinkTransport::HostMemory;
        link->resources = owner.release();
        r->lifecycle = LinkLifecycle::Prepared;
        const size_t bytes = o.block_count * kBlockBytes;
        if (!detail::pinned_by_caller(o.address, bytes)) {
            const auto registered =
                cudaHostRegister(o.address, bytes, cudaHostRegisterMapped | cudaHostRegisterPortable);
            if (registered != cudaSuccess)
                (void)cudaGetLastError();
            if (registered != cudaErrorHostMemoryAlreadyRegistered) {
                detail::checked(registered);
                r->host_memory = o.address;
            }
        }
        void* blocks = nullptr;
        detail::checked(cudaHostGetDevicePointer(&blocks, o.address, 0));
        DeviceLink initial{};
        initial.transport = LinkTransport::HostMemory;
        initial.remote.nvme.block_count = o.block_count;
        initial.remote.memory.data = {reinterpret_cast<uintptr_t>(blocks), 0, 0};
        link->remote = {initial.remote.nvme, initial.remote.memory};
        detail::checked(cudaMalloc(&r->device, sizeof(initial)));
        detail::checked(cudaMemcpy(r->device, &initial, sizeof(initial), cudaMemcpyHostToDevice));
        detail::checked(cudaStreamSynchronize(nullptr));
        link->device = r->device;
        r->lifecycle = LinkLifecycle::Ready;
        return 0;
    } catch (const std::bad_alloc&) {
        return -ENOMEM;
    } catch (int rc) {
        if (rc == kProcessExitRequired)
            return rc;
        const int cleanup = close_link(link);
        return cleanup ? cleanup : rc;
    }
}

int query_link_state(const IoLink* link, LinkLifecycle* out) {
    if (!link || !out)
        return -EINVAL;
#ifndef MFLASHKV_CUDA_LOCAL_ONLY
    if (link->transport == LinkTransport::RoCE)
        return detail::query_roce_link(link, out);
#endif
    *out = link->transport == LinkTransport::None ? LinkLifecycle::Empty : link->resources->lifecycle;
    return 0;
}

int close_link(IoLink* link) {
    if (!link)
        return -EINVAL;
#ifndef MFLASHKV_CUDA_LOCAL_ONLY
    if (link->transport == LinkTransport::RoCE)
        return detail::close_roce_link(link);
#endif
    if (link->transport == LinkTransport::None)
        return 0;
    auto* r = link->resources;
    if (int rc = detail::cuda_error(cudaSetDevice(r->gpu)))
        return rc;
    if (r->device) {
        if (int rc = detail::cuda_error(cudaDeviceSynchronize()))
            return rc;
    }
    if (link->remote.memory.buffer_kind == MFLASHKV_BUFFER_SHARED && r->lifecycle != LinkLifecycle::Closing) {
        if (int rc = detail::return_shared_queue(*link))
            return rc;
    }
    r->lifecycle = LinkLifecycle::Closing;
    if (r->device) {
        if (int rc = detail::cuda_error(cudaFree(r->device)))
            return rc;
        r->device = nullptr;
        link->device = nullptr;
        link->diagnostics = {};
    }
    while (!r->mappings.empty()) {
        auto& m = r->mappings.back();
        if (m.registered) {
            if (int rc = detail::cuda_error(cudaHostUnregister(m.host)))
                return rc;
            m.registered = false;
        }
        if (munmap(m.host, m.bytes))
            return -errno;
        r->mappings.pop_back();
    }
    if (r->host_memory) {
        if (int rc = detail::cuda_error(cudaHostUnregister(r->host_memory)))
            return rc;
        r->host_memory = nullptr;
    }
    const auto& memory = link->remote.memory;
    if (memory.buffer_kind == MFLASHKV_BUFFER_HBM && memory.sq.addr) {
        if (int rc = detail::cuda_error(cuIpcCloseMemHandle(memory.sq.addr)))
            return rc;
    }
    const int rc = r->target_fd >= 0 && close(r->target_fd) ? -errno : 0;
    delete r;
    link->resources = nullptr;
    link->remote = {};
    link->transport = LinkTransport::None;
    return rc;
}
} // namespace mflashkv

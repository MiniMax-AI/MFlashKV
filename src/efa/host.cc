#include "mflashkv/efa.hpp"
#include <cuda.h>
#include <cuda_runtime.h>
#include <infiniband/efadv.h>
#include <infiniband/verbs.h>
#include <sys/random.h>
#include <unistd.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace mflashkv::efa::detail {
struct BufferResources {
    ibv_mr* mr = nullptr;
};
struct LinkResources {
    IoContext* context = nullptr;
    uint64_t id = 0;
    uint32_t qid = 0;
    LinkLifecycle lifecycle = LinkLifecycle::Empty;
    CUdeviceptr cq_memory = 0, rx_memory = 0;
    ibv_cq_ex *cq = nullptr, *rx_cq = nullptr;
    ibv_qp* qp = nullptr;
    ibv_ah* ah = nullptr;
    void* storage_base = nullptr;
    LocalStorage* storage = nullptr;
    ibv_mr* storage_mr = nullptr;
    DeviceLink* device = nullptr;
    std::vector<uintptr_t> mappings; // EFA BAR ranges mapped into the GPU
    NicPeer self{}, peer{};
    uint32_t qkey = 0; // this QP's QKEY, published in the peer endpoint
};
} // namespace mflashkv::efa::detail

namespace mflashkv::efa {
struct IoContext {
    ContextOptions options{};
    std::string device;
    ibv_context* nic = nullptr;
    ibv_pd* pd = nullptr;
    bool closing = false, process_exit_required = false;
    uint64_t next_link_id = 1;
    std::map<uintptr_t, std::pair<void*, uint32_t>> mappings; // range start -> GPU address, references
    std::vector<std::unique_ptr<detail::LinkResources>> links;
    std::vector<std::unique_ptr<detail::BufferResources>> buffers;
};
} // namespace mflashkv::efa

namespace mflashkv::efa::detail {
static void require(bool ok, int error = EIO) {
    if (!ok)
        throw -error;
}
static int cuda_failure(IoContext* c, cudaError_t e) {
    if (e == cudaSuccess)
        return 0;
    if (e == cudaErrorMemoryAllocation)
        return -ENOMEM;
    if (e == cudaErrorStreamCaptureUnsupported || e == cudaErrorStreamCaptureInvalidated)
        return -ECANCELED;
    c->closing = true;
    switch (e) {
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
        c->process_exit_required = true;
        break;
    default:
        break;
    }
    fprintf(stderr, "mflashkv EFA CUDA: %s; resources retained%s\n", cudaGetErrorString(e),
            c->process_exit_required ? "; process exit required" : "; close the context");
    return c->process_exit_required ? kProcessExitRequired : -EIO;
}
static void checked(IoContext* c, cudaError_t e) {
    if (int rc = cuda_failure(c, e))
        throw rc;
}
static bool known_link(const IoContext* c, const LinkResources* r) {
    return c && r &&
           std::any_of(c->links.begin(), c->links.end(), [r](const auto& p) { return p.get() == r; });
}
static bool known_buffer(const IoContext* c, const BufferResources* r) {
    return c && r &&
           std::any_of(c->buffers.begin(), c->buffers.end(), [r](const auto& p) { return p.get() == r; });
}
// GPU memory registration: dma-buf first, nvidia-peermem as a fallback.
static ibv_mr* register_gpu(ibv_pd* pd, void* address, size_t bytes, int access) {
    const uintptr_t begin = reinterpret_cast<uintptr_t>(address) & ~uintptr_t(4095);
    const uintptr_t end = (reinterpret_cast<uintptr_t>(address) + bytes + 4095) & ~uintptr_t(4095);
    int fd = -1;
    if (cuMemGetHandleForAddressRange(&fd, CUdeviceptr(begin), end - begin,
                                      CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0) == CUDA_SUCCESS) {
        ibv_mr* mr = ibv_reg_dmabuf_mr(pd, reinterpret_cast<uintptr_t>(address) - begin, bytes,
                                       reinterpret_cast<uint64_t>(address), fd, access);
        close(fd);
        if (mr)
            return mr;
    }
    return ibv_reg_mr(pd, address, bytes, access);
}
// Map an EFA BAR range (LLQ ring, doorbell page) into the GPU address space
// with one registration; per-page registrations of the LLQ are not reliable.
static void* map_io(LinkResources* r, void* ptr, size_t bytes) {
    auto* c = r->context;
    const uintptr_t address = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t begin = address & ~uintptr_t(4095), end = (address + bytes + 4095) & ~uintptr_t(4095);
    auto inserted = c->mappings.emplace(begin, std::make_pair(nullptr, 0u));
    auto& m = inserted.first->second;
    if (inserted.second) {
        auto e = cudaHostRegister(reinterpret_cast<void*>(begin), end - begin,
                                  cudaHostRegisterMapped | cudaHostRegisterIoMemory);
        if (e != cudaSuccess) {
            c->mappings.erase(inserted.first);
            (void)cudaGetLastError();
            fprintf(stderr, "mflashkv EFA: cudaHostRegisterIoMemory(EFA BAR): %s (needs CAP_SYS_ADMIN)\n",
                    cudaGetErrorString(e));
            throw e == cudaErrorNotPermitted ? -EPERM : -ENOTSUP;
        }
    }
    ++m.second;
    r->mappings.push_back(begin);
    if (!m.first)
        checked(c, cudaHostGetDevicePointer(&m.first, reinterpret_cast<void*>(begin), 0));
    return static_cast<uint8_t*>(m.first) + (address - begin);
}
static int isolate_qp(ibv_qp* qp) {
    ibv_qp_attr a{};
    a.qp_state = IBV_QPS_ERR;
    return ibv_modify_qp(qp, &a, IBV_QP_STATE) ? -EIO : 0;
}
static int isolate_context(IoContext* c) {
    int result = 0;
    for (const auto& r : c->links)
        if (r->qp && isolate_qp(r->qp))
            result = -EIO;
    return result;
}
static int release_buffer(BufferResources* r) {
    if (r->mr) {
        if (ibv_dereg_mr(r->mr))
            return -EIO;
        r->mr = nullptr;
    }
    return 0;
}
static int release_link(LinkResources* r) {
    auto* c = r->context;
    while (!r->mappings.empty()) {
        const uintptr_t page = r->mappings.back();
        auto it = c->mappings.find(page);
        if (it == c->mappings.end() || !it->second.second)
            return -EIO;
        if (it->second.second == 1) {
            if (int rc = cuda_failure(c, cudaHostUnregister(reinterpret_cast<void*>(page))))
                return rc;
            c->mappings.erase(it);
        } else
            --it->second.second;
        r->mappings.pop_back();
    }
    if (r->qp) {
        if (ibv_destroy_qp(r->qp))
            return -EIO;
        r->qp = nullptr;
    }
    if (r->ah) {
        if (ibv_destroy_ah(r->ah))
            return -EIO;
        r->ah = nullptr;
    }
    for (auto** cq : {&r->cq, &r->rx_cq})
        if (*cq) {
            if (ibv_destroy_cq(ibv_cq_ex_to_cq(*cq)))
                return -EIO;
            *cq = nullptr;
        }
    if (r->storage_mr) {
        if (ibv_dereg_mr(r->storage_mr))
            return -EIO;
        r->storage_mr = nullptr;
    }
    if (r->storage_base) {
        if (int rc = cuda_failure(c, cudaFree(r->storage_base)))
            return rc;
        r->storage_base = nullptr;
        r->storage = nullptr;
    }
    for (auto* memory : {&r->cq_memory, &r->rx_memory})
        if (*memory) {
            if (cuMemFree(*memory) != CUDA_SUCCESS)
                return -EIO;
            *memory = 0;
        }
    if (r->device) {
        if (int rc = cuda_failure(c, cudaFree(r->device)))
            return rc;
        r->device = nullptr;
    }
    return 0;
}
// EFA keys can be 0, so only the address and size are checked.
static bool valid_region(const mflashkv_region& r, uint64_t minimum) {
    return r.addr && r.bytes >= minimum && r.bytes <= UINT64_MAX - r.addr;
}
static int import_endpoint(const LinkOptions& options, DeviceLink& q) {
    const auto& e = options.endpoint;
    if (e.abi != MFLASHKV_EFA_ABI || !e.qkey || (e.qkey >> 31) || !e.qid || e.qid > MFLASHKV_QPS || !e.nsid ||
        !valid_queue_depth(e.depth) ||
        (e.lba_bytes != 512 && e.lba_bytes != 1024 && e.lba_bytes != 2048 && e.lba_bytes != 4096) ||
        !valid_region(e.cmd, uint64_t(e.depth) * sizeof(mflashkv_efa_command)) ||
        !valid_region(e.data, uint64_t(e.depth) * kBlockBytes))
        return -EINVAL;
    const uint64_t total = e.ns_blocks / (kBlockBytes / e.lba_bytes);
    if (options.first_block >= total || options.block_count > total - options.first_block)
        return -EINVAL;
    q.nvme = {options.ssd_id,
              e.nsid,
              e.qid,
              e.lba_bytes,
              e.ns_blocks,
              e.depth,
              e.depth,
              options.first_block,
              options.block_count ? options.block_count : total - options.first_block};
    q.nic.qkey = e.qkey;
    auto& m = q.memory;
    m.cmd = e.cmd;
    m.data = e.data;
    for (uint32_t i = 0; i < e.depth; ++i) {
        if (!e.data_dma[i] || (e.data_dma[i] & 4095))
            return -EINVAL;
        m.data_dma[i] = e.data_dma[i];
    }
    return 0;
}
// A CQ ring in GPU memory so a warp polls local HBM.
static ibv_cq_ex* gpu_cq(IoContext* c, CUdeviceptr* memory, uint32_t entries) {
    const size_t bytes = 2u << 20;
    require(cuMemAlloc(memory, bytes) == CUDA_SUCCESS, ENOMEM);
    require(cuMemsetD8(*memory, 0, bytes) == CUDA_SUCCESS);
    int fd = -1;
    require(cuMemGetHandleForAddressRange(&fd, *memory, bytes, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0) ==
                CUDA_SUCCESS,
            ENOTSUP);
    ibv_cq_init_attr_ex attr{};
    attr.cqe = entries;
    efadv_cq_init_attr efa{};
    efa.flags = EFADV_CQ_INIT_FLAGS_EXT_MEM_DMABUF;
    efa.ext_mem_dmabuf.buffer = reinterpret_cast<uint8_t*>(*memory);
    efa.ext_mem_dmabuf.length = bytes;
    efa.ext_mem_dmabuf.offset = 0;
    efa.ext_mem_dmabuf.fd = fd;
    ibv_cq_ex* cq = efadv_create_cq(c->nic, &attr, &efa, sizeof(efa));
    const int cq_errno = errno;
    close(fd);
    // ENOMEM: device CQ limit (max_cq) reached; other failures mean GPU-memory CQs are unsupported.
    require(cq, cq_errno == ENOMEM ? ENOMEM : ENOTSUP);
    return cq;
}
static void query_gpu_cq(ibv_cq_ex* cq, CUdeviceptr memory, const uint8_t** ring, uint32_t* entries,
                         uint32_t* entry_size) {
    efadv_cq_attr a{};
    require(!efadv_query_cq(ibv_cq_ex_to_cq(cq), &a, sizeof(a)), ENOTSUP);
    require(a.buffer && reinterpret_cast<uintptr_t>(a.buffer) == memory && a.num_entries &&
                !(a.num_entries & (a.num_entries - 1)) && a.entry_size >= 16,
            ENOTSUP);
    *ring = a.buffer;
    *entries = a.num_entries;
    *entry_size = a.entry_size;
}
// Nonzero with bit 31 clear: QKEYs with the high bit set are reserved for privileged use.
static uint32_t random_qkey() {
    uint32_t k = 0;
    while (!k) {
        require(getrandom(&k, sizeof k, 0) == ssize_t(sizeof k), EIO);
        k &= 0x7fffffffu;
    }
    return k;
}
static void configure_nic(LinkResources* r, DeviceLink& q) {
    auto* c = r->context;
    r->cq = gpu_cq(c, &r->cq_memory, kCqEntries);
    r->rx_cq = gpu_cq(c, &r->rx_memory, kRxEntries);
    ibv_qp_init_attr_ex init{};
    init.qp_type = IBV_QPT_DRIVER;
    init.send_cq = ibv_cq_ex_to_cq(r->cq);
    init.recv_cq = ibv_cq_ex_to_cq(r->rx_cq);
    init.cap.max_send_wr = kSqEntries;
    init.cap.max_recv_wr = 1;
    init.cap.max_send_sge = 1;
    init.cap.max_recv_sge = 1;
    init.pd = c->pd;
    init.comp_mask = IBV_QP_INIT_ATTR_PD | IBV_QP_INIT_ATTR_SEND_OPS_FLAGS;
    init.send_ops_flags = IBV_QP_EX_WITH_RDMA_WRITE;
    efadv_qp_init_attr efa_qp{};
    efa_qp.driver_qp_type = EFADV_QP_DRIVER_TYPE_SRD;
    // Target pushes arrive as RDMA writes with immediate and need no posted receives.
    efa_qp.flags = EFADV_QP_FLAGS_UNSOLICITED_WRITE_RECV;
    r->qp = efadv_create_qp_ex(c->nic, &init, &efa_qp, sizeof(efa_qp));
    // ENOMEM here usually means the device QP limit (max_qp, shared by all processes) is reached.
    require(r->qp, errno ? errno : ENOMEM);
    ibv_qp_attr a{};
    a.qp_state = IBV_QPS_INIT;
    a.port_num = 1;
    r->qkey = random_qkey();
    a.qkey = r->qkey;
    require(!ibv_modify_qp(r->qp, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_QKEY));
    a = {};
    a.qp_state = IBV_QPS_RTR;
    require(!ibv_modify_qp(r->qp, &a, IBV_QP_STATE));
    a = {};
    a.qp_state = IBV_QPS_RTS;
    require(!ibv_modify_qp(r->qp, &a, IBV_QP_STATE | IBV_QP_SQ_PSN));
    ibv_gid gid{};
    require(!ibv_query_gid(c->nic, 1, 0, &gid));
    r->self.qpn = r->qp->qp_num;
    memcpy(r->self.gid, gid.raw, 16);

    ibv_ah_attr ah{};
    ah.is_global = 1;
    ah.port_num = 1;
    memcpy(ah.grh.dgid.raw, r->peer.gid, 16);
    r->ah = ibv_create_ah(c->pd, &ah);
    require(r->ah, EHOSTUNREACH);
    efadv_ah_attr efa_ah{};
    require(!efadv_query_ah(r->ah, &efa_ah, sizeof(efa_ah)));

    efadv_wq_attr sq{}, rq{};
    require(!efadv_query_qp_wqs(r->qp, &sq, &rq, sizeof(sq)), ENOTSUP);
    require(sq.buffer && sq.doorbell && sq.entry_size >= 64 && sq.entry_size % 16 == 0 && sq.num_entries &&
                !(sq.num_entries & (sq.num_entries - 1)),
            ENOTSUP);
    auto& n = q.nic;
    n.sq_ring = static_cast<uint8_t*>(map_io(r, sq.buffer, size_t(sq.entry_size) * sq.num_entries));
    n.sq_doorbell = static_cast<uint32_t*>(map_io(r, sq.doorbell, 4));
    query_gpu_cq(r->cq, r->cq_memory, &n.cq_ring, &n.cq_entries, &n.cq_entry_size);
    query_gpu_cq(r->rx_cq, r->rx_memory, &n.rx_ring, &n.rx_entries, &n.rx_entry_size);
    require(n.cq_entries >= sq.num_entries && n.rx_entries >= kQueueDepth, ENOTSUP);
    n.sq_entries = sq.num_entries;
    n.sq_entry_size = sq.entry_size;
    n.remote_qpn = r->peer.qpn;
    n.ah = efa_ah.ahn;
}
} // namespace mflashkv::efa::detail

namespace mflashkv::efa {
int create_context(const ContextOptions& options, IoContext** out) {
    if (!out || *out || !options.device || !*options.device || options.gpu < 0 || !options.timeout_ns ||
        options.timeout_ns > INT64_MAX)
        return -EINVAL;
    std::unique_ptr<IoContext> owner;
    try {
        owner = std::make_unique<IoContext>();
        owner->device = options.device;
    } catch (const std::bad_alloc&) {
        return -ENOMEM;
    }
    auto* c = owner.get();
    c->options = options;
    c->options.device = c->device.c_str();
    const auto device = cudaSetDevice(options.gpu);
    if (device != cudaSuccess) {
        (void)cudaGetLastError();
        return device == cudaErrorInvalidDevice ? -EINVAL : detail::cuda_failure(c, device);
    }
    int rc = 0;
    try {
        detail::checked(c, cudaFree(nullptr)); // create the primary context for the driver API
        int count = 0;
        auto** list = ibv_get_device_list(&count);
        detail::require(list);
        for (int i = 0; i < count && !c->nic; ++i)
            if (!strcmp(ibv_get_device_name(list[i]), options.device))
                c->nic = ibv_open_device(list[i]);
        ibv_free_device_list(list);
        detail::require(c->nic, ENODEV);
        efadv_device_attr attr{};
        detail::require(!efadv_query_device(c->nic, &attr, sizeof(attr)), ENODEV);
        detail::require((attr.device_caps & EFADV_DEVICE_ATTR_CAPS_RDMA_WRITE) &&
                            (attr.device_caps & EFADV_DEVICE_ATTR_CAPS_CQ_WITH_EXT_MEM_DMABUF) &&
                            (attr.device_caps & EFADV_DEVICE_ATTR_CAPS_UNSOLICITED_WRITE_RECV),
                        ENOTSUP);
        c->pd = ibv_alloc_pd(c->nic);
        detail::require(c->pd);
    } catch (int error) {
        rc = error;
    }
    *out = owner.release();
    if (rc) {
        const int cleanup = close_context(out);
        return cleanup ? cleanup : rc;
    }
    return 0;
}
int register_buffer(IoContext* c, void* address, size_t bytes, IoBuffer* buffer) {
    if (!c || !buffer || buffer->context || buffer->resources || bytes < kBlockBytes || !address)
        return -EINVAL;
    if (c->closing)
        return -ESHUTDOWN;
    if (int rc = detail::cuda_failure(c, cudaSetDevice(c->options.gpu)))
        return rc;
    cudaPointerAttributes attr{};
    if (cudaPointerGetAttributes(&attr, address) != cudaSuccess || attr.type != cudaMemoryTypeDevice ||
        attr.device != c->options.gpu) {
        (void)cudaGetLastError();
        return -EINVAL;
    }
    CUdeviceptr allocation = 0;
    size_t allocation_bytes = 0;
    unsigned sync_memops = 1;
    if (cuMemGetAddressRange(&allocation, &allocation_bytes, CUdeviceptr(address)) != CUDA_SUCCESS ||
        cuPointerSetAttribute(&sync_memops, CU_POINTER_ATTRIBUTE_SYNC_MEMOPS, allocation) != CUDA_SUCCESS)
        return -EIO;
    try {
        auto owner = std::make_unique<detail::BufferResources>();
        auto* r = owner.get();
        c->buffers.push_back(std::move(owner));
        buffer->context = c;
        buffer->resources = r;
        errno = 0;
        r->mr = detail::register_gpu(c->pd, address, bytes, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
        if (!r->mr)
            return errno ? -errno : -EIO;
        // Requests carry one key, used locally and by the target's pushes.
        if (r->mr->lkey != r->mr->rkey)
            return -ENOTSUP;
        buffer->view = {static_cast<uint8_t*>(address), bytes, r->mr->lkey};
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
    auto* r = buffer->resources;
    if (!detail::known_buffer(c, r))
        return -EINVAL;
    if (c->process_exit_required)
        return kProcessExitRequired;
    if (int rc = detail::cuda_failure(c, cudaSetDevice(c->options.gpu)))
        return rc;
    if (int rc = detail::cuda_failure(c, cudaDeviceSynchronize()))
        return rc;
    if (int rc = detail::release_buffer(r))
        return rc;
    c->buffers.erase(
        std::find_if(c->buffers.begin(), c->buffers.end(), [r](const auto& p) { return p.get() == r; }));
    buffer->context = nullptr;
    buffer->resources = nullptr;
    buffer->view = {};
    return 0;
}
int prepare_link(IoContext* c, const LinkOptions& options, IoLink* link, mflashkv_efa_endpoint* peer) {
    if (!c || !link || !peer || link->resources || link->context)
        return -EINVAL;
    if (c->closing)
        return -ESHUTDOWN;
    // DeviceLink carries one DMA address per slot; keep it off the stack.
    std::unique_ptr<DeviceLink> initial;
    try {
        initial = std::make_unique<DeviceLink>();
    } catch (const std::bad_alloc&) {
        return -ENOMEM;
    }
    if (int rc = detail::import_endpoint(options, *initial))
        return rc;
    for (const auto& r : c->links)
        if (r->peer.qpn == options.endpoint.qpn && !memcmp(r->peer.gid, options.endpoint.gid, 16) &&
            initial->nvme.qid == r->qid)
            return -EEXIST;
    detail::LinkResources* r = nullptr;
    try {
        auto owner = std::make_unique<detail::LinkResources>();
        r = owner.get();
        r->context = c;
        r->id = c->next_link_id++;
        r->qid = initial->nvme.qid;
        r->peer.qpn = options.endpoint.qpn;
        memcpy(r->peer.gid, options.endpoint.gid, 16);
        c->links.push_back(std::move(owner));
        detail::checked(c, cudaSetDevice(c->options.gpu));
        detail::configure_nic(r, *initial);
        detail::checked(c, cudaMalloc(&r->storage_base, sizeof(LocalStorage) + 4095));
        r->storage = reinterpret_cast<LocalStorage*>((reinterpret_cast<uintptr_t>(r->storage_base) + 4095) &
                                                     ~uintptr_t(4095));
        detail::checked(c, cudaMemset(r->storage, 0, sizeof(LocalStorage)));
        unsigned sync_memops = 1;
        detail::require(cuPointerSetAttribute(&sync_memops, CU_POINTER_ATTRIBUTE_SYNC_MEMOPS,
                                              CUdeviceptr(r->storage_base)) == CUDA_SUCCESS);
        r->storage_mr = detail::register_gpu(c->pd, r->storage, sizeof(LocalStorage),
                                             IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
        detail::require(r->storage_mr);
        detail::require(r->storage_mr->lkey == r->storage_mr->rkey, ENOTSUP);
        initial->link_id = r->id;
        initial->timeout_ns = c->options.timeout_ns;
        initial->storage = r->storage;
        initial->storage_key = r->storage_mr->lkey;
        detail::checked(c, cudaMalloc(&r->device, sizeof(DeviceLink)));
        detail::checked(c, cudaMemcpy(r->device, initial.get(), sizeof(DeviceLink), cudaMemcpyHostToDevice));
        detail::checked(c, cudaStreamSynchronize(nullptr));
        r->lifecycle = LinkLifecycle::Prepared;
        link->context = c;
        link->resources = r;
        link->link_id = r->id;
        link->nvme = initial->nvme;
        link->self = r->self;
        link->peer = r->peer;
        link->device = r->device;
        *peer = {};
        peer->abi = MFLASHKV_EFA_ABI;
        peer->qid = options.endpoint.qid;
        peer->qpn = r->self.qpn;
        peer->qkey = r->qkey;
        memcpy(peer->gid, r->self.gid, 16);
        return 0;
    } catch (int rc) {
        c->closing = true;
        (void)detail::isolate_context(c);
        return rc;
    } catch (const std::bad_alloc&) {
        c->closing = true;
        (void)detail::isolate_context(c);
        return -ENOMEM;
    }
}
int activate_link(IoLink* link) {
    if (!link || !detail::known_link(link->context, link->resources))
        return -EINVAL;
    if (link->context->closing)
        return -ESHUTDOWN;
    if (link->resources->lifecycle != LinkLifecycle::Prepared)
        return -EINVAL;
    link->resources->lifecycle = LinkLifecycle::Ready;
    return 0;
}
int query_link_state(const IoLink* link, LinkLifecycle* out) {
    if (!link || !out)
        return -EINVAL;
    if (!link->context && !link->resources) {
        *out = LinkLifecycle::Empty;
        return 0;
    }
    if (!detail::known_link(link->context, link->resources))
        return -EINVAL;
    *out = link->context->closing ? LinkLifecycle::RecoveryRequired : link->resources->lifecycle;
    return 0;
}
int close_link(IoLink* link) {
    if (!link)
        return -EINVAL;
    if (!link->resources && !link->context)
        return 0;
    auto* c = link->context;
    auto* r = link->resources;
    if (!detail::known_link(c, r))
        return -EINVAL;
    r->lifecycle = LinkLifecycle::Closing;
    if (r->qp && detail::isolate_qp(r->qp))
        return -EIO;
    if (c->process_exit_required)
        return kProcessExitRequired;
    if (int rc = detail::cuda_failure(c, cudaSetDevice(c->options.gpu)))
        return rc;
    if (int rc = detail::cuda_failure(c, cudaDeviceSynchronize()))
        return rc;
    if (int rc = detail::release_link(r))
        return rc;
    c->links.erase(
        std::find_if(c->links.begin(), c->links.end(), [r](const auto& p) { return p.get() == r; }));
    link->context = nullptr;
    link->resources = nullptr;
    link->device = nullptr;
    link->link_id = 0;
    link->nvme = {};
    link->self = link->peer = {};
    return 0;
}
int close_context(IoContext** holder) {
    if (!holder)
        return -EINVAL;
    auto* c = *holder;
    if (!c)
        return 0;
    c->closing = true;
    const int isolation = detail::isolate_context(c);
    if (c->process_exit_required)
        return kProcessExitRequired;
    if (int rc = detail::cuda_failure(c, cudaSetDevice(c->options.gpu)))
        return rc;
    if (int rc = detail::cuda_failure(c, cudaDeviceSynchronize()))
        return rc;
    if (isolation)
        return isolation;
    while (!c->links.empty()) {
        if (int rc = detail::release_link(c->links.back().get()))
            return rc;
        c->links.pop_back();
    }
    while (!c->buffers.empty()) {
        if (int rc = detail::release_buffer(c->buffers.back().get()))
            return rc;
        c->buffers.pop_back();
    }
    if (!c->mappings.empty())
        return -EIO;
    if (c->pd) {
        if (ibv_dealloc_pd(c->pd))
            return -EIO;
        c->pd = nullptr;
    }
    if (c->nic) {
        if (ibv_close_device(c->nic))
            return -EIO;
        c->nic = nullptr;
    }
    delete c;
    *holder = nullptr;
    return 0;
}
} // namespace mflashkv::efa

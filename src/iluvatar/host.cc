#include "mflashkv/iluvatar.hpp"
#include <cuda.h>
#include <cuda_runtime.h>
#include <infiniband/mlx5dv.h>
#include <infiniband/verbs.h>
#include <unistd.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <new>
#include <vector>

namespace mflashkv::iluvatar {
namespace detail {

// Conservative alignment for the library-owned LocalStorage control buffer.
inline constexpr size_t kDmaBufGranularity = 2u << 20;

struct MappedRange {
    uintptr_t base = 0;
    size_t size = 0;
    CUdeviceptr dev_ptr = 0;
    bool io = false;
    uint32_t refcount = 0;
};

struct QueueMapper {
    std::vector<MappedRange> ranges;

    template <class T>
    int map(void* address, size_t length, bool io, volatile T** out, std::vector<uintptr_t>& held) {
        if (!address || !length || !out)
            return -EINVAL;
        const size_t page_size = static_cast<size_t>(sysconf(_SC_PAGESIZE));
        const uintptr_t addr = reinterpret_cast<uintptr_t>(address);
        const uintptr_t base = addr & ~(page_size - 1);
        const uintptr_t end = (addr + length + page_size - 1) & ~(page_size - 1);
        const size_t span = end - base;

        for (auto& r : ranges) {
            if (r.dev_ptr && addr >= r.base && addr + length <= r.base + r.size && r.io == io) {
                ++r.refcount;
                held.push_back(r.base);
                *out = reinterpret_cast<volatile T*>(r.dev_ptr + (addr - r.base));
                return 0;
            }
            if (!(end <= r.base || base >= r.base + r.size)) {
                std::fprintf(stderr, "mflashkv_iluvatar: overlapping host register range\n");
                return -EINVAL;
            }
        }
        unsigned flags = CU_MEMHOSTREGISTER_DEVICEMAP | (io ? CU_MEMHOSTREGISTER_IOMEMORY : 0);
        CUresult rc = cuMemHostRegister(reinterpret_cast<void*>(base), span, flags);
        if (rc != CUDA_SUCCESS) {
            std::fprintf(stderr, "mflashkv_iluvatar: cuMemHostRegister(%p, %zu, io=%d) rc=%d\n",
                         reinterpret_cast<void*>(base), span, int(io), int(rc));
            return -EIO;
        }
        CUdeviceptr dev = 0;
        rc = cuMemHostGetDevicePointer(&dev, reinterpret_cast<void*>(base), 0);
        if (rc != CUDA_SUCCESS) {
            if (cuMemHostUnregister(reinterpret_cast<void*>(base)) != CUDA_SUCCESS) {
                // Keep the failed registration for rollback before destroying the QP.
                ranges.push_back({base, span, 0, io, 1});
                held.push_back(base);
            }
            return -EIO;
        }
        ranges.push_back({base, span, dev, io, 1});
        held.push_back(base);
        *out = reinterpret_cast<volatile T*>(dev + (addr - base));
        return 0;
    }

    int release(std::vector<uintptr_t>& held) {
        while (!held.empty()) {
            auto it = std::find_if(ranges.begin(), ranges.end(),
                                   [&](const auto& r) { return r.base == held.back(); });
            if (it == ranges.end())
                return -EIO;
            if (it->refcount == 1) {
                if (cuMemHostUnregister(reinterpret_cast<void*>(it->base)) != CUDA_SUCCESS)
                    return -EIO;
                ranges.erase(it);
            } else {
                --it->refcount;
            }
            held.pop_back();
        }
        return 0;
    }
};

// Library-owned DMA-BUF allocation backing one link's LocalStorage control area.
struct BufferResources {
    CUdeviceptr raw_alloc = 0;
    CUdeviceptr aligned_ptr = 0;
    size_t aligned_bytes = 0;
    int dmabuf_fd = -1;
    ibv_mr* mr = nullptr;
};

// Registration of a caller-owned GPU payload range; only the MR is ours to free.
struct RegisteredBuffer {
    ibv_mr* mr = nullptr;
};

struct LinkResources {
    LinkLifecycle lifecycle = LinkLifecycle::Empty;
    ibv_cq* cq = nullptr;
    ibv_td* td = nullptr;
    ibv_pd* parent = nullptr;
    ibv_qp* qp = nullptr;
    BufferResources storage_buf{};
    DeviceLink* device_link = nullptr;
    Mlx5DeviceQp* device_nic = nullptr;
    std::vector<uintptr_t> mapped_bases;
    mflashkv_endpoint remote_ep{};
    uint32_t negotiated_mtu = 1024;
    IoLink* owner = nullptr;
};

} // namespace detail

struct IoContext {
    ContextOptions options{};
    bool closing = false;
    bool process_exit_required = false;
    ibv_context* nic = nullptr;
    ibv_pd* pd = nullptr;
    ibv_gid local_gid{};
    uint32_t port_active_mtu = 1024;
    uint64_t clock_rate_khz = 500000;
    uint64_t next_link_id = 1;
    detail::QueueMapper mapper{};
    std::vector<std::unique_ptr<detail::RegisteredBuffer>> buffers;
    std::vector<std::unique_ptr<detail::LinkResources>> links;
};

namespace {

uint32_t mtu_enum_to_bytes(ibv_mtu m) {
    switch (m) {
    case IBV_MTU_256:
        return 256;
    case IBV_MTU_512:
        return 512;
    case IBV_MTU_1024:
        return 1024;
    case IBV_MTU_2048:
        return 2048;
    case IBV_MTU_4096:
        return 4096;
    default:
        return 1024;
    }
}

ibv_mtu bytes_to_mtu_enum(uint32_t b) {
    switch (b) {
    case 256:
        return IBV_MTU_256;
    case 512:
        return IBV_MTU_512;
    case 1024:
        return IBV_MTU_1024;
    case 2048:
        return IBV_MTU_2048;
    case 4096:
        return IBV_MTU_4096;
    default:
        return IBV_MTU_1024;
    }
}

int alloc_dmabuf_gpu(ibv_pd* pd, size_t req_bytes, detail::BufferResources& out) {
    const size_t gran = detail::kDmaBufGranularity;
    if (req_bytes > SIZE_MAX - gran - (gran - 1))
        return -EOVERFLOW;
    const size_t aligned_bytes = ((req_bytes + gran - 1) / gran) * gran;
    CUdeviceptr raw = 0;
    CUresult rc = cuMemAlloc(&raw, aligned_bytes + gran);
    if (rc != CUDA_SUCCESS)
        return -ENOMEM;
    out.raw_alloc = raw;
    const CUdeviceptr aligned = (raw + gran - 1) & ~CUdeviceptr(gran - 1);
    unsigned int sync = 1;
    if (cuPointerSetAttribute(&sync, CU_POINTER_ATTRIBUTE_SYNC_MEMOPS, raw) != CUDA_SUCCESS ||
        cuMemsetD8(aligned, 0, aligned_bytes) != CUDA_SUCCESS) {
        return -EIO;
    }
    int fd = -1;
    rc = cuMemGetHandleForAddressRange(&fd, aligned, aligned_bytes, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0);
    if (rc != CUDA_SUCCESS || fd < 0) {
        return -EIO;
    }
    const int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
    ibv_mr* mr = ibv_reg_dmabuf_mr(pd, 0, aligned_bytes, aligned, fd, access);
    if (!mr) {
        int err = errno ? -errno : -EIO;
        close(fd);
        return err;
    }
    out.aligned_ptr = aligned;
    out.aligned_bytes = aligned_bytes;
    out.dmabuf_fd = fd;
    out.mr = mr;
    return 0;
}

int release_dmabuf_gpu(detail::BufferResources& b) {
    if (b.mr) {
        if (ibv_dereg_mr(b.mr))
            return -EIO;
        b.mr = nullptr;
    }
    if (b.dmabuf_fd >= 0) {
        close(b.dmabuf_fd);
        b.dmabuf_fd = -1;
    }
    if (b.raw_alloc) {
        if (cuMemFree(b.raw_alloc) != CUDA_SUCCESS)
            return -EIO;
        b.raw_alloc = 0;
        b.aligned_ptr = 0;
        b.aligned_bytes = 0;
    }
    return 0;
}

bool valid_region(const mflashkv_region& r, uint64_t minimum) {
    return r.addr && r.rkey && r.bytes >= minimum && r.bytes <= UINT64_MAX - r.addr;
}

int isolate_qp(ibv_qp* qp) {
    if (!qp || qp->state == IBV_QPS_ERR || qp->state == IBV_QPS_RESET)
        return 0;
    ibv_qp_attr err{};
    err.qp_state = IBV_QPS_ERR;
    return ibv_modify_qp(qp, &err, IBV_QP_STATE) ? -EIO : 0;
}

int isolate_context(IoContext* c) {
    int result = 0;
    for (const auto& link : c->links)
        if (isolate_qp(link->qp))
            result = -EIO;
    return result;
}

int synchronization_failure(IoContext* c) {
    c->closing = true;
    c->process_exit_required = true;
    (void)isolate_context(c);
    return kProcessExitRequired;
}

void clear_link(IoLink& link) {
    link.context = nullptr;
    link.resources = nullptr;
    link.device = nullptr;
    link.link_id = 0;
    link.local = {};
    link.remote = {};
}

auto find_link(IoContext* c, const IoLink* link) {
    return std::find_if(c->links.begin(), c->links.end(),
                        [link](const auto& r) { return r.get() == link->resources && r->owner == link; });
}

int release_link_resources(IoContext* c, detail::LinkResources* r) {
    if (!r)
        return 0;
    r->lifecycle = LinkLifecycle::Closing;
    if (isolate_qp(r->qp) || c->mapper.release(r->mapped_bases))
        return -EIO;
    if (r->qp) {
        if (ibv_destroy_qp(r->qp))
            return -EIO;
        r->qp = nullptr;
    }
    if (r->cq) {
        if (ibv_destroy_cq(r->cq))
            return -EIO;
        r->cq = nullptr;
    }
    if (r->device_nic) {
        if (cudaFree(r->device_nic))
            return -EIO;
        r->device_nic = nullptr;
    }
    if (r->device_link) {
        if (cudaFree(r->device_link))
            return -EIO;
        r->device_link = nullptr;
    }
    if (r->parent && ibv_dealloc_pd(r->parent))
        return -EIO;
    r->parent = nullptr;
    if (r->td && ibv_dealloc_td(r->td))
        return -EIO;
    r->td = nullptr;
    if (release_dmabuf_gpu(r->storage_buf))
        return -EIO;
    r->lifecycle = LinkLifecycle::Empty;
    return 0;
}

} // namespace

int create_context(const ContextOptions& opt, IoContext** out) {
    if (!out || *out || opt.gpu < 0 || !opt.hca || !*opt.hca || opt.gid_index < 0 || !opt.port ||
        opt.rd_atomic < 1 || opt.rd_atomic > 16 || opt.port > 255 || opt.gid_index > 255 ||
        opt.traffic_class > 255 || !opt.timeout_ns || opt.timeout_ns > INT64_MAX ||
        (opt.path_mtu && !mflashkv_valid_path_mtu(opt.path_mtu)))
        return -EINVAL;
    *out = nullptr;
    if (cudaSetDevice(opt.gpu) != cudaSuccess)
        return -ENODEV;
    if (cudaFree(nullptr) != cudaSuccess)
        return -EIO;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, opt.gpu) != cudaSuccess)
        return -EIO;

    std::unique_ptr<IoContext> ctx(new (std::nothrow) IoContext{});
    if (!ctx)
        return -ENOMEM;
    int count = 0;
    ibv_device** devs = ibv_get_device_list(&count);
    if (!devs)
        return -ENODEV;
    ibv_device* chosen = nullptr;
    for (int i = 0; i < count; ++i) {
        if (!std::strcmp(ibv_get_device_name(devs[i]), opt.hca)) {
            chosen = devs[i];
            break;
        }
    }
    if (!chosen) {
        ibv_free_device_list(devs);
        return -ENODEV;
    }
    ibv_context* nic = ibv_open_device(chosen);
    ibv_free_device_list(devs);
    if (!nic)
        return errno ? -errno : -EIO;

    ibv_port_attr pattr{};
    if (ibv_query_port(nic, uint8_t(opt.port), &pattr)) {
        ibv_close_device(nic);
        return -EIO;
    }
    if (pattr.state != IBV_PORT_ACTIVE || pattr.link_layer != IBV_LINK_LAYER_ETHERNET) {
        ibv_close_device(nic);
        return -ENETDOWN;
    }
    ibv_gid gid{};
    if (ibv_query_gid(nic, uint8_t(opt.port), opt.gid_index, &gid)) {
        ibv_close_device(nic);
        return -EIO;
    }
    ibv_pd* pd = ibv_alloc_pd(nic);
    if (!pd) {
        ibv_close_device(nic);
        return -ENOMEM;
    }

    ctx->options = opt;
    ctx->options.hca = nullptr; // Only needed during device selection.
    ctx->nic = nic;
    ctx->pd = pd;
    ctx->local_gid = gid;
    ctx->port_active_mtu = mtu_enum_to_bytes(pattr.active_mtu);
    if (opt.path_mtu && opt.path_mtu < ctx->port_active_mtu)
        ctx->port_active_mtu = opt.path_mtu;
    ctx->clock_rate_khz = prop.clockRate > 0 ? uint64_t(prop.clockRate) : 500000ULL;
    *out = ctx.release();
    return 0;
}

int close_context(IoContext** pctx) {
    if (!pctx || !*pctx)
        return 0;
    IoContext* c = *pctx;
    c->closing = true;
    const int isolation = isolate_context(c);
    if (c->process_exit_required)
        return kProcessExitRequired;
    if (cudaSetDevice(c->options.gpu) != cudaSuccess)
        return -EIO;
    if (cudaDeviceSynchronize() != cudaSuccess)
        return synchronization_failure(c);
    if (isolation)
        return isolation;
    for (auto& l : c->links) {
        if (release_link_resources(c, l.get()))
            return -EIO;
        if (l->owner) {
            clear_link(*l->owner);
            l->owner = nullptr;
        }
    }
    c->links.clear();
    for (auto& b : c->buffers) {
        if (b->mr && ibv_dereg_mr(b->mr))
            return -EIO;
        b->mr = nullptr;
    }
    c->buffers.clear();
    if (c->pd && ibv_dealloc_pd(c->pd))
        return -EIO;
    c->pd = nullptr;
    if (c->nic && ibv_close_device(c->nic))
        return -EIO;
    delete c;
    *pctx = nullptr;
    return 0;
}

int register_buffer(IoContext* c, void* gpu_address, size_t bytes, IoBuffer* out) {
    if (c && c->closing)
        return -ESHUTDOWN;
    if (!c || !out || !gpu_address || !bytes || out->context || out->resources)
        return -EINVAL;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(gpu_address);
    // The DMA-BUF export verified on BI-V150 requires 4 KiB aligned base and length.
    if ((addr & (kBlockBytes - 1)) || (bytes & (kBlockBytes - 1)) || bytes > UINTPTR_MAX - addr)
        return -EINVAL;
    if (cudaSetDevice(c->options.gpu) != cudaSuccess)
        return -EIO;
    cudaPointerAttributes attr{};
    if (cudaPointerGetAttributes(&attr, gpu_address) != cudaSuccess)
        return -EINVAL;
    if (attr.type != cudaMemoryTypeDevice || attr.device != c->options.gpu)
        return -EINVAL;
    // The requested range must stay within a single GPU allocation.
    CUdeviceptr base = 0;
    size_t len = 0;
    if (cuMemGetAddressRange(&base, &len, CUdeviceptr(addr)) != CUDA_SUCCESS)
        return -EINVAL;
    if (addr < base || addr + bytes > base + len)
        return -EINVAL;

    std::unique_ptr<detail::RegisteredBuffer> res;
    try {
        res = std::make_unique<detail::RegisteredBuffer>();
        c->buffers.reserve(c->buffers.size() + 1);
    } catch (const std::bad_alloc&) {
        return -ENOMEM;
    }
    int fd = -1;
    if (cuMemGetHandleForAddressRange(&fd, CUdeviceptr(addr), bytes, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD,
                                      0) != CUDA_SUCCESS ||
        fd < 0)
        return -EIO;
    ibv_mr* mr = ibv_reg_dmabuf_mr(c->pd, 0, bytes, addr, fd, IBV_ACCESS_LOCAL_WRITE);
    const int reg_errno = errno;
    close(fd);
    if (!mr)
        return reg_errno ? -reg_errno : -EIO;
    res->mr = mr;
    out->context = c;
    out->resources = res.get();
    out->view = {reinterpret_cast<uint8_t*>(addr), bytes, mr->lkey};
    c->buffers.push_back(std::move(res));
    return 0;
}

int unregister_buffer(IoBuffer* b) {
    if (!b)
        return -EINVAL;
    if (!b->context || !b->resources)
        return b->context || b->resources ? -EINVAL : 0;
    IoContext* c = b->context;
    if (c->closing)
        return -ESHUTDOWN;
    auto it = std::find_if(c->buffers.begin(), c->buffers.end(),
                           [b](const auto& p) { return p.get() == b->resources; });
    if (it == c->buffers.end())
        return -EINVAL;
    if (cudaSetDevice(c->options.gpu) != cudaSuccess)
        return -EIO;
    if (cudaDeviceSynchronize() != cudaSuccess)
        return synchronization_failure(c);
    if ((*it)->mr && ibv_dereg_mr((*it)->mr))
        return -EIO;
    c->buffers.erase(it);
    b->context = nullptr;
    b->resources = nullptr;
    b->view = {};
    return 0;
}

int prepare_link(IoContext* c, const LinkOptions& opt, IoLink* link, mflashkv_endpoint* local_peer) {
    if (c && c->closing)
        return -ESHUTDOWN;
    if (!c || !link || !local_peer || link->context || link->resources)
        return -EINVAL;
    const auto& e = opt.endpoint;
    if (e.abi != MFLASHKV_ABI || !mflashkv_valid_path_mtu(e.path_mtu) || !e.qpn || !e.qid ||
        e.qid > MFLASHKV_QPS || !e.nsid || !valid_queue_depth(e.depth) || e.buffer_slots != e.depth ||
        (e.lba_bytes != 512 && e.lba_bytes != 1024 && e.lba_bytes != 2048 && e.lba_bytes != 4096) ||
        e.buffer_kind != MFLASHKV_BUFFER_DRAM || !valid_region(e.sq, uint64_t(e.depth) * 64) ||
        !valid_region(e.cq, uint64_t(e.depth) * 16) ||
        !valid_region(e.data, uint64_t(e.depth) * kBlockBytes) || !valid_region(e.sqdb, 4) ||
        !valid_region(e.cqdb, 4) || e.sqdb.bytes != 4 || e.cqdb.bytes != 4)
        return -EINVAL;
    const uint64_t total_blocks = e.ns_blocks / (kBlockBytes / e.lba_bytes);
    if (opt.first_block >= total_blocks || opt.block_count > total_blocks - opt.first_block)
        return -EINVAL;
    for (uint32_t i = 0; i < e.depth; ++i) {
        if (!e.data_dma[i] || (e.data_dma[i] & 4095))
            return -EINVAL;
    }

    if (cudaSetDevice(c->options.gpu) != cudaSuccess)
        return -EIO;
    // Reserve rollback records before acquiring any GPU or verbs resources.
    std::unique_ptr<detail::LinkResources> res;
    try {
        res = std::make_unique<detail::LinkResources>();
        c->links.reserve(c->links.size() + 1);
        // SQ, CQ, their two doorbell records, and the UAR.
        res->mapped_bases.reserve(5);
        c->mapper.ranges.reserve(c->mapper.ranges.size() + 5);
    } catch (const std::bad_alloc&) {
        return -ENOMEM;
    }
    res->remote_ep = e;
    res->negotiated_mtu = std::min(c->port_active_mtu, e.path_mtu);
    auto fail = [&](int error) {
        if (release_link_resources(c, res.get())) {
            c->closing = true;
            c->links.push_back(std::move(res));
            return -EIO;
        }
        return error;
    };

    // Allocate 2 MiB DMA-BUF GPU buffer for LocalStorage (NVMe SQ staging, CQ snapshot, doorbells, scratch).
    int rc = alloc_dmabuf_gpu(c->pd, sizeof(LocalStorage), res->storage_buf);
    if (rc)
        return fail(rc);

    // Create CQ and RC QP with enough WQEBBs and CQEs for a full depth wave with 16-SGE reads/writes.
    const int cq_entries = std::max<int>(256, int(e.depth));
    res->cq = ibv_create_cq(c->nic, cq_entries, nullptr, nullptr, 0);
    if (!res->cq) {
        return fail(-ENOMEM);
    }

    ibv_qp_init_attr qinit{};
    qinit.send_cq = res->cq;
    qinit.recv_cq = res->cq;
    qinit.qp_type = IBV_QPT_RC;
    qinit.cap.max_send_wr = std::max<uint32_t>(128, e.depth);
    qinit.cap.max_recv_wr = 1;
    qinit.cap.max_send_sge = 16;
    qinit.cap.max_recv_sge = 1;
    // Give each GPU producer a dedicated mlx5 doorbell allocation.
    ibv_td_init_attr td_attr{};
    res->td = ibv_alloc_td(c->nic, &td_attr);
    if (!res->td)
        return fail(-ENOTSUP);
    ibv_parent_domain_init_attr parent{};
    parent.pd = c->pd;
    parent.td = res->td;
    res->parent = ibv_alloc_parent_domain(c->nic, &parent);
    if (!res->parent)
        return fail(-ENOTSUP);
    res->qp = ibv_create_qp(res->parent, &qinit);
    if (!res->qp) {
        return fail(errno ? -errno : -EIO);
    }

    ibv_qp_attr attr{};
    attr.qp_state = IBV_QPS_INIT;
    attr.port_num = uint8_t(c->options.port);
    attr.qp_access_flags = IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE;
    if (ibv_modify_qp(res->qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS)) {
        return fail(-EIO);
    }

    mlx5dv_qp dv_qp{};
    mlx5dv_cq dv_cq{};
    mlx5dv_obj obj{};
    obj.qp.in = res->qp;
    obj.qp.out = &dv_qp;
    obj.cq.in = res->cq;
    obj.cq.out = &dv_cq;
    if (mlx5dv_init_obj(&obj, MLX5DV_OBJ_QP | MLX5DV_OBJ_CQ) || dv_qp.sq.stride != 64 ||
        dv_cq.cqe_size != 64 || dv_qp.sq.wqe_cnt <= 5 || dv_qp.sq.wqe_cnt > 65535 || !dv_cq.cqe_cnt ||
        (dv_qp.sq.wqe_cnt & (dv_qp.sq.wqe_cnt - 1)) || (dv_cq.cqe_cnt & (dv_cq.cqe_cnt - 1))) {
        return fail(-ENOTSUP);
    }

    Mlx5DeviceQp h_nic{};
    h_nic.qpn = res->qp->qp_num;
    h_nic.sq_wqe_num = dv_qp.sq.wqe_cnt;
    h_nic.sq_wqe_mask = dv_qp.sq.wqe_cnt - 1;
    h_nic.cq_cqe_num = dv_cq.cqe_cnt;
    h_nic.cq_cqe_mask = dv_cq.cqe_cnt - 1;

    rc = c->mapper.map<uint32_t>(dv_qp.sq.buf, size_t(dv_qp.sq.wqe_cnt) * 64, false, &h_nic.sq_buf,
                                 res->mapped_bases);
    if (!rc)
        rc =
            c->mapper.map<uint32_t>(&dv_qp.dbrec[MLX5_SND_DBR], 4, false, &h_nic.sq_dbrec, res->mapped_bases);
    if (!rc)
        rc = c->mapper.map<uint8_t>(dv_cq.buf, size_t(dv_cq.cqe_cnt) * 64, false, &h_nic.cq_buf,
                                    res->mapped_bases);
    if (!rc)
        rc = c->mapper.map<uint32_t>(dv_cq.dbrec, 4, false, &h_nic.cq_dbrec, res->mapped_bases);
    if (!rc)
        rc = c->mapper.map<uint64_t>(dv_qp.bf.reg, 8, true, &h_nic.uar, res->mapped_bases);
    if (rc) {
        return fail(rc);
    }

    if (cudaMalloc(&res->device_nic, sizeof(Mlx5DeviceQp)) != cudaSuccess ||
        cudaMalloc(&res->device_link, sizeof(DeviceLink)) != cudaSuccess) {
        return fail(-ENOMEM);
    }
    if (cudaMemcpy(res->device_nic, &h_nic, sizeof(h_nic), cudaMemcpyHostToDevice) != cudaSuccess) {
        return fail(-EIO);
    }

    DeviceLink h_link{};
    h_link.link_id = c->next_link_id++;
    h_link.timeout_ns = c->options.timeout_ns;
    h_link.clock_rate_khz = c->clock_rate_khz;
    h_link.local.storage = reinterpret_cast<LocalStorage*>(res->storage_buf.aligned_ptr);
    h_link.local.lkey = res->storage_buf.mr->lkey;
    h_link.remote.nic = res->device_nic;
    h_link.remote.nvme = {
        opt.ssd_id,     e.nsid,          e.qid,
        e.lba_bytes,    e.ns_blocks,     e.depth,
        e.buffer_slots, opt.first_block, opt.block_count ? opt.block_count : total_blocks - opt.first_block};
    h_link.remote.memory.sq = e.sq;
    h_link.remote.memory.cq = e.cq;
    h_link.remote.memory.data = e.data;
    h_link.remote.memory.sqdb = e.sqdb;
    h_link.remote.memory.cqdb = e.cqdb;
    h_link.remote.memory.buffer_kind = e.buffer_kind;
    for (uint32_t i = 0; i < e.depth; ++i)
        h_link.remote.memory.data_dma[i] = e.data_dma[i];

    const auto copied = cudaMemcpy(res->device_link, &h_link, sizeof(h_link), cudaMemcpyHostToDevice);
    if (cudaStreamSynchronize(nullptr) != cudaSuccess) {
        res->lifecycle = LinkLifecycle::RecoveryRequired;
        c->links.push_back(std::move(res));
        return synchronization_failure(c);
    }
    if (copied != cudaSuccess)
        return fail(-EIO);

    res->lifecycle = LinkLifecycle::Prepared;

    res->owner = link;
    link->context = c;
    link->link_id = h_link.link_id;
    link->local = {h_link.local.storage, res->storage_buf.mr};
    link->remote.nvme = h_link.remote.nvme;
    link->remote.memory = h_link.remote.memory;
    link->remote.connection.local_qp = res->qp;
    link->remote.connection.local_cq = res->cq;
    link->remote.connection.self.qpn = res->qp->qp_num;
    std::memcpy(link->remote.connection.self.gid, c->local_gid.raw, 16);
    link->remote.connection.peer.qpn = e.qpn;
    std::memcpy(link->remote.connection.peer.gid, e.gid, 16);
    link->device = res->device_link;
    link->resources = res.get();

    std::memset(local_peer, 0, sizeof(*local_peer));
    local_peer->abi = MFLASHKV_ABI;
    local_peer->qpn = res->qp->qp_num;
    local_peer->qid = e.qid;
    local_peer->path_mtu = res->negotiated_mtu;
    std::memcpy(local_peer->gid, c->local_gid.raw, 16);

    c->links.push_back(std::move(res));
    return 0;
}

int activate_link(IoLink* link) {
    if (!link || !link->context || !link->resources)
        return -EINVAL;
    IoContext* c = link->context;
    auto* r = link->resources;
    if (c->closing)
        return -ESHUTDOWN;
    if (find_link(c, link) == c->links.end() || r->lifecycle != LinkLifecycle::Prepared)
        return -EINVAL;

    ibv_qp_attr attr{};
    // A failed transition may leave the QP in RTR. Only cleanup is safe then.
    r->lifecycle = LinkLifecycle::RecoveryRequired;
    attr.qp_state = IBV_QPS_RTR;
    attr.path_mtu = bytes_to_mtu_enum(r->negotiated_mtu);
    attr.dest_qp_num = r->remote_ep.qpn;
    attr.rq_psn = 0;
    attr.max_dest_rd_atomic = uint8_t(c->options.rd_atomic);
    attr.min_rnr_timer = 12;
    attr.ah_attr.is_global = 1;
    attr.ah_attr.port_num = uint8_t(c->options.port);
    attr.ah_attr.grh.sgid_index = uint8_t(c->options.gid_index);
    attr.ah_attr.grh.hop_limit = 64;
    attr.ah_attr.grh.traffic_class = uint8_t(c->options.traffic_class);
    std::memcpy(attr.ah_attr.grh.dgid.raw, r->remote_ep.gid, 16);
    if (ibv_modify_qp(r->qp, &attr,
                      IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                          IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER))
        return -EIO;

    std::memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTS;
    attr.sq_psn = 0;
    attr.timeout = 14;
    attr.retry_cnt = 3;
    attr.rnr_retry = 3;
    attr.max_rd_atomic = uint8_t(c->options.rd_atomic);
    if (ibv_modify_qp(r->qp, &attr,
                      IBV_QP_STATE | IBV_QP_SQ_PSN | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                          IBV_QP_MAX_QP_RD_ATOMIC))
        return -EIO;

    r->lifecycle = LinkLifecycle::Ready;
    return 0;
}

int query_link_state(const IoLink* link, LinkLifecycle* out) {
    if (!link || !out)
        return -EINVAL;
    *out = link->context && link->context->closing ? LinkLifecycle::RecoveryRequired
           : link->resources                       ? link->resources->lifecycle
                                                   : LinkLifecycle::Empty;
    return 0;
}

int close_link(IoLink* link) {
    if (!link)
        return -EINVAL;
    if (!link->context || !link->resources)
        return link->context || link->resources ? -EINVAL : 0;
    IoContext* c = link->context;
    if (c->closing)
        return -ESHUTDOWN;
    auto it = find_link(c, link);
    if (it == c->links.end())
        return -EINVAL;
    if (cudaSetDevice(c->options.gpu) != cudaSuccess)
        return -EIO;
    (*it)->lifecycle = LinkLifecycle::Closing;
    if (isolate_qp((*it)->qp))
        return -EIO;
    if (cudaDeviceSynchronize() != cudaSuccess)
        return synchronization_failure(c);
    int rc = release_link_resources(c, it->get());
    if (rc)
        return rc;
    c->links.erase(it);
    clear_link(*link);
    return rc;
}

} // namespace mflashkv::iluvatar

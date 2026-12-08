#include "queue.hpp"
#include <infiniband/mlx5dv.h>
#include <musa.h>
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <cstdio>
#include <new>
#include <unistd.h>

namespace mflashkv::musa {
using namespace detail;
struct Mapping {
    void* base{};
    void* device{};
    size_t bytes{};
    unsigned refs{};
    bool mmio{};
    Mapping* next{};
};
struct IoContext {
    ContextOptions options{};
    ibv_context* nic{};
    ibv_pd* pd{};
    IoLink* links{};
    IoBuffer* buffers{};
    Mapping* maps{};
    bool closing{};
};
struct IoLink {
    IoContext* ctx{};
    IoLink* next{};
    ibv_qp* qp{};
    ibv_cq* cq{};
    ibv_td* td{};
    ibv_pd* parent{};
    Mapping* mappings[5]{};
    unsigned nmaps{};
    ibv_mr* mr{};
    Storage* local{};
    DeviceLink* device{};
    bool prepared{}, active{}, isolated{}, connected{};
    uint32_t peer_qpn{};
    ibv_gid peer_gid{};
};
struct IoBuffer {
    IoContext* ctx{};
    IoBuffer* next{};
    ibv_mr* mr{};
};
namespace {
void require(bool ok, int error = EIO) {
    if (!ok)
        throw error;
}
ibv_mr* reg(IoContext* c, void* ptr, size_t bytes) {
    if (auto* mr = ibv_reg_mr(c->pd, ptr, bytes, IBV_ACCESS_LOCAL_WRITE))
        return mr;
    int fd = -1;
    uintptr_t va = reinterpret_cast<uintptr_t>(ptr);
    if (muMemGetHandleForAddressRange(&fd, va, bytes, MU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0) != MUSA_SUCCESS)
        return nullptr;
    auto* mr = ibv_reg_dmabuf_mr(c->pd, 0, bytes, va, fd, IBV_ACCESS_LOCAL_WRITE);
    close(fd);
    return mr;
}
void* map(IoLink* l, void* host, size_t bytes, bool io = false) {
    require(host && bytes && l->nmaps < 5, ENOTSUP);
    uintptr_t addr = reinterpret_cast<uintptr_t>(host), ps = sysconf(_SC_PAGESIZE);
    auto* base = reinterpret_cast<void*>(addr & ~(ps - 1));
    size_t off = addr & (ps - 1), len = (off + bytes + ps - 1) & ~(ps - 1);
    auto*& maps = l->ctx->maps;
    Mapping* m = maps;
    while (m && (m->base != base || m->bytes != len || m->mmio != io))
        m = m->next;
    if (!m) {
        m = new Mapping{base, nullptr, len, 0, io, maps};
        auto rc = musaHostRegister(base, len, musaHostRegisterMapped | (io ? musaHostRegisterIoMemory : 0));
        if (rc != musaSuccess) {
            std::fprintf(stderr, "mflashkv: %s mapping (%zu bytes): %s\n", io ? "UAR" : "queue", len,
                         musaGetErrorString(rc));
            delete m;
            throw int(ENOTSUP);
        }
        maps = m;
    }
    ++m->refs;
    l->mappings[l->nmaps++] = m;
    require(musaHostGetDevicePointer(&m->device, base, 0) == musaSuccess, ENOTSUP);
    return static_cast<char*>(m->device) + off;
}
template <class T> void unlink(T*& first, T* item) {
    T** p = &first;
    while (*p != item)
        p = &(*p)->next;
    *p = item->next;
}
bool region(mflashkv_region r, size_t bytes) {
    return r.addr && r.rkey && r.bytes >= bytes && r.addr <= UINT64_MAX - r.bytes;
}
int import(const LinkOptions& o, DeviceLink& d) {
    const auto& e = o.endpoint;
    if (e.buffer_kind != MFLASHKV_BUFFER_DRAM || e.depth != depth)
        return -ENOTSUP;
    if (e.abi != MFLASHKV_ABI || !mflashkv_valid_path_mtu(e.path_mtu) || !e.qpn || !e.nsid || !e.qid ||
        e.qid > MFLASHKV_QPS || e.buffer_slots != depth || !o.max_polls || e.lba_bytes < 512 ||
        e.lba_bytes > 4096 || (e.lba_bytes & (e.lba_bytes - 1)) || !region(e.sq, depth * 64) ||
        !region(e.cq, depth * 16) || !region(e.data, depth * kBlockBytes) || !region(e.sqdb, 4) ||
        !region(e.cqdb, 4) || e.sqdb.bytes != 4 || e.cqdb.bytes != 4)
        return -EINVAL;
    d.lbas = kBlockBytes / e.lba_bytes;
    uint64_t blocks = e.ns_blocks / d.lbas;
    if (o.first_block >= blocks || o.block_count > blocks - o.first_block)
        return -EINVAL;
    for (unsigned i = 0; i < depth; ++i) {
        if (!e.data_dma[i] || (e.data_dma[i] & 4095))
            return -EINVAL;
        d.dma[i] = e.data_dma[i];
    }
    d.first = o.first_block;
    d.blocks = o.block_count ? o.block_count : blocks - o.first_block;
    d.sq = e.sq;
    d.cq = e.cq;
    d.data = e.data;
    d.sqdb = e.sqdb;
    d.cqdb = e.cqdb;
    d.qid = e.qid;
    d.nsid = e.nsid;
    d.max_polls = o.max_polls;
    d.phase = 1;
    return 0;
}
int isolate(IoLink* l) {
    l->active = false;
    l->prepared = false;
    if (l->connected && !l->isolated) {
        ibv_qp_attr a{};
        a.qp_state = IBV_QPS_ERR;
        if (ibv_modify_qp(l->qp, &a, IBV_QP_STATE))
            return -EIO;
        l->isolated = true;
    }
    return 0;
}
} // namespace
int create_context(const ContextOptions& o, IoContext** out) {
    if (!out || *out || !o.hca || o.gid_index < 0 || o.gid_index > 255 || !o.port || o.port > 255 ||
        !o.rd_atomic || o.rd_atomic > 16)
        return -EINVAL;
    if (musaSetDevice(o.gpu) != musaSuccess)
        return -ENODEV;
    musaDeviceProp gpu{};
    if (musaGetDeviceProperties(&gpu, o.gpu) != musaSuccess)
        return -EIO;
    if (gpu.major != 3 || gpu.minor != 1)
        return -ENOTSUP;
    auto* c = new (std::nothrow) IoContext{};
    if (!c)
        return -ENOMEM;
    c->options = o;
    c->options.hca = nullptr;
    *out = c; // owns partial setup too
    auto** list = ibv_get_device_list(nullptr);
    if (!list)
        return -ENODEV;
    for (int i = 0; list[i]; ++i)
        if (!strcmp(o.hca, ibv_get_device_name(list[i])) && mlx5dv_is_supported(list[i]))
            c->nic = ibv_open_device(list[i]);
    ibv_free_device_list(list);
    if (!c->nic)
        return -ENODEV;
    c->pd = ibv_alloc_pd(c->nic);
    return c->pd ? 0 : -EIO;
}
int register_buffer(IoContext* c, void* ptr, size_t bytes, IoBuffer** out) {
    if (!c || !c->pd || c->closing || !out || *out || !ptr || bytes < kBlockBytes)
        return -EINVAL;
    if (musaSetDevice(c->options.gpu) != musaSuccess)
        return -EIO;
    musaPointerAttributes a{};
    MUdeviceptr base{};
    size_t len{};
    uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    if (musaPointerGetAttributes(&a, ptr) != musaSuccess || a.type != musaMemoryTypeDevice ||
        a.device != c->options.gpu || muMemGetAddressRange(&base, &len, addr) != MUSA_SUCCESS ||
        addr < base || addr - base > len || bytes > len - (addr - base))
        return -EINVAL;
    auto* b = new (std::nothrow) IoBuffer{c, c->buffers, nullptr};
    if (!b)
        return -ENOMEM;
    if (!(b->mr = reg(c, ptr, bytes))) {
        delete b;
        return -ENOTSUP;
    }
    *out = c->buffers = b;
    return 0;
}
uint32_t local_key(const IoBuffer* b) {
    return b ? b->mr->lkey : 0;
}
int unregister_buffer(IoBuffer** holder) {
    if (!holder || !*holder)
        return 0;
    auto* b = *holder;
    if (ibv_dereg_mr(b->mr))
        return -EIO;
    unlink(b->ctx->buffers, b);
    delete b;
    *holder = nullptr;
    return 0;
}
int prepare_link(IoContext* c, const LinkOptions& o, IoLink** out, mflashkv_endpoint* peer) {
    if (!c || !c->pd || c->closing || !out || *out || !peer)
        return -EINVAL;
    DeviceLink d{};
    if (int rc = import(o, d))
        return rc;
    for (auto* p = c->links; p; p = p->next)
        if (p->peer_qpn == o.endpoint.qpn && !memcmp(p->peer_gid.raw, o.endpoint.gid, 16))
            return -EBUSY;
    if (musaSetDevice(c->options.gpu) != musaSuccess)
        return -EIO;
    auto* l = new (std::nothrow) IoLink{};
    if (!l)
        return -ENOMEM;
    l->ctx = c;
    l->next = c->links;
    c->links = l;
    *out = l;
    l->peer_qpn = o.endpoint.qpn;
    memcpy(l->peer_gid.raw, o.endpoint.gid, 16);
    try {
        const auto& opt = c->options;
        ibv_port_attr port{};
        ibv_gid gid{};
        require(!ibv_query_port(c->nic, opt.port, &port) && port.state == IBV_PORT_ACTIVE &&
                port.link_layer == IBV_LINK_LAYER_ETHERNET &&
                !ibv_query_gid(c->nic, opt.port, opt.gid_index, &gid));
        l->cq = ibv_create_cq(c->nic, 512, nullptr, nullptr, 0);
        require(l->cq);
        ibv_qp_init_attr init{};
        init.qp_type = IBV_QPT_RC;
        init.send_cq = init.recv_cq = l->cq;
        init.cap = {512, 1, 1, 1, 0};
        ibv_td_init_attr t{};
        l->td = ibv_alloc_td(c->nic, &t);
        require(l->td, ENOTSUP);
        ibv_parent_domain_init_attr p{};
        p.pd = c->pd;
        p.td = l->td;
        l->parent = ibv_alloc_parent_domain(c->nic, &p);
        require(l->parent, ENOTSUP);
        l->qp = ibv_create_qp(l->parent, &init);
        require(l->qp);
        mlx5dv_qp sq{};
        mlx5dv_cq cq{};
        mlx5dv_obj obj{};
        obj.qp.in = l->qp;
        obj.qp.out = &sq;
        obj.cq.in = l->cq;
        obj.cq.out = &cq;
        require(!mlx5dv_init_obj(&obj, MLX5DV_OBJ_QP | MLX5DV_OBJ_CQ), ENOTSUP);
        require(sq.sq.stride == 64 && cq.cqe_size == 64 && sq.sq.wqe_cnt > 5 && sq.sq.wqe_cnt <= 65535 &&
                    !(sq.sq.wqe_cnt & (sq.sq.wqe_cnt - 1)) && cq.cqe_cnt >= depth + 5 &&
                    !(cq.cqe_cnt & (cq.cqe_cnt - 1)),
                ENOTSUP);
        d.nic.sq = static_cast<uint32_t*>(map(l, sq.sq.buf, 64 * sq.sq.wqe_cnt));
        d.nic.cq = static_cast<uint8_t*>(map(l, cq.buf, 64 * cq.cqe_cnt));
        d.nic.send_db = static_cast<uint32_t*>(map(l, sq.dbrec + 1, 4));
        d.nic.cq_db = static_cast<uint32_t*>(map(l, cq.dbrec, 4));
        d.nic.uar = static_cast<uint64_t*>(map(l, sq.bf.reg, sq.bf.size ? sq.bf.size * 2 : 8, true));
        d.nic.bf_stride = sq.bf.size / 8;
        d.nic.sq_size = sq.sq.wqe_cnt;
        d.nic.cq_size = cq.cqe_cnt;
        d.nic.qpn = l->qp->qp_num;
        require(musaMalloc(reinterpret_cast<void**>(&l->local), sizeof(Storage)) == musaSuccess, ENOMEM);
        require(musaMemset(l->local, 0, sizeof(Storage)) == musaSuccess);
        l->mr = reg(c, l->local, sizeof(Storage));
        require(l->mr, ENOTSUP);
        d.local = l->local;
        d.key = l->mr->lkey;
        require(musaMalloc(reinterpret_cast<void**>(&l->device), sizeof(d)) == musaSuccess, ENOMEM);
        require(musaMemcpy(l->device, &d, sizeof(d), musaMemcpyHostToDevice) == musaSuccess);
        ibv_qp_attr a{};
        a.qp_state = IBV_QPS_INIT;
        a.port_num = opt.port;
        a.qp_access_flags = IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE;
        require(
            !ibv_modify_qp(l->qp, &a, IBV_QP_STATE | IBV_QP_PORT | IBV_QP_PKEY_INDEX | IBV_QP_ACCESS_FLAGS));
        a.qp_state = IBV_QPS_RTR;
        a.dest_qp_num = l->peer_qpn;
        unsigned mtu = std::min(o.endpoint.path_mtu, 128u << port.active_mtu);
        a.path_mtu = ibv_mtu(__builtin_ctz(mtu) - 7);
        a.max_dest_rd_atomic = opt.rd_atomic;
        a.min_rnr_timer = 12;
        a.ah_attr.is_global = 1;
        a.ah_attr.port_num = opt.port;
        a.ah_attr.grh.hop_limit = 64;
        a.ah_attr.grh.sgid_index = opt.gid_index;
        a.ah_attr.grh.dgid = l->peer_gid;
        require(!ibv_modify_qp(l->qp, &a,
                               IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                                   IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER));
        l->connected = true;
        a.qp_state = IBV_QPS_RTS;
        a.timeout = 14;
        a.retry_cnt = 3;
        a.rnr_retry = 3;
        a.max_rd_atomic = opt.rd_atomic;
        require(!ibv_modify_qp(l->qp, &a,
                               IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                                   IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC));
        *peer = {};
        peer->abi = MFLASHKV_ABI;
        peer->path_mtu = mtu;
        peer->qid = d.qid;
        peer->qpn = d.nic.qpn;
        memcpy(peer->gid, gid.raw, 16);
        l->prepared = true;
        return 0;
    } catch (int e) {
        return -e;
    } catch (const std::bad_alloc&) {
        return -ENOMEM;
    }
}
int activate_link(IoLink* l) {
    if (!l || !l->prepared || l->active || l->ctx->closing)
        return -EINVAL;
    l->active = true;
    return 0;
}
IoLinkDevice* device_handle(const IoLink* l) {
    return l && l->active ? l->device : nullptr;
}
int check_link(const IoLink* l) {
    uint32_t fault = 1;
    return l && l->active && musaSetDevice(l->ctx->options.gpu) == musaSuccess &&
                   musaMemcpy(&fault, &l->device->fault, sizeof(fault), musaMemcpyDeviceToHost) ==
                       musaSuccess &&
                   !fault
               ? 0
               : -EIO;
}
int close_link(IoLink** holder) {
    if (!holder || !*holder)
        return 0;
    auto* l = *holder;
    if (int rc = isolate(l))
        return rc;
    if (musaSetDevice(l->ctx->options.gpu) != musaSuccess || musaDeviceSynchronize() != musaSuccess)
        return -EOWNERDEAD;
    while (l->nmaps) {
        auto* m = l->mappings[l->nmaps - 1];
        if (m->refs == 1) {
            if (musaHostUnregister(m->base) != musaSuccess)
                return -EIO;
            unlink(l->ctx->maps, m);
            delete m;
        } else
            --m->refs;
        --l->nmaps;
    }
    if (l->qp && ibv_destroy_qp(l->qp))
        return -EIO;
    l->qp = nullptr;
    if (l->parent && ibv_dealloc_pd(l->parent))
        return -EIO;
    l->parent = nullptr;
    if (l->td && ibv_dealloc_td(l->td))
        return -EIO;
    l->td = nullptr;
    if (l->cq && ibv_destroy_cq(l->cq))
        return -EIO;
    l->cq = nullptr;
    if (l->mr && ibv_dereg_mr(l->mr))
        return -EIO;
    l->mr = nullptr;
    if (l->device && musaFree(l->device) != musaSuccess)
        return -EIO;
    l->device = nullptr;
    if (l->local && musaFree(l->local) != musaSuccess)
        return -EIO;
    unlink(l->ctx->links, l);
    delete l;
    *holder = nullptr;
    return 0;
}
int close_context(IoContext** holder) {
    if (!holder || !*holder)
        return 0;
    auto* c = *holder;
    c->closing = true;
    int rc = 0;
    for (auto* l = c->links; l; l = l->next)
        if (isolate(l))
            rc = -EIO;
    if (rc)
        return rc;
    while (auto* l = c->links)
        if ((rc = close_link(&l)))
            return rc;
    while (auto* b = c->buffers)
        if ((rc = unregister_buffer(&b)))
            return rc;
    if (c->pd && ibv_dealloc_pd(c->pd))
        return -EIO;
    c->pd = nullptr;
    if (c->nic && ibv_close_device(c->nic))
        return -EIO;
    delete c;
    *holder = nullptr;
    return 0;
}
} // namespace mflashkv::musa

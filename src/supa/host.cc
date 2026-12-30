#include "rdma_queue.hpp"
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <doca_gpunetio_host.h>
#include <infiniband/verbs.h>
#include <new>
#include <supa_driver.h>
#include <unistd.h>

namespace mflashkv {
#if DOCA_GPUNETIO_VERSION_MAJOR < 5
using doca_gpu_t = doca_gpu;
using doca_verbs_ah_attr_t = doca_verbs_ah_attr;
using doca_verbs_qp_attr_t = doca_verbs_qp_attr;
#endif

enum class MemoryBackend : uint8_t { Dmabuf, Peermem };

struct IoContext {
    ContextOptions options{};
    MemoryBackend backend = MemoryBackend::Dmabuf;
    ibv_context* nic = nullptr;
    ibv_pd* pd = nullptr;
#if DOCA_GPUNETIO_VERSION_MAJOR >= 5
    doca_dev_t* net_dev = nullptr;
#endif
    doca_gpu_t* gpu = nullptr;
    ibv_gid gid{};
    uint32_t mtu = 0;
    uint64_t next_link_id = 1;
    detail::LinkResources* links = nullptr;
    detail::BufferResources* buffers = nullptr;
    bool closing = false, poisoned = false;
};
namespace detail {
struct LinkResources {
    LinkResources* next = nullptr;
    IoContext* context = nullptr;
#if DOCA_GPUNETIO_VERSION_MAJOR >= 5
    doca_gpu_verbs_qp_list_hl* qp_list = nullptr;
#endif
    doca_gpu_verbs_qp_hl* qp = nullptr;
    LocalStorage* storage = nullptr;
    ibv_mr* mr = nullptr;
    GpuLink* descriptor = nullptr;
    LinkLifecycle lifecycle = LinkLifecycle::Prepared;
    bool isolated = false;
};
struct BufferResources {
    BufferResources* next = nullptr;
    ibv_mr* mr = nullptr;
};
} // namespace detail

namespace {
using detail::LinkResources;
using detail::BufferResources;

template <class T> T** find_resource(T*& head, T* resource) {
    auto** slot = &head;
    while (*slot && *slot != resource)
        slot = &(*slot)->next;
    return slot;
}

bool valid_nic_queue(const doca_gpu_dev_verbs_qp* qp) {
    if (!qp || qp->nic_handler != DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_DB || !qp->sq_db || !qp->sq_dbrec ||
        !qp->sq_wqe_daddr || !qp->sq_wqe_num || (qp->sq_wqe_num & (qp->sq_wqe_num - 1)))
        return false;
    const auto& cq = qp->cq_sq;
    return cq.dbrec && cq.cqe_daddr && cq.cqe_size == DOCA_GPUNETIO_VERBS_CQE_SIZE && cq.cqe_num &&
           !(cq.cqe_num & (cq.cqe_num - 1)) && !cq.cqe_rsvd;
}

constexpr uint16_t kNicRing = 256;
constexpr const char* kBackendEnv = "MFLASHKV_SUPA_MEM_BACKEND";

// Explicit selection only: there is no silent fallback between the two
// registration backends, so an unknown value is rejected at context creation.
int parse_backend(MemoryBackend& out) {
    const char* value = std::getenv(kBackendEnv);
    if (!value || !*value || !std::strcmp(value, "dmabuf")) {
        out = MemoryBackend::Dmabuf;
        return 0;
    }
    if (!std::strcmp(value, "peermem")) {
        out = MemoryBackend::Peermem;
        return 0;
    }
    std::fprintf(stderr, "mflashkv SUPA: invalid %s=%s (expected dmabuf or peermem)\n", kBackendEnv, value);
    return -EINVAL;
}

void require(bool ok, int error = EIO) {
    if (!ok)
        throw -error;
}
void checked(doca_error_t status, const char* operation) {
    if (status == DOCA_SUCCESS)
        return;
    std::fprintf(stderr, "mflashkv SUPA: %s failed (%d)\n", operation, int(status));
    throw(status == DOCA_ERROR_NOT_SUPPORTED ? -ENOTSUP : -EIO);
}
#define DEVICE_CHECK(call) checked((call), #call)

struct QpAttributes {
    doca_verbs_qp_attr_t* value = nullptr;
    ~QpAttributes() {
        if (value)
            (void)doca_verbs_qp_attr_destroy(value);
    }
};
struct AhAttributes {
    doca_verbs_ah_attr_t* value = nullptr;
    ~AhAttributes() {
        if (value)
            (void)doca_verbs_ah_attr_destroy(value);
    }
};

void connect(LinkResources& link, const mflashkv_endpoint& peer, uint32_t mtu) {
    auto& c = *link.context;
    auto* qp = link.qp->qp;
    QpAttributes attrs;
    AhAttributes address;
    DEVICE_CHECK(doca_verbs_qp_attr_create(&attrs.value));
#if DOCA_GPUNETIO_VERSION_MAJOR >= 5
    DEVICE_CHECK(doca_verbs_ah_attr_create(c.net_dev, &address.value));
#else
    DEVICE_CHECK(doca_verbs_ah_attr_create(c.nic, &address.value));
#endif
    auto* a = attrs.value;
    auto* ah = address.value;
    constexpr uint8_t mapped[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff};
    doca_verbs_gid gid{};
    std::memcpy(gid.raw, peer.gid, sizeof(gid.raw));
    DEVICE_CHECK(doca_verbs_ah_attr_set_addr_type(ah, std::memcmp(gid.raw, mapped, sizeof(mapped)) == 0
                                                          ? DOCA_VERBS_ADDR_TYPE_IPv4
                                                          : DOCA_VERBS_ADDR_TYPE_IPv6));
    DEVICE_CHECK(doca_verbs_ah_attr_set_gid(ah, gid));
    DEVICE_CHECK(doca_verbs_ah_attr_set_sgid_index(ah, c.options.backend.gid_index));
    DEVICE_CHECK(doca_verbs_ah_attr_set_hop_limit(ah, 64));
    DEVICE_CHECK(doca_verbs_ah_attr_set_traffic_class(ah, c.options.traffic_class));
    DEVICE_CHECK(doca_verbs_qp_attr_set_next_state(a, DOCA_VERBS_QP_STATE_INIT));
    DEVICE_CHECK(doca_verbs_qp_attr_set_port_num(a, c.options.backend.port));
    DEVICE_CHECK(doca_verbs_qp_attr_set_pkey_index(a, 0));
    // RC INIT requires both attributes even though this initiator exposes no rkeys.
    DEVICE_CHECK(doca_verbs_qp_attr_set_allow_remote_read(a, 0));
    DEVICE_CHECK(doca_verbs_qp_attr_set_allow_remote_write(a, 0));
    DEVICE_CHECK(doca_verbs_qp_modify(
        qp, a,
        DOCA_VERBS_QP_ATTR_NEXT_STATE | DOCA_VERBS_QP_ATTR_PORT_NUM | DOCA_VERBS_QP_ATTR_PKEY_INDEX |
            DOCA_VERBS_QP_ATTR_ALLOW_REMOTE_READ | DOCA_VERBS_QP_ATTR_ALLOW_REMOTE_WRITE));

    unsigned mtu_exponent = 0;
    for (auto bytes = mtu; bytes > 256; bytes >>= 1)
        ++mtu_exponent;
    DEVICE_CHECK(doca_verbs_qp_attr_set_path_mtu(a, static_cast<doca_verbs_mtu_size>(mtu_exponent)));
    DEVICE_CHECK(doca_verbs_qp_attr_set_dest_qp_num(a, peer.qpn));
    DEVICE_CHECK(doca_verbs_qp_attr_set_rq_psn(a, 0));
    DEVICE_CHECK(doca_verbs_qp_attr_set_max_dest_rd_atomic(a, c.options.rd_atomic));
    DEVICE_CHECK(doca_verbs_qp_attr_set_min_rnr_timer(a, 12));
    DEVICE_CHECK(doca_verbs_qp_attr_set_ah_attr(a, ah));
    DEVICE_CHECK(doca_verbs_qp_attr_set_next_state(a, DOCA_VERBS_QP_STATE_RTR));
    DEVICE_CHECK(doca_verbs_qp_modify(qp, a,
                                      DOCA_VERBS_QP_ATTR_NEXT_STATE | DOCA_VERBS_QP_ATTR_PATH_MTU |
                                          DOCA_VERBS_QP_ATTR_DEST_QP_NUM | DOCA_VERBS_QP_ATTR_RQ_PSN |
                                          DOCA_VERBS_QP_ATTR_MAX_DEST_RD_ATOMIC |
                                          DOCA_VERBS_QP_ATTR_MIN_RNR_TIMER | DOCA_VERBS_QP_ATTR_AH_ATTR));

    DEVICE_CHECK(doca_verbs_qp_attr_set_sq_psn(a, 0));
    DEVICE_CHECK(doca_verbs_qp_attr_set_ack_timeout(a, 14));
    DEVICE_CHECK(doca_verbs_qp_attr_set_retry_cnt(a, 3));
    DEVICE_CHECK(doca_verbs_qp_attr_set_rnr_retry(a, 3));
    DEVICE_CHECK(doca_verbs_qp_attr_set_max_rd_atomic(a, c.options.rd_atomic));
    DEVICE_CHECK(doca_verbs_qp_attr_set_next_state(a, DOCA_VERBS_QP_STATE_RTS));
    DEVICE_CHECK(doca_verbs_qp_modify(qp, a,
                                      DOCA_VERBS_QP_ATTR_NEXT_STATE | DOCA_VERBS_QP_ATTR_SQ_PSN |
                                          DOCA_VERBS_QP_ATTR_ACK_TIMEOUT | DOCA_VERBS_QP_ATTR_RETRY_CNT |
                                          DOCA_VERBS_QP_ATTR_RNR_RETRY |
                                          DOCA_VERBS_QP_ATTR_MAX_QP_RD_ATOMIC));
}

bool nonzero_gid(const uint8_t* gid) {
    return std::any_of(gid, gid + 16, [](uint8_t b) { return b != 0; });
}
bool valid_region(const mflashkv_region& r, uint64_t bytes) {
    return r.addr && r.rkey && r.bytes >= bytes && r.bytes <= UINT64_MAX - r.addr;
}
int import_endpoint(const LinkOptions& opt, detail::GpuLink& q) {
    const auto& e = opt.endpoint;
    if (e.abi != MFLASHKV_ABI || !mflashkv_valid_path_mtu(e.path_mtu) || !e.qpn || e.qpn > 0xffffff ||
        !nonzero_gid(e.gid) || !e.qid || e.qid > MFLASHKV_QPS || !e.nsid || !detail::valid_queue_depth(e.depth) ||
        e.buffer_slots != e.depth || e.buffer_kind > MFLASHKV_BUFFER_HBM ||
        (e.lba_bytes != 512 && e.lba_bytes != 1024 && e.lba_bytes != 2048 && e.lba_bytes != 4096) ||
        !valid_region(e.sq, uint64_t(e.depth) * sizeof(nvme::Command)) ||
        !valid_region(e.cq, uint64_t(e.depth) * sizeof(nvme::Completion)) ||
        !valid_region(e.data, uint64_t(e.depth) * kBlockBytes) || !valid_region(e.sqdb, 4) ||
        !valid_region(e.cqdb, 4) || e.sqdb.bytes != 4 || e.cqdb.bytes != 4)
        return -EINVAL;
    const uint64_t total = e.ns_blocks / (kBlockBytes / e.lba_bytes);
    if (opt.first_block >= total || opt.block_count > total - opt.first_block)
        return -EINVAL;
    q.nvme = {opt.ssd_id,     e.nsid,          e.qid,
              e.lba_bytes,    e.ns_blocks,     e.depth,
              e.buffer_slots, opt.first_block, opt.block_count ? opt.block_count : total - opt.first_block};
    q.memory.sq = e.sq;
    q.memory.cq = e.cq;
    q.memory.data = e.data;
    q.memory.sqdb = e.sqdb;
    q.memory.cqdb = e.cqdb;
    q.memory.buffer_kind = e.buffer_kind;
    for (uint32_t i = 0; i < e.depth; ++i) {
        if (!e.data_dma[i] || e.data_dma[i] % kBlockBytes)
            return -EINVAL;
        q.memory.data_dma[i] = e.data_dma[i];
    }
    return 0;
}

// Both backends register the requested GPU range directly. For DMA-BUF,
// align the export to host pages and preserve the IOVA page offset in the fd.
int pin(IoContext& c, void* address, size_t bytes, ibv_mr*& mr) {
    auto va = reinterpret_cast<uintptr_t>(address);
    if (!va || !bytes || bytes > UINTPTR_MAX - va)
        return -EINVAL;
    if (supaSetDevice(c.options.gpu) != supaSuccess)
        return -EIO;
    SUdeviceptr base{};
    size_t extent = 0;
    supaPointerAttributes attributes{};
    if (supaPointerGetAttributes(&attributes, address) != supaSuccess || attributes.device != c.options.gpu ||
        attributes.type != supaMemoryTypeDevice ||
        suMemGetAddressRange(&base, &extent, SUdeviceptr(va)) != SUPA_SUCCESS || va < base ||
        va - base >= extent || bytes > extent - (va - base))
        return -EINVAL;
    if (c.backend == MemoryBackend::Peermem) {
        errno = 0;
        mr = ibv_reg_mr(c.pd, reinterpret_cast<void*>(va), bytes, IBV_ACCESS_LOCAL_WRITE);
        return mr ? 0 : (errno ? -errno : -EIO);
    }
    const long page = sysconf(_SC_PAGESIZE);
    if (page <= 0 || (page & (page - 1)) || va + bytes > UINTPTR_MAX - uintptr_t(page - 1))
        return -ENOTSUP;
    const auto span = uintptr_t(page);
    const uintptr_t window = base & ~(span - 1);
    const uintptr_t end = (va + bytes + span - 1) & ~(span - 1);
    if (end <= window)
        return -ENOTSUP;
    int fd = -1;
#if DOCA_GPUNETIO_VERSION_MAJOR >= 5
    const auto export_fd = doca_gpu_get_dmabuf_fd;
#else
    const auto export_fd = doca_gpu_dmabuf_fd;
#endif
    const auto exported = export_fd(c.gpu, reinterpret_cast<void*>(window), size_t(end - window), &fd);
    if (exported != DOCA_SUCCESS || fd < 0) {
        if (fd >= 0)
            (void)close(fd);
        return -ENOTSUP;
    }
    mr = ibv_reg_dmabuf_mr(c.pd, va - window, bytes, va, fd, IBV_ACCESS_LOCAL_WRITE);
    const int rc = mr ? 0 : (errno ? -errno : -EIO);
    (void)close(fd);
    return rc;
}
} // namespace

int create_context(const ContextOptions& opt, IoContext** out) {
    const auto& backend_options = opt.backend;
    if (!out || *out || !opt.hca || !*opt.hca || opt.gpu < 0 || backend_options.gid_index < 0 ||
        backend_options.gid_index > 255 || !backend_options.port || backend_options.port > 255 ||
        !backend_options.poll_budget || !opt.rd_atomic || opt.rd_atomic > 16 ||
        (opt.rd_atomic & (opt.rd_atomic - 1)) || opt.traffic_class > 255 ||
        (opt.backend.path_mtu && !mflashkv_valid_path_mtu(opt.backend.path_mtu)))
        return -EINVAL;
    MemoryBackend backend{};
    if (const int rc = parse_backend(backend))
        return rc;
    auto* c = new (std::nothrow) IoContext;
    if (!c)
        return -ENOMEM;
    *out = c;
    c->options = opt;
    c->options.hca = nullptr;
    c->backend = backend;
    try {
        // Resolve the visible GPU ordinal to the PCI bus ID used by GPUNetIO-SUPA.
        char bus_id[16] = {};
        require(supaSetDevice(opt.gpu) == supaSuccess, EINVAL);
        require(supaDeviceGetPCIBusId(bus_id, int(sizeof(bus_id)), opt.gpu) == supaSuccess && bus_id[0],
                EINVAL);
        int count = 0;
        auto** devices = ibv_get_device_list(&count);
        require(devices, ENODEV);
        for (int i = 0; i < count; ++i)
            if (!std::strcmp(ibv_get_device_name(devices[i]), opt.hca)) {
                c->nic = ibv_open_device(devices[i]);
                break;
            }
        ibv_free_device_list(devices);
        require(c->nic, ENODEV);
        ibv_port_attr port{};
        require(!ibv_query_port(c->nic, opt.backend.port, &port));
        require(port.link_layer == IBV_LINK_LAYER_ETHERNET && port.active_mtu >= IBV_MTU_256 &&
                    port.active_mtu <= IBV_MTU_4096,
                ENOTSUP);
        require(!ibv_query_gid(c->nic, opt.backend.port, opt.backend.gid_index, &c->gid) &&
                    nonzero_gid(c->gid.raw),
                EINVAL);
        c->mtu = 128u << port.active_mtu;
        if (opt.backend.path_mtu)
            c->mtu = std::min(c->mtu, opt.backend.path_mtu);
        c->pd = ibv_alloc_pd(c->nic);
        require(c->pd);
#if DOCA_GPUNETIO_VERSION_MAJOR >= 5
        DEVICE_CHECK(doca_verbs_dev_open(c->pd, &c->net_dev));
#endif
        DEVICE_CHECK(doca_gpu_create(bus_id, &c->gpu));
        return 0;
    } catch (int error) {
        const int cleanup = close_context(out);
        return cleanup ? cleanup : error;
    }
}

int prepare_link(IoContext* c, const LinkOptions& options, IoLink* out, mflashkv_endpoint* local) {
    const auto& peer = options.endpoint;
    if (!c || !out || out->context || out->resources || !local)
        return -EINVAL;
    if (c->closing || c->poisoned)
        return -ESHUTDOWN;
    detail::GpuLink initial{};
    if (int rc = import_endpoint(options, initial))
        return rc;
    auto* link = new (std::nothrow) LinkResources;
    if (!link)
        return -ENOMEM;
    link->context = c;
    link->next = c->links;
    c->links = link;
    try {
        require(supaSetDevice(c->options.gpu) == supaSuccess);
        require(supaMallocDevice(&link->storage, sizeof(detail::LocalStorage)) == supaSuccess, ENOMEM);
        if (int rc = pin(*c, link->storage, sizeof(detail::LocalStorage), link->mr))
            throw rc;
        initial.storage = link->storage;
        initial.lkey = link->mr->lkey;

        doca_gpu_verbs_qp_init_attr_hl init{};
        init.gpu_dev = c->gpu;
#if DOCA_GPUNETIO_VERSION_MAJOR >= 5
        init.net_dev = c->net_dev;
#endif
        init.ibpd = c->pd;
        init.sq_nwqe = kNicRing;
        init.nic_handler = DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_DB;
        init.mreg_type = c->backend == MemoryBackend::Peermem ? DOCA_GPUNETIO_VERBS_MEM_REG_TYPE_CUDA_PEERMEM
                                                              : DOCA_GPUNETIO_VERBS_MEM_REG_TYPE_CUDA_DMABUF;
        init.send_dbr_mode_ext = DOCA_GPUNETIO_VERBS_SEND_DBR_MODE_EXT_VALID_DBR;
        init.cq_collapsed = false;
#if DOCA_GPUNETIO_VERSION_MAJOR >= 5
        // The v5 single-QP helper leaves the NIC CQ doorbell record in host
        // memory. The list helper allocates a GPU-visible DBR for reap().
        const auto created = doca_gpu_verbs_create_qp_list_hl(&init, 1, &link->qp_list);
        if (link->qp_list)
            link->qp = link->qp_list->qps;
#else
        const auto created = doca_gpu_verbs_create_qp_hl(&init, &link->qp);
#endif
        // Some provider releases fail export without returning the partial QP.
        // Its private allocations cannot be recovered through this API.
        if (created != DOCA_SUCCESS && !link->qp)
            c->poisoned = true;
        DEVICE_CHECK(created);
        require(link->qp && link->qp->qp && link->qp->qp_gverbs &&
                    link->qp->nic_handler == init.nic_handler && !link->qp->qp_gverbs->cpu_proxy,
                ENOTSUP);
        // GPUNetIO exports this host descriptor to the GPU unchanged.
        const auto* view = link->qp->qp_gverbs->qp_cpu;
        require(valid_nic_queue(view), ENOTSUP);
        initial.burst_limit = std::min<uint32_t>({16, view->sq_wqe_num, uint32_t(view->cq_sq.cqe_num)});
#if DOCA_GPUNETIO_VERSION_MAJOR >= 5
        require(link->qp->send_dbr_mode_ext == init.send_dbr_mode_ext, ENOTSUP);
        const auto* dbr = link->qp_list->cq_dbr_umem;
        require(dbr && dbr->base_gpu_ptr && view->cq_sq.dbrec == dbr->base_gpu_ptr, ENOTSUP);
#else
        require(doca_verbs_qp_get_send_dbr_mode(link->qp->qp) == DOCA_VERBS_QP_SEND_DBR_MODE_DBR_VALID,
                ENOTSUP);
#endif
        const uint32_t mtu = std::min(c->mtu, peer.path_mtu);
        connect(*link, peer, mtu);
        initial.poll_budget = c->options.backend.poll_budget;
        require(supaMallocDevice(&link->descriptor, sizeof(detail::GpuLink)) == supaSuccess, ENOMEM);
#if DOCA_GPUNETIO_VERSION_MAJOR >= 5
        DEVICE_CHECK(doca_gpu_verbs_get_qp_dev(link->qp->qp_gverbs, &initial.qp));
#else
        DEVICE_CHECK(doca_gpu_verbs_get_qp_dev(link->qp->qp_gverbs, nullptr, &initial.qp));
#endif
        require(supaStreamSynchronize(nullptr) == supaSuccess && initial.qp);
        require(supaMemcpy(link->descriptor, &initial, sizeof(initial), supaMemcpyHostToDevice) ==
                supaSuccess);
        *local = {};
        local->abi = MFLASHKV_ABI;
        local->qid = initial.nvme.qid;
#if DOCA_GPUNETIO_VERSION_MAJOR >= 5
        uint32_t qpn = 0;
        DEVICE_CHECK(doca_verbs_qp_get_qpn(link->qp->qp, &qpn));
        local->qpn = qpn;
#else
        local->qpn = doca_verbs_qp_get_qpn(link->qp->qp);
#endif
        local->path_mtu = mtu;
        std::memcpy(local->gid, c->gid.raw, sizeof(local->gid));
        out->context = c;
        out->resources = link;
        out->transport = LinkTransport::RoCE;
        out->link_id = c->next_link_id++;
        out->remote = {initial.nvme, initial.memory};
        out->device = link->descriptor;
        out->diagnostics = {&link->descriptor->fault, &link->descriptor->statistics};
        return 0;
    } catch (int error) {
        // The context owns the unpublished partial link until teardown.
        c->closing = true;
        return c->poisoned ? kProcessExitRequired : error;
    }
}

int query_link_state(const IoLink* link, LinkLifecycle* out) {
    if (!link || !out)
        return -EINVAL;
    auto* c = link->context;
    if (!c && !link->resources) {
        *out = LinkLifecycle::Empty;
        return 0;
    }
    if (!c || !*find_resource(c->links, link->resources))
        return -EINVAL;
    *out = c->closing ? LinkLifecycle::RecoveryRequired : link->resources->lifecycle;
    return 0;
}

int activate_link(IoLink* link) {
    LinkLifecycle state{};
    if (query_link_state(link, &state) || state != LinkLifecycle::Prepared)
        return -EINVAL;
    link->resources->lifecycle = LinkLifecycle::Ready;
    return 0;
}

int register_buffer(IoContext* c, void* address, size_t bytes, IoBuffer* out) {
    if (!c || !out || out->context || out->resources || bytes < kBlockBytes)
        return -EINVAL;
    if (c->closing || c->poisoned)
        return -ESHUTDOWN;
    auto* buffer = new (std::nothrow) BufferResources;
    if (!buffer)
        return -ENOMEM;
    if (int rc = pin(*c, address, bytes, buffer->mr)) {
        delete buffer;
        return rc;
    }
    buffer->next = c->buffers;
    out->resources = c->buffers = buffer;
    out->context = c;
    out->view = {static_cast<uint8_t*>(address), bytes, buffer->mr->lkey};
    return 0;
}

static int release_buffer(BufferResources** slot) {
    auto* buffer = *slot;
    if (ibv_dereg_mr(buffer->mr))
        return -EIO;
    *slot = buffer->next;
    delete buffer;
    return 0;
}

int unregister_buffer(IoBuffer* buffer) {
    if (!buffer)
        return -EINVAL;
    auto* c = buffer->context;
    if (!c && !buffer->resources)
        return 0;
    if (!c)
        return -EINVAL;
    auto** slot = find_resource(c->buffers, buffer->resources);
    if (!*slot)
        return -EINVAL;
    if (c->closing)
        return -ESHUTDOWN;
    if (supaSetDevice(c->options.gpu) != supaSuccess || supaDeviceSynchronize() != supaSuccess)
        return -EIO;
    // A failed wave can leave NIC work outstanding even after the GPU is idle.
    for (auto* l = c->links; l; l = l->next) {
        if (l->isolated || l->lifecycle == LinkLifecycle::Prepared)
            continue;
        uint32_t fault = 0;
        if (supaMemcpy(&fault, &l->descriptor->fault, sizeof(fault), supaMemcpyDeviceToHost) != supaSuccess)
            return -EIO;
        if (fault)
            return -EBUSY;
    }
    if (int rc = release_buffer(slot))
        return rc;
    buffer->context = nullptr;
    buffer->resources = nullptr;
    buffer->view = {};
    return 0;
}

static int isolate(LinkResources* link) {
    link->lifecycle = LinkLifecycle::Closing;
    try {
        if (link->qp && link->qp->qp && !link->isolated) {
            QpAttributes attr;
            DEVICE_CHECK(doca_verbs_qp_attr_create(&attr.value));
            // Reset quiesces the NIC before the provider unmaps its queues.
            DEVICE_CHECK(doca_verbs_qp_attr_set_next_state(attr.value, DOCA_VERBS_QP_STATE_RST));
            DEVICE_CHECK(doca_verbs_qp_modify(link->qp->qp, attr.value, DOCA_VERBS_QP_ATTR_NEXT_STATE));
            link->isolated = true;
        }
        return 0;
    } catch (int error) {
        return error;
    }
}

static int release_link(LinkResources** slot) {
    auto* link = *slot;
    try {
#if DOCA_GPUNETIO_VERSION_MAJOR >= 5
        if (link->qp_list) {
            DEVICE_CHECK(doca_gpu_verbs_destroy_qp_list_hl(link->qp_list));
            link->qp_list = nullptr;
            link->qp = nullptr;
        }
#else
        if (link->qp) {
            DEVICE_CHECK(doca_gpu_verbs_destroy_qp_hl(link->qp));
            link->qp = nullptr;
        }
#endif
    } catch (int error) {
        return error;
    }
    if (link->mr) {
        if (ibv_dereg_mr(link->mr))
            return -EIO;
        link->mr = nullptr;
    }
    if (link->storage) {
        if (supaFree(link->storage) != supaSuccess)
            return -EIO;
        link->storage = nullptr;
    }
    if (link->descriptor && supaFree(link->descriptor) != supaSuccess)
        return -EIO;
    *slot = link->next;
    delete link;
    return 0;
}

int close_link(IoLink* link) {
    if (!link)
        return -EINVAL;
    auto* c = link->context;
    if (!c && !link->resources)
        return 0;
    if (!c)
        return -EINVAL;
    auto** slot = find_resource(c->links, link->resources);
    if (!*slot)
        return -EINVAL;
    if (supaSetDevice(c->options.gpu) != supaSuccess)
        return -EIO;
    if (int rc = isolate(*slot))
        return rc;
    if (supaDeviceSynchronize() != supaSuccess)
        return kProcessExitRequired;
    if (int rc = release_link(slot))
        return rc;
    link->context = nullptr;
    link->resources = nullptr;
    link->device = nullptr;
    link->diagnostics = {};
    link->remote = {};
    link->transport = LinkTransport::None;
    link->link_id = 0;
    return 0;
}

int close_context(IoContext** holder) {
    if (!holder)
        return -EINVAL;
    auto* c = *holder;
    if (!c)
        return 0;
    c->closing = true;
    if (c->links || c->buffers) {
        if (supaSetDevice(c->options.gpu) != supaSuccess)
            return -EIO;
        int error = 0;
        for (auto* link = c->links; link; link = link->next)
            if (int rc = isolate(link))
                error = rc;
        if (c->poisoned)
            return kProcessExitRequired;
        if (error)
            return error;
        if (supaDeviceSynchronize() != supaSuccess)
            return kProcessExitRequired;
    }
    while (c->links)
        if (int rc = release_link(&c->links))
            return rc;
    while (c->buffers)
        if (int rc = release_buffer(&c->buffers))
            return rc;
    if (c->gpu) {
        if (supaSetDevice(c->options.gpu) != supaSuccess || doca_gpu_destroy(c->gpu) != DOCA_SUCCESS)
            return -EIO;
        c->gpu = nullptr;
    }
#if DOCA_GPUNETIO_VERSION_MAJOR >= 5
    if (c->net_dev) {
        if (doca_verbs_dev_close(c->net_dev) != DOCA_SUCCESS)
            return -EIO;
        c->net_dev = nullptr;
    }
#endif
    if (c->pd) {
        if (ibv_dealloc_pd(c->pd))
            return -EIO;
        c->pd = nullptr;
    }
    if (c->nic && ibv_close_device(c->nic))
        return -EIO;
    delete c;
    *holder = nullptr;
    return 0;
}
} // namespace mflashkv

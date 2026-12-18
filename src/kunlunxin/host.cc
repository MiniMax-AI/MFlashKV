#include "host_internal.hpp"
#include <cuda_runtime.h>
#include <arpa/inet.h>
#include <infiniband/mlx5dv.h>
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>

namespace mflashkv::kunlunxin::detail {
namespace {
constexpr uint32_t kPageSize = 4096;

bool known_link(const IoContext* c, const LinkResources* r) {
    return c && r &&
           std::any_of(c->links.begin(), c->links.end(), [r](const auto& p) { return p.get() == r; });
}

bool known_buffer(const IoContext* c, const BufferResources* r) {
    return c && r &&
           std::any_of(c->buffers.begin(), c->buffers.end(), [r](const auto& p) { return p.get() == r; });
}

uint32_t next_pow2(uint32_t v) {
    uint32_t p = 1;
    while (p < v)
        p <<= 1;
    return p;
}

ibv_mtu bytes_to_ibv_mtu(uint32_t bytes) {
    switch (bytes) {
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

int runtime_failure(IoContext* c, cudaError_t e) {
    if (e == cudaSuccess)
        return 0;
    if (e == cudaErrorMemoryAllocation)
        return -ENOMEM;
    if (e == cudaErrorStreamCaptureUnsupported || e == cudaErrorStreamCaptureInvalidated)
        return -ECANCELED;
    c->closing = true;
    fprintf(stderr, "mflashkv Kunlunxin: %s\n", cudaGetErrorString(e));
    return -EIO;
}

bool parse_strict_u8(const char* s, uint32_t& out) {
    if (!s)
        return false;
    while (*s && std::isspace(static_cast<unsigned char>(*s)))
        ++s;
    if (!std::isdigit(static_cast<unsigned char>(*s)))
        return false;
    errno = 0;
    char* end = nullptr;
    const unsigned long val = std::strtoul(s, &end, 10);
    if (errno != 0 || !end || end == s || val > 255ul)
        return false;
    while (*end && std::isspace(static_cast<unsigned char>(*end)))
        ++end;
    if (*end != '\0')
        return false;
    out = static_cast<uint32_t>(val);
    return true;
}

uint32_t detect_global_tclass(const char* hca, uint32_t port) {
    if (!hca || !*hca)
        return 0;
    const std::string path = std::string("/sys/class/infiniband/") + hca + "/tc/" +
                             std::to_string(port) + "/traffic_class";
    std::ifstream in(path);
    if (!in)
        return 0;
    std::string line;
    uint32_t fallback = 0;
    bool has_fallback = false;
    while (std::getline(in, line)) {
        const size_t first = line.find_first_not_of(" \t\r\n");
        if (first == std::string::npos)
            continue;
        const std::string trimmed = line.substr(first);
        constexpr const char* kPrefix = "Global tclass=";
        const size_t kPrefixLen = std::strlen(kPrefix);
        uint32_t val = 0;
        if (trimmed.compare(0, kPrefixLen, kPrefix) == 0) {
            if (parse_strict_u8(trimmed.c_str() + kPrefixLen, val))
                return val;
        } else if (trimmed.find('=') == std::string::npos && !has_fallback) {
            if (parse_strict_u8(trimmed.c_str(), val)) {
                fallback = val;
                has_fallback = true;
            }
        }
    }
    return has_fallback ? fallback : 0;
}

int resolve_peermem(const void* device_ptr, int expected_gpu, cudaPointerAttributes& attr_out,
                    void** peer_out) {
    if (!device_ptr || !peer_out)
        return -EINVAL;
    attr_out = {};
    cudaError_t e = cudaPointerGetAttributes(&attr_out, device_ptr);
    (void)cudaGetLastError();
    if (e != cudaSuccess) {
        fprintf(stderr, "mflashkv Kunlunxin: cudaPointerGetAttributes failed: %s\n", cudaGetErrorString(e));
        return -EINVAL;
    }
    if (attr_out.type != cudaMemoryTypeDevice || attr_out.device != expected_gpu) {
        fprintf(stderr, "mflashkv Kunlunxin: buffer %p is not device memory on Kunlunxin %d (type=%d dev=%d)\n",
                device_ptr, expected_gpu, static_cast<int>(attr_out.type), attr_out.device);
        return -EINVAL;
    }
    if (!attr_out.hostPointer) {
        fprintf(stderr,
                "mflashkv Kunlunxin: Kunlunxin buffer %p has no PeerMem hostPointer; "
                "ensure CUDA_ENABLE_P2P_NO_UVA=1 is set before Kunlunxin runtime init\n",
                device_ptr);
        return -ENOTSUP;
    }
    *peer_out = attr_out.hostPointer;
    return 0;
}

int resolve_peermem_span(const void* device_ptr, size_t bytes, int expected_gpu, void** peer_out) {
    if (!device_ptr || !bytes || !peer_out)
        return -EINVAL;
    const uintptr_t dev_u = reinterpret_cast<uintptr_t>(device_ptr);
    if (bytes - 1 > UINTPTR_MAX - dev_u)
        return -EINVAL;
    cudaPointerAttributes attr_start{};
    void* peer_start = nullptr;
    if (int rc = resolve_peermem(device_ptr, expected_gpu, attr_start, &peer_start))
        return rc;
    if (bytes > 1) {
        const auto* tail = static_cast<const uint8_t*>(device_ptr) + (bytes - 1);
        cudaPointerAttributes attr_end{};
        void* peer_end = nullptr;
        if (int rc = resolve_peermem(tail, expected_gpu, attr_end, &peer_end))
            return rc;
        const uintptr_t start_u = reinterpret_cast<uintptr_t>(peer_start);
        const uintptr_t end_u = reinterpret_cast<uintptr_t>(peer_end);
        if (end_u != start_u + (bytes - 1)) {
            fprintf(stderr,
                    "mflashkv Kunlunxin: non-linear PeerMem mapping for %p (%zu bytes): "
                    "start=%p end=%p\n",
                    device_ptr, bytes, peer_start, peer_end);
            return -EINVAL;
        }
        if (attr_start.devicePointer && attr_end.devicePointer &&
            (attr_start.devicePointer != device_ptr || attr_end.devicePointer != tail) &&
            attr_start.devicePointer != attr_end.devicePointer)
            return -EINVAL;
        if (attr_end.devicePointer == tail) {
            const auto* prev = static_cast<const uint8_t*>(device_ptr) + (bytes - 2);
            cudaPointerAttributes attr_prev{};
            void* peer_prev = nullptr;
            if (int rc = resolve_peermem(prev, expected_gpu, attr_prev, &peer_prev))
                return rc;
            if (reinterpret_cast<uintptr_t>(peer_prev) != start_u + (bytes - 2))
                return -EINVAL;
            if (attr_prev.devicePointer && attr_prev.devicePointer != prev &&
                (attr_prev.devicePointer != attr_start.devicePointer ||
                 attr_prev.devicePointer != attr_end.devicePointer))
                return -EINVAL;
        }
    }
    *peer_out = peer_start;
    return 0;
}

int allocate_device_memory(IoContext* c, KunlunxinAllocation& a, size_t bytes) {
    if (!bytes || bytes > SIZE_MAX - 4095)
        return -EINVAL;
    int rc = runtime_failure(c, cudaMalloc(&a.base, bytes + 4095));
    if (rc)
        return rc;
    uintptr_t aligned = (reinterpret_cast<uintptr_t>(a.base) + 4095u) & ~uintptr_t(4095u);
    a.address = reinterpret_cast<void*>(aligned);
    a.bytes = bytes;
    rc = resolve_peermem_span(a.address, bytes, c->options.gpu, &a.peer_address);
    if (rc) {
        (void)cudaFree(a.base);
        a = {};
        return rc;
    }
    return 0;
}

int free_device_memory(IoContext* c, KunlunxinAllocation& a) {
    if (!a.base)
        return 0;
    int rc = runtime_failure(c, cudaFree(a.base));
    if (!rc)
        a = {};
    return rc;
}

int release_buffer(BufferResources* r) {
    if (r->mr) {
        if (ibv_dereg_mr(r->mr))
            return -EIO;
        r->mr = nullptr;
    }
    return 0;
}

int alloc_ring_mem_object(IoContext* c, KunlunxinAllocation& alloc, xshm::ibgda_mem_object_t& mem,
                          uint32_t bytes, uint8_t fill) {
    const uint32_t aligned_bytes = (bytes + kPageSize - 1u) & ~(kPageSize - 1u);
    if (int rc = allocate_device_memory(c, alloc, aligned_bytes))
        return rc;
    if (int rc = runtime_failure(c, cudaMemset(alloc.address, fill, aligned_bytes)))
        return rc;
    mem = {};
    mem.size = aligned_bytes;
    mem.real_size = aligned_bytes + kPageSize;
    mem.hptr = alloc.peer_address;
    mem.aligned_hptr = alloc.peer_address;
    mem.dptr = alloc.base;
    mem.aligned_dptr = alloc.address;
    mem.umem = nullptr;
    if (xshm::ibgda_register_mem_object(c->nic, &mem) != 0)
        return -EIO;
    return 0;
}

int release_ring_mem_object(IoContext* c, KunlunxinAllocation& alloc, xshm::ibgda_mem_object_t& mem) {
    if (mem.umem) {
        xshm::ibgda_unregister_mem_object(&mem);
        mem.umem = nullptr;
    }
    mem = {};
    return free_device_memory(c, alloc);
}

int release_link(LinkResources* r) {
    auto* c = r->context;
    if (r->qp_created) {
        xshm::ibgda_destroy_qp(&r->qp);
        r->qp_created = false;
    }
    if (r->recv_cq_created) {
        xshm::ibgda_destroy_cq(&r->recv_cq);
        r->recv_cq_created = false;
    }
    if (r->send_cq_created) {
        xshm::ibgda_destroy_cq(&r->send_cq);
        r->send_cq_created = false;
    }
    if (r->uar) {
        // Release only the DevX handle. Sibling links may share the UAR page registration.
        r->uar_dptr = nullptr;
        xshm::ibgda_free_uar(r->uar);
        r->uar = nullptr;
        r->uar_hptr = nullptr;
    }
    int first_err = 0;
    auto record = [&](int rc) {
        if (rc && !first_err)
            first_err = rc;
    };
    record(release_ring_mem_object(c, r->qp_dbr_alloc, r->qp_dbr_mem));
    record(release_ring_mem_object(c, r->cq_dbr_alloc, r->cq_dbr_mem));
    record(release_ring_mem_object(c, r->wq_alloc, r->wq_mem));
    record(release_ring_mem_object(c, r->cq_alloc, r->cq_mem));

    if (r->storage_mr) {
        if (ibv_dereg_mr(r->storage_mr))
            record(-EIO);
        else
            r->storage_mr = nullptr;
    }
    if (!r->storage_mr)
        record(free_device_memory(c, r->storage));
    if (r->backend) {
        int rc = runtime_failure(c, cudaFree(r->backend));
        if (!rc)
            r->backend = nullptr;
        record(rc);
    }
    if (r->device) {
        int rc = runtime_failure(c, cudaFree(r->device));
        if (!rc)
            r->device = nullptr;
        record(rc);
    }
    return first_err;
}

bool valid_region(const mflashkv_region& r, uint64_t minimum) {
    return r.addr && r.rkey && r.bytes >= minimum && r.bytes <= UINT64_MAX - r.addr;
}

int import_endpoint(const IoContext* c, const LinkOptions& options, DeviceLink& q) {
    const auto& e = options.endpoint;
    if (e.buffer_kind != MFLASHKV_BUFFER_DRAM)
        return -ENOTSUP;
    const uint32_t slot_bytes = mflashkv_endpoint_block_bytes(&e);
    if (e.abi != MFLASHKV_ABI || !mflashkv_valid_path_mtu(e.path_mtu) ||
        !mflashkv_valid_block_bytes(slot_bytes) || !e.qpn || !e.qid || e.qid > MFLASHKV_QPS || !e.nsid ||
        !valid_queue_depth(e.depth) || e.buffer_slots != e.depth ||
        (e.lba_bytes != 512 && e.lba_bytes != 1024 && e.lba_bytes != 2048 && e.lba_bytes != 4096) ||
        !valid_region(e.sq, uint64_t(e.depth) * 64) ||
        !valid_region(e.cq, uint64_t(e.depth) * 16) ||
        !valid_region(e.data, uint64_t(e.depth) * slot_bytes) || !valid_region(e.sqdb, 4) ||
        !valid_region(e.cqdb, 4) || e.sqdb.bytes != 4 || e.cqdb.bytes != 4)
        return -EINVAL;
    if (c->link_layer == IBV_LINK_LAYER_INFINIBAND) {
        if (!e.lid || (e.link_layer && e.link_layer != IBV_LINK_LAYER_INFINIBAND))
            return -EINVAL;
    } else {
        if (e.link_layer && e.link_layer != IBV_LINK_LAYER_ETHERNET)
            return -EINVAL;
        uint8_t gid_or = 0;
        for (uint8_t b : e.gid)
            gid_or |= b;
        if (!gid_or)
            return -EINVAL;
    }
    const uint64_t total = e.ns_blocks / (slot_bytes / e.lba_bytes);
    if (options.first_block >= total || options.block_count > total - options.first_block)
        return -EINVAL;
    auto& n = q.remote.nvme;
    n = {options.ssd_id,
         e.nsid,
         e.qid,
         e.lba_bytes,
         e.ns_blocks,
         e.depth,
         e.buffer_slots,
         slot_bytes,
         0u,
         options.first_block,
         options.block_count ? options.block_count : total - options.first_block};
    auto& m = q.remote.memory;
    m.sq = e.sq;
    m.cq = e.cq;
    m.data = e.data;
    m.sqdb = e.sqdb;
    m.cqdb = e.cqdb;
    m.buffer_kind = e.buffer_kind;
    for (uint32_t i = 0; i < e.depth; ++i) {
        if (!e.data_dma[i] || (e.data_dma[i] & 4095))
            return -EINVAL;
        m.data_dma[i] = e.data_dma[i];
    }
    return 0;
}

int configure_ibgda_qp(LinkResources* r, RdmaQueue& backend, uint32_t nvme_depth, uint32_t path_mtu) {
    auto* c = r->context;
    // Size the SQ ring so a full wave's multi-SGE page ops + SQ publication + CQ reads + doorbells fit.
    const uint32_t sq_depth = next_pow2(std::max<uint32_t>(256u, 2u * nvme_depth));
    // FIXED_CQ64 contract: 1-slot send CQ (offset 0) + 1-slot recv CQ (offset 64).
    // Device kernels invalidate and poll slot 0 directly, matching libbkcl's fixed-CQ hardware config.
    const uint32_t cq_depth = 1u;
    const uint32_t rq_depth = sq_depth;

    const uint32_t send_cq_buf_size = cq_depth * IBGDA_CQE_SIZE;
    const uint32_t cq_buf_size = send_cq_buf_size * 2u;
    const uint32_t wq_buf_size = sq_depth * IBGDA_SQ_WQE_SIZE + rq_depth * IBGDA_RQ_WQE_SIZE;
    const uint32_t cq_dbr_size = IBGDA_DBR_SIZE * 2u;
    const uint32_t qp_dbr_size = IBGDA_DBR_SIZE;

    if (int rc = alloc_ring_mem_object(c, r->cq_alloc, r->cq_mem, cq_buf_size, 0xFF)) {
        fprintf(stderr, "mflashkv Kunlunxin: ibgda CQ mem setup failed\n");
        return rc;
    }
    if (int rc = alloc_ring_mem_object(c, r->wq_alloc, r->wq_mem, wq_buf_size, 0x00)) {
        fprintf(stderr, "mflashkv Kunlunxin: ibgda WQ mem setup failed\n");
        return rc;
    }
    if (int rc = alloc_ring_mem_object(c, r->cq_dbr_alloc, r->cq_dbr_mem, cq_dbr_size, 0x00)) {
        fprintf(stderr, "mflashkv Kunlunxin: ibgda CQ DBR setup failed\n");
        return rc;
    }
    if (int rc = alloc_ring_mem_object(c, r->qp_dbr_alloc, r->qp_dbr_mem, qp_dbr_size, 0x00)) {
        fprintf(stderr, "mflashkv Kunlunxin: ibgda QP DBR setup failed\n");
        return rc;
    }
    if (xshm::ibgda_alloc_uar(c->nic, &r->uar, &r->uar_size, &r->uar_hptr) != 0 ||
        xshm::ibgda_register_uar(r->uar_hptr, r->uar_size, &r->uar_dptr) != 0) {
        fprintf(stderr, "mflashkv Kunlunxin: ibgda UAR setup failed\n");
        return -EIO;
    }

    r->send_cq.cq_mem = &r->cq_mem;
    r->send_cq.dbr_mem = &r->cq_dbr_mem;
    r->send_cq.cq_offset = 0;
    r->send_cq.dbr_offset = 0;
    r->send_cq.num_cqe = cq_depth;
    if (xshm::ibgda_create_cq(c->nic, kPageSize, &r->send_cq) != 0) {
        fprintf(stderr, "mflashkv Kunlunxin: ibgda_create_cq(send) failed\n");
        return -EIO;
    }
    r->send_cq_created = true;

    r->recv_cq.cq_mem = &r->cq_mem;
    r->recv_cq.dbr_mem = &r->cq_dbr_mem;
    r->recv_cq.cq_offset = send_cq_buf_size;
    r->recv_cq.dbr_offset = IBGDA_DBR_SIZE;
    r->recv_cq.num_cqe = cq_depth;
    if (xshm::ibgda_create_cq(c->nic, kPageSize, &r->recv_cq) != 0) {
        fprintf(stderr, "mflashkv Kunlunxin: ibgda_create_cq(recv) failed\n");
        return -EIO;
    }
    r->recv_cq_created = true;

    r->qp.wq_mem = &r->wq_mem;
    r->qp.dbr_mem = &r->qp_dbr_mem;
    r->qp.uar = r->uar;
    r->qp.uar_size = r->uar_size;
    r->qp.uar_hptr = r->uar_hptr;
    r->qp.uar_dptr = r->uar_dptr;
    r->qp.wq_offset = 0;
    r->qp.dbr_offset = 0;
    r->qp.sq_wqe_cnt = sq_depth;
    r->qp.rq_wqe_cnt = rq_depth;
    if (xshm::ibgda_create_qp(c->pd, &r->send_cq, &r->recv_cq, r->uar, kPageSize, &r->qp) != 0) {
        fprintf(stderr, "mflashkv Kunlunxin: ibgda_create_qp failed\n");
        return -EIO;
    }
    r->qp_created = true;

    if (xshm::ibgda_modify_qp_rst2init(&r->qp, static_cast<uint8_t>(c->options.port)) != 0) {
        fprintf(stderr, "mflashkv Kunlunxin: ibgda_modify_qp_rst2init failed\n");
        return -EIO;
    }

    ibv_gid self_gid{};
    if (c->link_layer == IBV_LINK_LAYER_ETHERNET) {
        if (ibv_query_gid(c->nic, static_cast<uint8_t>(c->options.port), c->options.gid_index, &self_gid) !=
            0) {
            fprintf(stderr, "mflashkv Kunlunxin: ibv_query_gid failed\n");
            return -EIO;
        }
    }
    r->path_mtu = path_mtu;
    r->self.qpn = r->qp.qpn;
    memcpy(r->self.gid, self_gid.raw, 16);

    backend.qpn = r->qp.qpn;
    backend.cqn = r->send_cq.cqn;
    backend.sq_depth = sq_depth;
    backend.cq_depth = cq_depth;
    backend.sq_base = reinterpret_cast<uint64_t>(r->qp.sq);
    backend.sq_dbrec = reinterpret_cast<uint64_t>(r->qp.sq_dbrec);
    backend.sq_dbreg = reinterpret_cast<uint64_t>(r->qp.uar_dptr);
    backend.cq_base = reinterpret_cast<uint64_t>(r->send_cq.cq);
    backend.cq_dbrec = reinterpret_cast<uint64_t>(r->send_cq.dbrec);
    return 0;
}

int activate_ibgda_qp(LinkResources* r) {
    auto* c = r->context;
    ibv_gid peer_gid{};
    memcpy(peer_gid.raw, r->peer.gid, 16);
    if (c->link_layer == IBV_LINK_LAYER_INFINIBAND && r->peer_lid == 0) {
        fprintf(stderr, "mflashkv Kunlunxin: native InfiniBand peer endpoint has lid=0 (rem_qpn=%u)\n",
                r->peer.qpn);
        return -EINVAL;
    }
    const uint16_t dlid = (c->link_layer == IBV_LINK_LAYER_INFINIBAND) ? r->peer_lid : 0;
    if (xshm::ibgda_modify_qp_init2rtr(&r->qp, c->pd, bytes_to_ibv_mtu(r->path_mtu),
                                      static_cast<uint8_t>(c->options.gid_index >= 0 ? c->options.gid_index
                                                                                     : 0),
                                      static_cast<uint8_t>(c->options.sl),
                                      static_cast<uint8_t>(c->options.traffic_class), r->peer.qpn, 0,
                                      &peer_gid, -1, c->link_layer, dlid,
                                      static_cast<uint8_t>(c->options.port)) != 0) {
        fprintf(stderr,
                "mflashkv Kunlunxin: ibgda_modify_qp_init2rtr failed (rem_qpn=%u mtu=%u ll=%u dlid=%u gid_idx=%d)\n",
                r->peer.qpn, r->path_mtu, unsigned(c->link_layer), unsigned(dlid), c->options.gid_index);
        return -EIO;
    }
    // DevX lets us cap outstanding reads and request one RC ACK per 256 packets.
    if (r->qp.devx_qp) {
        uint8_t in[0x110] = {};
        uint8_t out[0x10] = {};
        // Mellanox PRM mlx5_ifc_rtr2rts_qp_in_bits (big-endian fields):
        //   +0x00: opcode[31:16]=0x0504 (MLX5_CMD_OP_RTR2RTS_QP), uid[15:0]=0
        //   +0x08: qpn[23:0]
        //   +0x38 (qpc+0x20): primary_address_path.ack_timeout[31:27]=22
        //   +0x88 (qpc+0x70): log_ack_req_freq[31:28]=8, log_sra_max[23:21],
        //                     retry_count[18:16]=7, rnr_retry[15:13]=6
        //   +0x90 (qpc+0x78): next_send_psn[23:0]=0
        constexpr uint32_t kMlx5CmdOpRtr2RtsQp = 0x0504u;
        constexpr uint32_t kAckTimeout = 22u;
        constexpr uint32_t kLogAckReqFreq = 8u;
        uint32_t log_sra_max = 0;
        for (uint32_t n = c->options.rd_atomic; n > 1; n >>= 1)
            ++log_sra_max;
        constexpr uint32_t kRetryCount = 7u;
        constexpr uint32_t kRnrRetry = 6u;
        const uint32_t op_be = htonl(kMlx5CmdOpRtr2RtsQp << 16);
        const uint32_t qpn_be = htonl(r->qp.qpn & 0x00FFFFFFu);
        const uint32_t ack_to_be = htonl(kAckTimeout << 27);
        const uint32_t qpc_70_be = htonl((kLogAckReqFreq << 28) | (log_sra_max << 21) |
                                         (kRetryCount << 16) | (kRnrRetry << 13));
        memcpy(in + 0x00, &op_be, 4);
        memcpy(in + 0x08, &qpn_be, 4);
        memcpy(in + 0x38, &ack_to_be, 4);
        memcpy(in + 0x88, &qpc_70_be, 4);
        if (mlx5dv_devx_obj_modify(r->qp.devx_qp, in, sizeof(in), out, sizeof(out)) == 0 && out[0] == 0)
            return 0;
    }
    // The BKCL fallback cannot request a smaller read limit.
    if (c->options.rd_atomic != 16) {
        fprintf(stderr, "mflashkv Kunlunxin: DevX required for rd_atomic=%u\n", c->options.rd_atomic);
        return -ENOTSUP;
    }
    if (xshm::ibgda_modify_qp_rtr2rts(&r->qp, 0) != 0) {
        fprintf(stderr, "mflashkv Kunlunxin: ibgda_modify_qp_rtr2rts failed\n");
        return -EIO;
    }
    return 0;
}
} // namespace
} // namespace mflashkv::kunlunxin::detail

namespace mflashkv::kunlunxin {
int create_context(const ContextOptions& options, IoContext** out) {
    if (!out || *out || !options.hca || !*options.hca || options.gpu < 0 || options.gid_index < -1 ||
        options.gid_index > 255 || !options.port || options.port > 255 || options.traffic_class > 255 ||
        options.sl > 15 || (options.path_mtu && !mflashkv_valid_path_mtu(options.path_mtu)) ||
        !options.timeout_ns || options.timeout_ns > INT64_MAX || !options.rd_atomic ||
        options.rd_atomic > 16)
        return -EINVAL;

    std::unique_ptr<IoContext> owner;
    try {
        owner = std::make_unique<IoContext>();
        owner->hca = options.hca;
    } catch (const std::bad_alloc&) {
        return -ENOMEM;
    }
    auto* c = owner.get();
    c->options = options;
    c->options.hca = c->hca.c_str();

    cudaError_t dev_err = cudaSetDevice(options.gpu);
    if (dev_err != cudaSuccess) {
        (void)cudaGetLastError();
        return dev_err == cudaErrorInvalidDevice ? -EINVAL : -EIO;
    }
    if (wrap_init_rdma_symbols() != 0) {
        fprintf(stderr, "mflashkv Kunlunxin: wrap_init_rdma_symbols failed\n");
        return -EIO;
    }

    int count = 0;
    ibv_device** list = ibv_get_device_list(&count);
    if (!list)
        return -ENODEV;
    ibv_device* chosen = nullptr;
    for (int i = 0; i < count; ++i) {
        if (!strcmp(ibv_get_device_name(list[i]), options.hca)) {
            chosen = list[i];
            break;
        }
    }
    if (chosen)
        c->nic = ibv_open_device(chosen);
    ibv_free_device_list(list);
    if (!c->nic)
        return -ENODEV;

    ibv_port_attr port_attr{};
    if (ibv_query_port(c->nic, static_cast<uint8_t>(options.port), &port_attr) != 0 ||
        port_attr.state != IBV_PORT_ACTIVE) {
        ibv_close_device(c->nic);
        c->nic = nullptr;
        return -ENETDOWN;
    }
    c->link_layer = port_attr.link_layer;
    c->lid = port_attr.lid;
    if (c->link_layer == IBV_LINK_LAYER_INFINIBAND && c->lid == 0) {
        fprintf(stderr,
                "mflashkv Kunlunxin: HCA %s port %u is InfiniBand but has LID=0 (Subnet Manager not active)\n",
                options.hca, options.port);
        ibv_close_device(c->nic);
        c->nic = nullptr;
        return -ENETDOWN;
    }
    if (c->link_layer == IBV_LINK_LAYER_ETHERNET && options.gid_index < 0) {
        ibv_close_device(c->nic);
        c->nic = nullptr;
        return -EINVAL;
    }
    if (c->link_layer == IBV_LINK_LAYER_ETHERNET && c->options.traffic_class == 0 &&
        c->options.auto_traffic_class) {
        c->options.traffic_class = detail::detect_global_tclass(options.hca, options.port);
    }
    const uint32_t active_mtu = 128u << port_attr.active_mtu;
    c->max_path_mtu = options.path_mtu ? std::min(active_mtu, options.path_mtu) : active_mtu;

    c->pd = ibv_alloc_pd(c->nic);
    if (!c->pd) {
        ibv_close_device(c->nic);
        c->nic = nullptr;
        return -EIO;
    }

    *out = owner.release();
    return 0;
}

int register_buffer(IoContext* c, void* device_address, size_t bytes, IoBuffer* buffer) {
    if (!c || !buffer || buffer->context || buffer->resources || !device_address || bytes < kBlockBytes)
        return -EINVAL;
    if (c->process_exit_required)
        return kProcessExitRequired;
    if (c->closing)
        return -ESHUTDOWN;
    if (int rc = detail::runtime_failure(c, cudaSetDevice(c->options.gpu)))
        return rc;
    void* peer_addr = nullptr;
    if (int rc = detail::resolve_peermem_span(device_address, bytes, c->options.gpu, &peer_addr))
        return rc;
    // Allocate the cleanup record before registering caller-owned memory.
    try {
        c->buffers.push_back(std::make_unique<detail::BufferResources>());
    } catch (const std::bad_alloc&) {
        return -ENOMEM;
    }
    auto* r = c->buffers.back().get();
    errno = 0;
    r->mr = ibv_reg_mr(c->pd, peer_addr, bytes, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
    if (!r->mr) {
        const int rc = errno ? -errno : -EIO;
        c->buffers.pop_back();
        return rc;
    }
    buffer->context = c;
    buffer->resources = r;
    buffer->view = {static_cast<uint8_t*>(peer_addr), bytes, r->mr->lkey};
    return 0;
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
    if (int rc = detail::runtime_failure(c, cudaSetDevice(c->options.gpu)))
        return rc;
    if (int rc = detail::runtime_failure(c, cudaDeviceSynchronize()))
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

int prepare_link(IoContext* c, const LinkOptions& options, IoLink* link, mflashkv_endpoint* peer) {
    if (!c || !link || !peer || link->resources || link->context)
        return -EINVAL;
    if (c->process_exit_required)
        return kProcessExitRequired;
    if (c->closing)
        return -ESHUTDOWN;
    DeviceLink initial{};
    if (int rc = detail::import_endpoint(c, options, initial))
        return rc;
    for (const auto& r : c->links) {
        const bool same_addr = (c->link_layer == IBV_LINK_LAYER_INFINIBAND)
                                   ? (r->peer_lid == options.endpoint.lid)
                                   : (!memcmp(r->peer.gid, options.endpoint.gid, 16));
        if (r->peer.qpn == options.endpoint.qpn && same_addr)
            return -EEXIST;
    }

    detail::LinkResources* r = nullptr;
    try {
        auto owner = std::make_unique<detail::LinkResources>();
        r = owner.get();
        r->context = c;
        r->id = c->next_link_id++;
        r->peer.qpn = options.endpoint.qpn;
        r->peer_lid = options.endpoint.lid;
        memcpy(r->peer.gid, options.endpoint.gid, 16);
        c->links.push_back(std::move(owner));
    } catch (const std::bad_alloc&) {
        return -ENOMEM;
    }

    int rc = detail::runtime_failure(c, cudaSetDevice(c->options.gpu));
    detail::RdmaQueue backend{};
    const uint32_t path_mtu = std::min(c->max_path_mtu, options.endpoint.path_mtu);
    if (!rc)
        rc = detail::configure_ibgda_qp(r, backend, initial.remote.nvme.depth, path_mtu);
    if (!rc)
        rc = detail::allocate_device_memory(c, r->storage, sizeof(LocalStorage));
    if (!rc)
        rc = detail::runtime_failure(c, cudaMemset(r->storage.address, 0, r->storage.bytes));
    if (!rc) {
        errno = 0;
        r->storage_mr = ibv_reg_mr(c->pd, r->storage.peer_address, r->storage.bytes,
                                   IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
        if (!r->storage_mr)
            rc = errno ? -errno : -EIO;
    }
    if (!rc) {
        backend.ordering_scratch_rdma_addr =
            reinterpret_cast<uint64_t>(r->storage.peer_address) + offsetof(LocalStorage, ordering_scratch);
        backend.ordering_scratch_lkey = r->storage_mr->lkey;
        rc = detail::runtime_failure(c, cudaMalloc(&r->backend, sizeof(detail::RdmaQueue)));
    }
    if (!rc)
        rc = detail::runtime_failure(
            c, cudaMemcpy(r->backend, &backend, sizeof(backend), cudaMemcpyHostToDevice));
    if (!rc) {
        initial.link_id = r->id;
        initial.timeout_ns = c->options.timeout_ns;
        initial.local = {static_cast<LocalStorage*>(r->storage.address),
                         reinterpret_cast<uint64_t>(r->storage.peer_address), r->storage_mr->lkey, 0};
        initial.remote.connection = r->backend;
        initial.qp_inline = backend;
        rc = detail::runtime_failure(c, cudaMalloc(&r->device, sizeof(DeviceLink)));
    }
    if (!rc)
        rc = detail::runtime_failure(c, cudaMemcpy(r->device, &initial, sizeof(initial), cudaMemcpyHostToDevice));
    if (!rc)
        rc = detail::runtime_failure(c, cudaStreamSynchronize(nullptr));

    if (rc) {
        if (detail::release_link(r) == 0) {
            c->links.pop_back();
        } else {
            r->lifecycle = LinkLifecycle::RecoveryRequired;
            c->process_exit_required = true;
        }
        return rc;
    }

    r->lifecycle = LinkLifecycle::Prepared;
    link->context = c;
    link->resources = r;
    link->link_id = r->id;
    link->local = {initial.local.storage, initial.local.storage_rdma_addr, r->storage_mr};
    link->remote = {{r->peer, r->self}, initial.remote.nvme, initial.remote.memory};
    link->device = r->device;

    *peer = {};
    peer->abi = MFLASHKV_ABI;
    peer->block_bytes = initial.remote.nvme.block_bytes;
    peer->path_mtu = path_mtu;
    peer->qid = options.endpoint.qid;
    peer->qpn = r->self.qpn;
    peer->lid = (c->link_layer == IBV_LINK_LAYER_INFINIBAND) ? c->lid : 0;
    peer->link_layer = c->link_layer;
    memcpy(peer->gid, r->self.gid, 16);
    return 0;
}

int activate_link(IoLink* link) {
    if (!link || !detail::known_link(link->context, link->resources))
        return -EINVAL;
    auto* c = link->context;
    auto* r = link->resources;
    if (c->process_exit_required)
        return kProcessExitRequired;
    if (c->closing)
        return -ESHUTDOWN;
    if (r->lifecycle != LinkLifecycle::Prepared)
        return -EINVAL;
    if (int rc = detail::runtime_failure(c, cudaSetDevice(c->options.gpu)))
        return rc;
    if (int rc = detail::activate_ibgda_qp(r))
        return rc;
    r->lifecycle = LinkLifecycle::Ready;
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
    *out = (link->context->closing || link->context->process_exit_required)
               ? LinkLifecycle::RecoveryRequired
               : link->resources->lifecycle;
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
    if (int rc = detail::runtime_failure(c, cudaSetDevice(c->options.gpu)))
        return rc;
    if (detail::runtime_failure(c, cudaDeviceSynchronize())) {
        c->process_exit_required = true;
        return kProcessExitRequired;
    }
    if (int rc = detail::release_link(r)) {
        r->lifecycle = LinkLifecycle::RecoveryRequired;
        c->process_exit_required = true;
        return rc;
    }
    c->links.erase(
        std::find_if(c->links.begin(), c->links.end(), [r](const auto& p) { return p.get() == r; }));
    link->context = nullptr;
    link->resources = nullptr;
    link->device = nullptr;
    link->local = {};
    link->remote = {};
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
    if (int rc = detail::runtime_failure(c, cudaSetDevice(c->options.gpu)))
        return rc;
    if (detail::runtime_failure(c, cudaDeviceSynchronize())) {
        c->process_exit_required = true;
        return kProcessExitRequired;
    }
    while (!c->links.empty()) {
        if (int rc = detail::release_link(c->links.back().get())) {
            c->process_exit_required = true;
            return rc;
        }
        c->links.pop_back();
    }
    while (!c->buffers.empty()) {
        if (int rc = detail::release_buffer(c->buffers.back().get())) {
            c->process_exit_required = true;
            return rc;
        }
        c->buffers.pop_back();
    }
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
    const bool exit_req = c->process_exit_required;
    delete c;
    *holder = nullptr;
    return exit_req ? kProcessExitRequired : 0;
}
} // namespace mflashkv::kunlunxin

#define _GNU_SOURCE
#include "pm_rdma.h"

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <infiniband/verbs.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <unistd.h>

#define PM_RDMA_CQ_DEPTH        512U
#define PM_RDMA_SIGNAL_MOD      16U
#define PM_RDMA_TX_BATCH_MAX    32U
#define PM_RDMA_WRID_RECV_FLAG  (1ULL << 63)
#define PM_RDMA_EPOLL_TAG_CQ    0xFFFFFFFFU
#define PM_RDMA_EPOLL_TAG_WAKE  0xFFFFFFFEU

typedef struct __attribute__((packed)) RdmaChunkHdr {
    uint32_t total_len;
    uint16_t chunk_idx;
    uint16_t chunk_cnt;
    uint16_t credit_ack;
    uint16_t reserved;
} RdmaChunkHdr;

_Static_assert(sizeof(RdmaChunkHdr) == PM_RDMA_CHUNK_HDR_LEN, "RdmaChunkHdr must be 12 bytes");
_Static_assert(sizeof(PmRdmaHandshake) == 40, "PmRdmaHandshake must be 40 bytes");

struct PmRdmaCtx {
    struct ibv_context* ib_ctx;
    struct ibv_pd* pd;
    int port_num;
    int gid_idx;
    enum ibv_mtu active_mtu;
    union ibv_gid gid;
};

struct PmRdmaConn {
    PmRdmaCtx* ctx;
    int ctrl_fd;
    int wake_efd;
    struct ibv_comp_channel* ch;
    struct ibv_cq* cq;
    struct ibv_qp* qp;
    uint8_t* buf;
    struct ibv_mr* mr;
    uint32_t slot_size;
    uint32_t peer_slot_size;
    uint32_t max_inline;
    uint32_t psn;

    uint32_t tx_cursor;
    uint32_t sq_pending;
    uint32_t sq_unsignaled;
    uint32_t remote_recv_credits;
    uint32_t pending_credits_to_return;

    /* Per-QP chained WR staging buffer for batched ibv_post_send MMIO doorbells. */
    struct ibv_sge     tx_batch_sges[PM_RDMA_TX_BATCH_MAX];
    struct ibv_send_wr tx_batch_wrs[PM_RDMA_TX_BATCH_MAX];
    uint32_t           tx_batch_cnt;
};

static inline uint8_t* rx_slot(const PmRdmaConn* c, uint32_t idx) {
    return c->buf + (size_t)idx * c->slot_size;
}

static inline uint8_t* tx_slot(const PmRdmaConn* c, uint32_t idx) {
    return c->buf + (size_t)(PM_RDMA_RQ_DEPTH + idx) * c->slot_size;
}

static int is_roce_v2_gid(const char* dev_name, int port_num, int idx) {
    char path[256];
    snprintf(path, sizeof(path),
             "/sys/class/infiniband/%s/ports/%d/gid_attrs/types/%d",
             dev_name, port_num, idx);
    FILE* fp = fopen(path, "r");
    if (!fp) return 0;
    char line[64] = {0};
    int ok = (fgets(line, sizeof(line), fp) != NULL && strstr(line, "RoCE v2") != NULL);
    fclose(fp);
    return ok;
}

static int is_ipv4_mapped_gid(const union ibv_gid* g) {
    static const uint8_t prefix[12] = {0,0,0,0, 0,0,0,0, 0,0,0xff,0xff};
    return memcmp(g->raw, prefix, 12) == 0;
}

static int auto_select_gid(
    struct ibv_context* ib_ctx,
    const char* dev_name,
    int port_num,
    int gid_tbl_len,
    uint32_t bind_ipv4_be
) {
    int fallback_v2_ipv4 = -1;
    int fallback_v2_any = -1;
    int max_scan = gid_tbl_len < 64 ? gid_tbl_len : 64;

    for (int i = 0; i < max_scan; ++i) {
        union ibv_gid g;
        memset(&g, 0, sizeof(g));
        if (ibv_query_gid(ib_ctx, (uint8_t)port_num, i, &g) != 0) continue;
        if (g.global.subnet_prefix == 0 && g.global.interface_id == 0) continue;
        if (!is_roce_v2_gid(dev_name, port_num, i)) continue;

        if (fallback_v2_any < 0) fallback_v2_any = i;
        if (is_ipv4_mapped_gid(&g)) {
            if (fallback_v2_ipv4 < 0) fallback_v2_ipv4 = i;
            if (bind_ipv4_be != 0) {
                uint32_t gid_ip = 0;
                memcpy(&gid_ip, g.raw + 12, 4);
                if (gid_ip == bind_ipv4_be) return i;
            }
        }
    }
    if (fallback_v2_ipv4 >= 0) return fallback_v2_ipv4;
    if (fallback_v2_any >= 0) return fallback_v2_any;
    return 0;
}

PmRdmaCtx* pm_rdma_ctx_open(
    const char* dev_name,
    int port_num,
    int gid_idx,
    uint32_t bind_ipv4_be,
    char* resolved_info_buf,
    size_t resolved_info_len
) {
    int num_devs = 0;
    struct ibv_device** list = ibv_get_device_list(&num_devs);
    if (!list || num_devs <= 0) {
        if (list) ibv_free_device_list(list);
        return NULL;
    }

    struct ibv_device* chosen = NULL;
    const char* chosen_name = NULL;
    if (dev_name && dev_name[0] != '\0') {
        for (int i = 0; i < num_devs; ++i) {
            const char* n = ibv_get_device_name(list[i]);
            if (n && strcmp(n, dev_name) == 0) {
                chosen = list[i];
                chosen_name = n;
                break;
            }
        }
    } else {
        for (int i = 0; i < num_devs; ++i) {
            struct ibv_context* tmp = ibv_open_device(list[i]);
            if (!tmp) continue;
            struct ibv_port_attr pattr;
            int active = (ibv_query_port(tmp, (uint8_t)port_num, &pattr) == 0 &&
                          pattr.state == IBV_PORT_ACTIVE);
            ibv_close_device(tmp);
            if (active) {
                chosen = list[i];
                chosen_name = ibv_get_device_name(list[i]);
                break;
            }
        }
    }

    if (!chosen) {
        ibv_free_device_list(list);
        return NULL;
    }

    struct ibv_context* ib_ctx = ibv_open_device(chosen);
    char dev_copy[128] = {0};
    if (chosen_name) {
        snprintf(dev_copy, sizeof(dev_copy), "%s", chosen_name);
    }
    ibv_free_device_list(list);
    if (!ib_ctx) return NULL;

    struct ibv_port_attr pattr;
    if (ibv_query_port(ib_ctx, (uint8_t)port_num, &pattr) != 0) {
        ibv_close_device(ib_ctx);
        return NULL;
    }

    int eff_gid = gid_idx;
    if (eff_gid < 0) {
        eff_gid = auto_select_gid(ib_ctx, dev_copy, port_num, pattr.gid_tbl_len, bind_ipv4_be);
    }

    union ibv_gid gid;
    memset(&gid, 0, sizeof(gid));
    if (ibv_query_gid(ib_ctx, (uint8_t)port_num, eff_gid, &gid) != 0) {
        ibv_close_device(ib_ctx);
        return NULL;
    }

    struct ibv_pd* pd = ibv_alloc_pd(ib_ctx);
    if (!pd) {
        ibv_close_device(ib_ctx);
        return NULL;
    }

    PmRdmaCtx* ctx = (PmRdmaCtx*)calloc(1, sizeof(PmRdmaCtx));
    if (!ctx) {
        ibv_dealloc_pd(pd);
        ibv_close_device(ib_ctx);
        return NULL;
    }
    ctx->ib_ctx = ib_ctx;
    ctx->pd = pd;
    ctx->port_num = port_num;
    ctx->gid_idx = eff_gid;
    ctx->active_mtu = pattr.active_mtu;
    ctx->gid = gid;

    if (resolved_info_buf && resolved_info_len > 0) {
        int mtu_bytes = 256 << (int)(pattr.active_mtu - 1);
        snprintf(resolved_info_buf, resolved_info_len,
                 "dev=%s port=%d gid_idx=%d mtu=%d",
                 dev_copy, port_num, eff_gid, mtu_bytes);
    }
    return ctx;
}

void pm_rdma_ctx_close(PmRdmaCtx* ctx) {
    if (!ctx) return;
    if (ctx->pd) ibv_dealloc_pd(ctx->pd);
    if (ctx->ib_ctx) ibv_close_device(ctx->ib_ctx);
    free(ctx);
}

/* ============================================================================
 * Dedicated-QP RC Connection API (Raft internal replication :19528)
 * ============================================================================ */
PmRdmaConn* pm_rdma_conn_create(
    PmRdmaCtx* ctx,
    int ctrl_fd,
    uint32_t seed,
    uint32_t slot_size,
    PmRdmaHandshake* out_hs
) {
    if (!ctx || !out_hs) return NULL;
    if (slot_size < 256) {
        slot_size = PM_RDMA_RAFT_SLOT_SIZE;
    }

    PmRdmaConn* c = (PmRdmaConn*)calloc(1, sizeof(PmRdmaConn));
    if (!c) return NULL;
    c->ctx = ctx;
    c->ctrl_fd = ctrl_fd;
    c->wake_efd = -1;
    c->slot_size = slot_size;
    c->peer_slot_size = slot_size;

    c->wake_efd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    if (c->wake_efd < 0) goto fail;

    c->ch = ibv_create_comp_channel(ctx->ib_ctx);
    if (!c->ch) goto fail;
    int fl = fcntl(c->ch->fd, F_GETFL, 0);
    if (fl >= 0) fcntl(c->ch->fd, F_SETFL, fl | O_NONBLOCK);

    c->cq = ibv_create_cq(ctx->ib_ctx, PM_RDMA_CQ_DEPTH, NULL, c->ch, 0);
    if (!c->cq) goto fail;

    struct ibv_qp_init_attr qa;
    memset(&qa, 0, sizeof(qa));
    qa.send_cq = c->cq;
    qa.recv_cq = c->cq;
    qa.qp_type = IBV_QPT_RC;
    qa.sq_sig_all = 0;
    qa.cap.max_send_wr = PM_RDMA_SQ_DEPTH;
    qa.cap.max_recv_wr = PM_RDMA_RQ_DEPTH;
    qa.cap.max_send_sge = 1;
    qa.cap.max_recv_sge = 1;
    qa.cap.max_inline_data = 256;
    c->qp = ibv_create_qp(ctx->pd, &qa);
    if (!c->qp) { qa.cap.max_inline_data = 128; c->qp = ibv_create_qp(ctx->pd, &qa); }
    if (!c->qp) { qa.cap.max_inline_data = 0;   c->qp = ibv_create_qp(ctx->pd, &qa); }
    if (!c->qp) goto fail;
    c->max_inline = qa.cap.max_inline_data;

    size_t total_bytes = (size_t)(PM_RDMA_RQ_DEPTH + PM_RDMA_SQ_DEPTH) * c->slot_size;
    if (posix_memalign((void**)&c->buf, 4096, total_bytes) != 0) goto fail;
    memset(c->buf, 0, total_bytes);
    c->mr = ibv_reg_mr(ctx->pd, c->buf, total_bytes, IBV_ACCESS_LOCAL_WRITE);
    if (!c->mr) goto fail;

    c->psn = (seed * 2654435761U) & 0x00FFFFFFU;
    c->remote_recv_credits = PM_RDMA_RQ_DEPTH;

    struct ibv_qp_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_INIT;
    attr.pkey_index = 0;
    attr.port_num = (uint8_t)ctx->port_num;
    attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE;
    if (ibv_modify_qp(c->qp, &attr,
            IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
        goto fail;
    }

    struct ibv_sge sges[PM_RDMA_RQ_DEPTH];
    struct ibv_recv_wr wrs[PM_RDMA_RQ_DEPTH];
    for (uint32_t i = 0; i < PM_RDMA_RQ_DEPTH; ++i) {
        sges[i].addr = (uintptr_t)rx_slot(c, i);
        sges[i].length = c->slot_size;
        sges[i].lkey = c->mr->lkey;
        wrs[i].wr_id = i;
        wrs[i].sg_list = &sges[i];
        wrs[i].num_sge = 1;
        wrs[i].next = (i + 1 < PM_RDMA_RQ_DEPTH) ? &wrs[i + 1] : NULL;
    }
    struct ibv_recv_wr* bad_r = NULL;
    if (ibv_post_recv(c->qp, &wrs[0], &bad_r) != 0) goto fail;

    memset(out_hs, 0, sizeof(*out_hs));
    out_hs->magic = htonl(PM_RDMA_MAGIC_U32);
    out_hs->version = PM_RDMA_VERSION;
    out_hs->mtu = (uint16_t)ctx->active_mtu;
    out_hs->qpn = c->qp->qp_num;
    out_hs->psn = c->psn;
    memcpy(out_hs->gid, ctx->gid.raw, 16);
    out_hs->slot_size = c->slot_size;
    out_hs->rq_credits = PM_RDMA_RQ_DEPTH;
    return c;

fail:
    c->ctrl_fd = -1;
    pm_rdma_conn_destroy(c);
    return NULL;
}

int pm_rdma_conn_connect(PmRdmaConn* c, const PmRdmaHandshake* peer) {
    if (!c || !peer) return -1;
    enum ibv_mtu eff_mtu = c->ctx->active_mtu;
    if (peer->mtu > 0 && (enum ibv_mtu)peer->mtu < eff_mtu) {
        eff_mtu = (enum ibv_mtu)peer->mtu;
    }
    if (peer->slot_size >= 256 && peer->slot_size < c->peer_slot_size) {
        c->peer_slot_size = peer->slot_size;
    }
    if (peer->rq_credits >= 8 && peer->rq_credits < c->remote_recv_credits) {
        c->remote_recv_credits = peer->rq_credits;
    }

    struct ibv_qp_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTR;
    attr.path_mtu = eff_mtu;
    attr.dest_qp_num = peer->qpn;
    attr.rq_psn = peer->psn;
    attr.max_dest_rd_atomic = 1;
    attr.min_rnr_timer = 12;
    attr.ah_attr.is_global = 1;
    attr.ah_attr.port_num = (uint8_t)c->ctx->port_num;
    attr.ah_attr.grh.sgid_index = (uint8_t)c->ctx->gid_idx;
    attr.ah_attr.grh.hop_limit = 64;
    memcpy(attr.ah_attr.grh.dgid.raw, peer->gid, 16);
    if (ibv_modify_qp(c->qp, &attr,
            IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
            IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0) {
        return -1;
    }

    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTS;
    attr.timeout = 12;
    attr.retry_cnt = 7;
    attr.rnr_retry = 7;
    attr.sq_psn = c->psn;
    attr.max_rd_atomic = 1;
    if (ibv_modify_qp(c->qp, &attr,
            IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
            IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
        return -1;
    }
    return 0;
}

void pm_rdma_conn_destroy(PmRdmaConn* c) {
    if (!c) return;
    if (c->qp) ibv_destroy_qp(c->qp);
    if (c->cq) ibv_destroy_cq(c->cq);
    if (c->ch) ibv_destroy_comp_channel(c->ch);
    if (c->mr) ibv_dereg_mr(c->mr);
    if (c->buf) free(c->buf);
    if (c->wake_efd >= 0) close(c->wake_efd);
    if (c->ctrl_fd >= 0) close(c->ctrl_fd);
    free(c);
}

uint32_t pm_rdma_conn_max_chunk_payload(const PmRdmaConn* c) {
    if (!c) return 0;
    uint32_t eff = c->slot_size < c->peer_slot_size ? c->slot_size : c->peer_slot_size;
    return eff > PM_RDMA_CHUNK_HDR_LEN ? (eff - PM_RDMA_CHUNK_HDR_LEN) : 0;
}

void pm_rdma_conn_wake(PmRdmaConn* c) {
    if (!c || c->wake_efd < 0) return;
    uint64_t one = 1;
    ssize_t r = write(c->wake_efd, &one, sizeof(one));
    (void)r;
}

int pm_rdma_conn_send_budget(const PmRdmaConn* c) {
    if (!c) return 0;
    uint32_t rc = c->remote_recv_credits > 2 ? (c->remote_recv_credits - 2) : 0;
    uint32_t sq = (PM_RDMA_SQ_DEPTH - 2 > c->sq_pending) ? (PM_RDMA_SQ_DEPTH - 2 - c->sq_pending) : 0;
    return (int)(rc < sq ? rc : sq);
}

static int stage_raw_send(
    PmRdmaConn* c,
    uint32_t total_len,
    uint16_t chunk_idx,
    uint16_t chunk_cnt,
    const uint8_t* payload,
    uint32_t payload_len
) {
    uint32_t max_pay = pm_rdma_conn_max_chunk_payload(c);
    if (payload_len > max_pay) return -1;
    if (c->remote_recv_credits == 0 || c->sq_pending >= PM_RDMA_SQ_DEPTH) return -1;

    uint32_t tidx = c->tx_cursor & (PM_RDMA_SQ_DEPTH - 1);
    c->tx_cursor++;
    uint8_t* dst = tx_slot(c, tidx);

    uint16_t ack = (uint16_t)(c->pending_credits_to_return > 65535U ? 65535U : c->pending_credits_to_return);
    c->pending_credits_to_return -= ack;

    RdmaChunkHdr hdr;
    hdr.total_len = total_len;
    hdr.chunk_idx = chunk_idx;
    hdr.chunk_cnt = chunk_cnt;
    hdr.credit_ack = ack;
    hdr.reserved = 0;
    memcpy(dst, &hdr, sizeof(hdr));
    if (payload_len > 0 && payload) {
        memcpy(dst + sizeof(hdr), payload, payload_len);
    }

    uint32_t wire_len = (uint32_t)sizeof(hdr) + payload_len;
    uint32_t k = c->tx_batch_cnt;
    c->tx_batch_sges[k].addr = (uintptr_t)dst;
    c->tx_batch_sges[k].length = wire_len;
    c->tx_batch_sges[k].lkey = c->mr->lkey;

    struct ibv_send_wr* wr = &c->tx_batch_wrs[k];
    memset(wr, 0, sizeof(*wr));
    wr->sg_list = &c->tx_batch_sges[k];
    wr->num_sge = 1;
    wr->opcode = IBV_WR_SEND;
    if (wire_len <= c->max_inline) {
        wr->send_flags |= IBV_SEND_INLINE;
    }

    c->remote_recv_credits--;
    c->sq_unsignaled++;
    c->sq_pending++;
    if (c->sq_unsignaled >= PM_RDMA_SIGNAL_MOD || c->sq_pending >= PM_RDMA_SQ_DEPTH - 8) {
        wr->send_flags |= IBV_SEND_SIGNALED;
        wr->wr_id = c->sq_unsignaled;
        c->sq_unsignaled = 0;
    }
    if (k > 0) {
        c->tx_batch_wrs[k - 1].next = wr;
    }
    c->tx_batch_cnt = k + 1;

    if (c->tx_batch_cnt >= PM_RDMA_TX_BATCH_MAX) {
        return pm_rdma_conn_flush_tx(c);
    }
    return 0;
}

int pm_rdma_conn_flush_tx(PmRdmaConn* c) {
    if (!c) return -1;
    if (c->tx_batch_cnt == 0) return 0;
    c->tx_batch_wrs[c->tx_batch_cnt - 1].next = NULL;
    struct ibv_send_wr* bad = NULL;
    int rc = ibv_post_send(c->qp, &c->tx_batch_wrs[0], &bad);
    c->tx_batch_cnt = 0;
    return rc == 0 ? 0 : -1;
}

int pm_rdma_conn_stage_chunk(
    PmRdmaConn* c,
    uint32_t total_len,
    uint16_t chunk_idx,
    uint16_t chunk_cnt,
    const uint8_t* payload,
    uint32_t payload_len
) {
    if (!c) return -1;
    return stage_raw_send(c, total_len, chunk_idx, chunk_cnt, payload, payload_len);
}

int pm_rdma_conn_maybe_flush_credits(PmRdmaConn* c, uint32_t threshold) {
    if (!c) return -1;
    if (c->pending_credits_to_return < threshold) return 0;
    if (c->remote_recv_credits == 0 || c->sq_pending >= PM_RDMA_SQ_DEPTH - 1) return 0;
    if (stage_raw_send(c, 0, 0, 0, NULL, 0) != 0) return -1;
    return pm_rdma_conn_flush_tx(c);
}

int pm_rdma_conn_poll(PmRdmaConn* c, PmRdmaChunkCb cb, void* cb_ctx) {
    if (!c) return -1;
    struct ibv_wc wcs[32];
    int n = ibv_poll_cq(c->cq, 32, wcs);
    if (n <= 0) return n;

    struct ibv_sge recv_sges[32];
    struct ibv_recv_wr recv_wrs[32];
    int n_repost = 0;
    uint32_t rx_lkey = c->mr->lkey;
    uint32_t rx_len = c->slot_size;

    for (int i = 0; i < n; ++i) {
        if (wcs[i].status != IBV_WC_SUCCESS) {
            return -1;
        }
        if (wcs[i].opcode == IBV_WC_SEND) {
            uint32_t done = (uint32_t)wcs[i].wr_id;
            c->sq_pending = (done <= c->sq_pending) ? (c->sq_pending - done) : 0;
        } else if (wcs[i].opcode == IBV_WC_RECV) {
            uint32_t ridx = (uint32_t)wcs[i].wr_id;
            uint32_t blen = wcs[i].byte_len;
            if (blen >= PM_RDMA_CHUNK_HDR_LEN) {
                const uint8_t* slot = rx_slot(c, ridx);
                RdmaChunkHdr hdr;
                memcpy(&hdr, slot, sizeof(hdr));
                c->remote_recv_credits += hdr.credit_ack;
                if (hdr.chunk_cnt > 0 && cb) {
                    cb(cb_ctx, hdr.total_len, hdr.chunk_idx, hdr.chunk_cnt,
                       slot + PM_RDMA_CHUNK_HDR_LEN, blen - PM_RDMA_CHUNK_HDR_LEN);
                }
            }
            recv_sges[n_repost].addr = (uintptr_t)rx_slot(c, ridx);
            recv_sges[n_repost].length = rx_len;
            recv_sges[n_repost].lkey = rx_lkey;
            recv_wrs[n_repost].wr_id = ridx;
            recv_wrs[n_repost].sg_list = &recv_sges[n_repost];
            recv_wrs[n_repost].num_sge = 1;
            recv_wrs[n_repost].next = NULL;
            if (n_repost > 0) recv_wrs[n_repost - 1].next = &recv_wrs[n_repost];
            n_repost++;
        }
    }

    if (n_repost > 0) {
        struct ibv_recv_wr* bad_r = NULL;
        if (ibv_post_recv(c->qp, &recv_wrs[0], &bad_r) != 0) return -1;
        c->pending_credits_to_return += (uint32_t)n_repost;
    }
    return n;
}

int pm_rdma_conn_arm_cq(PmRdmaConn* c) {
    if (!c) return -1;
    return ibv_req_notify_cq(c->cq, 0) == 0 ? 0 : -1;
}

static int fd_is_peer_closed(int fd) {
    if (fd < 0) return 1;
    struct pollfd pfd;
    pfd.fd = fd;
    pfd.events = POLLIN;
    pfd.revents = 0;
    int r = poll(&pfd, 1, 0);
    if (r > 0) {
        char b = 0;
        ssize_t n = recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK)) {
            return 1;
        }
    }
    return 0;
}

int pm_rdma_conn_ctrl_closed(PmRdmaConn* c) {
    return c ? fd_is_peer_closed(c->ctrl_fd) : 1;
}

int pm_rdma_conn_wait(PmRdmaConn* c, int timeout_ms) {
    if (!c) return -1;
    struct pollfd pfds[3];
    pfds[0].fd = c->ch->fd;     pfds[0].events = POLLIN; pfds[0].revents = 0;
    pfds[1].fd = c->wake_efd;   pfds[1].events = POLLIN; pfds[1].revents = 0;
    pfds[2].fd = c->ctrl_fd;    pfds[2].events = POLLIN; pfds[2].revents = 0;

    int pr = poll(pfds, 3, timeout_ms);
    if (pr < 0) return (errno == EINTR) ? 0 : -1;
    if (pr == 0) return 0;

    if (pfds[2].revents & (POLLIN | POLLHUP | POLLERR | POLLNVAL)) {
        if (fd_is_peer_closed(c->ctrl_fd)) return -1;
    }
    if (pfds[1].revents & POLLIN) {
        uint64_t val = 0;
        ssize_t r = read(c->wake_efd, &val, sizeof(val));
        (void)r;
    }
    if (pfds[0].revents & POLLIN) {
        struct ibv_cq* ev_cq = NULL;
        void* ev_ctx = NULL;
        while (ibv_get_cq_event(c->ch, &ev_cq, &ev_ctx) == 0) {
            ibv_ack_cq_events(ev_cq, 1);
        }
    }
    return 1;
}

/* ============================================================================
 * Standard IBV_QPT_UD O(1)-QP Reactor API (cross-vendor IB/RoCE)
 * 1 hardware UD QP per reactor thread serves arbitrarily many peers via ibv_ah.
 * ============================================================================ */
#define PM_RDMA_UD_SQ_DEPTH     1024U
#define PM_RDMA_UD_TX_BATCH_MAX 32U
#define PM_RDMA_UD_SIGNAL_MOD   16U

typedef struct __attribute__((packed)) UdChunkHdr {
    uint32_t peer_id;   /* receiver's local_peer_id for O(1) demux */
    uint32_t msg_id;    /* per-peer monotonic message ID */
    uint32_t total_len; /* total reassembled frame bytes */
    uint16_t chunk_idx; /* 0 .. chunk_cnt - 1 */
    uint16_t chunk_cnt; /* >= 1 */
} UdChunkHdr;

_Static_assert(sizeof(UdChunkHdr) == PM_RDMA_UD_CHUNK_HDR_LEN, "UdChunkHdr must be 16 bytes");
_Static_assert(sizeof(PmRdmaUdHandshake) == 40, "PmRdmaUdHandshake must be 40 bytes");

struct PmRdmaUdReactor {
    PmRdmaCtx* ctx;
    struct ibv_comp_channel* ch;
    struct ibv_cq* cq;
    struct ibv_qp* qp;
    uint32_t mtu_bytes;
    uint32_t max_inline;
    uint32_t rx_slots;
    uint32_t rx_stride;
    uint8_t* rx_buf;
    struct ibv_mr* rx_mr;

    uint32_t sq_depth;
    uint32_t tx_stride;
    uint8_t* tx_buf;
    struct ibv_mr* tx_mr;
    uint32_t tx_cursor;
    uint32_t sq_pending;
    uint32_t sq_unsignaled;

    struct ibv_sge     tx_batch_sges[PM_RDMA_UD_TX_BATCH_MAX];
    struct ibv_send_wr tx_batch_wrs[PM_RDMA_UD_TX_BATCH_MAX];
    uint32_t           tx_batch_cnt;

    int wake_efd;
    int epfd;
};

struct PmRdmaUdPeer {
    PmRdmaCtx* ctx;
    struct ibv_ah* ah;
    uint32_t remote_qpn;
    uint32_t local_peer_id;
    uint32_t remote_peer_id;
    uint32_t max_payload;
    int ctrl_fd;
};

static inline uint32_t mtu_enum_to_bytes(enum ibv_mtu m) {
    if ((int)m < 1) return 256U;
    if ((int)m > 5) return 4096U;
    return 256U << (uint32_t)((int)m - 1);
}

PmRdmaUdReactor* pm_rdma_ud_reactor_create(
    PmRdmaCtx* ctx,
    uint32_t cq_depth,
    uint32_t rx_slots
) {
    if (!ctx || cq_depth == 0 || rx_slots == 0) return NULL;

    struct ibv_device_attr dattr;
    uint32_t sq_depth = PM_RDMA_UD_SQ_DEPTH;
    if (ibv_query_device(ctx->ib_ctx, &dattr) == 0 && dattr.max_qp_wr > 0) {
        if (rx_slots > (uint32_t)dattr.max_qp_wr) rx_slots = (uint32_t)dattr.max_qp_wr;
        if (sq_depth > (uint32_t)dattr.max_qp_wr) sq_depth = (uint32_t)dattr.max_qp_wr;
    }

    PmRdmaUdReactor* r = (PmRdmaUdReactor*)calloc(1, sizeof(PmRdmaUdReactor));
    if (!r) return NULL;
    r->ctx = ctx;
    r->mtu_bytes = mtu_enum_to_bytes(ctx->active_mtu);
    r->rx_slots = rx_slots;
    r->rx_stride = (PM_RDMA_UD_GRH_LEN + r->mtu_bytes + 63U) & ~63U;
    r->sq_depth = sq_depth;
    r->tx_stride = (r->mtu_bytes + 63U) & ~63U;
    r->wake_efd = -1;
    r->epfd = -1;

    r->wake_efd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    if (r->wake_efd < 0) goto fail;

    r->epfd = epoll_create1(EPOLL_CLOEXEC);
    if (r->epfd < 0) goto fail;

    r->ch = ibv_create_comp_channel(ctx->ib_ctx);
    if (!r->ch) goto fail;
    int fl = fcntl(r->ch->fd, F_GETFL, 0);
    if (fl >= 0) fcntl(r->ch->fd, F_SETFL, fl | O_NONBLOCK);

    r->cq = ibv_create_cq(ctx->ib_ctx, (int)cq_depth, NULL, r->ch, 0);
    if (!r->cq) goto fail;

    struct ibv_qp_init_attr qa;
    memset(&qa, 0, sizeof(qa));
    qa.send_cq = r->cq;
    qa.recv_cq = r->cq;
    qa.qp_type = IBV_QPT_UD;
    qa.sq_sig_all = 0;
    qa.cap.max_send_wr = r->sq_depth;
    qa.cap.max_recv_wr = r->rx_slots;
    qa.cap.max_send_sge = 1;
    qa.cap.max_recv_sge = 1;
    qa.cap.max_inline_data = 256;
    r->qp = ibv_create_qp(ctx->pd, &qa);
    if (!r->qp) { qa.cap.max_inline_data = 128; r->qp = ibv_create_qp(ctx->pd, &qa); }
    if (!r->qp) { qa.cap.max_inline_data = 0;   r->qp = ibv_create_qp(ctx->pd, &qa); }
    if (!r->qp) goto fail;
    r->max_inline = qa.cap.max_inline_data;

    struct ibv_qp_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_INIT;
    attr.pkey_index = 0;
    attr.port_num = (uint8_t)ctx->port_num;
    attr.qkey = PM_RDMA_UD_QKEY;
    if (ibv_modify_qp(r->qp, &attr,
            IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_QKEY) != 0) {
        goto fail;
    }

    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTR;
    if (ibv_modify_qp(r->qp, &attr, IBV_QP_STATE) != 0) {
        goto fail;
    }

    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTS;
    attr.sq_psn = 0;
    if (ibv_modify_qp(r->qp, &attr, IBV_QP_STATE | IBV_QP_SQ_PSN) != 0) {
        goto fail;
    }

    size_t rx_bytes = (size_t)r->rx_slots * r->rx_stride;
    if (posix_memalign((void**)&r->rx_buf, 4096, rx_bytes) != 0) goto fail;
    memset(r->rx_buf, 0, rx_bytes);
    r->rx_mr = ibv_reg_mr(ctx->pd, r->rx_buf, rx_bytes, IBV_ACCESS_LOCAL_WRITE);
    if (!r->rx_mr) goto fail;

    size_t tx_bytes = (size_t)r->sq_depth * r->tx_stride;
    if (posix_memalign((void**)&r->tx_buf, 4096, tx_bytes) != 0) goto fail;
    memset(r->tx_buf, 0, tx_bytes);
    r->tx_mr = ibv_reg_mr(ctx->pd, r->tx_buf, tx_bytes, IBV_ACCESS_LOCAL_WRITE);
    if (!r->tx_mr) goto fail;

    /* Pre-post full RX ring onto this single shared UD QP. */
    struct ibv_sge sges[64];
    struct ibv_recv_wr wrs[64];
    uint32_t posted = 0;
    while (posted < r->rx_slots) {
        uint32_t batch = (r->rx_slots - posted > 64U) ? 64U : (r->rx_slots - posted);
        for (uint32_t i = 0; i < batch; ++i) {
            uint32_t idx = posted + i;
            sges[i].addr = (uintptr_t)(r->rx_buf + (size_t)idx * r->rx_stride);
            sges[i].length = r->rx_stride;
            sges[i].lkey = r->rx_mr->lkey;
            wrs[i].wr_id = PM_RDMA_WRID_RECV_FLAG | (uint64_t)idx;
            wrs[i].sg_list = &sges[i];
            wrs[i].num_sge = 1;
            wrs[i].next = (i + 1 < batch) ? &wrs[i + 1] : NULL;
        }
        struct ibv_recv_wr* bad = NULL;
        if (ibv_post_recv(r->qp, &wrs[0], &bad) != 0) goto fail;
        posted += batch;
    }

    struct epoll_event ev;
    memset(&ev, 0, sizeof(ev));
    ev.events = EPOLLIN;
    ev.data.u32 = PM_RDMA_EPOLL_TAG_CQ;
    if (epoll_ctl(r->epfd, EPOLL_CTL_ADD, r->ch->fd, &ev) != 0) goto fail;

    ev.events = EPOLLIN;
    ev.data.u32 = PM_RDMA_EPOLL_TAG_WAKE;
    if (epoll_ctl(r->epfd, EPOLL_CTL_ADD, r->wake_efd, &ev) != 0) goto fail;

    return r;

fail:
    pm_rdma_ud_reactor_destroy(r);
    return NULL;
}

void pm_rdma_ud_reactor_destroy(PmRdmaUdReactor* r) {
    if (!r) return;
    if (r->epfd >= 0) close(r->epfd);
    if (r->wake_efd >= 0) close(r->wake_efd);
    if (r->qp) ibv_destroy_qp(r->qp);
    if (r->tx_mr) ibv_dereg_mr(r->tx_mr);
    if (r->tx_buf) free(r->tx_buf);
    if (r->rx_mr) ibv_dereg_mr(r->rx_mr);
    if (r->rx_buf) free(r->rx_buf);
    if (r->cq) ibv_destroy_cq(r->cq);
    if (r->ch) ibv_destroy_comp_channel(r->ch);
    free(r);
}

void pm_rdma_ud_reactor_wake(PmRdmaUdReactor* r) {
    if (!r || r->wake_efd < 0) return;
    uint64_t one = 1;
    ssize_t w = write(r->wake_efd, &one, sizeof(one));
    (void)w;
}

void pm_rdma_ud_reactor_fill_handshake(
    const PmRdmaUdReactor* r,
    uint32_t local_peer_id,
    PmRdmaUdHandshake* out_hs
) {
    if (!r || !out_hs) return;
    memset(out_hs, 0, sizeof(*out_hs));
    out_hs->magic = htonl(PM_RDMA_UD_MAGIC_U32);
    out_hs->version = PM_RDMA_VERSION;
    out_hs->mtu = (uint16_t)r->ctx->active_mtu;
    out_hs->qpn = r->qp->qp_num;
    out_hs->peer_id = local_peer_id;
    memcpy(out_hs->gid, r->ctx->gid.raw, 16);
    out_hs->max_payload = r->mtu_bytes > PM_RDMA_UD_CHUNK_HDR_LEN
        ? (r->mtu_bytes - PM_RDMA_UD_CHUNK_HDR_LEN)
        : 0;
}

PmRdmaUdPeer* pm_rdma_ud_peer_create(
    PmRdmaUdReactor* r,
    int ctrl_fd,
    uint32_t local_peer_id,
    const PmRdmaUdHandshake* peer_hs
) {
    if (!r || !peer_hs) return NULL;
    struct ibv_ah_attr ah_attr;
    memset(&ah_attr, 0, sizeof(ah_attr));
    ah_attr.is_global = 1;
    ah_attr.port_num = (uint8_t)r->ctx->port_num;
    ah_attr.grh.sgid_index = (uint8_t)r->ctx->gid_idx;
    ah_attr.grh.hop_limit = 64;
    memcpy(ah_attr.grh.dgid.raw, peer_hs->gid, 16);

    struct ibv_ah* ah = ibv_create_ah(r->ctx->pd, &ah_attr);
    if (!ah) return NULL;

    PmRdmaUdPeer* p = (PmRdmaUdPeer*)calloc(1, sizeof(PmRdmaUdPeer));
    if (!p) {
        ibv_destroy_ah(ah);
        return NULL;
    }
    uint32_t peer_mtu = mtu_enum_to_bytes((enum ibv_mtu)peer_hs->mtu);
    uint32_t eff_mtu = r->mtu_bytes < peer_mtu ? r->mtu_bytes : peer_mtu;
    uint32_t max_pay = eff_mtu > PM_RDMA_UD_CHUNK_HDR_LEN
        ? (eff_mtu - PM_RDMA_UD_CHUNK_HDR_LEN)
        : 0;
    if (peer_hs->max_payload > 0 && peer_hs->max_payload < max_pay) {
        max_pay = peer_hs->max_payload;
    }

    p->ctx = r->ctx;
    p->ah = ah;
    p->remote_qpn = peer_hs->qpn;
    p->local_peer_id = local_peer_id;
    p->remote_peer_id = peer_hs->peer_id;
    p->max_payload = max_pay;
    p->ctrl_fd = ctrl_fd;
    return p;
}

void pm_rdma_ud_peer_destroy(PmRdmaUdPeer* peer) {
    if (!peer) return;
    if (peer->ah) ibv_destroy_ah(peer->ah);
    if (peer->ctrl_fd >= 0) close(peer->ctrl_fd);
    free(peer);
}

uint32_t pm_rdma_ud_peer_remote_qpn(const PmRdmaUdPeer* peer) {
    return peer ? peer->remote_qpn : 0;
}

uint32_t pm_rdma_ud_peer_max_chunk_payload(const PmRdmaUdPeer* peer) {
    return peer ? peer->max_payload : 0;
}

int pm_rdma_ud_peer_ctrl_closed(const PmRdmaUdPeer* peer) {
    return peer ? fd_is_peer_closed(peer->ctrl_fd) : 1;
}

int pm_rdma_ud_reactor_register_peer(PmRdmaUdReactor* r, PmRdmaUdPeer* peer) {
    if (!r || !peer) return -1;
    if (peer->ctrl_fd >= 0) {
        struct epoll_event ev;
        memset(&ev, 0, sizeof(ev));
        ev.events = EPOLLIN | EPOLLRDHUP | EPOLLHUP | EPOLLERR;
        ev.data.u32 = peer->local_peer_id;
        if (epoll_ctl(r->epfd, EPOLL_CTL_ADD, peer->ctrl_fd, &ev) != 0) {
            return -1;
        }
    }
    return 0;
}

void pm_rdma_ud_reactor_unregister_peer(PmRdmaUdReactor* r, PmRdmaUdPeer* peer) {
    if (!r || !peer) return;
    if (peer->ctrl_fd >= 0) {
        epoll_ctl(r->epfd, EPOLL_CTL_DEL, peer->ctrl_fd, NULL);
    }
}

int pm_rdma_ud_reactor_send_budget(const PmRdmaUdReactor* r) {
    if (!r) return 0;
    return (r->sq_depth > r->sq_pending + 2U)
        ? (int)(r->sq_depth - r->sq_pending - 2U)
        : 0;
}

int pm_rdma_ud_reactor_flush_tx(PmRdmaUdReactor* r) {
    if (!r) return -1;
    if (r->tx_batch_cnt == 0) return 0;
    r->tx_batch_wrs[r->tx_batch_cnt - 1].next = NULL;
    struct ibv_send_wr* bad = NULL;
    int rc = ibv_post_send(r->qp, &r->tx_batch_wrs[0], &bad);
    r->tx_batch_cnt = 0;
    return rc == 0 ? 0 : -1;
}

int pm_rdma_ud_reactor_stage_chunk(
    PmRdmaUdReactor* r,
    PmRdmaUdPeer* peer,
    uint32_t msg_id,
    uint32_t total_len,
    uint16_t chunk_idx,
    uint16_t chunk_cnt,
    const uint8_t* payload,
    uint32_t payload_len
) {
    if (!r || !peer || !peer->ah) return -1;
    if (payload_len > peer->max_payload) return -1;
    if (r->sq_pending >= r->sq_depth) return -1;

    uint32_t tidx = r->tx_cursor % r->sq_depth;
    r->tx_cursor++;
    uint8_t* dst = r->tx_buf + (size_t)tidx * r->tx_stride;

    UdChunkHdr hdr;
    hdr.peer_id = peer->remote_peer_id;
    hdr.msg_id = msg_id;
    hdr.total_len = total_len;
    hdr.chunk_idx = chunk_idx;
    hdr.chunk_cnt = chunk_cnt;
    memcpy(dst, &hdr, sizeof(hdr));
    if (payload_len > 0 && payload) {
        memcpy(dst + sizeof(hdr), payload, payload_len);
    }

    uint32_t wire_len = (uint32_t)sizeof(hdr) + payload_len;
    uint32_t k = r->tx_batch_cnt;
    r->tx_batch_sges[k].addr = (uintptr_t)dst;
    r->tx_batch_sges[k].length = wire_len;
    r->tx_batch_sges[k].lkey = r->tx_mr->lkey;

    struct ibv_send_wr* wr = &r->tx_batch_wrs[k];
    memset(wr, 0, sizeof(*wr));
    wr->sg_list = &r->tx_batch_sges[k];
    wr->num_sge = 1;
    wr->opcode = IBV_WR_SEND;
    wr->wr.ud.ah = peer->ah;
    wr->wr.ud.remote_qpn = peer->remote_qpn;
    wr->wr.ud.remote_qkey = PM_RDMA_UD_QKEY;
    if (wire_len <= r->max_inline) {
        wr->send_flags |= IBV_SEND_INLINE;
    }

    r->sq_unsignaled++;
    r->sq_pending++;
    if (r->sq_unsignaled >= PM_RDMA_UD_SIGNAL_MOD || r->sq_pending >= r->sq_depth - 16U) {
        wr->send_flags |= IBV_SEND_SIGNALED;
        wr->wr_id = r->sq_unsignaled;
        r->sq_unsignaled = 0;
    }
    if (k > 0) {
        r->tx_batch_wrs[k - 1].next = wr;
    }
    r->tx_batch_cnt = k + 1;

    if (r->tx_batch_cnt >= PM_RDMA_UD_TX_BATCH_MAX) {
        return pm_rdma_ud_reactor_flush_tx(r);
    }
    return 0;
}

int pm_rdma_ud_reactor_poll(
    PmRdmaUdReactor* r,
    PmRdmaUdChunkCb on_chunk,
    PmRdmaUdSendDoneCb on_send_done,
    void* cb_ctx
) {
    if (!r) return -1;
    struct ibv_wc wcs[64];
    int n = ibv_poll_cq(r->cq, 64, wcs);
    if (n <= 0) return n;

    struct ibv_sge rx_sges[64];
    struct ibv_recv_wr rx_wrs[64];
    int n_repost = 0;
    int any_send_done = 0;

    for (int i = 0; i < n; ++i) {
        int is_recv_wr = (wcs[i].wr_id & PM_RDMA_WRID_RECV_FLAG) != 0;
        uint32_t ridx = (uint32_t)(wcs[i].wr_id & ~PM_RDMA_WRID_RECV_FLAG);

        if (is_recv_wr) {
            if (wcs[i].status == IBV_WC_SUCCESS
                && wcs[i].byte_len >= PM_RDMA_UD_GRH_LEN + PM_RDMA_UD_CHUNK_HDR_LEN
                && ridx < r->rx_slots
                && on_chunk) {
                const uint8_t* pkt = r->rx_buf + (size_t)ridx * r->rx_stride + PM_RDMA_UD_GRH_LEN;
                uint32_t pkt_len = wcs[i].byte_len - PM_RDMA_UD_GRH_LEN;
                UdChunkHdr hdr;
                memcpy(&hdr, pkt, sizeof(hdr));
                if (hdr.chunk_cnt > 0) {
                    on_chunk(cb_ctx, hdr.peer_id, wcs[i].src_qp, hdr.msg_id,
                             hdr.total_len, hdr.chunk_idx, hdr.chunk_cnt,
                             pkt + PM_RDMA_UD_CHUNK_HDR_LEN,
                             pkt_len - PM_RDMA_UD_CHUNK_HDR_LEN);
                }
            }
            if (ridx < r->rx_slots) {
                rx_sges[n_repost].addr = (uintptr_t)(r->rx_buf + (size_t)ridx * r->rx_stride);
                rx_sges[n_repost].length = r->rx_stride;
                rx_sges[n_repost].lkey = r->rx_mr->lkey;
                rx_wrs[n_repost].wr_id = PM_RDMA_WRID_RECV_FLAG | (uint64_t)ridx;
                rx_wrs[n_repost].sg_list = &rx_sges[n_repost];
                rx_wrs[n_repost].num_sge = 1;
                rx_wrs[n_repost].next = NULL;
                if (n_repost > 0) rx_wrs[n_repost - 1].next = &rx_wrs[n_repost];
                n_repost++;
            }
        } else {
            uint32_t done = (uint32_t)wcs[i].wr_id;
            r->sq_pending = (done <= r->sq_pending) ? (r->sq_pending - done) : 0;
            any_send_done = 1;
        }
    }

    if (n_repost > 0) {
        struct ibv_recv_wr* bad_r = NULL;
        if (ibv_post_recv(r->qp, &rx_wrs[0], &bad_r) != 0) {
            return -1;
        }
    }
    if (any_send_done && on_send_done) {
        on_send_done(cb_ctx);
    }
    return n;
}

int pm_rdma_ud_reactor_arm_cq(PmRdmaUdReactor* r) {
    if (!r) return -1;
    return ibv_req_notify_cq(r->cq, 0) == 0 ? 0 : -1;
}

int pm_rdma_ud_reactor_wait(
    PmRdmaUdReactor* r,
    int timeout_ms,
    uint32_t* maybe_closed_peers,
    int max_closed,
    int* out_closed_cnt
) {
    if (!r) return -1;
    if (out_closed_cnt) *out_closed_cnt = 0;

    struct epoll_event evs[32];
    int n = epoll_wait(r->epfd, evs, 32, timeout_ms);
    if (n < 0) {
        return (errno == EINTR) ? 0 : -1;
    }
    if (n == 0) return 0;

    int closed = 0;
    for (int i = 0; i < n; ++i) {
        uint32_t tag = evs[i].data.u32;
        if (tag == PM_RDMA_EPOLL_TAG_CQ) {
            struct ibv_cq* ev_cq = NULL;
            void* ev_ctx = NULL;
            while (ibv_get_cq_event(r->ch, &ev_cq, &ev_ctx) == 0) {
                ibv_ack_cq_events(ev_cq, 1);
            }
        } else if (tag == PM_RDMA_EPOLL_TAG_WAKE) {
            uint64_t val = 0;
            ssize_t rd = read(r->wake_efd, &val, sizeof(val));
            (void)rd;
        } else {
            if (maybe_closed_peers && closed < max_closed) {
                maybe_closed_peers[closed++] = tag;
            }
        }
    }
    if (out_closed_cnt) *out_closed_cnt = closed;
    return 1;
}

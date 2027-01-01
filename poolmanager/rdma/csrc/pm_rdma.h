#ifndef PM_RDMA_H
#define PM_RDMA_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PM_RDMA_MAGIC_U32         0x52444D41U /* "RDMA" big-endian (Raft internal RC) */
#define PM_RDMA_UD_MAGIC_U32      0x524D5544U /* "RMUD" big-endian (Client business UD) */
#define PM_RDMA_VERSION           1U
#define PM_RDMA_CHUNK_HDR_LEN     12U
#define PM_RDMA_UD_CHUNK_HDR_LEN  16U
#define PM_RDMA_UD_GRH_LEN        40U
#define PM_RDMA_UD_QKEY           0x11111111U
#define PM_RDMA_RAFT_SLOT_SIZE    32768U
#define PM_RDMA_RQ_DEPTH          128U
#define PM_RDMA_SQ_DEPTH          128U

typedef struct PmRdmaCtx PmRdmaCtx;
typedef struct PmRdmaConn PmRdmaConn;
typedef struct PmRdmaUdReactor PmRdmaUdReactor;
typedef struct PmRdmaUdPeer PmRdmaUdPeer;

/* Fixed-size 40-byte wire handshake exchanged over the TCP port (:19527) for UD. */
typedef struct __attribute__((packed)) PmRdmaUdHandshake {
    uint32_t magic;       /* big-endian "RMUD" */
    uint16_t version;     /* little-endian PM_RDMA_VERSION */
    uint16_t mtu;         /* ibv_mtu enum value */
    uint32_t qpn;         /* sender's single UD QP number */
    uint32_t peer_id;     /* sender's local peer_id for this logical connection */
    uint8_t  gid[16];     /* RoCEv2 GID */
    uint32_t max_payload; /* sender's max UD payload bytes (mtu - 16) */
    uint32_t reserved;
} PmRdmaUdHandshake;

/* Fixed-size 40-byte wire handshake exchanged over the Raft TCP port (:19528) for RC. */
typedef struct __attribute__((packed)) PmRdmaHandshake {
    uint32_t magic;      /* big-endian "RDMA" */
    uint16_t version;    /* little-endian PM_RDMA_VERSION */
    uint16_t mtu;        /* ibv_mtu enum value */
    uint32_t qpn;        /* queue pair number */
    uint32_t psn;        /* initial packet sequence number */
    uint8_t  gid[16];    /* RoCEv2 GID */
    uint32_t slot_size;  /* max bytes per RDMA SEND/RECV slot */
    uint32_t rq_credits; /* initial recv credits granted to peer */
} PmRdmaHandshake;

/* Callback for dedicated-QP RC mode (Raft internal replication). */
typedef void (*PmRdmaChunkCb)(
    void* ctx,
    uint32_t total_len,
    uint16_t chunk_idx,
    uint16_t chunk_cnt,
    const uint8_t* payload,
    uint32_t payload_len
);

/* ---- Shared Context ---- */
PmRdmaCtx* pm_rdma_ctx_open(
    const char* dev_name,
    int port_num,
    int gid_idx,
    uint32_t bind_ipv4_be,
    char* resolved_info_buf,
    size_t resolved_info_len
);
void pm_rdma_ctx_close(PmRdmaCtx* ctx);

/* ---- Dedicated-QP RC Connection API (Raft internal replication :19528) ---- */
PmRdmaConn* pm_rdma_conn_create(
    PmRdmaCtx* ctx,
    int ctrl_fd,
    uint32_t seed,
    uint32_t slot_size,
    PmRdmaHandshake* out_hs
);

int pm_rdma_conn_connect(PmRdmaConn* conn, const PmRdmaHandshake* peer_hs);
void pm_rdma_conn_destroy(PmRdmaConn* conn);
uint32_t pm_rdma_conn_max_chunk_payload(const PmRdmaConn* conn);
void pm_rdma_conn_wake(PmRdmaConn* conn);
int pm_rdma_conn_send_budget(const PmRdmaConn* conn);
/* Stage a chunk into the per-QP linked-list WR batch (auto-flushes at 32 WRs). */
int pm_rdma_conn_stage_chunk(
    PmRdmaConn* conn,
    uint32_t total_len,
    uint16_t chunk_idx,
    uint16_t chunk_cnt,
    const uint8_t* payload,
    uint32_t payload_len
);
/* Submit all staged chunks on this QP in ONE single ibv_post_send MMIO doorbell. */
int pm_rdma_conn_flush_tx(PmRdmaConn* conn);
int pm_rdma_conn_maybe_flush_credits(PmRdmaConn* conn, uint32_t threshold);
int pm_rdma_conn_poll(PmRdmaConn* conn, PmRdmaChunkCb cb, void* cb_ctx);
int pm_rdma_conn_arm_cq(PmRdmaConn* conn);
int pm_rdma_conn_wait(PmRdmaConn* conn, int timeout_ms);
int pm_rdma_conn_ctrl_closed(PmRdmaConn* conn);

/* ---- Standard IBV_QPT_UD O(1)-QP Reactor API (cross-vendor IB/RoCE) ---- */
typedef void (*PmRdmaUdChunkCb)(
    void* ctx,
    uint32_t local_peer_id,
    uint32_t src_qpn,
    uint32_t msg_id,
    uint32_t total_len,
    uint16_t chunk_idx,
    uint16_t chunk_cnt,
    const uint8_t* payload,
    uint32_t payload_len
);

typedef void (*PmRdmaUdSendDoneCb)(void* ctx);

PmRdmaUdReactor* pm_rdma_ud_reactor_create(
    PmRdmaCtx* ctx,
    uint32_t cq_depth,
    uint32_t rx_slots
);
void pm_rdma_ud_reactor_destroy(PmRdmaUdReactor* r);
void pm_rdma_ud_reactor_wake(PmRdmaUdReactor* r);
void pm_rdma_ud_reactor_fill_handshake(
    const PmRdmaUdReactor* r,
    uint32_t local_peer_id,
    PmRdmaUdHandshake* out_hs
);

/* Create lightweight ibv_ah peer handle (ZERO hardware QP, ZERO MR). Thread-safe wrt reactor. */
PmRdmaUdPeer* pm_rdma_ud_peer_create(
    PmRdmaUdReactor* r,
    int ctrl_fd,
    uint32_t local_peer_id,
    const PmRdmaUdHandshake* peer_hs
);
void pm_rdma_ud_peer_destroy(PmRdmaUdPeer* peer);
uint32_t pm_rdma_ud_peer_remote_qpn(const PmRdmaUdPeer* peer);
uint32_t pm_rdma_ud_peer_max_chunk_payload(const PmRdmaUdPeer* peer);
int pm_rdma_ud_peer_ctrl_closed(const PmRdmaUdPeer* peer);

/* Reactor-thread only registration/unregistration of ctrl_fd into epoll. */
int pm_rdma_ud_reactor_register_peer(PmRdmaUdReactor* r, PmRdmaUdPeer* peer);
void pm_rdma_ud_reactor_unregister_peer(PmRdmaUdReactor* r, PmRdmaUdPeer* peer);

int pm_rdma_ud_reactor_send_budget(const PmRdmaUdReactor* r);
int pm_rdma_ud_reactor_stage_chunk(
    PmRdmaUdReactor* r,
    PmRdmaUdPeer* peer,
    uint32_t msg_id,
    uint32_t total_len,
    uint16_t chunk_idx,
    uint16_t chunk_cnt,
    const uint8_t* payload,
    uint32_t payload_len
);
int pm_rdma_ud_reactor_flush_tx(PmRdmaUdReactor* r);
int pm_rdma_ud_reactor_poll(
    PmRdmaUdReactor* r,
    PmRdmaUdChunkCb on_chunk,
    PmRdmaUdSendDoneCb on_send_done,
    void* cb_ctx
);
int pm_rdma_ud_reactor_arm_cq(PmRdmaUdReactor* r);
int pm_rdma_ud_reactor_wait(
    PmRdmaUdReactor* r,
    int timeout_ms,
    uint32_t* maybe_closed_peers,
    int max_closed,
    int* out_closed_cnt
);

#ifdef __cplusplus
}
#endif

#endif /* PM_RDMA_H */

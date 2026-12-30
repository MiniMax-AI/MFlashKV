#pragma once
#include "target_uapi.h"

struct mflashkv_local_ipc { __u8 gpu_uuid[16], ipc_handle[64]; };
struct mflashkv_local_hbm { struct mflashkv_hbm_request target; struct mflashkv_local_ipc ipc; };
#define MFLASHKV_SHARED_SQ_IO 1U
#define MFLASHKV_SHARED_CQ_IO 2U
/* Linux indexes requests by CID[11:0]. Reserve the upper half for Shared. */
#define MFLASHKV_SHARED_CID_BASE 0x800U
struct mflashkv_shared_queue {
    __u32 sq_tail, cq_head, cq_phase, flags;
    __u64 partition_start; /* CLAIM only, in 4 KiB blocks from the start of the namespace */
};
struct mflashkv_local_claim {
    struct mflashkv_request target;
    union {
        struct mflashkv_local_ipc ipc;
        struct mflashkv_shared_queue shared;
    };
};

#define MFLASHKV_LOCAL_CLAIM   _IOC(_IOC_READ | _IOC_WRITE, 'G', 7, 0)
#define MFLASHKV_LOCAL_SET_HBM _IOW('G', 8, struct mflashkv_local_hbm)
/* Same buffer as CLAIM. QUERY returns geometry and the HBM owner's GPU UUID.
 * Only CLAIM consumes the QID and exports its IPC handle. */
#define MFLASHKV_LOCAL_QUERY   _IOC(_IOC_READ | _IOC_WRITE, 'G', 9, 0)
#define MFLASHKV_LOCAL_RETURN  _IOW('G', 10, struct mflashkv_shared_queue)
#define MFLASHKV_LOCAL_CANCEL  _IO('G', 11) /* setup failed before publishing the link */
/* File offsets for the claimed QID. sqdb/cqdb.addr are offsets into the
 * doorbell mapping and sqdb.bytes is its length. DATA maps the whole DRAM slot pool. */
#define MFLASHKV_LOCAL_DB_OFFSET    0U
#define MFLASHKV_LOCAL_QUEUE_OFFSET MFLASHKV_DATA_CHUNK_BYTES
#define MFLASHKV_LOCAL_DATA_OFFSET  (2U * MFLASHKV_DATA_CHUNK_BYTES)
#define MFLASHKV_LOCAL_CQ_OFFSET    (MFLASHKV_LOCAL_DATA_OFFSET + MFLASHKV_DATA_BYTES(MFLASHKV_DEPTH))
#define MFLASHKV_LOCAL_RETIRED      4U

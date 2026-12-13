#pragma once
/*
 * Endpoint format shared by the EFA initiator (mflashkv::efa) and the
 * userspace EFA target (target/efa). Independent of the kernel-module ABI.
 *
 * Per wave the initiator RDMA-writes one 64-byte command record per request
 * into the target's command ring, at the request's SQ position. A record is
 * the NVMe read/write SQE plus its route in fields a 4 KiB read or write
 * without metadata or protection information does not use:
 *   CDW2-3  route address (initiator virtual address)
 *   CDW4    route key (initiator rkey)
 *   CDW5    data slot used by the command
 *   CDW15   CID again in bits 15:0
 * The target relay consumes records in order once both CID copies match the
 * expected CID (SRD may deliver a multi-record write in any order; a record
 * is one 64-byte aligned line), clears those fields, writes the SQE into the
 * NVMe SQ and rings the doorbell. When the command completes, it RDMA-writes
 * the result to the route with immediate data (cid | nvme_status << 16): for
 * a successful read, the 4 KiB slot to the caller's buffer; otherwise 4 bytes
 * to the route address. The initiator observes completions on its local
 * receive CQ only.
 *
 * Each side picks a random QKEY for its own QP and publishes it in its
 * endpoint; the peer sends with that QKEY, and the NIC drops anything else.
 */
#include <linux/types.h>
#include "target_uapi.h"

#define MFLASHKV_EFA_ABI 3

struct mflashkv_efa_command {
    __u8 opcode, flags;
    __u16 cid;
    __u32 nsid;
    __u64 route_addr; /* CDW2-3 */
    __u32 route_key;  /* CDW4 */
    __u32 slot;       /* CDW5 */
    __u64 prp1, prp2;
    __u32 cdw10, cdw11, cdw12, cdw13, cdw14;
    __u16 cid_check, cdw15_hi; /* CDW15 */
};
struct mflashkv_efa_endpoint {
    __u32 abi, qpn;
    __u8 gid[16];
    /* Target side: command ring (depth x 64 bytes) and 4 KiB data slots. */
    struct mflashkv_region cmd, data;
    /* SSD DMA addresses of the data slots. */
    __u64 data_dma[MFLASHKV_DEPTH], ns_blocks;
    __u32 lba_bytes, qid, depth, nsid;
    __u32 qkey; /* QKEY of the sender's QP; nonzero, bit 31 clear */
    __u32 reserved;
};

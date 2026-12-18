#pragma once
#include <linux/types.h>
#include <linux/ioctl.h>
#define MFLASHKV_ABI 7
/* RDMA path MTU in bytes. PREPARE offers a maximum; CONNECT returns the selection. */
static inline int mflashkv_valid_path_mtu(__u32 bytes)
{
    return bytes >= 256 && bytes <= 4096 && !(bytes & (bytes - 1));
}
static inline int mflashkv_valid_block_bytes(__u32 bytes)
{
    return bytes == 4096U || bytes == 8192U;
}
#define MFLASHKV_MAX_TARGETS 8
#define MFLASHKV_QPS 160
/* Largest actual queue depth (256, 512, 1024 or 2048 per QID); the endpoint
 * carries one slot DMA address per entry of the largest depth. */
#define MFLASHKV_DEPTH 2048
/* DRAM payload pools are allocated in chunks of at most this many bytes.
 * 1 MiB is an exact multiple of both 4 KiB and 8 KiB slots, so every 8 KiB
 * DRAM slot is physically contiguous and PRP2 == PRP1 + 4096 holds. */
#define MFLASHKV_DATA_CHUNK_BYTES (1024U * 1024U)
#define MFLASHKV_MAX_BLOCK_BYTES 8192U
#define MFLASHKV_SQ_BYTES (MFLASHKV_DEPTH * 64U)
#define MFLASHKV_CQ_BYTES (MFLASHKV_DEPTH * 16U)
#define MFLASHKV_QUEUE_BYTES (MFLASHKV_SQ_BYTES + MFLASHKV_CQ_BYTES)
#define MFLASHKV_DATA_BYTES (MFLASHKV_DEPTH * 4096U)
#define MFLASHKV_MAX_DATA_BYTES (MFLASHKV_DEPTH * MFLASHKV_MAX_BLOCK_BYTES)
#define MFLASHKV_HBM_BYTES (MFLASHKV_QUEUE_BYTES + MFLASHKV_DATA_BYTES)
#define MFLASHKV_HBM_PAGES (MFLASHKV_HBM_BYTES / 4096U)
/* Snapshot only: a connected QP may fail immediately after QUERY returns. */
enum mflashkv_target_state {
    MFLASHKV_NVME_READY=0, MFLASHKV_PREPARED=1, MFLASHKV_CONNECTED=2, MFLASHKV_FAULTED=3
};
struct mflashkv_region { __u64 addr; __u32 rkey, bytes; };
enum mflashkv_buffer_kind { MFLASHKV_BUFFER_DRAM=0, MFLASHKV_BUFFER_HBM=1 };
struct mflashkv_endpoint {
    __u32 abi, qpn;
    __u8 gid[16];
    struct mflashkv_region sq, cq, data, sqdb, cqdb;
    /* SSD DMA addresses, not CUDA pointers or RNIC IOVAs. */
    __u64 data_dma[MFLASHKV_DEPTH], ns_blocks;
    __u32 lba_bytes, db_stride;
    __u32 qid, depth, buffer_slots, nsid;
    __u32 buffer_kind, path_mtu;
    /* Native InfiniBand destination LID and RDMA link layer (0 if unspecified). */
    __u16 lid, link_layer;
    __u32 block_bytes;
};
/* Validate a prepared verbs data MR. HBM allocation size is independent of
 * queue depth. An unspecified block size denotes only the 4 KiB default. */
static inline int mflashkv_endpoint_block_bytes(const struct mflashkv_endpoint *ep)
{
    __u32 bytes;
    if (!ep || !ep->buffer_slots || ep->buffer_slots > MFLASHKV_DEPTH)
        return 0;
    bytes = ep->block_bytes ? ep->block_bytes : 4096U;
    if (!mflashkv_valid_block_bytes(bytes))
        return 0;
    if (ep->buffer_kind == MFLASHKV_BUFFER_DRAM)
        return ep->data.bytes == ep->buffer_slots * bytes ? (int)bytes : 0;
    if (ep->buffer_kind == MFLASHKV_BUFFER_HBM && bytes == 4096U &&
        ep->data.bytes >= ep->buffer_slots * bytes)
        return 4096;
    return 0;
}
struct mflashkv_hbm_request {
    __u32 index, qid;
    __s32 dma_buf_fd;
    __u32 reserved;
};
struct mflashkv_request {
    __u32 index, qid, state, registered_mrs;
    __u32 setup_wrs, created_qps, initialized_qps, reserved;
    struct mflashkv_endpoint endpoint;
};
/* Endpoint requests exceed the 14-bit ioctl size field. Give each new layout
 * distinct command numbers so an older buffer cannot be copied at the new size. */
#define MFLASHKV_QUERY   _IOC(_IOC_READ | _IOC_WRITE, 'G', 0x11, 0)
#define MFLASHKV_PREPARE _IOC(_IOC_READ | _IOC_WRITE, 'G', 0x12, 0)
#define MFLASHKV_CONNECT _IOC(_IOC_READ | _IOC_WRITE, 'G', 0x13, 0)
#define MFLASHKV_STOP    _IOC(_IOC_WRITE, 'G', 0x14, 0)
#define MFLASHKV_SET_HBM _IOW('G', 5, struct mflashkv_hbm_request)

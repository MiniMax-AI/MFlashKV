#pragma once
#include "mflashkv/target_uapi.h"

/* Reserve QIDs with local_qids=1,2,... at module load. PREPARE imports one
 * dedicated, zeroed MFLASHKV_HBM_BYTES GPU DMA-BUF (SQ offset 0, CQ offset
 * MFLASHKV_SQ_BYTES, payload offset MFLASHKV_QUEUE_BYTES). Synchronize GPU
 * initialization first. Use MFLASHKV_QUERY on the same open file for the
 * endpoint including data_dma[]; sqdb.addr/cqdb.addr are byte offsets into
 * the SSD's PCI resource0, NOT pointers. Trusted clients must register the
 * doorbell page(s) themselves and only ring their own QID. Stop GPU work,
 * drain completions and unregister doorbells before RELEASE or close.
 * RELEASE uses index and qid only (reserved must be zero). Admin failures
 * quarantine the mapping until a coordinated controller-wide STOP.
 */
/* MUSA may map only the first 8 MiB of a partial export. Export the
 * entire dedicated allocation; the SSD still uses only MFLASHKV_HBM_BYTES. */
#define MFLASHKV_LOCAL_PADDED_BYTES (16U << 20)
#define MFLASHKV_LOCAL_PREPARE _IOW('G', 7, struct mflashkv_hbm_request)
#define MFLASHKV_LOCAL_RELEASE _IOW('G', 9, struct mflashkv_hbm_request)

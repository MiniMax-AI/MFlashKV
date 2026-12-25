#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct PmClientHandle PmClientHandle;

typedef enum PmStatus {
    PM_OK                = 0,
    PM_ERR_INVALID_ARG   = -1,
    PM_ERR_TIMEOUT       = -2,
    PM_ERR_DISCONNECTED  = -3,
    PM_ERR_BUF_TOO_SMALL = -4,
    PM_ERR_SERVER        = -5,
    PM_ERR_DECODE        = -6,
    /* The owner does not hold the total that `target_total` was built on. Retrying the
     * same request cannot help: re-attach the owner or release it. */
    PM_ERR_OWNER_MISMATCH = -7,
    PM_ERR_INTERNAL      = -99,
} PmStatus;

/*
 * 32-byte naturally aligned POD descriptor.
 * Can be written directly into pinned host memory and copied via cudaMemcpyAsync to GPU HBM.
 */
typedef struct __attribute__((aligned(8))) PmExtentDesc {
    uint64_t base_stripe_idx;
    uint64_t generation;
    uint64_t rolling_hash;
    uint32_t stripe_group_id;
    uint32_t valid_subblocks;
} PmExtentDesc;

#ifdef __cplusplus
static_assert(sizeof(PmExtentDesc) == 32, "PmExtentDesc must be 32 bytes");
#endif

/*
 * One allocation item inside a batch request.
 *
 * Allocation is idempotent per owner. Each item adds `count` extents and states the
 * owner's total once it is applied (`target_total` = total the caller holds + `count`).
 * An owner has one writer with at most one unconfirmed request, and every retry resends
 * the same `count` and `target_total`: the server then returns the extents of that grow
 * instead of allocating again. After a timeout the caller may repeat the item unchanged.
 */
typedef struct PmAllocItem {
    const char* owner_id;
    uint32_t count;
    uint32_t preferred_group_id;
    uint64_t ttl_sec;
    uint64_t target_total;
} PmAllocItem;

/*
 * Server Push callback (invoked on Rust background I/O thread when frame wire_id == 0 arrives).
 * `push_req_id` carries the server-assigned audit ID of this broadcast event.
 * Do NOT invoke blocking pm_client_* calls inside this callback.
 */
typedef void (*PmPushCallback)(
    void* user_ctx,
    uint16_t op,
    uint64_t push_req_id,
    uint64_t config_version,
    const char* reason_ptr,
    size_t reason_len
);

/*
 * Async completion callback for non-blocking pipelined batch allocation calls.
 * `req_id` echoes the effective request ID; `total_written` is total extents written to `out_buf`.
 */
typedef void (*PmBatchAllocDoneCallback)(
    void* cb_ctx,
    uint64_t req_id,
    int32_t status,
    uint32_t total_written
);

/*
 * Create a multiplexed PmClient handle with an embedded Tokio runtime.
 * - addr: single "host:port" or comma-separated Raft cluster endpoints
 *         (e.g. "10.111.39.14:19527,10.111.39.15:19527,10.111.39.16:19527")
 * - num_conns: TCP connections in pool (1 = single-connection multiplexing; >1 for multi-conn sharding)
 * - worker_threads: Tokio I/O threads (e.g., 2)
 * - heartbeat_ms: background ping & reconnect interval in milliseconds (e.g., 2000)
 */
int32_t pm_client_create(
    const char* addr,
    const char* node_id,
    uint32_t num_conns,
    uint32_t worker_threads,
    uint32_t heartbeat_ms,
    PmPushCallback push_cb,
    void* user_ctx,
    PmClientHandle** out_handle
);

void pm_client_destroy(PmClientHandle* handle);

/*
 * Fast heartbeat (`OP_PING`) & server config_version query: the serving node answers from
 * its local view without a quorum round trip, so `*out_server_version` is NOT quorum-confirmed.
 * - req_id: caller trace/audit ID (pass 0 to auto-generate a unique ID).
 */
int32_t pm_client_ping(
    PmClientHandle* handle,
    uint64_t req_id,
    uint32_t timeout_ms,
    uint64_t* out_server_version
);

/*
 * Strong heartbeat (`OP_QUORUM_PING`): the shard 0 leader confirms a quorum before replying,
 * so `*out_server_version` is shard 0's quorum-confirmed configuration. Only shard 0 carries
 * that guarantee; the routing hints of the reply stay observations. Uses the same shard 0
 * discovery / leader redirect / failover retry as every other RPC.
 * - req_id: caller trace/audit ID (pass 0 to auto-generate a unique ID).
 */
int32_t pm_client_quorum_ping(
    PmClientHandle* handle,
    uint64_t req_id,
    uint32_t timeout_ms,
    uint64_t* out_server_version
);

/*
 * Synchronous batch extent allocation interface:
 * Allocates extents for `num_items` items in a single RPC. See PmAllocItem for the
 * per-owner contract that makes a retry return the same extents.
 * Results are flattened in exact `items[0..num_items)` order into caller's `out_buf`
 * (`out_cap` must be >= sum of `items[i].count`), achieving zero cross-FFI malloc
 * and allowing one single `cudaMemcpyAsync` to upload the whole batch to GPU HBM.
 */
int32_t pm_client_batch_alloc_extents(
    PmClientHandle* handle,
    uint64_t req_id,
    const PmAllocItem* items,
    uint32_t num_items,
    uint32_t timeout_ms,
    PmExtentDesc* out_buf,
    uint32_t out_cap,
    uint32_t* out_total_written
);

/*
 * Asynchronous pipelined variant of `pm_client_batch_alloc_extents`.
 * `items` is copied during submission; caller must keep `out_buf` valid until `done_cb` fires.
 */
int32_t pm_client_batch_alloc_extents_async(
    PmClientHandle* handle,
    uint64_t req_id,
    const PmAllocItem* items,
    uint32_t num_items,
    uint32_t timeout_ms,
    PmExtentDesc* out_buf,
    uint32_t out_cap,
    PmBatchAllocDoneCallback done_cb,
    void* cb_ctx
);

/*
 * Renew the leases of `num_owners` owners in one call.
 * A live, unexpired owner is renewed with the TTL recorded for it; an unknown or expired
 * owner yields 0 and is never recreated. `out_renewed[i]` answers `owner_ids[i]` in the exact
 * input order: 1 = renewed, 0 = not renewed. The request is grouped by owner shard and fanned
 * out when necessary, so there is no cross-shard atomicity: on any non-`PM_OK` return
 * `out_renewed` must not be read. `num_owners == 0` renews nothing and returns `PM_OK`
 * without an RPC.
 */
int32_t pm_client_batch_renew_owners(
    PmClientHandle* handle,
    uint64_t req_id,
    const char* const* owner_ids,
    uint32_t num_owners,
    uint32_t timeout_ms,
    uint8_t* out_renewed
);

/*
 * Explicitly release an owner and recycle all extents it holds back to the pool.
 */
int32_t pm_client_release_owner(
    PmClientHandle* handle,
    uint64_t req_id,
    const char* owner_id,
    uint32_t timeout_ms,
    uint64_t* out_released_extents
);

/*
 * Reattach extents to an owner on its Raft leader. Extents held by another owner
 * or available for allocation from the active leader's reservation are rejected.
 */
int32_t pm_client_attach_owner(
    PmClientHandle* handle,
    uint64_t req_id,
    const char* owner_id,
    uint64_t ttl_sec,
    const PmExtentDesc* extents,
    uint32_t num_extents,
    uint32_t timeout_ms,
    uint32_t* out_attached_count
);

/*
 * Query cumulative leader failover statistics on this client handle.
 */
int32_t pm_client_get_stats(
    PmClientHandle* handle,
    uint64_t* out_leader_switches,
    uint64_t* out_retries
);

#ifdef __cplusplus
}
#endif

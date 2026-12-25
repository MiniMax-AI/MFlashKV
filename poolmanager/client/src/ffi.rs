use std::{
    ffi::{c_char, c_void, CStr},
    panic::{catch_unwind, AssertUnwindSafe},
    slice,
    time::Duration,
};

use prost::Message;
use tokio::runtime::Runtime;

use pm_proto::proto::{
    AttachOwnerReq, BatchAllocExtentsReq, BatchAllocExtentsResp, BatchRenewOwnersReq,
    ConfigPushEvent, ExtentAllocItem, ExtentDescriptor, OpCode, PingReq, ReleaseOwnerReq,
};
use pm_proto::transport::STATUS_OWNER_MISMATCH;
use crate::client::{ClientError, PmClient};

pub const PM_OK: i32 = 0;
pub const PM_ERR_INVALID_ARG: i32 = -1;
pub const PM_ERR_TIMEOUT: i32 = -2;
pub const PM_ERR_DISCONNECTED: i32 = -3;
pub const PM_ERR_BUF_TOO_SMALL: i32 = -4;
pub const PM_ERR_SERVER: i32 = -5;
pub const PM_ERR_DECODE: i32 = -6;
pub const PM_ERR_OWNER_MISMATCH: i32 = -7;
pub const PM_ERR_INTERNAL: i32 = -99;

#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, Default)]
pub struct PmExtentDesc {
    pub base_stripe_idx: u64,
    pub generation: u64,
    pub rolling_hash: u64,
    pub stripe_group_id: u32,
    pub valid_subblocks: u32,
}

const _: () = assert!(std::mem::size_of::<PmExtentDesc>() == 32);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PmAllocItem {
    pub owner_id: *const c_char,
    pub count: u32,
    pub preferred_group_id: u32,
    pub ttl_sec: u64,
    pub target_total: u64,
}

pub type PmPushCallback = Option<
    extern "C" fn(
        user_ctx: *mut c_void,
        op: u16,
        push_req_id: u64,
        config_version: u64,
        reason_ptr: *const c_char,
        reason_len: usize,
    ),
>;

pub type PmBatchAllocDoneCallback =
    Option<extern "C" fn(cb_ctx: *mut c_void, req_id: u64, status: i32, total_written: u32)>;

pub struct PmClientHandle {
    rt: Runtime,
    client: PmClient,
}

struct SendPtr<T>(*mut T);
impl<T> Copy for SendPtr<T> {}
impl<T> Clone for SendPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}

/// Terminal server status: a total the request does not extend is reported separately
/// from every other server-side failure.
#[inline]
fn status_err(code: i32) -> i32 {
    if code == STATUS_OWNER_MISMATCH {
        PM_ERR_OWNER_MISMATCH
    } else {
        PM_ERR_SERVER
    }
}

#[inline]
fn map_client_err(e: ClientError) -> i32 {
    match e {
        ClientError::Timeout => PM_ERR_TIMEOUT,
        ClientError::Disconnected
        | ClientError::ClusterUnreachable(_)
        | ClientError::Rdma(_)
        | ClientError::Io(_) => PM_ERR_DISCONNECTED,
        ClientError::ServerFlagErr => PM_ERR_SERVER,
        ClientError::Decode(_) | ClientError::Malformed(_) => PM_ERR_DECODE,
        ClientError::EmptyAddressList => PM_ERR_INVALID_ARG,
    }
}

// No thread-local borrow is held across block_on. An async request always
// owns its inputs, and a nested sync call can take an independent buffer.
thread_local! {
    static SYNC_REQ: std::cell::Cell<BatchAllocExtentsReq> =
        std::cell::Cell::new(BatchAllocExtentsReq::default());
}

#[inline]
unsafe fn build_batch_req(
    mut req: BatchAllocExtentsReq,
    eff_req_id: u64,
    items_ptr: *const PmAllocItem,
    num_items: u32,
    out_buf: *mut PmExtentDesc,
    out_cap: u32,
) -> Result<BatchAllocExtentsReq, i32> {
    if num_items > 0 && items_ptr.is_null() {
        return Err(PM_ERR_INVALID_ARG);
    }
    let raw_items = if num_items == 0 {
        &[]
    } else {
        slice::from_raw_parts(items_ptr, num_items as usize)
    };

    let mut total_need: usize = 0;
    req.items
        .resize_with(raw_items.len(), ExtentAllocItem::default);
    for (item, it) in req.items.iter_mut().zip(raw_items) {
        if it.owner_id.is_null() {
            return Err(PM_ERR_INVALID_ARG);
        }
        let Ok(oid) = CStr::from_ptr(it.owner_id).to_str() else {
            return Err(PM_ERR_INVALID_ARG);
        };
        // An owner can only grow to a total that still covers this request.
        if it.target_total < it.count as u64 {
            return Err(PM_ERR_INVALID_ARG);
        }
        total_need = total_need.saturating_add(it.count as usize);
        oid.clone_into(&mut item.owner_id);
        item.count = it.count;
        item.preferred_group_id = it.preferred_group_id;
        item.ttl_sec = it.ttl_sec;
        item.target_total = it.target_total;
    }

    if total_need > 0 && out_buf.is_null() {
        return Err(PM_ERR_INVALID_ARG);
    }
    if total_need > out_cap as usize {
        return Err(PM_ERR_BUF_TOO_SMALL);
    }

    req.req_id = eff_req_id;
    Ok(req)
}

#[inline]
fn unpack_batch_alloc_resp(
    resp: BatchAllocExtentsResp,
    out_buf: *mut PmExtentDesc,
    out_cap: u32,
) -> Result<u32, i32> {
    if let Some(st) = resp.status {
        if st.code != 0 {
            return Err(status_err(st.code));
        }
    }
    let total_extents: usize = resp.results.iter().map(|r| r.extents.len()).sum();
    if total_extents > out_cap as usize {
        return Err(PM_ERR_BUF_TOO_SMALL);
    }
    if total_extents > 0 {
        let dst = unsafe { slice::from_raw_parts_mut(out_buf, total_extents) };
        let mut cursor = 0usize;
        for res in resp.results {
            for ext in res.extents {
                dst[cursor] = PmExtentDesc {
                    base_stripe_idx: ext.base_stripe_idx,
                    generation: ext.generation,
                    rolling_hash: ext.rolling_hash,
                    stripe_group_id: ext.stripe_group_id,
                    valid_subblocks: ext.valid_subblocks,
                };
                cursor += 1;
            }
        }
    }
    Ok(total_extents as u32)
}

#[no_mangle]
pub unsafe extern "C" fn pm_client_create(
    addr: *const c_char,
    node_id: *const c_char,
    num_conns: u32,
    worker_threads: u32,
    heartbeat_ms: u32,
    push_cb: PmPushCallback,
    user_ctx: *mut c_void,
    out_handle: *mut *mut PmClientHandle,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if addr.is_null() || out_handle.is_null() {
            return PM_ERR_INVALID_ARG;
        }
        let Ok(addr_str) = CStr::from_ptr(addr).to_str() else {
            return PM_ERR_INVALID_ARG;
        };
        let nid_str = if node_id.is_null() {
            "ffi-client"
        } else {
            let Ok(s) = CStr::from_ptr(node_id).to_str() else {
                return PM_ERR_INVALID_ARG;
            };
            s
        };

        let workers = worker_threads.clamp(1, 32) as usize;
        let Ok(rt) = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(workers)
            .thread_name("kvcache-pm-io")
            .enable_all()
            .build()
        else {
            return PM_ERR_INTERNAL;
        };

        let hb = Duration::from_millis(heartbeat_ms.max(200) as u64);
        let res = rt.block_on(PmClient::start(
            addr_str.to_owned(),
            nid_str.to_owned(),
            num_conns.max(1) as usize,
            hb,
        ));

        let (client, mut push_rx) = match res {
            Ok(pair) => pair,
            Err(e) => return map_client_err(e),
        };

        let ctx = SendPtr(user_ctx);
        let client_push = client.clone();
        rt.spawn(async move {
            while let Some((op, body)) = push_rx.recv().await {
                let ctx_ptr = ctx;
                if op == OpCode::OpConfigPush as u16 {
                    if let Ok(ev) = ConfigPushEvent::decode(body) {
                        client_push.update_local_version(ev.config_version);
                        if let Some(cb) = push_cb {
                            let bytes = ev.reason.as_bytes();
                            cb(
                                ctx_ptr.0,
                                op,
                                ev.req_id,
                                ev.config_version,
                                bytes.as_ptr() as *const c_char,
                                bytes.len(),
                            );
                        }
                    }
                } else if let Some(cb) = push_cb {
                    cb(
                        ctx_ptr.0,
                        op,
                        0,
                        client_push.local_version(),
                        std::ptr::null(),
                        0,
                    );
                }
            }
        });

        *out_handle = Box::into_raw(Box::new(PmClientHandle { rt, client }));
        PM_OK
    }))
    .unwrap_or(PM_ERR_INTERNAL)
}

#[no_mangle]
pub unsafe extern "C" fn pm_client_destroy(handle: *mut PmClientHandle) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !handle.is_null() {
            drop(Box::from_raw(handle));
            #[cfg(feature = "otel")]
            pm_proto::otel::flush();
        }
    }));
}

/// Fast heartbeat (`OP_PING`): the serving node answers from its local view without a
/// quorum round trip. Cheap, but the returned `config_version` is not quorum-confirmed.
#[no_mangle]
pub unsafe extern "C" fn pm_client_ping(
    handle: *mut PmClientHandle,
    req_id: u64,
    timeout_ms: u32,
    out_server_version: *mut u64,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() {
            return PM_ERR_INVALID_ARG;
        }
        let h = &*handle;
        let eff_req_id = h.client.resolve_req_id(req_id);
        let req = PingReq {
            req_id: eff_req_id,
            node_id: h.client.node_id().to_owned(),
            local_config_version: h.client.local_version(),
        };
        let timeout = Duration::from_millis(timeout_ms.max(1) as u64);
        match h.rt.block_on(h.client.call_ping(&req, timeout)) {
            Ok(resp) => {
                if let Some(st) = resp.status {
                    if st.code != 0 {
                        return PM_ERR_SERVER;
                    }
                }
                h.client.update_local_version(resp.server_config_version);
                if !out_server_version.is_null() {
                    *out_server_version = resp.server_config_version;
                }
                PM_OK
            }
            Err(e) => map_client_err(e),
        }
    }))
    .unwrap_or(PM_ERR_INTERNAL)
}

/// Strong heartbeat (`OP_QUORUM_PING`): the shard 0 leader confirms a quorum before
/// replying, so `*out_server_version` is shard 0's quorum-confirmed configuration. Only
/// shard 0 carries that guarantee; the routing hints of the reply stay observations.
/// Uses the same shard 0 discovery / leader redirect / failover retry as every other RPC.
#[no_mangle]
pub unsafe extern "C" fn pm_client_quorum_ping(
    handle: *mut PmClientHandle,
    req_id: u64,
    timeout_ms: u32,
    out_server_version: *mut u64,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() {
            return PM_ERR_INVALID_ARG;
        }
        let h = &*handle;
        let eff_req_id = h.client.resolve_req_id(req_id);
        let req = PingReq {
            req_id: eff_req_id,
            node_id: h.client.node_id().to_owned(),
            local_config_version: h.client.local_version(),
        };
        let timeout = Duration::from_millis(timeout_ms.max(1) as u64);
        match h.rt.block_on(h.client.call_quorum_ping(&req, timeout)) {
            Ok(resp) => {
                if let Some(st) = resp.status {
                    if st.code != 0 {
                        return PM_ERR_SERVER;
                    }
                }
                h.client.update_local_version(resp.server_config_version);
                if !out_server_version.is_null() {
                    *out_server_version = resp.server_config_version;
                }
                PM_OK
            }
            Err(e) => map_client_err(e),
        }
    }))
    .unwrap_or(PM_ERR_INTERNAL)
}

#[no_mangle]
pub unsafe extern "C" fn pm_client_batch_alloc_extents(
    handle: *mut PmClientHandle,
    req_id: u64,
    items: *const PmAllocItem,
    num_items: u32,
    timeout_ms: u32,
    out_buf: *mut PmExtentDesc,
    out_cap: u32,
    out_total_written: *mut u32,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() || out_total_written.is_null() {
            return PM_ERR_INVALID_ARG;
        }
        let h = &*handle;
        let eff_req_id = h.client.resolve_req_id(req_id);
        let req = match build_batch_req(
            if num_items == 1 {
                SYNC_REQ.with(std::cell::Cell::take)
            } else {
                Default::default()
            },
            eff_req_id,
            items,
            num_items,
            out_buf,
            out_cap,
        ) {
            Ok(r) => r,
            Err(code) => return code,
        };

        let timeout = Duration::from_millis(timeout_ms.max(1) as u64);
        let result = h.rt.block_on(h.client.call_batch_alloc(&req, timeout));
        if num_items == 1 && req.items[0].owner_id.capacity() <= 4096 {
            SYNC_REQ.with(|slot| slot.set(req));
        }
        match result {
            Ok(resp) => match unpack_batch_alloc_resp(resp, out_buf, out_cap) {
                Ok(written) => {
                    *out_total_written = written;
                    PM_OK
                }
                Err(code) => code,
            },
            Err(e) => map_client_err(e),
        }
    }))
    .unwrap_or(PM_ERR_INTERNAL)
}

#[no_mangle]
pub unsafe extern "C" fn pm_client_batch_alloc_extents_async(
    handle: *mut PmClientHandle,
    req_id: u64,
    items: *const PmAllocItem,
    num_items: u32,
    timeout_ms: u32,
    out_buf: *mut PmExtentDesc,
    out_cap: u32,
    done_cb: PmBatchAllocDoneCallback,
    cb_ctx: *mut c_void,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        #[cfg(feature = "otel")]
        let start = std::time::Instant::now();
        let Some(cb) = done_cb else {
            return PM_ERR_INVALID_ARG;
        };
        if handle.is_null() {
            return PM_ERR_INVALID_ARG;
        }
        let h = &*handle;
        let eff_req_id = h.client.resolve_req_id(req_id);
        let req = match build_batch_req(
            Default::default(),
            eff_req_id,
            items,
            num_items,
            out_buf,
            out_cap,
        ) {
            Ok(r) => r,
            Err(code) => return code,
        };

        let timeout = Duration::from_millis(timeout_ms.max(1) as u64);
        let client = h.client.clone();
        let out_ptr = SendPtr(out_buf);
        let ctx_ptr = SendPtr(cb_ctx);

        #[cfg(feature = "otel")]
        let submitted = std::time::Instant::now();
        h.rt.spawn(async move {
            let (out_p, ctx_p) = (out_ptr, ctx_ptr);
            #[cfg(feature = "otel")]
            let running = std::time::Instant::now();
            let result = client.call_batch_alloc(&req, timeout).await;
            #[cfg(feature = "otel")]
            let assembled = std::time::Instant::now();
            match result {
                Ok(resp) => {
                    let echoed_id = if resp.req_id != 0 { resp.req_id } else { eff_req_id };
                    match unpack_batch_alloc_resp(resp, out_p.0, out_cap) {
                        Ok(written) => cb(ctx_p.0, echoed_id, PM_OK, written),
                        Err(code) => cb(ctx_p.0, echoed_id, code, 0),
                    }
                }
                Err(e) => cb(ctx_p.0, eff_req_id, map_client_err(e), 0),
            }
            #[cfg(feature = "otel")]
            pm_proto::otel::finish(
                "pm.ffi", None, num_items as usize, start,
                &[("submitted", submitted), ("running", running), ("assembled", assembled)], None,
            );
        });

        PM_OK
    }))
    .unwrap_or(PM_ERR_INTERNAL)
}

/// Renew the leases of up to `num_owners` owners in one call.
/// A live, unexpired owner is renewed with the TTL recorded for it; an unknown or expired
/// owner yields `0` and is never recreated. `out_renewed[i]` answers `owner_ids[i]`, in the
/// exact input order, as `1` (renewed) or `0` (not renewed). The request is grouped by owner
/// shard and fanned out when necessary, so there is no cross-shard atomicity: on any failure
/// the call returns non-`PM_OK` and `out_renewed` must not be read. `num_owners == 0` renews
/// nothing and returns `PM_OK` without an RPC.
#[no_mangle]
pub unsafe extern "C" fn pm_client_batch_renew_owners(
    handle: *mut PmClientHandle,
    req_id: u64,
    owner_ids: *const *const c_char,
    num_owners: u32,
    timeout_ms: u32,
    out_renewed: *mut u8,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() {
            return PM_ERR_INVALID_ARG;
        }
        if num_owners == 0 {
            // Nothing to renew and nothing to write.
            return PM_OK;
        }
        if owner_ids.is_null() || out_renewed.is_null() {
            return PM_ERR_INVALID_ARG;
        }
        let h = &*handle;
        let raw = slice::from_raw_parts(owner_ids, num_owners as usize);
        let mut ids = Vec::with_capacity(raw.len());
        for &p in raw {
            if p.is_null() {
                return PM_ERR_INVALID_ARG;
            }
            let Ok(oid) = CStr::from_ptr(p).to_str() else {
                return PM_ERR_INVALID_ARG;
            };
            ids.push(oid.to_owned());
        }

        let eff_req_id = h.client.resolve_req_id(req_id);
        let req = BatchRenewOwnersReq {
            req_id: eff_req_id,
            owner_ids: ids,
        };
        let timeout = Duration::from_millis(timeout_ms.max(1) as u64);
        match h
            .rt
            .block_on(h.client.call_batch_renew_owners(&req, timeout))
        {
            Ok(resp) => {
                if let Some(st) = resp.status {
                    if st.code != 0 {
                        return status_err(st.code);
                    }
                }
                if resp.results.len() != num_owners as usize {
                    return PM_ERR_DECODE;
                }
                let out = slice::from_raw_parts_mut(out_renewed, num_owners as usize);
                for (dst, res) in out.iter_mut().zip(resp.results) {
                    *dst = res.renewed as u8;
                }
                PM_OK
            }
            Err(e) => map_client_err(e),
        }
    }))
    .unwrap_or(PM_ERR_INTERNAL)
}

/// Explicitly release an owner and recycle all extents it holds back to the pool.
#[no_mangle]
pub unsafe extern "C" fn pm_client_release_owner(
    handle: *mut PmClientHandle,
    req_id: u64,
    owner_id: *const c_char,
    timeout_ms: u32,
    out_released_extents: *mut u64,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() || owner_id.is_null() {
            return PM_ERR_INVALID_ARG;
        }
        let Ok(oid) = CStr::from_ptr(owner_id).to_str() else {
            return PM_ERR_INVALID_ARG;
        };
        let h = &*handle;
        let eff_req_id = h.client.resolve_req_id(req_id);
        let req = ReleaseOwnerReq {
            req_id: eff_req_id,
            owner_id: oid.to_owned(),
        };
        let timeout = Duration::from_millis(timeout_ms.max(1) as u64);
        match h.rt.block_on(h.client.call_release_owner(&req, timeout)) {
            Ok(resp) => {
                if let Some(st) = resp.status {
                    if st.code != 0 {
                        return status_err(st.code);
                    }
                }
                if !out_released_extents.is_null() {
                    *out_released_extents = resp.released_extents;
                }
                PM_OK
            }
            Err(e) => map_client_err(e),
        }
    }))
    .unwrap_or(PM_ERR_INTERNAL)
}

/// Reattach extents to an owner on its Raft leader.
#[no_mangle]
pub unsafe extern "C" fn pm_client_attach_owner(
    handle: *mut PmClientHandle,
    req_id: u64,
    owner_id: *const c_char,
    ttl_sec: u64,
    extents: *const PmExtentDesc,
    num_extents: u32,
    timeout_ms: u32,
    out_attached_count: *mut u32,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() || owner_id.is_null() || (num_extents > 0 && extents.is_null()) {
            return PM_ERR_INVALID_ARG;
        }
        let Ok(oid) = CStr::from_ptr(owner_id).to_str() else {
            return PM_ERR_INVALID_ARG;
        };
        let h = &*handle;
        let eff_req_id = h.client.resolve_req_id(req_id);
        let raw = if num_extents == 0 {
            &[]
        } else {
            slice::from_raw_parts(extents, num_extents as usize)
        };
        let held_extents = raw
            .iter()
            .map(|e| ExtentDescriptor {
                stripe_group_id: e.stripe_group_id,
                base_stripe_idx: e.base_stripe_idx,
                valid_subblocks: e.valid_subblocks,
                generation: e.generation,
                rolling_hash: e.rolling_hash,
            })
            .collect();
        let req = AttachOwnerReq {
            req_id: eff_req_id,
            owner_id: oid.to_owned(),
            ttl_sec,
            held_extents,
        };
        let timeout = Duration::from_millis(timeout_ms.max(1) as u64);
        match h.rt.block_on(h.client.call_attach_owner(&req, timeout)) {
            Ok(resp) => {
                if let Some(st) = resp.status {
                    if st.code != 0 {
                        return status_err(st.code);
                    }
                }
                if !out_attached_count.is_null() {
                    *out_attached_count = resp.attached_count;
                }
                PM_OK
            }
            Err(e) => map_client_err(e),
        }
    }))
    .unwrap_or(PM_ERR_INTERNAL)
}

#[no_mangle]
pub unsafe extern "C" fn pm_client_get_stats(
    handle: *mut PmClientHandle,
    out_leader_switches: *mut u64,
    out_retries: *mut u64,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() {
            return PM_ERR_INVALID_ARG;
        }
        let h = &*handle;
        if !out_leader_switches.is_null() {
            *out_leader_switches = h.client.leader_switches();
        }
        if !out_retries.is_null() {
            *out_retries = h.client.failover_retries();
        }
        PM_OK
    }))
    .unwrap_or(PM_ERR_INTERNAL)
}

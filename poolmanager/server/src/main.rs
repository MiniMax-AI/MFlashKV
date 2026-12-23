mod alloc;
#[cfg(feature = "otel")]
use pm_proto::otel;
mod raft;
mod server;

pm_pprof::setup_jemalloc!();

use std::{
    collections::BTreeMap,
    env,
    path::PathBuf,
    sync::{atomic::Ordering, Arc},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use anyhow::{bail, ensure, Context, Result};
use arc_swap::ArcSwap;
use bytes::Bytes;
use openraft::ServerState;
use prost::Message;
use tokio::{net::TcpListener, runtime::Handle};

use alloc::{PaddedAtomic, TermAllocState};
use pm_proto::{
    proto::{
        AttachSessionReq, AttachSessionResp, BatchAllocExtentsReq, BatchAllocExtentsResp,
        ConfigPushEvent, ExtentAllocResult, ExtentDescriptor, OpCode, PingReq, PingResp,
        ReleaseSessionReq, ReleaseSessionResp, Status,
    },
    transport::{
        encode_empty_frame, encode_proto_frame, fnv1a_64, shard_for_session, FLAG_ERR,
        STATUS_NOT_LEADER, STATUS_OK, STATUS_RETRY_LATER,
    },
};
use pm_rdma::{PmRdmaContext, RdmaConfig, RdmaUdReactorPool, TransportKind};
use raft::{
    batcher::{
        map_raft_write_err, BatchCommitError, CommitBatcher, PendingAllocEntry, PendingAllocItem,
        PendingItems,
    },
    current_leader_client_addr, current_leader_term_if_self,
    log_store::{WalSyncMode, DEFAULT_WAL_SEGMENT_BYTES},
    start_multi_raft,
    state_machine::{
        CompactDedupItem, CompactExtent, DedupEntry, PmCommand, PmResponse, SmSharedView,
    },
    PmNode, PmRaft, RaftClusterConfig,
};
use server::{serve_async, BroadcastHub, ClientSink, DispatchOutcome};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AllocMode {
    /// Mode A (default): wait for Raft quorum commit of `CommitAllocs` before replying.
    Strong,
    /// Mode B: reply immediately after local lock-free allocation; commit ownership asynchronously.
    Fast,
}

// Only for externally visible timestamps and replicated session leases.
// Local timeouts and leadership grace must use Instant instead.
fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[inline]
fn ok_status() -> Option<Status> {
    Some(Status {
        code: STATUS_OK,
        message: String::new(),
        leader_hint: String::new(),
    })
}

#[inline]
fn err_status(code: i32, msg: impl Into<String>, leader_hint: Option<String>) -> Option<Status> {
    Some(Status {
        code,
        message: msg.into(),
        leader_hint: leader_hint.unwrap_or_default(),
    })
}

#[inline]
fn to_global_group_id(local_group_id: u32, shard_id: usize, num_shards: usize) -> u32 {
    if num_shards <= 1 {
        local_group_id
    } else {
        (local_group_id as usize * num_shards + shard_id) as u32
    }
}

#[inline]
fn expand_dedup_item(
    session_id: String,
    item: &CompactDedupItem,
    shard_id: usize,
    num_shards: usize,
) -> ExtentAllocResult {
    let global_gid = to_global_group_id(item.group_id, shard_id, num_shards);
    let total = item.total_extents() as usize;
    let mut extents = Vec::with_capacity(total);
    let mut gen_cursor = item.gen_start;
    for idx in item.range_start..item.range_end {
        extents.push(ExtentDescriptor {
            stripe_group_id: global_gid,
            base_stripe_idx: idx,
            valid_subblocks: 0,
            generation: gen_cursor,
            rolling_hash: 0,
        });
        gen_cursor += 1;
    }
    for &(s, e) in &item.extra_ranges {
        for idx in s..e {
            extents.push(ExtentDescriptor {
                stripe_group_id: global_gid,
                base_stripe_idx: idx,
                valid_subblocks: 0,
                generation: gen_cursor,
                rolling_hash: 0,
            });
            gen_cursor += 1;
        }
    }
    ExtentAllocResult {
        session_id,
        extents,
    }
}

#[inline]
fn expand_from_dedup(
    session_ids: &[String],
    dedup: &DedupEntry,
    shard_id: usize,
    num_shards: usize,
) -> Vec<ExtentAllocResult> {
    let items = dedup.as_slice();
    let mut results = Vec::with_capacity(items.len());
    for (i, item) in items.iter().enumerate() {
        let sid = session_ids.get(i).cloned().unwrap_or_default();
        results.push(expand_dedup_item(sid, item, shard_id, num_shards));
    }
    results
}

#[inline]
fn expand_pending_item(
    session_id: String,
    global_gid: u32,
    ranges: &[(u64, u64)],
    gen_start: u64,
) -> ExtentAllocResult {
    let total: usize = ranges.iter().map(|(s, e)| (e - s) as usize).sum();
    let mut extents = Vec::with_capacity(total);
    let mut gen_cursor = gen_start;
    for &(s, e) in ranges {
        for idx in s..e {
            extents.push(ExtentDescriptor {
                stripe_group_id: global_gid,
                base_stripe_idx: idx,
                valid_subblocks: 0,
                generation: gen_cursor,
                rolling_hash: 0,
            });
            gen_cursor += 1;
        }
    }
    ExtentAllocResult {
        session_id,
        extents,
    }
}

/// Independent runtime state for one Raft shard (`0..num_shards`).
struct ShardRuntime {
    node_id: u64,
    shard_id: usize,
    num_shards: usize,
    mode: AllocMode,
    reserve_chunk: u64,
    raft: PmRaft,
    shared: Arc<SmSharedView>,
    batcher: CommitBatcher,
    term_alloc: ArcSwap<TermAllocState>,
    batch_reqs: PaddedAtomic,
    total_extents: PaddedAtomic,
    audit_every: u64,
}

impl ShardRuntime {
    fn leader_hint(&self) -> Option<String> {
        current_leader_client_addr(&self.raft)
    }

    async fn reserve_group_chunk(
        self: &Arc<Self>,
        alloc_state: Arc<TermAllocState>,
        local_group_id: u32,
    ) -> Result<(), BatchCommitError> {
        let cmd = PmCommand::ReserveRanges {
            term: alloc_state.term,
            requests: vec![(local_group_id, self.reserve_chunk)],
        };
        let hint_fn: Arc<dyn Fn() -> Option<String> + Send + Sync> = {
            let r = self.raft.clone();
            Arc::new(move || current_leader_client_addr(&r))
        };
        match self.raft.client_write(cmd).await {
            Ok(resp) => {
                if let PmResponse::Reserved(chunks) = resp.data {
                    for chunk in chunks {
                        if let Some(pool) = alloc_state.groups.get(chunk.group_id as usize) {
                            pool.install_chunk(&chunk);
                        }
                    }
                    Ok(())
                } else {
                    if let Some(pool) = alloc_state.groups.get(local_group_id as usize) {
                        pool.clear_reserving();
                    }
                    Err(BatchCommitError::RetryLater(
                        "unexpected ReserveRanges response".into(),
                    ))
                }
            }
            Err(e) => {
                if let Some(pool) = alloc_state.groups.get(local_group_id as usize) {
                    pool.clear_reserving();
                }
                Err(map_raft_write_err(e, &hint_fn))
            }
        }
    }

    /// Synchronous zero-spawn hot path for `OP_BATCH_ALLOC_EXTENTS`.
    /// Runs inline on the RDMA Reactor thread (or TCP reader task) with zero `tokio::spawn`,
    /// zero `Semaphore`, and zero `oneshot` allocation. Falls back to `FallbackSlowPath`
    /// only when a reserve chunk is exhausted (~1 in 2M stripes) or the 65K batcher queue is full.
    fn try_handle_batch_alloc_fast(
        self: &Arc<Self>,
        wire_id: u64,
        op: u16,
        req: BatchAllocExtentsReq,
        sink: &ClientSink,
        rt_handle: &Handle,
    ) -> DispatchOutcome {
        #[cfg(feature = "otel")]
        let start = std::time::Instant::now();
        let alloc_state = self.term_alloc.load();
        if !alloc_state.is_active() {
            let is_leader = current_leader_term_if_self(&self.raft, self.node_id).is_some();
            let (code, msg) = if is_leader {
                (STATUS_RETRY_LATER, "leader warming up initial range reserve")
            } else {
                (STATUS_NOT_LEADER, "not leader for shard")
            };
            let resp = BatchAllocExtentsResp {
                req_id: req.req_id,
                status: err_status(code, msg, self.leader_hint()),
                results: Vec::new(),
            };
            return DispatchOutcome::Immediate(encode_proto_frame(wire_id, op, 0, &resp));
        }

        let client_hash = fnv1a_64(&req.client_id);
        if let Some(cached) = self.shared.lookup_dedup(client_hash, req.req_id) {
            let sids: Vec<String> = req.items.into_iter().map(|it| it.session_id).collect();
            let results = expand_from_dedup(&sids, &cached, self.shard_id, self.num_shards);
            let resp = BatchAllocExtentsResp {
                req_id: req.req_id,
                status: ok_status(),
                results,
            };
            return DispatchOutcome::Immediate(encode_proto_frame(wire_id, op, 0, &resp));
        }

        let n_local = alloc_state.groups.len();
        let num_items = req.items.len();
        let mut results = Vec::with_capacity(num_items);
        let mut pending_vec = if num_items > 1 {
            Vec::with_capacity(num_items)
        } else {
            Vec::new()
        };
        let mut single_pending: Option<PendingAllocItem> = None;
        let mut batch_total_extents = 0u64;

        for item in req.items {
            let count = item.count.min(1024) as u64;
            let local_gid = (item.preferred_group_id as usize % n_local) as u32;
            let global_gid = to_global_group_id(local_gid, self.shard_id, self.num_shards);
            let pool = &alloc_state.groups[local_gid as usize];

            let Some((ranges, gen_start, need_bg)) = pool.try_alloc(count) else {
                return DispatchOutcome::FallbackSlowPath;
            };
            if need_bg && pool.try_claim_reserve() {
                let st_bg = self.clone();
                let alloc_bg = Arc::clone(&*alloc_state);
                rt_handle.spawn(async move {
                    let _ = st_bg.reserve_group_chunk(alloc_bg, local_gid).await;
                });
            }

            batch_total_extents += count;
            let dedup_shape = CompactDedupItem::from_ranges(local_gid, &ranges, gen_start);
            results.push(expand_pending_item(
                item.session_id.clone(),
                global_gid,
                &ranges,
                gen_start,
            ));

            let pitem = PendingAllocItem {
                session_id: item.session_id,
                group_id: local_gid,
                range_start: dedup_shape.range_start,
                range_end: dedup_shape.range_end,
                extra_ranges: dedup_shape.extra_ranges,
                gen_start,
                ttl_ms: item.ttl_sec.saturating_mul(1000),
            };
            if num_items == 1 {
                single_pending = Some(pitem);
            } else {
                pending_vec.push(pitem);
            }
        }

        let nth = self.batch_reqs.0.fetch_add(1, Ordering::Relaxed) + 1;
        if batch_total_extents > 0 {
            self.total_extents
                .0
                .fetch_add(batch_total_extents, Ordering::Relaxed);
        }

        if self.audit_every > 0 && (nth % self.audit_every == 0) {
            println!(
                "[audit] shard={} req_id=0x{:016x} op=BATCH_ALLOC_EXTENTS mode={:?} items={} total_extents={}",
                self.shard_id, req.req_id, self.mode, num_items, batch_total_extents
            );
        }

        let pending_items = if let Some(one) = single_pending {
            PendingItems::One(one)
        } else {
            PendingItems::Many(pending_vec)
        };
        let commit_entry = PendingAllocEntry {
            client_hash,
            req_id: req.req_id,
            items: pending_items,
        };

        match self.mode {
            AllocMode::Fast => {
                self.batcher.submit_async(commit_entry);
                let resp = BatchAllocExtentsResp {
                    req_id: req.req_id,
                    status: ok_status(),
                    results,
                };
                DispatchOutcome::Immediate(encode_proto_frame(wire_id, op, 0, &resp))
            }
            AllocMode::Strong => {
                let req_id = req.req_id;
                let resp = BatchAllocExtentsResp {
                    req_id,
                    status: ok_status(),
                    results,
                };
                let ok_frame = encode_proto_frame(wire_id, op, 0, &resp);

                enum SavedSids {
                    Empty,
                    One(String),
                    Many(Vec<String>),
                }
                let saved_sids = match resp.results.len() {
                    0 => SavedSids::Empty,
                    1 => SavedSids::One(resp.results.into_iter().next().unwrap().session_id),
                    _ => SavedSids::Many(resp.results.into_iter().map(|r| r.session_id).collect()),
                };

                let sink_c = sink.clone();
                let rt_c = rt_handle.clone();
                let sh_c = self.clone();

                #[cfg(feature = "otel")]
                let submitted = std::time::Instant::now();
                let submit_res = self.batcher.try_submit_direct(commit_entry, move |res| {
                    #[cfg(feature = "otel")]
                    let ready = std::time::Instant::now();
                    let frame = match res {
                        Ok(None) => ok_frame,
                        Ok(Some(cached)) => {
                            let sids: Vec<String> = match saved_sids {
                                SavedSids::Empty => Vec::new(),
                                SavedSids::One(s) => vec![s],
                                SavedSids::Many(v) => v,
                            };
                            let dedup_results =
                                expand_from_dedup(&sids, &cached, sh_c.shard_id, sh_c.num_shards);
                            let dedup_resp = BatchAllocExtentsResp {
                                req_id,
                                status: ok_status(),
                                results: dedup_results,
                            };
                            encode_proto_frame(wire_id, op, 0, &dedup_resp)
                        }
                        Err(BatchCommitError::NotLeader(hint)) => {
                            let err_resp = BatchAllocExtentsResp {
                                req_id,
                                status: err_status(STATUS_NOT_LEADER, "not leader", hint),
                                results: Vec::new(),
                            };
                            encode_proto_frame(wire_id, op, 0, &err_resp)
                        }
                        Err(BatchCommitError::RetryLater(msg)) => {
                            let err_resp = BatchAllocExtentsResp {
                                req_id,
                                status: err_status(STATUS_RETRY_LATER, msg, sh_c.leader_hint()),
                                results: Vec::new(),
                            };
                            encode_proto_frame(wire_id, op, 0, &err_resp)
                        }
                    };
                    sink_c.send_reply(frame, &rt_c);
                    #[cfg(feature = "otel")]
                    otel::record(
                        "pm.server.alloc", sh_c.shard_id, num_items, start,
                        &[("submitted", submitted), ("ready", ready)],
                    );
                });

                if submit_res.is_ok() {
                    DispatchOutcome::Dispatched
                } else {
                    DispatchOutcome::FallbackSlowPath
                }
            }
        }
    }

    async fn handle_batch_alloc(
        self: &Arc<Self>,
        wire_id: u64,
        op: u16,
        req: BatchAllocExtentsReq,
    ) -> Bytes {
        let alloc_state = self.term_alloc.load_full();
        if !alloc_state.is_active() {
            let is_leader = current_leader_term_if_self(&self.raft, self.node_id).is_some();
            let (code, msg) = if is_leader {
                (STATUS_RETRY_LATER, "leader warming up initial range reserve")
            } else {
                (STATUS_NOT_LEADER, "not leader for shard")
            };
            let resp = BatchAllocExtentsResp {
                req_id: req.req_id,
                status: err_status(code, msg, self.leader_hint()),
                results: Vec::new(),
            };
            return encode_proto_frame(wire_id, op, 0, &resp);
        }

        let client_hash = fnv1a_64(&req.client_id);

        if let Some(cached) = self.shared.lookup_dedup(client_hash, req.req_id) {
            let sids: Vec<String> = req.items.into_iter().map(|it| it.session_id).collect();
            let results = expand_from_dedup(&sids, &cached, self.shard_id, self.num_shards);
            let resp = BatchAllocExtentsResp {
                req_id: req.req_id,
                status: ok_status(),
                results,
            };
            return encode_proto_frame(wire_id, op, 0, &resp);
        }

        let n_local = alloc_state.groups.len();
        let nth = self.batch_reqs.0.fetch_add(1, Ordering::Relaxed) + 1;

        let num_items = req.items.len();
        let mut results = Vec::with_capacity(num_items);
        let mut pending_vec = if num_items > 1 {
            Vec::with_capacity(num_items)
        } else {
            Vec::new()
        };
        let mut single_pending: Option<PendingAllocItem> = None;
        let mut batch_total_extents = 0u64;

        for item in req.items {
            let count = item.count.min(1024) as u64;
            let local_gid = (item.preferred_group_id as usize % n_local) as u32;
            let global_gid = to_global_group_id(local_gid, self.shard_id, self.num_shards);
            let pool = &alloc_state.groups[local_gid as usize];

            let (ranges, gen_start) = loop {
                if let Some((ranges, gen_start, need_bg)) = pool.try_alloc(count) {
                    if need_bg && pool.try_claim_reserve() {
                        let st_bg = self.clone();
                        let alloc_bg = alloc_state.clone();
                        tokio::spawn(async move {
                            let _ = st_bg.reserve_group_chunk(alloc_bg, local_gid).await;
                        });
                    }
                    break (ranges, gen_start);
                }

                if current_leader_term_if_self(&self.raft, self.node_id) != Some(alloc_state.term) {
                    let resp = BatchAllocExtentsResp {
                        req_id: req.req_id,
                        status: err_status(
                            STATUS_NOT_LEADER,
                            "leadership changed",
                            self.leader_hint(),
                        ),
                        results: Vec::new(),
                    };
                    return encode_proto_frame(wire_id, op, 0, &resp);
                }

                if pool.try_claim_reserve() {
                    if let Err(err) = self
                        .reserve_group_chunk(alloc_state.clone(), local_gid)
                        .await
                    {
                        let (code, msg, hint) = match err {
                            BatchCommitError::NotLeader(h) => {
                                (STATUS_NOT_LEADER, "not leader".into(), h)
                            }
                            BatchCommitError::RetryLater(m) => {
                                (STATUS_RETRY_LATER, m, self.leader_hint())
                            }
                        };
                        let resp = BatchAllocExtentsResp {
                            req_id: req.req_id,
                            status: err_status(code, msg, hint),
                            results: Vec::new(),
                        };
                        return encode_proto_frame(wire_id, op, 0, &resp);
                    }
                } else {
                    let _ =
                        tokio::time::timeout(Duration::from_millis(200), pool.wait_reserve()).await;
                }
            };

            batch_total_extents += count;
            let dedup_shape = CompactDedupItem::from_ranges(local_gid, &ranges, gen_start);
            results.push(expand_pending_item(
                item.session_id.clone(),
                global_gid,
                &ranges,
                gen_start,
            ));

            let pitem = PendingAllocItem {
                session_id: item.session_id,
                group_id: local_gid,
                range_start: dedup_shape.range_start,
                range_end: dedup_shape.range_end,
                extra_ranges: dedup_shape.extra_ranges,
                gen_start,
                ttl_ms: item.ttl_sec.saturating_mul(1000),
            };
            if num_items == 1 {
                single_pending = Some(pitem);
            } else {
                pending_vec.push(pitem);
            }
        }

        if batch_total_extents > 0 {
            self.total_extents
                .0
                .fetch_add(batch_total_extents, Ordering::Relaxed);
        }

        if self.audit_every > 0 && (nth % self.audit_every == 0) {
            println!(
                "[audit] shard={} req_id=0x{:016x} op=BATCH_ALLOC_EXTENTS mode={:?} items={} total_extents={}",
                self.shard_id, req.req_id, self.mode, num_items, batch_total_extents
            );
        }

        let pending_items = if let Some(one) = single_pending {
            PendingItems::One(one)
        } else {
            PendingItems::Many(pending_vec)
        };
        let commit_entry = PendingAllocEntry {
            client_hash,
            req_id: req.req_id,
            items: pending_items,
        };

        match self.mode {
            AllocMode::Strong => match self.batcher.submit_sync(commit_entry).await {
                Ok(None) => {
                    let resp = BatchAllocExtentsResp {
                        req_id: req.req_id,
                        status: ok_status(),
                        results,
                    };
                    encode_proto_frame(wire_id, op, 0, &resp)
                }
                Ok(Some(cached)) => {
                    let sids: Vec<String> = results.into_iter().map(|r| r.session_id).collect();
                    let dedup_results =
                        expand_from_dedup(&sids, &cached, self.shard_id, self.num_shards);
                    let resp = BatchAllocExtentsResp {
                        req_id: req.req_id,
                        status: ok_status(),
                        results: dedup_results,
                    };
                    encode_proto_frame(wire_id, op, 0, &resp)
                }
                Err(BatchCommitError::NotLeader(hint)) => {
                    let resp = BatchAllocExtentsResp {
                        req_id: req.req_id,
                        status: err_status(STATUS_NOT_LEADER, "not leader", hint),
                        results: Vec::new(),
                    };
                    encode_proto_frame(wire_id, op, 0, &resp)
                }
                Err(BatchCommitError::RetryLater(msg)) => {
                    let resp = BatchAllocExtentsResp {
                        req_id: req.req_id,
                        status: err_status(STATUS_RETRY_LATER, msg, self.leader_hint()),
                        results: Vec::new(),
                    };
                    encode_proto_frame(wire_id, op, 0, &resp)
                }
            },
            AllocMode::Fast => {
                self.batcher.submit_async(commit_entry);
                let resp = BatchAllocExtentsResp {
                    req_id: req.req_id,
                    status: ok_status(),
                    results,
                };
                encode_proto_frame(wire_id, op, 0, &resp)
            }
        }
    }

    async fn handle_attach_session(
        self: &Arc<Self>,
        wire_id: u64,
        op: u16,
        req: AttachSessionReq,
    ) -> Bytes {
        if current_leader_term_if_self(&self.raft, self.node_id).is_none() {
            let resp = AttachSessionResp {
                req_id: req.req_id,
                status: err_status(STATUS_NOT_LEADER, "not leader", self.leader_hint()),
                attached_count: 0,
            };
            return encode_proto_frame(wire_id, op, 0, &resp);
        }

        let mut extents = Vec::with_capacity(req.held_extents.len());
        for e in req.held_extents {
            let local_gid = if self.num_shards <= 1 {
                e.stripe_group_id
            } else {
                if (e.stripe_group_id as usize) % self.num_shards != self.shard_id {
                    let resp = AttachSessionResp {
                        req_id: req.req_id,
                        status: err_status(-1, "extent does not belong to target shard", None),
                        attached_count: 0,
                    };
                    return encode_proto_frame(wire_id, op, 0, &resp);
                }
                (e.stripe_group_id as usize / self.num_shards) as u32
            };
            extents.push(CompactExtent {
                stripe_group_id: local_gid,
                base_stripe_idx: e.base_stripe_idx,
                valid_subblocks: e.valid_subblocks,
                generation: e.generation,
                rolling_hash: e.rolling_hash,
            });
        }

        let cmd = PmCommand::AttachSession {
            client_id: req.client_id,
            req_id: req.req_id,
            session_id: req.session_id,
            ttl_ms: req.ttl_sec.saturating_mul(1000),
            now_ms: now_unix_ms(),
            extents,
        };
        let hint_fn: Arc<dyn Fn() -> Option<String> + Send + Sync> = {
            let r = self.raft.clone();
            Arc::new(move || current_leader_client_addr(&r))
        };

        let resp = match self.raft.client_write(cmd).await {
            Ok(w) => match w.data {
                PmResponse::Attached {
                    attached_count,
                    rejected: false,
                } => AttachSessionResp {
                    req_id: req.req_id,
                    status: ok_status(),
                    attached_count,
                },
                _ => AttachSessionResp {
                    req_id: req.req_id,
                    status: err_status(-1, "extent out of reserved bounds", None),
                    attached_count: 0,
                },
            },
            Err(e) => match map_raft_write_err(e, &hint_fn) {
                BatchCommitError::NotLeader(h) => AttachSessionResp {
                    req_id: req.req_id,
                    status: err_status(STATUS_NOT_LEADER, "not leader", h),
                    attached_count: 0,
                },
                BatchCommitError::RetryLater(m) => AttachSessionResp {
                    req_id: req.req_id,
                    status: err_status(STATUS_RETRY_LATER, m, self.leader_hint()),
                    attached_count: 0,
                },
            },
        };
        encode_proto_frame(wire_id, op, 0, &resp)
    }

    async fn handle_release_session(
        self: &Arc<Self>,
        wire_id: u64,
        op: u16,
        req: ReleaseSessionReq,
    ) -> Bytes {
        if current_leader_term_if_self(&self.raft, self.node_id).is_none() {
            let resp = ReleaseSessionResp {
                req_id: req.req_id,
                status: err_status(STATUS_NOT_LEADER, "not leader", self.leader_hint()),
                released_extents: 0,
            };
            return encode_proto_frame(wire_id, op, 0, &resp);
        }

        let cmd = PmCommand::ReleaseSession {
            session_id: req.session_id,
            now_ms: now_unix_ms(),
            force: true,
        };
        let hint_fn: Arc<dyn Fn() -> Option<String> + Send + Sync> = {
            let r = self.raft.clone();
            Arc::new(move || current_leader_client_addr(&r))
        };

        let resp = match self.raft.client_write(cmd).await {
            Ok(w) => {
                let released_extents = match w.data {
                    PmResponse::Released(n) => n,
                    _ => 0,
                };
                ReleaseSessionResp {
                    req_id: req.req_id,
                    status: ok_status(),
                    released_extents,
                }
            }
            Err(e) => match map_raft_write_err(e, &hint_fn) {
                BatchCommitError::NotLeader(h) => ReleaseSessionResp {
                    req_id: req.req_id,
                    status: err_status(STATUS_NOT_LEADER, "not leader", h),
                    released_extents: 0,
                },
                BatchCommitError::RetryLater(m) => ReleaseSessionResp {
                    req_id: req.req_id,
                    status: err_status(STATUS_RETRY_LATER, m, self.leader_hint()),
                    released_extents: 0,
                },
            },
        };
        encode_proto_frame(wire_id, op, 0, &resp)
    }
}

struct PmServerState {
    node_id: u64,
    shards: Vec<Arc<ShardRuntime>>,
    push_seq: PaddedAtomic,
    ping_reqs: PaddedAtomic,
    audit_every: u64,
}

impl PmServerState {
    fn total_reqs(&self) -> u64 {
        let batches: u64 = self
            .shards
            .iter()
            .map(|s| s.batch_reqs.0.load(Ordering::Relaxed))
            .sum();
        batches + self.ping_reqs.0.load(Ordering::Relaxed)
    }

    fn total_extents(&self) -> u64 {
        self.shards
            .iter()
            .map(|s| s.total_extents.0.load(Ordering::Relaxed))
            .sum()
    }

    fn total_raft_batches(&self) -> u64 {
        self.shards
            .iter()
            .map(|s| s.batcher.batches_committed.load(Ordering::Relaxed))
            .sum()
    }

    fn total_raft_entries(&self) -> u64 {
        self.shards
            .iter()
            .map(|s| s.batcher.entries_committed.load(Ordering::Relaxed))
            .sum()
    }

    fn shard_leaders_snapshot(&self) -> Vec<String> {
        self.shards
            .iter()
            .map(|s| s.leader_hint().unwrap_or_default())
            .collect()
    }

    /// Zero-spawn inline dispatcher invoked on the RDMA Reactor thread or TCP reader task.
    fn try_handle_frame_fast(
        self: &Arc<Self>,
        wire_id: u64,
        op: u16,
        body: &Bytes,
        sink: &ClientSink,
        rt_handle: &Handle,
    ) -> DispatchOutcome {
        let num_shards = self.shards.len();
        if op == OpCode::OpBatchAllocExtents as u16 {
            let Ok(req) = BatchAllocExtentsReq::decode(body.as_ref()) else {
                eprintln!("[audit-err] wire_id={wire_id} op=BATCH_ALLOC_EXTENTS decode_failed");
                return DispatchOutcome::Immediate(encode_empty_frame(wire_id, op, FLAG_ERR));
            };
            let sid = if num_shards <= 1 || req.items.is_empty() {
                0
            } else {
                shard_for_session(&req.items[0].session_id, num_shards)
            };
            self.shards[sid].try_handle_batch_alloc_fast(wire_id, op, req, sink, rt_handle)
        } else if op == OpCode::OpPing as u16 && num_shards > 1 {
            let nth = self.ping_reqs.0.fetch_add(1, Ordering::Relaxed) + 1;
            let Ok(req) = PingReq::decode(body.as_ref()) else {
                eprintln!("[audit-err] wire_id={wire_id} op=PING decode_failed");
                return DispatchOutcome::Immediate(encode_empty_frame(wire_id, op, FLAG_ERR));
            };
            if self.audit_every > 0 && (nth % self.audit_every == 0) {
                println!(
                    "[audit] req_id=0x{:016x} op=PING node={} client_ver={}",
                    req.req_id, req.node_id, req.local_config_version
                );
            }
            let shard_leaders = self.shard_leaders_snapshot();
            let ver = self.shards[0].shared.layout_version.load(Ordering::Acquire);
            let any_leader = shard_leaders.iter().any(|a| !a.is_empty());
            let status = if any_leader {
                ok_status()
            } else {
                err_status(STATUS_RETRY_LATER, "shards electing initial leaders", None)
            };
            let resp = PingResp {
                req_id: req.req_id,
                status,
                server_config_version: ver,
                server_time_ms: now_unix_ms() as i64,
                num_shards: num_shards as u32,
                shard_leaders,
            };
            DispatchOutcome::Immediate(encode_proto_frame(wire_id, op, 0, &resp))
        } else {
            DispatchOutcome::FallbackSlowPath
        }
    }

    async fn handle_frame(self: Arc<Self>, wire_id: u64, op: u16, body: Bytes) -> Bytes {
        let num_shards = self.shards.len();
        if op == OpCode::OpPing as u16 {
            self.handle_ping(wire_id, op, body).await
        } else if op == OpCode::OpBatchAllocExtents as u16 {
            let Ok(req) = BatchAllocExtentsReq::decode(body) else {
                eprintln!("[audit-err] wire_id={wire_id} op=BATCH_ALLOC_EXTENTS decode_failed");
                return encode_empty_frame(wire_id, op, FLAG_ERR);
            };
            let sid = if num_shards <= 1 || req.items.is_empty() {
                0
            } else {
                shard_for_session(&req.items[0].session_id, num_shards)
            };
            self.shards[sid].handle_batch_alloc(wire_id, op, req).await
        } else if op == OpCode::OpAttachSession as u16 {
            let Ok(req) = AttachSessionReq::decode(body) else {
                return encode_empty_frame(wire_id, op, FLAG_ERR);
            };
            let sid = shard_for_session(&req.session_id, num_shards);
            self.shards[sid]
                .handle_attach_session(wire_id, op, req)
                .await
        } else if op == OpCode::OpReleaseSession as u16 {
            let Ok(req) = ReleaseSessionReq::decode(body) else {
                return encode_empty_frame(wire_id, op, FLAG_ERR);
            };
            let sid = shard_for_session(&req.session_id, num_shards);
            self.shards[sid]
                .handle_release_session(wire_id, op, req)
                .await
        } else {
            eprintln!("[audit-err] wire_id={wire_id} unknown_op={op}");
            encode_empty_frame(wire_id, op, FLAG_ERR)
        }
    }

    async fn handle_ping(self: Arc<Self>, wire_id: u64, op: u16, body: Bytes) -> Bytes {
        let nth = self.ping_reqs.0.fetch_add(1, Ordering::Relaxed) + 1;
        let Ok(req) = PingReq::decode(body) else {
            eprintln!("[audit-err] wire_id={wire_id} op=PING decode_failed");
            return encode_empty_frame(wire_id, op, FLAG_ERR);
        };
        if self.audit_every > 0 && (nth % self.audit_every == 0) {
            println!(
                "[audit] req_id=0x{:016x} op=PING node={} client_ver={}",
                req.req_id, req.node_id, req.local_config_version
            );
        }

        let num_shards = self.shards.len();
        let shard_leaders = self.shard_leaders_snapshot();
        let ver = self.shards[0].shared.layout_version.load(Ordering::Acquire);

        if num_shards == 1 {
            // Single-shard strict leader-only Ping (backward-compatible).
            let sh = &self.shards[0];
            if current_leader_term_if_self(&sh.raft, self.node_id).is_none() {
                let resp = PingResp {
                    req_id: req.req_id,
                    status: err_status(STATUS_NOT_LEADER, "not leader", sh.leader_hint()),
                    server_config_version: ver,
                    server_time_ms: now_unix_ms() as i64,
                    num_shards: 1,
                    shard_leaders,
                };
                return encode_proto_frame(wire_id, op, 0, &resp);
            }
            if let Err(e) = sh.raft.ensure_linearizable().await {
                let hint = sh.leader_hint();
                let code = if current_leader_term_if_self(&sh.raft, self.node_id).is_none() {
                    STATUS_NOT_LEADER
                } else {
                    STATUS_RETRY_LATER
                };
                let resp = PingResp {
                    req_id: req.req_id,
                    status: err_status(code, e.to_string(), hint),
                    server_config_version: ver,
                    server_time_ms: now_unix_ms() as i64,
                    num_shards: 1,
                    shard_leaders,
                };
                return encode_proto_frame(wire_id, op, 0, &resp);
            }
            let resp = PingResp {
                req_id: req.req_id,
                status: ok_status(),
                server_config_version: ver,
                server_time_ms: now_unix_ms() as i64,
                num_shards: 1,
                shard_leaders,
            };
            encode_proto_frame(wire_id, op, 0, &resp)
        } else {
            // Multi-Raft topology Ping: any node returns the full `shard_leaders[0..S]` map
            // once at least one shard has an elected leader.
            let any_leader = shard_leaders.iter().any(|a| !a.is_empty());
            let status = if any_leader {
                ok_status()
            } else {
                err_status(STATUS_RETRY_LATER, "shards electing initial leaders", None)
            };
            let resp = PingResp {
                req_id: req.req_id,
                status,
                server_config_version: ver,
                server_time_ms: now_unix_ms() as i64,
                num_shards: num_shards as u32,
                shard_leaders,
            };
            encode_proto_frame(wire_id, op, 0, &resp)
        }
    }
}

fn parse_peers(raw: &str, default_client_port: u16) -> Result<BTreeMap<u64, PmNode>> {
    let mut map = BTreeMap::new();
    for part in raw.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()) {
        let (id_str, rest) = part.split_once('=').with_context(|| {
            format!("invalid peer entry '{part}', expected id=raft_addr[@client_addr]")
        })?;
        let id: u64 = id_str
            .parse()
            .with_context(|| format!("invalid peer node id '{id_str}'"))?;
        let (raft_addr, client_addr) = if let Some((r, c)) = rest.split_once('@') {
            (r.to_string(), c.to_string())
        } else {
            let host = rest.rsplit_once(':').map(|(h, _)| h).unwrap_or(rest);
            (rest.to_string(), format!("{host}:{default_client_port}"))
        };
        map.insert(
            id,
            PmNode {
                raft_addr,
                client_addr,
            },
        );
    }
    Ok(map)
}

fn parse_election_timeout(raw: &str) -> Result<(u64, u64)> {
    if let Some((a, b)) = raw.split_once('-') {
        let lo: u64 = a.parse().context("invalid --election-timeout-ms min")?;
        let hi: u64 = b.parse().context("invalid --election-timeout-ms max")?;
        ensure!(lo > 0 && hi > lo, "election timeout must satisfy 0 < min < max");
        Ok((lo, hi))
    } else {
        let lo: u64 = raw.parse().context("invalid --election-timeout-ms")?;
        ensure!(lo > 0, "election timeout must be > 0");
        Ok((lo, lo * 2))
    }
}

fn extract_port(addr: &str) -> u16 {
    addr.rsplit_once(':')
        .and_then(|(_, p)| p.parse().ok())
        .unwrap_or(9527)
}

fn print_usage(prog: &str) {
    eprintln!(
        "Usage: {prog} [options]\n\
         \x20 --node-id ID                   Raft node ID (default: 1)\n\
         \x20 --listen HOST:PORT             Client-facing business address (default: 0.0.0.0:9527)\n\
         \x20 --raft-listen HOST:PORT        Raft RPC listen address (default: 127.0.0.1:19528)\n\
         \x20 --peers LIST                   Comma-separated peers: id=raft_addr[@client_addr]\n\
         \x20                                (omit for single-node Raft mode)\n\
         \x20 --raft-shards N                Number of static Multi-Raft shards (default: 1)\n\
         \x20 --raft-transport tcp|rdma      Internal Raft peer transport (default: tcp)\n\
         \x20 --client-transport tcp|rdma    Client-facing transport on --listen (default: tcp; rdma = O(1) IBV_QPT_UD + TCP)\n\
         \x20 --rdma-dev DEV                 RDMA HCA device name (default: auto-detect active HCA)\n\
         \x20 --rdma-gid-idx N               RoCEv2 GID index (default: -1 = auto-detect IPv4 RoCEv2)\n\
         \x20 --rdma-poll-us US              Hybrid adaptive CQ busy-poll window in us (default: 50, 0=event)\n\
         \x20 --snapshot-builders N          Concurrent snapshot encoders per node (default: 0 = one per shard)\n\
         \x20 --raft-rdma-stripes N          Outgoing RC connections per Raft peer (default: 1)\n\
         \x20 --rdma-reactors N              O(1)-QP IBV_QPT_UD reactor threads for client RDMA (default: 6)\n\
         \x20 --mode a|b                     a=strong quorum commit (default), b=fast async commit\n\
         \x20 --data-dir DIR                 Enable P2 persistent WAL + snapshot in DIR (omit for P1 memory)\n\
         \x20 --wal-sync data|none           WAL sync mode when --data-dir is set (default: data = fdatasync)\n\
         \x20 --wal-segment-mb MB            WAL segment roll size in MB (default: 64)\n\
         \x20 --heartbeat-ms MS              Raft heartbeat interval (default: 50)\n\
         \x20 --election-timeout-ms MIN-MAX  Raft election timeout range (default: 150-300)\n\
         \x20 --reserve-chunk N              Stripes per ReserveRanges chunk (default: 65536)\n\
         \x20 --batch-size N                 Max entries per CommitAllocs batch (default: 4096)\n\
         \x20 --batch-wait-us US|auto        Adaptive wait (RDMA: auto, TCP: 0, 0 disables)\n\
         \x20 --batch-inflight N             Max pipelined CommitAllocs writes per shard (default: 2)\n\
         \x20 --snapshot-logs N              Snapshot interval in Raft logs (default: 20000)\n\
         \x20 --lease-scan-ms MS             Session expiry / reclaim scan interval (default: 1000)\n\
         \x20 --workers N                    Business Tokio worker threads (default: num CPUs)\n\
         \x20 --stripe-groups N              Total stripe groups across shards (default: max(8, raft-shards))\n\
         \x20 --push-interval-ms MS          Periodic ConfigPush test broadcast on shard 0 (default: 0)\n\
         \x20 --pprof-listen HOST:PORT       HTTP jemalloc pprof listen address for /debug/pprof/heap (default: disabled)\n\
         \x20 --stats-sec S                  Stats log interval in seconds (default: 5)\n\
         \x20 --audit-every N                Print 1 in N audited requests (default: 0)"
    );
}

const AUTO_BATCH_WAIT_US: u64 = 750;

fn main() -> Result<()> {
    let mut node_id: u64 = 1;
    let mut listen = String::from("0.0.0.0:9527");
    let mut raft_listen: Option<String> = None;
    let mut peers_arg: Option<String> = None;
    let mut raft_shards: usize = 1;
    let mut raft_transport = TransportKind::Tcp;
    let mut client_rdma_ud_enabled = false;
    let mut rdma_reactors: usize = 6;
    let mut rdma_stripes: usize = 1;
    let mut snapshot_builders: usize = 0;
    let mut rdma_cfg = RdmaConfig::default();
    let mut mode = AllocMode::Strong;
    let mut data_dir: Option<PathBuf> = None;
    let mut wal_sync = WalSyncMode::Data;
    let mut wal_segment_bytes: u64 = DEFAULT_WAL_SEGMENT_BYTES;
    let mut heartbeat_ms: u64 = 50;
    let mut election_min_ms: u64 = 150;
    let mut election_max_ms: u64 = 300;
    let mut reserve_chunk: u64 = 65536;
    let mut batch_size: usize = 4096;
    let mut batch_wait_us = None;
    let mut batch_inflight: usize = 2;
    let mut snapshot_logs: u64 = 20_000;
    let mut lease_scan_ms: u64 = 1000;
    let mut workers: usize = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let mut stripe_groups: u32 = 8;
    let mut push_interval_ms: u64 = 0;
    let mut pprof_listen: Option<String> = None;
    let mut stats_sec: u64 = 5;
    let mut audit_every: u64 = 0;

    let args: Vec<String> = env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--node-id" if i + 1 < args.len() => {
                node_id = args[i + 1].parse().context("invalid --node-id")?;
                i += 2;
            }
            "--listen" if i + 1 < args.len() => {
                listen = args[i + 1].clone();
                i += 2;
            }
            "--raft-listen" if i + 1 < args.len() => {
                raft_listen = Some(args[i + 1].clone());
                i += 2;
            }
            "--peers" if i + 1 < args.len() => {
                peers_arg = Some(args[i + 1].clone());
                i += 2;
            }
            "--raft-shards" if i + 1 < args.len() => {
                raft_shards = args[i + 1]
                    .parse::<usize>()
                    .context("invalid --raft-shards")?
                    .max(1);
                i += 2;
            }
            "--mode" if i + 1 < args.len() => {
                mode = match args[i + 1].to_ascii_lowercase().as_str() {
                    "a" | "strong" => AllocMode::Strong,
                    "b" | "fast" => AllocMode::Fast,
                    other => bail!("invalid --mode '{other}' (expected a or b)"),
                };
                i += 2;
            }
            "--data-dir" if i + 1 < args.len() => {
                data_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--raft-transport" if i + 1 < args.len() => {
                raft_transport = match args[i + 1].to_ascii_lowercase().as_str() {
                    "tcp" => TransportKind::Tcp,
                    "rdma" => TransportKind::Rdma,
                    other => bail!("invalid --raft-transport '{other}' (expected tcp or rdma)"),
                };
                i += 2;
            }
            "--client-transport" if i + 1 < args.len() => {
                match args[i + 1].to_ascii_lowercase().as_str() {
                    "tcp" => {
                        client_rdma_ud_enabled = false;
                    }
                    "rdma" => {
                        client_rdma_ud_enabled = true;
                    }
                    other => {
                        bail!("invalid --client-transport '{other}' (expected tcp or rdma)")
                    }
                }
                i += 2;
            }
            "--rdma-dev" if i + 1 < args.len() => {
                rdma_cfg.dev = Some(args[i + 1].clone());
                i += 2;
            }
            "--rdma-gid-idx" if i + 1 < args.len() => {
                rdma_cfg.gid_idx = args[i + 1].parse().context("invalid --rdma-gid-idx")?;
                i += 2;
            }
            "--rdma-poll-us" if i + 1 < args.len() => {
                rdma_cfg.poll_us = args[i + 1].parse().context("invalid --rdma-poll-us")?;
                i += 2;
            }
            "--snapshot-builders" if i + 1 < args.len() => {
                snapshot_builders = args[i + 1].parse().context("invalid --snapshot-builders")?;
                i += 2;
            }
            "--raft-rdma-stripes" if i + 1 < args.len() => {
                rdma_stripes = args[i + 1]
                    .parse()
                    .context("invalid --raft-rdma-stripes")?;
                if rdma_stripes == 0 {
                    bail!("--raft-rdma-stripes must be positive");
                }
                i += 2;
            }
            "--rdma-reactors" if i + 1 < args.len() => {
                rdma_reactors = args[i + 1].parse().context("invalid --rdma-reactors")?;
                i += 2;
            }
            "--wal-sync" if i + 1 < args.len() => {
                wal_sync = match args[i + 1].to_ascii_lowercase().as_str() {
                    "data" | "fdatasync" => WalSyncMode::Data,
                    "none" | "off" => WalSyncMode::None,
                    other => bail!("invalid --wal-sync '{other}' (expected data or none)"),
                };
                i += 2;
            }
            "--wal-segment-mb" if i + 1 < args.len() => {
                let mb: u64 = args[i + 1].parse().context("invalid --wal-segment-mb")?;
                wal_segment_bytes = mb.max(1) * 1024 * 1024;
                i += 2;
            }
            "--heartbeat-ms" if i + 1 < args.len() => {
                heartbeat_ms = args[i + 1].parse().context("invalid --heartbeat-ms")?;
                i += 2;
            }
            "--election-timeout-ms" if i + 1 < args.len() => {
                let (lo, hi) = parse_election_timeout(&args[i + 1])?;
                election_min_ms = lo;
                election_max_ms = hi;
                i += 2;
            }
            "--reserve-chunk" if i + 1 < args.len() => {
                reserve_chunk = args[i + 1].parse().context("invalid --reserve-chunk")?;
                i += 2;
            }
            "--batch-size" if i + 1 < args.len() => {
                batch_size = args[i + 1].parse().context("invalid --batch-size")?;
                if batch_size == 0 {
                    bail!("--batch-size must be positive");
                }
                i += 2;
            }
            "--batch-wait-us" if i + 1 < args.len() => {
                batch_wait_us = Some(match args[i + 1].as_str() {
                    "auto" => AUTO_BATCH_WAIT_US,
                    value => value.parse::<u64>().context("invalid --batch-wait-us")?,
                });
                i += 2;
            }
            "--batch-inflight" if i + 1 < args.len() => {
                batch_inflight = args[i + 1].parse().context("invalid --batch-inflight")?;
                i += 2;
            }
            "--snapshot-logs" if i + 1 < args.len() => {
                snapshot_logs = args[i + 1].parse().context("invalid --snapshot-logs")?;
                i += 2;
            }
            "--lease-scan-ms" if i + 1 < args.len() => {
                lease_scan_ms = args[i + 1].parse().context("invalid --lease-scan-ms")?;
                i += 2;
            }
            "--workers" if i + 1 < args.len() => {
                workers = args[i + 1].parse().context("invalid --workers")?;
                i += 2;
            }
            "--stripe-groups" if i + 1 < args.len() => {
                stripe_groups = args[i + 1].parse().context("invalid --stripe-groups")?;
                i += 2;
            }
            "--push-interval-ms" if i + 1 < args.len() => {
                push_interval_ms = args[i + 1].parse().context("invalid --push-interval-ms")?;
                i += 2;
            }
            "--pprof-listen" if i + 1 < args.len() => {
                pprof_listen = Some(args[i + 1].clone());
                i += 2;
            }
            "--stats-sec" if i + 1 < args.len() => {
                stats_sec = args[i + 1].parse().context("invalid --stats-sec")?;
                i += 2;
            }
            "--audit-every" if i + 1 < args.len() => {
                audit_every = args[i + 1].parse().context("invalid --audit-every")?;
                i += 2;
            }
            "-h" | "--help" => {
                print_usage(&args[0]);
                return Ok(());
            }
            other => {
                print_usage(&args[0]);
                bail!("unknown argument: {other}");
            }
        }
    }

    stripe_groups = stripe_groups.max(raft_shards as u32);
    let listen_port = extract_port(&listen);
    let (eff_raft_listen, peers) = match peers_arg {
        Some(raw) => {
            let p = parse_peers(&raw, listen_port)?;
            let rl = raft_listen.unwrap_or_else(|| {
                p.get(&node_id)
                    .map(|n| n.raft_addr.clone())
                    .unwrap_or_else(|| format!("0.0.0.0:{}", listen_port + 1))
            });
            (rl, p)
        }
        None => {
            let rl = raft_listen.unwrap_or_else(|| "127.0.0.1:0".to_string());
            let mut p = BTreeMap::new();
            p.insert(
                node_id,
                PmNode {
                    raft_addr: rl.clone(),
                    client_addr: listen.clone(),
                },
            );
            (rl, p)
        }
    };

    // Open ONE shared RDMA HCA context + PD whenever either Raft or Client RDMA is requested.
    let shared_rdma_ctx = if raft_transport == TransportKind::Rdma || client_rdma_ud_enabled {
        let ctx = PmRdmaContext::open(&rdma_cfg, &eff_raft_listen)
            .with_context(|| format!("failed to initialize RDMA context on {eff_raft_listen}"))?;
        Some(ctx)
    } else {
        None
    };
    let raft_rdma_ctx = if raft_transport == TransportKind::Rdma {
        shared_rdma_ctx.clone()
    } else {
        None
    };
    let batch_wait_us = batch_wait_us.unwrap_or(if raft_transport == TransportKind::Rdma {
        AUTO_BATCH_WAIT_US
    } else {
        0
    });
    let n_rx = rdma_reactors.clamp(1, 32);
    let client_rdma_ud_pool = if client_rdma_ud_enabled {
        let ctx = shared_rdma_ctx
            .clone()
            .context("missing shared RDMA context")?;
        let pool = RdmaUdReactorPool::new(
            ctx,
            n_rx,
            4096,
            4096,
            rdma_cfg.poll_us,
            "pm-cli-ud",
        )
        .context("failed to start client RDMA UD reactor pool")?;
        Some(pool)
    } else {
        None
    };

    #[cfg(feature = "otel")]
    otel::init("pm-server", format!("{}-{}", node_id, std::process::id()));
    let started = start_multi_raft(RaftClusterConfig {
        node_id,
        raft_listen: eff_raft_listen,
        peers,
        num_shards: raft_shards,
        heartbeat_ms,
        election_timeout_min_ms: election_min_ms,
        election_timeout_max_ms: election_max_ms,
        snapshot_logs_since_last: snapshot_logs,
        num_stripe_groups: stripe_groups,
        data_dir,
        wal_sync,
        wal_segment_bytes,
        rdma_ctx: raft_rdma_ctx,
        rdma_poll_us: rdma_cfg.poll_us,
        rdma_stripes,
        snapshot_builders,
    })?;

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(workers.max(1))
        .thread_name("pm-srv-worker")
        .enable_all()
        .build()
        .context("failed to build business tokio runtime")?;

    // Keep the Raft runtime on the synchronous stack. Dropping a Tokio
    // runtime inside this future would mask startup errors (e.g. bind).
    // Schedule RDMA group commits alongside OpenRaft so the write and its
    // completion do not wake a second runtime. Client RPCs, watches and
    // slow paths remain on the business runtime.
    let commit_runtime = if raft_transport == TransportKind::Rdma {
        started.raft_rt.handle()
    } else {
        rt.handle()
    };
    let shard_handles = &started.shards;
    rt.block_on(async move {
        let listener = TcpListener::bind(&listen)
            .await
            .with_context(|| format!("failed to bind {listen}"))?;

        if let Some(pprof_addr) = pprof_listen {
            let bound = pm_pprof::spawn_pprof_server(&pprof_addr).await?;
            println!("[pm_pprof] listening on http://{bound}/debug/pprof/heap");
        }

        let mut shard_runtimes = Vec::with_capacity(shard_handles.len());
        let num_shards = shard_handles.len();
        for h in shard_handles {
            let hint_fn: Arc<dyn Fn() -> Option<String> + Send + Sync> = {
                let r = h.raft.clone();
                Arc::new(move || current_leader_client_addr(&r))
            };
            let batcher = CommitBatcher::spawn(
                commit_runtime,
                #[cfg(feature = "otel")]
                h.shard_id,
                h.raft.clone(),
                batch_size,
                batch_wait_us,
                batch_inflight,
                hint_fn,
            )?;
            shard_runtimes.push(Arc::new(ShardRuntime {
                node_id,
                shard_id: h.shard_id,
                num_shards,
                mode,
                reserve_chunk: reserve_chunk.max(64),
                raft: h.raft.clone(),
                shared: h.shared.clone(),
                batcher,
                term_alloc: ArcSwap::from_pointee(TermAllocState::inactive()),
                batch_reqs: PaddedAtomic::new(0),
                total_extents: PaddedAtomic::new(0),
                audit_every,
            }));
        }

        let state = Arc::new(PmServerState {
            node_id,
            shards: shard_runtimes,
            push_seq: PaddedAtomic::new(0x9000_0000_0000_0000),
            ping_reqs: PaddedAtomic::new(0),
            audit_every,
        });
        let hub = BroadcastHub::default();

        let cli_tr_desc = if let Some(ud_pool) = &client_rdma_ud_pool {
            format!(
                "rdma({} qps={}x1 rx={}x4096 poll_us={})+tcp",
                ud_pool.ctx.info,
                ud_pool.num_reactors(),
                ud_pool.num_reactors(),
                rdma_cfg.poll_us
            )
        } else {
            "tcp".to_string()
        };
        println!(
            "[pm_server] node={} listening on {} | client_transport={} | shards={} mode={:?} | workers={} | stripe_groups={} | reserve_chunk={} | batch={}/{}us | push_ms={}",
            node_id, listen, cli_tr_desc, num_shards, mode, workers, stripe_groups, reserve_chunk, batch_size, batch_wait_us, push_interval_ms
        );

        // 1. Per-shard leader transition watchers.
        for sh in &state.shards {
            let sh_w = sh.clone();
            let st_w = state.clone();
            let hub_w = hub.clone();
            tokio::spawn(async move {
                let mut metrics_rx = sh_w.raft.metrics();
                let mut armed_term: u64 = 0;

                loop {
                    let m = metrics_rx.borrow().clone();
                    let is_leader =
                        m.state == ServerState::Leader && m.current_leader == Some(sh_w.node_id);

                    if is_leader && m.current_term != armed_term {
                        let new_term = m.current_term;
                        sh_w.term_alloc
                            .store(Arc::new(TermAllocState::inactive()));

                        let t0 = Instant::now();
                        if let Err(e) = sh_w.raft.ensure_linearizable().await {
                            eprintln!(
                                "[pm_raft] node={} shard={} term={} ensure_linearizable err: {e}",
                                sh_w.node_id, sh_w.shard_id, new_term
                            );
                            tokio::time::sleep(Duration::from_millis(20)).await;
                            continue;
                        }

                        let ng = sh_w.shared.num_groups.load(Ordering::Acquire) as u32;
                        let requests: Vec<(u32, u64)> =
                            (0..ng).map(|g| (g, sh_w.reserve_chunk)).collect();
                        let cmd = PmCommand::ReserveRanges {
                            term: new_term,
                            requests,
                        };
                        match sh_w.raft.client_write(cmd).await {
                            Ok(w) => {
                                if let PmResponse::Reserved(chunks) = w.data {
                                    let low_wm = (sh_w.reserve_chunk / 4).max(16);
                                    let alloc_state =
                                        TermAllocState::from_chunks(new_term, &chunks, low_wm);
                                    sh_w.term_alloc.store(Arc::new(alloc_state));
                                    armed_term = new_term;

                                    let ver = sh_w.shared.layout_version.load(Ordering::Acquire);
                                    let push_req_id =
                                        st_w.push_seq.0.fetch_add(1, Ordering::Relaxed) + 1;
                                    let ev = ConfigPushEvent {
                                        req_id: push_req_id,
                                        config_version: ver,
                                        reason: format!(
                                            "leader_elected_node{}_shard{}_term{}",
                                            sh_w.node_id, sh_w.shard_id, new_term
                                        ),
                                    };
                                    let sent =
                                        hub_w.broadcast(OpCode::OpConfigPush as u16, &ev);
                                    println!(
                                        "[pm_raft] node={} shard={} ARMED leader term={} groups={} chunk={} warmup={:.2}ms push_conns={}",
                                        sh_w.node_id,
                                        sh_w.shard_id,
                                        new_term,
                                        chunks.len(),
                                        sh_w.reserve_chunk,
                                        t0.elapsed().as_secs_f64() * 1000.0,
                                        sent
                                    );
                                }
                            }
                            Err(e) => {
                                eprintln!(
                                    "[pm_raft] node={} shard={} term={} ReserveRanges failed: {e}",
                                    sh_w.node_id, sh_w.shard_id, new_term
                                );
                                tokio::time::sleep(Duration::from_millis(20)).await;
                                continue;
                            }
                        }
                    } else if !is_leader && armed_term != 0 {
                        sh_w.term_alloc
                            .store(Arc::new(TermAllocState::inactive()));
                        armed_term = 0;
                    }

                    if metrics_rx.changed().await.is_err() {
                        break;
                    }
                }
            });
        }

        // 2. Layout change push broadcaster (shard 0 owns global layout_version).
        {
            let sh0 = state.shards[0].clone();
            let st_l = state.clone();
            let hub_l = hub.clone();
            let mut lrx = sh0.shared.layout_tx.subscribe();
            tokio::spawn(async move {
                while let Ok((ver, reason)) = lrx.recv().await {
                    if current_leader_term_if_self(&sh0.raft, st_l.node_id).is_some() {
                        let push_req_id = st_l.push_seq.0.fetch_add(1, Ordering::Relaxed) + 1;
                        let ev = ConfigPushEvent {
                            req_id: push_req_id,
                            config_version: ver,
                            reason,
                        };
                        hub_l.broadcast(OpCode::OpConfigPush as u16, &ev);
                    }
                }
            });
        }

        // 3. Optional periodic ConfigPush (on shard 0 leader).
        if push_interval_ms > 0 {
            let sh0 = state.shards[0].clone();
            let nid = state.node_id;
            tokio::spawn(async move {
                let mut ticker = tokio::time::interval(Duration::from_millis(push_interval_ms));
                ticker.tick().await;
                loop {
                    ticker.tick().await;
                    if current_leader_term_if_self(&sh0.raft, nid).is_none() {
                        continue;
                    }
                    let cmd = PmCommand::UpdateLayout {
                        add_groups: Vec::new(),
                        reason: format!("periodic_push_node{}", nid),
                    };
                    let _ = sh0.raft.client_write(cmd).await;
                }
            });
        }

        // 4. Background session lease expiry & abandoned-range reclaimer across all local leader shards.
        if lease_scan_ms > 0 {
            let st_scan = state.clone();
            tokio::spawn(async move {
                let mut ticker = tokio::time::interval(Duration::from_millis(lease_scan_ms));
                ticker.tick().await;
                loop {
                    ticker.tick().await;
                    let now = now_unix_ms();
                    for sh in &st_scan.shards {
                        let Some(leader_uptime) = sh.term_alloc.load().leader_uptime_ms() else {
                            continue;
                        };

                        let expired = sh.shared.expired_sessions_past_grace(now, leader_uptime);
                        for sid in expired {
                            let _ = sh
                                .raft
                                .client_write(PmCommand::ReleaseSession {
                                    session_id: sid,
                                    now_ms: now,
                                    force: false,
                                })
                                .await;
                        }

                        if leader_uptime >= 5_000 {
                            let reclaimable = sh.shared.compute_reclaimable_abandoned();
                            if !reclaimable.is_empty() {
                                let _ = sh
                                    .raft
                                    .client_write(PmCommand::ReclaimAbandoned {
                                        ranges: reclaimable,
                                    })
                                    .await;
                            }
                        }
                    }
                }
            });
        }

        // 5. Periodic aggregated stats reporter across all shards.
        if stats_sec > 0 {
            let (st_stat, hub_stat) = (state.clone(), hub.clone());
            tokio::spawn(async move {
                let mut ticker = tokio::time::interval(Duration::from_secs(stats_sec));
                ticker.tick().await;
                let mut prev_reqs = 0u64;
                let mut prev_exts = 0u64;
                let mut prev_batches = 0u64;
                let mut prev_entries = 0u64;
                loop {
                    ticker.tick().await;
                    let cur_reqs = st_stat.total_reqs();
                    let cur_exts = st_stat.total_extents();
                    let cur_batches = st_stat.total_raft_batches();
                    let cur_entries = st_stat.total_raft_entries();

                    let d_reqs = cur_reqs.saturating_sub(prev_reqs);
                    let d_exts = cur_exts.saturating_sub(prev_exts);
                    let d_batches = cur_batches.saturating_sub(prev_batches);
                    let d_entries = cur_entries.saturating_sub(prev_entries);
                    prev_reqs = cur_reqs;
                    prev_exts = cur_exts;
                    prev_batches = cur_batches;
                    prev_entries = cur_entries;

                    let qps = (d_reqs as f64) / (stats_sec as f64);
                    let ext_ps = (d_exts as f64) / (stats_sec as f64);
                    let raft_ps = (d_batches as f64) / (stats_sec as f64);
                    let avg_batch = if d_batches > 0 {
                        (d_entries as f64) / (d_batches as f64)
                    } else {
                        0.0
                    };

                    let mut leader_cnt = 0usize;
                    let mut total_sessions = 0usize;
                    for sh in &st_stat.shards {
                        if sh.term_alloc.load().is_active() {
                            leader_cnt += 1;
                        }
                        total_sessions += sh.shared.num_sessions();
                    }

                    let m0 = st_stat.shards[0].raft.metrics().borrow().clone();
                    println!(
                        "[pm_server stats] node={} leaders={}/{} s0_role={:?} s0_term={} | conns={} | rpc_qps={:.1} | extents/s={:.1} | raft_commits/s={:.1} (avg_batch={:.1}) | sessions={} | cfg_ver={}",
                        st_stat.node_id,
                        leader_cnt,
                        st_stat.shards.len(),
                        m0.state,
                        m0.current_term,
                        hub_stat.active_conns(),
                        qps,
                        ext_ps,
                        raft_ps,
                        avg_batch,
                        total_sessions,
                        st_stat.shards[0].shared.layout_version.load(Ordering::Relaxed),
                    );
                }
            });
        }

        let st_fast = state.clone();
        let st_slow = state.clone();
        serve_async(
            listener,
            4096,
            hub,
            client_rdma_ud_pool,
            move |wire_id, op, body, sink, rt| {
                st_fast.try_handle_frame_fast(wire_id, op, body, sink, rt)
            },
            move |wire_id, op, body| st_slow.clone().handle_frame(wire_id, op, body),
        )
        .await
        .context("server terminated with error")?;

        Ok(())
    })
}

#[cfg(all(test, target_os = "linux"))]
mod pprof_tests {
    #[tokio::test]
    async fn jemalloc_pprof_heap_dump_produces_gzip_profile() {
        let mut buf: Vec<u8> = Vec::with_capacity(2 * 1024 * 1024);
        buf.resize(2 * 1024 * 1024, 0xAB);
        let pprof = pm_pprof::handle_get_heap()
            .await
            .expect("dump_pprof failed");
        assert!(pprof.len() > 20, "expected non-empty heap pprof payload");
        assert_eq!(&pprof[0..2], &[0x1f, 0x8b], "expected gzip header");
        drop(buf);
    }
}

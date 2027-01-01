mod alloc;
#[cfg(feature = "otel")]
use pm_proto::otel;
#[cfg(test)]
mod allocation_tests;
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
use smallvec::SmallVec;
use tokio::{net::TcpListener, runtime::Handle, sync::mpsc::error::TrySendError};

use alloc::{PaddedAtomic, TermAllocState};
use pm_proto::{
    proto::{
        AttachOwnerReq, AttachOwnerResp, BatchAllocExtentsReq, BatchAllocExtentsResp,
        BatchRenewOwnersReq, BatchRenewOwnersResp, BatchRenewSessionsReq, BatchRenewSessionsResp,
        BatchSealOwnersReq, BatchSealOwnersResp, ConfigPushEvent, ExtentAllocItem,
        ExtentAllocResult, ExtentDescriptor, OpCode, OwnerRenewResult, OwnerSealResult, PingReq,
        PingResp, ReleaseOwnerReq, ReleaseOwnerResp, ReleaseSessionReq, ReleaseSessionResp,
        SessionRenewResult, Status, UnitRun,
    },
    transport::{
        encode_empty_frame, encode_proto_frame, request_shard, shard_for_session, FLAG_ERR,
        STATUS_NOT_LEADER, STATUS_OK, STATUS_OWNER_MISMATCH, STATUS_QUORUM_UNAVAILABLE,
        STATUS_RETRY_LATER,
    },
};
use pm_rdma::{PmRdmaContext, RdmaConfig, RdmaUdReactorPool, TransportKind};
use raft::{
    batcher::{
        map_raft_write_err, BatchCommitError, CommitBatcher, CommitSlot, PendingAllocEntry,
        PendingAllocItem, PendingItems,
    },
    current_leader_client_addr, current_leader_term_if_self,
    log_store::{WalSyncMode, DEFAULT_WAL_SEGMENT_BYTES},
    start_multi_raft,
    state_machine::{
        classify_grows, AllocReplay, Claim, Claims, CompactExtent, LastAlloc, PmCommand,
        PmResponse, OwnerTotals, SmSharedView, DEFAULT_SESSION_TTL_MS, DEFAULT_UNITS_PER_EXTENT,
    },
    PmNode, PmRaft, RaftClusterConfig,
};
use server::{serve_async, BroadcastHub, ClientSink, DispatchOutcome};

// Only for externally visible timestamps and replicated owner leases.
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

/// Cut the Unit ranges of one grow into its Extents, in logical order. An Extent holds
/// `units` consecutive Units, so an Extent that straddles two ranges carries one run
/// per range; multiple Units within one Extent need not be physically contiguous.
#[inline]
fn expand_extents(
    owner_id: String,
    session_id: String,
    global_gid: u32,
    ranges: impl Iterator<Item = (u64, u64)>,
    gen_start: u64,
    ext_count: u32,
    units: u32,
) -> ExtentAllocResult {
    let mut extents = Vec::with_capacity(ext_count as usize);
    let mut runs: Vec<UnitRun> = Vec::new();
    let mut need = units.max(1);
    for (s, e) in ranges {
        let mut pos = s;
        while pos < e {
            let take = (e - pos).min(need as u64) as u32;
            runs.push(UnitRun {
                base_stripe_idx: pos,
                unit_count: take,
            });
            pos += take as u64;
            need -= take;
            if need == 0 {
                extents.push(ExtentDescriptor {
                    stripe_group_id: global_gid,
                    unit_runs: std::mem::take(&mut runs),
                    generation: gen_start + extents.len() as u64,
                    rolling_hash: 0,
                });
                need = units.max(1);
            }
        }
    }
    ExtentAllocResult {
        owner_id,
        extents,
        session_id,
    }
}

/// Expand a replayed request in item order; the descriptors equal the first response.
#[inline]
fn expand_replay(
    ids: &[(String, String)],
    replay: &AllocReplay,
    shard_id: usize,
    num_shards: usize,
    units: u32,
) -> Vec<ExtentAllocResult> {
    let items = replay.as_slice();
    let mut results = Vec::with_capacity(items.len());
    for (i, item) in items.iter().enumerate() {
        let (owner_id, session_id) = ids.get(i).cloned().unwrap_or_default();
        let ranges = std::iter::once((item.range_start, item.range_end))
            .chain(item.extra_ranges.iter().copied());
        results.push(expand_extents(
            owner_id,
            session_id,
            to_global_group_id(item.group_id, shard_id, num_shards),
            ranges,
            item.gen_start,
            item.ext_count,
            units,
        ));
    }
    results
}

/// Reserve every item's target before the pool is touched. `Ok(true)`: a target may
/// already be applied, so the replicated state must decide. `Err`: an identical
/// request is in flight. Either way the request keeps no grant.
fn claim(totals: &OwnerTotals, batch: &mut AllocBatch) -> Result<bool, BatchCommitError> {
    let now_ms = now_unix_ms();
    for item in batch.remaining.as_slice() {
        match totals.claim(
            &item.owner_id,
            item.count as u64,
            item.target_total,
            now_ms,
            &item.session_id,
            item.used_units,
        ) {
            Claim::Granted(grant) => batch.claims.push(grant),
            Claim::InFlight => {
                batch.claims.release_all();
                return Err(BatchCommitError::RetryLater(
                    "identical request in flight".into(),
                ));
            }
            Claim::CheckState => {
                batch.claims.release_all();
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// A reply to one allocation request. Errors carry no results.
fn alloc_frame(
    wire_id: u64,
    op: u16,
    req_id: u64,
    status: Option<Status>,
    results: Vec<ExtentAllocResult>,
) -> Bytes {
    encode_proto_frame(
        wire_id,
        op,
        0,
        &BatchAllocExtentsResp {
            req_id,
            status,
            results,
        },
    )
}

/// A fan-out client addresses one shard per request: every owner it names must
/// route to the same shard, so one request can never reach another shard's owners.
const CROSS_SHARD_MSG: &str = "all owners of one request must belong to the same shard";

/// One item never spans more than this, so a single request cannot hold an
/// unbounded run of a group.
const MAX_EXTENTS_PER_ITEM: u32 = 1024;

/// Reject what the target rule cannot express, before any state is touched.
fn invalid_items(items: &[ExtentAllocItem]) -> Option<&'static str> {
    for (i, item) in items.iter().enumerate() {
        if item.count == 0 {
            return Some("count must be at least 1 extent");
        }
        if item.count > MAX_EXTENTS_PER_ITEM {
            return Some("count must not exceed 1024 extents per item");
        }
        if item.session_id.is_empty() {
            return Some("session_id must not be empty");
        }
        if items[..i]
            .iter()
            .any(|seen| seen.owner_id == item.owner_id)
        {
            return Some("items must name distinct owners");
        }
    }
    None
}

/// One request in flight. Only advance the iterator after the local pool has
/// granted that item: a stalled request keeps its prefix and never draws twice.
struct AllocBatch {
    wire_id: u64,
    op: u16,
    req_id: u64,
    remaining: std::vec::IntoIter<ExtentAllocItem>,
    pending: SmallVec<[PendingAllocItem; 1]>,
    results: Vec<ExtentAllocResult>,
    total: u64,
    units: u32,
    /// The targets granted to this request. Dropped with the request unless its
    /// commit takes them over.
    claims: Claims,
    #[cfg(feature = "otel")]
    start: Instant,
}

impl AllocBatch {
    fn new(
        wire_id: u64,
        op: u16,
        req: BatchAllocExtentsReq,
        units: u32,
        #[cfg(feature = "otel")] start: Instant,
    ) -> Self {
        let n = req.items.len();
        Self {
            wire_id,
            op,
            req_id: req.req_id,
            remaining: req.items.into_iter(),
            pending: SmallVec::with_capacity(n),
            results: Vec::with_capacity(n),
            total: 0,
            units,
            claims: Claims::default(),
            #[cfg(feature = "otel")]
            start,
        }
    }

    /// Returns the group that needs a refill, or None when ready to submit.
    fn fill(
        &mut self,
        state: &TermAllocState,
        shard_id: usize,
        num_shards: usize,
        mut refill: impl FnMut(u32),
    ) -> Option<u32> {
        while let Some(item) = self.remaining.as_slice().first() {
            let count = item.count as u64;
            let local_gid = (item.preferred_group_id as usize % state.groups.len()) as u32;
            let need_units = count * self.units.max(1) as u64;
            let Some((ranges, gen_start, need_bg)) =
                state.groups[local_gid as usize].try_alloc(need_units)
            else {
                return Some(local_gid);
            };
            if need_bg {
                refill(local_gid);
            }
            // Cannot panic: `self.remaining.as_slice().first()` returned `Some` above without advancing `self.remaining`.
            let item = self.remaining.next().unwrap();
            let global_gid = to_global_group_id(local_gid, shard_id, num_shards);
            self.total += count;
            let grow = LastAlloc::from_ranges(local_gid, &ranges, gen_start, item.count);
            self.results.push(expand_extents(
                item.owner_id.clone(),
                item.session_id.clone(),
                global_gid,
                ranges.iter().copied(),
                gen_start,
                item.count,
                self.units,
            ));

            self.pending.push(PendingAllocItem {
                owner_id: item.owner_id,
                group_id: local_gid,
                range_start: grow.range_start,
                range_end: grow.range_end,
                extra_ranges: grow.extra_ranges,
                gen_start,
                ttl_ms: item.ttl_sec.saturating_mul(1000),
                target_total: item.target_total,
                session_id: item.session_id,
                used_units: item.used_units,
                session_ttl_ms: item.session_ttl_sec.saturating_mul(1000),
                ext_count: item.count,
            });
        }
        None
    }
}

/// Independent runtime state for one Raft shard (`0..num_shards`).
struct ShardRuntime {
    node_id: u64,
    shard_id: usize,
    num_shards: usize,
    reserve_chunk: u64,
    units_per_extent: u32,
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

    /// The one path for every allocation. Until a queue slot is acquired, this
    /// request owns its grants and no success response can leave the server.
    fn dispatch_alloc(
        self: &Arc<Self>,
        wire_id: u64,
        op: u16,
        req: BatchAllocExtentsReq,
        sink: &ClientSink,
        rt: &Handle,
    ) -> DispatchOutcome {
        #[cfg(feature = "otel")]
        let start = Instant::now();
        let req_id = req.req_id;
        if let Some(msg) = invalid_items(&req.items) {
            return DispatchOutcome::Immediate(alloc_frame(
                wire_id,
                op,
                req_id,
                err_status(-1, msg, None),
                Vec::new(),
            ));
        }
        let alloc_state = self.term_alloc.load();
        if !alloc_state.is_active() {
            let is_leader = current_leader_term_if_self(&self.raft, self.node_id).is_some();
            let (code, msg) = if is_leader {
                (
                    STATUS_RETRY_LATER,
                    "leader warming up initial range reserve",
                )
            } else {
                (STATUS_NOT_LEADER, "not leader for shard")
            };
            return DispatchOutcome::Immediate(alloc_frame(
                wire_id,
                op,
                req_id,
                err_status(code, msg, self.leader_hint()),
                Vec::new(),
            ));
        }
        // Never leave the request thread for a term this node no longer leads.
        if current_leader_term_if_self(&self.raft, self.node_id) != Some(alloc_state.term) {
            return DispatchOutcome::Immediate(alloc_frame(
                wire_id,
                op,
                req_id,
                err_status(STATUS_NOT_LEADER, "not leader for shard", self.leader_hint()),
                Vec::new(),
            ));
        }

        let mut batch = AllocBatch::new(
            wire_id,
            op,
            req,
            self.units_per_extent,
            #[cfg(feature = "otel")]
            start,
        );
        // Reserve every target before drawing from the pool: a retransmission must
        // not allocate twice and a retry must not allocate at all.
        let check_state = match claim(&self.shared.totals, &mut batch) {
            Err(err) => {
                return DispatchOutcome::Immediate(self.alloc_error(wire_id, op, req_id, err));
            }
            Ok(check_state) => check_state,
        };
        if !check_state && self.fill_ready(&mut batch, &alloc_state, rt).is_none() {
            match self.batcher.try_slot() {
                Ok(slot) => {
                    self.submit_alloc(batch, slot, sink, rt);
                    return DispatchOutcome::Dispatched;
                }
                Err(TrySendError::Closed(())) => {
                    return DispatchOutcome::Immediate(self.alloc_error(
                        wire_id,
                        op,
                        req_id,
                        BatchCommitError::RetryLater("batcher closed".into()),
                    ));
                }
                Err(TrySendError::Full(())) => {}
            }
        }

        // Only a request that must wait, or that Raft may already hold, leaves this thread.
        let state = arc_swap::Guard::into_inner(alloc_state);
        DispatchOutcome::Deferred(Box::pin(self.clone().finish_alloc(
            batch,
            state,
            sink.clone(),
            rt.clone(),
            check_state,
        )))
    }

    /// This shard must still lead the term its allocator state was armed for.
    fn check_term(&self, state: &Arc<TermAllocState>) -> Result<(), BatchCommitError> {
        if Arc::ptr_eq(&self.term_alloc.load(), state)
            && current_leader_term_if_self(&self.raft, self.node_id) == Some(state.term)
        {
            Ok(())
        } else {
            Err(BatchCommitError::NotLeader(self.leader_hint()))
        }
    }

    /// A read barrier that could not confirm a majority never answers from local state.
    fn barrier_error(&self, msg: String) -> BatchCommitError {
        if current_leader_term_if_self(&self.raft, self.node_id).is_none() {
            BatchCommitError::NotLeader(self.leader_hint())
        } else {
            BatchCommitError::QuorumUnavailable(msg)
        }
    }

    /// Answer a request whose targets may already be applied. `Ok(Some(frame))`: every
    /// item replays to the extents of its grow, or one of them is refused. `Ok(None)`:
    /// every item is new, so the request continues as if it had just arrived.
    ///
    /// The replicated state is read only behind a Raft linearizable barrier and between
    /// two term checks, so a leader that lost its term never answers from what it
    /// applied before, and a request whose owner has expired is never replayed.
    async fn replayed(
        &self,
        batch: &AllocBatch,
        term_state: &Arc<TermAllocState>,
    ) -> Result<Option<Bytes>, BatchCommitError> {
        self.check_term(term_state)?;
        self.raft
            .ensure_linearizable()
            .await
            .map_err(|e| self.barrier_error(e.to_string()))?;
        let now_ms = now_unix_ms();
        let items = batch.remaining.as_slice();
        let classified = {
            // Cannot panic: `state` RwLock critical sections never panic, so the lock is never poisoned.
            let state = self.shared.state.read().unwrap();
            classify_grows(
                now_ms,
                items.iter().map(|item| {
                    (
                        item.owner_id.as_str(),
                        state.owner(&item.owner_id),
                        item.count as u64,
                        item.target_total,
                        item.session_id.as_str(),
                        item.used_units,
                    )
                }),
            )
        };
        // Leadership may have moved while the barrier ran.
        self.check_term(term_state)?;
        match classified {
            Ok(None) => Ok(None),
            Ok(Some(records)) => {
                let ids: SmallVec<[(String, String); 1]> = items
                    .iter()
                    .map(|it| (it.owner_id.clone(), it.session_id.clone()))
                    .collect();
                let results = expand_replay(
                    &ids,
                    &AllocReplay::from(records),
                    self.shard_id,
                    self.num_shards,
                    self.units_per_extent,
                );
                Ok(Some(alloc_frame(
                    batch.wire_id,
                    batch.op,
                    batch.req_id,
                    ok_status(),
                    results,
                )))
            }
            Err(mismatch) => Ok(Some(self.alloc_error(
                batch.wire_id,
                batch.op,
                batch.req_id,
                BatchCommitError::OwnerMismatch(mismatch),
            ))),
        }
    }

    /// What cannot finish on the request thread: answer a retry from the
    /// replicated state, then wait for whatever the request still needs.
    async fn finish_alloc(
        self: Arc<Self>,
        mut batch: AllocBatch,
        state: Arc<TermAllocState>,
        sink: ClientSink,
        rt: Handle,
        check_state: bool,
    ) -> Option<Bytes> {
        if check_state {
            batch.claims.release_all();
            match self.replayed(&batch, &state).await {
                Ok(Some(frame)) => return Some(frame),
                Ok(None) => {}
                Err(err) => {
                    return Some(self.alloc_error(batch.wire_id, batch.op, batch.req_id, err))
                }
            }
            // Raft holds none of it: take the grants again before drawing.
            match claim(&self.shared.totals, &mut batch) {
                Ok(false) => {}
                Ok(true) => {
                    return Some(self.alloc_error(
                        batch.wire_id,
                        batch.op,
                        batch.req_id,
                        BatchCommitError::RetryLater("owner total changed".into()),
                    ));
                }
                Err(err) => {
                    return Some(self.alloc_error(batch.wire_id, batch.op, batch.req_id, err))
                }
            }
        }
        match self.wait_for_slot(&mut batch, &state, &rt).await {
            Ok(slot) => {
                self.submit_alloc(batch, slot, &sink, &rt);
                None
            }
            Err(err) => Some(self.alloc_error(batch.wire_id, batch.op, batch.req_id, err)),
        }
    }

    #[inline]
    fn fill_ready(
        self: &Arc<Self>,
        batch: &mut AllocBatch,
        state: &Arc<TermAllocState>,
        rt: &Handle,
    ) -> Option<u32> {
        batch.fill(state, self.shard_id, self.num_shards, |gid| {
            if state.groups[gid as usize].try_claim_reserve() {
                let shard = self.clone();
                let state = state.clone();
                rt.spawn(async move {
                    let _ = shard.reserve_group_chunk(state, gid).await;
                });
            }
        })
    }

    async fn wait_for_slot<'a>(
        self: &'a Arc<Self>,
        batch: &mut AllocBatch,
        state: &Arc<TermAllocState>,
        rt: &Handle,
    ) -> Result<CommitSlot<'a>, BatchCommitError> {
        loop {
            // A background refill may already have finished while we waited for
            // the connection permit. A full batch has no remaining items.
            self.check_term(state)?;
            let Some(gid) = self.fill_ready(batch, state, rt) else {
                break;
            };
            let pool = &state.groups[gid as usize];
            if pool.try_claim_reserve() {
                self.reserve_group_chunk(state.clone(), gid).await?;
            } else {
                let _ = tokio::time::timeout(Duration::from_millis(200), pool.wait_reserve()).await;
            }
        }
        let slot = self.batcher.slot().await?;
        self.check_term(state)?;
        Ok(slot)
    }

    fn alloc_error(&self, wire_id: u64, op: u16, req_id: u64, err: BatchCommitError) -> Bytes {
        let status = match err {
            BatchCommitError::NotLeader(hint) => err_status(STATUS_NOT_LEADER, "not leader", hint),
            BatchCommitError::RetryLater(msg) => {
                err_status(STATUS_RETRY_LATER, msg, self.leader_hint())
            }
            BatchCommitError::QuorumUnavailable(msg) => {
                err_status(STATUS_QUORUM_UNAVAILABLE, msg, self.leader_hint())
            }
            // The owner no longer holds what this request was built on, so
            // retrying the same request cannot help.
            BatchCommitError::OwnerMismatch(mismatch) => {
                err_status(STATUS_OWNER_MISMATCH, mismatch.to_string(), None)
            }
        };
        alloc_frame(wire_id, op, req_id, status, Vec::new())
    }

    /// Failure of a control write. Such a request grows no owner, so a
    /// mismatch cannot happen and is reported like any other failure.
    fn write_error(&self, err: BatchCommitError) -> Option<Status> {
        match err {
            BatchCommitError::NotLeader(hint) => err_status(STATUS_NOT_LEADER, "not leader", hint),
            other => err_status(STATUS_RETRY_LATER, other.to_string(), self.leader_hint()),
        }
    }

    /// Submit a request whose items are all drawn. Nothing is answered here: the
    /// reply leaves through the commit callback, once Raft has answered for this
    /// request.
    fn submit_alloc(
        self: &Arc<Self>,
        batch: AllocBatch,
        slot: CommitSlot<'_>,
        sink: &ClientSink,
        rt_handle: &Handle,
    ) {
        let AllocBatch {
            wire_id,
            op,
            req_id,
            results,
            mut pending,
            total: batch_total_extents,
            claims,
            #[cfg(feature = "otel")]
            start,
            ..
        } = batch;
        let num_items = results.len();
        let nth = self.batch_reqs.0.fetch_add(1, Ordering::Relaxed) + 1;
        if batch_total_extents > 0 {
            self.total_extents
                .0
                .fetch_add(batch_total_extents, Ordering::Relaxed);
        }

        if self.audit_every > 0 && (nth % self.audit_every == 0) {
            println!(
                "[audit] shard={} req_id=0x{:016x} op=BATCH_ALLOC_EXTENTS items={} total_extents={}",
                self.shard_id, req_id, num_items, batch_total_extents
            );
        }

        let commit_entry = PendingAllocEntry {
            items: if num_items == 1 {
                // Cannot panic: `AllocBatch::fill` pushes `results` and `pending` in lockstep, so `pending.len() == num_items == 1`.
                PendingItems::One(pending.pop().unwrap())
            } else {
                PendingItems::Many(pending.into_vec())
            },
            claims,
        };
        let resp = BatchAllocExtentsResp {
            req_id,
            status: ok_status(),
            results,
        };
        let ok_frame = encode_proto_frame(wire_id, op, 0, &resp);
        let saved_ids: SmallVec<[(String, String); 1]> = resp
            .results
            .into_iter()
            .map(|r| (r.owner_id, r.session_id))
            .collect();

        let sink_c = sink.clone();
        let rt_c = rt_handle.clone();
        let sh_c = self.clone();

        #[cfg(feature = "otel")]
        let submitted = std::time::Instant::now();
        slot.submit(
            commit_entry,
            Box::new(move |res| {
                #[cfg(feature = "otel")]
                let ready = std::time::Instant::now();
                let frame = match res {
                    Ok(None) => ok_frame,
                    // Raft already holds this request: return the extents of its grow.
                    Ok(Some(replay)) => alloc_frame(
                        wire_id,
                        op,
                        req_id,
                        ok_status(),
                        expand_replay(
                            &saved_ids,
                            &replay,
                            sh_c.shard_id,
                            sh_c.num_shards,
                            sh_c.units_per_extent,
                        ),
                    ),
                    Err(err) => sh_c.alloc_error(wire_id, op, req_id, err),
                };
                sink_c.send_reply(frame, &rt_c);
                #[cfg(feature = "otel")]
                otel::record(
                    "pm.server.alloc",
                    sh_c.shard_id,
                    num_items,
                    start,
                    &[("submitted", submitted), ("ready", ready)],
                );
            }),
        );
    }

    async fn handle_attach_owner(
        self: &Arc<Self>,
        wire_id: u64,
        op: u16,
        req: AttachOwnerReq,
    ) -> Bytes {
        if current_leader_term_if_self(&self.raft, self.node_id).is_none() {
            let resp = AttachOwnerResp {
                req_id: req.req_id,
                status: err_status(STATUS_NOT_LEADER, "not leader", self.leader_hint()),
                attached_count: 0,
            };
            return encode_proto_frame(wire_id, op, 0, &resp);
        }
        if req.session_id.is_empty() {
            let resp = AttachOwnerResp {
                req_id: req.req_id,
                status: err_status(-1, "session_id must not be empty", None),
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
                    let resp = AttachOwnerResp {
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
                unit_runs: e
                    .unit_runs
                    .into_iter()
                    .map(|r| (r.base_stripe_idx, r.unit_count))
                    .collect(),
                generation: e.generation,
                rolling_hash: e.rolling_hash,
            });
        }

        let cmd = PmCommand::AttachOwner {
            owner_id: req.owner_id,
            session_id: req.session_id,
            session_ttl_ms: req.session_ttl_sec.saturating_mul(1000),
            used_units: req.used_units,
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
                } => AttachOwnerResp {
                    req_id: req.req_id,
                    status: ok_status(),
                    attached_count,
                },
                _ => AttachOwnerResp {
                    req_id: req.req_id,
                    status: err_status(
                        -1,
                        "extent not attachable: held by another owner, still in the live reservation, or out of bounds",
                        None,
                    ),
                    attached_count: 0,
                },
            },
            Err(e) => AttachOwnerResp {
                req_id: req.req_id,
                status: self.write_error(map_raft_write_err(e, &hint_fn)),
                attached_count: 0,
            },
        };
        encode_proto_frame(wire_id, op, 0, &resp)
    }

    async fn handle_release_owner(
        self: &Arc<Self>,
        wire_id: u64,
        op: u16,
        req: ReleaseOwnerReq,
    ) -> Bytes {
        if current_leader_term_if_self(&self.raft, self.node_id).is_none() {
            let resp = ReleaseOwnerResp {
                req_id: req.req_id,
                status: err_status(STATUS_NOT_LEADER, "not leader", self.leader_hint()),
                released_extents: 0,
            };
            return encode_proto_frame(wire_id, op, 0, &resp);
        }

        let cmd = PmCommand::ReleaseOwner {
            owner_id: req.owner_id,
            session_id: req.session_id,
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
                ReleaseOwnerResp {
                    req_id: req.req_id,
                    status: ok_status(),
                    released_extents,
                }
            }
            Err(e) => ReleaseOwnerResp {
                req_id: req.req_id,
                status: self.write_error(map_raft_write_err(e, &hint_fn)),
                released_extents: 0,
            },
        };
        encode_proto_frame(wire_id, op, 0, &resp)
    }

    /// Extend the lease of every owner the request names, in request order. Only an
    /// owner that exists and still holds a live lease is extended, by its own TTL.
    async fn handle_batch_renew_owners(
        self: &Arc<Self>,
        wire_id: u64,
        op: u16,
        req: BatchRenewOwnersReq,
    ) -> Bytes {
        if current_leader_term_if_self(&self.raft, self.node_id).is_none() {
            let resp = BatchRenewOwnersResp {
                req_id: req.req_id,
                status: err_status(STATUS_NOT_LEADER, "not leader", self.leader_hint()),
                results: Vec::new(),
            };
            return encode_proto_frame(wire_id, op, 0, &resp);
        }

        let items = req.items;
        let cmd = PmCommand::RenewOwners {
            items: items
                .iter()
                .map(|i| (i.owner_id.clone(), i.session_id.clone(), i.used_units))
                .collect(),
            now_ms: now_unix_ms(),
        };
        let hint_fn: Arc<dyn Fn() -> Option<String> + Send + Sync> = {
            let r = self.raft.clone();
            Arc::new(move || current_leader_client_addr(&r))
        };

        let resp = match self.raft.client_write(cmd).await {
            Ok(w) => match w.data {
                PmResponse::Renewed(renewed) => BatchRenewOwnersResp {
                    req_id: req.req_id,
                    status: ok_status(),
                    results: items
                        .into_iter()
                        .zip(renewed)
                        .map(|(item, renewed)| OwnerRenewResult {
                            owner_id: item.owner_id,
                            renewed,
                            session_id: item.session_id,
                        })
                        .collect(),
                },
                _ => BatchRenewOwnersResp {
                    req_id: req.req_id,
                    status: err_status(-1, "unexpected renew response", None),
                    results: Vec::new(),
                },
            },
            Err(e) => BatchRenewOwnersResp {
                req_id: req.req_id,
                status: self.write_error(map_raft_write_err(e, &hint_fn)),
                results: Vec::new(),
            },
        };
        encode_proto_frame(wire_id, op, 0, &resp)
    }

    async fn write_cmd<R: Message>(
        self: &Arc<Self>,
        wire_id: u64,
        op: u16,
        cmd: PmCommand,
        refused: impl FnOnce(Option<Status>) -> R,
        answered: impl FnOnce(PmResponse) -> R,
    ) -> Bytes {
        if current_leader_term_if_self(&self.raft, self.node_id).is_none() {
            return encode_proto_frame(
                wire_id,
                op,
                0,
                &refused(err_status(STATUS_NOT_LEADER, "not leader", self.leader_hint())),
            );
        }
        let r = self.raft.clone();
        let hint_fn: Arc<dyn Fn() -> Option<String> + Send + Sync> =
            Arc::new(move || current_leader_client_addr(&r));
        let resp = match self.raft.client_write(cmd).await {
            Ok(w) => answered(w.data),
            Err(e) => refused(self.write_error(map_raft_write_err(e, &hint_fn))),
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

    /// Dispatch on the RDMA reactor or TCP reader. Only waiting operations leave this thread.
    fn dispatch_frame(
        self: &Arc<Self>,
        wire_id: u64,
        op: u16,
        body: Bytes,
        sink: &ClientSink,
        rt_handle: &Handle,
    ) -> DispatchOutcome {
        let num_shards = self.shards.len();
        if op == OpCode::OpBatchAllocExtents as u16 {
            let Ok(req) = BatchAllocExtentsReq::decode(body.as_ref()) else {
                eprintln!("[audit-err] wire_id={wire_id} op=BATCH_ALLOC_EXTENTS decode_failed");
                return DispatchOutcome::Immediate(encode_empty_frame(wire_id, op, FLAG_ERR));
            };
            // A fan-out client addresses one shard per request, so a request naming
            // owners of several shards is refused before any state is touched.
            let Some(sid) =
                request_shard(num_shards, req.items.iter().map(|i| i.session_id.as_str()))
            else {
                return DispatchOutcome::Immediate(alloc_frame(
                    wire_id,
                    op,
                    req.req_id,
                    err_status(-1, CROSS_SHARD_MSG, None),
                    Vec::new(),
                ));
            };
            self.shards[sid].dispatch_alloc(wire_id, op, req, sink, rt_handle)
        } else if op == OpCode::OpPing as u16 {
            // Background discovery: a local topology snapshot, no quorum, no lease.
            DispatchOutcome::Immediate(self.ping_snapshot(wire_id, op, body))
        } else {
            let state = self.clone();
            DispatchOutcome::Deferred(Box::pin(async move {
                Some(state.handle_control_frame(wire_id, op, body).await)
            }))
        }
    }

    async fn handle_control_frame(self: Arc<Self>, wire_id: u64, op: u16, body: Bytes) -> Bytes {
        let num_shards = self.shards.len();
        if op == OpCode::OpQuorumPing as u16 {
            self.handle_quorum_ping(wire_id, op, body).await
        } else if op == OpCode::OpBatchRenewOwners as u16 {
            let Ok(req) = BatchRenewOwnersReq::decode(body) else {
                return encode_empty_frame(wire_id, op, FLAG_ERR);
            };
            // One shard per request, as for allocation: no other shard's sessions are touched.
            let Some(sid) =
                request_shard(num_shards, req.items.iter().map(|i| i.session_id.as_str()))
            else {
                let resp = BatchRenewOwnersResp {
                    req_id: req.req_id,
                    status: err_status(-1, CROSS_SHARD_MSG, None),
                    results: Vec::new(),
                };
                return encode_proto_frame(wire_id, op, 0, &resp);
            };
            self.shards[sid]
                .handle_batch_renew_owners(wire_id, op, req)
                .await
        } else if op == OpCode::OpBatchSealOwners as u16 {
            let Ok(req) = BatchSealOwnersReq::decode(body) else {
                return encode_empty_frame(wire_id, op, FLAG_ERR);
            };
            let req_id = req.req_id;
            let refused = |status| BatchSealOwnersResp { req_id, status, results: Vec::new() };
            let Some(sid) = request_shard(num_shards, req.items.iter().map(|i| i.session_id.as_str())) else {
                return encode_proto_frame(wire_id, op, 0, &refused(err_status(-1, CROSS_SHARD_MSG, None)));
            };
            let cmd = PmCommand::SealOwners {
                items: req.items.iter().map(|i| (i.owner_id.clone(), i.session_id.clone(), i.used_units)).collect(),
                now_ms: now_unix_ms(),
            };
            self.shards[sid].write_cmd(wire_id, op, cmd, refused, |data| match data {
                PmResponse::Renewed(flags) => BatchSealOwnersResp {
                    req_id,
                    status: ok_status(),
                    results: req.items.into_iter().zip(flags).map(|(i, sealed)| OwnerSealResult {
                        owner_id: i.owner_id, session_id: i.session_id, sealed,
                    }).collect(),
                },
                _ => refused(err_status(-1, "unexpected seal response", None)),
            }).await
        } else if op == OpCode::OpBatchRenewSessions as u16 {
            let Ok(req) = BatchRenewSessionsReq::decode(body) else {
                return encode_empty_frame(wire_id, op, FLAG_ERR);
            };
            let req_id = req.req_id;
            let refused = |status| BatchRenewSessionsResp { req_id, status, results: Vec::new() };
            let Some(sid) = request_shard(num_shards, req.items.iter().map(|i| i.session_id.as_str())) else {
                return encode_proto_frame(wire_id, op, 0, &refused(err_status(-1, CROSS_SHARD_MSG, None)));
            };
            let cmd = PmCommand::RenewSessions {
                items: req.items.iter().map(|i| (i.session_id.clone(), i.session_ttl_sec.saturating_mul(1000))).collect(),
                now_ms: now_unix_ms(),
            };
            self.shards[sid].write_cmd(wire_id, op, cmd, refused, |data| match data {
                PmResponse::Renewed(flags) => BatchRenewSessionsResp {
                    req_id,
                    status: ok_status(),
                    results: req.items.into_iter().zip(flags).map(|(i, renewed)| SessionRenewResult {
                        session_id: i.session_id, renewed,
                    }).collect(),
                },
                _ => refused(err_status(-1, "unexpected renew sessions response", None)),
            }).await
        } else if op == OpCode::OpAttachOwner as u16 {
            let Ok(req) = AttachOwnerReq::decode(body) else {
                return encode_empty_frame(wire_id, op, FLAG_ERR);
            };
            let sid = shard_for_session(&req.session_id, num_shards);
            self.shards[sid]
                .handle_attach_owner(wire_id, op, req)
                .await
        } else if op == OpCode::OpReleaseOwner as u16 {
            let Ok(req) = ReleaseOwnerReq::decode(body) else {
                return encode_empty_frame(wire_id, op, FLAG_ERR);
            };
            let sid = shard_for_session(&req.session_id, num_shards);
            self.shards[sid]
                .handle_release_owner(wire_id, op, req)
                .await
        } else if op == OpCode::OpReleaseSession as u16 {
            let Ok(req) = ReleaseSessionReq::decode(body) else {
                return encode_empty_frame(wire_id, op, FLAG_ERR);
            };
            let req_id = req.req_id;
            let sid = shard_for_session(&req.session_id, num_shards);
            let cmd = PmCommand::ReleaseSession { session_id: req.session_id };
            self.shards[sid].write_cmd(
                wire_id,
                op,
                cmd,
                |status| ReleaseSessionResp { req_id, status },
                |_| ReleaseSessionResp { req_id, status: ok_status() },
            ).await
        } else {
            eprintln!("[audit-err] wire_id={wire_id} unknown_op={op}");
            encode_empty_frame(wire_id, op, FLAG_ERR)
        }
    }

    /// Local topology snapshot for background discovery. Any node answers from what
    /// it observes, without a quorum round and without touching any lease; an empty
    /// hint only means this node has not found a leader for that shard yet.
    fn ping_snapshot(&self, wire_id: u64, op: u16, body: Bytes) -> Bytes {
        let nth = self.ping_reqs.0.fetch_add(1, Ordering::Relaxed) + 1;
        let Ok(req) = PingReq::decode(body.as_ref()) else {
            eprintln!("[audit-err] wire_id={wire_id} op=PING decode_failed");
            return encode_empty_frame(wire_id, op, FLAG_ERR);
        };
        if self.audit_every > 0 && (nth % self.audit_every == 0) {
            println!(
                "[audit] req_id=0x{:016x} op=PING node={} client_ver={}",
                req.req_id, req.node_id, req.local_config_version
            );
        }
        let resp = PingResp {
            req_id: req.req_id,
            status: ok_status(),
            server_config_version: self.shards[0].shared.layout_version.load(Ordering::Acquire),
            server_time_ms: now_unix_ms() as i64,
            num_shards: self.shards.len() as u32,
            shard_leaders: self.shard_leaders_snapshot(),
        };
        encode_proto_frame(wire_id, op, 0, &resp)
    }

    /// Quorum-verified topology. Only the shard-0 leader may answer, and only after
    /// `ensure_linearizable` has confirmed a majority: without one this never reports
    /// OK, so a partitioned node cannot pass its own view off as the cluster's. The
    /// config is collected after the barrier; every other shard's leader is an
    /// observation.
    async fn handle_quorum_ping(self: Arc<Self>, wire_id: u64, op: u16, body: Bytes) -> Bytes {
        let nth = self.ping_reqs.0.fetch_add(1, Ordering::Relaxed) + 1;
        let Ok(req) = PingReq::decode(body.as_ref()) else {
            eprintln!("[audit-err] wire_id={wire_id} op=QUORUM_PING decode_failed");
            return encode_empty_frame(wire_id, op, FLAG_ERR);
        };
        if self.audit_every > 0 && (nth % self.audit_every == 0) {
            println!(
                "[audit] req_id=0x{:016x} op=QUORUM_PING node={} client_ver={}",
                req.req_id, req.node_id, req.local_config_version
            );
        }
        let sh = &self.shards[0];
        let num_shards = self.shards.len() as u32;
        // Nothing is collected before the barrier succeeds, so a refused ping
        // carries no config claim at all.
        let refused = |code: i32, msg: String| {
            let resp = PingResp {
                req_id: req.req_id,
                status: err_status(code, msg, sh.leader_hint()),
                server_config_version: 0,
                server_time_ms: now_unix_ms() as i64,
                num_shards,
                shard_leaders: Vec::new(),
            };
            encode_proto_frame(wire_id, op, 0, &resp)
        };
        if current_leader_term_if_self(&sh.raft, self.node_id).is_none() {
            return refused(STATUS_NOT_LEADER, "not leader for shard 0".into());
        }
        if let Err(e) = sh.raft.ensure_linearizable().await {
            let code = if current_leader_term_if_self(&sh.raft, self.node_id).is_none() {
                STATUS_NOT_LEADER
            } else {
                STATUS_QUORUM_UNAVAILABLE
            };
            return refused(code, e.to_string());
        }
        let resp = PingResp {
            req_id: req.req_id,
            status: ok_status(),
            server_config_version: sh.shared.layout_version.load(Ordering::Acquire),
            server_time_ms: now_unix_ms() as i64,
            num_shards,
            shard_leaders: self.shard_leaders_snapshot(),
        };
        encode_proto_frame(wire_id, op, 0, &resp)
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
        ensure!(
            lo > 0 && hi > lo,
            "election timeout must satisfy 0 < min < max"
        );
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
         \x20 --data-dir DIR                 Enable P2 persistent WAL + snapshot in DIR (omit for P1 memory)\n\
         \x20 --wal-sync data|none           WAL sync mode when --data-dir is set (default: data = fdatasync)\n\
         \x20 --wal-segment-mb MB            WAL segment roll size in MB (default: 64)\n\
         \x20 --heartbeat-ms MS              Raft heartbeat interval (default: 50)\n\
         \x20 --election-timeout-ms MIN-MAX  Raft election timeout range (default: 150-300)\n\
         \x20 --reserve-chunk N              Stripes per ReserveRanges chunk (default: 65536)\n\
         \x20 --units-per-extent N           Units per Extent (default: 16)\n\
         \x20 --session-ttl-ms MS            Default Session retention lease in ms (default: 3600000)\n\
         \x20 --batch-size N                 Max entries per CommitAllocs batch (default: 4096)\n\
         \x20 --batch-wait-us US|auto        Adaptive wait (RDMA: auto, TCP: 0, 0 disables)\n\
         \x20 --batch-inflight N             Max pipelined CommitAllocs writes per shard (default: 2)\n\
         \x20 --snapshot-logs N              Snapshot interval in Raft logs (default: 20000)\n\
         \x20 --lease-scan-ms MS             Owner lease expiry / reclaim scan interval (default: 1000)\n\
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
    // Fail fast on any panic (including spawned Tokio tasks or poisoned locks) so Raft
    // fails over cleanly instead of leaving a replica running with broken invariants.
    std::panic::set_hook(Box::new(|info| {
        eprintln!(
            "thread '{}' {info}\nstack backtrace:\n{}",
            std::thread::current().name().unwrap_or(""),
            std::backtrace::Backtrace::force_capture()
        );
        std::process::abort();
    }));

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
    let mut data_dir: Option<PathBuf> = None;
    let mut wal_sync = WalSyncMode::Data;
    let mut wal_segment_bytes: u64 = DEFAULT_WAL_SEGMENT_BYTES;
    let mut heartbeat_ms: u64 = 50;
    let mut election_min_ms: u64 = 150;
    let mut election_max_ms: u64 = 300;
    let mut reserve_chunk: u64 = 65536;
    let mut units_per_extent: u32 = DEFAULT_UNITS_PER_EXTENT;
    let mut session_ttl_ms: u64 = DEFAULT_SESSION_TTL_MS;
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
                rdma_stripes = args[i + 1].parse().context("invalid --raft-rdma-stripes")?;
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
            "--units-per-extent" if i + 1 < args.len() => {
                units_per_extent = args[i + 1].parse().context("invalid --units-per-extent")?;
                if units_per_extent == 0 {
                    bail!("--units-per-extent must be positive");
                }
                i += 2;
            }
            "--session-ttl-ms" if i + 1 < args.len() => {
                session_ttl_ms = args[i + 1].parse().context("invalid --session-ttl-ms")?;
                if session_ttl_ms == 0 {
                    bail!("--session-ttl-ms must be positive");
                }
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
        let pool = RdmaUdReactorPool::new(ctx, n_rx, 4096, 4096, rdma_cfg.poll_us, "pm-cli-ud")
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
            let shard_units = {
                // Cannot panic: `state` RwLock critical sections never panic, so the lock is never poisoned.
                let mut st = h.shared.state.write().unwrap();
                if st.active_term == 0 {
                    st.units_per_extent = units_per_extent;
                    st.default_session_ttl_ms = session_ttl_ms;
                }
                st.units_per_extent
            };
            shard_runtimes.push(Arc::new(ShardRuntime {
                node_id,
                shard_id: h.shard_id,
                num_shards,
                reserve_chunk: reserve_chunk
                    .max(u64::from(MAX_EXTENTS_PER_ITEM) * u64::from(shard_units)),
                units_per_extent: shard_units,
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
            "[pm_server] node={} listening on {} | client_transport={} | shards={} | workers={} | stripe_groups={} | reserve_chunk={} | batch={}/{}us | push_ms={}",
            node_id, listen, cli_tr_desc, num_shards, workers, stripe_groups, reserve_chunk, batch_size, batch_wait_us, push_interval_ms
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

        // 4. Background owner lease expiry & abandoned-range reclaimer across all local leader shards.
        if lease_scan_ms > 0 {
            let st_scan = state.clone();
            tokio::spawn(async move {
                let mut ticker = tokio::time::interval(Duration::from_millis(lease_scan_ms));
                ticker.tick().await;
                loop {
                    ticker.tick().await;
                    let now = now_unix_ms();
                    for sh in &st_scan.shards {
                        let alloc_state = sh.term_alloc.load_full();
                        let Some(leader_uptime) = alloc_state.leader_uptime_ms() else {
                            continue;
                        };
                        if current_leader_term_if_self(&sh.raft, sh.node_id)
                            != Some(alloc_state.term)
                        {
                            continue;
                        }

                        let (owner_ids, session_ids) =
                            sh.shared.expired_leases_past_grace(now, leader_uptime);
                        if !owner_ids.is_empty() || !session_ids.is_empty() {
                            let _ = sh
                                .raft
                                .client_write(PmCommand::ExpireLeases {
                                    term: alloc_state.term,
                                    now_ms: now,
                                    leader_uptime_ms: leader_uptime,
                                    owner_ids,
                                    session_ids,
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
                    let mut total_owners = 0usize;
                    for sh in &st_stat.shards {
                        if sh.term_alloc.load().is_active() {
                            leader_cnt += 1;
                        }
                        total_owners += sh.shared.num_owners();
                    }

                    let m0 = st_stat.shards[0].raft.metrics().borrow().clone();
                    println!(
                        "[pm_server stats] node={} leaders={}/{} s0_role={:?} s0_term={} | conns={} | rpc_qps={:.1} | extents/s={:.1} | raft_commits/s={:.1} (avg_batch={:.1}) | owners={} | cfg_ver={}",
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
                        total_owners,
                        st_stat.shards[0].shared.layout_version.load(Ordering::Relaxed),
                    );
                }
            });
        }

        serve_async(
            listener,
            4096,
            hub,
            client_rdma_ud_pool,
            move |wire_id, op, body, sink, rt| {
                state.dispatch_frame(wire_id, op, body, sink, rt)
            },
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

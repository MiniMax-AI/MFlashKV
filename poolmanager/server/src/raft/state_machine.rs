use std::collections::HashMap;
use std::fmt;
use std::fs::{self, File};
use std::io::{Cursor, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use dashmap::mapref::entry::Entry as DashEntry;
use dashmap::DashMap;
use openraft::{
    storage::{RaftSnapshotBuilder, RaftStateMachine},
    AnyError, Entry, EntryPayload, LogId, OptionalSend, Snapshot, SnapshotMeta, StorageError,
    StorageIOError, StoredMembership,
};
use rustc_hash::FxBuildHasher;
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
use tokio::sync::broadcast;

use crate::alloc::{OwnedRanges, RangeSet, ReservedGroupChunk};
use crate::raft::{PmNode, TypeConfig};

pub const DEFAULT_GROUP_CAPACITY: u64 = 1u64 << 48;

/// Compact wire-independent extent representation (used by `AttachSession`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactExtent {
    pub stripe_group_id: u32,
    pub base_stripe_idx: u64,
    pub valid_subblocks: u32,
    pub generation: u64,
    pub rolling_hash: u64,
}

/// Extents in a grow held as a primary range followed by any further ranges.
#[inline]
fn grow_count(range_start: u64, range_end: u64, extra_ranges: &[(u64, u64)]) -> u64 {
    let extra: u64 = extra_ranges.iter().map(|(s, e)| e.saturating_sub(*s)).sum();
    range_end.saturating_sub(range_start) + extra
}

/// The extents granted by a session's latest grow. Kept with the session so a
/// retried request is answered with the same descriptors instead of a second
/// allocation. The primary range is inline, so a contiguous grow never heap-allocates.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LastAlloc {
    pub group_id: u32,
    pub range_start: u64,
    pub range_end: u64,
    pub extra_ranges: Vec<(u64, u64)>,
    pub gen_start: u64,
}

impl LastAlloc {
    #[inline]
    pub fn from_ranges(group_id: u32, ranges: &[(u64, u64)], gen_start: u64) -> Self {
        match ranges {
            [] => Self {
                group_id,
                range_start: 0,
                range_end: 0,
                extra_ranges: Vec::new(),
                gen_start,
            },
            [(s, e)] => Self {
                group_id,
                range_start: *s,
                range_end: *e,
                extra_ranges: Vec::new(),
                gen_start,
            },
            [(s, e), rest @ ..] => Self {
                group_id,
                range_start: *s,
                range_end: *e,
                extra_ranges: rest.to_vec(),
                gen_start,
            },
        }
    }

    /// Extents in this grow.
    #[inline]
    pub fn count(&self) -> u64 {
        grow_count(self.range_start, self.range_end, &self.extra_ranges)
    }
}

impl From<Vec<LastAlloc>> for AllocReplay {
    fn from(mut records: Vec<LastAlloc>) -> Self {
        match records.len() {
            1 => AllocReplay::One(records.pop().unwrap()),
            _ => AllocReplay::Many(Arc::new(records)),
        }
    }
}

/// A whole request replayed from its sessions: the grow of each item, in request order.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AllocReplay {
    One(LastAlloc),
    Many(Arc<Vec<LastAlloc>>),
}

impl AllocReplay {
    #[inline]
    pub fn as_slice(&self) -> &[LastAlloc] {
        match self {
            AllocReplay::One(item) => std::slice::from_ref(item),
            AllocReplay::Many(v) => v.as_slice(),
        }
    }
}

/// Compact item inside a `CommitAllocs` batch: references `session_table[session_idx]` (4B u32
/// instead of duplicating `String` per entry) with inline primary stripe range.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactBatchItem {
    pub session_idx: u32,
    pub group_id: u32,
    pub range_start: u64,
    pub range_end: u64,
    pub extra_ranges: Vec<(u64, u64)>,
    pub gen_start: u64,
    pub ttl_ms: u64,
    /// Session total this grow ends at; it is what makes the request idempotent.
    pub target_total: u64,
}

impl CompactBatchItem {
    /// Extents in this grow.
    #[inline]
    pub fn count(&self) -> u64 {
        grow_count(self.range_start, self.range_end, &self.extra_ranges)
    }

    #[inline]
    pub fn to_last_alloc(&self) -> LastAlloc {
        LastAlloc {
            group_id: self.group_id,
            range_start: self.range_start,
            range_end: self.range_end,
            extra_ranges: self.extra_ranges.clone(),
            gen_start: self.gen_start,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BatchItems {
    One(CompactBatchItem),
    Many(Vec<CompactBatchItem>),
}

impl BatchItems {
    #[inline]
    pub fn as_slice(&self) -> &[CompactBatchItem] {
        match self {
            BatchItems::One(item) => std::slice::from_ref(item),
            BatchItems::Many(v) => v.as_slice(),
        }
    }
}

/// One client request stored inside `PmCommand::CommitAllocs`. Sessions name
/// distinct writers, and each item's `target_total` identifies its grow.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactCommitEntry {
    pub items: BatchItems,
}

/// A grow's target does not extend its session's total on this replica.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionMismatch {
    pub session: String,
    pub server_total: u64,
    pub target_total: u64,
}

impl fmt::Display for SessionMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "session {:?}: server total {}, request targets {}",
            self.session, self.server_total, self.target_total
        )
    }
}

/// Result of a request whose items were not all newly applied.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum EntryOutcome {
    /// Every item was applied before; these are the extents of that grow.
    Replayed(AllocReplay),
    /// Refused without changing any session.
    Rejected(SessionMismatch),
}

/// Deterministic Raft state-machine commands (§3 of raft-design.md).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum PmCommand {
    /// Reserve chunks of stripes for the leader of `term` across one or more stripe groups.
    /// Pops recycled stripes from `free_list` first, then advances `reserved_hi`.
    ReserveRanges {
        term: u64,
        requests: Vec<(u32, u64)>,
    },
    /// Batch-commit extent ownership using a batch-local interned `session_table`.
    CommitAllocs {
        // Replication and application clone the same immutable log entry.
        // Serde serializes the Vec contents, preserving the existing WAL format.
        session_table: Arc<Vec<String>>,
        entries: Arc<Vec<CompactCommitEntry>>,
        now_ms: u64,
    },
    /// Mode B failover reconciliation: attach client-held extents to a session.
    AttachSession {
        client_id: String,
        req_id: u64,
        session_id: String,
        ttl_ms: u64,
        now_ms: u64,
        extents: Vec<CompactExtent>,
    },
    /// Release a session (explicit client close with `force = true`, or leader-detected lease expiry).
    ReleaseSession {
        session_id: String,
        now_ms: u64,
        force: bool,
    },
    /// Reclaim unowned stripes from previously abandoned leader reservation segments back into `free_list`.
    ReclaimAbandoned {
        ranges: Vec<(u32, Vec<(u64, u64)>)>,
    },
    /// Expand stripe groups or bump `layout_version`.
    UpdateLayout {
        add_groups: Vec<u64>,
        reason: String,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum PmResponse {
    Reserved(Vec<ReservedGroupChunk>),
    /// Lists only entries that were replayed or refused by index — empty in the
    /// common path so zero response cloning occurs during `apply()`.
    Committed {
        overrides: Vec<(u32, EntryOutcome)>,
    },
    Attached {
        attached_count: u32,
        rejected: bool,
    },
    Released(u64),
    Reclaimed(u64),
    LayoutUpdated(u64),
    Empty,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct GroupState {
    pub capacity_stripes: u64,
    pub reserved_hi: u64,
    pub next_generation: u64,
    pub free_list: RangeSet,
    /// Stripes reserved during `active_term`; moved into `abandoned_ranges` on term change.
    pub current_term_reserved: RangeSet,
    /// Stripes reserved during previous terms that may contain uncommitted holes.
    pub abandoned_ranges: RangeSet,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SessionState {
    pub name: String,
    pub lease_expire_ms: u64,
    pub ttl_ms: u64,
    /// Direct O(1) indexed by `group_id as usize`.
    // Snapshot capture shares each group. Only a writer racing the encoder
    // copies its own group's intervals, outside the snapshot read section.
    pub owned: Vec<Arc<OwnedRanges>>,
    /// Extents granted since the session was created or attached. Ownership
    /// only grows until the whole session is released.
    pub total: u64,
    /// The latest grow, replayed when the request that produced it is retried.
    pub last: Option<LastAlloc>,
}

impl SessionState {
    fn new(name: String, expire_ms: u64, ttl_ms: u64, num_groups: usize) -> Self {
        Self {
            name,
            lease_expire_ms: expire_ms,
            ttl_ms,
            owned: vec![Arc::new(OwnedRanges::default()); num_groups],
            total: 0,
            last: None,
        }
    }

    #[inline]
    fn owned_group_mut(&mut self, gidx: usize) -> &mut OwnedRanges {
        if gidx >= self.owned.len() {
            self.owned.resize_with(gidx + 1, Arc::default);
        }
        Arc::make_mut(&mut self.owned[gidx])
    }

    /// Extend the lease to `expire` if that is later and remember `ttl_ms`.
    fn renew(&mut self, expire: u64, ttl_ms: u64) {
        if expire > self.lease_expire_ms {
            self.lease_expire_ms = expire;
        }
        self.ttl_ms = ttl_ms;
    }
}

/// Decide a whole request from the replicated totals of its sessions.
/// Each item carries `(session, replicated state, count, target_total)`.
/// `Ok(None)`: every item is a new grow. `Ok(Some(records))`: every item was applied
/// before, in request order. `Err`: an item disagrees with its session or the request
/// is half applied, so nothing may change. A session has one writer, so the target
/// alone tells a retried request from the next one; the count confirms it is the same.
pub fn classify_grows<'a>(
    grows: impl ExactSizeIterator<Item = (&'a str, Option<&'a SessionState>, u64, u64)>,
) -> Result<Option<Vec<LastAlloc>>, SessionMismatch> {
    let mut records = Vec::new();
    let mut fresh = false;
    for (session, state, count, target) in grows {
        let total = state.map_or(0, |s| s.total);
        let mismatch = || SessionMismatch {
            session: session.to_owned(),
            server_total: total,
            target_total: target,
        };
        if Some(target) == total.checked_add(count) {
            if !records.is_empty() {
                return Err(mismatch());
            }
            fresh = true;
        } else if target == total && !fresh {
            let Some(last) = state.and_then(|s| s.last.as_ref()) else {
                return Err(mismatch());
            };
            if last.count() != count {
                return Err(mismatch());
            }
            records.push(last.clone());
        } else {
            return Err(mismatch());
        }
    }
    Ok(if fresh || records.is_empty() {
        None
    } else {
        Some(records)
    })
}

/// What a leader learns about one item before drawing from its local pool.
#[derive(Debug)]
pub enum Claim {
    /// The target extends what this node has granted: allocate and submit.
    Granted(Arc<SessionProgress>),
    /// The same target is granted but not applied yet. The writer must retry.
    InFlight,
    /// Only the replicated state can tell whether the target was applied.
    CheckState,
}

/// Node-local view of one session's total. Every replica mirrors `applied`. A
/// leader also counts the targets it has granted that Raft has not applied yet,
/// which keeps a retransmission from allocating twice and lets pipelined grows
/// extend each other.
#[derive(Debug, Default)]
pub struct SessionProgress {
    state: Mutex<Progress>,
}

#[derive(Debug, Default)]
struct Progress {
    applied: u64,
    /// Highest target this node granted and has not given up.
    reserved: u64,
    /// Grants between `applied` and `reserved` still in flight.
    inflight: u32,
}

impl SessionProgress {
    fn new(applied: u64) -> Self {
        Self {
            state: Mutex::new(Progress {
                applied,
                reserved: applied,
                inflight: 0,
            }),
        }
    }

    fn claim(self: &Arc<Self>, count: u64, target: u64) -> Claim {
        let mut p = self.state.lock().unwrap();
        if target <= p.applied {
            Claim::CheckState
        } else if target <= p.reserved {
            Claim::InFlight
        } else if Some(target) == p.reserved.checked_add(count) {
            p.reserved = target;
            p.inflight += 1;
            Claim::Granted(self.clone())
        } else {
            Claim::CheckState
        }
    }

    /// The grant was submitted, refused or given up on this node. Once no grant
    /// is left, what the leader may extend is what Raft has applied.
    fn release(&self) {
        let mut p = self.state.lock().unwrap();
        p.inflight = p.inflight.saturating_sub(1);
        if p.inflight == 0 {
            p.reserved = p.applied;
        }
    }

    fn set_applied(&self, total: u64) {
        let mut p = self.state.lock().unwrap();
        p.applied = total;
        p.reserved = p.reserved.max(total);
    }
}

/// Grants one request holds until its commit is answered. Releasing is the
/// default: a request that is given up on merely gets dropped.
#[derive(Debug, Default)]
pub struct Claims(SmallVec<[Arc<SessionProgress>; 4]>);

impl Claims {
    pub fn push(&mut self, progress: Arc<SessionProgress>) {
        self.0.push(progress);
    }

    pub fn release_all(&mut self) {
        for progress in self.0.drain(..) {
            progress.release();
        }
    }
}

impl Drop for Claims {
    fn drop(&mut self) {
        self.release_all();
    }
}

/// Totals of every live session on this node. The request path reads them
/// without taking the state-machine lock.
#[derive(Debug, Default)]
pub struct SessionTotals {
    sessions: DashMap<String, Arc<SessionProgress>, FxBuildHasher>,
}

impl SessionTotals {
    pub fn claim(&self, session: &str, count: u64, target: u64) -> Claim {
        if let Some(progress) = self.sessions.get(session) {
            return progress.value().claim(count, target);
        }
        // A session this node has not seen holds nothing, so its first grow starts from zero.
        if target != count {
            return Claim::CheckState;
        }
        match self.sessions.entry(session.to_owned()) {
            DashEntry::Occupied(e) => e.get().claim(count, target),
            DashEntry::Vacant(v) => v
                .insert(Arc::new(SessionProgress::new(0)))
                .claim(count, target),
        }
    }

    /// Mirror a total that Raft has just applied.
    pub fn applied(&self, session: &str, total: u64) {
        if let Some(progress) = self.sessions.get(session) {
            return progress.set_applied(total);
        }
        self.sessions
            .entry(session.to_owned())
            .or_insert_with(|| Arc::new(SessionProgress::new(total)));
    }

    pub fn forget(&self, session: &str) {
        self.sessions.remove(session);
    }

    pub fn rebuild(&self, data: &PmStateData) {
        self.sessions.clear();
        for sess in data.sessions.iter().flatten() {
            self.sessions.insert(
                sess.name.clone(),
                Arc::new(SessionProgress::new(sess.total)),
            );
        }
    }
}

/// Complete deterministic state of the Pool Manager state machine.
/// Uses integer-interned session slots + O(1) group arrays for minimal `apply()` latency.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PmStateData {
    pub last_applied_log: Option<LogId<u64>>,
    pub last_membership: StoredMembership<u64, PmNode>,
    pub layout_version: u64,
    pub active_term: u64,
    pub groups: Vec<GroupState>,
    pub session_name_to_id: HashMap<String, u32>,
    pub sessions: Vec<Option<SessionState>>,
    pub free_session_slots: Vec<u32>,
    pub active_sessions: usize,
}

impl PmStateData {
    pub fn new_for_shard(shard_id: usize, num_shards: usize, num_local_groups: u32) -> Self {
        let n = num_local_groups.max(1) as usize;
        let stride = num_shards.max(1);
        let mut groups = Vec::with_capacity(n);
        for lg in 0..n {
            let global_g = (lg * stride + shard_id) as u64;
            groups.push(GroupState {
                capacity_stripes: DEFAULT_GROUP_CAPACITY,
                reserved_hi: 0,
                next_generation: 1000 + global_g * 1_000_000_000,
                free_list: RangeSet::new(),
                current_term_reserved: RangeSet::new(),
                abandoned_ranges: RangeSet::new(),
            });
        }
        Self {
            last_applied_log: None,
            last_membership: StoredMembership::default(),
            layout_version: 1,
            active_term: 0,
            groups,
            session_name_to_id: HashMap::with_capacity(256),
            sessions: Vec::with_capacity(256),
            free_session_slots: Vec::new(),
            active_sessions: 0,
        }
    }

    #[inline]
    fn get_or_intern_session(&mut self, name: &str, expire_ms: u64, ttl_ms: u64) -> u32 {
        if let Some(&id) = self.session_name_to_id.get(name) {
            return id;
        }
        let num_groups = self.groups.len();
        let sess = SessionState::new(name.to_owned(), expire_ms, ttl_ms, num_groups);
        let id = if let Some(slot) = self.free_session_slots.pop() {
            self.sessions[slot as usize] = Some(sess);
            slot
        } else {
            let slot = self.sessions.len() as u32;
            self.sessions.push(Some(sess));
            slot
        };
        self.session_name_to_id.insert(name.to_owned(), id);
        self.active_sessions += 1;
        id
    }

    /// The replicated state of one live session.
    pub fn session(&self, name: &str) -> Option<&SessionState> {
        self.session_name_to_id
            .get(name)
            .and_then(|&id| self.sessions[id as usize].as_ref())
    }

    /// Take ownership of every item of a request already classified as new.
    fn grow_sessions(
        &mut self,
        items: &[CompactBatchItem],
        session_table: &[String],
        sid_map: &[u32],
        now_ms: u64,
        totals: &SessionTotals,
    ) {
        let n_groups = self.groups.len();
        // Zero-String, O(1) array-indexed application loop.
        for item in items {
            // Use 0 for initial expire/ttl so the exact per-item TTL (including
            // short TTLs < 600s) is set rather than clamping to the 600s default.
            let ttl_ms = if item.ttl_ms == 0 { 600_000 } else { item.ttl_ms };
            let slot = sid_map[item.session_idx as usize] as usize;
            let gidx = item.group_id as usize;
            let name = &session_table[item.session_idx as usize];

            if let Some(sess) = self.sessions[slot].as_mut() {
                sess.renew(now_ms.saturating_add(ttl_ms), ttl_ms);
                let owned_rs = sess.owned_group_mut(gidx);
                owned_rs.insert_range(item.range_start, item.range_end);
                for &(s, e) in &item.extra_ranges {
                    owned_rs.insert_range(s, e);
                }
                if item.count() > 0 {
                    sess.total = item.target_total;
                    sess.last = Some(item.to_last_alloc());
                }
            }

            // Recycled stripes may still be listed as free or abandoned.
            if gidx < n_groups {
                let grp = &mut self.groups[gidx];
                if !grp.free_list.is_empty() {
                    grp.free_list.remove_range(item.range_start, item.range_end);
                    for &(s, e) in &item.extra_ranges {
                        grp.free_list.remove_range(s, e);
                    }
                }
                if !grp.abandoned_ranges.is_empty() {
                    grp.abandoned_ranges
                        .remove_range(item.range_start, item.range_end);
                    for &(s, e) in &item.extra_ranges {
                        grp.abandoned_ranges.remove_range(s, e);
                    }
                }
            }
            totals.applied(name, item.target_total);
        }
    }

    pub fn apply_command(
        &mut self,
        cmd: PmCommand,
        totals: &SessionTotals,
        layout_tx: Option<&broadcast::Sender<(u64, String)>>,
    ) -> PmResponse {
        match cmd {
            PmCommand::ReserveRanges { term, requests } => {
                if term > self.active_term {
                    if self.active_term > 0 {
                        for grp in &mut self.groups {
                            if !grp.current_term_reserved.is_empty() {
                                grp.abandoned_ranges.merge_from(&grp.current_term_reserved);
                                grp.current_term_reserved = RangeSet::new();
                            }
                        }
                    }
                    self.active_term = term;
                }

                let mut chunks = Vec::with_capacity(requests.len());
                for (group_id, want) in requests {
                    let gidx = group_id as usize;
                    if gidx >= self.groups.len() || want == 0 {
                        continue;
                    }
                    let grp = &mut self.groups[gidx];
                    let free_ranges = grp.free_list.pop_count(want);
                    let got_free: u64 = free_ranges.iter().map(|(s, e)| e - s).sum();
                    let need_hi = want.saturating_sub(got_free);
                    let avail_cap = grp.capacity_stripes.saturating_sub(grp.reserved_hi);
                    let take_hi = need_hi.min(avail_cap);
                    let hi_start = grp.reserved_hi;
                    let hi_end = hi_start + take_hi;
                    grp.reserved_hi = hi_end;

                    let total = got_free + take_hi;
                    let gen_start = grp.next_generation;
                    grp.next_generation = grp.next_generation.saturating_add(total);

                    for &(s, e) in &free_ranges {
                        grp.current_term_reserved.insert_range(s, e);
                    }
                    if hi_start < hi_end {
                        grp.current_term_reserved.insert_range(hi_start, hi_end);
                    }

                    chunks.push(ReservedGroupChunk {
                        group_id,
                        free_ranges,
                        hi_start,
                        hi_end,
                        gen_start,
                    });
                }
                PmResponse::Reserved(chunks)
            }

            PmCommand::CommitAllocs {
                session_table,
                entries,
                now_ms,
            } => {
                // Intern every name once so each item finds its session by index.
                let mut sid_map = Vec::with_capacity(session_table.len());
                for name in session_table.iter() {
                    let id = self.get_or_intern_session(name, 0, 0);
                    sid_map.push(id);
                }

                let mut overrides = Vec::new();
                for (idx, entry) in entries.iter().enumerate() {
                    let items = entry.items.as_slice();
                    let grows = items.iter().map(|item| {
                        let sess =
                            self.sessions[sid_map[item.session_idx as usize] as usize].as_ref();
                        (
                            session_table[item.session_idx as usize].as_str(),
                            sess,
                            item.count(),
                            item.target_total,
                        )
                    });
                    let outcome = match classify_grows(grows) {
                        Ok(None) => {
                            self.grow_sessions(items, &session_table, &sid_map, now_ms, totals);
                            None
                        }
                        Ok(Some(records)) => {
                            // The extents are those of the first apply; only the lease moves.
                            for item in items {
                                let ttl_ms = if item.ttl_ms == 0 { 600_000 } else { item.ttl_ms };
                                let slot = sid_map[item.session_idx as usize] as usize;
                                if let Some(sess) = self.sessions[slot].as_mut() {
                                    sess.renew(now_ms.saturating_add(ttl_ms), ttl_ms);
                                }
                            }
                            Some(EntryOutcome::Replayed(AllocReplay::from(records)))
                        }
                        Err(mismatch) => Some(EntryOutcome::Rejected(mismatch)),
                    };
                    if let Some(outcome) = outcome {
                        overrides.push((idx as u32, outcome));
                    }
                }

                PmResponse::Committed { overrides }
            }

            PmCommand::AttachSession {
                client_id: _,
                req_id: _,
                session_id,
                ttl_ms,
                now_ms,
                extents,
            } => {
                for ext in &extents {
                    let Some(grp) = self.groups.get(ext.stripe_group_id as usize) else {
                        return PmResponse::Attached {
                            attached_count: 0,
                            rejected: true,
                        };
                    };
                    if ext.base_stripe_idx >= grp.reserved_hi {
                        return PmResponse::Attached {
                            attached_count: 0,
                            rejected: true,
                        };
                    }
                }

                let eff_ttl = if ttl_ms == 0 { 600_000 } else { ttl_ms };
                let expire = now_ms.saturating_add(eff_ttl);
                let sid = self.get_or_intern_session(&session_id, expire, eff_ttl) as usize;
                if let Some(sess) = self.sessions[sid].as_mut() {
                    if expire > sess.lease_expire_ms {
                        sess.lease_expire_ms = expire;
                    }
                    sess.ttl_ms = eff_ttl;
                }

                let mut attached = 0u32;
                for ext in extents {
                    let g = ext.stripe_group_id as usize;
                    let idx = ext.base_stripe_idx;
                    if let Some(sess) = self.sessions[sid].as_mut() {
                        sess.owned_group_mut(g).insert_range(idx, idx + 1);
                    }
                    if let Some(grp) = self.groups.get_mut(g) {
                        if !grp.free_list.is_empty() {
                            grp.free_list.remove_range(idx, idx + 1);
                        }
                        if !grp.abandoned_ranges.is_empty() {
                            grp.abandoned_ranges.remove_range(idx, idx + 1);
                        }
                    }
                    attached += 1;
                }
                // An attached session starts a new sequence of grows: its total is
                // what it holds now, and no earlier grow can be replayed.
                let total = self.sessions[sid]
                    .as_mut()
                    .map(|sess| {
                        sess.total = sess.owned.iter().map(|rs| rs.len()).sum();
                        sess.last = None;
                        sess.total
                    })
                    .unwrap_or(0);
                totals.applied(&session_id, total);
                PmResponse::Attached {
                    attached_count: attached,
                    rejected: false,
                }
            }

            PmCommand::ReleaseSession {
                session_id,
                now_ms,
                force,
            } => {
                let Some(&slot) = self.session_name_to_id.get(&session_id) else {
                    return PmResponse::Released(0);
                };
                let should_release = match &self.sessions[slot as usize] {
                    Some(sess) => force || now_ms >= sess.lease_expire_ms,
                    None => false,
                };
                if !should_release {
                    return PmResponse::Released(0);
                }
                self.session_name_to_id.remove(&session_id);
                totals.forget(&session_id);
                let Some(sess) = self.sessions[slot as usize].take() else {
                    return PmResponse::Released(0);
                };
                self.free_session_slots.push(slot);
                self.active_sessions = self.active_sessions.saturating_sub(1);

                let mut released = 0u64;
                for (gid, rs) in sess.owned.into_iter().enumerate() {
                    if rs.is_empty() {
                        continue;
                    }
                    released += rs.len();
                    if let Some(grp) = self.groups.get_mut(gid) {
                        for page in rs.pages() {
                            grp.free_list.merge_from(page);
                        }
                    }
                }
                PmResponse::Released(released)
            }

            PmCommand::ReclaimAbandoned { ranges } => {
                let mut reclaimed = 0u64;
                for (gid, vec_ranges) in ranges {
                    let gidx = gid as usize;
                    if gidx >= self.groups.len() {
                        continue;
                    }
                    let mut candidate = RangeSet::new();
                    for (s, e) in vec_ranges {
                        candidate.insert_range(s, e);
                    }
                    for sess in self.sessions.iter().flatten() {
                        if let Some(owned) = sess.owned.get(gidx) {
                            for page in owned.pages() {
                                candidate.subtract(page);
                            }
                        }
                    }
                    let grp = &mut self.groups[gidx];
                    let mut valid = RangeSet::new();
                    for (s, e) in candidate.iter() {
                        let removed = grp.abandoned_ranges.remove_range(s, e);
                        if removed > 0 {
                            valid.insert_range(s, e);
                        }
                    }
                    reclaimed += valid.len();
                    grp.free_list.merge_from(&valid);
                }
                PmResponse::Reclaimed(reclaimed)
            }

            PmCommand::UpdateLayout { add_groups, reason } => {
                for cap in add_groups {
                    let g = self.groups.len() as u64;
                    self.groups.push(GroupState {
                        capacity_stripes: if cap == 0 {
                            DEFAULT_GROUP_CAPACITY
                        } else {
                            cap
                        },
                        reserved_hi: 0,
                        next_generation: 1000 + g * 1_000_000_000,
                        free_list: RangeSet::new(),
                        current_term_reserved: RangeSet::new(),
                        abandoned_ranges: RangeSet::new(),
                    });
                }
                self.layout_version += 1;
                let ver = self.layout_version;
                if let Some(tx) = layout_tx {
                    let _ = tx.send((ver, reason));
                }
                PmResponse::LayoutUpdated(ver)
            }
        }
    }
}

/// Session ranges interleave. Removing them one session at a time repeatedly
/// shifts the tail of a fragmented Vec. Sort once and sweep both lists instead.
fn unowned_ranges(reserved: &RangeSet, owned: &mut [(u64, u64)]) -> Vec<(u64, u64)> {
    if owned.is_empty() {
        return reserved.to_vec();
    }
    owned.sort_unstable();
    let mut free = Vec::new();
    let mut i = 0;
    for (mut pos, end) in reserved.iter() {
        while i < owned.len() && owned[i].0 < end {
            let (lo, hi) = owned[i];
            if pos < lo {
                free.push((pos, lo));
            }
            pos = pos.max(hi);
            if hi > end {
                // This interval may also cover the next reservation.
                break;
            }
            i += 1;
        }
        if pos < end {
            free.push((pos, end));
        }
    }
    free
}

/// Shared concurrent read view of the applied state machine for fast-path handlers & background scanners.
pub struct SmSharedView {
    #[cfg(feature = "otel")]
    shard_id: usize,
    pub layout_version: AtomicU64,
    pub num_groups: AtomicU64,
    pub totals: SessionTotals,
    pub state: RwLock<PmStateData>,
    pub layout_tx: broadcast::Sender<(u64, String)>,
}

impl SmSharedView {
    pub fn new_for_shard(shard_id: usize, num_shards: usize, num_local_groups: u32) -> Self {
        let data = PmStateData::new_for_shard(shard_id, num_shards, num_local_groups);
        let (layout_tx, _) = broadcast::channel(64);
        Self {
            #[cfg(feature = "otel")]
            shard_id,
            layout_version: AtomicU64::new(data.layout_version),
            num_groups: AtomicU64::new(data.groups.len() as u64),
            totals: SessionTotals::default(),
            state: RwLock::new(data),
            layout_tx,
        }
    }

    /// Snapshot of sessions whose `lease_expire_ms <= now_ms` and past leader election grace period.
    pub fn expired_sessions_past_grace(&self, now_ms: u64, leader_uptime_ms: u64) -> Vec<String> {
        let guard = self.state.read().unwrap();
        guard
            .sessions
            .iter()
            .flatten()
            .filter(|s| now_ms >= s.lease_expire_ms && leader_uptime_ms >= s.ttl_ms)
            .map(|s| s.name.clone())
            .collect()
    }

    /// Copy a consistent view, then release the read lock before the expensive
    /// set difference. ReclaimAbandoned checks current ownership again at apply.
    pub fn compute_reclaimable_abandoned(&self) -> Vec<(u32, Vec<(u64, u64)>)> {
        let mut pending = Vec::new();
        {
            let guard = self.state.read().unwrap();
            for (gid, grp) in guard.groups.iter().enumerate() {
                if grp.abandoned_ranges.is_empty() {
                    continue;
                }
                let mut owned = Vec::new();
                for sess in guard.sessions.iter().flatten() {
                    if let Some(rs) = sess.owned.get(gid) {
                        owned.extend(rs.iter());
                    }
                }
                pending.push((gid as u32, grp.abandoned_ranges.clone(), owned));
            }
        }
        pending
            .into_iter()
            .filter_map(|(gid, reserved, mut owned)| {
                let free = unowned_ranges(&reserved, &mut owned);
                (!free.is_empty()).then_some((gid, free))
            })
            .collect()
    }

    pub fn num_sessions(&self) -> usize {
        self.state.read().unwrap().active_sessions
    }
}

#[derive(Clone, Serialize, Deserialize)]
struct StoredSnapshot {
    meta: SnapshotMeta<u64, PmNode>,
    data: Vec<u8>,
}

fn atomic_write_snapshot(dir: &Path, snap: &StoredSnapshot) -> std::io::Result<()> {
    let encoded =
        bincode::serialize(snap).map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
    let tmp_path = dir.join("snapshot.bin.tmp");
    let final_path = dir.join("snapshot.bin");
    {
        let mut f = File::create(&tmp_path)?;
        f.write_all(&encoded)?;
        f.sync_data()?;
    }
    fs::rename(&tmp_path, &final_path)?;
    Ok(())
}

/// OpenRaft v2 `RaftStateMachine` implementation backed by `SmSharedView` + optional P2 disk snapshot.
#[derive(Clone)]
pub struct PmStateMachineStore {
    pub shared: Arc<SmSharedView>,
    data_dir: Option<PathBuf>,
    snapshot_idx: Arc<AtomicU64>,
    snapshot_slots: Arc<tokio::sync::Semaphore>,
    current_snapshot: Arc<RwLock<Option<StoredSnapshot>>>,
}

impl PmStateMachineStore {
    pub fn open(
        shared: Arc<SmSharedView>,
        data_dir: Option<PathBuf>,
        snapshot_slots: Arc<tokio::sync::Semaphore>,
    ) -> std::io::Result<Self> {
        let mut loaded_snap: Option<StoredSnapshot> = None;

        if let Some(ref dir) = data_dir {
            fs::create_dir_all(dir)?;
            let snap_path = dir.join("snapshot.bin");
            if snap_path.exists() {
                let raw = fs::read(&snap_path)?;
                let snap: StoredSnapshot = bincode::deserialize(&raw).map_err(|e| {
                    std::io::Error::new(std::io::ErrorKind::InvalidData, e)
                })?;
                let mut sm_data: PmStateData = bincode::deserialize(&snap.data).map_err(|e| {
                    std::io::Error::new(std::io::ErrorKind::InvalidData, e)
                })?;
                sm_data.last_applied_log = snap.meta.last_log_id;
                sm_data.last_membership = snap.meta.last_membership.clone();
                shared.totals.rebuild(&sm_data);
                shared
                    .layout_version
                    .store(sm_data.layout_version, Ordering::Release);
                shared
                    .num_groups
                    .store(sm_data.groups.len() as u64, Ordering::Release);
                *shared.state.write().unwrap() = sm_data;
                println!(
                    "[pm_sm] restored snapshot id={} last_log={:?} sessions={}",
                    snap.meta.snapshot_id,
                    snap.meta.last_log_id,
                    shared.num_sessions()
                );
                loaded_snap = Some(snap);
            }
        }

        Ok(Self {
            shared,
            data_dir,
            snapshot_idx: Arc::new(AtomicU64::new(0)),
            snapshot_slots,
            current_snapshot: Arc::new(RwLock::new(loaded_snap)),
        })
    }
}

impl RaftSnapshotBuilder<TypeConfig> for PmStateMachineStore {
    async fn build_snapshot(&mut self) -> Result<Snapshot<TypeConfig>, StorageError<u64>> {
        // Large snapshots must not stall the executor driving Raft heartbeats.
        // Publish only after the await, even if the caller cancels this build.
        let shared = self.shared.clone();
        // Wait before taking the state lock or occupying a blocking thread.
        #[cfg(feature = "otel")]
        let queued = std::time::Instant::now();
        let permit = self
            .snapshot_slots
            .clone()
            .acquire_owned()
            .await
            .map_err(|e| StorageIOError::read_state_machine(AnyError::error(e)))?;
        #[cfg(feature = "otel")]
        crate::otel::record("pm.snapshot.queue", shared.shard_id, 1, queued, &[]);
        let (last_applied, last_membership, bytes, stored_bytes) =
            tokio::task::spawn_blocking(move || {
                // A cancelled builder can leave a blocking task running.
                let _permit = permit;
                #[cfg(feature = "otel")]
                let start = std::time::Instant::now();
                let guard = shared.state.read().unwrap();
                #[cfg(feature = "otel")]
                let locked = std::time::Instant::now();
                let data = guard.clone();
                drop(guard);
                #[cfg(feature = "otel")]
                let copied = std::time::Instant::now();
                let bytes = bincode::serialize(&data)?;
                #[cfg(feature = "otel")]
                crate::otel::record(
                    "pm.snapshot",
                    shared.shard_id,
                    bytes.len(),
                    start,
                    &[("locked", locked), ("copied", copied)],
                );
                // Release the captured ranges before copying the outgoing buffer.
                let last_applied = data.last_applied_log;
                let membership = data.last_membership.clone();
                drop(data);
                let stored_bytes = bytes.clone();
                Ok::<_, bincode::Error>((last_applied, membership, bytes, stored_bytes))
            })
            .await
            .map_err(|e| StorageIOError::read_state_machine(AnyError::error(e)))?
            .map_err(|e| StorageIOError::read_state_machine(AnyError::error(e)))?;

        let idx = self.snapshot_idx.fetch_add(1, Ordering::Relaxed) + 1;
        let snapshot_id = match last_applied {
            Some(lid) => format!("{}-{}-{}", lid.leader_id, lid.index, idx),
            None => format!("0-0-{idx}"),
        };

        let meta = SnapshotMeta {
            last_log_id: last_applied,
            last_membership,
            snapshot_id,
        };

        let stored = StoredSnapshot {
            meta: meta.clone(),
            data: stored_bytes,
        };

        if let Some(ref dir) = self.data_dir {
            atomic_write_snapshot(dir, &stored).map_err(|e| {
                StorageIOError::write_snapshot(Some(meta.signature()), AnyError::error(e))
            })?;
        }

        *self.current_snapshot.write().unwrap() = Some(stored);

        Ok(Snapshot {
            meta,
            snapshot: Box::new(Cursor::new(bytes)),
        })
    }
}

impl RaftStateMachine<TypeConfig> for PmStateMachineStore {
    type SnapshotBuilder = Self;

    async fn applied_state(
        &mut self,
    ) -> Result<(Option<LogId<u64>>, StoredMembership<u64, PmNode>), StorageError<u64>> {
        let guard = self.shared.state.read().unwrap();
        Ok((guard.last_applied_log, guard.last_membership.clone()))
    }

    async fn apply<I>(&mut self, entries: I) -> Result<Vec<PmResponse>, StorageError<u64>>
    where
        I: IntoIterator<Item = Entry<TypeConfig>> + OptionalSend,
        I::IntoIter: OptionalSend,
    {
        let mut responses = Vec::new();
        #[cfg(feature = "otel")]
        let start = std::time::Instant::now();
        let mut guard = self.shared.state.write().unwrap();
        #[cfg(feature = "otel")]
        let locked = std::time::Instant::now();

        for entry in entries {
            guard.last_applied_log = Some(entry.log_id);
            let resp = match entry.payload {
                EntryPayload::Blank => PmResponse::Empty,
                EntryPayload::Normal(cmd) => {
                    guard.apply_command(cmd, &self.shared.totals, Some(&self.shared.layout_tx))
                }
                EntryPayload::Membership(mem) => {
                    guard.last_membership = StoredMembership::new(Some(entry.log_id), mem);
                    PmResponse::Empty
                }
            };
            responses.push(resp);
        }

        self.shared
            .layout_version
            .store(guard.layout_version, Ordering::Release);
        self.shared
            .num_groups
            .store(guard.groups.len() as u64, Ordering::Release);

        drop(guard);
        #[cfg(feature = "otel")]
        crate::otel::record(
            "pm.apply",
            self.shared.shard_id,
            responses.len(),
            start,
            &[("locked", locked)],
        );
        Ok(responses)
    }

    async fn get_snapshot_builder(&mut self) -> Self::SnapshotBuilder {
        self.clone()
    }

    async fn begin_receiving_snapshot(
        &mut self,
    ) -> Result<Box<Cursor<Vec<u8>>>, StorageError<u64>> {
        Ok(Box::new(Cursor::new(Vec::new())))
    }

    async fn install_snapshot(
        &mut self,
        meta: &SnapshotMeta<u64, PmNode>,
        snapshot: Box<Cursor<Vec<u8>>>,
    ) -> Result<(), StorageError<u64>> {
        let bytes = snapshot.into_inner();
        let mut new_data: PmStateData = bincode::deserialize(&bytes).map_err(|e| {
            StorageIOError::read_snapshot(Some(meta.signature()), AnyError::error(e))
        })?;

        new_data.last_applied_log = meta.last_log_id;
        new_data.last_membership = meta.last_membership.clone();

        let stored = StoredSnapshot {
            meta: meta.clone(),
            data: bytes,
        };
        if let Some(ref dir) = self.data_dir {
            atomic_write_snapshot(dir, &stored).map_err(|e| {
                StorageIOError::write_snapshot(Some(meta.signature()), AnyError::error(e))
            })?;
        }

        self.shared.totals.rebuild(&new_data);
        self.shared
            .layout_version
            .store(new_data.layout_version, Ordering::Release);
        self.shared
            .num_groups
            .store(new_data.groups.len() as u64, Ordering::Release);

        *self.shared.state.write().unwrap() = new_data;
        *self.current_snapshot.write().unwrap() = Some(stored);
        Ok(())
    }

    async fn get_current_snapshot(
        &mut self,
    ) -> Result<Option<Snapshot<TypeConfig>>, StorageError<u64>> {
        let guard = self.current_snapshot.read().unwrap();
        Ok(guard.as_ref().map(|s| Snapshot {
            meta: s.meta.clone(),
            snapshot: Box::new(Cursor::new(s.data.clone())),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_ownership_isolated_and_restorable() {
        let mut session = SessionState::new("session".into(), 101, 100, 1);
        session.owned_group_mut(0).insert_range(10, 15);
        let frozen = session.clone();
        assert!(Arc::ptr_eq(&session.owned[0], &frozen.owned[0]));
        session.owned_group_mut(0).insert_range(15, 18);
        session.owned_group_mut(2).insert_range(20, 30);
        assert_eq!(session.owned[0].len(), 8);
        assert_eq!(frozen.owned.len(), 1);
        assert_eq!(frozen.owned[0].iter().collect::<Vec<_>>(), [(10, 15)]);

        let bytes = bincode::serialize(&frozen).unwrap();
        let restored: SessionState = bincode::deserialize(&bytes).unwrap();
        assert!(restored.owned[0].iter().eq(frozen.owned[0].iter()));
    }

    #[test]
    fn commit_entry_roundtrip() {
        let item = CompactBatchItem {
            session_idx: 0,
            group_id: 0,
            range_start: 2,
            range_end: 5,
            extra_ranges: vec![(9, 12)],
            gen_start: 11,
            ttl_ms: 5000,
            target_total: 17,
        };
        assert_eq!(item.count(), 6);
        let entry = CompactCommitEntry {
            items: BatchItems::Many(vec![item.clone()]),
        };
        let cmd = PmCommand::CommitAllocs {
            session_table: Arc::new(vec!["x".into()]),
            entries: Arc::new(vec![entry.clone()]),
            now_ms: 21,
        };
        let bytes = bincode::serialize(&cmd).unwrap();
        let decoded: PmCommand = bincode::deserialize(&bytes).unwrap();
        assert_eq!(bincode::serialize(&decoded).unwrap(), bytes);
        let replay = AllocReplay::One(item.to_last_alloc());
        let bytes = bincode::serialize(&replay).unwrap();
        let decoded: AllocReplay = bincode::deserialize(&bytes).unwrap();
        assert_eq!(decoded, replay);
    }

    #[tokio::test]
    async fn snapshot_roundtrip_preserves_captured_state() {
        let shared = Arc::new(SmSharedView::new_for_shard(0, 1, 2));
        let slots = Arc::new(tokio::sync::Semaphore::new(1));
        let mut store = PmStateMachineStore::open(shared.clone(), None, slots.clone()).unwrap();
        let busy = slots.acquire().await.unwrap();
        let waiting =
            tokio::time::timeout(std::time::Duration::from_millis(10), store.build_snapshot());
        assert!(waiting.await.is_err());
        assert!(shared.state.try_write().is_ok());
        drop(busy);
        shared.state.write().unwrap().layout_version = 42;
        let snapshot = store.build_snapshot().await.unwrap();
        assert_eq!(slots.available_permits(), 1);
        shared.state.write().unwrap().layout_version = 43;
        store
            .install_snapshot(&snapshot.meta, snapshot.snapshot)
            .await
            .unwrap();
        assert_eq!(shared.state.read().unwrap().layout_version, 42);
        assert_eq!(shared.layout_version.load(Ordering::Acquire), 42);
    }

    #[test]
    fn reclaim_sweep_matches_range_subtraction() {
        let mut reserved = RangeSet::new();
        for (start, end) in [(0, 10), (20, 40), (50, 80), (90, 100)] {
            reserved.insert_range(start, end);
        }
        let mut ranges = vec![
            (55, 57),
            (4, 22),
            (0, 2),
            (27, 36),
            (1, 3),
            (25, 34),
            (40, 50),
            (95, u64::MAX),
            (4, 22),
            (1, 92),
        ];
        for n in 0..=ranges.len() {
            let mut expected = reserved.clone();
            for &(lo, hi) in &ranges[..n] {
                expected.remove_range(lo, hi);
            }
            assert_eq!(
                unowned_ranges(&reserved, &mut ranges[..n]),
                expected.to_vec()
            );
        }
    }

    fn classified(
        held: Option<&SessionState>,
        count: u64,
        target: u64,
    ) -> Result<Option<Vec<LastAlloc>>, SessionMismatch> {
        classify_grows(std::iter::once(("s", held, count, target)))
    }

    #[test]
    fn target_total_tells_a_retry_from_the_next_grow() {
        // A session nobody holds starts from zero.
        assert_eq!(classified(None, 4, 4), Ok(None));
        assert_eq!(
            classified(None, 4, 9),
            Err(SessionMismatch {
                session: "s".into(),
                server_total: 0,
                target_total: 9,
            })
        );

        let first = LastAlloc::from_ranges(0, &[(0, 4)], 1000);
        let mut held = SessionState {
            total: 4,
            last: Some(first.clone()),
            ..Default::default()
        };
        // The same target is the grow already applied; the next one extends it.
        assert_eq!(classified(Some(&held), 4, 4), Ok(Some(vec![first.clone()])));
        assert_eq!(classified(Some(&held), 3, 7), Ok(None));
        // Older, skipped and oversized targets are refused.
        for target in [3, 5, 20] {
            assert!(classified(Some(&held), 4, target).is_err());
        }
        // A zero grow only renews the lease and leaves the replayable grow alone.
        assert_eq!(classified(Some(&held), 0, 4), Ok(None));
        // After an attach the total is known but no grow can be replayed.
        held.last = None;
        assert!(classified(Some(&held), 4, 4).is_err());
    }

    #[test]
    fn a_request_is_replayed_or_refused_as_a_whole() {
        let a = SessionState {
            name: "a".into(),
            total: 2,
            last: Some(LastAlloc::from_ranges(0, &[(0, 2)], 1)),
            ..Default::default()
        };
        let b = SessionState {
            name: "b".into(),
            total: 1,
            last: Some(LastAlloc::from_ranges(1, &[(0, 1)], 2)),
            ..Default::default()
        };
        let replay = vec![a.last.clone().unwrap(), b.last.clone().unwrap()];
        let both = [("a", Some(&a), 2, 2), ("b", Some(&b), 1, 1)];
        assert_eq!(classify_grows(both.into_iter()), Ok(Some(replay)));
        let next = [("a", Some(&a), 3, 5), ("b", Some(&b), 1, 2)];
        assert_eq!(classify_grows(next.into_iter()), Ok(None));
        // Half applied requests change nothing.
        let replayed_then_new = [("a", Some(&a), 2, 2), ("b", Some(&b), 1, 2)];
        assert!(classify_grows(replayed_then_new.into_iter()).is_err());
        let new_then_replayed = [("a", Some(&a), 3, 5), ("b", Some(&b), 1, 1)];
        assert!(classify_grows(new_then_replayed.into_iter()).is_err());
    }

    fn claim_kind(claim: Claim) -> &'static str {
        match claim {
            Claim::Granted(_) => "granted",
            Claim::InFlight => "in flight",
            Claim::CheckState => "check state",
        }
    }

    #[test]
    fn a_grant_is_held_until_its_commit_is_answered() {
        let totals = SessionTotals::default();
        // A session this node has not seen can only be grown from zero.
        assert_eq!(claim_kind(totals.claim("s", 3, 8)), "check state");
        let mut first = Claims::default();
        if let Claim::Granted(grant) = totals.claim("s", 3, 3) {
            first.push(grant);
        }
        // A retransmission is in flight; the next grow may extend it.
        assert_eq!(claim_kind(totals.claim("s", 3, 3)), "in flight");
        let mut second = Claims::default();
        if let Claim::Granted(grant) = totals.claim("s", 2, 5) {
            second.push(grant);
        }
        assert_eq!(claim_kind(totals.claim("s", 2, 9)), "check state");

        // Raft applies the first grow; the leader then answers its request.
        totals.applied("s", 3);
        drop(first);
        assert_eq!(claim_kind(totals.claim("s", 3, 3)), "check state");
        // The second never committed. Once it is given up, only what Raft holds may be extended.
        drop(second);
        assert_eq!(claim_kind(totals.claim("s", 2, 5)), "granted");

        totals.forget("s");
        assert_eq!(claim_kind(totals.claim("s", 2, 5)), "check state");
        assert_eq!(claim_kind(totals.claim("s", 1, 1)), "granted");
    }

    #[test]
    fn sm_reserve_grow_replay_release_recycle() {
        let shared = SmSharedView::new_for_shard(0, 1, 2);
        let totals = &shared.totals;
        let mut data = PmStateData::new_for_shard(0, 1, 2);

        let reserve = |data: &mut PmStateData, term: u64, want: u64| match data.apply_command(
            PmCommand::ReserveRanges {
                term,
                requests: vec![(0, want)],
            },
            totals,
            None,
        ) {
            PmResponse::Reserved(chunks) => chunks,
            other => panic!("expected Reserved, got {other:?}"),
        };
        // A grow carries the session total it ends at.
        let grow = |data: &mut PmStateData, count: u64, target: u64, now_ms: u64| {
            let entry = CompactCommitEntry {
                items: BatchItems::One(CompactBatchItem {
                    session_idx: 0,
                    group_id: 0,
                    range_start: target - count,
                    range_end: target,
                    extra_ranges: Vec::new(),
                    gen_start: 1000 + target - count,
                    ttl_ms: 5000,
                    target_total: target,
                }),
            };
            match data.apply_command(
                PmCommand::CommitAllocs {
                    session_table: Arc::new(vec!["sess-1".into()]),
                    entries: Arc::new(vec![entry]),
                    now_ms,
                },
                totals,
                None,
            ) {
                PmResponse::Committed { overrides } => match overrides.as_slice() {
                    [] => Ok(None),
                    [(0, EntryOutcome::Replayed(replay))] => Ok(Some(replay.clone())),
                    [(0, EntryOutcome::Rejected(mismatch))] => Err(mismatch.clone()),
                    other => panic!("unexpected overrides {other:?}"),
                },
                other => panic!("expected Committed, got {other:?}"),
            }
        };

        // 1. Reserve 10 stripes on group 0 for term 1.
        let chunks = reserve(&mut data, 1, 10);
        assert_eq!((chunks[0].hi_start, chunks[0].hi_end), (0, 10));

        // 2. Grow session-1 to 4. The exact short TTL is kept (1000 + 5000, not the 600s default).
        assert_eq!(grow(&mut data, 4, 4, 1000), Ok(None));
        let sess = data.session("sess-1").unwrap();
        assert_eq!(
            (sess.total, sess.lease_expire_ms, sess.ttl_ms),
            (4, 6000, 5000)
        );
        assert_eq!(claim_kind(totals.claim("sess-1", 1, 1)), "check state");

        // 3. The same grow is retried: the original extents come back and nothing is taken twice.
        let first = LastAlloc::from_ranges(0, &[(0, 4)], 1000);
        assert_eq!(
            grow(&mut data, 4, 4, 1100),
            Ok(Some(AllocReplay::One(first.clone())))
        );
        let sess = data.session("sess-1").unwrap();
        assert_eq!(
            (sess.total, sess.owned[0].len(), sess.lease_expire_ms),
            (4, 4, 6100)
        );
        // 3b. The same target with another count is not the request that was applied.
        assert_eq!(
            grow(&mut data, 2, 4, 1150),
            Err(SessionMismatch {
                session: "sess-1".into(),
                server_total: 4,
                target_total: 4,
            })
        );
        assert_eq!(data.session("sess-1").unwrap().lease_expire_ms, 6100);

        // 4. The next grow extends the total; the one before can no longer be replayed.
        assert_eq!(grow(&mut data, 3, 7, 1200), Ok(None));
        assert_eq!(
            grow(&mut data, 4, 4, 1300),
            Err(SessionMismatch {
                session: "sess-1".into(),
                server_total: 7,
                target_total: 4,
            })
        );

        // 5. Attaching keeps what the session holds but starts a new sequence of grows.
        let extents = [0, 1]
            .map(|idx| CompactExtent {
                stripe_group_id: 0,
                base_stripe_idx: idx,
                valid_subblocks: 0,
                generation: 1000 + idx,
                rolling_hash: 0,
            })
            .to_vec();
        let attached = data.apply_command(
            PmCommand::AttachSession {
                client_id: "c1".into(),
                req_id: 1,
                session_id: "sess-1".into(),
                ttl_ms: 5000,
                now_ms: 1400,
                extents,
            },
            totals,
            None,
        );
        let PmResponse::Attached {
            attached_count: 2,
            rejected: false,
        } = attached
        else {
            panic!("expected Attached, got {attached:?}")
        };
        let sess = data.session("sess-1").unwrap();
        assert_eq!((sess.total, sess.owned[0].len()), (7, 7));
        assert!(sess.last.is_none());
        assert!(grow(&mut data, 3, 7, 1500).is_err());
        assert_eq!(grow(&mut data, 3, 10, 1500), Ok(None));

        // 6. Term 2 starts: reserve starts at 10.
        let chunks = reserve(&mut data, 2, 10);
        assert_eq!((chunks[0].hi_start, chunks[0].hi_end), (10, 20));

        // 7. Release session-1 -> [0, 10) returns to free_list and the session is forgotten.
        let released = data.apply_command(
            PmCommand::ReleaseSession {
                session_id: "sess-1".into(),
                now_ms: 2000,
                force: true,
            },
            totals,
            None,
        );
        let PmResponse::Released(10) = released else {
            panic!("expected Released(10), got {released:?}")
        };
        assert!(matches!(totals.claim("sess-1", 1, 1), Claim::Granted(_)));

        // 8. The next reserve pops [0, 6) from free_list.
        let chunks = reserve(&mut data, 2, 6);
        assert_eq!(chunks[0].free_ranges, vec![(0, 6)]);
        assert_eq!((chunks[0].hi_start, chunks[0].hi_end), (20, 20));
    }
}

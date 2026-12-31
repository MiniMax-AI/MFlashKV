use std::collections::{BTreeSet, HashMap};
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
pub const DEFAULT_UNITS_PER_EXTENT: u32 = 16;
pub const DEFAULT_SESSION_TTL_MS: u64 = 3_600_000;
pub const SESSION_FAILOVER_GRACE_MS: u64 = 30_000;

/// Compact wire-independent extent representation (used by `AttachOwner`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactExtent {
    pub stripe_group_id: u32,
    pub unit_runs: Vec<(u64, u32)>,
    pub generation: u64,
    pub rolling_hash: u64,
}

/// The extents granted by a owner's latest grow. Kept with the owner so a
/// retried request is answered with the same descriptors instead of a second
/// allocation. The primary range is inline, so a contiguous grow never heap-allocates.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LastAlloc {
    pub group_id: u32,
    pub range_start: u64,
    pub range_end: u64,
    pub extra_ranges: Vec<(u64, u64)>,
    pub gen_start: u64,
    pub ext_count: u32,
}

impl LastAlloc {
    #[inline]
    pub fn from_ranges(group_id: u32, ranges: &[(u64, u64)], gen_start: u64, ext_count: u32) -> Self {
        match ranges {
            [] => Self {
                group_id,
                range_start: 0,
                range_end: 0,
                extra_ranges: Vec::new(),
                gen_start,
                ext_count,
            },
            [(s, e)] => Self {
                group_id,
                range_start: *s,
                range_end: *e,
                extra_ranges: Vec::new(),
                gen_start,
                ext_count,
            },
            [(s, e), rest @ ..] => Self {
                group_id,
                range_start: *s,
                range_end: *e,
                extra_ranges: rest.to_vec(),
                gen_start,
                ext_count,
            },
        }
    }

    /// Extents in this grow.
    #[inline]
    pub fn count(&self) -> u64 {
        u64::from(self.ext_count)
    }
}

impl From<Vec<LastAlloc>> for AllocReplay {
    fn from(mut records: Vec<LastAlloc>) -> Self {
        match records.len() {
            // Cannot panic: match arm guarantees `records` has length 1.
            1 => AllocReplay::One(records.pop().unwrap()),
            _ => AllocReplay::Many(Arc::new(records)),
        }
    }
}

/// A whole request replayed from its owners: the grow of each item, in request order.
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

/// Compact item inside a `CommitAllocs` batch: references `owner_table[owner_idx]` (4B u32
/// instead of duplicating `String` per entry) with inline primary stripe range.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactBatchItem {
    pub owner_idx: u32,
    pub group_id: u32,
    pub range_start: u64,
    pub range_end: u64,
    pub extra_ranges: Vec<(u64, u64)>,
    pub gen_start: u64,
    pub ttl_ms: u64,
    pub ext_count: u32,
    pub session_id: String,
    pub session_ttl_ms: u64,
    pub used_units: u64,
    /// Owner total this grow ends at; it is what makes the request idempotent.
    pub target_total: u64,
}

impl CompactBatchItem {
    /// Extents in this grow.
    #[inline]
    pub fn count(&self) -> u64 {
        u64::from(self.ext_count)
    }

    #[inline]
    pub fn to_last_alloc(&self) -> LastAlloc {
        LastAlloc {
            group_id: self.group_id,
            range_start: self.range_start,
            range_end: self.range_end,
            extra_ranges: self.extra_ranges.clone(),
            gen_start: self.gen_start,
            ext_count: self.ext_count,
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

/// One client request stored inside `PmCommand::CommitAllocs`. Owners name
/// distinct writers, and each item's `target_total` identifies its grow.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactCommitEntry {
    pub items: BatchItems,
}

/// A grow's target does not extend its owner's total on this replica.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OwnerMismatch {
    pub owner: String,
    pub server_total: u64,
    pub target_total: u64,
}

impl fmt::Display for OwnerMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "owner {:?}: server total {}, request targets {}",
            self.owner, self.server_total, self.target_total
        )
    }
}

/// Result of a request whose items were not all newly applied.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum EntryOutcome {
    /// Every item was applied before; these are the extents of that grow.
    Replayed(AllocReplay),
    /// Refused without changing any owner.
    Rejected(OwnerMismatch),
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
    /// Batch-commit extent ownership using a batch-local interned `owner_table`.
    CommitAllocs {
        // Replication and application clone the same immutable log entry.
        // Serde serializes the Vec contents, preserving the existing WAL format.
        owner_table: Arc<Vec<String>>,
        entries: Arc<Vec<CompactCommitEntry>>,
        now_ms: u64,
    },
    /// Failover reconciliation: attach client-held extents to an owner.
    AttachOwner {
        owner_id: String,
        session_id: String,
        session_ttl_ms: u64,
        used_units: u64,
        ttl_ms: u64,
        now_ms: u64,
        extents: Vec<CompactExtent>,
    },
    /// Explicitly release an owner under its session.
    ReleaseOwner {
        owner_id: String,
        session_id: String,
    },
    /// Extend the write lease of every named live unsealed owner, in request order.
    RenewOwners {
        items: Vec<(String, String, u64)>,
        now_ms: u64,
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
    /// End the write lease of named owners and reclaim unused tail Units.
    SealOwners { items: Vec<(String, String, u64)>, now_ms: u64 },
    /// Extend the retention lease of named sessions without renewing owner write leases.
    RenewSessions { items: Vec<(String, u64)>, now_ms: u64 },
    /// Delete a session and every owner under it.
    ReleaseSession { session_id: String },
    /// Leader-driven active expiry sweep for owner write leases and session retention leases.
    ExpireLeases { term: u64, now_ms: u64, leader_uptime_ms: u64, owner_ids: Vec<String>, session_ids: Vec<String> },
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
    /// One flag per requested owner, in request order: `false` for an owner that
    /// is unknown or whose lease has already run out.
    Renewed(Vec<bool>),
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
pub struct OwnerState {
    pub name: String,
    pub lease_expire_ms: u64,
    pub ttl_ms: u64,
    /// Direct O(1) indexed by `group_id as usize`.
    // Snapshot capture shares each group. Only a writer racing the encoder
    // copies its own group's intervals, outside the snapshot read section.
    pub owned: Vec<Arc<OwnedRanges>>,
    /// Extents granted since the owner was created or attached. Ownership
    /// only grows until the owner is sealed or released.
    pub total: u64,
    pub session_id: String,
    pub sealed: bool,
    pub used_units: u64,
    pub total_units: u64,
    linear: Arc<Vec<(u32, u64, u64)>>,
    extent_sizes: Vec<(u64, u64)>,
    /// The latest grow, replayed when the request that produced it is retried.
    pub last: Option<LastAlloc>,
}

impl OwnerState {
    fn new(name: String, expire_ms: u64, ttl_ms: u64, num_groups: usize) -> Self {
        Self {
            name,
            lease_expire_ms: expire_ms,
            ttl_ms,
            owned: vec![Arc::new(OwnedRanges::default()); num_groups],
            total: 0,
            last: None,
            ..Self::default()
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

    /// A lease was granted and has run out at `now_ms`: the owner holds nothing,
    /// so neither a replayed nor a new grow may revive it. An owner that never
    /// received a lease (`lease_expire_ms == 0`, interned by a refused request)
    /// is not expired — it simply holds nothing yet.
    #[inline]
    fn lease_expired_at(&self, now_ms: u64) -> bool {
        self.lease_expire_ms != 0 && now_ms >= self.lease_expire_ms
    }

    /// A lease was granted and is still running at `now_ms`, so it may be extended.
    #[inline]
    fn lease_live_at(&self, now_ms: u64) -> bool {
        !self.sealed && self.lease_expire_ms != 0 && now_ms < self.lease_expire_ms
    }

    #[inline]
    fn can_write(&self, now_ms: u64) -> bool {
        !self.sealed && !self.lease_expired_at(now_ms)
    }

    #[inline]
    fn valid_usage(&self, session_id: &str, used: u64) -> Option<u64> {
        let eff = if used == 0 { self.used_units } else { used };
        ((self.session_id.is_empty() || self.session_id == session_id)
            && (self.used_units..=self.total_units).contains(&eff))
        .then_some(eff)
    }

    #[inline]
    fn past_grace(&self, now_ms: u64, uptime: u64) -> bool {
        !self.sealed && self.lease_expired_at(now_ms) && uptime >= self.ttl_ms
    }

    fn append_run(&mut self, group: u32, start: u64, end: u64) {
        if start >= end {
            return;
        }
        self.owned_group_mut(group as usize).insert_range(start, end);
        let linear = Arc::make_mut(&mut self.linear);
        if let Some((_, _, tail)) = linear.last_mut().filter(|(g, _, e)| *g == group && *e == start) {
            *tail = end;
        } else {
            linear.push((group, start, end));
        }
        self.total_units += end - start;
    }

    fn add_extents(&mut self, units: u64, count: u64) {
        if let Some((_, n)) = self.extent_sizes.last_mut().filter(|(size, _)| *size == units) {
            *n += count;
        } else {
            self.extent_sizes.push((units, count));
        }
        self.total += count;
    }
}

/// Decide a whole request from the replicated totals of its owners.
/// Each item carries `(owner, replicated state, count, target_total)`.
/// `Ok(None)`: every item is a new grow. `Ok(Some(records))`: every item was applied
/// before, in request order. `Err`: an item disagrees with its owner, its lease has
/// run out at `now_ms`, or the request is half applied, so nothing may change. An owner
/// has one writer, so the target alone tells a retried request from the next one; the
/// count confirms it is the same.
pub fn classify_grows<'a>(
    now_ms: u64,
    grows: impl ExactSizeIterator<Item = (&'a str, Option<&'a OwnerState>, u64, u64, &'a str, u64)>,
) -> Result<Option<Vec<LastAlloc>>, OwnerMismatch> {
    let mut records = Vec::new();
    let mut fresh = false;
    for (owner, state, count, target, session, used) in grows {
        let total = state.map_or(0, |s| s.total);
        let mismatch = || OwnerMismatch {
            owner: owner.to_owned(),
            server_total: total,
            target_total: target,
        };
        // An expired lease cannot be replayed and is never implicitly renewed.
        if session.is_empty() || !state.map_or(used == 0, |s| s.can_write(now_ms) && s.valid_usage(session, used).is_some()) {
            return Err(mismatch());
        }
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
    Granted(Arc<OwnerProgress>),
    /// The same target is granted but not applied yet. The writer must retry.
    InFlight,
    /// Only the replicated state can tell whether the target was applied.
    CheckState,
}

/// Node-local view of one owner's total. Every replica mirrors `applied`. A
/// leader also counts the targets it has granted that Raft has not applied yet,
/// which keeps a retransmission from allocating twice and lets pipelined grows
/// extend each other.
#[derive(Debug, Default)]
pub struct OwnerProgress {
    state: Mutex<Progress>,
}

#[derive(Debug, Default)]
struct Progress {
    applied: u64,
    lease_expire_ms: u64,
    session_id: String,
    sealed: bool,
    used_units: u64,
    total_units: u64,
    /// Highest target this node granted and has not given up.
    reserved: u64,
    /// Grants between `applied` and `reserved` still in flight.
    inflight: u32,
}

impl OwnerProgress {
    fn new(applied: u64, lease_expire_ms: u64) -> Self {
        Self {
            state: Mutex::new(Progress {
                applied,
                lease_expire_ms,
                reserved: applied,
                inflight: 0,
                ..Progress::default()
            }),
        }
    }

    fn claim(self: &Arc<Self>, count: u64, target: u64, now_ms: u64, session: &str, used: u64) -> Claim {
        // Cannot panic: `state` critical sections only update `Progress` fields and never panic, so the mutex is never poisoned.
        let mut p = self.state.lock().unwrap();
        let eff = if used == 0 { p.used_units } else { used };
        // Consult replicated state before drawing any stripes if this lease may have expired.
        if target <= p.applied || p.sealed || (p.lease_expire_ms != 0 && now_ms >= p.lease_expire_ms)
            || (!p.session_id.is_empty() && p.session_id != session)
            || !(p.used_units..=p.total_units).contains(&eff)
        {
            Claim::CheckState
        } else if target <= p.reserved {
            Claim::InFlight
        } else if Some(target) == p.reserved.checked_add(count) {
            if p.session_id.is_empty() {
                session.clone_into(&mut p.session_id);
            }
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
        // Cannot panic: `state` critical sections never panic, so the mutex is never poisoned.
        let mut p = self.state.lock().unwrap();
        p.inflight = p.inflight.saturating_sub(1);
        if p.inflight == 0 {
            p.reserved = p.applied;
            if p.lease_expire_ms == 0 {
                p.session_id.clear();
            }
        }
    }

    fn set_applied(&self, owner: &OwnerState) {
        // Cannot panic: `state` critical sections never panic, so the mutex is never poisoned.
        let mut p = self.state.lock().unwrap();
        p.applied = owner.total;
        p.lease_expire_ms = owner.lease_expire_ms;
        p.session_id.clone_from(&owner.session_id);
        p.sealed = owner.sealed;
        p.used_units = owner.used_units;
        p.total_units = owner.total_units;
        p.reserved = if p.inflight == 0 { owner.total } else { p.reserved.max(owner.total) };
    }
}

/// Grants one request holds until its commit is answered. Releasing is the
/// default: a request that is given up on merely gets dropped.
#[derive(Debug, Default)]
pub struct Claims(SmallVec<[Arc<OwnerProgress>; 4]>);

impl Claims {
    pub fn push(&mut self, progress: Arc<OwnerProgress>) {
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

/// Totals of every live owner on this node. The request path reads them
/// without taking the state-machine lock.
#[derive(Debug, Default)]
pub struct OwnerTotals {
    owners: DashMap<String, Arc<OwnerProgress>, FxBuildHasher>,
}

impl OwnerTotals {
    pub fn claim(&self, owner: &str, count: u64, target: u64, now_ms: u64, session: &str, used: u64) -> Claim {
        if session.is_empty() {
            return Claim::CheckState;
        }
        if let Some(progress) = self.owners.get(owner) {
            return progress.value().claim(count, target, now_ms, session, used);
        }
        // An owner this node has not seen holds nothing, so its first grow starts from zero.
        if target != count || used != 0 {
            return Claim::CheckState;
        }
        match self.owners.entry(owner.to_owned()) {
            DashEntry::Occupied(e) => e.get().claim(count, target, now_ms, session, used),
            DashEntry::Vacant(v) => v
                .insert(Arc::new(OwnerProgress::new(0, 0)))
                .claim(count, target, now_ms, session, used),
        }
    }

    /// Mirror the total and lease expiration that Raft has just applied.
    pub fn applied(&self, owner: &OwnerState) {
        if let Some(progress) = self.owners.get(&owner.name) {
            return progress.set_applied(owner);
        }
        let p = Arc::new(OwnerProgress::new(0, 0));
        p.set_applied(owner);
        self.owners.entry(owner.name.clone()).or_insert(p).set_applied(owner);
    }

    pub fn forget(&self, owner: &str) {
        self.owners.remove(owner);
    }

    pub fn rebuild(&self, data: &PmStateData) {
        self.owners.clear();
        for owner in data.owners.iter().flatten() {
            self.applied(owner);
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SessionState {
    pub ttl_ms: u64,
    pub expire_ms: u64,
    pub owners: BTreeSet<u32>,
}

impl SessionState {
    fn renew(&mut self, now_ms: u64, ttl_ms: u64) {
        if ttl_ms != 0 {
            self.ttl_ms = ttl_ms;
        }
        self.expire_ms = self.expire_ms.max(now_ms.saturating_add(self.ttl_ms));
    }
}

/// Complete deterministic state of the Pool Manager state machine.
/// Uses integer-interned owner slots + O(1) group arrays for minimal `apply()` latency.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PmStateData {
    pub last_applied_log: Option<LogId<u64>>,
    pub last_membership: StoredMembership<u64, PmNode>,
    pub layout_version: u64,
    pub active_term: u64,
    pub groups: Vec<GroupState>,
    pub owner_name_to_id: HashMap<String, u32>,
    pub owners: Vec<Option<OwnerState>>,
    pub free_owner_slots: Vec<u32>,
    pub active_owners: usize,
    pub sessions: HashMap<String, SessionState>,
    pub units_per_extent: u32,
    pub default_session_ttl_ms: u64,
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
            owner_name_to_id: HashMap::with_capacity(256),
            owners: Vec::with_capacity(256),
            free_owner_slots: Vec::new(),
            active_owners: 0,
            sessions: HashMap::new(),
            units_per_extent: DEFAULT_UNITS_PER_EXTENT,
            default_session_ttl_ms: DEFAULT_SESSION_TTL_MS,
        }
    }

    #[inline]
    fn get_or_intern_owner(&mut self, name: &str, expire_ms: u64, ttl_ms: u64) -> u32 {
        if let Some(&id) = self.owner_name_to_id.get(name) {
            return id;
        }
        let num_groups = self.groups.len();
        let owner = OwnerState::new(name.to_owned(), expire_ms, ttl_ms, num_groups);
        let id = if let Some(slot) = self.free_owner_slots.pop() {
            self.owners[slot as usize] = Some(owner);
            slot
        } else {
            let slot = self.owners.len() as u32;
            self.owners.push(Some(owner));
            slot
        };
        self.owner_name_to_id.insert(name.to_owned(), id);
        self.active_owners += 1;
        id
    }

    /// The replicated state of one live owner.
    pub fn owner(&self, name: &str) -> Option<&OwnerState> {
        self.owner_name_to_id
            .get(name)
            .and_then(|&id| self.owners[id as usize].as_ref())
    }

    /// The replicated state of one live owner, for a writer.
    fn owner_mut(&mut self, name: &str) -> Option<&mut OwnerState> {
        let id = *self.owner_name_to_id.get(name)?;
        self.owners[id as usize].as_mut()
    }

    /// Whether `owner_id` may take every one of `extents`. All of them are checked
    /// before any state changes, so a refused attach leaves every owner as it was:
    /// a stripe another owner still holds, or one the live term has reserved for the
    /// local allocation pool, is not transferable.
    fn attach_admissible(&self, owner_id: &str, extents: &[CompactExtent]) -> Option<Vec<Vec<(u64, u64)>>> {
        let mut groups: Vec<u32> = extents.iter().map(|e| e.stripe_group_id).collect();
        groups.sort_unstable();
        groups.dedup();

        // Stripes every other owner holds, gathered only for the groups named here.
        let mut held_elsewhere: HashMap<u32, RangeSet> = HashMap::new();
        for other in self.owners.iter().flatten() {
            if other.name == owner_id {
                continue;
            }
            for &g in &groups {
                let Some(owned) = other.owned.get(g as usize) else {
                    continue;
                };
                if owned.is_empty() {
                    continue;
                }
                let set = held_elsewhere.entry(g).or_default();
                for (s, e) in owned.iter() {
                    set.insert_range(s, e);
                }
            }
        }

        let mine = self.owner(owner_id);
        let mut seen: HashMap<u32, RangeSet> = HashMap::new();
        let mut added = Vec::with_capacity(extents.len());
        for ext in extents {
            let g = ext.stripe_group_id;
            let grp = self.groups.get(g as usize)?;
            if ext.unit_runs.is_empty() {
                return None;
            }
            let seen_g = seen.entry(g).or_default();
            let my_owned = mine.and_then(|owner| owner.owned.get(g as usize));
            let other_set = held_elsewhere.get(&g);
            let mut ext_runs = Vec::new();
            for &(start, count) in &ext.unit_runs {
                let end = start.checked_add(u64::from(count))?;
                if count == 0 || end > grp.reserved_hi || seen_g.insert_range(start, end) != u64::from(count) {
                    return None;
                }
                if count == 1 && my_owned.is_some_and(|o| o.contains(start)) {
                    if other_set.is_some_and(|s| s.contains(start)) {
                        return None;
                    }
                    continue;
                }
                let mut missing = RangeSet::new();
                missing.insert_range(start, end);
                if other_set.is_some_and(|set| !missing.intersection(set).is_empty()) {
                    return None;
                }
                if let Some(owned) = my_owned {
                    for page in owned.pages() {
                        missing.subtract(page);
                    }
                }
                if !missing.intersection(&grp.current_term_reserved).is_empty() {
                    return None;
                }
                ext_runs.extend(missing.iter());
                missing.subtract(&grp.free_list);
                missing.subtract(&grp.abandoned_ranges);
                if !missing.is_empty() {
                    return None;
                }
            }
            added.push(ext_runs);
        }
        Some(added)
    }

    fn touch_session(&mut self, id: &str, slot: Option<u32>, now_ms: u64, ttl_ms: u64, write_expire_ms: u64) {
        let default_ttl = self.default_session_ttl_ms.max(1);
        let session = self.sessions.entry(id.to_owned()).or_insert_with(|| SessionState {
            ttl_ms: default_ttl,
            expire_ms: 0,
            owners: BTreeSet::new(),
        });
        if let Some(slot) = slot {
            session.owners.insert(slot);
        }
        session.renew(now_ms, ttl_ms);
        session.expire_ms = session.expire_ms.max(write_expire_ms);
    }

    fn seal_tail(&mut self, slot: usize, used: u64, totals: &OwnerTotals) {
        // Ignore vacant slot: callers already verified `slot`, and a missing owner has no tail Units to reclaim.
        let Some(owner) = self.owners.get_mut(slot).and_then(Option::as_mut) else {
            return;
        };
        let reclaim = owner.total_units.saturating_sub(used);
        let mut left = reclaim;
        while left > 0 {
            // Ignore remaining `left` if recorded linear runs are exhausted early, avoiding freeing unowned ranges.
            let Some(&(g, start, end)) = owner.linear.last() else {
                break;
            };
            let cut = end - left.min(end - start);
            owner.owned_group_mut(g as usize).remove_range(cut, end);
            if let Some(grp) = self.groups.get_mut(g as usize) {
                grp.current_term_reserved.remove_range(cut, end);
                grp.abandoned_ranges.remove_range(cut, end);
                grp.free_list.insert_range(cut, end);
            }
            left -= end - cut;
            if cut == start {
                Arc::make_mut(&mut owner.linear).pop();
            } else {
                // Cannot panic: `owner.linear.last()` returned `Some` above and `owner.linear` was not modified.
                Arc::make_mut(&mut owner.linear).last_mut().unwrap().2 = cut;
            }
        }
        let mut left = reclaim;
        while left > 0 {
            // Ignore remaining `left` if recorded extent batches are exhausted (`owner.total` is already 0).
            let Some((size, count)) = owner.extent_sizes.pop() else {
                break;
            };
            let keep = (size * count).saturating_sub(left);
            left = left.saturating_sub(size * count);
            owner.total -= count;
            if keep / size > 0 {
                owner.add_extents(size, keep / size);
            }
            if keep % size > 0 {
                owner.add_extents(keep % size, 1);
            }
        }
        owner.total_units = used;
        owner.used_units = used;
        owner.sealed = true;
        owner.last = None;
        totals.applied(owner);
    }

    fn remove_owner(&mut self, slot: u32, totals: &OwnerTotals) -> u64 {
        let Some(owner) = self.owners[slot as usize].take() else { return 0; };
        self.owner_name_to_id.remove(&owner.name);
        totals.forget(&owner.name);
        self.free_owner_slots.push(slot);
        self.active_owners = self.active_owners.saturating_sub(1);
        if let Some(session) = self.sessions.get_mut(&owner.session_id) {
            session.owners.remove(&slot);
        }
        let released = owner.total;
        for (gid, rs) in owner.owned.into_iter().enumerate() {
            if !rs.is_empty() {
                if let Some(grp) = self.groups.get_mut(gid) {
                    for page in rs.pages() {
                        grp.current_term_reserved.subtract(page);
                        grp.abandoned_ranges.subtract(page);
                        grp.free_list.merge_from(page);
                    }
                }
            }
        }
        released
    }

    fn remove_session(&mut self, id: &str, totals: &OwnerTotals) {
        if let Some(session) = self.sessions.remove(id) {
            for slot in session.owners {
                self.remove_owner(slot, totals);
            }
        }
    }

    fn session_past_grace(&self, session: &SessionState, now_ms: u64, uptime_ms: u64) -> bool {
        now_ms >= session.expire_ms
            && uptime_ms >= session.ttl_ms.min(SESSION_FAILOVER_GRACE_MS)
            && session.owners.iter().all(|&slot| {
                // Default to `true` if a slot is vacant: an already-removed owner holds no live write lease
                // and must not block expired session reclamation.
                self.owners
                    .get(slot as usize)
                    .and_then(Option::as_ref)
                    .is_none_or(|owner| owner.sealed || owner.past_grace(now_ms, uptime_ms))
            })
    }

    /// Take ownership of every item of a request already classified as new.
    fn grow_owners(
        &mut self,
        items: &[CompactBatchItem],
        owner_table: &[String],
        oid_map: &mut [Option<u32>],
        now_ms: u64,
        totals: &OwnerTotals,
    ) {
        let n_groups = self.groups.len();
        let units_per_ext = u64::from(self.units_per_extent.max(1));
        // Zero-String, O(1) array-indexed application loop.
        for item in items {
            // Use 0 for initial expire/ttl so the exact per-item TTL (including
            // short TTLs < 600s) is set rather than clamping to the 600s default.
            let ttl_ms = if item.ttl_ms == 0 { 600_000 } else { item.ttl_ms };
            let idx = item.owner_idx as usize;
            let slot_id = *oid_map[idx].get_or_insert_with(|| self.get_or_intern_owner(&owner_table[idx], 0, 0));
            let gidx = item.group_id as usize;

            if let Some(owner) = self.owners[slot_id as usize].as_mut() {
                let new_in_session = owner.session_id.is_empty();
                if new_in_session {
                    owner.session_id.clone_from(&item.session_id);
                }
                owner.renew(now_ms.saturating_add(ttl_ms), ttl_ms);
                if item.used_units != 0 {
                    owner.used_units = item.used_units;
                }
                owner.append_run(item.group_id, item.range_start, item.range_end);
                for &(s, e) in &item.extra_ranges {
                    owner.append_run(item.group_id, s, e);
                }
                if item.count() > 0 {
                    owner.add_extents(units_per_ext, item.count());
                    owner.last = Some(item.to_last_alloc());
                }
                let expire_ms = owner.lease_expire_ms;
                totals.applied(owner);
                self.touch_session(&item.session_id, new_in_session.then_some(slot_id), now_ms, item.session_ttl_ms, expire_ms);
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
        }
    }

    pub fn apply_command(
        &mut self,
        cmd: PmCommand,
        totals: &OwnerTotals,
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
                owner_table,
                entries,
                now_ms,
            } => {
                // Lookup existing slots; intern new owners only when an entry is accepted.
                let mut oid_map: Vec<Option<u32>> = owner_table
                    .iter()
                    .map(|name| self.owner_name_to_id.get(name).copied())
                    .collect();

                let mut overrides = Vec::new();
                for (idx, entry) in entries.iter().enumerate() {
                    let items = entry.items.as_slice();
                    let grows = items.iter().map(|item| {
                        let owner = oid_map[item.owner_idx as usize]
                            .and_then(|id| self.owners[id as usize].as_ref());
                        (
                            owner_table[item.owner_idx as usize].as_str(),
                            owner,
                            item.count(),
                            item.target_total,
                            item.session_id.as_str(),
                            item.used_units,
                        )
                    });
                    let outcome = match classify_grows(now_ms, grows) {
                        Ok(None) => {
                            self.grow_owners(items, &owner_table, &mut oid_map, now_ms, totals);
                            None
                        }
                        Ok(Some(records)) => {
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

            PmCommand::AttachOwner {
                owner_id,
                session_id,
                session_ttl_ms,
                used_units,
                ttl_ms,
                now_ms,
                extents,
            } => {
                let mine = self.owner(&owner_id);
                let (prev_used, prev_units) = mine.map_or((0, 0), |o| (o.used_units, o.total_units));
                let eff_used = if used_units == 0 { prev_used } else { used_units };
                let Some(added) = (!session_id.is_empty()
                    && !mine.is_some_and(|o| !o.session_id.is_empty() && o.session_id != session_id)
                    && eff_used >= prev_used)
                    .then(|| self.attach_admissible(&owner_id, &extents))
                    .flatten()
                    .filter(|added| eff_used <= prev_units + added.iter().flatten().map(|&(s, e)| e - s).sum::<u64>())
                else {
                    return PmResponse::Attached {
                        attached_count: 0,
                        rejected: true,
                    };
                };

                let eff_ttl = if ttl_ms == 0 { 600_000 } else { ttl_ms };
                let expire = now_ms.saturating_add(eff_ttl);
                let slot_id = self.get_or_intern_owner(&owner_id, expire, eff_ttl);
                let slot = slot_id as usize;
                if self.owners.get(slot).and_then(Option::as_ref).is_none() {
                    return PmResponse::Attached {
                        attached_count: 0,
                        rejected: true,
                    };
                }
                let mut new_in_session = false;
                if let Some(owner) = self.owners[slot].as_mut() {
                    if expire > owner.lease_expire_ms {
                        owner.lease_expire_ms = expire;
                    }
                    owner.ttl_ms = eff_ttl;
                    new_in_session = owner.session_id.is_empty();
                    if new_in_session {
                        owner.session_id.clone_from(&session_id);
                    }
                    owner.sealed = false;
                    owner.used_units = eff_used;
                }

                let mut attached = 0u32;
                for (ext, runs) in extents.into_iter().zip(added) {
                    let g = ext.stripe_group_id as usize;
                    let mut ext_added = 0u64;
                    for (s, e) in runs {
                        if let Some(owner) = self.owners[slot].as_mut() {
                            owner.append_run(g as u32, s, e);
                        }
                        if let Some(grp) = self.groups.get_mut(g) {
                            if !grp.free_list.is_empty() {
                                grp.free_list.remove_range(s, e);
                            }
                            if !grp.abandoned_ranges.is_empty() {
                                grp.abandoned_ranges.remove_range(s, e);
                            }
                        }
                        ext_added += e - s;
                    }
                    if ext_added > 0 {
                        // Ignore impossible `None`: `self.owners.get(slot)` was verified `Some` above.
                        if let Some(owner) = self.owners[slot].as_mut() {
                            owner.add_extents(ext_added, 1);
                        }
                    }
                    attached += 1;
                }
                // An attached owner starts a new sequence of grows: its total is
                // what it holds now, and no earlier grow can be replayed.
                if let Some(owner) = self.owners[slot].as_mut() {
                    owner.total_units = owner.owned.iter().map(|rs| rs.len()).sum();
                    owner.last = None;
                    let owner_expire = owner.lease_expire_ms;
                    totals.applied(owner);
                    self.touch_session(&session_id, new_in_session.then_some(slot_id), now_ms, session_ttl_ms, owner_expire);
                }
                PmResponse::Attached {
                    attached_count: attached,
                    rejected: false,
                }
            }

            PmCommand::ReleaseOwner {
                owner_id,
                session_id,
            } => {
                let Some(&slot) = self.owner_name_to_id.get(&owner_id) else {
                    return PmResponse::Released(0);
                };
                if !self.owners[slot as usize].as_ref().is_some_and(|o| o.session_id == session_id) {
                    return PmResponse::Released(0);
                }
                PmResponse::Released(self.remove_owner(slot, totals))
            }

            PmCommand::RenewOwners { items, now_ms } => {
                // Only an owner that exists and still holds a live lease is
                // extended, by the TTL it was last granted, in request order.
                let mut renewed = Vec::with_capacity(items.len());
                for (owner_id, session_id, used_units) in items {
                    let Some(owner) = self.owner_mut(&owner_id) else {
                        renewed.push(false);
                        continue;
                    };
                    let Some(eff_used) = owner.valid_usage(&session_id, used_units) else {
                        renewed.push(false);
                        continue;
                    };
                    if !owner.lease_live_at(now_ms) {
                        renewed.push(false);
                        continue;
                    }
                    let ttl_ms = owner.ttl_ms;
                    owner.used_units = eff_used;
                    owner.renew(now_ms.saturating_add(ttl_ms), ttl_ms);
                    let expire_ms = owner.lease_expire_ms;
                    totals.applied(owner);
                    self.touch_session(&session_id, None, now_ms, 0, expire_ms);
                    renewed.push(true);
                }
                PmResponse::Renewed(renewed)
            }

            PmCommand::SealOwners { items, now_ms } => PmResponse::Renewed(
                items
                    .into_iter()
                    .map(|(owner_id, session_id, used_units)| {
                        let Some(&slot) = self.owner_name_to_id.get(&owner_id) else { return false; };
                        // Return `false` (per-item seal failure) if the mapped owner slot is vacant.
                        let Some(o) = self.owners.get(slot as usize).and_then(Option::as_ref) else { return false; };
                        let Some(eff_used) = o.valid_usage(&session_id, used_units) else { return false; };
                        if o.sealed {
                            return eff_used == o.used_units;
                        }
                        if !o.can_write(now_ms) {
                            return false;
                        }
                        self.seal_tail(slot as usize, eff_used, totals);
                        self.touch_session(&session_id, None, now_ms, 0, 0);
                        true
                    })
                    .collect(),
            ),

            PmCommand::RenewSessions { items, now_ms } => PmResponse::Renewed(
                items
                    .into_iter()
                    .map(|(session_id, ttl_ms)| {
                        let Some(s) = self.sessions.get_mut(&session_id) else { return false; };
                        if now_ms >= s.expire_ms {
                            return false;
                        }
                        s.renew(now_ms, ttl_ms);
                        true
                    })
                    .collect(),
            ),

            PmCommand::ReleaseSession { session_id } => {
                self.remove_session(&session_id, totals);
                PmResponse::Empty
            }

            PmCommand::ExpireLeases { term, now_ms, leader_uptime_ms, owner_ids, session_ids } => {
                if term == self.active_term {
                    for owner_id in owner_ids {
                        if let Some(&slot) = self.owner_name_to_id.get(&owner_id) {
                            // Ignore vacant slots (e.g. owner concurrently released before sweep apply).
                            if let Some(used) = self
                                .owners
                                .get(slot as usize)
                                .and_then(Option::as_ref)
                                .filter(|o| o.past_grace(now_ms, leader_uptime_ms))
                                .map(|o| o.used_units)
                            {
                                self.seal_tail(slot as usize, used, totals);
                            }
                        }
                    }
                    for session_id in session_ids {
                        if self.sessions.get(&session_id).is_some_and(|s| self.session_past_grace(s, now_ms, leader_uptime_ms)) {
                            self.remove_session(&session_id, totals);
                        }
                    }
                }
                PmResponse::Empty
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
                    for owner in self.owners.iter().flatten() {
                        if let Some(owned) = owner.owned.get(gidx) {
                            for page in owned.pages() {
                                candidate.subtract(page);
                            }
                        }
                    }
                    let grp = &mut self.groups[gidx];
                    // Between the scan and apply, part of a range may have been attached,
                    // released and reserved again. Only move what is still abandoned.
                    let valid = grp.abandoned_ranges.intersection(&candidate);
                    grp.abandoned_ranges.subtract(&valid);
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

/// Owner ranges interleave. Removing them one owner at a time repeatedly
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
    pub totals: OwnerTotals,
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
            totals: OwnerTotals::default(),
            state: RwLock::new(data),
            layout_tx,
        }
    }

    /// Snapshot of owners whose `lease_expire_ms <= now_ms` and past leader election grace period.
    pub fn expired_leases_past_grace(&self, now_ms: u64, leader_uptime_ms: u64) -> (Vec<String>, Vec<String>) {
        // Cannot panic: `state` RwLock critical sections only mutate in-memory state and never panic.
        let guard = self.state.read().unwrap();
        let owners = guard
            .owners
            .iter()
            .flatten()
            .filter(|s| s.past_grace(now_ms, leader_uptime_ms))
            .map(|s| s.name.clone())
            .collect();
        let sessions = guard.sessions.iter()
            .filter(|(_, s)| guard.session_past_grace(s, now_ms, leader_uptime_ms))
            .map(|(id, _)| id.clone())
            .collect();
        (owners, sessions)
    }

    /// Copy a consistent view, then release the read lock before the expensive
    /// set difference. ReclaimAbandoned checks current ownership again at apply.
    pub fn compute_reclaimable_abandoned(&self) -> Vec<(u32, Vec<(u64, u64)>)> {
        let mut pending = Vec::new();
        {
            // Cannot panic: `state` RwLock critical sections never panic, so the lock is never poisoned.
            let guard = self.state.read().unwrap();
            for (gid, grp) in guard.groups.iter().enumerate() {
                if grp.abandoned_ranges.is_empty() {
                    continue;
                }
                let mut owned = Vec::new();
                for owner in guard.owners.iter().flatten() {
                    if let Some(rs) = owner.owned.get(gid) {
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

    pub fn num_owners(&self) -> usize {
        // Cannot panic: `state` RwLock critical sections never panic, so the lock is never poisoned.
        self.state.read().unwrap().active_owners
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
                // Cannot panic: `state` RwLock critical sections never panic, so the lock is never poisoned.
                *shared.state.write().unwrap() = sm_data;
                println!(
                    "[pm_sm] restored snapshot id={} last_log={:?} owners={}",
                    snap.meta.snapshot_id,
                    snap.meta.last_log_id,
                    shared.num_owners()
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
                // Cannot panic: `state` RwLock critical sections never panic, so the lock is never poisoned.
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

        // Cannot panic: `current_snapshot` RwLock only reads/replaces `Option<StoredSnapshot>` and is never poisoned.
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
        // Cannot panic: `state` RwLock critical sections never panic, so the lock is never poisoned.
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
        // Cannot panic: `state` RwLock critical sections never panic, so the lock is never poisoned.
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

        // Cannot panic: `state` and `current_snapshot` RwLock critical sections never panic, so neither lock is poisoned.
        *self.shared.state.write().unwrap() = new_data;
        *self.current_snapshot.write().unwrap() = Some(stored);
        Ok(())
    }

    async fn get_current_snapshot(
        &mut self,
    ) -> Result<Option<Snapshot<TypeConfig>>, StorageError<u64>> {
        // Cannot panic: `current_snapshot` RwLock critical sections never panic, so the lock is never poisoned.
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
        let mut owner = OwnerState::new("owner".into(), 101, 100, 1);
        owner.owned_group_mut(0).insert_range(10, 15);
        let frozen = owner.clone();
        assert!(Arc::ptr_eq(&owner.owned[0], &frozen.owned[0]));
        owner.owned_group_mut(0).insert_range(15, 18);
        owner.owned_group_mut(2).insert_range(20, 30);
        assert_eq!(owner.owned[0].len(), 8);
        assert_eq!(frozen.owned.len(), 1);
        assert_eq!(frozen.owned[0].iter().collect::<Vec<_>>(), [(10, 15)]);

        let bytes = bincode::serialize(&frozen).unwrap();
        let restored: OwnerState = bincode::deserialize(&bytes).unwrap();
        assert!(restored.owned[0].iter().eq(frozen.owned[0].iter()));
    }

    #[test]
    fn commit_entry_roundtrip() {
        let item = CompactBatchItem {
            owner_idx: 0,
            group_id: 0,
            range_start: 2,
            range_end: 5,
            extra_ranges: vec![(9, 12)],
            gen_start: 11,
            ttl_ms: 5000,
            ext_count: 2,
            session_id: "session".into(),
            session_ttl_ms: 3000,
            used_units: 7,
            target_total: 17,
        };
        assert_eq!(item.count(), 2);
        let entry = CompactCommitEntry {
            items: BatchItems::Many(vec![item.clone()]),
        };
        let cmd = PmCommand::CommitAllocs {
            owner_table: Arc::new(vec!["x".into()]),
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
        held: Option<&OwnerState>,
        count: u64,
        target: u64,
        now_ms: u64,
    ) -> Result<Option<Vec<LastAlloc>>, OwnerMismatch> {
        classify_grows(now_ms, std::iter::once(("s", held, count, target, "s", 0)))
    }

    #[test]
    fn target_total_tells_a_retry_from_the_next_grow() {
        // An owner nobody holds starts from zero.
        assert_eq!(classified(None, 4, 4, 0), Ok(None));
        assert_eq!(
            classified(None, 4, 9, 0),
            Err(OwnerMismatch {
                owner: "s".into(),
                server_total: 0,
                target_total: 9,
            })
        );

        let first = LastAlloc::from_ranges(0, &[(0, 4)], 1000, 4);
        let mut held = OwnerState {
            total: 4,
            last: Some(first.clone()),
            ..Default::default()
        };
        // The same target is the grow already applied; the next one extends it.
        assert_eq!(
            classified(Some(&held), 4, 4, 0),
            Ok(Some(vec![first.clone()]))
        );
        assert_eq!(classified(Some(&held), 3, 7, 0), Ok(None));
        // Older, skipped and oversized targets are refused.
        for target in [3, 5, 20] {
            assert!(classified(Some(&held), 4, target, 0).is_err());
        }
        // A zero grow only renews the lease and leaves the replayable grow alone.
        assert_eq!(classified(Some(&held), 0, 4, 0), Ok(None));
        // After an attach the total is known but no grow can be replayed.
        held.last = None;
        assert!(classified(Some(&held), 4, 4, 0).is_err());

        // A lease that has run out holds nothing: its grow can neither be replayed
        // nor extended, so an expired owner is never revived by a request.
        held.last = Some(first.clone());
        held.lease_expire_ms = 100;
        assert_eq!(
            classified(Some(&held), 4, 4, 99),
            Ok(Some(vec![first.clone()]))
        );
        assert!(classified(Some(&held), 4, 4, 100).is_err());
        assert!(classified(Some(&held), 3, 7, 100).is_err());
    }

    #[test]
    fn a_request_is_replayed_or_refused_as_a_whole() {
        let a = OwnerState {
            name: "a".into(),
            total: 2,
            last: Some(LastAlloc::from_ranges(0, &[(0, 2)], 1, 2)),
            ..Default::default()
        };
        let b = OwnerState {
            name: "b".into(),
            total: 1,
            last: Some(LastAlloc::from_ranges(1, &[(0, 1)], 2, 1)),
            ..Default::default()
        };
        let replay = vec![a.last.clone().unwrap(), b.last.clone().unwrap()];
        let both = [("a", Some(&a), 2, 2, "s", 0), ("b", Some(&b), 1, 1, "s", 0)];
        assert_eq!(classify_grows(0, both.into_iter()), Ok(Some(replay)));
        let next = [("a", Some(&a), 3, 5, "s", 0), ("b", Some(&b), 1, 2, "s", 0)];
        assert_eq!(classify_grows(0, next.into_iter()), Ok(None));
        // Half applied requests change nothing.
        let replayed_then_new = [("a", Some(&a), 2, 2, "s", 0), ("b", Some(&b), 1, 2, "s", 0)];
        assert!(classify_grows(0, replayed_then_new.into_iter()).is_err());
        let new_then_replayed = [("a", Some(&a), 3, 5, "s", 0), ("b", Some(&b), 1, 1, "s", 0)];
        assert!(classify_grows(0, new_then_replayed.into_iter()).is_err());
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
        let totals = OwnerTotals::default();
        let claim = |count, target| totals.claim("s", count, target, 1, "session", 0);
        // An owner this node has not seen can only be grown from zero.
        assert_eq!(claim_kind(claim(3, 8)), "check state");
        let mut first = Claims::default();
        if let Claim::Granted(grant) = claim(3, 3) {
            first.push(grant);
        }
        // A retransmission is in flight; the next grow may extend it.
        assert_eq!(claim_kind(claim(3, 3)), "in flight");
        let mut second = Claims::default();
        if let Claim::Granted(grant) = claim(2, 5) {
            second.push(grant);
        }
        assert_eq!(claim_kind(claim(2, 9)), "check state");

        // Raft applies the first grow; the leader then answers its request.
        totals.applied(&OwnerState { name: "s".into(), session_id: "session".into(), total: 3, lease_expire_ms: 2, ..Default::default() });
        drop(first);
        assert_eq!(claim_kind(claim(3, 3)), "check state");
        // The second never committed. Once it is given up, only what Raft holds may be extended.
        drop(second);
        assert_eq!(claim_kind(totals.claim("s", 2, 5, 2, "session", 0)), "check state");
        assert_eq!(claim_kind(claim(2, 5)), "granted");

        totals.forget("s");
        assert_eq!(claim_kind(claim(2, 5)), "check state");
        assert_eq!(claim_kind(claim(1, 1)), "granted");
    }

    #[test]
    fn sm_reserve_grow_replay_release_recycle() {
        let shared = SmSharedView::new_for_shard(0, 1, 2);
        let totals = &shared.totals;
        let mut data = PmStateData::new_for_shard(0, 1, 2);
        data.units_per_extent = 1;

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
        // A grow carries the owner total it ends at.
        let grow = |data: &mut PmStateData, count: u64, target: u64, now_ms: u64| {
            let entry = CompactCommitEntry {
                items: BatchItems::One(CompactBatchItem {
                    owner_idx: 0,
                    group_id: 0,
                    range_start: target - count,
                    range_end: target,
                    extra_ranges: Vec::new(),
                    gen_start: 1000 + target - count,
                    ttl_ms: 5000,
                    ext_count: count as u32,
                    session_id: "session".into(),
                    session_ttl_ms: 0,
                    used_units: 0,
                    target_total: target,
                }),
            };
            match data.apply_command(
                PmCommand::CommitAllocs {
                    owner_table: Arc::new(vec!["owner-1".into()]),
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

        // 2. Grow owner-1 to 4. The exact short TTL is kept (1000 + 5000, not the 600s default).
        assert_eq!(grow(&mut data, 4, 4, 1000), Ok(None));
        let owner = data.owner("owner-1").unwrap();
        assert_eq!(
            (owner.total, owner.lease_expire_ms, owner.ttl_ms),
            (4, 6000, 5000)
        );
        assert_eq!(claim_kind(totals.claim("owner-1", 1, 1, 1000, "session", 0)), "check state");

        // 3. The same grow is retried: the original extents come back and nothing is taken twice.
        let first = LastAlloc::from_ranges(0, &[(0, 4)], 1000, 4);
        assert_eq!(
            grow(&mut data, 4, 4, 1100),
            Ok(Some(AllocReplay::One(first.clone())))
        );
        let owner = data.owner("owner-1").unwrap();
        assert_eq!(
            (owner.total, owner.owned[0].len(), owner.lease_expire_ms),
            (4, 4, 6000)
        );
        // 3b. The same target with another count is not the request that was applied.
        assert_eq!(
            grow(&mut data, 2, 4, 1150),
            Err(OwnerMismatch {
                owner: "owner-1".into(),
                server_total: 4,
                target_total: 4,
            })
        );
        assert_eq!(data.owner("owner-1").unwrap().lease_expire_ms, 6000);

        // 4. The next grow extends the total; the one before can no longer be replayed.
        assert_eq!(grow(&mut data, 3, 7, 1200), Ok(None));
        assert_eq!(
            grow(&mut data, 4, 4, 1300),
            Err(OwnerMismatch {
                owner: "owner-1".into(),
                server_total: 7,
                target_total: 4,
            })
        );

        // 5. Attaching keeps what the owner holds but starts a new sequence of grows.
        let extents = [0, 1]
            .map(|idx| CompactExtent {
                stripe_group_id: 0,
                unit_runs: vec![(idx, 1)],
                generation: 1000 + idx,
                rolling_hash: 0,
            })
            .to_vec();
        let attached = data.apply_command(
            PmCommand::AttachOwner {
                owner_id: "owner-1".into(),
                session_id: "session".into(),
                session_ttl_ms: 0,
                used_units: 0,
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
        let owner = data.owner("owner-1").unwrap();
        assert_eq!((owner.total, owner.owned[0].len()), (7, 7));
        assert!(owner.last.is_none());
        assert!(grow(&mut data, 3, 7, 1500).is_err());
        assert_eq!(grow(&mut data, 3, 10, 1500), Ok(None));

        // 6. Term 2 starts: reserve starts at 10.
        let chunks = reserve(&mut data, 2, 10);
        assert_eq!((chunks[0].hi_start, chunks[0].hi_end), (10, 20));

        // 7. Release owner-1 -> [0, 10) returns to free_list and the owner is forgotten.
        let released = data.apply_command(
            PmCommand::ReleaseOwner {
                owner_id: "owner-1".into(),
                session_id: "session".into(),
            },
            totals,
            None,
        );
        let PmResponse::Released(10) = released else {
            panic!("expected Released(10), got {released:?}")
        };
        assert!(data.groups[0].abandoned_ranges.is_empty());
        assert!(matches!(totals.claim("owner-1", 1, 1, 2000, "session", 0), Claim::Granted(_)));

        // 8. The next reserve pops [0, 6) from free_list.
        let chunks = reserve(&mut data, 2, 6);
        assert_eq!(chunks[0].free_ranges, vec![(0, 6)]);
        assert_eq!((chunks[0].hi_start, chunks[0].hi_end), (20, 20));
    }

    /// Owners P0/P1 (production) and D0/D1 (draining) share one shard. Renewing,
    /// replaying, releasing and attaching must each touch only the owner named.
    #[test]
    fn owners_renew_replay_release_and_attach_in_isolation() {
        let totals = OwnerTotals::default();
        let mut data = PmStateData::new_for_shard(0, 1, 1);
        data.units_per_extent = 1;

        let grow = |data: &mut PmStateData,
                    owner: &str,
                    start: u64,
                    end: u64,
                    target: u64,
                    now_ms: u64| {
            let entry = CompactCommitEntry {
                items: BatchItems::One(CompactBatchItem {
                    owner_idx: 0,
                    group_id: 0,
                    range_start: start,
                    range_end: end,
                    extra_ranges: Vec::new(),
                    gen_start: 1000 + start,
                    ttl_ms: 5_000,
                    ext_count: (end - start) as u32,
                    session_id: "session".into(),
                    session_ttl_ms: 0,
                    used_units: 0,
                    target_total: target,
                }),
            };
            match data.apply_command(
                PmCommand::CommitAllocs {
                    owner_table: Arc::new(vec![owner.to_owned()]),
                    entries: Arc::new(vec![entry]),
                    now_ms,
                },
                &totals,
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
        let renew = |data: &mut PmStateData, owner_ids: &[&str], now_ms: u64| {
            match data.apply_command(
                PmCommand::RenewOwners {
                    items: owner_ids.iter().map(|id| ((*id).to_owned(), "session".into(), 0)).collect(),
                    now_ms,
                },
                &totals,
                None,
            ) {
                PmResponse::Renewed(flags) => flags,
                other => panic!("expected Renewed, got {other:?}"),
            }
        };
        let attach = |data: &mut PmStateData, owner: &str, stripes: &[u64], now_ms: u64| {
            let extents = stripes
                .iter()
                .map(|&idx| CompactExtent {
                    stripe_group_id: 0,
                    unit_runs: vec![(idx, 1)],
                    generation: 1000 + idx,
                    rolling_hash: 0,
                })
                .collect();
            match data.apply_command(
                PmCommand::AttachOwner {
                    owner_id: owner.to_owned(),
                    session_id: "session".into(),
                    session_ttl_ms: 0,
                    used_units: 0,
                    ttl_ms: 5_000,
                    now_ms,
                    extents,
                },
                &totals,
                None,
            ) {
                PmResponse::Attached {
                    attached_count,
                    rejected,
                } => (attached_count, rejected),
                other => panic!("expected Attached, got {other:?}"),
            }
        };
        // `(total, lease_expire_ms, ttl_ms, stripes held on group 0)`.
        let state = |data: &PmStateData, owner: &str| {
            let held = data.owner(owner).expect("owner must exist");
            (
                held.total,
                held.lease_expire_ms,
                held.ttl_ms,
                held.owned[0].len(),
            )
        };

        // Term 1 reserves [0, 64) for the local pool.
        let PmResponse::Reserved(chunks) = data.apply_command(
            PmCommand::ReserveRanges {
                term: 1,
                requests: vec![(0, 64)],
            },
            &totals,
            None,
        ) else {
            panic!("expected Reserved")
        };
        assert_eq!((chunks[0].hi_start, chunks[0].hi_end), (0, 64));

        // Each owner grows its own stripes; no grow reaches another owner.
        for (owner, start, end) in [("P0", 0, 4), ("P1", 4, 8), ("D0", 8, 12), ("D1", 12, 16)] {
            assert_eq!(grow(&mut data, owner, start, end, 4, 1_000), Ok(None));
            assert_eq!(state(&data, owner), (4, 6_000, 5_000, 4));
        }

        // A batch renews only the owners it names, in request order, by their own TTL.
        assert_eq!(
            renew(&mut data, &["D1", "P0", "nobody"], 2_000),
            [true, true, false]
        );
        assert_eq!(state(&data, "D1"), (4, 7_000, 5_000, 4));
        assert_eq!(state(&data, "P0"), (4, 7_000, 5_000, 4));
        assert_eq!(state(&data, "P1"), (4, 6_000, 5_000, 4));
        assert_eq!(state(&data, "D0"), (4, 6_000, 5_000, 4));

        // At 6_000 the leases of D0 and P1 have run out, those of D1 and P0 have not.
        assert_eq!(
            renew(&mut data, &["D0", "D1", "P1", "P0"], 6_000),
            [false, true, false, true]
        );
        assert_eq!(state(&data, "D0"), (4, 6_000, 5_000, 4));
        assert_eq!(state(&data, "P1"), (4, 6_000, 5_000, 4));
        assert_eq!(state(&data, "D1"), (4, 11_000, 5_000, 4));
        assert_eq!(state(&data, "P0"), (4, 11_000, 5_000, 4));

        // At the original expiry only the renewed Owner can draw a reservation.
        let mut claims = Claims::default();
        let Claim::Granted(renewed) = totals.claim("D1", 4, 8, 6_000, "session", 0) else {
            panic!("renewed owner cannot grow");
        };
        claims.push(renewed);
        assert!(matches!(totals.claim("D0", 4, 8, 6_000, "session", 0), Claim::CheckState));
        drop(claims);

        // An expired owner replays nothing, grows nothing, and keeps its TTL.
        assert!(grow(&mut data, "D0", 8, 12, 4, 6_000).is_err());
        assert!(grow(&mut data, "D0", 12, 16, 8, 6_000).is_err());
        assert_eq!(state(&data, "D0"), (4, 6_000, 5_000, 4));

        // A live owner still replays the extents of its grow; the others do not move.
        assert_eq!(
            grow(&mut data, "P0", 0, 4, 4, 6_500),
            Ok(Some(AllocReplay::One(LastAlloc::from_ranges(
                0,
                &[(0, 4)],
                1000,
                4
            ))))
        );
        assert_eq!(state(&data, "P0"), (4, 11_000, 5_000, 4));
        assert_eq!(state(&data, "P1"), (4, 6_000, 5_000, 4));
        assert_eq!(state(&data, "D0"), (4, 6_000, 5_000, 4));
        assert_eq!(state(&data, "D1"), (4, 11_000, 5_000, 4));

        // D1 cannot take a stripe P1 still holds, and the refusal changes nothing.
        assert_eq!(attach(&mut data, "D1", &[4], 7_000), (0, true));
        assert_eq!(state(&data, "P1"), (4, 6_000, 5_000, 4));
        assert_eq!(state(&data, "D1"), (4, 11_000, 5_000, 4));
        // Nor a stripe the live term has reserved for the local pool.
        assert_eq!(attach(&mut data, "D1", &[20], 7_000), (0, true));
        assert_eq!(state(&data, "D1"), (4, 11_000, 5_000, 4));
        // What D1 already holds stays with it.
        assert_eq!(attach(&mut data, "D1", &[12], 7_000), (1, false));
        assert_eq!(state(&data, "D1"), (4, 12_000, 5_000, 4));

        // Releasing P0 frees only its stripes, which leave the live reservation.
        let PmResponse::Released(4) = data.apply_command(
            PmCommand::ReleaseOwner {
                owner_id: "P0".into(),
                session_id: "session".into(),
            },
            &totals,
            None,
        ) else {
            panic!("expected Released(4)")
        };
        assert!(data.owner("P0").is_none());
        assert_eq!(state(&data, "P1"), (4, 6_000, 5_000, 4));
        assert_eq!(state(&data, "D0"), (4, 6_000, 5_000, 4));
        assert_eq!(state(&data, "D1"), (4, 12_000, 5_000, 4));
        assert_eq!(data.groups[0].free_list.to_vec(), vec![(0, 4)]);
        assert!(!data.groups[0].current_term_reserved.contains(0));

        // Freed stripes are attachable again, and only D1 changes.
        assert_eq!(attach(&mut data, "D1", &[0], 7_000), (1, false));
        assert_eq!(state(&data, "D1"), (5, 12_000, 5_000, 5));
        assert_eq!(state(&data, "P1"), (4, 6_000, 5_000, 4));
        assert_eq!(data.groups[0].free_list.to_vec(), vec![(1, 4)]);
    }

    #[test]
    fn stale_reclaim_does_not_free_a_reservation_made_after_the_scan() {
        let totals = OwnerTotals::default();
        let mut data = PmStateData::new_for_shard(0, 1, 1);
        let mut apply = |cmd| data.apply_command(cmd, &totals, None);
        let reserve = |term, requests| PmCommand::ReserveRanges { term, requests };
        assert!(matches!(
            apply(reserve(1, vec![(0, 8)])),
            PmResponse::Reserved(_)
        ));
        assert!(matches!(
            apply(reserve(2, vec![])),
            PmResponse::Reserved(_)
        ));
        let sweep = PmCommand::ReclaimAbandoned {
            ranges: vec![(0, vec![(0, 8)])],
        };
        assert!(matches!(
            apply(PmCommand::AttachOwner {
                owner_id: "owner".into(),
                session_id: "session".into(),
                session_ttl_ms: 0,
                used_units: 0,
                ttl_ms: 5_000,
                now_ms: 1,
                extents: vec![CompactExtent {
                    stripe_group_id: 0,
                    unit_runs: vec![(0, 1)],
                    generation: 1000,
                    rolling_hash: 0,
                }],
            }),
            PmResponse::Attached {
                attached_count: 1,
                rejected: false
            }
        ));
        assert!(matches!(
            apply(PmCommand::ReleaseOwner {
                owner_id: "owner".into(),
                session_id: "session".into(),
            }),
            PmResponse::Released(1)
        ));
        let PmResponse::Reserved(before) = apply(reserve(2, vec![(0, 1)])) else {
            panic!("expected Reserved");
        };
        assert_eq!(before[0].free_ranges, [(0, 1)]);
        assert!(matches!(apply(sweep), PmResponse::Reclaimed(7)));
        let PmResponse::Reserved(after) = apply(reserve(2, vec![(0, 7)])) else {
            panic!("expected Reserved");
        };
        assert_eq!(after[0].free_ranges, [(1, 8)]);
    }

    #[test]
    fn seal_recycles_logical_tail_and_session_expiry_caps_failover_grace() {
        let totals = OwnerTotals::default();
        let mut data = PmStateData::new_for_shard(0, 1, 1);
        data.units_per_extent = 4;
        let apply = |data: &mut PmStateData, cmd| data.apply_command(cmd, &totals, None);
        apply(&mut data, PmCommand::ReserveRanges { term: 1, requests: vec![(0, 20)] });
        let grow = |owner_idx, range_start, range_end, extra_ranges, ext_count, target, used| CompactCommitEntry {
            items: BatchItems::One(CompactBatchItem {
                owner_idx, group_id: 0, range_start, range_end, extra_ranges,
                gen_start: 1000 + range_start, ttl_ms: 10, ext_count,
                session_id: "chat".into(), session_ttl_ms: 0, used_units: used, target_total: target,
            }),
        };
        let commit = PmCommand::CommitAllocs {
            owner_table: Arc::new(vec!["a".into(), "b".into()]),
            entries: Arc::new(vec![grow(0, 8, 11, vec![(0, 5)], 2, 2, 0), grow(1, 12, 16, vec![], 1, 1, 0)]),
            now_ms: 100,
        };
        assert!(matches!(apply(&mut data, commit), PmResponse::Committed { overrides } if overrides.is_empty()));

        // Advancing used_units to 4, then passing used_units = 0 on renew/grow keeps 4.
        assert!(matches!(apply(&mut data, PmCommand::RenewOwners { items: vec![("a".into(), "chat".into(), 4)], now_ms: 102 }), PmResponse::Renewed(f) if f == [true]));
        assert!(matches!(apply(&mut data, PmCommand::RenewOwners { items: vec![("a".into(), "chat".into(), 0)], now_ms: 103 }), PmResponse::Renewed(f) if f == [true]));
        assert!(matches!(totals.claim("a", 1, 3, 104, "chat", 0), Claim::Granted(_)));
        totals.applied(data.owner("a").unwrap());
        let grow_keep = PmCommand::CommitAllocs {
            owner_table: Arc::new(vec!["a".into()]),
            entries: Arc::new(vec![grow(0, 16, 20, vec![], 1, 3, 0)]),
            now_ms: 104,
        };
        assert!(matches!(apply(&mut data, grow_keep), PmResponse::Committed { overrides } if overrides.is_empty()));
        assert_eq!(data.owner("a").unwrap().used_units, 4);
        for (session, used) in [("wrong", 4), ("chat", 3), ("chat", 13)] {
            assert!(classify_grows(105, [("a", data.owner("a"), 1, 4, session, used)].into_iter()).is_err());
        }

        // Sealing "a" at 5 retains logical prefix [8..11) + [0..2) and recycles [2..5) + [16..20).
        for (used, expected) in [(5, true), (5, true), (0, true), (6, false)] {
            let cmd = PmCommand::SealOwners { items: vec![("a".into(), "chat".into(), used)], now_ms: 105 };
            assert!(matches!(apply(&mut data, cmd), PmResponse::Renewed(f) if f == [expected]));
        }
        assert!(data.owner("a").unwrap().owned[0].iter().eq([(0, 2), (8, 11)]));
        assert_eq!(data.groups[0].free_list.to_vec(), [(2, 5), (16, 20)]);

        // Failover to term 2: write-lease expiry seals "b", and 1-hour session caps failover grace at 30s.
        apply(&mut data, PmCommand::ReserveRanges { term: 2, requests: vec![] });
        let expire = |now_ms, leader_uptime_ms| PmCommand::ExpireLeases {
            term: 2, now_ms, leader_uptime_ms, owner_ids: vec!["b".into()], session_ids: vec!["chat".into()],
        };
        apply(&mut data, expire(111, 9));
        assert!(!data.owner("b").unwrap().sealed);
        apply(&mut data, expire(111, 10));
        assert!(data.owner("b").unwrap().sealed);
        let expired_at = 105 + DEFAULT_SESSION_TTL_MS;
        apply(&mut data, expire(expired_at, SESSION_FAILOVER_GRACE_MS - 1));
        assert!(data.sessions.contains_key("chat"));
        apply(&mut data, expire(expired_at, SESSION_FAILOVER_GRACE_MS));
        assert!(!data.sessions.contains_key("chat") && data.owner("a").is_none() && data.owner("b").is_none());
        assert_eq!(data.groups[0].free_list.to_vec(), [(0, 5), (8, 11), (12, 20)]);
    }
}

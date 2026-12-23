use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Cursor, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use dashmap::DashMap;
use openraft::{
    storage::{RaftSnapshotBuilder, RaftStateMachine},
    AnyError, Entry, EntryPayload, LogId, OptionalSend, Snapshot, SnapshotMeta, StorageError,
    StorageIOError, StoredMembership,
};
use rustc_hash::{FxBuildHasher, FxHashMap};
use serde::{Deserialize, Serialize};
use tokio::sync::broadcast;

use crate::alloc::{OwnedRanges, RangeSet, ReservedGroupChunk};
use crate::raft::{PmNode, TypeConfig};
#[cfg(test)]
use pm_proto::transport::fnv1a_64;

/// Shard-wide bounded dedup ring capacity (`32,768` per shard = `524,288` across 16 shards).
/// Keeps dedup memory strictly bounded regardless of connected client count.
pub const MAX_DEDUP_ENTRIES_PER_SHARD: usize = 32_768;
pub const DEFAULT_GROUP_CAPACITY: u64 = 1u64 << 48;

pub type FastDedupMap = DashMap<(u64, u64), DedupEntry, FxBuildHasher>;

/// Compact wire-independent extent representation (used by `AttachSession`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactExtent {
    pub stripe_group_id: u32,
    pub base_stripe_idx: u64,
    pub valid_subblocks: u32,
    pub generation: u64,
    pub rolling_hash: u64,
}

/// String-free per-item allocation descriptor stored in dedup windows and returned on dedup hits.
/// Primary contiguous range `(range_start, range_end)` is stored inline so 99.99% of allocations
/// perform ZERO heap allocations (`extra_ranges` stays empty).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactDedupItem {
    pub group_id: u32,
    pub range_start: u64,
    pub range_end: u64,
    pub extra_ranges: Vec<(u64, u64)>,
    pub gen_start: u64,
}

impl CompactDedupItem {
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

    #[inline]
    pub fn total_extents(&self) -> u64 {
        let primary = self.range_end.saturating_sub(self.range_start);
        let extra: u64 = self.extra_ranges.iter().map(|(s, e)| e.saturating_sub(*s)).sum();
        primary + extra
    }
}

/// Inline single-item fast path for dedup cache (avoids `Vec` heap alloc for 1-item RPCs).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DedupEntry {
    One(CompactDedupItem),
    // Shared by the dedup ring, the lookup cache and any in-progress snapshot.
    Many(Arc<Vec<CompactDedupItem>>),
}

impl DedupEntry {
    #[inline]
    pub fn as_slice(&self) -> &[CompactDedupItem] {
        match self {
            DedupEntry::One(item) => std::slice::from_ref(item),
            DedupEntry::Many(v) => v.as_slice(),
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
}

impl CompactBatchItem {
    #[inline]
    pub fn to_dedup_item(&self) -> CompactDedupItem {
        CompactDedupItem {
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

    #[inline]
    pub fn to_dedup_entry(&self) -> DedupEntry {
        match self {
            BatchItems::One(item) => DedupEntry::One(item.to_dedup_item()),
            BatchItems::Many(v) => {
                DedupEntry::Many(Arc::new(v.iter().map(|it| it.to_dedup_item()).collect()))
            }
        }
    }
}

/// Single client batch-allocation entry stored inside `PmCommand::CommitAllocs`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactCommitEntry {
    pub client_hash: u64,
    pub req_id: u64,
    pub items: BatchItems,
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
    /// Returns only entries that hit the dedup window `(entry_idx, cached_result)` — empty in the
    /// common non-retry path so zero response cloning occurs during `apply()`.
    Committed {
        dedup_overrides: Vec<(u32, DedupEntry)>,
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
}

impl SessionState {
    fn new(name: String, expire_ms: u64, ttl_ms: u64, num_groups: usize) -> Self {
        Self {
            name,
            lease_expire_ms: expire_ms,
            ttl_ms,
            owned: vec![Arc::new(OwnedRanges::default()); num_groups],
        }
    }

    #[inline]
    fn owned_group_mut(&mut self, gidx: usize) -> &mut OwnedRanges {
        if gidx >= self.owned.len() {
            self.owned.resize_with(gidx + 1, Arc::default);
        }
        Arc::make_mut(&mut self.owned[gidx])
    }
}

// A snapshot only has to pin the pages. Appending to the live ring copies
// the page being overwritten, not all 32K entries under the state read lock.
type DedupKey = (u64, u64);
const DEDUP_PAGE: usize = 128;
type DedupPage = Vec<(DedupKey, DedupEntry)>;

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct DedupRing {
    pages: Vec<Arc<DedupPage>>,
    head: usize,
    len: usize,
    // A read-only snapshot never needs the lookup index.
    #[serde(skip)]
    index: std::sync::OnceLock<FxHashMap<DedupKey, usize>>,
}

impl Clone for DedupRing {
    fn clone(&self) -> Self {
        Self {
            pages: self.pages.clone(),
            head: self.head,
            len: self.len,
            index: Default::default(),
        }
    }
}

impl DedupRing {
    fn with_capacity(cap: usize) -> Self {
        Self {
            pages: Vec::with_capacity(cap.div_ceil(DEDUP_PAGE)),
            index: FxHashMap::with_capacity_and_hasher(cap, FxBuildHasher).into(),
            ..Default::default()
        }
    }

    #[inline]
    fn slot(&self, i: usize) -> &(DedupKey, DedupEntry) {
        &self.pages[i / DEDUP_PAGE][i % DEDUP_PAGE]
    }

    fn iter(&self) -> impl ExactSizeIterator<Item = &(DedupKey, DedupEntry)> {
        (0..self.len).map(|n| self.slot((self.head + n) % MAX_DEDUP_ENTRIES_PER_SHARD))
    }

    #[inline]
    fn positions(&self) -> &FxHashMap<DedupKey, usize> {
        self.index
            .get_or_init(|| (0..self.len).map(|i| (self.slot(i).0, i)).collect())
    }

    #[inline]
    fn get(&self, key: &DedupKey) -> Option<&DedupEntry> {
        self.positions().get(key).map(|&i| &self.slot(i).1)
    }

    #[inline]
    fn insert(&mut self, key: DedupKey, entry: DedupEntry) -> Option<DedupKey> {
        let i = (self.head + self.len) % MAX_DEDUP_ENTRIES_PER_SHARD;
        self.positions();
        let index = self.index.get_mut().unwrap();
        match index.entry(key) {
            std::collections::hash_map::Entry::Occupied(_) => return None,
            std::collections::hash_map::Entry::Vacant(v) => v.insert(i),
        };
        if i / DEDUP_PAGE == self.pages.len() {
            self.pages.push(Arc::new(Vec::with_capacity(DEDUP_PAGE)));
        }
        let page = Arc::make_mut(&mut self.pages[i / DEDUP_PAGE]);
        if self.len < MAX_DEDUP_ENTRIES_PER_SHARD {
            page.push((key, entry));
            self.len += 1;
            return None;
        }
        let slot = &mut page[i % DEDUP_PAGE];
        let old = slot.0;
        *slot = (key, entry);
        self.head = (self.head + 1) % MAX_DEDUP_ENTRIES_PER_SHARD;
        index.remove(&old);
        Some(old)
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
    pub dedup: DedupRing,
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
            dedup: DedupRing::with_capacity(1024),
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

    pub fn apply_command(
        &mut self,
        cmd: PmCommand,
        dedup_cache: &FastDedupMap,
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
                // Step 1: Intern all unique session names ONCE per batch instead of per entry!
                // Use 0 for initial expire/ttl so Step 2 sets the exact per-item TTL (including
                // short TTLs < 600s) rather than clamping to the 600s default.
                let mut sid_map = Vec::with_capacity(session_table.len());
                for name in session_table.iter() {
                    let id = self.get_or_intern_session(name, 0, 0);
                    sid_map.push(id);
                }

                let mut dedup_overrides = Vec::new();
                let n_groups = self.groups.len();

                // Step 2: Zero-String, O(1) array-indexed application loop.
                for (idx, entry) in entries.iter().enumerate() {
                    let ch = entry.client_hash;
                    let req_id = entry.req_id;

                    if req_id != 0 {
                        if let Some(cached) = self.dedup.get(&(ch, req_id)) {
                            dedup_overrides.push((idx as u32, cached.clone()));
                            continue;
                        }
                    }

                    for item in entry.items.as_slice() {
                        let ttl_ms = if item.ttl_ms == 0 { 600_000 } else { item.ttl_ms };
                        let expire = now_ms.saturating_add(ttl_ms);
                        let slot = sid_map[item.session_idx as usize] as usize;
                        let gidx = item.group_id as usize;

                        if let Some(sess) = self.sessions[slot].as_mut() {
                            if expire > sess.lease_expire_ms {
                                sess.lease_expire_ms = expire;
                            }
                            sess.ttl_ms = ttl_ms;
                            let owned_rs = sess.owned_group_mut(gidx);
                            if item.range_start < item.range_end {
                                owned_rs.insert_range(item.range_start, item.range_end);
                            }
                            for &(s, e) in &item.extra_ranges {
                                owned_rs.insert_range(s, e);
                            }
                        }

                        if gidx < n_groups {
                            let grp = &mut self.groups[gidx];
                            if !grp.free_list.is_empty() {
                                if item.range_start < item.range_end {
                                    grp.free_list.remove_range(item.range_start, item.range_end);
                                }
                                for &(s, e) in &item.extra_ranges {
                                    grp.free_list.remove_range(s, e);
                                }
                            }
                            if !grp.abandoned_ranges.is_empty() {
                                if item.range_start < item.range_end {
                                    grp.abandoned_ranges
                                        .remove_range(item.range_start, item.range_end);
                                }
                                for &(s, e) in &item.extra_ranges {
                                    grp.abandoned_ranges.remove_range(s, e);
                                }
                            }
                        }
                    }

                    if req_id != 0 {
                        let key = (ch, req_id);
                        let dedup_val = entry.items.to_dedup_entry();
                        let evicted = self.dedup.insert(key, dedup_val.clone());
                        dedup_cache.insert(key, dedup_val);
                        if let Some(old_key) = evicted {
                            dedup_cache.remove(&old_key);
                        }
                    }
                }

                PmResponse::Committed { dedup_overrides }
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
    pub dedup_cache: FastDedupMap,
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
            dedup_cache: DashMap::with_capacity_and_hasher(1024, FxBuildHasher),
            state: RwLock::new(data),
            layout_tx,
        }
    }

    #[inline]
    pub fn lookup_dedup(&self, client_hash: u64, req_id: u64) -> Option<DedupEntry> {
        if req_id == 0 {
            return None;
        }
        self.dedup_cache
            .get(&(client_hash, req_id))
            .map(|r| r.value().clone())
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

    pub fn rebuild_dedup_cache(&self, data: &PmStateData) {
        // Rebuild the transient index before the first live apply.
        data.dedup.positions();
        self.dedup_cache.clear();
        for (key, entry) in data.dedup.iter() {
            self.dedup_cache.insert(*key, entry.clone());
        }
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
                shared.rebuild_dedup_cache(&sm_data);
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
                EntryPayload::Normal(cmd) => guard.apply_command(
                    cmd,
                    &self.shared.dedup_cache,
                    Some(&self.shared.layout_tx),
                ),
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

        self.shared.rebuild_dedup_cache(&new_data);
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
    fn shared_commit_and_dedup_roundtrip() {
        let item = CompactBatchItem {
            session_idx: 0,
            group_id: 0,
            range_start: 2,
            range_end: 5,
            extra_ranges: vec![(9, 12)],
            gen_start: 11,
            ttl_ms: 5000,
        };
        let entry = CompactCommitEntry {
            client_hash: 10,
            req_id: 7,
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
        let bytes = bincode::serialize(&entry.items.to_dedup_entry()).unwrap();
        let decoded: DedupEntry = bincode::deserialize(&bytes).unwrap();
        assert_eq!(decoded, entry.items.to_dedup_entry());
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

    #[test]
    fn dedup_snapshot_fifo_wrap_and_restore() {
        let mut ring = DedupRing::with_capacity(1);
        let value = |i| DedupEntry::One(CompactDedupItem::from_ranges(0, &[(i, i + 1)], i));
        let cap = MAX_DEDUP_ENTRIES_PER_SHARD as u64;
        for i in 0..cap {
            assert_eq!(ring.insert((7, i), value(i)), None);
        }
        let frozen = ring.clone();
        assert!(Arc::ptr_eq(&ring.pages[0], &frozen.pages[0]));
        for i in cap..cap + 257 {
            assert_eq!(ring.insert((7, i), value(i)), Some((7, i - cap)));
        }
        assert_eq!(frozen.get(&(7, 0)), Some(&value(0)));
        assert_eq!(ring.get(&(7, 0)), None);
        assert!(Arc::ptr_eq(&ring.pages[3], &frozen.pages[3]));
        assert!(!Arc::ptr_eq(&ring.pages[0], &frozen.pages[0]));
        assert_eq!(ring.insert((7, 257), value(0)), None);
        let bytes = bincode::serialize(&ring).unwrap();
        let mut restored: DedupRing = bincode::deserialize(&bytes).unwrap();
        assert_eq!(restored.iter().next().unwrap().0, (7, 257));
        assert_eq!(restored.get(&(7, 257)), Some(&value(257)));
        assert!(restored.iter().eq(ring.iter()));
        assert_eq!(restored.insert((7, 0), value(0)), Some((7, 257)));
        let mut copy = ring.clone();
        assert_eq!(copy.insert((7, 0), value(0)), Some((7, 257)));
        assert_eq!(ring.get(&(7, 257)), Some(&value(257)));
    }

    #[test]
    fn sm_reserve_commit_dedup_release_recycle() {
        let shared = SmSharedView::new_for_shard(0, 1, 2);
        let mut data = PmStateData::new_for_shard(0, 1, 2);

        // 1. Reserve 10 stripes on group 0 for term 1.
        let r = data.apply_command(
            PmCommand::ReserveRanges {
                term: 1,
                requests: vec![(0, 10)],
            },
            &shared.dedup_cache,
            None,
        );
        let PmResponse::Reserved(chunks) = r else {
            panic!("expected Reserved");
        };
        assert_eq!(chunks[0].hi_start, 0);
        assert_eq!(chunks[0].hi_end, 10);

        // 2. Commit 4 stripes to session-1 with req_id=42 using batch interning.
        let ch = fnv1a_64("c1");
        let entry = CompactCommitEntry {
            client_hash: ch,
            req_id: 42,
            items: BatchItems::One(CompactBatchItem {
                session_idx: 0,
                group_id: 0,
                range_start: 0,
                range_end: 4,
                extra_ranges: Vec::new(),
                gen_start: 1000,
                ttl_ms: 5000,
            }),
        };
        let r = data.apply_command(
            PmCommand::CommitAllocs {
                session_table: Arc::new(vec!["sess-1".into()]),
                entries: Arc::new(vec![entry.clone()]),
                now_ms: 1000,
            },
            &shared.dedup_cache,
            None,
        );
        let PmResponse::Committed { dedup_overrides } = r else {
            panic!("expected Committed");
        };
        assert!(dedup_overrides.is_empty());
        // Verify exact short TTL was preserved (1000 + 5000 = 6000, not clamped to 600s default).
        let sid = data.session_name_to_id["sess-1"] as usize;
        let sess = data.sessions[sid].as_ref().unwrap();
        assert_eq!(sess.lease_expire_ms, 6000);
        assert_eq!(sess.ttl_ms, 5000);

        // 3. Retry same (c1, 42) -> deduplicated!
        let r2 = data.apply_command(
            PmCommand::CommitAllocs {
                session_table: Arc::new(vec!["sess-1".into()]),
                entries: Arc::new(vec![entry]),
                now_ms: 1100,
            },
            &shared.dedup_cache,
            None,
        );
        let PmResponse::Committed { dedup_overrides } = r2 else {
            panic!("expected Committed");
        };
        assert_eq!(dedup_overrides.len(), 1);
        assert_eq!(dedup_overrides[0].0, 0);
        assert_eq!(dedup_overrides[0].1.as_slice()[0].range_start, 0);
        assert_eq!(dedup_overrides[0].1.as_slice()[0].range_end, 4);

        // 4. Term 2 starts: reserve starts at 10.
        let r3 = data.apply_command(
            PmCommand::ReserveRanges {
                term: 2,
                requests: vec![(0, 10)],
            },
            &shared.dedup_cache,
            None,
        );
        let PmResponse::Reserved(c2) = r3 else {
            panic!("expected Reserved");
        };
        assert_eq!(c2[0].hi_start, 10);
        assert_eq!(c2[0].hi_end, 20);

        // 5. Release session-1 -> [0, 4) returns to free_list.
        let rel = data.apply_command(
            PmCommand::ReleaseSession {
                session_id: "sess-1".into(),
                now_ms: 2000,
                force: true,
            },
            &shared.dedup_cache,
            None,
        );
        let PmResponse::Released(n) = rel else {
            panic!("expected Released");
        };
        assert_eq!(n, 4);

        // 6. Next reserve of 6 stripes pops [0, 4) from free_list + [20, 22) from hi!
        let r4 = data.apply_command(
            PmCommand::ReserveRanges {
                term: 2,
                requests: vec![(0, 6)],
            },
            &shared.dedup_cache,
            None,
        );
        let PmResponse::Reserved(c3) = r4 else {
            panic!("expected Reserved");
        };
        assert_eq!(c3[0].free_ranges, vec![(0, 4)]);
        assert_eq!(c3[0].hi_start, 20);
        assert_eq!(c3[0].hi_end, 22);
    }
}

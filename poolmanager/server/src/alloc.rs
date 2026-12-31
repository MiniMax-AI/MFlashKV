use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use tokio::sync::Notify;

/// Compact sorted, interval-merged set of half-open stripe ranges `[start, end)` with `start < end`.
/// Backed by a contiguous `Vec<(u64, u64)>` (16B per disjoint interval instead of ~300B BTree nodes)
/// with an O(1) zero-search tail fast path for monotonic stripe allocations.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RangeSet {
    intervals: Vec<(u64, u64)>,
    total: u64,
}

impl RangeSet {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn len(&self) -> u64 {
        self.total
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.total == 0
    }

    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.intervals.iter().copied()
    }

    /// Insert `[start, end)` merging overlapping or adjacent intervals.
    /// Returns the number of newly added elements.
    #[inline]
    pub fn insert_range(&mut self, mut start: u64, mut end: u64) -> u64 {
        if start >= end {
            return 0;
        }
        // Fast path for monotonic/tail inserts (handles >99% of stripe allocations in O(1)).
        if let Some(&mut (last_s, ref mut last_e)) = self.intervals.last_mut() {
            if start > *last_e {
                let added = end - start;
                self.intervals.push((start, end));
                self.total += added;
                return added;
            } else if start >= last_s {
                if end > *last_e {
                    let added = end - *last_e;
                    *last_e = end;
                    self.total += added;
                    return added;
                }
                return 0;
            }
        } else {
            let added = end - start;
            self.intervals.push((start, end));
            self.total = added;
            return added;
        }

        // General path: find first interval with `e >= start`.
        let pos = self.intervals.partition_point(|&(_, e)| e < start);
        let mut end_pos = pos;
        let mut removed_len = 0u64;
        while end_pos < self.intervals.len() {
            let (ns, ne) = self.intervals[end_pos];
            if ns > end {
                break;
            }
            start = start.min(ns);
            end = end.max(ne);
            removed_len += ne - ns;
            end_pos += 1;
        }

        let added = (end - start) - removed_len;
        if pos == end_pos {
            self.intervals.insert(pos, (start, end));
        } else {
            self.intervals[pos] = (start, end);
            if end_pos > pos + 1 {
                self.intervals.drain((pos + 1)..end_pos);
            }
        }
        self.total += added;
        added
    }

    /// Remove `[start, end)` splitting intervals as necessary.
    /// Returns the number of elements actually removed.
    pub fn remove_range(&mut self, start: u64, end: u64) -> u64 {
        if start >= end || self.intervals.is_empty() {
            return 0;
        }
        let pos = self.intervals.partition_point(|&(_, e)| e <= start);
        if pos >= self.intervals.len() || self.intervals[pos].0 >= end {
            return 0;
        }

        let mut end_pos = pos;
        let mut removed = 0u64;
        let mut left_rem: Option<(u64, u64)> = None;
        let mut right_rem: Option<(u64, u64)> = None;

        while end_pos < self.intervals.len() {
            let (is, ie) = self.intervals[end_pos];
            if is >= end {
                break;
            }
            let ov_s = is.max(start);
            let ov_e = ie.min(end);
            removed += ov_e - ov_s;
            if is < start {
                left_rem = Some((is, start));
            }
            if ie > end {
                right_rem = Some((end, ie));
            }
            end_pos += 1;
        }

        let mut repl = [(0u64, 0u64); 2];
        let mut n_repl = 0usize;
        if let Some(l) = left_rem {
            repl[n_repl] = l;
            n_repl += 1;
        }
        if let Some(r) = right_rem {
            repl[n_repl] = r;
            n_repl += 1;
        }
        self.intervals.splice(pos..end_pos, repl[..n_repl].iter().copied());
        self.total -= removed;
        removed
    }

    /// Pop up to `count` elements from the lowest intervals.
    pub fn pop_count(&mut self, mut count: u64) -> Vec<(u64, u64)> {
        let mut out = Vec::new();
        let mut fully_consumed = 0usize;
        for (s, e) in &mut self.intervals {
            if count == 0 {
                break;
            }
            let avail = *e - *s;
            if avail <= count {
                out.push((*s, *e));
                self.total -= avail;
                count -= avail;
                fully_consumed += 1;
            } else {
                out.push((*s, *s + count));
                *s += count;
                self.total -= count;
                break;
            }
        }
        if fully_consumed > 0 {
            self.intervals.drain(0..fully_consumed);
        }
        out
    }

    pub fn merge_from(&mut self, other: &RangeSet) {
        for (s, e) in other.iter() {
            self.insert_range(s, e);
        }
    }

    pub fn subtract(&mut self, other: &RangeSet) {
        for (s, e) in other.iter() {
            self.remove_range(s, e);
        }
    }

    pub fn intersection(&self, other: &RangeSet) -> RangeSet {
        let mut result = RangeSet::new();
        let mut left = self.iter().peekable();
        let mut right = other.iter().peekable();
        while let (Some(&(l_start, l_end)), Some(&(r_start, r_end))) = (left.peek(), right.peek()) {
            result.insert_range(l_start.max(r_start), l_end.min(r_end));
            if l_end <= r_end {
                left.next();
            }
            if r_end <= l_end {
                right.next();
            }
        }
        result
    }

    pub fn to_vec(&self) -> Vec<(u64, u64)> {
        self.intervals.clone()
    }

    /// Whether `idx` lies inside one of the intervals.
    #[inline]
    pub fn contains(&self, idx: u64) -> bool {
        let pos = self.intervals.partition_point(|&(_, e)| e <= idx);
        pos < self.intervals.len() && self.intervals[pos].0 <= idx
    }
}

/// Owner ownership only grows until the whole owner is released.
/// Keep immutable prefixes shared when a snapshot and apply overlap. The
/// allocator's general-purpose RangeSet still owns free-list subtraction.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct OwnedRanges {
    pages: Vec<Arc<RangeSet>>,
}

impl OwnedRanges {
    const PAGE: usize = 512;

    pub fn iter(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.pages.iter().flat_map(|page| page.iter())
    }

    pub fn len(&self) -> u64 {
        self.pages.iter().map(|p| p.len()).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.pages.is_empty()
    }

    pub fn pages(&self) -> impl Iterator<Item = &RangeSet> {
        self.pages.iter().map(Arc::as_ref)
    }

    /// Whether `idx` is one of the stripes this owner holds.
    #[inline]
    pub fn contains(&self, idx: u64) -> bool {
        self.pages.iter().any(|page| page.contains(idx))
    }

    #[inline]
    pub fn insert_range(&mut self, start: u64, end: u64) {
        if start >= end {
            return;
        }
        if self.pages.is_empty() {
            self.pages.push(Arc::default());
        }
        let last = self.pages.len() - 1;
        let tail = &self.pages[last].intervals;
        // Cannot panic: `Self::PAGE` is 512, so `tail` is non-empty when `tail.len() >= Self::PAGE`.
        if tail.len() >= Self::PAGE && start > tail.last().unwrap().1 {
            let mut next = RangeSet::new();
            next.insert_range(start, end);
            self.pages.push(Arc::new(next));
            return;
        }
        if last == 0 || start >= tail[0].0 {
            Arc::make_mut(&mut self.pages[last]).insert_range(start, end);
            if self.pages[last].intervals.len() > Self::PAGE * 2 {
                self.split(last);
            }
            return;
        }
        self.insert_earlier(start, end);
    }

    pub fn remove_range(&mut self, start: u64, end: u64) {
        if start >= end {
            return;
        }
        // Cannot panic: `OwnedRanges` invariant keeps every page in `self.pages` non-empty.
        let first = self.pages.partition_point(|p| p.intervals.last().unwrap().1 <= start);
        let after = self.pages.partition_point(|p| p.intervals[0].0 < end);
        for page in &mut self.pages[first..after] {
            Arc::make_mut(page).remove_range(start, end);
        }
        self.pages.retain(|p| !p.is_empty());
    }

    // An attach or recycled allocation can touch older pages. Merge all
    // intervals it bridges, including adjacency at either page boundary.
    fn insert_earlier(&mut self, start: u64, end: u64) {
        // Cannot panic: `OwnedRanges` invariant keeps every page in `self.pages` non-empty.
        let i = self
            .pages
            .partition_point(|p| p.intervals.last().unwrap().1 < start);
        let after = self.pages.partition_point(|p| p.intervals[0].0 <= end);
        if after > i + 1 {
            // The new range subsumes every interior page. Only the
            // right boundary may have a suffix that must be retained.
            let right = self.pages[after - 1].clone();
            self.pages.drain(i + 1..after);
            Arc::make_mut(&mut self.pages[i]).merge_from(&right);
        }
        Arc::make_mut(&mut self.pages[i]).insert_range(start, end);
        let mut page = i;
        while self.pages[page].intervals.len() > Self::PAGE * 2 {
            self.split(page);
            page += 1;
        }
    }

    fn split(&mut self, i: usize) {
        let left = Arc::make_mut(&mut self.pages[i]);
        let intervals = left.intervals.split_off(Self::PAGE);
        let total = intervals.iter().map(|&(a, b)| b - a).sum();
        left.total -= total;
        self.pages
            .insert(i + 1, Arc::new(RangeSet { intervals, total }));
    }
}

#[test]
fn owned_pages_match_flat_ranges_across_snapshot_and_reuse() {
    let mut pages = OwnedRanges::default();
    let mut flat = RangeSet::new();
    for n in 0..4096 {
        pages.insert_range(n * 8, n * 8 + 2);
        flat.insert_range(n * 8, n * 8 + 2);
    }
    let frozen = pages.clone();
    let initial = bincode::serialize(&pages).unwrap();
    for n in 0..4096 {
        let i = (n * 997 % 4096) * 8 + 4;
        pages.insert_range(i, i + 1);
        flat.insert_range(i, i + 1);
    }
    for (a, b) in [
        (4090, 4100),
        (3999, 15210),
        (12, 12),
        (1, 30000),
        (0, 32768),
    ] {
        pages.insert_range(a, b);
        flat.insert_range(a, b);
        assert!(pages.iter().eq(flat.iter()));
        assert_eq!(pages.len(), flat.len());
        let saved = bincode::serialize(&pages).unwrap();
        let decoded: OwnedRanges = bincode::deserialize(&saved).unwrap();
        assert!(decoded.iter().eq(flat.iter()));
    }
    assert_eq!(initial, bincode::serialize(&frozen).unwrap());
    let restored: OwnedRanges = bincode::deserialize(&initial).unwrap();
    assert!(frozen.iter().eq(restored.iter()));
}

/// Result of a single group's `ReserveRanges` Raft command.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ReservedGroupChunk {
    pub group_id: u32,
    /// Recycled ranges popped from `free_list` (disjoint from `[hi_start, hi_end)`).
    pub free_ranges: Vec<(u64, u64)>,
    /// Fresh contiguous range `[hi_start, hi_end)` carved from `reserved_hi`.
    pub hi_start: u64,
    pub hi_end: u64,
    /// Generation base reserved for this chunk (at least total reserved stripes).
    pub gen_start: u64,
}

/// Padded atomic counter to prevent false sharing across CPU cores.
#[repr(align(128))]
pub struct PaddedAtomic(pub AtomicU64);

impl PaddedAtomic {
    pub fn new(v: u64) -> Self {
        Self(AtomicU64::new(v))
    }
}

// A contiguous allocation, or a recycled range followed by a contiguous tail.
type AllocRanges = smallvec::SmallVec<[(u64, u64); 2]>;

/// Per-group lock-free fast-path allocator owned by a specific Raft leader term.
#[repr(align(128))]
pub struct GroupLocalPool {
    cursor: AtomicU64,
    reserved_end: AtomicU64,
    next_generation: AtomicU64,
    extra_count: AtomicU64,
    extra: Mutex<VecDeque<(u64, u64)>>,
    reserving: AtomicBool,
    low_watermark: u64,
    reserve_notify: Notify,
}

impl GroupLocalPool {
    pub fn new(chunk: &ReservedGroupChunk, low_watermark: u64) -> Self {
        let mut extra_q = VecDeque::new();
        let mut extra_n = 0u64;
        for &(s, e) in &chunk.free_ranges {
            if s < e {
                extra_q.push_back((s, e));
                extra_n += e - s;
            }
        }
        Self {
            cursor: AtomicU64::new(chunk.hi_start),
            reserved_end: AtomicU64::new(chunk.hi_end),
            next_generation: AtomicU64::new(chunk.gen_start),
            extra_count: AtomicU64::new(extra_n),
            extra: Mutex::new(extra_q),
            reserving: AtomicBool::new(false),
            low_watermark,
            reserve_notify: Notify::new(),
        }
    }

    /// Install a newly Raft-committed chunk into this group's local pool.
    /// Contiguous extensions advance `reserved_end` lock-free; non-contiguous/recycled ranges
    /// go into `extra`.
    pub fn install_chunk(&self, chunk: &ReservedGroupChunk) {
        let mut to_extra = Vec::new();
        for &(s, e) in &chunk.free_ranges {
            if s < e {
                to_extra.push((s, e));
            }
        }
        if chunk.hi_start < chunk.hi_end {
            // Try contiguous extension of `[cursor, reserved_end)` first.
            let cur_end = self.reserved_end.load(Ordering::Acquire);
            if chunk.hi_start == cur_end {
                self.reserved_end.store(chunk.hi_end, Ordering::Release);
            } else {
                to_extra.push((chunk.hi_start, chunk.hi_end));
            }
        }
        if !to_extra.is_empty() {
            let mut added = 0u64;
            // Cannot panic: `extra` mutex only guards `VecDeque<(u64, u64)>` push/pop and is never poisoned.
            let mut guard = self.extra.lock().unwrap();
            for (s, e) in to_extra {
                added += e - s;
                guard.push_back((s, e));
            }
            drop(guard);
            self.extra_count.fetch_add(added, Ordering::Release);
        }
        // Do NOT jump `next_generation` forward: each reserved chunk of size N advances
        // state-machine `next_generation` by N, so monotonic +1 per allocated stripe
        // guarantees `local_gen < sm_next_generation` across all leader terms.
        self.clear_reserving();
    }

    pub fn clear_reserving(&self) {
        self.reserving.store(false, Ordering::SeqCst);
        self.reserve_notify.notify_waiters();
    }

    pub fn try_claim_reserve(&self) -> bool {
        !self.reserving.swap(true, Ordering::SeqCst)
    }

    pub async fn wait_reserve(&self) {
        // Register before rechecking. Completion may have raced the failed
        // claim even before this future was first polled.
        let done = self.reserve_notify.notified();
        tokio::pin!(done);
        done.as_mut().enable();
        if self.reserving.load(Ordering::SeqCst) {
            done.await;
        }
    }

    /// Try to allocate `count` stripes from this group's already-reserved pool.
    /// Returns `Some((ranges, gen_base, need_bg_reserve))` on success, or `None` if exhausted.
    #[inline]
    pub fn try_alloc(&self, count: u64) -> Option<(AllocRanges, u64, bool)> {
        if count == 0 {
            return Some((AllocRanges::new(), 0, false));
        }

        let mut remaining = count;
        let mut ranges = AllocRanges::new();

        // 1. Check recycled/extra ranges only if non-empty (zero mutex overhead on hot path).
        if self.extra_count.load(Ordering::Acquire) > 0 {
            // Cannot panic: `extra` mutex only guards `VecDeque<(u64, u64)>` push/pop and is never poisoned.
            let mut guard = self.extra.lock().unwrap();
            let mut popped = 0u64;
            while remaining > 0 {
                let Some((s, e)) = guard.pop_front() else {
                    break;
                };
                let avail = e - s;
                if avail <= remaining {
                    ranges.push((s, e));
                    popped += avail;
                    remaining -= avail;
                } else {
                    ranges.push((s, s + remaining));
                    guard.push_front((s + remaining, e));
                    popped += remaining;
                    remaining = 0;
                }
            }
            drop(guard);
            if popped > 0 {
                self.extra_count.fetch_sub(popped, Ordering::Release);
            }
        }

        // 2. Allocate remainder from lock-free contiguous cursor `[cursor, reserved_end)`.
        if remaining > 0 {
            loop {
                let end = self.reserved_end.load(Ordering::Acquire);
                let cur = self.cursor.load(Ordering::Acquire);
                if cur.saturating_add(remaining) > end {
                    // Roll back any partial ranges popped from `extra`.
                    if !ranges.is_empty() {
                        let mut rolled = 0u64;
                        // Cannot panic: `extra` mutex only guards `VecDeque<(u64, u64)>` push/pop and is never poisoned.
                        let mut guard = self.extra.lock().unwrap();
                        for (s, e) in ranges.into_iter().rev() {
                            rolled += e - s;
                            guard.push_front((s, e));
                        }
                        drop(guard);
                        self.extra_count.fetch_add(rolled, Ordering::Release);
                    }
                    return None;
                }
                if self
                    .cursor
                    .compare_exchange_weak(
                        cur,
                        cur + remaining,
                        Ordering::AcqRel,
                        Ordering::Relaxed,
                    )
                    .is_ok()
                {
                    ranges.push((cur, cur + remaining));
                    break;
                }
            }
        }

        let gen_base = self.next_generation.fetch_add(count, Ordering::Relaxed);

        let cur_end = self.reserved_end.load(Ordering::Relaxed);
        let cur_pos = self.cursor.load(Ordering::Relaxed);
        let avail = cur_end.saturating_sub(cur_pos) + self.extra_count.load(Ordering::Relaxed);
        let need_bg = avail < self.low_watermark;

        Some((ranges, gen_base, need_bg))
    }

    #[cfg(test)]
    pub fn available(&self) -> u64 {
        let cur_end = self.reserved_end.load(Ordering::Relaxed);
        let cur_pos = self.cursor.load(Ordering::Relaxed);
        cur_end.saturating_sub(cur_pos) + self.extra_count.load(Ordering::Relaxed)
    }
}

/// Immutable per-term allocator bundle swapped atomically via `ArcSwap` on leader transitions.
pub struct TermAllocState {
    pub term: u64,
    activated: Instant,
    pub groups: Vec<Arc<GroupLocalPool>>,
}

impl TermAllocState {
    pub fn inactive() -> Self {
        Self {
            term: 0,
            activated: Instant::now(),
            groups: Vec::new(),
        }
    }

    pub fn from_chunks(term: u64, chunks: &[ReservedGroupChunk], low_watermark: u64) -> Self {
        let mut ordered: Vec<&ReservedGroupChunk> = chunks.iter().collect();
        ordered.sort_by_key(|c| c.group_id);
        let groups = ordered
            .into_iter()
            .map(|c| Arc::new(GroupLocalPool::new(c, low_watermark)))
            .collect();
        Self {
            term,
            activated: Instant::now(),
            groups,
        }
    }

    // Keep the local grace interval and its term in the same ArcSwap snapshot.
    pub fn leader_uptime_ms(&self) -> Option<u64> {
        self.is_active()
            .then(|| self.activated.elapsed().as_millis() as u64)
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.term > 0 && !self.groups.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rangeset_insert_merge_remove_pop() {
        let mut rs = RangeSet::new();
        assert_eq!(rs.insert_range(10, 20), 10);
        assert_eq!(rs.insert_range(20, 30), 10); // adjacent merge
        assert_eq!(rs.to_vec(), vec![(10, 30)]);
        assert_eq!(rs.len(), 20);

        assert_eq!(rs.insert_range(5, 12), 5); // overlapping merge on left
        assert_eq!(rs.to_vec(), vec![(5, 30)]);
        assert_eq!(rs.len(), 25);

        assert_eq!(rs.remove_range(10, 15), 5); // split middle
        assert_eq!(rs.to_vec(), vec![(5, 10), (15, 30)]);
        assert_eq!(rs.len(), 20);

        let popped = rs.pop_count(7);
        assert_eq!(popped, vec![(5, 10), (15, 17)]);
        assert_eq!(rs.to_vec(), vec![(17, 30)]);
        assert_eq!(rs.len(), 13);

        let mut other = RangeSet::new();
        other.insert_range(20, 25);
        rs.subtract(&other);
        assert_eq!(rs.to_vec(), vec![(17, 20), (25, 30)]);
        assert_eq!(rs.len(), 8);
    }

    #[tokio::test]
    async fn reserve_completion_before_wait_or_while_waiting() {
        let pool = GroupLocalPool::new(
            &ReservedGroupChunk {
                group_id: 0,
                free_ranges: vec![],
                hi_start: 0,
                hi_end: 0,
                gen_start: 0,
            },
            0,
        );
        assert!(pool.try_claim_reserve());
        assert!(!pool.try_claim_reserve());
        pool.clear_reserving();
        assert!(futures::poll!(Box::pin(pool.wait_reserve())).is_ready());

        assert!(pool.try_claim_reserve());
        let mut waiting = Box::pin(pool.wait_reserve());
        assert!(futures::poll!(&mut waiting).is_pending());
        pool.clear_reserving();
        assert!(futures::poll!(&mut waiting).is_ready());
    }

    #[test]
    fn leadership_grace_is_local_to_the_active_term() {
        assert_eq!(TermAllocState::inactive().leader_uptime_ms(), None);
        let chunk = ReservedGroupChunk {
            group_id: 0,
            free_ranges: vec![],
            hi_start: 0,
            hi_end: 1,
            gen_start: 1,
        };
        let mut state = TermAllocState::from_chunks(2, &[chunk], 0);
        state.activated -= std::time::Duration::from_secs(5);
        assert!(state.leader_uptime_ms().unwrap() >= 5000);
    }

    #[test]
    fn group_local_pool_alloc_and_extend() {
        let chunk = ReservedGroupChunk {
            group_id: 0,
            free_ranges: vec![(2, 4)],
            hi_start: 100,
            hi_end: 110,
            gen_start: 1000,
        };
        let pool = GroupLocalPool::new(&chunk, 4);

        // First alloc consumes free_ranges (2..4) + 1 from hi (100..101).
        let (r1, g1, bg1) = pool.try_alloc(3).unwrap();
        assert!(!r1.spilled());
        assert_eq!(r1.as_slice(), &[(2, 4), (100, 101)]);
        assert_eq!(g1, 1000);
        assert!(!bg1);
        assert_eq!(pool.available(), 9);

        // Drain below watermark (4).
        let (r2, g2, bg2) = pool.try_alloc(7).unwrap();
        assert!(!r2.spilled());
        assert_eq!(r2.as_slice(), &[(101, 108)]);
        assert_eq!(g2, 1003);
        assert!(bg2);

        // Exhaustion returns None.
        assert!(pool.try_alloc(5).is_none());

        // Contiguous extension.
        pool.install_chunk(&ReservedGroupChunk {
            group_id: 0,
            free_ranges: vec![],
            hi_start: 110,
            hi_end: 130,
            gen_start: 2000,
        });
        let (r3, g3, bg3) = pool.try_alloc(5).unwrap();
        assert!(!r3.spilled());
        assert_eq!(r3.as_slice(), &[(108, 113)]);
        assert_eq!(g3, 1010);
        assert!(!bg3);
    }
}

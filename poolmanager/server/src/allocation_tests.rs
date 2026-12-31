use super::*;
use crate::alloc::ReservedGroupChunk;

/// Units per Extent of every request built here.
const UNITS: u32 = 4;

fn chunk(group_id: u32, hi_start: u64, hi_end: u64) -> ReservedGroupChunk {
    ReservedGroupChunk {
        group_id,
        free_ranges: vec![],
        hi_start,
        hi_end,
        gen_start: 1000 + hi_start,
    }
}

fn item(owner: &str, group: u32, count: u32, target: u64) -> ExtentAllocItem {
    ExtentAllocItem {
        owner_id: owner.into(),
        preferred_group_id: group,
        count,
        ttl_sec: 30,
        target_total: target,
        session_id: format!("sess-{owner}"),
        used_units: 0,
        session_ttl_sec: 0,
    }
}

/// Items `(preferred_group_id, count)` for distinct owners, each grown from zero.
fn batch(items: &[(u32, u32)]) -> AllocBatch {
    request(
        items
            .iter()
            .enumerate()
            .map(|(i, &(group, count))| item(&format!("s{i}"), group, count, count as u64))
            .collect(),
    )
}

fn request(items: Vec<ExtentAllocItem>) -> AllocBatch {
    AllocBatch::new(
        1,
        OpCode::OpBatchAllocExtents as u16,
        BatchAllocExtentsReq { req_id: 1, items },
        UNITS,
        #[cfg(feature = "otel")]
        Instant::now(),
    )
}

/// The Unit runs of one result's extents, in logical order.
fn runs(result: &ExtentAllocResult) -> Vec<Vec<(u64, u32)>> {
    result
        .extents
        .iter()
        .map(|e| {
            e.unit_runs
                .iter()
                .map(|r| (r.base_stripe_idx, r.unit_count))
                .collect()
        })
        .collect()
}

/// What the leader concluded: every target granted, one maybe applied, or a repeat.
fn verdict(result: Result<bool, BatchCommitError>) -> &'static str {
    match result {
        Ok(false) => "granted",
        Ok(true) => "check state",
        Err(_) => "in flight",
    }
}

#[test]
fn resume_at_first_unallocated_item_after_refill() {
    let state = TermAllocState::from_chunks(1, &[chunk(0, 0, 64)], 0);
    let pool = &state.groups[0];
    let mut batch = batch(&[(0, 5), (0, 12)]);
    assert_eq!(batch.fill(&state, 0, 1, |_| {}), Some(0));
    assert_eq!(pool.available(), 44);
    pool.install_chunk(&chunk(0, 64, 128));
    assert_eq!(batch.fill(&state, 0, 1, |_| {}), None);
    // A subsequent queue wait must not consume any more units.
    assert_eq!(batch.fill(&state, 0, 1, |_| {}), None);
    assert_eq!(batch.total, 17);
    assert_eq!(pool.available(), 60);
    assert_eq!(batch.pending.len(), 2);
    assert_eq!(batch.results.len(), 2);
    // The pool advances by Units, so the second grow starts where the first ended.
    for (i, (start, end, gen)) in [(0, 20, 1000), (20, 68, 1020)].into_iter().enumerate() {
        let p = &batch.pending[i];
        assert_eq!(
            (p.range_start, p.range_end, p.gen_start, p.ext_count),
            (start, end, gen, if i == 0 { 5 } else { 12 })
        );
        let result = &batch.results[i];
        assert_eq!(result.owner_id, format!("s{i}"));
        assert_eq!(result.session_id, format!("sess-s{i}"));
        assert_eq!(result.extents.len(), if i == 0 { 5 } else { 12 });
        assert!(runs(result).into_iter().flatten()
            .eq((start..end).step_by(UNITS as usize).map(|idx| (idx, UNITS))));
    }
}

#[test]
fn waiting_for_another_group_keeps_the_first_reservation() {
    let state = TermAllocState::from_chunks(1, &[chunk(0, 0, 8), chunk(1, 0, 0)], 0);
    let mut batch = batch(&[(0, 1), (1, 1)]);
    assert_eq!(batch.fill(&state, 0, 1, |_| {}), Some(1));
    // A different request can advance the first group's cursor in the meantime.
    assert_eq!(
        state.groups[0].try_alloc(1).unwrap().0.as_slice(),
        &[(4, 5)]
    );
    state.groups[1].install_chunk(&chunk(1, 0, 4));
    assert_eq!(batch.fill(&state, 0, 1, |_| {}), None);
    assert_eq!(state.groups[0].available(), 3);
    assert_eq!(state.groups[1].available(), 0);
    assert_eq!(batch.pending[0].range_start, 0);
    assert_eq!(batch.pending[1].group_id, 1);
}

/// A batch that has drawn from one group and then finds the next one empty keeps
/// what it drew while it waits: group 0 has eight units, group 1 none, and a
/// request for one extent from each leaves group 0 with four, not zero.
#[test]
fn a_request_waiting_for_an_empty_group_keeps_the_units_it_drew() {
    let state = TermAllocState::from_chunks(1, &[chunk(0, 0, 8), chunk(1, 0, 0)], 0);
    let mut batch = batch(&[(0, 1), (1, 1)]);
    assert_eq!(batch.fill(&state, 0, 1, |_| {}), Some(1));
    state.groups[1].install_chunk(&chunk(1, 0, 4));
    assert_eq!(batch.fill(&state, 0, 1, |_| {}), None);
    assert_eq!(runs(&batch.results[0]), [vec![(0, UNITS)]]);
    assert_eq!(runs(&batch.results[1]), [vec![(0, UNITS)]]);
    assert_eq!(state.groups[0].available(), 4);
    assert_eq!(state.groups[1].available(), 0);
}

/// An Extent whose Units straddle a recycled range and the fresh tail keeps one run
/// per source range, and no Unit is dropped or repeated by the split.
#[test]
fn an_extent_that_straddles_two_ranges_keeps_one_run_per_range() {
    let mut fragmented = chunk(0, 100, 105);
    fragmented.free_ranges = vec![(2, 5)];
    let state = TermAllocState::from_chunks(1, &[fragmented], 0);
    let mut batch = request(vec![item("a", 0, 2, 2)]);
    assert_eq!(batch.fill(&state, 0, 1, |_| {}), None);
    // Units 2..5 then 100..105, cut into two Extents of four Units each.
    assert_eq!(
        runs(&batch.results[0]),
        [vec![(2, 3), (100, 1)], vec![(101, 4)]]
    );
    assert!(batch.results[0]
        .extents
        .iter()
        .map(|e| e.generation)
        .eq([1100, 1101]));
    assert_eq!(batch.pending[0].ext_count, 2);
    assert_eq!(state.groups[0].available(), 0);
}

#[test]
fn items_the_target_rule_cannot_express_are_refused() {
    assert_eq!(
        invalid_items(&[item("a", 0, 1, 1), item("b", 0, 1024, 1024)]),
        None
    );
    assert_eq!(
        invalid_items(&[item("a", 0, 1025, 1025)]),
        Some("count must not exceed 1024 extents per item")
    );
    // A zero grow would equal its own target and could never be told from a retry.
    assert_eq!(
        invalid_items(&[item("a", 0, 0, 0)]),
        Some("count must be at least 1 extent")
    );
    assert_eq!(
        invalid_items(&[item("a", 0, 1, 1), item("a", 0, 1, 2)]),
        Some("items must name distinct owners")
    );
    // The session is the routing key and the retention lease holder: it cannot be empty.
    let mut anonymous = item("a", 0, 1, 1);
    anonymous.session_id.clear();
    assert_eq!(
        invalid_items(&[anonymous]),
        Some("session_id must not be empty")
    );
}

#[test]
fn a_request_holds_its_targets_until_it_is_dropped() {
    let totals = OwnerTotals::default();
    let mut first = batch(&[(0, 2), (1, 3)]);
    assert_eq!(verdict(claim(&totals, &mut first)), "granted");

    // The same targets are in flight. A repeat keeps no grant of its own.
    let mut repeat = batch(&[(0, 2), (1, 3)]);
    assert_eq!(verdict(claim(&totals, &mut repeat)), "in flight");
    drop(repeat);
    // The same targets in another order; the first item alone gives the request away.
    let mut partial = request(vec![item("s1", 1, 3, 3), item("s0", 0, 2, 2)]);
    assert_eq!(verdict(claim(&totals, &mut partial)), "in flight");
    drop(partial);
    let mut still_held = request(vec![item("s0", 0, 2, 2)]);
    assert_eq!(verdict(claim(&totals, &mut still_held)), "in flight");
    drop(still_held);

    // The next grow of an owner may extend a target still in flight.
    let mut next = request(vec![item("s1", 1, 2, 5)]);
    assert_eq!(verdict(claim(&totals, &mut next)), "granted");
    // Skipping a target is left for the replicated state to refuse.
    let mut ahead = request(vec![item("s1", 1, 2, 9)]);
    assert_eq!(verdict(claim(&totals, &mut ahead)), "check state");
    drop(ahead);
    drop(next);
    drop(first);

    // Nothing is in flight, so this leader may only extend what Raft applied: nothing.
    let mut after = request(vec![item("s1", 1, 2, 5)]);
    assert_eq!(verdict(claim(&totals, &mut after)), "check state");
}

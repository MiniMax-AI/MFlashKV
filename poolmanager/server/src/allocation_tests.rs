use super::*;
use crate::alloc::ReservedGroupChunk;

fn chunk(group_id: u32, hi_start: u64, hi_end: u64) -> ReservedGroupChunk {
    ReservedGroupChunk {
        group_id,
        free_ranges: vec![],
        hi_start,
        hi_end,
        gen_start: 1000 + hi_start,
    }
}

fn item(session: &str, group: u32, count: u32, target: u64) -> ExtentAllocItem {
    ExtentAllocItem {
        session_id: session.into(),
        preferred_group_id: group,
        count,
        ttl_sec: 30,
        target_total: target,
    }
}

/// Items `(preferred_group_id, count)` for distinct sessions, each grown from zero.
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
        #[cfg(feature = "otel")]
        Instant::now(),
    )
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
    let mut batch = batch(&[(0, 32), (0, 33)]);
    assert_eq!(batch.fill(&state, 0, 1, |_| {}), Some(0));
    assert_eq!(pool.available(), 32);
    pool.install_chunk(&chunk(0, 64, 128));
    assert_eq!(batch.fill(&state, 0, 1, |_| {}), None);
    // A subsequent queue wait must not consume any more stripes.
    assert_eq!(batch.fill(&state, 0, 1, |_| {}), None);
    assert_eq!(batch.total, 65);
    assert_eq!(pool.available(), 63);
    assert_eq!(batch.pending.len(), 2);
    assert_eq!(batch.results.len(), 2);
    for (i, (start, end)) in [(0, 32), (32, 65)].into_iter().enumerate() {
        let p = &batch.pending[i];
        assert_eq!(
            (p.range_start, p.range_end, p.gen_start),
            (start, end, 1000 + start)
        );
        let result = &batch.results[i];
        assert_eq!(result.session_id, format!("s{i}"));
        assert!(result
            .extents
            .iter()
            .map(|e| e.base_stripe_idx)
            .eq(start..end));
    }
}

#[test]
fn waiting_for_another_group_keeps_the_first_reservation() {
    let state = TermAllocState::from_chunks(1, &[chunk(0, 0, 4), chunk(1, 0, 0)], 0);
    let mut batch = batch(&[(0, 1), (1, 1)]);
    assert_eq!(batch.fill(&state, 0, 1, |_| {}), Some(1));
    // A different request can advance the first group's cursor in the meantime.
    assert_eq!(
        state.groups[0].try_alloc(1).unwrap().0.as_slice(),
        &[(1, 2)]
    );
    state.groups[1].install_chunk(&chunk(1, 0, 4));
    assert_eq!(batch.fill(&state, 0, 1, |_| {}), None);
    assert_eq!(state.groups[0].available(), 2);
    assert_eq!(state.groups[1].available(), 3);
    assert_eq!(batch.pending[0].range_start, 0);
    assert_eq!(batch.pending[1].group_id, 1);
}

/// A batch that has drawn from one group and then finds the next one empty keeps
/// what it drew while it waits: group 0 has four stripes, group 1 none, and a
/// request for one stripe from each leaves group 0 with three, not two.
#[test]
fn a_request_waiting_for_an_empty_group_keeps_the_stripe_it_drew() {
    let state = TermAllocState::from_chunks(1, &[chunk(0, 0, 4), chunk(1, 0, 0)], 0);
    let mut batch = batch(&[(0, 1), (1, 1)]);
    assert_eq!(batch.fill(&state, 0, 1, |_| {}), Some(1));
    state.groups[1].install_chunk(&chunk(1, 0, 4));
    assert_eq!(batch.fill(&state, 0, 1, |_| {}), None);
    assert_eq!(batch.results[0].extents[0].base_stripe_idx, 0);
    assert_eq!(batch.results[1].extents[0].base_stripe_idx, 0);
    assert_eq!(state.groups[0].available(), 3);
    assert_eq!(state.groups[1].available(), 3);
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
        Some("items must name distinct sessions")
    );
}

#[test]
fn a_request_holds_its_targets_until_it_is_dropped() {
    let totals = SessionTotals::default();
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

    // The next grow of a session may extend a target still in flight.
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

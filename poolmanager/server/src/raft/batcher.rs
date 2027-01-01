use std::collections::HashMap;
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc,
};
use std::time::{Duration, Instant};

use openraft::error::{Fatal, RaftError};
use thiserror::Error;
use tokio::sync::{mpsc, Semaphore};

use crate::raft::{
    state_machine::{
        AllocReplay, BatchItems, Claims, CompactBatchItem, CompactCommitEntry, EntryOutcome,
        PmCommand, PmResponse, OwnerMismatch,
    },
    PmRaft,
};

#[cfg(test)]
use crate::raft::state_machine::LastAlloc;

#[derive(Debug, Clone, Error)]
pub enum BatchCommitError {
    #[error("not leader (hint: {0:?})")]
    NotLeader(Option<String>),
    #[error("retry later: {0}")]
    RetryLater(String),
    #[error("quorum unavailable: {0}")]
    QuorumUnavailable(String),
    /// The request's owner did not hold the total its targets were built on.
    #[error("{0}")]
    OwnerMismatch(OwnerMismatch),
}

/// Caller-side item submitted into `CommitBatcher` before batch-level owner interning.
pub struct PendingAllocItem {
    pub owner_id: String,
    pub group_id: u32,
    pub range_start: u64,
    pub range_end: u64,
    pub extra_ranges: Vec<(u64, u64)>,
    pub gen_start: u64,
    pub ttl_ms: u64,
    pub target_total: u64,
    /// Session this grow belongs to; it is the routing key and is created or renewed by the grow.
    pub session_id: String,
    /// Monotonic confirmed used-Unit watermark of the owner.
    pub used_units: u64,
    /// 0 keeps the recorded Session TTL, or the default for a new Session.
    pub session_ttl_ms: u64,
    /// Extents of this grow; the ranges above are the Units they are cut from.
    pub ext_count: u32,
}

pub enum PendingItems {
    One(PendingAllocItem),
    Many(Vec<PendingAllocItem>),
}

pub struct PendingAllocEntry {
    pub items: PendingItems,
    /// Released by the batcher once Raft has answered this request.
    pub claims: Claims,
}

/// On commit success: `None` means the caller's newly allocated items were committed as-is
/// (zero-clone fast path); `Some(AllocReplay)` means the request was applied before and the
/// caller must return the extents of that grow instead.
pub type CommitWaitResult = Result<Option<AllocReplay>, BatchCommitError>;

type CommitCallback = Box<dyn FnOnce(CommitWaitResult) + Send>;

/// Answer each request of a committed batch. Only the entries Raft did not apply
/// as-is are listed, so the common batch resolves without a lookup.
fn settle(
    overrides: Vec<(u32, EntryOutcome)>,
    waiters: impl ExactSizeIterator<Item = CommitCallback>,
) {
    if overrides.is_empty() {
        for respond in waiters {
            respond(Ok(None));
        }
        return;
    }
    let mut overrides: HashMap<u32, EntryOutcome> = overrides.into_iter().collect();
    for (idx, respond) in waiters.enumerate() {
        let result = match overrides.remove(&(idx as u32)) {
            None => Ok(None),
            Some(EntryOutcome::Replayed(replay)) => Ok(Some(replay)),
            Some(EntryOutcome::Rejected(mismatch)) => {
                Err(BatchCommitError::OwnerMismatch(mismatch))
            }
        };
        respond(result);
    }
}

/// An acquired queue slot. The caller retains the allocation until it has a
/// slot, so a full queue never forces a replay or drops the request.
pub struct CommitSlot<'a>(mpsc::Permit<'a, PendingCommit>);

impl CommitSlot<'_> {
    pub fn submit(self, entry: PendingAllocEntry, on_done: CommitCallback) {
        self.0.send(PendingCommit {
            #[cfg(feature = "otel")]
            queued: std::time::Instant::now(),
            entry,
            on_done,
        });
    }
}

struct PendingCommit {
    #[cfg(feature = "otel")]
    queued: std::time::Instant,
    entry: PendingAllocEntry,
    on_done: CommitCallback,
}

#[inline]
fn intern_owner(name: String, map: &mut HashMap<String, u32>, table: &mut Vec<String>) -> u32 {
    if let Some(&idx) = map.get(&name) {
        return idx;
    }
    let idx = table.len() as u32;
    map.insert(name.clone(), idx);
    table.push(name);
    idx
}

// Tokio's millisecond timer wheel is too coarse for short coalescing windows.
// Reuse a nonblocking monotonic timer per shard, only in timed mode.
struct BatchTimer {
    #[cfg(target_os = "linux")]
    fd: tokio::io::unix::AsyncFd<Alarm>,
}

#[cfg(target_os = "linux")]
struct Alarm(nix::sys::timerfd::TimerFd);

#[cfg(target_os = "linux")]
impl std::os::fd::AsRawFd for Alarm {
    fn as_raw_fd(&self) -> std::os::fd::RawFd {
        use std::os::fd::AsFd;
        self.0.as_fd().as_raw_fd()
    }
}

impl BatchTimer {
    fn new() -> std::io::Result<Self> {
        #[cfg(target_os = "linux")]
        let fd = {
            use nix::sys::timerfd::{ClockId, TimerFd, TimerFlags};
            let flags = TimerFlags::TFD_CLOEXEC | TimerFlags::TFD_NONBLOCK;
            let timer = TimerFd::new(ClockId::CLOCK_MONOTONIC, flags)?;
            // SAFETY: Alarm owns the TimerFd and never replaces or closes its fd
            // while it is registered. All operations below borrow the same timer.
            unsafe { tokio::io::unix::AsyncFd::register(Alarm(timer))? }
        };
        Ok(Self {
            #[cfg(target_os = "linux")]
            fd,
        })
    }

    async fn expire(&self, remaining: Duration) -> std::io::Result<()> {
        if remaining.is_zero() {
            return Ok(());
        }
        #[cfg(target_os = "linux")]
        {
            use nix::sys::timerfd::{Expiration, TimerSetTimeFlags};
            self.fd.get_ref().0.set(
                Expiration::OneShot(remaining.into()),
                TimerSetTimeFlags::empty(),
            )?;
            // A previous batch may have filled before its timer fired.
            // Recheck readiness with a nonblocking read after rearming.
            loop {
                let mut ready = self.fd.readable().await?;
                if let Ok(result) = ready.try_io(|fd| fd.get_ref().0.wait().map_err(Into::into)) {
                    return result;
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            tokio::time::sleep(remaining).await;
            Ok(())
        }
    }
}

fn drain_ready<T>(rx: &mut mpsc::Receiver<T>, batch: &mut Vec<T>, limit: usize) {
    while batch.len() < limit {
        let Ok(item) = rx.try_recv() else { break };
        batch.push(item);
    }
}

// Limit voluntary waiting, not the number we can drain in one go.
// Fan-out writes benefit from coalescing while a previous commit runs.
// A lone request or a saturated pipeline needs no additional delay.
const COALESCE_TARGET: usize = 16;

fn should_coalesce(multi: bool, active: usize, depth: usize, queued: usize) -> bool {
    multi && active < depth && (active > 0 || queued > 0) && queued < COALESCE_TARGET - 1
}

async fn collect_batch<T>(
    rx: &mut mpsc::Receiver<T>,
    first: T,
    limit: usize,
    wait: Duration,
    timer: Option<&BatchTimer>,
) -> Vec<T> {
    let started = timer.map(|_| Instant::now());
    let mut batch = Vec::with_capacity(limit.min(rx.len().saturating_add(1).max(4)));
    batch.push(first);
    drain_ready(rx, &mut batch, limit);
    if let (Some(timer), Some(started)) = (timer, started) {
        let timeout = timer.expire(wait.saturating_sub(started.elapsed()));
        tokio::pin!(timeout);
        while batch.len() < COALESCE_TARGET.min(limit) && started.elapsed() < wait {
            let room = limit - batch.len();
            tokio::select! {
                biased;
                result = &mut timeout => {
                    if let Err(e) = result {
                        eprintln!("[pm_raft] batch timer failed, flushing early: {e}");
                    }
                    break;
                }
                n = rx.recv_many(&mut batch, room) => {
                    if n == 0 {
                        break;
                    }
                }
            }
        }
    }
    batch
}

/// A batch as one Raft command, with what to answer when it is applied.
struct SealedBatch {
    cmd: PmCommand,
    waiters: smallvec::SmallVec<[CommitCallback; 1]>,
    claims: smallvec::SmallVec<[Claims; 4]>,
}

/// Turn queued entries into one `CommitAllocs`. Owner names are interned into a
/// per-batch table, so bincode serializes each name once and the state machine finds
/// an owner by index.
fn seal(batch: Vec<PendingCommit>) -> SealedBatch {
    let n_entries = batch.len();
    // The only item in a singleton command always uses index 0.
    // Move its owner name directly into the table.
    let singleton = n_entries == 1 && matches!(batch[0].entry.items, PendingItems::One(_));
    let mut owner_map = if singleton {
        HashMap::new()
    } else {
        HashMap::with_capacity(n_entries.min(64))
    };
    let mut owner_table: Vec<String> = Vec::with_capacity(n_entries.min(64));
    let mut entries = Vec::with_capacity(n_entries);
    let mut waiters = smallvec::SmallVec::<[_; 1]>::with_capacity(n_entries);
    let mut claims = smallvec::SmallVec::<[_; 4]>::with_capacity(n_entries);

    for p in batch {
        let PendingAllocEntry {
            items,
            claims: held,
        } = p.entry;
        let items = match items {
            PendingItems::One(it) => {
                let oidx = if singleton {
                    owner_table.push(it.owner_id);
                    0
                } else {
                    intern_owner(it.owner_id, &mut owner_map, &mut owner_table)
                };
                BatchItems::One(CompactBatchItem {
                    owner_idx: oidx,
                    group_id: it.group_id,
                    range_start: it.range_start,
                    range_end: it.range_end,
                    extra_ranges: it.extra_ranges,
                    gen_start: it.gen_start,
                    ttl_ms: it.ttl_ms,
                    target_total: it.target_total,
                    session_id: it.session_id,
                    used_units: it.used_units,
                    session_ttl_ms: it.session_ttl_ms,
                    ext_count: it.ext_count,
                })
            }
            PendingItems::Many(vec) => {
                let mut out = Vec::with_capacity(vec.len());
                for it in vec {
                    let oidx = intern_owner(it.owner_id, &mut owner_map, &mut owner_table);
                    out.push(CompactBatchItem {
                        owner_idx: oidx,
                        group_id: it.group_id,
                        range_start: it.range_start,
                        range_end: it.range_end,
                        extra_ranges: it.extra_ranges,
                        gen_start: it.gen_start,
                        ttl_ms: it.ttl_ms,
                        target_total: it.target_total,
                        session_id: it.session_id,
                        used_units: it.used_units,
                        session_ttl_ms: it.session_ttl_ms,
                        ext_count: it.ext_count,
                    });
                }
                BatchItems::Many(out)
            }
        };
        entries.push(CompactCommitEntry { items });
        waiters.push(p.on_done);
        claims.push(held);
    }

    SealedBatch {
        cmd: PmCommand::CommitAllocs {
            owner_table: Arc::new(owner_table),
            entries: Arc::new(entries),
            now_ms: crate::now_unix_ms(),
        },
        waiters,
        claims,
    }
}

/// Opportunistic + pipelined group commit batcher for `PmCommand::CommitAllocs`.
/// Deduplicates `owner_id` strings into a per-batch `owner_table` before writing to Raft,
/// slashing bincode serialization size and turning per-entry state machine lookups into O(1)
/// array indexing.
#[derive(Clone)]
pub struct CommitBatcher {
    tx: mpsc::Sender<PendingCommit>,
    pub batches_committed: Arc<AtomicU64>,
    pub entries_committed: Arc<AtomicU64>,
}

impl CommitBatcher {
    pub fn spawn(
        runtime: &tokio::runtime::Handle,
        #[cfg(feature = "otel")] shard_id: usize,
        raft: PmRaft,
        max_batch_size: usize,
        max_batch_wait_us: u64,
        max_inflight_batches: usize,
        leader_hint_fn: Arc<dyn Fn() -> Option<String> + Send + Sync>,
    ) -> std::io::Result<Self> {
        let (tx, mut rx) = mpsc::channel::<PendingCommit>(65536);
        let batches_committed = Arc::new(AtomicU64::new(0));
        let entries_committed = Arc::new(AtomicU64::new(0));
        let depth = max_inflight_batches.max(1);
        let sem = Arc::new(Semaphore::new(depth));

        let (b_cnt, e_cnt) = (batches_committed.clone(), entries_committed.clone());
        let max_batch = max_batch_size.max(1);
        let wait = Duration::from_micros(max_batch_wait_us);
        let timer = if wait.is_zero() || max_batch == 1 {
            None
        } else {
            let _entered = runtime.enter();
            Some(BatchTimer::new()?)
        };

        runtime.spawn(async move {
            while let Some(first) = rx.recv().await {
                #[cfg(feature = "otel")]
                let (queued, dequeued) = (first.queued, std::time::Instant::now());
                let clock = timer.as_ref().filter(|_| {
                    should_coalesce(
                        matches!(first.entry.items, PendingItems::Many(_)),
                        depth - sem.available_permits(),
                        depth,
                        rx.len(),
                    )
                });
                let mut batch = collect_batch(&mut rx, first, max_batch, wait, clock).await;

                #[cfg(feature = "otel")]
                let collected = std::time::Instant::now();
                let Ok(permit) = sem.clone().acquire_owned().await else {
                    break;
                };
                #[cfg(feature = "otel")]
                let permitted = std::time::Instant::now();
                // A timed batch is sealed. Only opportunistic mode can absorb
                // arrivals while waiting for a replication slot.
                if clock.is_none() {
                    drain_ready(&mut rx, &mut batch, max_batch);
                }

                let raft_c = raft.clone();
                let b_c = b_cnt.clone();
                let e_c = e_cnt.clone();
                let hint_c = leader_hint_fn.clone();

                // Raft is handed each batch before the next one is formed, so batches
                // reach the log in the order they were collected. A grow needs that:
                // its target builds on the grow before it, also across two batches.
                let SealedBatch {
                    cmd,
                    waiters,
                    claims,
                } = seal(batch);
                let n_entries = waiters.len();
                #[cfg(feature = "otel")]
                let prepared = std::time::Instant::now();
                let submitted = raft_c.client_write_ff(cmd).await;

                tokio::spawn(async move {
                    let _permit = permit;
                    // Raft answers through the receiver. A dropped one means it stopped
                    // before it could apply this entry.
                    let result = match submitted {
                        Ok(answer) => match answer.await {
                            Ok(result) => result.map_err(RaftError::APIError),
                            Err(_) => Err(RaftError::Fatal(Fatal::Stopped)),
                        },
                        Err(fatal) => Err(RaftError::Fatal(fatal)),
                    };
                    #[cfg(feature = "otel")]
                    let committed = std::time::Instant::now();
                    match result {
                        Ok(write_resp) => {
                            b_c.fetch_add(1, Ordering::Relaxed);
                            e_c.fetch_add(n_entries as u64, Ordering::Relaxed);
                            if let PmResponse::Committed { overrides } = write_resp.data {
                                settle(overrides, waiters.into_iter());
                            } else {
                                for respond in waiters.into_iter() {
                                    respond(Err(BatchCommitError::RetryLater(
                                        "unexpected raft response".into(),
                                    )));
                                }
                            }
                        }
                        Err(err) => {
                            let mapped = map_raft_write_err(err, &hint_c);
                            for respond in waiters.into_iter() {
                                respond(Err(mapped.clone()));
                            }
                        }
                    }
                    // Every request has its answer; what Raft applied is all a leader may extend.
                    drop(claims);
                    #[cfg(feature = "otel")]
                    crate::otel::record(
                        "pm.commit",
                        shard_id,
                        n_entries,
                        queued,
                        &[
                            ("dequeued", dequeued),
                            ("collected", collected),
                            ("permitted", permitted),
                            ("prepared", prepared),
                            ("committed", committed),
                        ],
                    );
                });
            }
        });

        Ok(Self {
            tx,
            batches_committed,
            entries_committed,
        })
    }

    #[inline]
    pub fn try_slot(&self) -> Result<CommitSlot<'_>, mpsc::error::TrySendError<()>> {
        self.tx.try_reserve().map(CommitSlot)
    }

    pub async fn slot(&self) -> Result<CommitSlot<'_>, BatchCommitError> {
        self.tx
            .reserve()
            .await
            .map(CommitSlot)
            .map_err(|_| BatchCommitError::RetryLater("batcher closed".into()))
    }
}

pub fn map_raft_write_err(
    err: openraft::error::RaftError<
        u64,
        openraft::error::ClientWriteError<u64, crate::raft::PmNode>,
    >,
    leader_hint_fn: &Arc<dyn Fn() -> Option<String> + Send + Sync>,
) -> BatchCommitError {
    match err {
        openraft::error::RaftError::APIError(
            openraft::error::ClientWriteError::ForwardToLeader(fwd),
        ) => {
            let hint = fwd
                .leader_node
                .map(|n| n.client_addr)
                .or_else(|| leader_hint_fn());
            BatchCommitError::NotLeader(hint)
        }
        other => BatchCommitError::RetryLater(other.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn full_queue_preserves_the_entry_and_callback_until_a_slot_opens() {
        let (tx, mut rx) = mpsc::channel(1);
        let batcher = CommitBatcher {
            tx,
            batches_committed: Arc::new(AtomicU64::new(0)),
            entries_committed: Arc::new(AtomicU64::new(0)),
        };
        let entry = |owner: String| PendingAllocEntry {
            items: PendingItems::One(PendingAllocItem {
                session_id: owner.clone(),
                owner_id: owner,
                group_id: 0,
                range_start: 0,
                range_end: 1,
                extra_ranges: Vec::new(),
                gen_start: 0,
                ttl_ms: 0,
                target_total: 1,
                used_units: 0,
                session_ttl_ms: 0,
                ext_count: 1,
            }),
            claims: Claims::default(),
        };
        fn owner(queued: &PendingCommit) -> &str {
            match &queued.entry.items {
                PendingItems::One(it) => it.owner_id.as_str(),
                PendingItems::Many(_) => "",
            }
        }
        batcher
            .try_slot()
            .unwrap()
            .submit(entry("first".into()), Box::new(|_| {}));
        assert!(matches!(
            batcher.try_slot(),
            Err(mpsc::error::TrySendError::Full(_))
        ));
        let (done, reply) = tokio::sync::oneshot::channel();
        let submit = async {
            batcher.slot().await.unwrap().submit(
                entry("second".into()),
                Box::new(move |res| {
                    done.send(res.is_ok()).unwrap();
                }),
            );
        };
        tokio::pin!(submit);
        assert!(futures::poll!(&mut submit).is_pending());
        assert_eq!(owner(&rx.try_recv().unwrap()), "first");
        submit.await;
        let commit = rx.try_recv().unwrap();
        assert_eq!(owner(&commit), "second");
        (commit.on_done)(Ok(None));
        assert!(reply.await.unwrap());
        assert!(rx.try_recv().is_err());
        rx.close();
        assert!(matches!(
            batcher.try_slot(),
            Err(mpsc::error::TrySendError::Closed(_))
        ));
        assert!(matches!(
            batcher.slot().await,
            Err(BatchCommitError::RetryLater(_))
        ));
    }

    #[test]
    fn settle_answers_only_what_raft_did_not_apply() {
        let refused = OwnerMismatch {
            owner: "c".into(),
            server_total: 1,
            target_total: 3,
        };
        let overrides = vec![
            (
                0,
                EntryOutcome::Replayed(AllocReplay::One(LastAlloc::from_ranges(0, &[(0, 1)], 1, 1))),
            ),
            (2, EntryOutcome::Rejected(refused)),
        ];
        type Answer = (&'static str, CommitWaitResult);
        let waiter = |tx: &mpsc::UnboundedSender<Answer>, name: &'static str| {
            let tx = tx.clone();
            Box::new(move |res| {
                tx.send((name, res)).unwrap();
            }) as CommitCallback
        };
        let (tx, mut rx) = mpsc::unbounded_channel::<Answer>();
        settle(
            overrides,
            [
                waiter(&tx, "a"),
                waiter(&tx, "b"),
                waiter(&tx, "c"),
                waiter(&tx, "d"),
            ]
            .into_iter(),
        );
        drop(tx);
        let answers: Vec<(&str, String)> = std::iter::from_fn(|| rx.try_recv().ok())
            .map(|(name, res)| {
                let answer = match res {
                    Ok(None) => "applied".to_owned(),
                    Ok(Some(replay)) => format!("replayed {:?}", replay.as_slice()[0]),
                    Err(err) => err.to_string(),
                };
                (name, answer)
            })
            .collect();
        assert_eq!(
            answers,
            [
                (
                    "a",
                    "replayed LastAlloc { group_id: 0, range_start: 0, range_end: 1, extra_ranges: [], gen_start: 1, ext_count: 1 }".to_owned(),
                ),
                ("b", "applied".to_owned()),
                ("c", "owner \"c\": server total 1, request targets 3".to_owned()),
                ("d", "applied".to_owned()),
            ]
        );
        // No override: every request is answered without a lookup.
        let (tx, mut rx) = mpsc::unbounded_channel::<Answer>();
        settle(Vec::new(), [waiter(&tx, "e"), waiter(&tx, "f")].into_iter());
        drop(tx);
        let applied = std::iter::from_fn(|| rx.try_recv().ok())
            .filter(|(_, res)| res.is_ok())
            .count();
        assert_eq!(applied, 2);
    }

    #[test]
    fn adaptive_wait_only_coalesces_busy_multi_item_requests() {
        assert!(!should_coalesce(false, 1, 2, 0));
        assert!(!should_coalesce(true, 0, 2, 0));
        assert!(should_coalesce(true, 1, 2, 0));
        assert!(should_coalesce(true, 0, 2, 1));
        assert!(!should_coalesce(true, 2, 2, 0));
        assert!(!should_coalesce(true, 1, 2, COALESCE_TARGET - 1));
    }

    #[tokio::test]
    async fn soft_target_does_not_cap_a_ready_backlog() {
        let timer = BatchTimer::new().unwrap();
        let (tx, mut rx) = mpsc::channel(32);
        for i in 1..24 {
            tx.send(i).await.unwrap();
        }
        let batch = collect_batch(&mut rx, 0, 32, Duration::from_secs(1), Some(&timer)).await;
        assert_eq!(batch, (0..24).collect::<Vec<_>>());
    }

    #[tokio::test]
    async fn full_batch_flushes_and_leaves_overflow_for_next_batch() {
        let timer = BatchTimer::new().unwrap();
        let (tx, mut rx) = mpsc::channel(8);
        let batch = collect_batch(&mut rx, 1, 3, Duration::from_secs(5), Some(&timer));
        let send = async {
            tokio::task::yield_now().await;
            for i in 2..=4 {
                tx.send(i).await.unwrap();
            }
        };
        let (result, ()) = tokio::join!(tokio::time::timeout(Duration::from_secs(1), batch), send);
        assert_eq!(result.unwrap(), [1, 2, 3]);
        assert_eq!(rx.try_recv().unwrap(), 4);
    }

    #[tokio::test]
    async fn lone_entry_expires_and_timer_can_be_reused() {
        let timer = BatchTimer::new().unwrap();
        let (_tx, mut rx) = mpsc::channel(8);
        let wait = Duration::from_millis(2);
        for i in 0..2 {
            let start = Instant::now();
            let batch = collect_batch(&mut rx, i, 4, wait, Some(&timer));
            let result = tokio::time::timeout(Duration::from_secs(1), batch)
                .await
                .unwrap();
            assert_eq!(result, [i]);
            assert!(start.elapsed() >= wait);
        }
    }

    #[tokio::test]
    async fn zero_wait_and_channel_close_flush_partial_batches() {
        let (tx, mut rx) = mpsc::channel(8);
        tx.send(2).await.unwrap();
        let ready = collect_batch(&mut rx, 1, 4, Duration::ZERO, None).await;
        assert_eq!(ready, [1, 2]);
        drop(tx);
        let timer = BatchTimer::new().unwrap();
        let batch = collect_batch(&mut rx, 3, 4, Duration::from_secs(5), Some(&timer));
        let partial = tokio::time::timeout(Duration::from_secs(1), batch)
            .await
            .unwrap();
        assert_eq!(partial, [3]);
    }
}

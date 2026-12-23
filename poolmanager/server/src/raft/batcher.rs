use std::collections::HashMap;
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc,
};
use std::time::{Duration, Instant};

use thiserror::Error;
use tokio::sync::{mpsc, oneshot, Semaphore};

use crate::raft::{
    state_machine::{
        BatchItems, CompactBatchItem, CompactCommitEntry, DedupEntry, PmCommand, PmResponse,
    },
    PmRaft,
};

#[derive(Debug, Clone, Error)]
pub enum BatchCommitError {
    #[error("not leader (hint: {0:?})")]
    NotLeader(Option<String>),
    #[error("retry later: {0}")]
    RetryLater(String),
}

/// Caller-side item submitted into `CommitBatcher` before batch-level session interning.
pub struct PendingAllocItem {
    pub session_id: String,
    pub group_id: u32,
    pub range_start: u64,
    pub range_end: u64,
    pub extra_ranges: Vec<(u64, u64)>,
    pub gen_start: u64,
    pub ttl_ms: u64,
}

pub enum PendingItems {
    One(PendingAllocItem),
    Many(Vec<PendingAllocItem>),
}

pub struct PendingAllocEntry {
    pub client_hash: u64,
    pub req_id: u64,
    pub items: PendingItems,
}

/// On commit success: `None` means the caller's newly allocated items were committed as-is
/// (zero-clone fast path); `Some(DedupEntry)` means `(client_hash, req_id)` hit dedup and the
/// caller must return the previously committed extents instead.
pub type CommitWaitResult = Result<Option<DedupEntry>, BatchCommitError>;

pub enum CommitResponder {
    Oneshot(oneshot::Sender<CommitWaitResult>),
    Direct(Box<dyn FnOnce(CommitWaitResult) + Send>),
}

impl CommitResponder {
    #[inline]
    fn respond(self, res: CommitWaitResult) {
        match self {
            CommitResponder::Oneshot(tx) => {
                let _ = tx.send(res);
            }
            CommitResponder::Direct(cb) => cb(res),
        }
    }
}

struct PendingCommit {
    #[cfg(feature = "otel")]
    queued: std::time::Instant,
    entry: PendingAllocEntry,
    resp_tx: Option<CommitResponder>,
}

#[inline]
fn intern_session(
    name: String,
    map: &mut HashMap<String, u32>,
    table: &mut Vec<String>,
) -> u32 {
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

/// Opportunistic + pipelined group commit batcher for `PmCommand::CommitAllocs`.
/// Deduplicates `session_id` strings into a per-batch `session_table` before writing to Raft,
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

                tokio::spawn(async move {
                    let _permit = permit;
                    let n_entries = batch.len();
                    // The only item in a singleton command always uses index 0.
                    // Move its session name directly into the table.
                    let singleton =
                        n_entries == 1 && matches!(batch[0].entry.items, PendingItems::One(_));
                    let mut sess_map = if singleton {
                        HashMap::new()
                    } else {
                        HashMap::with_capacity(n_entries.min(64))
                    };
                    let mut session_table: Vec<String> = Vec::with_capacity(n_entries.min(64));
                    let mut entries = Vec::with_capacity(n_entries);
                    let mut waiters = smallvec::SmallVec::<[_; 1]>::with_capacity(n_entries);

                    for p in batch {
                        let items = match p.entry.items {
                            PendingItems::One(it) => {
                                let sidx = if singleton {
                                    session_table.push(it.session_id);
                                    0
                                } else {
                                    intern_session(it.session_id, &mut sess_map, &mut session_table)
                                };
                                BatchItems::One(CompactBatchItem {
                                    session_idx: sidx,
                                    group_id: it.group_id,
                                    range_start: it.range_start,
                                    range_end: it.range_end,
                                    extra_ranges: it.extra_ranges,
                                    gen_start: it.gen_start,
                                    ttl_ms: it.ttl_ms,
                                })
                            }
                            PendingItems::Many(vec) => {
                                let mut out = Vec::with_capacity(vec.len());
                                for it in vec {
                                    let sidx = intern_session(
                                        it.session_id,
                                        &mut sess_map,
                                        &mut session_table,
                                    );
                                    out.push(CompactBatchItem {
                                        session_idx: sidx,
                                        group_id: it.group_id,
                                        range_start: it.range_start,
                                        range_end: it.range_end,
                                        extra_ranges: it.extra_ranges,
                                        gen_start: it.gen_start,
                                        ttl_ms: it.ttl_ms,
                                    });
                                }
                                BatchItems::Many(out)
                            }
                        };
                        entries.push(CompactCommitEntry {
                            client_hash: p.entry.client_hash,
                            req_id: p.entry.req_id,
                            items,
                        });
                        waiters.push(p.resp_tx);
                    }

                    let cmd = PmCommand::CommitAllocs {
                        session_table: Arc::new(session_table),
                        entries: Arc::new(entries),
                        now_ms: crate::now_unix_ms(),
                    };
                    #[cfg(feature = "otel")]
                    let prepared = std::time::Instant::now();
                    let result = raft_c.client_write(cmd).await;
                    #[cfg(feature = "otel")]
                    let committed = std::time::Instant::now();
                    match result {
                        Ok(write_resp) => {
                            b_c.fetch_add(1, Ordering::Relaxed);
                            e_c.fetch_add(n_entries as u64, Ordering::Relaxed);
                            if let PmResponse::Committed { dedup_overrides } = write_resp.data {
                                if dedup_overrides.is_empty() {
                                    // Fast path (99.9999%): zero overrides, respond directly.
                                    for w in waiters.into_iter().flatten() {
                                        w.respond(Ok(None));
                                    }
                                } else {
                                    let mut ov_map: HashMap<usize, DedupEntry> = dedup_overrides
                                        .into_iter()
                                        .map(|(idx, val)| (idx as usize, val))
                                        .collect();
                                    for (idx, w) in waiters.into_iter().enumerate() {
                                        if let Some(r) = w {
                                            r.respond(Ok(ov_map.remove(&idx)));
                                        }
                                    }
                                }
                            } else {
                                for w in waiters.into_iter().flatten() {
                                    w.respond(Err(BatchCommitError::RetryLater(
                                        "unexpected raft response".into(),
                                    )));
                                }
                            }
                        }
                        Err(err) => {
                            let mapped = map_raft_write_err(err, &hint_c);
                            for w in waiters.into_iter().flatten() {
                                w.respond(Err(mapped.clone()));
                            }
                        }
                    }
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

    pub async fn submit_sync(&self, entry: PendingAllocEntry) -> CommitWaitResult {
        let (resp_tx, resp_rx) = oneshot::channel();
        self.tx
            .send(PendingCommit {
                #[cfg(feature = "otel")]
                queued: std::time::Instant::now(),
                entry,
                resp_tx: Some(CommitResponder::Oneshot(resp_tx)),
            })
            .await
            .map_err(|_| BatchCommitError::RetryLater("batcher closed".into()))?;
        resp_rx
            .await
            .map_err(|_| BatchCommitError::RetryLater("batcher dropped waiter".into()))?
    }

    /// Non-blocking zero-spawn Mode A submission with direct completion callback.
    /// Returns `Err(())` only if the 65K batcher queue is full (caller falls back to async path).
    #[inline]
    pub fn try_submit_direct<F>(&self, entry: PendingAllocEntry, on_done: F) -> Result<(), ()>
    where
        F: FnOnce(CommitWaitResult) + Send + 'static,
    {
        self.tx
            .try_send(PendingCommit {
                #[cfg(feature = "otel")]
                queued: std::time::Instant::now(),
                entry,
                resp_tx: Some(CommitResponder::Direct(Box::new(on_done))),
            })
            .map_err(|_| ())
    }

    #[inline]
    pub fn submit_async(&self, entry: PendingAllocEntry) {
        let _ = self.tx.try_send(PendingCommit {
            #[cfg(feature = "otel")]
            queued: std::time::Instant::now(),
            entry,
            resp_tx: None,
        });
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

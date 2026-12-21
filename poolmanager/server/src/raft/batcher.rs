use std::collections::HashMap;
use std::sync::{
    atomic::{AtomicU64, AtomicUsize, Ordering},
    Arc,
};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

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
        raft: PmRaft,
        max_batch_size: usize,
        max_batch_wait_us: u64,
        max_inflight_batches: usize,
        leader_hint_fn: Arc<dyn Fn() -> Option<String> + Send + Sync>,
    ) -> Self {
        let (tx, mut rx) = mpsc::channel::<PendingCommit>(65536);
        let batches_committed = Arc::new(AtomicU64::new(0));
        let entries_committed = Arc::new(AtomicU64::new(0));
        let inflight_cnt = Arc::new(AtomicUsize::new(0));
        let sem = Arc::new(Semaphore::new(max_inflight_batches.max(1)));

        let (b_cnt, e_cnt) = (batches_committed.clone(), entries_committed.clone());
        let max_batch = max_batch_size.max(1);
        let wait_dur = Duration::from_micros(max_batch_wait_us);

        tokio::spawn(async move {
            while let Some(first) = rx.recv().await {
                let mut batch = Vec::with_capacity(max_batch.min(512));
                batch.push(first);

                while batch.len() < max_batch {
                    match rx.try_recv() {
                        Ok(item) => batch.push(item),
                        Err(_) => break,
                    }
                }

                if !wait_dur.is_zero()
                    && batch.len() < max_batch
                    && inflight_cnt.load(Ordering::Relaxed) > 0
                {
                    let deadline = tokio::time::Instant::now() + wait_dur;
                    while batch.len() < max_batch {
                        match tokio::time::timeout_at(deadline, rx.recv()).await {
                            Ok(Some(item)) => {
                                batch.push(item);
                                while batch.len() < max_batch {
                                    match rx.try_recv() {
                                        Ok(more) => batch.push(more),
                                        Err(_) => break,
                                    }
                                }
                            }
                            _ => break,
                        }
                    }
                }

                let Ok(permit) = sem.clone().acquire_owned().await else {
                    break;
                };
                inflight_cnt.fetch_add(1, Ordering::Relaxed);

                let raft_c = raft.clone();
                let b_c = b_cnt.clone();
                let e_c = e_cnt.clone();
                let inflight_c = inflight_cnt.clone();
                let hint_c = leader_hint_fn.clone();

                tokio::spawn(async move {
                    let _permit = permit;
                    let n_entries = batch.len();
                    let mut sess_map: HashMap<String, u32> = HashMap::with_capacity(64);
                    let mut session_table: Vec<String> = Vec::with_capacity(64);
                    let mut entries = Vec::with_capacity(n_entries);
                    let mut waiters = Vec::with_capacity(n_entries);

                    for p in batch {
                        let items = match p.entry.items {
                            PendingItems::One(it) => {
                                let sidx =
                                    intern_session(it.session_id, &mut sess_map, &mut session_table);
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

                    let now_ms = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map(|d| d.as_millis() as u64)
                        .unwrap_or(0);

                    let cmd = PmCommand::CommitAllocs {
                        session_table,
                        entries,
                        now_ms,
                    };
                    match raft_c.client_write(cmd).await {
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
                    inflight_c.fetch_sub(1, Ordering::Relaxed);
                });
            }
        });

        Self {
            tx,
            batches_committed,
            entries_committed,
        }
    }

    pub async fn submit_sync(&self, entry: PendingAllocEntry) -> CommitWaitResult {
        let (resp_tx, resp_rx) = oneshot::channel();
        self.tx
            .send(PendingCommit {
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
                entry,
                resp_tx: Some(CommitResponder::Direct(Box::new(on_done))),
            })
            .map_err(|_| ())
    }

    #[inline]
    pub fn submit_async(&self, entry: PendingAllocEntry) {
        let _ = self.tx.try_send(PendingCommit {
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

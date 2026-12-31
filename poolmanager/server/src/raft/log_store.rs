use std::collections::BTreeMap;
use std::fmt::Debug;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::ops::RangeBounds;
use std::path::{Path, PathBuf};
use std::sync::{mpsc as std_mpsc, Arc, RwLock};

use openraft::{
    storage::{LogFlushed, LogState, RaftLogReader, RaftLogStorage},
    AnyError, Entry, LogId, OptionalSend, StorageError, StorageIOError, Vote,
};
use serde::Serialize;
use tokio::sync::oneshot;
use twox_hash::XxHash3_64;

use crate::raft::TypeConfig;

const REC_APPEND: u8 = 0xA5; // Session/Unit command encoding.
const REC_TRUNCATE: u8 = 0xA2;
const REC_PURGE: u8 = 0xA3;
const REC_COMMITTED: u8 = 0xA4;
const REC_HDR_LEN: usize = 13; // 8B xxh3_64 + 1B magic + 4B len

pub const DEFAULT_WAL_SEGMENT_BYTES: u64 = 64 * 1024 * 1024; // 64 MB

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WalSyncMode {
    /// Flush to OS page cache only (no `fdatasync`).
    None,
    /// Group-commit `fdatasync` (`File::sync_data`) per drained WAL batch (default for `--data-dir`).
    Data,
}

/// Encode a WAL record in a single allocation:
/// `[xxh3_64 (8B LE) | magic (1B) | len (4B LE) | payload (len B)]`.
/// `xxh3_64` covers `magic + len + payload` in one contiguous SIMD pass.
#[inline]
fn encode_wal_record<T: Serialize>(magic: u8, value: &T) -> Result<Vec<u8>, bincode::Error> {
    let payload_len = bincode::serialized_size(value)? as usize;
    let mut buf = Vec::with_capacity(REC_HDR_LEN + payload_len);
    buf.resize(REC_HDR_LEN, 0);
    bincode::serialize_into(&mut buf, value)?;
    let len = (buf.len() - REC_HDR_LEN) as u32;
    buf[8] = magic;
    buf[9..13].copy_from_slice(&len.to_le_bytes());
    let hash = XxHash3_64::oneshot(&buf[8..]);
    buf[0..8].copy_from_slice(&hash.to_le_bytes());
    Ok(buf)
}

fn wal_seg_path(dir: &Path, seq: u64) -> PathBuf {
    dir.join(format!("wal-{seq:06}.log"))
}

fn parse_wal_seq(file_name: &str) -> Option<u64> {
    let rest = file_name.strip_prefix("wal-")?.strip_suffix(".log")?;
    rest.parse().ok()
}

fn atomic_write_file(dir: &Path, name: &str, bytes: &[u8], sync: bool) -> io::Result<()> {
    let tmp = dir.join(format!("{name}.tmp"));
    let dst = dir.join(name);
    {
        let mut f = File::create(&tmp)?;
        f.write_all(bytes)?;
        if sync {
            f.sync_data()?;
        }
    }
    fs::rename(&tmp, &dst)?;
    Ok(())
}

enum WalOp {
    Append {
        frame: Vec<u8>,
        max_idx: u64,
        callback: LogFlushed<TypeConfig>,
    },
    SyncWrite {
        frame: Vec<u8>,
        purge_upto: Option<u64>,
        done: oneshot::Sender<io::Result<()>>,
    },
    SaveVote {
        bytes: Vec<u8>,
        done: oneshot::Sender<io::Result<()>>,
    },
}

struct WalWriterState {
    dir: PathBuf,
    sync_mode: WalSyncMode,
    segment_bytes: u64,
    active_seq: u64,
    active_file: File,
    active_size: u64,
    active_max_idx: u64,
    /// Closed segments `(seq, max_log_index_in_segment)` eligible for deletion upon `purge()`.
    closed_segments: Vec<(u64, u64)>,
}

impl WalWriterState {
    fn maybe_roll(&mut self) -> io::Result<()> {
        if self.active_size < self.segment_bytes {
            return Ok(());
        }
        self.closed_segments
            .push((self.active_seq, self.active_max_idx));
        self.active_seq += 1;
        let path = wal_seg_path(&self.dir, self.active_seq);
        self.active_file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)?;
        self.active_size = 0;
        self.active_max_idx = 0;
        Ok(())
    }

    fn delete_purged_segments(&mut self, purge_upto: u64) {
        let mut kept = Vec::with_capacity(self.closed_segments.len());
        for &(seq, max_idx) in &self.closed_segments {
            if max_idx <= purge_upto {
                let _ = fs::remove_file(wal_seg_path(&self.dir, seq));
            } else {
                kept.push((seq, max_idx));
            }
        }
        self.closed_segments = kept;
    }

    fn run_loop(mut self, rx: std_mpsc::Receiver<WalOp>) {
        let mut write_buf = Vec::with_capacity(1024 * 1024);
        let mut append_cbs: Vec<LogFlushed<TypeConfig>> = Vec::with_capacity(32);
        let mut sync_waiters: Vec<oneshot::Sender<io::Result<()>>> = Vec::with_capacity(8);

        while let Ok(first) = rx.recv() {
            write_buf.clear();
            append_cbs.clear();
            sync_waiters.clear();
            let mut max_purge_upto: Option<u64> = None;
            let mut vote_ops: Vec<(Vec<u8>, oneshot::Sender<io::Result<()>>)> = Vec::new();

            let mut collect = |op: WalOp| match op {
                WalOp::Append {
                    frame,
                    max_idx,
                    callback,
                } => {
                    write_buf.extend_from_slice(&frame);
                    if max_idx > self.active_max_idx {
                        self.active_max_idx = max_idx;
                    }
                    append_cbs.push(callback);
                }
                WalOp::SyncWrite {
                    frame,
                    purge_upto,
                    done,
                } => {
                    write_buf.extend_from_slice(&frame);
                    if let Some(p) = purge_upto {
                        max_purge_upto = Some(max_purge_upto.map_or(p, |cur| cur.max(p)));
                    }
                    sync_waiters.push(done);
                }
                WalOp::SaveVote { bytes, done } => {
                    vote_ops.push((bytes, done));
                }
            };

            collect(first);
            while let Ok(more) = rx.try_recv() {
                collect(more);
            }

            // 1. Handle vote persistence first (atomic rename + sync).
            for (bytes, done) in vote_ops {
                let res = atomic_write_file(
                    &self.dir,
                    "vote.bin",
                    &bytes,
                    self.sync_mode == WalSyncMode::Data,
                );
                let _ = done.send(res);
            }

            // 2. Single combined write + group-commit `fdatasync` for all drained WAL records.
            if !write_buf.is_empty() {
                let io_res = self
                    .active_file
                    .write_all(&write_buf)
                    .and_then(|_| {
                        if self.sync_mode == WalSyncMode::Data {
                            self.active_file.sync_data()
                        } else {
                            self.active_file.flush()
                        }
                    });

                match io_res {
                    Ok(()) => {
                        self.active_size += write_buf.len() as u64;
                        for cb in append_cbs.drain(..) {
                            cb.log_io_completed(Ok(()));
                        }
                        for tx in sync_waiters.drain(..) {
                            let _ = tx.send(Ok(()));
                        }
                        if let Some(p) = max_purge_upto {
                            self.delete_purged_segments(p);
                        }
                        let _ = self.maybe_roll();
                    }
                    Err(e) => {
                        let msg = e.to_string();
                        for cb in append_cbs.drain(..) {
                            cb.log_io_completed(Err(io::Error::new(e.kind(), msg.clone())));
                        }
                        for tx in sync_waiters.drain(..) {
                            let _ = tx.send(Err(io::Error::new(e.kind(), msg.clone())));
                        }
                    }
                }
            }
        }
    }
}

#[derive(Default)]
struct LogInner {
    vote: Option<Vote<u64>>,
    committed: Option<LogId<u64>>,
    last_purged_log_id: Option<LogId<u64>>,
    logs: BTreeMap<u64, Entry<TypeConfig>>,
}

/// Hybrid P1 (in-memory) / P2 (persistent segmented WAL with async group-commit `fdatasync`)
/// OpenRaft `storage-v2` log store.
#[derive(Clone)]
pub struct PmLogStore {
    inner: Arc<RwLock<LogInner>>,
    wal_tx: Option<std_mpsc::Sender<WalOp>>,
}

impl PmLogStore {
    pub fn new_memory() -> Self {
        Self {
            inner: Arc::new(RwLock::new(LogInner::default())),
            wal_tx: None,
        }
    }

    pub fn open(
        data_dir: Option<PathBuf>,
        sync_mode: WalSyncMode,
        segment_bytes: u64,
    ) -> io::Result<Self> {
        let Some(dir) = data_dir else {
            return Ok(Self::new_memory());
        };
        fs::create_dir_all(&dir)?;

        let mut inner = LogInner::default();

        // 1. Load vote.bin if present.
        let vote_path = dir.join("vote.bin");
        if vote_path.exists() {
            let raw = fs::read(&vote_path)?;
            if !raw.is_empty() {
                inner.vote = bincode::deserialize(&raw)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            }
        }

        // 2. Discover and replay all WAL segments in ascending sequence order.
        let mut segs: Vec<(u64, PathBuf)> = Vec::new();
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            if let Some(name) = entry.file_name().to_str() {
                if let Some(seq) = parse_wal_seq(name) {
                    segs.push((seq, entry.path()));
                }
            }
        }
        segs.sort_by_key(|(seq, _)| *seq);

        let mut closed_segments: Vec<(u64, u64)> = Vec::new();
        let mut active_seq = 1u64;
        let mut active_size = 0u64;
        let mut active_max_idx = 0u64;
        let total_segs = segs.len();
        let mut replayed_entries = 0u64;

        for (i, (seq, path)) in segs.iter().enumerate() {
            let is_last = i + 1 == total_segs;
            let mut file = OpenOptions::new().read(true).write(true).open(path)?;
            let mut raw = Vec::new();
            file.read_to_end(&mut raw)?;

            let mut offset = 0usize;
            let mut seg_max_idx = 0u64;
            let mut truncated_tail = false;

            while offset + REC_HDR_LEN <= raw.len() {
                // Cannot panic: loop guard guarantees `offset + REC_HDR_LEN` (13 bytes) <= `raw.len()`, matching 8- and 4-byte slices.
                let expected_hash =
                    u64::from_le_bytes(raw[offset..offset + 8].try_into().unwrap());
                let magic = raw[offset + 8];
                let len = u32::from_le_bytes(raw[offset + 9..offset + 13].try_into().unwrap())
                    as usize;
                let end = offset + REC_HDR_LEN + len;
                if end > raw.len() {
                    truncated_tail = true;
                    break;
                }
                if XxHash3_64::oneshot(&raw[offset + 8..end]) != expected_hash {
                    truncated_tail = true;
                    break;
                }
                let payload = &raw[offset + REC_HDR_LEN..end];

                match magic {
                    0xA1 => return Err(io::Error::new(io::ErrorKind::InvalidData,
                        "pre-session PM WAL format; use a new empty data directory")),
                    REC_APPEND => {
                        let Ok(entries) = bincode::deserialize::<Vec<Entry<TypeConfig>>>(payload)
                        else {
                            truncated_tail = true;
                            break;
                        };
                        for e in entries {
                            if e.log_id.index > seg_max_idx {
                                seg_max_idx = e.log_id.index;
                            }
                            inner.logs.insert(e.log_id.index, e);
                            replayed_entries += 1;
                        }
                    }
                    REC_TRUNCATE => {
                        let Ok(log_id) = bincode::deserialize::<LogId<u64>>(payload) else {
                            truncated_tail = true;
                            break;
                        };
                        let keys: Vec<u64> =
                            inner.logs.range(log_id.index..).map(|(&k, _)| k).collect();
                        for k in keys {
                            inner.logs.remove(&k);
                        }
                    }
                    REC_PURGE => {
                        let Ok(log_id) = bincode::deserialize::<LogId<u64>>(payload) else {
                            truncated_tail = true;
                            break;
                        };
                        inner.last_purged_log_id = Some(log_id);
                        let keys: Vec<u64> =
                            inner.logs.range(..=log_id.index).map(|(&k, _)| k).collect();
                        for k in keys {
                            inner.logs.remove(&k);
                        }
                    }
                    REC_COMMITTED => {
                        let Ok(cid) = bincode::deserialize::<Option<LogId<u64>>>(payload) else {
                            truncated_tail = true;
                            break;
                        };
                        inner.committed = cid;
                    }
                    _ => {
                        truncated_tail = true;
                        break;
                    }
                }
                offset = end;
            }

            if offset < raw.len() {
                truncated_tail = true;
            }
            if truncated_tail {
                eprintln!(
                    "[pm_wal] truncating torn tail in {} from {} -> {} bytes",
                    path.display(),
                    raw.len(),
                    offset
                );
                file.set_len(offset as u64)?;
                file.sync_data()?;
            }

            if is_last {
                active_seq = *seq;
                active_size = offset as u64;
                active_max_idx = seg_max_idx;
            } else {
                closed_segments.push((*seq, seg_max_idx));
            }
        }

        let active_path = wal_seg_path(&dir, active_seq);
        let mut active_file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&active_path)?;
        active_file.seek(SeekFrom::End(0))?;

        println!(
            "[pm_wal] opened dir={} sync={:?} segs={} active_seq={} replayed={} live_logs={} vote={:?}",
            dir.display(),
            sync_mode,
            total_segs,
            active_seq,
            replayed_entries,
            inner.logs.len(),
            inner.vote
        );

        let (tx, rx) = std_mpsc::channel::<WalOp>();
        let writer = WalWriterState {
            dir,
            sync_mode,
            segment_bytes: segment_bytes.max(1024 * 1024),
            active_seq,
            active_file,
            active_size,
            active_max_idx,
            closed_segments,
        };
        std::thread::Builder::new()
            .name("pm-wal-writer".to_string())
            .spawn(move || writer.run_loop(rx))?;

        Ok(Self {
            inner: Arc::new(RwLock::new(inner)),
            wal_tx: Some(tx),
        })
    }
}

impl RaftLogReader<TypeConfig> for PmLogStore {
    async fn try_get_log_entries<RB: RangeBounds<u64> + Clone + Debug + OptionalSend>(
        &mut self,
        range: RB,
    ) -> Result<Vec<Entry<TypeConfig>>, StorageError<u64>> {
        // Cannot panic: `inner` RwLock critical sections only mutate `BTreeMap`/scalar fields and never panic.
        let guard = self.inner.read().unwrap();
        let entries = guard.logs.range(range).map(|(_, e)| e.clone()).collect();
        Ok(entries)
    }
}

impl RaftLogStorage<TypeConfig> for PmLogStore {
    type LogReader = Self;

    async fn get_log_state(&mut self) -> Result<LogState<TypeConfig>, StorageError<u64>> {
        // Cannot panic: `inner` RwLock critical sections never panic, so the lock is never poisoned.
        let guard = self.inner.read().unwrap();
        let last_log_id = guard
            .logs
            .iter()
            .next_back()
            .map(|(_, e)| e.log_id)
            .or(guard.last_purged_log_id);
        Ok(LogState {
            last_purged_log_id: guard.last_purged_log_id,
            last_log_id,
        })
    }

    async fn get_log_reader(&mut self) -> Self::LogReader {
        self.clone()
    }

    async fn save_vote(&mut self, vote: &Vote<u64>) -> Result<(), StorageError<u64>> {
        if let Some(ref tx) = self.wal_tx {
            let bytes = bincode::serialize(&Some(*vote))
                .map_err(|e| StorageIOError::write_vote(AnyError::error(e)))?;
            let (done_tx, done_rx) = oneshot::channel();
            tx.send(WalOp::SaveVote {
                bytes,
                done: done_tx,
            })
            .map_err(|e| StorageIOError::write_vote(AnyError::error(e)))?;
            done_rx
                .await
                .map_err(|e| StorageIOError::write_vote(AnyError::error(e)))?
                .map_err(|e| StorageIOError::write_vote(AnyError::error(e)))?;
        }
        // Cannot panic: `inner` RwLock critical sections never panic, so the lock is never poisoned.
        let mut guard = self.inner.write().unwrap();
        guard.vote = Some(*vote);
        Ok(())
    }

    async fn read_vote(&mut self) -> Result<Option<Vote<u64>>, StorageError<u64>> {
        // Cannot panic: `inner` RwLock critical sections never panic, so the lock is never poisoned.
        let guard = self.inner.read().unwrap();
        Ok(guard.vote)
    }

    async fn save_committed(
        &mut self,
        committed: Option<LogId<u64>>,
    ) -> Result<(), StorageError<u64>> {
        {
            // Cannot panic: `inner` RwLock critical sections never panic, so the lock is never poisoned.
            let mut guard = self.inner.write().unwrap();
            guard.committed = committed;
        }
        // Note: `committed` is persisted opportunistically via snapshots/applied state;
        // skipping an extra fsync per heartbeat keeps commit latency minimal while still
        // recording committed pointer if needed during recovery.
        Ok(())
    }

    async fn read_committed(&mut self) -> Result<Option<LogId<u64>>, StorageError<u64>> {
        // Cannot panic: `inner` RwLock critical sections never panic, so the lock is never poisoned.
        let guard = self.inner.read().unwrap();
        Ok(guard.committed)
    }

    async fn append<I>(
        &mut self,
        entries: I,
        callback: LogFlushed<TypeConfig>,
    ) -> Result<(), StorageError<u64>>
    where
        I: IntoIterator<Item = Entry<TypeConfig>> + OptionalSend,
        I::IntoIter: OptionalSend,
    {
        let vec_entries: Vec<Entry<TypeConfig>> = entries.into_iter().collect();
        let wal_frame = if self.wal_tx.is_some() {
            Some(
                encode_wal_record(REC_APPEND, &vec_entries)
                    .map_err(|e| StorageIOError::write_logs(AnyError::error(e)))?,
            )
        } else {
            None
        };

        let mut max_idx = 0u64;
        {
            // Cannot panic: `inner` RwLock critical sections never panic, so the lock is never poisoned.
            let mut guard = self.inner.write().unwrap();
            // Move entries directly into BTreeMap (zero Entry::clone!).
            for entry in vec_entries {
                let idx = entry.log_id.index;
                if idx > max_idx {
                    max_idx = idx;
                }
                guard.logs.insert(idx, entry);
            }
        }

        if let (Some(ref tx), Some(frame)) = (&self.wal_tx, wal_frame) {
            // Hand off to dedicated WAL group-commit thread; returns immediately so Raft
            // replication runs in parallel with local `fdatasync`.
            tx.send(WalOp::Append {
                frame,
                max_idx,
                callback,
            })
            .map_err(|e| StorageIOError::write_logs(AnyError::error(e)))?;
        } else {
            callback.log_io_completed(Ok(()));
        }
        Ok(())
    }

    async fn truncate(&mut self, log_id: LogId<u64>) -> Result<(), StorageError<u64>> {
        if let Some(ref tx) = self.wal_tx {
            let frame = encode_wal_record(REC_TRUNCATE, &log_id)
                .map_err(|e| StorageIOError::write_logs(AnyError::error(e)))?;
            let (done_tx, done_rx) = oneshot::channel();
            tx.send(WalOp::SyncWrite {
                frame,
                purge_upto: None,
                done: done_tx,
            })
            .map_err(|e| StorageIOError::write_logs(AnyError::error(e)))?;
            done_rx
                .await
                .map_err(|e| StorageIOError::write_logs(AnyError::error(e)))?
                .map_err(|e| StorageIOError::write_logs(AnyError::error(e)))?;
        }
        // Cannot panic: `inner` RwLock critical sections never panic, so the lock is never poisoned.
        let mut guard = self.inner.write().unwrap();
        let keys: Vec<u64> = guard.logs.range(log_id.index..).map(|(&k, _)| k).collect();
        for k in keys {
            guard.logs.remove(&k);
        }
        Ok(())
    }

    async fn purge(&mut self, log_id: LogId<u64>) -> Result<(), StorageError<u64>> {
        if let Some(ref tx) = self.wal_tx {
            let frame = encode_wal_record(REC_PURGE, &log_id)
                .map_err(|e| StorageIOError::write_logs(AnyError::error(e)))?;
            let (done_tx, done_rx) = oneshot::channel();
            tx.send(WalOp::SyncWrite {
                frame,
                purge_upto: Some(log_id.index),
                done: done_tx,
            })
            .map_err(|e| StorageIOError::write_logs(AnyError::error(e)))?;
            done_rx
                .await
                .map_err(|e| StorageIOError::write_logs(AnyError::error(e)))?
                .map_err(|e| StorageIOError::write_logs(AnyError::error(e)))?;
        }
        // WAL durability and the visible purge boundary are unchanged. Unlink
        // the prefix under the lock, then free its nested batches outside it.
        let retired = {
            // Cannot panic: `inner` RwLock critical sections never panic, so the lock is never poisoned.
            let mut guard = self.inner.write().unwrap();
            guard.last_purged_log_id = Some(log_id);
            let retained = match log_id.index.checked_add(1) {
                Some(first) => guard.logs.split_off(&first),
                None => BTreeMap::new(),
            };
            std::mem::replace(&mut guard.logs, retained)
        };
        // Bound outstanding background drops even if all shards purge at once.
        // Small or excess purges fall back to synchronous drop outside the lock.
        static DROPS: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(8);
        if retired.len() >= 256 {
            if let Ok(permit) = DROPS.try_acquire() {
                tokio::task::spawn_blocking(move || {
                    let _permit = permit;
                    drop(retired);
                });
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use openraft::{storage::RaftLogStorageExt, CommittedLeaderId, EntryPayload};

    use super::*;
    use crate::raft::state_machine::PmCommand;

    #[tokio::test]
    async fn large_purge_keeps_suffix_and_handles_max_index() {
        let mut store = PmLogStore::new_memory();
        {
            let mut guard = store.inner.write().unwrap();
            for index in (1..=300).chain([u64::MAX]) {
                let log_id = LogId::new(CommittedLeaderId::new(1, 1), index);
                guard.logs.insert(
                    index,
                    Entry {
                        log_id,
                        payload: EntryPayload::Blank,
                    },
                );
            }
        }
        let boundary = LogId::new(CommittedLeaderId::new(1, 1), 299);
        store.purge(boundary).await.unwrap();
        {
            let guard = store.inner.read().unwrap();
            assert_eq!(guard.last_purged_log_id, Some(boundary));
            assert_eq!(
                guard.logs.keys().copied().collect::<Vec<_>>(),
                [300, u64::MAX]
            );
        }
        let last = LogId::new(CommittedLeaderId::new(1, 1), u64::MAX);
        store.purge(last).await.unwrap();
        assert!(store.inner.read().unwrap().logs.is_empty());
    }

    #[tokio::test]
    async fn wal_persist_replay_truncate_purge_and_torn_tail() {
        let dir = std::env::temp_dir().join(format!(
            "pm_wal_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);

        {
            let mut store = PmLogStore::open(
                Some(dir.clone()),
                WalSyncMode::Data,
                DEFAULT_WAL_SEGMENT_BYTES,
            )
            .unwrap();

            let vote = Vote::new(3, 2);
            store.save_vote(&vote).await.unwrap();

            let entries: Vec<Entry<TypeConfig>> = (1..=5)
                .map(|i| Entry {
                    log_id: LogId::new(CommittedLeaderId::new(3, 2), i),
                    payload: EntryPayload::Normal(PmCommand::UpdateLayout {
                        add_groups: vec![],
                        reason: format!("v{i}"),
                    }),
                })
                .collect();
            store.blocking_append(entries).await.unwrap();

            // Truncate from index 4 inclusive -> leaves 1, 2, 3.
            store
                .truncate(LogId::new(CommittedLeaderId::new(3, 2), 4))
                .await
                .unwrap();

            // Purge index 1 -> leaves 2, 3.
            store
                .purge(LogId::new(CommittedLeaderId::new(3, 2), 1))
                .await
                .unwrap();
        }

        // Simulate a torn write at the tail of wal-000001.log.
        {
            let mut f = OpenOptions::new()
                .append(true)
                .open(wal_seg_path(&dir, 1))
                .unwrap();
            f.write_all(&[REC_APPEND, 0x10, 0x00, 0x00, 0x00, 0xDE, 0xAD])
                .unwrap();
            f.sync_data().unwrap();
        }

        // Reopen and verify exact recovery + torn tail cleaned.
        {
            let mut store = PmLogStore::open(
                Some(dir.clone()),
                WalSyncMode::Data,
                DEFAULT_WAL_SEGMENT_BYTES,
            )
            .unwrap();

            assert_eq!(store.read_vote().await.unwrap(), Some(Vote::new(3, 2)));
            let st = store.get_log_state().await.unwrap();
            assert_eq!(st.last_purged_log_id.unwrap().index, 1);
            assert_eq!(st.last_log_id.unwrap().index, 3);
            let logs = store.try_get_log_entries(1..=10).await.unwrap();
            assert_eq!(logs.len(), 2);
            assert_eq!(logs[0].log_id.index, 2);
            assert_eq!(logs[1].log_id.index, 3);
        }

        let _ = fs::remove_dir_all(&dir);
    }
}

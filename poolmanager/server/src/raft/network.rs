use std::io;
use std::sync::{
    atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
    Arc,
};
use std::task::{Poll, Waker};
use std::time::Duration;

use bytes::{BufMut, Bytes};
use dashmap::DashMap;
use futures::StreamExt;
use openraft::{
    error::{InstallSnapshotError, NetworkError, RPCError, RaftError, Unreachable},
    network::{RPCOption, RaftNetwork, RaftNetworkFactory},
    raft::{
        AppendEntriesRequest, AppendEntriesResponse, InstallSnapshotRequest,
        InstallSnapshotResponse, VoteRequest, VoteResponse,
    },
};
use serde::{de::DeserializeOwned, Serialize};
use thiserror::Error;
use tokio::{
    io::AsyncReadExt,
    net::{TcpListener, TcpStream},
    runtime::Handle,
    sync::{mpsc, oneshot, Mutex},
};
use tokio_util::codec::{FramedRead, FramedWrite};

use crate::raft::{PmNode, PmRaft, TypeConfig};
use pm_proto::{proto::OpCode, transport::*};
use pm_rdma::{
    accept_rdma_channel, connect_rdma_channel, PmRdmaContext, RdmaChannel, RdmaError,
    RDMA_HANDSHAKE_LEN, RDMA_HANDSHAKE_MAGIC, RDMA_RAFT_SLOT_SIZE,
};

#[derive(Debug, Error)]
enum RaftRpcError {
    #[error("raft connect timed out")]
    ConnectTimeout,
    #[error("raft RPC timed out")]
    RpcTimeout,
    #[error("raft peer writer closed")]
    WriterClosed,
    #[error("raft peer disconnected")]
    Disconnected,
    #[error("raft peer returned error frame flag")]
    ServerFlagErr,
    #[error("RDMA error: {0}")]
    Rdma(#[from] RdmaError),
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
}

type RaftRpcResult<T> = Result<T, RaftRpcError>;

const RAFT_TCP_STRIPES: usize = 4;

static RDMA_SEED_SEQ: AtomicU32 = AtomicU32::new(1);

// Serialize directly after the network-order header. A normal heartbeat,
// singleton append or acknowledgement fits in the initial allocation.
fn encode_raft_frame<T: Serialize>(
    wire_id: u64,
    op: u16,
    shard: Option<u32>,
    value: &T,
) -> bincode::Result<Bytes> {
    let mut frame = frame_buffer(if shard.is_some() { 384 } else { 64 });
    frame.put_u64(wire_id);
    frame.put_u16(op);
    frame.put_u16(0);
    if let Some(id) = shard {
        frame.put_u32(id);
    }
    bincode::serialize_into((&mut frame).writer(), value)?;
    Ok(freeze_frame(frame))
}

// Most RC requests are short lived. Keep the caller's waker and the eventual
// reply in the same preallocated slot instead of allocating a oneshot per RPC.
enum ReplyState {
    Waiting(Waker),
    Ready(PendingReply),
}

// Adjacent wire IDs often belong to different Raft workers. An old request
// (e.g. a snapshot) may outlive a full turn, so always match the complete ID.
#[repr(align(64))]
#[derive(Default)]
struct ReplySlot(std::sync::Mutex<smallvec::SmallVec<[(u64, ReplyState); 1]>>);

struct RcReplies(Box<[ReplySlot]>);

impl RcReplies {
    fn new() -> Self {
        Self((0..128).map(|_| ReplySlot::default()).collect())
    }

    fn slot(&self, id: u64) -> &ReplySlot {
        &self.0[id as usize % self.0.len()]
    }

    fn deliver(&self, id: u64, reply: PendingReply) {
        // Cannot panic: `ReplySlot` mutex only guards `Vec` operations (`wake` and `send` run outside) and is never poisoned.
        let mut entries = self.slot(id).0.lock().unwrap();
        let Some((_, state @ ReplyState::Waiting(_))) =
            entries.iter_mut().find(|(key, _)| *key == id)
        else {
            return; // Late or duplicate response.
        };
        let old = std::mem::replace(state, ReplyState::Ready(reply));
        drop(entries);
        if let ReplyState::Waiting(waker) = old {
            waker.wake();
        }
    }

    fn disconnect(&self) {
        let mut wake = Vec::new();
        for slot in &self.0 {
            // Cannot panic: `ReplySlot` mutex critical sections never panic, so the mutex is never poisoned.
            slot.0.lock().unwrap().retain(|(_, state)| match state {
                ReplyState::Ready(_) => true,
                ReplyState::Waiting(waker) => {
                    wake.push(waker.clone());
                    false
                }
            });
        }
        for waker in wake {
            waker.wake();
        }
    }

    async fn call(
        &self,
        id: u64,
        send: impl FnOnce() -> Result<(), RdmaError>,
    ) -> RaftRpcResult<PendingReply> {
        let slot = self.slot(id);
        let mut guard = ReplyGuard {
            slot,
            id,
            armed: false,
        };
        let mut submit = Some(send);
        std::future::poll_fn(|cx| {
            if let Some(send) = submit.take() {
                // Publish the actual task waker before send. A reply can race
                // the first poll, even before the send call returns.
                // Cannot panic: `ReplySlot` mutex critical sections never panic, so the mutex is never poisoned.
                slot.0
                    .lock()
                    .unwrap()
                    .push((id, ReplyState::Waiting(cx.waker().clone())));
                guard.armed = true;
                send()?;
                return Poll::Pending;
            }
            // Cannot panic: `ReplySlot` mutex critical sections never panic, so the mutex is never poisoned.
            let mut entries = slot.0.lock().unwrap();
            let Some(i) = entries.iter().position(|(key, _)| *key == id) else {
                guard.armed = false;
                return Poll::Ready(Err(RaftRpcError::Disconnected));
            };
            if let ReplyState::Waiting(waker) = &mut entries[i].1 {
                waker.clone_from(cx.waker());
                return Poll::Pending;
            }
            guard.armed = false;
            let (_, ReplyState::Ready(reply)) = entries.swap_remove(i) else {
                unreachable!()
            };
            Poll::Ready(Ok(reply))
        })
        .await
    }
}

// Cancellation, timeout and failed sends must not leave a waker in the table.
struct ReplyGuard<'a> {
    slot: &'a ReplySlot,
    id: u64,
    armed: bool,
}

impl Drop for ReplyGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            // Cannot panic: `ReplySlot` mutex critical sections never panic, so the mutex is never poisoned.
            let mut entries = self.slot.0.lock().unwrap();
            if let Some(i) = entries.iter().position(|(key, _)| *key == self.id) {
                entries.swap_remove(i);
            }
        }
    }
}

enum PeerTransport {
    Tcp {
        tx: mpsc::Sender<Bytes>,
        alive: Arc<AtomicBool>,
        pending: Arc<PendingMap>,
    },
    Rdma {
        ch: Arc<RdmaChannel>,
        pending: Arc<RcReplies>,
    },
}

/// Persistent multiplexed Raft peer connection (TCP or raw RDMA RC QP), reusing the 12B frame header.
pub struct RaftPeerConn {
    transport: PeerTransport,
    next_wire_id: AtomicU64,
}

impl Drop for RaftPeerConn {
    fn drop(&mut self) {
        if let PeerTransport::Rdma { ch, .. } = &self.transport {
            ch.close();
        }
    }
}

impl RaftPeerConn {
    async fn connect_tcp(addr: &str, timeout: Duration) -> RaftRpcResult<Arc<Self>> {
        let stream = tokio::time::timeout(timeout, TcpStream::connect(addr))
            .await
            .map_err(|_| RaftRpcError::ConnectTimeout)??;
        let _ = stream.set_nodelay(true);
        let (rd, wr) = stream.into_split();

        let (tx, rx) = mpsc::channel(WRITE_CHAN_CAP);
        let pending = Arc::new(PendingMap::with_capacity(512));
        let alive = Arc::new(AtomicBool::new(true));

        tokio::spawn(writer_loop(rx, FramedWrite::new(wr, make_codec())));

        let (pending_rd, alive_rd) = (pending.clone(), alive.clone());
        tokio::spawn(async move {
            let mut reader = FramedRead::with_capacity(rd, make_codec(), 64 * 1024);
            while let Some(Ok(mut frame)) = reader.next().await {
                let Some((wire_id, _op, flags)) = decode_header(&mut frame) else {
                    continue;
                };
                if let Some((_, resp_tx)) = pending_rd.remove(&wire_id) {
                    let _ = resp_tx.send(PendingReply::new(flags, frame.freeze()));
                }
            }
            alive_rd.store(false, Ordering::Release);
            pending_rd.clear();
        });

        Ok(Arc::new(Self {
            transport: PeerTransport::Tcp { tx, alive, pending },
            next_wire_id: AtomicU64::new(1),
        }))
    }

    async fn connect_rdma(
        rdma_ctx: Arc<PmRdmaContext>,
        addr: &str,
        timeout: Duration,
    ) -> RaftRpcResult<Arc<Self>> {
        let pending = Arc::new(RcReplies::new());
        let pending_rx = pending.clone();
        let pending_close = pending.clone();
        let seed = RDMA_SEED_SEQ.fetch_add(1, Ordering::Relaxed);

        let ch = connect_rdma_channel(
            rdma_ctx,
            addr.to_owned(),
            timeout,
            seed,
            RDMA_RAFT_SLOT_SIZE,
            "pm-raft-rdma",
            move |mut frame, _ch| {
                if frame.len() < HDR_LEN {
                    return;
                }
                // Cannot panic: `frame.len() >= HDR_LEN` (12 bytes) is checked above, matching 8- and 2-byte header slices.
                let wire_id = u64::from_be_bytes(frame[0..8].try_into().unwrap());
                let flags = u16::from_be_bytes(frame[10..12].try_into().unwrap());
                bytes::Buf::advance(&mut frame, HDR_LEN);
                pending_rx.deliver(wire_id, PendingReply::new(flags, frame));
            },
            move || {
                pending_close.disconnect();
            },
        )
        .await?;

        Ok(Arc::new(Self {
            transport: PeerTransport::Rdma { ch, pending },
            next_wire_id: AtomicU64::new(1),
        }))
    }

    #[inline]
    fn is_alive(&self) -> bool {
        match &self.transport {
            PeerTransport::Tcp { alive, .. } => alive.load(Ordering::Acquire),
            PeerTransport::Rdma { ch, .. } => ch.is_alive(),
        }
    }

    async fn call_sharded(
        &self,
        wire_id: u64,
        frame: Bytes,
        timeout: Duration,
    ) -> RaftRpcResult<PendingReply> {
        let reply = match &self.transport {
            PeerTransport::Tcp { tx, pending, .. } => {
                let (resp_tx, resp_rx) = oneshot::channel();
                pending.insert(wire_id, resp_tx);
                let mut guard = InFlightGuard::new(wire_id, pending);
                tx.send(frame)
                    .await
                    .map_err(|_| RaftRpcError::WriterClosed)?;
                let reply = tokio::time::timeout(timeout, resp_rx)
                    .await
                    .map_err(|_| RaftRpcError::RpcTimeout)?
                    .map_err(|_| RaftRpcError::Disconnected)?;
                guard.disarm();
                reply
            }
            PeerTransport::Rdma { ch, pending } => {
                tokio::time::timeout(timeout, pending.call(wire_id, || ch.send(frame)))
                    .await
                    .map_err(|_| RaftRpcError::RpcTimeout)??
            }
        };
        if (reply.flags & FLAG_ERR) != 0 {
            return Err(RaftRpcError::ServerFlagErr);
        }
        Ok(reply)
    }
}

type PeerKey = (String, usize);

/// Shared peer connection pool multiplexed across all Multi-Raft shards, with per-stripe
/// connect serialization so concurrent shards share a single TCP socket or RDMA QP per stripe.
pub struct RaftConnPool {
    conns: DashMap<PeerKey, Arc<RaftPeerConn>>,
    connect_locks: DashMap<PeerKey, Arc<Mutex<()>>>,
    rdma_ctx: Option<Arc<PmRdmaContext>>,
    stripes: usize,
}

impl RaftConnPool {
    pub fn new(rdma_ctx: Option<Arc<PmRdmaContext>>, rdma_stripes: usize) -> Arc<Self> {
        // One RC connection creates a dedicated CQ polling thread at each end.
        let stripes = if rdma_ctx.is_some() {
            rdma_stripes.max(1)
        } else {
            RAFT_TCP_STRIPES
        };
        Arc::new(Self {
            conns: DashMap::with_capacity(16),
            connect_locks: DashMap::with_capacity(16),
            rdma_ctx,
            stripes,
        })
    }

    async fn get_or_connect(
        &self,
        key: &PeerKey,
        timeout: Duration,
    ) -> RaftRpcResult<Arc<RaftPeerConn>> {
        if let Some(existing) = self.conns.get(key) {
            if existing.is_alive() {
                return Ok(existing.value().clone());
            }
        }

        let lock = self
            .connect_locks
            .entry(key.clone())
            .or_insert_with(|| Arc::new(Mutex::new(())))
            .value()
            .clone();
        let _guard = lock.lock().await;

        if let Some(existing) = self.conns.get(key) {
            if existing.is_alive() {
                return Ok(existing.value().clone());
            }
        }

        let addr = &key.0;
        let conn = match &self.rdma_ctx {
            Some(ctx) => RaftPeerConn::connect_rdma(ctx.clone(), addr, timeout).await?,
            None => RaftPeerConn::connect_tcp(addr, timeout).await?,
        };
        self.conns.insert(key.clone(), conn.clone());
        Ok(conn)
    }

    fn invalidate(&self, key: &PeerKey, failed: &Arc<RaftPeerConn>) {
        self.conns.remove_if(key, |_, cur| Arc::ptr_eq(cur, failed));
    }
}

#[derive(Clone)]
pub struct PmNetworkFactory {
    shard_id: u32,
    pool: Arc<RaftConnPool>,
}

impl PmNetworkFactory {
    pub fn new(shard_id: u32, pool: Arc<RaftConnPool>) -> Self {
        Self { shard_id, pool }
    }
}

impl RaftNetworkFactory<TypeConfig> for PmNetworkFactory {
    type Network = PmNetworkClient;

    async fn new_client(&mut self, _target: u64, node: &PmNode) -> Self::Network {
        let stripes = self.pool.stripes;
        PmNetworkClient {
            shard_id: self.shard_id,
            peer: (node.raft_addr.clone(), self.shard_id as usize % stripes),
            pool: self.pool.clone(),
        }
    }
}

pub struct PmNetworkClient {
    shard_id: u32,
    peer: PeerKey,
    pool: Arc<RaftConnPool>,
}

impl PmNetworkClient {
    async fn send_bincode<Req, Resp, E>(
        &mut self,
        op: OpCode,
        req: &Req,
        option: RPCOption,
    ) -> Result<Resp, RPCError<u64, PmNode, E>>
    where
        Req: Serialize,
        Resp: DeserializeOwned,
        E: std::error::Error + DeserializeOwned + 'static,
    {
        let timeout = option.hard_ttl().max(Duration::from_millis(50));
        let conn = self
            .pool
            .get_or_connect(&self.peer, timeout)
            .await
            .map_err(|e| RPCError::Unreachable(Unreachable::new(&e)))?;

        let wire_id = match conn.next_wire_id.fetch_add(1, Ordering::Relaxed) {
            PUSH_REQ_ID => conn.next_wire_id.fetch_add(1, Ordering::Relaxed),
            id => id,
        };
        let frame = encode_raft_frame(wire_id, op as u16, Some(self.shard_id), req)
            .map_err(|e| RPCError::Network(NetworkError::new(&e)))?;
        #[cfg(feature = "otel")]
        let (start, bytes) = (std::time::Instant::now(), frame.len() - HDR_LEN - 4);
        let reply = match conn.call_sharded(wire_id, frame, timeout).await {
            Ok(reply) => reply,
            Err(e) => {
                self.pool.invalidate(&self.peer, &conn);
                return Err(RPCError::Unreachable(Unreachable::new(&e)));
            }
        };
        #[cfg(feature = "otel")]
        if op == OpCode::OpRaftAppend && matches!(&conn.transport, PeerTransport::Rdma { .. }) {
            crate::otel::record(
                "pm.rc.wait", self.shard_id as usize, bytes, start,
                &[("delivered", reply.delivered)],
            );
        }

        let remote_res: Result<Resp, E> = bincode::deserialize(&reply.body)
            .map_err(|e| RPCError::Network(NetworkError::new(&e)))?;
        remote_res.map_err(|e| RPCError::RemoteError(openraft::error::RemoteError::new(0, e)))
    }
}

impl RaftNetwork<TypeConfig> for PmNetworkClient {
    async fn append_entries(
        &mut self,
        rpc: AppendEntriesRequest<TypeConfig>,
        option: RPCOption,
    ) -> Result<AppendEntriesResponse<u64>, RPCError<u64, PmNode, RaftError<u64>>> {
        #[cfg(feature = "otel")]
        let start = std::time::Instant::now();
        let result = self.send_bincode(OpCode::OpRaftAppend, &rpc, option).await;
        #[cfg(feature = "otel")]
        crate::otel::record(
            "pm.append_rpc",
            self.shard_id as usize,
            rpc.entries.len(),
            start,
            &[],
        );
        result
    }

    async fn install_snapshot(
        &mut self,
        rpc: InstallSnapshotRequest<TypeConfig>,
        option: RPCOption,
    ) -> Result<
        InstallSnapshotResponse<u64>,
        RPCError<u64, PmNode, RaftError<u64, InstallSnapshotError>>,
    > {
        self.send_bincode(OpCode::OpRaftInstallSnapshot, &rpc, option)
            .await
    }

    async fn vote(
        &mut self,
        rpc: VoteRequest<u64>,
        option: RPCOption,
    ) -> Result<VoteResponse<u64>, RPCError<u64, PmNode, RaftError<u64>>> {
        self.send_bincode(OpCode::OpRaftVote, &rpc, option).await
    }
}

/// Multiplexed Raft internal RPC server loop: accepts BOTH plain length-delimited TCP peers
/// and `"RDMA"`-prefixed RoCEv2 RC QP handshakes on the same `--raft-listen` port.
pub async fn serve_raft_rpc(
    listener: TcpListener,
    shards: Arc<Vec<PmRaft>>,
    rdma_ctx: Option<Arc<PmRdmaContext>>,
) -> io::Result<()> {
    let rt_handle = Handle::current();
    loop {
        let (mut stream, _) = listener.accept().await?;
        let _ = stream.set_nodelay(true);
        let shards = shards.clone();
        let rdma_ctx = rdma_ctx.clone();
        let rt_handle = rt_handle.clone();

        tokio::spawn(async move {
            let mut first4 = [0u8; 4];
            if stream.read_exact(&mut first4).await.is_err() {
                return;
            }

            if first4 == RDMA_HANDSHAKE_MAGIC {
                let Some(ctx) = rdma_ctx else {
                    eprintln!("[pm_raft] rejected RDMA peer handshake (server running in TCP mode)");
                    return;
                };
                let mut hs_buf = [0u8; RDMA_HANDSHAKE_LEN];
                hs_buf[0..4].copy_from_slice(&first4);
                if stream.read_exact(&mut hs_buf[4..]).await.is_err() {
                    return;
                }
                let Ok(std_stream) = stream.into_std() else {
                    return;
                };
                let seed = RDMA_SEED_SEQ.fetch_add(1, Ordering::Relaxed);
                let res = accept_rdma_channel(
                    ctx,
                    std_stream,
                    hs_buf,
                    seed,
                    RDMA_RAFT_SLOT_SIZE,
                    "pm-raft-rdma",
                    move |mut frame, ch| {
                        if frame.len() < HDR_LEN {
                            return;
                        }
                        // Cannot panic: `frame.len() >= HDR_LEN` (12 bytes) is checked above, matching 8- and 2-byte header slices.
                        let wire_id = u64::from_be_bytes(frame[0..8].try_into().unwrap());
                        let op = u16::from_be_bytes(frame[8..10].try_into().unwrap());
                        if frame.len() < HDR_LEN + 4 {
                            let _ = ch.send(encode_empty_frame(wire_id, op, FLAG_ERR));
                            return;
                        }
                        // Cannot panic: `frame.len() >= HDR_LEN + 4` is checked above, so the slice is 4 bytes.
                        let shard_id =
                            u32::from_be_bytes(frame[HDR_LEN..HDR_LEN + 4].try_into().unwrap())
                                as usize;
                        let Some(raft) = shards.get(shard_id).cloned() else {
                            let _ = ch.send(encode_empty_frame(wire_id, op, FLAG_ERR));
                            return;
                        };
                        bytes::Buf::advance(&mut frame, HDR_LEN + 4);
                        let body = frame;
                        let ch_reply = ch.clone();
                        #[cfg(feature = "otel")]
                        let received = std::time::Instant::now();
                        rt_handle.spawn(async move {
                            #[cfg(feature = "otel")]
                            let (running, bytes) = (std::time::Instant::now(), body.len());
                            let resp_frame = handle_raft_frame(&raft, wire_id, op, body).await;
                            #[cfg(feature = "otel")]
                            let ready = std::time::Instant::now();
                            let _ = ch_reply.send(resp_frame);
                            #[cfg(feature = "otel")]
                            if op == OpCode::OpRaftAppend as u16 {
                                crate::otel::record(
                                    "pm.rc.replica", shard_id, bytes, received,
                                    &[("running", running), ("ready", ready)],
                                );
                            }
                        });
                    },
                    || {},
                )
                .await;
                if let Err(e) = res {
                    eprintln!("[pm_raft] RDMA peer accept failed: {e}");
                }
                return;
            }

            // Standard TCP length-delimited Raft peer connection.
            let (rd, wr) = stream.into_split();
            let (tx, rx) = mpsc::channel(WRITE_CHAN_CAP);
            tokio::spawn(writer_loop(rx, FramedWrite::new(wr, make_codec())));

            let chained = io::Cursor::new(first4).chain(rd);
            let mut reader = FramedRead::with_capacity(chained, make_codec(), 64 * 1024);
            while let Some(Ok(mut frame)) = reader.next().await {
                let Some((wire_id, op, _flags)) = decode_header(&mut frame) else {
                    continue;
                };
                if frame.len() < 4 {
                    let _ = tx.send(encode_empty_frame(wire_id, op, FLAG_ERR)).await;
                    continue;
                }
                // Cannot panic: `frame.len() >= 4` is checked above, so `split_to(4)` yields 4 bytes.
                let shard_id =
                    u32::from_be_bytes(frame.split_to(4)[..4].try_into().unwrap()) as usize;
                let Some(raft) = shards.get(shard_id).cloned() else {
                    let _ = tx.send(encode_empty_frame(wire_id, op, FLAG_ERR)).await;
                    continue;
                };
                let body = frame.freeze();
                let tx = tx.clone();
                tokio::spawn(async move {
                    let resp_frame = handle_raft_frame(&raft, wire_id, op, body).await;
                    let _ = tx.send(resp_frame).await;
                });
            }
        });
    }
}

async fn handle_raft_frame(raft: &PmRaft, wire_id: u64, op: u16, body: Bytes) -> Bytes {
    if op == OpCode::OpRaftAppend as u16 {
        let Ok(req) = bincode::deserialize::<AppendEntriesRequest<TypeConfig>>(&body) else {
            return encode_empty_frame(wire_id, op, FLAG_ERR);
        };
        let res = raft.append_entries(req).await;
        encode_raft_frame(wire_id, op, None, &res)
            .unwrap_or_else(|_| encode_empty_frame(wire_id, op, FLAG_ERR))
    } else if op == OpCode::OpRaftVote as u16 {
        let Ok(req) = bincode::deserialize::<VoteRequest<u64>>(&body) else {
            return encode_empty_frame(wire_id, op, FLAG_ERR);
        };
        let res = raft.vote(req).await;
        encode_raft_frame(wire_id, op, None, &res)
            .unwrap_or_else(|_| encode_empty_frame(wire_id, op, FLAG_ERR))
    } else if op == OpCode::OpRaftInstallSnapshot as u16 {
        let Ok(req) = bincode::deserialize::<InstallSnapshotRequest<TypeConfig>>(&body) else {
            return encode_empty_frame(wire_id, op, FLAG_ERR);
        };
        let res = raft.install_snapshot(req).await;
        encode_raft_frame(wire_id, op, None, &res)
            .unwrap_or_else(|_| encode_empty_frame(wire_id, op, FLAG_ERR))
    } else {
        encode_empty_frame(wire_id, op, FLAG_ERR)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn rc_reply_before_first_poll_returns_and_duplicates() {
        let table = RcReplies::new();
        let reply = table.call(1, || {
            table.deliver(1, PendingReply::new(0, Bytes::from_static(b"first")));
            table.deliver(1, PendingReply::new(1, Bytes::new()));
            table.disconnect();
            Ok(())
        });
        let got = tokio::time::timeout(Duration::from_secs(1), reply)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(got.body, b"first"[..]);
        assert!(table.slot(1).0.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn rc_reply_collision_cancel_disconnect_and_failed_send() {
        let table = RcReplies::new();
        let other = 1 + table.0.len() as u64;
        let mut first = Box::pin(table.call(1, || Ok(())));
        let mut second = Box::pin(table.call(other, || Ok(())));
        assert!(futures::poll!(&mut first).is_pending());
        assert!(futures::poll!(&mut second).is_pending());
        drop(first);
        table.deliver(1, PendingReply::new(0, Bytes::new()));
        assert!(futures::poll!(&mut second).is_pending());
        table.deliver(other, PendingReply::new(7, Bytes::new()));
        assert_eq!(second.await.unwrap().flags, 7);
        assert!(table
            .call(1, || Err(RdmaError::ChannelClosed))
            .await
            .is_err());
        let mut waiting = Box::pin(table.call(1, || Ok(())));
        assert!(futures::poll!(&mut waiting).is_pending());
        table.disconnect();
        assert!(matches!(waiting.await, Err(RaftRpcError::Disconnected)));
        assert!(table.slot(1).0.lock().unwrap().is_empty());
    }

    #[test]
    fn raft_frame_matches_wire_format() {
        for len in [0, 32, 32768] {
            let value = (42_u64, vec![0x5a_u8; len]);
            for shard in [None, Some(0x10203040_u32)] {
                let mut expected = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 0];
                if let Some(id) = shard {
                    expected.extend_from_slice(&id.to_be_bytes());
                }
                expected.extend_from_slice(&bincode::serialize(&value).unwrap());
                let frame = encode_raft_frame(0x0102030405060708, 0x090a, shard, &value).unwrap();
                assert_eq!(&frame[..], expected);
            }
        }
    }
}

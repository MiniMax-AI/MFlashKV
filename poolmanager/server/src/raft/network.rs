use std::io;
use std::sync::{
    atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
    Arc,
};
use std::time::Duration;

use bytes::{BufMut, Bytes, BytesMut};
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
use pm_proto::{
    proto::OpCode,
    rdma::{
        accept_rdma_channel, connect_rdma_channel, PmRdmaContext, RdmaChannel, RdmaError,
        RDMA_HANDSHAKE_LEN, RDMA_HANDSHAKE_MAGIC, RDMA_RAFT_SLOT_SIZE,
    },
    transport::*,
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
const RAFT_RDMA_STRIPES: usize = 2;

static RDMA_SEED_SEQ: AtomicU32 = AtomicU32::new(1);

enum PeerTransport {
    Tcp {
        tx: mpsc::Sender<Bytes>,
        alive: Arc<AtomicBool>,
    },
    Rdma(Arc<RdmaChannel>),
}

/// Persistent multiplexed Raft peer connection (TCP or raw RDMA RC QP), reusing the 12B frame header.
pub struct RaftPeerConn {
    transport: PeerTransport,
    pending: Arc<PendingMap>,
    next_wire_id: AtomicU64,
}

impl Drop for RaftPeerConn {
    fn drop(&mut self) {
        if let PeerTransport::Rdma(ch) = &self.transport {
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
                    let _ = resp_tx.send((flags, frame.freeze()));
                }
            }
            alive_rd.store(false, Ordering::Release);
            pending_rd.clear();
        });

        Ok(Arc::new(Self {
            transport: PeerTransport::Tcp { tx, alive },
            pending,
            next_wire_id: AtomicU64::new(1),
        }))
    }

    async fn connect_rdma(
        rdma_ctx: Arc<PmRdmaContext>,
        addr: &str,
        timeout: Duration,
    ) -> RaftRpcResult<Arc<Self>> {
        let pending = Arc::new(PendingMap::with_capacity(512));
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
            move |frame, _ch| {
                if frame.len() < HDR_LEN {
                    return;
                }
                let wire_id = u64::from_be_bytes(frame[0..8].try_into().unwrap());
                let flags = u16::from_be_bytes(frame[10..12].try_into().unwrap());
                let body = frame.slice(HDR_LEN..);
                if let Some((_, resp_tx)) = pending_rx.remove(&wire_id) {
                    let _ = resp_tx.send((flags, body));
                }
            },
            move || {
                pending_close.clear();
            },
        )
        .await?;

        Ok(Arc::new(Self {
            transport: PeerTransport::Rdma(ch),
            pending,
            next_wire_id: AtomicU64::new(1),
        }))
    }

    #[inline]
    fn is_alive(&self) -> bool {
        match &self.transport {
            PeerTransport::Tcp { alive, .. } => alive.load(Ordering::Acquire),
            PeerTransport::Rdma(ch) => ch.is_alive(),
        }
    }

    async fn call_sharded(
        &self,
        shard_id: u32,
        op: u16,
        payload: &[u8],
        timeout: Duration,
    ) -> RaftRpcResult<Bytes> {
        let wire_id = match self.next_wire_id.fetch_add(1, Ordering::Relaxed) {
            PUSH_REQ_ID => self.next_wire_id.fetch_add(1, Ordering::Relaxed),
            id => id,
        };
        let mut buf = BytesMut::with_capacity(HDR_LEN + 4 + payload.len());
        buf.put_u64(wire_id);
        buf.put_u16(op);
        buf.put_u16(0);
        buf.put_u32(shard_id);
        buf.put_slice(payload);
        let frame = buf.freeze();

        let (resp_tx, resp_rx) = oneshot::channel();
        self.pending.insert(wire_id, resp_tx);
        let mut guard = InFlightGuard::new(wire_id, &self.pending);

        match &self.transport {
            PeerTransport::Tcp { tx, .. } => {
                tx.send(frame)
                    .await
                    .map_err(|_| RaftRpcError::WriterClosed)?;
            }
            PeerTransport::Rdma(ch) => {
                ch.send(frame)?;
            }
        }

        let (flags, body) = tokio::time::timeout(timeout, resp_rx)
            .await
            .map_err(|_| RaftRpcError::RpcTimeout)?
            .map_err(|_| RaftRpcError::Disconnected)?;

        guard.disarm();
        if (flags & FLAG_ERR) != 0 {
            return Err(RaftRpcError::ServerFlagErr);
        }
        Ok(body)
    }
}

/// Shared peer connection pool multiplexed across all Multi-Raft shards, with per-stripe
/// connect serialization so concurrent shards share a single TCP socket or RDMA QP per stripe.
pub struct RaftConnPool {
    conns: DashMap<(String, usize), Arc<RaftPeerConn>>,
    connect_locks: DashMap<(String, usize), Arc<Mutex<()>>>,
    rdma_ctx: Option<Arc<PmRdmaContext>>,
}

impl RaftConnPool {
    pub fn new(rdma_ctx: Option<Arc<PmRdmaContext>>) -> Arc<Self> {
        Arc::new(Self {
            conns: DashMap::with_capacity(16),
            connect_locks: DashMap::with_capacity(16),
            rdma_ctx,
        })
    }

    #[inline]
    fn stripes(&self) -> usize {
        if self.rdma_ctx.is_some() {
            RAFT_RDMA_STRIPES
        } else {
            RAFT_TCP_STRIPES
        }
    }

    async fn get_or_connect(
        &self,
        addr: &str,
        stripe: usize,
        timeout: Duration,
    ) -> RaftRpcResult<Arc<RaftPeerConn>> {
        let key = (addr.to_owned(), stripe);
        if let Some(existing) = self.conns.get(&key) {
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

        if let Some(existing) = self.conns.get(&key) {
            if existing.is_alive() {
                return Ok(existing.value().clone());
            }
        }

        let conn = match &self.rdma_ctx {
            Some(ctx) => RaftPeerConn::connect_rdma(ctx.clone(), addr, timeout).await?,
            None => RaftPeerConn::connect_tcp(addr, timeout).await?,
        };
        self.conns.insert(key, conn.clone());
        Ok(conn)
    }

    fn invalidate(&self, addr: &str, stripe: usize, failed: &Arc<RaftPeerConn>) {
        let key = (addr.to_owned(), stripe);
        self.conns
            .remove_if(&key, |_, cur| Arc::ptr_eq(cur, failed));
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
        let stripes = self.pool.stripes();
        PmNetworkClient {
            shard_id: self.shard_id,
            addr: node.raft_addr.clone(),
            stripe: (self.shard_id as usize) % stripes,
            pool: self.pool.clone(),
        }
    }
}

pub struct PmNetworkClient {
    shard_id: u32,
    addr: String,
    stripe: usize,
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
        let payload =
            bincode::serialize(req).map_err(|e| RPCError::Network(NetworkError::new(&e)))?;

        let conn = self
            .pool
            .get_or_connect(&self.addr, self.stripe, timeout)
            .await
            .map_err(|e| RPCError::Unreachable(Unreachable::new(&e)))?;

        let body = match conn
            .call_sharded(self.shard_id, op as u16, &payload, timeout)
            .await
        {
            Ok(b) => b,
            Err(e) => {
                self.pool.invalidate(&self.addr, self.stripe, &conn);
                return Err(RPCError::Unreachable(Unreachable::new(&e)));
            }
        };

        let remote_res: Result<Resp, E> = bincode::deserialize(&body)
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
        self.send_bincode(OpCode::OpRaftAppend, &rpc, option).await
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
                    move |frame, ch| {
                        if frame.len() < HDR_LEN {
                            return;
                        }
                        let wire_id = u64::from_be_bytes(frame[0..8].try_into().unwrap());
                        let op = u16::from_be_bytes(frame[8..10].try_into().unwrap());
                        if frame.len() < HDR_LEN + 4 {
                            let _ = ch.send(encode_empty_frame(wire_id, op, FLAG_ERR));
                            return;
                        }
                        let shard_id =
                            u32::from_be_bytes(frame[HDR_LEN..HDR_LEN + 4].try_into().unwrap())
                                as usize;
                        let Some(raft) = shards.get(shard_id).cloned() else {
                            let _ = ch.send(encode_empty_frame(wire_id, op, FLAG_ERR));
                            return;
                        };
                        let body = frame.slice(HDR_LEN + 4..);
                        let ch_reply = ch.clone();
                        rt_handle.spawn(async move {
                            let resp_frame = handle_raft_frame(&raft, wire_id, op, body).await;
                            let _ = ch_reply.send(resp_frame);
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
        match bincode::serialize(&res) {
            Ok(bytes) => encode_raw_frame(wire_id, op, 0, &bytes),
            Err(_) => encode_empty_frame(wire_id, op, FLAG_ERR),
        }
    } else if op == OpCode::OpRaftVote as u16 {
        let Ok(req) = bincode::deserialize::<VoteRequest<u64>>(&body) else {
            return encode_empty_frame(wire_id, op, FLAG_ERR);
        };
        let res = raft.vote(req).await;
        match bincode::serialize(&res) {
            Ok(bytes) => encode_raw_frame(wire_id, op, 0, &bytes),
            Err(_) => encode_empty_frame(wire_id, op, FLAG_ERR),
        }
    } else if op == OpCode::OpRaftInstallSnapshot as u16 {
        let Ok(req) = bincode::deserialize::<InstallSnapshotRequest<TypeConfig>>(&body) else {
            return encode_empty_frame(wire_id, op, FLAG_ERR);
        };
        let res = raft.install_snapshot(req).await;
        match bincode::serialize(&res) {
            Ok(bytes) => encode_raw_frame(wire_id, op, 0, &bytes),
            Err(_) => encode_empty_frame(wire_id, op, FLAG_ERR),
        }
    } else {
        encode_empty_frame(wire_id, op, FLAG_ERR)
    }
}

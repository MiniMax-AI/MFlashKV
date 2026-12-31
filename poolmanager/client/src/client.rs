use std::{
    cell::Cell,
    collections::HashMap,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use arc_swap::ArcSwap;
use bytes::Bytes;
use dashmap::DashMap;
use futures::StreamExt;
use prost::Message;
use thiserror::Error;
use tokio::{
    net::TcpStream,
    sync::{mpsc, oneshot, Mutex, Notify},
};
use tokio_util::codec::{FramedRead, FramedWrite};

use pm_proto::{
    proto::{
        AttachOwnerReq, AttachOwnerResp, BatchAllocExtentsReq, BatchAllocExtentsResp,
        BatchRenewOwnersReq, BatchRenewOwnersResp, BatchRenewSessionsReq, BatchRenewSessionsResp,
        BatchSealOwnersReq, BatchSealOwnersResp, ExtentAllocResult, OpCode, OwnerRenewItem,
        OwnerRenewResult, PingReq, PingResp, ReleaseOwnerReq, ReleaseOwnerResp, ReleaseSessionReq,
        ReleaseSessionResp, Status,
    },
    transport::*,
};
use pm_rdma::{parse_client_target, PmRdmaContext, RdmaChannel, RdmaError, RdmaUdReactorPool};

static CLI_PPROF_STARTED: AtomicBool = AtomicBool::new(false);

thread_local! {
    static TLS_CONN_RR: Cell<usize> = const { Cell::new(0) };
}

fn fnv1a_16(s: &str) -> u64 {
    let mut h: u32 = 0x811c9dc5;
    for &b in s.as_bytes() {
        h ^= b as u32;
        h = h.wrapping_mul(0x01000193);
    }
    let folded = ((h >> 16) ^ (h & 0xffff)) & 0xffff;
    (if folded == 0 { 1 } else { folded }) as u64
}

pub trait HasStatus {
    fn status_ref(&self) -> Option<&Status>;
}

impl HasStatus for PingResp {
    fn status_ref(&self) -> Option<&Status> {
        self.status.as_ref()
    }
}

impl HasStatus for BatchAllocExtentsResp {
    fn status_ref(&self) -> Option<&Status> {
        self.status.as_ref()
    }
}

impl HasStatus for AttachOwnerResp {
    fn status_ref(&self) -> Option<&Status> {
        self.status.as_ref()
    }
}

impl HasStatus for ReleaseOwnerResp {
    fn status_ref(&self) -> Option<&Status> {
        self.status.as_ref()
    }
}

impl HasStatus for BatchRenewOwnersResp {
    fn status_ref(&self) -> Option<&Status> {
        self.status.as_ref()
    }
}

impl HasStatus for BatchSealOwnersResp {
    fn status_ref(&self) -> Option<&Status> {
        self.status.as_ref()
    }
}

impl HasStatus for BatchRenewSessionsResp {
    fn status_ref(&self) -> Option<&Status> {
        self.status.as_ref()
    }
}

impl HasStatus for ReleaseSessionResp {
    fn status_ref(&self) -> Option<&Status> {
        self.status.as_ref()
    }
}

#[derive(Debug, Error)]
pub enum ClientError {
    #[error("RPC timed out")]
    Timeout,
    #[error("peer disconnected")]
    Disconnected,
    #[error("server returned error frame flag")]
    ServerFlagErr,
    #[error("protobuf decode error: {0}")]
    Decode(#[from] prost::DecodeError),
    #[error("malformed server response: {0}")]
    Malformed(String),
    #[error("empty server address list")]
    EmptyAddressList,
    #[error("no PM Raft cluster reachable among {0:?}")]
    ClusterUnreachable(Vec<String>),
    #[error("RDMA error: {0}")]
    Rdma(#[from] RdmaError),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

pub type ClientResult<T> = Result<T, ClientError>;

enum ConnTransport {
    Tcp {
        tx: mpsc::Sender<Bytes>,
        alive: Arc<AtomicBool>,
    },
    Rdma(Arc<RdmaChannel>),
}

struct RawConn {
    addr: String,
    transport: ConnTransport,
    pending: Arc<PendingMap>,
    next_wire_id: AtomicU64,
}

impl Drop for RawConn {
    fn drop(&mut self) {
        if let ConnTransport::Rdma(ch) = &self.transport {
            ch.close();
        }
    }
}

// try_join_all polls the shard futures in this task. Keep just the last
// response, including across worker migrations, without a shared map.
#[cfg(feature = "otel")]
tokio::task_local! {
    static LAST_UD: Cell<Option<pm_proto::otel::UdAttempt>>;
}

impl RawConn {
    async fn connect(
        addr: &str,
        push_tx: mpsc::Sender<(u16, Bytes)>,
        connect_timeout: Duration,
        rdma_pool: Option<&Arc<RdmaUdReactorPool>>,
    ) -> ClientResult<Arc<Self>> {
        if let Some(ud_pool) = rdma_pool {
            let pending = Arc::new(PendingMap::with_capacity(1024));
            let pending_rx = pending.clone();
            let pending_close = pending.clone();
            let on_frame = move |mut frame: Bytes, _ch: &Arc<RdmaChannel>| {
                if frame.len() < HDR_LEN {
                    return;
                }
                // Cannot panic: `frame.len() >= HDR_LEN` (12 bytes) is checked above, matching 8/2/2-byte header slices.
                let wire_id = u64::from_be_bytes(frame[0..8].try_into().unwrap());
                let op = u16::from_be_bytes(frame[8..10].try_into().unwrap());
                let flags = u16::from_be_bytes(frame[10..12].try_into().unwrap());
                bytes::Buf::advance(&mut frame, HDR_LEN);
                let body = frame;
                if wire_id == PUSH_REQ_ID {
                    let _ = push_tx.try_send((op, body));
                } else if let Some((_, resp_tx)) = pending_rx.remove(&wire_id) {
                    let _ = resp_tx.send(PendingReply::new(flags, body));
                }
            };
            let on_close = move || {
                pending_close.clear();
            };
            let ch = ud_pool
                .connect(addr.to_owned(), connect_timeout, on_frame, on_close)
                .await?;

            return Ok(Arc::new(Self {
                addr: addr.to_owned(),
                transport: ConnTransport::Rdma(ch),
                pending,
                next_wire_id: AtomicU64::new(1),
            }));
        }

        let stream = tokio::time::timeout(connect_timeout, TcpStream::connect(addr))
            .await
            .map_err(|_| ClientError::Timeout)??;
        stream.set_nodelay(true)?;
        let (rd, wr) = stream.into_split();

        let (tx, rx) = mpsc::channel(WRITE_CHAN_CAP);
        let pending = Arc::new(PendingMap::with_capacity(1024));
        let alive = Arc::new(AtomicBool::new(true));

        tokio::spawn(writer_loop(rx, FramedWrite::new(wr, make_codec())));

        let (pending_rd, alive_rd) = (pending.clone(), alive.clone());
        tokio::spawn(async move {
            let mut reader = FramedRead::with_capacity(rd, make_codec(), 64 * 1024);
            while let Some(Ok(mut frame)) = reader.next().await {
                let Some((wire_id, op, flags)) = decode_header(&mut frame) else {
                    continue;
                };
                let body = frame.freeze();
                if wire_id == PUSH_REQ_ID {
                    let _ = push_tx.try_send((op, body));
                } else if let Some((_, resp_tx)) = pending_rd.remove(&wire_id) {
                    let _ = resp_tx.send(PendingReply::new(flags, body));
                }
            }
            alive_rd.store(false, Ordering::Release);
            pending_rd.clear();
        });

        Ok(Arc::new(Self {
            addr: addr.to_owned(),
            transport: ConnTransport::Tcp { tx, alive },
            pending,
            next_wire_id: AtomicU64::new(1),
        }))
    }

    #[inline]
    fn is_alive(&self) -> bool {
        match &self.transport {
            ConnTransport::Tcp { alive, .. } => alive.load(Ordering::Acquire),
            ConnTransport::Rdma(ch) => ch.is_alive(),
        }
    }

    async fn call_proto<Req: Message, Resp: Message + Default>(
        &self,
        op: u16,
        req: &Req,
        timeout: Duration,
        #[cfg(feature = "otel")] shard: usize,
    ) -> Result<Resp, ClientError> {
        if !self.is_alive() {
            return Err(ClientError::Disconnected);
        }
        let wire_id = match self.next_wire_id.fetch_add(1, Ordering::Relaxed) {
            PUSH_REQ_ID => self.next_wire_id.fetch_add(1, Ordering::Relaxed),
            id => id,
        };
        let frame = encode_proto_frame(wire_id, op, 0, req);

        let (resp_tx, mut resp_rx) = oneshot::channel();
        self.pending.insert(wire_id, resp_tx);
        let mut guard = InFlightGuard::new(wire_id, &self.pending);

        let reply = match &self.transport {
            ConnTransport::Tcp { tx, .. } => {
                tx.send(frame)
                    .await
                    .map_err(|_| ClientError::Disconnected)?;
                tokio::time::timeout(timeout, resp_rx)
                    .await
                    .map_err(|_| ClientError::Timeout)?
                    .map_err(|_| ClientError::Disconnected)?
            }
            ConnTransport::Rdma(ch) => {
                // Standard IBV_QPT_UD: retransmit same idempotent frame on packet loss
                // (20ms -> 40ms -> 80ms -> 160ms) until reply or overall RPC timeout.
                #[cfg(feature = "otel")]
                let (send, mut retransmits) = (Instant::now(), 0);
                ch.send(frame.clone())
                    .map_err(|_| ClientError::Disconnected)?;
                let deadline = tokio::time::Instant::now() + timeout;
                let mut rto = Duration::from_millis(20);
                loop {
                    let now = tokio::time::Instant::now();
                    if now >= deadline {
                        return Err(ClientError::Timeout);
                    }
                    let wait = rto.min(deadline - now);
                    match tokio::time::timeout(wait, &mut resp_rx).await {
                        Ok(Ok(pair)) => {
                            #[cfg(feature = "otel")]
                            let _ = LAST_UD.try_with(|slot| {
                                slot.set(Some(pm_proto::otel::UdAttempt {
                                    shard,
                                    send,
                                    delivered: pair.delivered,
                                    received: Instant::now(),
                                    retransmits,
                                }));
                            });
                            break pair;
                        }
                        Ok(Err(_)) => return Err(ClientError::Disconnected),
                        Err(_) => {
                            if tokio::time::Instant::now() >= deadline {
                                return Err(ClientError::Timeout);
                            }
                            if !ch.is_alive() {
                                return Err(ClientError::Disconnected);
                            }
                            ch.send(frame.clone())
                                .map_err(|_| ClientError::Disconnected)?;
                            #[cfg(feature = "otel")]
                            { retransmits += 1; }
                            rto = (rto * 2).min(Duration::from_millis(200));
                        }
                    }
                }
            }
        };

        guard.disarm();

        if (reply.flags & FLAG_ERR) != 0 {
            return Err(ClientError::ServerFlagErr);
        }
        Ok(Resp::decode(reply.body)?)
    }
}

/// Pool of `num_conns` persistent TCP / RDMA connections to a single PM cluster host.
struct HostPool {
    addr: String,
    conns: Vec<ArcSwap<RawConn>>,
}

impl HostPool {
    async fn connect(
        addr: &str,
        num_conns: usize,
        push_tx: &mpsc::Sender<(u16, Bytes)>,
        first_conn: Option<Arc<RawConn>>,
        timeout: Duration,
        rdma_pool: Option<&Arc<RdmaUdReactorPool>>,
    ) -> ClientResult<Arc<Self>> {
        let n = num_conns.max(1);
        let mut conns = Vec::with_capacity(n);
        if let Some(c0) = first_conn {
            conns.push(ArcSwap::from(c0));
        } else {
            let c0 = RawConn::connect(addr, push_tx.clone(), timeout, rdma_pool).await?;
            conns.push(ArcSwap::from(c0));
        }
        for _ in 1..n {
            let c = RawConn::connect(addr, push_tx.clone(), timeout, rdma_pool).await?;
            conns.push(ArcSwap::from(c));
        }
        Ok(Arc::new(Self {
            addr: addr.to_owned(),
            conns,
        }))
    }

    #[inline]
    fn pick(&self) -> Arc<RawConn> {
        let len = self.conns.len();
        if len == 1 {
            self.conns[0].load_full()
        } else {
            let idx = TLS_CONN_RR.with(|c| {
                let v = c.get();
                c.set(v.wrapping_add(1));
                v % len
            });
            self.conns[idx].load_full()
        }
    }

    fn any_alive(&self) -> bool {
        self.conns.iter().any(|c| c.load().is_alive())
    }
}

/// Immutable O(1) shard routing table swapped atomically via `ArcSwap`.
struct ShardTable {
    num_shards: usize,
    pools: Vec<Arc<HostPool>>,
}

struct DiscoveredTopology {
    num_shards: usize,
    shard_leaders: Vec<String>,
    server_version: u64,
    probed_addr: String,
    probed_conn: Arc<RawConn>,
}

enum TopologyGoal {
    AllLeaders,
    ReachableNode,
    AnotherLeader(usize),
}

/// Probe cluster endpoints for local routing hints, not proof of leadership.
async fn discover_topology(
    endpoints: &[String],
    hint: Option<&str>,
    failed_addr: Option<&str>,
    node_id: &str,
    local_ver: u64,
    push_tx: &mpsc::Sender<(u16, Bytes)>,
    goal: TopologyGoal,
    rdma_pool: Option<&Arc<RdmaUdReactorPool>>,
) -> Option<DiscoveredTopology> {
    let mut order: Vec<String> = Vec::with_capacity(endpoints.len() + 2);
    if let Some(h) = hint {
        if !h.is_empty() && Some(h) != failed_addr {
            order.push(h.to_owned());
        }
    }
    for ep in endpoints {
        if Some(ep.as_str()) != failed_addr && !order.contains(ep) {
            order.push(ep.clone());
        }
    }
    if let Some(f) = failed_addr {
        if !f.is_empty() && !order.iter().any(|x| x == f) {
            order.push(f.to_owned());
        }
    }

    let mut probed = Vec::new();
    let mut idx = 0usize;
    let probe_timeout = if rdma_pool.is_some() {
        Duration::from_millis(350)
    } else {
        Duration::from_millis(150)
    };
    while idx < order.len() {
        let addr = order[idx].clone();
        idx += 1;
        if probed.contains(&addr) {
            continue;
        }
        probed.push(addr.clone());

        let Ok(conn) = RawConn::connect(&addr, push_tx.clone(), probe_timeout, rdma_pool).await
        else {
            continue;
        };

        let ping = PingReq {
            req_id: 0,
            node_id: node_id.to_owned(),
            local_config_version: local_ver,
        };
        match conn
            .call_proto::<PingReq, PingResp>(
                OpCode::OpPing as u16,
                &ping,
                Duration::from_millis(150),
                #[cfg(feature = "otel")]
                0,
            )
            .await
        {
            Ok(resp) => {
                let code = resp.status.as_ref().map(|s| s.code).unwrap_or(STATUS_OK);
                if code == STATUS_OK {
                    let ns = (resp.num_shards as usize).max(1);
                    let leaders = resp.shard_leaders;
                    if leaders.len() != ns {
                        continue;
                    }
                    let usable = match goal {
                        TopologyGoal::AllLeaders => leaders.iter().all(|h| !h.is_empty()),
                        TopologyGoal::ReachableNode => true,
                        TopologyGoal::AnotherLeader(sid) => leaders
                            .get(sid)
                            .is_some_and(|h| !h.is_empty() && Some(h.as_str()) != failed_addr),
                    };
                    if !usable {
                        continue;
                    }
                    return Some(DiscoveredTopology {
                        num_shards: ns,
                        shard_leaders: leaders,
                        server_version: resp.server_config_version,
                        probed_addr: addr,
                        probed_conn: conn,
                    });
                }
                if code == STATUS_NOT_LEADER {
                    if let Some(h) = resp.status.as_ref().map(|s| s.leader_hint.as_str()) {
                        if !h.is_empty()
                            && Some(h) != failed_addr
                            && !probed.iter().any(|x| x == h)
                        {
                            order.insert(idx, h.to_owned());
                        }
                    }
                }
            }
            Err(_) => continue,
        }
    }
    None
}

struct BgGuard {
    shutdown: Arc<AtomicBool>,
    notify: Arc<Notify>,
}

impl Drop for BgGuard {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        // One heartbeat task. Keep a permit if it has not entered select! yet.
        self.notify.notify_one();
    }
}

#[derive(Clone)]
pub struct PmClient {
    endpoints: Arc<Vec<String>>,
    num_conns: usize,
    rdma_pool: Option<Arc<RdmaUdReactorPool>>,
    host_pools: Arc<DashMap<String, Arc<HostPool>>>,
    shard_table: Arc<ArcSwap<ShardTable>>,
    push_tx: mpsc::Sender<(u16, Bytes)>,
    switch_mu: Arc<Mutex<Option<Instant>>>,
    leader_switches: Arc<AtomicU64>,
    failover_retries: Arc<AtomicU64>,
    node_id: Arc<String>,
    node_tag_hi16: u64,
    audit_seq: Arc<AtomicU64>,
    local_config_ver: Arc<AtomicU64>,
    /// Held only by user-facing `PmClient` clones (never by the background heartbeat task).
    /// Dropping the last user handle triggers `BgGuard::drop`, stopping the heartbeat task
    /// and releasing all sockets / RDMA UD handles / `RdmaUdReactorPool` cleanly.
    bg_guard: Option<Arc<BgGuard>>,
}

impl PmClient {
    async fn get_or_connect_host(
        host_pools: &DashMap<String, Arc<HostPool>>,
        addr: &str,
        num_conns: usize,
        push_tx: &mpsc::Sender<(u16, Bytes)>,
        seed_conn: Option<Arc<RawConn>>,
        timeout: Duration,
        rdma_pool: Option<&Arc<RdmaUdReactorPool>>,
    ) -> ClientResult<Arc<HostPool>> {
        if let Some(existing) = host_pools.get(addr) {
            if existing.any_alive() {
                return Ok(existing.value().clone());
            }
        }
        let pool =
            HostPool::connect(addr, num_conns, push_tx, seed_conn, timeout, rdma_pool).await?;
        host_pools.insert(addr.to_owned(), pool.clone());
        Ok(pool)
    }

    pub async fn start(
        addr: String,
        node_id: String,
        num_conns: usize,
        heartbeat_interval: Duration,
    ) -> ClientResult<(Self, mpsc::Receiver<(u16, Bytes)>)> {
        #[cfg(feature = "otel")]
        pm_proto::otel::init("pm-client", std::process::id().to_string());
        if let Ok(pprof_addr) = std::env::var("PM_PPROF_LISTEN") {
            let pprof_addr = pprof_addr.trim().to_owned();
            if !pprof_addr.is_empty() && !CLI_PPROF_STARTED.swap(true, Ordering::AcqRel) {
                match pm_pprof::spawn_pprof_server(&pprof_addr).await {
                    Ok(bound) => {
                        eprintln!("[pm_client_pprof] listening on http://{bound}/debug/pprof/heap");
                    }
                    Err(e) => {
                        eprintln!("[pm_client_pprof] failed to start on {pprof_addr}: {e:#}");
                    }
                }
            }
        }

        let target = parse_client_target(&addr);
        let endpoints = target.endpoints;
        if endpoints.is_empty() {
            return Err(ClientError::EmptyAddressList);
        }

        let rdma_pool = match target.rdma {
            Some(ref rcfg) => {
                let ctx = PmRdmaContext::open(rcfg, "")?;
                Some(RdmaUdReactorPool::new(
                    ctx,
                    1,
                    4096,
                    2048,
                    rcfg.poll_us,
                    "pm-cli-ud",
                )?)
            }
            None => None,
        };

        let n = num_conns.max(1);
        let (push_tx, push_rx) = mpsc::channel(512);

        let startup_deadline = Instant::now() + Duration::from_secs(6);
        let strict_until = Instant::now() + Duration::from_secs(3);
        let topo = loop {
            let goal = if Instant::now() < strict_until {
                TopologyGoal::AllLeaders
            } else {
                TopologyGoal::ReachableNode
            };
            if let Some(found) = discover_topology(
                &endpoints,
                None,
                None,
                &node_id,
                0,
                &push_tx,
                goal,
                rdma_pool.as_ref(),
            )
            .await
            {
                break found;
            }
            if Instant::now() >= startup_deadline {
                return Err(ClientError::ClusterUnreachable(endpoints));
            }
            tokio::time::sleep(Duration::from_millis(30)).await;
        };

        let host_pools = Arc::new(DashMap::with_capacity(8));
        let fallback_pool = Self::get_or_connect_host(
            &host_pools,
            &topo.probed_addr,
            n,
            &push_tx,
            Some(topo.probed_conn),
            Duration::from_secs(2),
            rdma_pool.as_ref(),
        )
        .await?;

        let mut shard_pools = Vec::with_capacity(topo.num_shards);
        for leader_addr in &topo.shard_leaders {
            if leader_addr.is_empty() {
                shard_pools.push(fallback_pool.clone());
            } else {
                let p = Self::get_or_connect_host(
                    &host_pools,
                    leader_addr,
                    n,
                    &push_tx,
                    None,
                    Duration::from_secs(2),
                    rdma_pool.as_ref(),
                )
                .await
                .unwrap_or_else(|_| fallback_pool.clone());
                shard_pools.push(p);
            }
        }

        let bg_shutdown = Arc::new(AtomicBool::new(false));
        let bg_notify = Arc::new(Notify::new());
        let bg_guard = Arc::new(BgGuard {
            shutdown: bg_shutdown.clone(),
            notify: bg_notify.clone(),
        });

        let client = Self {
            endpoints: Arc::new(endpoints),
            num_conns: n,
            rdma_pool,
            host_pools,
            shard_table: Arc::new(ArcSwap::from_pointee(ShardTable {
                num_shards: topo.num_shards,
                pools: shard_pools,
            })),
            push_tx,
            switch_mu: Arc::new(Mutex::new(None)),
            leader_switches: Arc::new(AtomicU64::new(0)),
            failover_retries: Arc::new(AtomicU64::new(0)),
            node_tag_hi16: fnv1a_16(&node_id) << 48,
            node_id: Arc::new(node_id),
            audit_seq: Arc::new(AtomicU64::new(1)),
            local_config_ver: Arc::new(AtomicU64::new(topo.server_version)),
            bg_guard: Some(bg_guard),
        };

        // Background heartbeat, dead-socket reconnect, and topology refresh task.
        // Does NOT hold `bg_guard` so dropping all user `PmClient` handles terminates it cleanly.
        let mut bg = client.clone();
        bg.bg_guard = None;
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(heartbeat_interval);
            ticker.tick().await;
            loop {
                if bg_shutdown.load(Ordering::SeqCst) {
                    break;
                }
                tokio::select! {
                    biased;
                    _ = bg_notify.notified() => break,
                    _ = ticker.tick() => {}
                }
                if bg_shutdown.load(Ordering::SeqCst) {
                    break;
                }
                // Reconnect any dead socket / RDMA QP in active host pools.
                let pools: Vec<Arc<HostPool>> =
                    bg.host_pools.iter().map(|e| e.value().clone()).collect();
                for pool in &pools {
                    for slot in &pool.conns {
                        if !slot.load().is_alive() {
                            if let Ok(reconn) = RawConn::connect(
                                &pool.addr,
                                bg.push_tx.clone(),
                                Duration::from_millis(350),
                                bg.rdma_pool.as_ref(),
                            )
                            .await
                            {
                                slot.store(reconn);
                            }
                        }
                    }
                }

                // Heartbeat ping on shard 0 to sync `config_version` and topology.
                let table = bg.shard_table.load_full();
                let conn0 = table.pools[0].pick();
                let req = PingReq {
                    req_id: bg.resolve_req_id(0),
                    node_id: (*bg.node_id).clone(),
                    local_config_version: bg.local_version(),
                };
                match conn0
                    .call_proto::<PingReq, PingResp>(
                        OpCode::OpPing as u16,
                        &req,
                        Duration::from_millis(500),
                        #[cfg(feature = "otel")]
                        0,
                    )
                    .await
                {
                    Ok(resp) => {
                        let code = resp.status.as_ref().map(|s| s.code).unwrap_or(STATUS_OK);
                        if code == STATUS_OK {
                            bg.update_local_version(resp.server_config_version);
                            if table.num_shards > 1
                                && resp.shard_leaders.len() == table.num_shards
                            {
                                bg.apply_topology_update(&resp.shard_leaders).await;
                            }
                        } else if code == STATUS_NOT_LEADER {
                            let hint = resp.status.and_then(|s| {
                                if s.leader_hint.is_empty() {
                                    None
                                } else {
                                    Some(s.leader_hint)
                                }
                            });
                            let _ = bg.refresh_shard(0, hint.as_deref(), &conn0.addr).await;
                        }
                    }
                    Err(_) => {
                        let _ = bg.refresh_shard(0, None, &conn0.addr).await;
                    }
                }
            }
        });

        Ok((client, push_rx))
    }

    async fn apply_topology_update(&self, shard_leaders: &[String]) -> bool {
        let cur = self.shard_table.load_full();
        if shard_leaders.len() != cur.num_shards {
            return false;
        }
        let mut changed = false;
        let mut new_pools = cur.pools.clone();
        for (s, addr) in shard_leaders.iter().enumerate() {
            if addr.is_empty() {
                continue;
            }
            if cur.pools[s].addr != *addr || !cur.pools[s].any_alive() {
                if let Ok(p) = Self::get_or_connect_host(
                    &self.host_pools,
                    addr,
                    self.num_conns,
                    &self.push_tx,
                    None,
                    Duration::from_millis(350),
                    self.rdma_pool.as_ref(),
                )
                .await
                {
                    new_pools[s] = p;
                    changed = true;
                }
            }
        }
        if changed {
            self.shard_table.store(Arc::new(ShardTable {
                num_shards: cur.num_shards,
                pools: new_pools,
            }));
        }
        changed
    }

    /// Coordinated per-shard / cluster failover refresh with 15 ms negative-cache throttling.
    async fn refresh_shard(
        &self,
        shard_id: usize,
        hint: Option<&str>,
        failed_addr: &str,
    ) -> bool {
        let mut last_fail = self.switch_mu.lock().await;

        let cur = self.shard_table.load_full();
        if shard_id < cur.pools.len()
            && cur.pools[shard_id].addr != failed_addr
            && cur.pools[shard_id].any_alive()
        {
            return true;
        }

        // Fast path: explicit `leader_hint` from `NOT_LEADER` response.
        if let Some(h) = hint {
            if !h.is_empty() && h != failed_addr {
                if let Ok(pool) = Self::get_or_connect_host(
                    &self.host_pools,
                    h,
                    self.num_conns,
                    &self.push_tx,
                    None,
                    Duration::from_millis(350),
                    self.rdma_pool.as_ref(),
                )
                .await
                {
                    let mut new_pools = cur.pools.clone();
                    if shard_id < new_pools.len() {
                        new_pools[shard_id] = pool;
                        self.shard_table.store(Arc::new(ShardTable {
                            num_shards: cur.num_shards,
                            pools: new_pools,
                        }));
                        *last_fail = None;
                        self.leader_switches.fetch_add(1, Ordering::Relaxed);
                        return true;
                    }
                }
            }
        }

        if let Some(prev) = *last_fail {
            if prev.elapsed() < Duration::from_millis(15) {
                return false;
            }
        }

        let Some(topo) = discover_topology(
            &self.endpoints,
            hint,
            Some(failed_addr),
            &self.node_id,
            self.local_version(),
            &self.push_tx,
            TopologyGoal::AnotherLeader(shard_id),
            self.rdma_pool.as_ref(),
        )
        .await
        else {
            *last_fail = Some(Instant::now());
            return false;
        };

        self.update_local_version(topo.server_version);

        // Ensure the probed host is pooled with its live connection.
        let _ = Self::get_or_connect_host(
            &self.host_pools,
            &topo.probed_addr,
            self.num_conns,
            &self.push_tx,
            Some(topo.probed_conn),
            Duration::from_millis(350),
            self.rdma_pool.as_ref(),
        )
        .await;

        self.apply_topology_update(&topo.shard_leaders).await;
        let switched = self
            .shard_table
            .load()
            .pools
            .get(shard_id)
            .is_some_and(|pool| pool.addr != failed_addr && pool.any_alive());
        *last_fail = if switched { None } else { Some(Instant::now()) };
        if switched {
            self.leader_switches.fetch_add(1, Ordering::Relaxed);
        }
        switched
    }

    #[inline]
    pub fn node_id(&self) -> &str {
        &self.node_id
    }

    #[inline]
    pub fn num_shards(&self) -> usize {
        self.shard_table.load().num_shards
    }

    #[inline]
    pub fn leader_switches(&self) -> u64 {
        self.leader_switches.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn failover_retries(&self) -> u64 {
        self.failover_retries.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn resolve_req_id(&self, caller_req_id: u64) -> u64 {
        if caller_req_id != 0 {
            caller_req_id
        } else {
            let seq = self.audit_seq.fetch_add(1, Ordering::Relaxed) & 0x0000_ffff_ffff_ffff;
            self.node_tag_hi16 | seq
        }
    }

    #[inline]
    pub fn local_version(&self) -> u64 {
        self.local_config_ver.load(Ordering::Acquire)
    }

    #[inline]
    pub fn update_local_version(&self, ver: u64) {
        self.local_config_ver.fetch_max(ver, Ordering::AcqRel);
    }

    /// Execute an RPC targeting a specific Raft shard with direct routing + automatic failover retry.
    #[inline]
    pub async fn call_on_shard<Req: Message, Resp: Message + Default + HasStatus>(
        &self,
        shard_id: usize,
        op: u16,
        req: &Req,
        timeout: Duration,
    ) -> Result<Resp, ClientError> {
        let deadline = Instant::now() + timeout;
        let mut backoff_ms: u64 = 10;

        loop {
            let table = self.shard_table.load_full();
            let sid = shard_id % table.pools.len();
            let conn = table.pools[sid].pick();
            let now = Instant::now();
            if now >= deadline {
                return Err(ClientError::Timeout);
            }
            let rem = deadline - now;
            // Cap each single TCP attempt on multi-node clusters so a silent network
            // blackhole (e.g., iptables DROP without TCP FIN/RST) triggers failover
            // to the surviving majority before the caller's overall deadline expires.
            let attempt_timeout = if self.endpoints.len() > 1 {
                rem.min(Duration::from_millis(800))
            } else {
                rem
            };

            match conn.call_proto::<Req, Resp>(
                op, req, attempt_timeout,
                #[cfg(feature = "otel")]
                sid,
            ).await {
                Ok(resp) => {
                    let (code, hint) = match resp.status_ref() {
                        Some(st) => (
                            st.code,
                            if st.leader_hint.is_empty() {
                                None
                            } else {
                                Some(st.leader_hint.as_str())
                            },
                        ),
                        None => (STATUS_OK, None),
                    };

                    if code == STATUS_NOT_LEADER || code == STATUS_QUORUM_UNAVAILABLE {
                        self.failover_retries.fetch_add(1, Ordering::Relaxed);
                        let switched = self.refresh_shard(sid, hint, &conn.addr).await;
                        if Instant::now() >= deadline {
                            return Ok(resp);
                        }
                        if !switched {
                            let sleep =
                                Duration::from_millis(backoff_ms).min(deadline - Instant::now());
                            tokio::time::sleep(sleep).await;
                            backoff_ms = (backoff_ms + 5).min(25);
                        }
                        continue;
                    } else if code == STATUS_RETRY_LATER {
                        self.failover_retries.fetch_add(1, Ordering::Relaxed);
                        if Instant::now() >= deadline {
                            return Ok(resp);
                        }
                        let sleep =
                            Duration::from_millis(backoff_ms).min(deadline - Instant::now());
                        tokio::time::sleep(sleep).await;
                        backoff_ms = (backoff_ms + 5).min(25);
                        continue;
                    }
                    return Ok(resp);
                }
                Err(ClientError::Disconnected) | Err(ClientError::Timeout) => {
                    if Instant::now() >= deadline {
                        return Err(ClientError::Timeout);
                    }
                    self.failover_retries.fetch_add(1, Ordering::Relaxed);
                    let switched = self.refresh_shard(sid, None, &conn.addr).await;
                    if Instant::now() >= deadline {
                        return Err(ClientError::Timeout);
                    }
                    if !switched {
                        let sleep =
                            Duration::from_millis(backoff_ms).min(deadline - Instant::now());
                        tokio::time::sleep(sleep).await;
                        backoff_ms = (backoff_ms + 5).min(25);
                    }
                }
                Err(other) => return Err(other),
            }
        }
    }

    /// Fast heartbeat (`OP_PING`) on shard 0: the serving node answers from its local view
    /// without a quorum round trip, so the reply is cheap but not quorum-confirmed.
    #[inline]
    pub async fn call_ping(
        &self,
        req: &PingReq,
        timeout: Duration,
    ) -> Result<PingResp, ClientError> {
        self.call_on_shard(0, OpCode::OpPing as u16, req, timeout)
            .await
    }

    /// Strong heartbeat (`OP_QUORUM_PING`) on shard 0: the shard 0 leader confirms a quorum
    /// before replying, so `server_config_version` is shard 0's quorum-confirmed configuration.
    /// Only shard 0 carries that guarantee; the `shard_leaders` of the reply stay observations.
    #[inline]
    pub async fn call_quorum_ping(
        &self,
        req: &PingReq,
        timeout: Duration,
    ) -> Result<PingResp, ClientError> {
        self.call_on_shard(0, OpCode::OpQuorumPing as u16, req, timeout)
            .await
    }

    /// Shard-aware batch extent allocation:
    /// - Single-shard fast path (all items belong to one shard, including all 1-item RPCs):
    ///   zero split overhead, 1 direct RPC to that shard's leader.
    /// - Multi-shard fan-out path: splits items by `shard_for_owner(owner_id, S)`, dispatches
    ///   sub-batches in parallel directly to each shard leader, and reassembles in exact order.
    pub async fn call_batch_alloc(
        &self,
        req: &BatchAllocExtentsReq,
        timeout: Duration,
    ) -> Result<BatchAllocExtentsResp, ClientError> {
        #[cfg(feature = "otel")]
        {
            return LAST_UD.scope(Cell::new(None), async {
                let start = Instant::now();
                let result = self.batch_alloc_inner(req, timeout).await;
                let last = LAST_UD.with(Cell::take);
                pm_proto::otel::finish("pm.client.batch", None, req.items.len(), start, &[], last);
                result
            }).await;
        }
        #[cfg(not(feature = "otel"))]
        self.batch_alloc_inner(req, timeout).await
    }

    async fn batch_alloc_inner(
        &self,
        req: &BatchAllocExtentsReq,
        timeout: Duration,
    ) -> Result<BatchAllocExtentsResp, ClientError> {
        let ns = self.num_shards();
        if let Some(sid) = request_shard(ns, req.items.iter().map(|item| item.session_id.as_str()))
        {
            return self
                .call_on_shard(sid, OpCode::OpBatchAllocExtents as u16, req, timeout)
                .await;
        }

        // Fan-out across multiple shards in parallel.
        let mut by_shard: HashMap<usize, Vec<(usize, pm_proto::proto::ExtentAllocItem)>> =
            HashMap::with_capacity(req.items.len());
        for (orig_idx, item) in req.items.iter().enumerate() {
            let sid = shard_for_session(&item.session_id, ns);
            by_shard
                .entry(sid)
                .or_default()
                .push((orig_idx, item.clone()));
        }

        let mut futs = Vec::with_capacity(by_shard.len());
        for (sid, indexed_items) in by_shard {
            let orig_indices: Vec<usize> = indexed_items.iter().map(|(i, _)| *i).collect();
            let sub_items: Vec<_> = indexed_items.into_iter().map(|(_, it)| it).collect();
            let sub_req = BatchAllocExtentsReq {
                req_id: req.req_id,
                items: sub_items,
            };
            let cli = self.clone();
            futs.push(async move {
                let resp: BatchAllocExtentsResp = cli
                    .call_on_shard(sid, OpCode::OpBatchAllocExtents as u16, &sub_req, timeout)
                    .await?;
                Ok::<(Vec<usize>, BatchAllocExtentsResp), ClientError>((orig_indices, resp))
            });
        }

        let parts = futures::future::try_join_all(futs).await?;
        let mut assembled: Vec<Option<ExtentAllocResult>> = vec![None; req.items.len()];
        for (indices, resp) in parts {
            if let Some(ref st) = resp.status {
                if st.code != STATUS_OK {
                    return Ok(resp);
                }
            }
            for (orig_idx, res) in indices.into_iter().zip(resp.results) {
                assembled[orig_idx] = Some(res);
            }
        }

        let results = assembled
            .into_iter()
            .map(|o| o.unwrap_or_default())
            .collect();
        Ok(BatchAllocExtentsResp {
            req_id: req.req_id,
            status: Some(Status {
                code: STATUS_OK,
                message: String::new(),
                leader_hint: String::new(),
            }),
            results,
        })
    }

    pub async fn call_release_owner(
        &self,
        req: &ReleaseOwnerReq,
        timeout: Duration,
    ) -> Result<ReleaseOwnerResp, ClientError> {
        let sid = shard_for_session(&req.session_id, self.num_shards());
        self.call_on_shard(sid, OpCode::OpReleaseOwner as u16, req, timeout)
            .await
    }

    pub async fn call_attach_owner(
        &self,
        req: &AttachOwnerReq,
        timeout: Duration,
    ) -> Result<AttachOwnerResp, ClientError> {
        let sid = shard_for_session(&req.session_id, self.num_shards());
        self.call_on_shard(sid, OpCode::OpAttachOwner as u16, req, timeout)
            .await
    }

    /// Shard-aware batch owner lease renewal:
    /// - Single-shard fast path: one direct RPC, results in `owner_ids` order.
    /// - Multi-shard fan-out path: groups `owner_ids` by `shard_for_owner(owner_id, S)`, dispatches
    ///   one sub-batch per shard in parallel, and reassembles in exact input order.
    ///
    /// A live, unexpired owner is renewed with the TTL recorded for it; an unknown or expired
    /// owner is reported as `renewed = false` and is never recreated. There is no cross-shard
    /// atomicity: when one shard fails the call fails, while the other shards may already have
    /// renewed their owners.
    pub async fn call_batch_renew_owners(
        &self,
        req: &BatchRenewOwnersReq,
        timeout: Duration,
    ) -> Result<BatchRenewOwnersResp, ClientError> {
        let ns = self.num_shards();
        if let Some(sid) = request_shard(ns, req.items.iter().map(|i| i.session_id.as_str())) {
            return self
                .call_on_shard(sid, OpCode::OpBatchRenewOwners as u16, req, timeout)
                .await;
        }

        let mut by_shard: HashMap<usize, Vec<(usize, OwnerRenewItem)>> =
            HashMap::with_capacity(req.items.len());
        for (orig_idx, item) in req.items.iter().enumerate() {
            by_shard
                .entry(shard_for_session(&item.session_id, ns))
                .or_default()
                .push((orig_idx, item.clone()));
        }

        let mut futs = Vec::with_capacity(by_shard.len());
        for (sid, indexed) in by_shard {
            let orig_indices: Vec<usize> = indexed.iter().map(|(i, _)| *i).collect();
            let sub_req = BatchRenewOwnersReq {
                req_id: req.req_id,
                items: indexed.into_iter().map(|(_, o)| o).collect(),
            };
            let cli = self.clone();
            futs.push(async move {
                let resp: BatchRenewOwnersResp = cli
                    .call_on_shard(sid, OpCode::OpBatchRenewOwners as u16, &sub_req, timeout)
                    .await?;
                Ok::<(Vec<usize>, BatchRenewOwnersResp), ClientError>((orig_indices, resp))
            });
        }

        let parts = futures::future::try_join_all(futs).await?;
        let mut assembled: Vec<Option<OwnerRenewResult>> = vec![None; req.items.len()];
        for (indices, resp) in parts {
            if let Some(st) = &resp.status {
                if st.code != STATUS_OK {
                    return Ok(resp);
                }
            }
            // The reply is positional: a short or long reply would shift results onto the
            // wrong owners, so it is rejected instead of being aligned by guesswork.
            if resp.results.len() != indices.len() {
                return Err(ClientError::Malformed(format!(
                    "batch renew returned {} results for {} owners",
                    resp.results.len(),
                    indices.len()
                )));
            }
            for (orig_idx, res) in indices.into_iter().zip(resp.results) {
                assembled[orig_idx] = Some(res);
            }
        }

        Ok(BatchRenewOwnersResp {
            req_id: req.req_id,
            status: Some(Status {
                code: STATUS_OK,
                message: String::new(),
                leader_hint: String::new(),
            }),
            results: assembled
                .into_iter()
                .map(|o| o.unwrap_or_default())
                .collect(),
        })
    }

    async fn call_positional_batch<'a, Req, Resp, Res>(
        &self,
        op: u16,
        req: &Req,
        sessions: impl Iterator<Item = &'a str> + Clone,
        build: impl Fn(&[usize]) -> Req,
        extract: impl Fn(Resp) -> Vec<Res>,
        wrap: impl FnOnce(Vec<Res>) -> Resp,
        timeout: Duration,
    ) -> Result<Resp, ClientError>
    where
        Req: Message,
        Resp: Message + Default + HasStatus,
        Res: Default,
    {
        let ns = self.num_shards();
        if let Some(sid) = request_shard(ns, sessions.clone()) {
            return self.call_on_shard(sid, op, req, timeout).await;
        }
        let mut by_shard: HashMap<usize, Vec<usize>> = HashMap::with_capacity(8);
        let mut total = 0usize;
        for (idx, session) in sessions.enumerate() {
            by_shard.entry(shard_for_session(session, ns)).or_default().push(idx);
            total += 1;
        }
        let futs = by_shard.into_iter().map(|(sid, indices)| {
            let sub_req = build(&indices);
            async move {
                let resp: Resp = self.call_on_shard(sid, op, &sub_req, timeout).await?;
                Ok::<_, ClientError>((indices, resp))
            }
        });
        let mut assembled: Vec<Option<Res>> = (0..total).map(|_| None).collect();
        for (indices, resp) in futures::future::try_join_all(futs).await? {
            if resp.status_ref().is_some_and(|st| st.code != STATUS_OK) {
                return Ok(resp);
            }
            let res = extract(resp);
            if res.len() != indices.len() {
                return Err(ClientError::Malformed(format!(
                    "op {op} returned {} results for {} items",
                    res.len(),
                    indices.len()
                )));
            }
            for (idx, item) in indices.into_iter().zip(res) {
                assembled[idx] = Some(item);
            }
        }
        Ok(wrap(assembled.into_iter().map(Option::unwrap_or_default).collect()))
    }

    pub async fn call_release_session(
        &self,
        req: &ReleaseSessionReq,
        timeout: Duration,
    ) -> Result<ReleaseSessionResp, ClientError> {
        let sid = shard_for_session(&req.session_id, self.num_shards());
        self.call_on_shard(sid, OpCode::OpReleaseSession as u16, req, timeout)
            .await
    }

    pub async fn call_batch_seal_owners(
        &self,
        req: &BatchSealOwnersReq,
        timeout: Duration,
    ) -> Result<BatchSealOwnersResp, ClientError> {
        self.call_positional_batch(
            OpCode::OpBatchSealOwners as u16,
            req,
            req.items.iter().map(|i| i.session_id.as_str()),
            |idx| BatchSealOwnersReq { req_id: req.req_id, items: idx.iter().map(|&i| req.items[i].clone()).collect() },
            |r: BatchSealOwnersResp| r.results,
            |results| BatchSealOwnersResp { req_id: req.req_id, status: Some(Status { code: STATUS_OK, ..Default::default() }), results },
            timeout,
        ).await
    }

    pub async fn call_batch_renew_sessions(
        &self,
        req: &BatchRenewSessionsReq,
        timeout: Duration,
    ) -> Result<BatchRenewSessionsResp, ClientError> {
        self.call_positional_batch(
            OpCode::OpBatchRenewSessions as u16,
            req,
            req.items.iter().map(|i| i.session_id.as_str()),
            |idx| BatchRenewSessionsReq { req_id: req.req_id, items: idx.iter().map(|&i| req.items[i].clone()).collect() },
            |r: BatchRenewSessionsResp| r.results,
            |results| BatchRenewSessionsResp { req_id: req.req_id, status: Some(Status { code: STATUS_OK, ..Default::default() }), results },
            timeout,
        ).await
    }
}

#[cfg(test)]
mod tests {
    use futures::SinkExt;
    use tokio::net::TcpListener;

    use super::*;

    /// Respond on the actual PM wire protocol; switch the reported view without
    /// dropping connections so a transport error cannot mask a routing bug.
    async fn heartbeat_peer(listener: TcpListener, view: Arc<Mutex<(String, i32)>>, version: u64) {
        while let Ok((socket, _)) = listener.accept().await {
            let view = view.clone();
            tokio::spawn(async move {
                let (rd, wr) = socket.into_split();
                let mut reader = FramedRead::new(rd, make_codec());
                let mut writer = FramedWrite::new(wr, make_codec());
                while let Some(Ok(mut frame)) = reader.next().await {
                    let (wire_id, op, _) = decode_header(&mut frame).unwrap();
                    let req = PingReq::decode(frame).unwrap();
                    let (leader, quorum_code) = view.lock().await.clone();
                    let code = match OpCode::try_from(op as i32).unwrap() {
                        OpCode::OpPing => STATUS_OK,
                        OpCode::OpQuorumPing => quorum_code,
                        other => panic!("unexpected heartbeat operation {other:?}"),
                    };
                    let reply = PingResp {
                        req_id: req.req_id,
                        status: Some(Status {
                            code,
                            ..Default::default()
                        }),
                        server_config_version: if code == STATUS_OK { version } else { 0 },
                        num_shards: 1,
                        shard_leaders: vec![leader],
                        ..Default::default()
                    };
                    if writer
                        .send(encode_proto_frame(wire_id, op, 0, &reply))
                        .await
                        .is_err()
                    {
                        break;
                    }
                }
            });
        }
    }

    #[tokio::test]
    async fn quorum_heartbeat_rediscovery_skips_a_reachable_peer_with_no_leader() {
        let old = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let uninformed = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let new = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let old_addr = old.local_addr().unwrap().to_string();
        let uninformed_addr = uninformed.local_addr().unwrap().to_string();
        let new_addr = new.local_addr().unwrap().to_string();
        let old_view = Arc::new(Mutex::new((old_addr.clone(), STATUS_OK)));
        let peers = [
            tokio::spawn(heartbeat_peer(old, old_view.clone(), 1)),
            tokio::spawn(heartbeat_peer(
                uninformed,
                Arc::new(Mutex::new((String::new(), STATUS_NOT_LEADER))),
                1,
            )),
            tokio::spawn(heartbeat_peer(
                new,
                Arc::new(Mutex::new((new_addr.clone(), STATUS_OK))),
                2,
            )),
        ];
        let (client, _push) = PmClient::start(
            format!("{old_addr},{uninformed_addr},{new_addr}"),
            "failover-test".into(),
            1,
            Duration::from_secs(60),
        )
        .await
        .unwrap();
        let req = PingReq::default();
        let timeout = Duration::from_secs(1);
        let before = client.call_quorum_ping(&req, timeout).await.unwrap();
        assert_eq!(before.server_config_version, 1);
        old_view.lock().await.1 = STATUS_QUORUM_UNAVAILABLE;
        let local = client.call_ping(&req, timeout).await.unwrap();
        assert_eq!(local.server_config_version, 1);
        let after = client.call_quorum_ping(&req, timeout).await.unwrap();
        assert_eq!(after.status.unwrap().code, STATUS_OK);
        assert_eq!(after.server_config_version, 2);
        for peer in peers {
            peer.abort();
        }
    }

    #[tokio::test]
    async fn bg_guard_stops_background_task_when_last_handle_drops() {
        let shutdown = Arc::new(AtomicBool::new(false));
        let notify = Arc::new(Notify::new());
        let guard = Arc::new(BgGuard {
            shutdown: shutdown.clone(),
            notify: notify.clone(),
        });
        let guard_clone = guard.clone();

        let (done_tx, mut done_rx) = oneshot::channel();
        tokio::spawn(async move {
            loop {
                if shutdown.load(Ordering::SeqCst) {
                    break;
                }
                tokio::select! {
                    biased;
                    _ = notify.notified() => break,
                    _ = tokio::time::sleep(Duration::from_secs(60)) => {}
                }
            }
            let _ = done_tx.send(());
        });

        drop(guard_clone);
        tokio::time::sleep(Duration::from_millis(10)).await;
        assert!(done_rx.try_recv().is_err());

        drop(guard);
        tokio::time::timeout(Duration::from_millis(500), done_rx)
            .await
            .expect("background task should exit promptly after last BgGuard drops")
            .unwrap();
    }
}

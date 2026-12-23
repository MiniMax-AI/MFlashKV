use std::{
    future::Future,
    io,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
};

use bytes::Bytes;
use dashmap::DashMap;
use futures::StreamExt;
use prost::Message;
use tokio::{
    io::AsyncReadExt,
    net::TcpListener,
    runtime::Handle,
    sync::{mpsc, Semaphore},
};
use tokio_util::codec::{FramedRead, FramedWrite};

use pm_proto::{
    rdma::{RdmaChannel, RdmaUdReactorPool, RDMA_UD_HANDSHAKE_LEN, RDMA_UD_HANDSHAKE_MAGIC},
    transport::*,
};

#[derive(Clone)]
pub enum ClientSink {
    Tcp(mpsc::Sender<Bytes>),
    Rdma(Arc<RdmaChannel>),
}

impl ClientSink {
    #[inline]
    pub fn try_push(&self, frame: Bytes) -> bool {
        match self {
            ClientSink::Tcp(tx) => tx.try_send(frame).is_ok(),
            ClientSink::Rdma(ch) => ch.send(frame).is_ok(),
        }
    }

    /// Non-blocking reply send with async fallback if a TCP outbound channel is temporarily full.
    #[inline]
    pub fn send_reply(&self, frame: Bytes, rt_handle: &Handle) {
        match self {
            ClientSink::Rdma(ch) => {
                let _ = ch.send(frame);
            }
            ClientSink::Tcp(tx) => {
                if let Err(mpsc::error::TrySendError::Full(f)) = tx.try_send(frame) {
                    let tx_c = tx.clone();
                    rt_handle.spawn(async move {
                        let _ = tx_c.send(f).await;
                    });
                }
            }
        }
    }
}

/// Outcome of attempting to handle a request synchronously on the I/O thread without `tokio::spawn`.
pub enum DispatchOutcome {
    /// Response is ready immediately (Mode B alloc, Ping, dedup hit, NOT_LEADER).
    Immediate(Bytes),
    /// Submitted asynchronously via zero-spawn direct callback (Mode A CommitBatcher).
    Dispatched,
    /// Rare slow path requiring an async Tokio task (e.g. reserve chunk exhaustion, Attach/Release).
    FallbackSlowPath,
}

#[derive(Clone, Default)]
pub struct BroadcastHub {
    conns: Arc<DashMap<u64, ClientSink>>,
    next_conn_id: Arc<AtomicU64>,
}

impl BroadcastHub {
    pub fn register_tcp(&self, tx: mpsc::Sender<Bytes>) -> u64 {
        let id = self.next_conn_id.fetch_add(1, Ordering::Relaxed);
        self.conns.insert(id, ClientSink::Tcp(tx));
        id
    }

    pub fn register_rdma(&self, ch: Arc<RdmaChannel>) -> u64 {
        let id = self.next_conn_id.fetch_add(1, Ordering::Relaxed);
        self.conns.insert(id, ClientSink::Rdma(ch));
        id
    }

    pub fn unregister(&self, id: u64) {
        self.conns.remove(&id);
    }

    pub fn active_conns(&self) -> usize {
        self.conns.len()
    }

    /// Non-blocking Server -> Client broadcast (`req_id == 0`) across both TCP and RDMA clients.
    pub fn broadcast<M: Message>(&self, op: u16, msg: &M) -> usize {
        let frame = encode_proto_frame(PUSH_REQ_ID, op, 0, msg);
        let mut sent = 0;
        for entry in self.conns.iter() {
            if entry.value().try_push(frame.clone()) {
                sent += 1;
            }
        }
        sent
    }
}

/// Async handler variant supporting plain TCP and `"RMUD"` (standard cross-vendor
/// `IBV_QPT_UD`, O(1) hardware QPs) simultaneously on the same port.
/// Hot-path requests (`fast_handler`) execute inline without `tokio::spawn` or `Semaphore`.
pub async fn serve_async<Fast, Slow, Fut>(
    listener: TcpListener,
    max_inflight_per_conn: usize,
    hub: BroadcastHub,
    rdma_ud_pool: Option<Arc<RdmaUdReactorPool>>,
    fast_handler: Fast,
    slow_handler: Slow,
) -> io::Result<()>
where
    Fast: Fn(u64, u16, &Bytes, &ClientSink, &Handle) -> DispatchOutcome + Send + Sync + 'static,
    Slow: Fn(u64, u16, Bytes) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Bytes> + Send + 'static,
{
    let fast_handler = Arc::new(fast_handler);
    let slow_handler = Arc::new(slow_handler);
    let rt_handle = Handle::current();

    loop {
        let (mut stream, _) = listener.accept().await?;
        let _ = stream.set_nodelay(true);
        let (fast_handler, slow_handler, hub, rdma_ud_pool, rt_handle) = (
            fast_handler.clone(),
            slow_handler.clone(),
            hub.clone(),
            rdma_ud_pool.clone(),
            rt_handle.clone(),
        );

        tokio::spawn(async move {
            let mut first4 = [0u8; 4];
            if stream.read_exact(&mut first4).await.is_err() {
                return;
            }

            if first4 == RDMA_UD_HANDSHAKE_MAGIC {
                let Some(ud_pool) = rdma_ud_pool else {
                    eprintln!(
                        "[pm_server] rejected RDMA client handshake (pass --client-transport rdma)"
                    );
                    return;
                };
                let mut hs_buf = [0u8; RDMA_UD_HANDSHAKE_LEN];
                hs_buf[0..4].copy_from_slice(&first4);
                if stream.read_exact(&mut hs_buf[4..]).await.is_err() {
                    return;
                }
                let Ok(std_stream) = stream.into_std() else {
                    return;
                };

                let sem = Arc::new(Semaphore::new(max_inflight_per_conn.max(1)));
                // A close before registration leaves None. Otherwise the close
                // callback gets the published id and removes it exactly once.
                let conn_id_holder = Arc::new(std::sync::OnceLock::new());
                let conn_id_close = conn_id_holder.clone();
                let hub_close = hub.clone();

                match ud_pool
                    .accept(
                        std_stream,
                        hs_buf,
                        move |mut frame, ch| {
                            if frame.len() < HDR_LEN {
                                return;
                            }
                            let req_id = u64::from_be_bytes(frame[0..8].try_into().unwrap());
                            let op = u16::from_be_bytes(frame[8..10].try_into().unwrap());
                            bytes::Buf::advance(&mut frame, HDR_LEN);
                            let body = frame;
                            let sink = ClientSink::Rdma(ch.clone());
                            match fast_handler(req_id, op, &body, &sink, &rt_handle) {
                                DispatchOutcome::Immediate(resp) => {
                                    let _ = ch.send(resp);
                                }
                                DispatchOutcome::Dispatched => {}
                                DispatchOutcome::FallbackSlowPath => {
                                    let (h, ch_reply, sem_c) =
                                        (slow_handler.clone(), ch.clone(), sem.clone());
                                    rt_handle.spawn(async move {
                                        let Ok(_permit) = sem_c.acquire_owned().await else {
                                            return;
                                        };
                                        let resp_frame = h(req_id, op, body).await;
                                        let _ = ch_reply.send(resp_frame);
                                    });
                                }
                            }
                        },
                        move || {
                            if let Some(&cid) = conn_id_close.get_or_init(|| None).as_ref() {
                                hub_close.unregister(cid);
                            }
                        },
                    )
                    .await
                {
                    Ok(ch) => {
                        let cid = hub.register_rdma(ch);
                        if conn_id_holder.set(Some(cid)).is_err() {
                            hub.unregister(cid);
                        }
                    }
                    Err(e) => {
                        eprintln!("[pm_server] RDMA-UD client accept failed: {e}");
                    }
                }
                return;
            }

            // Standard TCP length-delimited client connection.
            let (rd, wr) = stream.into_split();
            let (tx, rx) = mpsc::channel(WRITE_CHAN_CAP);
            let conn_id = hub.register_tcp(tx.clone());
            let sink = ClientSink::Tcp(tx.clone());
            let sem = Arc::new(Semaphore::new(max_inflight_per_conn.max(1)));

            tokio::spawn(writer_loop(rx, FramedWrite::new(wr, make_codec())));

            let chained = io::Cursor::new(first4).chain(rd);
            let mut reader = FramedRead::with_capacity(chained, make_codec(), 64 * 1024);
            while let Some(Ok(mut frame)) = reader.next().await {
                let Some((req_id, op, _flags)) = decode_header(&mut frame) else {
                    continue;
                };
                let body = frame.freeze();
                match fast_handler(req_id, op, &body, &sink, &rt_handle) {
                    DispatchOutcome::Immediate(resp) => {
                        if tx.send(resp).await.is_err() {
                            break;
                        }
                    }
                    DispatchOutcome::Dispatched => {}
                    DispatchOutcome::FallbackSlowPath => {
                        let Ok(permit) = sem.clone().acquire_owned().await else {
                            break;
                        };
                        let (h, tx) = (slow_handler.clone(), tx.clone());
                        tokio::spawn(async move {
                            let _permit = permit;
                            let resp_frame = h(req_id, op, body).await;
                            let _ = tx.send(resp_frame).await;
                        });
                    }
                }
            }
            hub.unregister(conn_id);
        });
    }
}

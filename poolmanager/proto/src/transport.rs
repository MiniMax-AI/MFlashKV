use bytes::{Buf, BufMut, Bytes, BytesMut};
use dashmap::DashMap;
use futures::SinkExt;
use prost::Message;
use tokio::sync::{mpsc, oneshot};
use tokio_util::codec::{FramedWrite, LengthDelimitedCodec};

pub const HDR_LEN: usize = 12; // 8B req_id + 2B op + 2B flags
pub const MAX_FRAME_LEN: usize = 16 * 1024 * 1024;
pub const WRITE_CHAN_CAP: usize = 8192;
pub const MAX_FLUSH_BATCH: usize = 256;
pub const PUSH_REQ_ID: u64 = 0;

pub const FLAG_ERR: u16 = 0x0001;

pub const STATUS_OK: i32 = 0;
pub const STATUS_NOT_LEADER: i32 = 10;
pub const STATUS_RETRY_LATER: i32 = 11;

/// Deterministic 64-bit FNV-1a hash shared by server and client for Multi-Raft shard routing
/// and per-client idempotency dedup keying.
#[inline]
pub fn fnv1a_64(s: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in s.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Deterministic static hash shard assignment for Multi-Raft (`0..num_shards`).
#[inline]
pub fn shard_for_session(session_id: &str, num_shards: usize) -> usize {
    if num_shards <= 1 {
        0
    } else {
        (fnv1a_64(session_id) as usize) % num_shards
    }
}

pub type PendingMap = DashMap<u64, oneshot::Sender<(u16, Bytes)>>;

pub fn make_codec() -> LengthDelimitedCodec {
    LengthDelimitedCodec::builder()
        .length_field_length(4)
        .max_frame_length(MAX_FRAME_LEN)
        .new_codec()
}

/// Zero-intermediate-copy frame encoder: encodes 12B header + Protobuf message directly into one BytesMut.
#[inline]
pub fn encode_proto_frame<M: Message>(req_id: u64, op: u16, flags: u16, msg: &M) -> Bytes {
    let mut buf = BytesMut::with_capacity(HDR_LEN + msg.encoded_len());
    buf.put_u64(req_id);
    buf.put_u16(op);
    buf.put_u16(flags);
    let _ = msg.encode(&mut buf);
    buf.freeze()
}

/// Encode 12B header + raw payload bytes (e.g., bincode Raft RPC frames).
#[inline]
pub fn encode_raw_frame(req_id: u64, op: u16, flags: u16, payload: &[u8]) -> Bytes {
    let mut buf = BytesMut::with_capacity(HDR_LEN + payload.len());
    buf.put_u64(req_id);
    buf.put_u16(op);
    buf.put_u16(flags);
    buf.put_slice(payload);
    buf.freeze()
}

#[inline]
pub fn encode_empty_frame(req_id: u64, op: u16, flags: u16) -> Bytes {
    let mut buf = BytesMut::with_capacity(HDR_LEN);
    buf.put_u64(req_id);
    buf.put_u16(op);
    buf.put_u16(flags);
    buf.freeze()
}

#[inline]
pub fn decode_header(frame: &mut BytesMut) -> Option<(u64, u16, u16)> {
    if frame.len() < HDR_LEN {
        return None;
    }
    Some((frame.get_u64(), frame.get_u16(), frame.get_u16()))
}

/// Batched writer task: drains up to MAX_FLUSH_BATCH queued frames before flushing once,
/// cutting write syscalls under concurrency while bounding batching delay.
pub async fn writer_loop<W: tokio::io::AsyncWrite + Unpin>(
    mut rx: mpsc::Receiver<Bytes>,
    mut sink: FramedWrite<W, LengthDelimitedCodec>,
) {
    sink.set_backpressure_boundary(256 * 1024);
    while let Some(first) = rx.recv().await {
        if sink.feed(first).await.is_err() {
            break;
        }
        for _ in 1..MAX_FLUSH_BATCH {
            match rx.try_recv() {
                Ok(more) => {
                    if sink.feed(more).await.is_err() {
                        return;
                    }
                }
                Err(_) => break,
            }
        }
        if <FramedWrite<W, LengthDelimitedCodec> as SinkExt<Bytes>>::flush(&mut sink)
            .await
            .is_err()
        {
            break;
        }
    }
}

/// RAII guard removing in-flight `req_id` only if cancelled/timed out before response removal.
pub struct InFlightGuard<'a> {
    id: u64,
    map: &'a PendingMap,
    armed: bool,
}

impl<'a> InFlightGuard<'a> {
    #[inline]
    pub fn new(id: u64, map: &'a PendingMap) -> Self {
        Self { id, map, armed: true }
    }

    #[inline]
    pub fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for InFlightGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        if self.armed {
            self.map.remove(&self.id);
        }
    }
}

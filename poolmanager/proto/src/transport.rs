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
/// The grow does not match the current owner total or cannot be replayed.
pub const STATUS_OWNER_MISMATCH: i32 = 12;
/// The serving node could not confirm a quorum. Try rediscovering the leader.
pub const STATUS_QUORUM_UNAVAILABLE: i32 = 13;

/// Deterministic 64-bit FNV-1a hash shared by server and client for Multi-Raft shard routing.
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
        (fnv1a_64(session_id) % num_shards as u64) as usize
    }
}

/// `None` means the client must split the batch; the server rejects it as a single RPC.
#[inline]
pub fn request_shard<'a>(
    num_shards: usize,
    mut sessions: impl Iterator<Item = &'a str>,
) -> Option<usize> {
    if num_shards <= 1 {
        return Some(0);
    }
    let Some(first) = sessions.next() else {
        return Some(0);
    };
    let shard = shard_for_session(first, num_shards);
    sessions
        .all(|session| shard_for_session(session, num_shards) == shard)
        .then_some(shard)
}

// This hand-off is local to the process. The wire header stays unchanged.
pub struct PendingReply {
    pub flags: u16,
    pub body: Bytes,
    #[cfg(feature = "otel")]
    pub delivered: std::time::Instant,
}

impl PendingReply {
    #[inline]
    pub fn new(flags: u16, body: Bytes) -> Self {
        Self {
            flags,
            body,
            #[cfg(feature = "otel")]
            delivered: std::time::Instant::now(),
        }
    }
}

pub type PendingMap = DashMap<u64, oneshot::Sender<PendingReply>>;

pub fn make_codec() -> LengthDelimitedCodec {
    LengthDelimitedCodec::builder()
        .length_field_length(4)
        .max_frame_length(MAX_FRAME_LEN)
        .new_codec()
}

// Share a small backing allocation across consecutive frames on one thread.
// A frozen prefix may outlive the thread or be held for UD retransmission.
// Only reclaim when BytesMut confirms that no outstanding prefix aliases it.
const FRAME_PAGE: usize = 8192;
thread_local! {
    static FRAME_SPARE: std::cell::Cell<BytesMut> = std::cell::Cell::new(BytesMut::new());
    static FRAME_TAIL: std::cell::Cell<BytesMut> = std::cell::Cell::new(BytesMut::new());
}

#[inline]
pub fn frame_buffer(needed: usize) -> BytesMut {
    if needed > FRAME_PAGE / 4 {
        return BytesMut::with_capacity(needed);
    }
    let mut tail = FRAME_TAIL.with(std::cell::Cell::take);
    if !tail.try_reclaim(needed) {
        // Alternate two pages when the last send still holds a slice.
        tail = FRAME_SPARE.with(|spare| spare.replace(tail));
        if !tail.try_reclaim(needed) {
            tail = BytesMut::with_capacity(FRAME_PAGE);
        }
    }
    tail
}

#[inline]
pub fn freeze_frame(mut buf: BytesMut) -> Bytes {
    if buf.capacity() > FRAME_PAGE || buf.len() > FRAME_PAGE / 4 {
        return buf.freeze();
    }
    let frame = buf.split().freeze();
    FRAME_TAIL.with(|tail| tail.set(buf));
    frame
}

#[inline]
pub fn copy_frame(payload: &[u8]) -> Bytes {
    let mut buf = frame_buffer(payload.len());
    buf.extend_from_slice(payload);
    freeze_frame(buf)
}

/// Zero-intermediate-copy frame encoder: encodes 12B header + Protobuf message directly into one BytesMut.
#[inline]
pub fn encode_proto_frame<M: Message>(req_id: u64, op: u16, flags: u16, msg: &M) -> Bytes {
    let mut buf = frame_buffer(HDR_LEN + msg.encoded_len());
    buf.put_u64(req_id);
    buf.put_u16(op);
    buf.put_u16(flags);
    let _ = msg.encode(&mut buf);
    freeze_frame(buf)
}

#[inline]
pub fn encode_empty_frame(req_id: u64, op: u16, flags: u16) -> Bytes {
    let mut buf = frame_buffer(HDR_LEN);
    buf.put_u64(req_id);
    buf.put_u16(op);
    buf.put_u16(flags);
    freeze_frame(buf)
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

#[cfg(test)]
mod frame_tests {
    use super::*;

    #[test]
    fn session_shard_is_independent_of_batch_composition() {
        assert_eq!(shard_for_session("a", 7), 5);
        assert_eq!(shard_for_session("a", 4), 0);
        assert_eq!(shard_for_session("b", 4), 1);
        assert_eq!(request_shard(4, ["b"].into_iter()), Some(1));
        assert_eq!(request_shard(4, ["f", "b", "f"].into_iter()), Some(1));
        assert_eq!(request_shard(4, ["b", "f"].into_iter()), Some(1));
        assert_eq!(request_shard(4, ["b", "f", "a"].into_iter()), None);
        assert_eq!(request_shard(4, ["a", "f", "b"].into_iter()), None);
        assert_eq!(request_shard(1, ["a", "b"].into_iter()), Some(0));
        assert_eq!(request_shard(4, std::iter::empty()), Some(0));
    }

    #[test]
    fn immutable_prefix_survives_reuse_and_retransmission() {
        FRAME_TAIL.with(|tail| tail.set(BytesMut::new()));
        let first = copy_frame(&[7; 80]);
        let retry = first.clone();
        let next = copy_frame(&[8; 32]);
        assert_eq!(next.as_ptr(), first.as_ptr().wrapping_add(80));
        drop(first);
        for byte in 0..=255 {
            let frame = copy_frame(&[byte; 128]);
            assert_eq!(&frame[..], &[byte; 128]);
        }
        assert_eq!(&retry[..], &[7; 80]);
        assert_eq!(&next[..], &[8; 32]);
        assert_eq!(copy_frame(&[1; FRAME_PAGE * 2]).len(), FRAME_PAGE * 2);
    }
}

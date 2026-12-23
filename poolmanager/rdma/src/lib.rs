//! PM RDMA transport. RC carries Raft traffic and UD serves client requests.

use std::env;
use std::io;

use bytes::{Bytes, BytesMut};
use pm_proto::transport::{copy_frame, MAX_FRAME_LEN};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum RdmaError {
    #[error("RDMA transport requires building on Linux with `--features rdma`")]
    NotCompiled,
    #[error("invalid RDMA device name '{0}'")]
    InvalidDeviceName(String),
    #[error("failed to open RDMA device (dev={dev:?}, port={port}, gid_idx={gid_idx})")]
    OpenDevice {
        dev: Option<String>,
        port: i32,
        gid_idx: i32,
    },
    #[error("invalid peer address '{0}'")]
    InvalidPeerAddr(String),
    #[error("invalid RDMA handshake magic")]
    InvalidHandshakeMagic,
    #[error("RDMA channel closed")]
    ChannelClosed,
    #[error("RDMA channel closing or reactor shutting down")]
    ChannelClosing,
    #[error("RDMA reactor registration timed out")]
    ReactorRegisterTimeout,
    #[error("RDMA native operation failed: {0}")]
    NativeOp(String),
    #[error("blocking task join error: {0}")]
    Join(#[from] tokio::task::JoinError),
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
}

pub type RdmaResult<T> = Result<T, RdmaError>;

pub const RDMA_HANDSHAKE_MAGIC: [u8; 4] = *b"RDMA";
pub const RDMA_UD_HANDSHAKE_MAGIC: [u8; 4] = *b"RMUD";
pub const RDMA_HANDSHAKE_LEN: usize = 40;
pub const RDMA_UD_HANDSHAKE_LEN: usize = 40;
pub const RDMA_RAFT_SLOT_SIZE: u32 = 32768;
pub const RDMA_CHUNK_HDR_LEN: usize = 12;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransportKind {
    Tcp,
    Rdma,
}

#[derive(Clone, Debug)]
pub struct RdmaConfig {
    pub dev: Option<String>,
    pub port_num: i32,
    pub gid_idx: i32,
    pub poll_us: u64,
}

impl Default for RdmaConfig {
    fn default() -> Self {
        Self {
            dev: None,
            port_num: 1,
            gid_idx: -1, // auto-detect IPv4 RoCEv2 GID
            poll_us: 50, // hybrid adaptive polling: 50us busy-poll then sleep on comp_channel
        }
    }
}

/// Parsed client address string supporting plain TCP (`h1:p,h2:p`) and standard cross-vendor
/// RDMA (`rdma://...`), with env var overrides (`PM_RDMA_DEV`, `PM_RDMA_GID_IDX`, `PM_RDMA_POLL_US`).
#[derive(Clone, Debug)]
pub struct ParsedClientTarget {
    pub endpoints: Vec<String>,
    pub rdma: Option<RdmaConfig>,
}

pub fn parse_client_target(raw: &str) -> ParsedClientTarget {
    let trimmed = raw.trim();
    let (is_rdma, rest) = if let Some(s) = trimmed.strip_prefix("rdma://") {
        (true, s)
    } else if let Some(s) = trimmed.strip_prefix("tcp://") {
        (false, s)
    } else {
        (false, trimmed)
    };

    let (hosts_part, query_part) = match rest.split_once('?') {
        Some((h, q)) => (h, Some(q)),
        None => (rest, None),
    };

    let endpoints: Vec<String> = hosts_part
        .split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_owned())
        .collect();

    if !is_rdma {
        return ParsedClientTarget {
            endpoints,
            rdma: None,
        };
    }

    let mut cfg = RdmaConfig::default();
    if let Ok(v) = env::var("PM_RDMA_DEV") {
        if !v.trim().is_empty() {
            cfg.dev = Some(v.trim().to_owned());
        }
    }
    if let Ok(v) = env::var("PM_RDMA_GID_IDX") {
        if let Ok(n) = v.trim().parse::<i32>() {
            cfg.gid_idx = n;
        }
    }
    if let Ok(v) = env::var("PM_RDMA_POLL_US") {
        if let Ok(n) = v.trim().parse::<u64>() {
            cfg.poll_us = n;
        }
    }

    if let Some(q) = query_part {
        for kv in q.split('&') {
            if let Some((k, v)) = kv.split_once('=') {
                match k.trim() {
                    "dev" if !v.trim().is_empty() => cfg.dev = Some(v.trim().to_owned()),
                    "gid" | "gid_idx" => {
                        if let Ok(n) = v.trim().parse::<i32>() {
                            cfg.gid_idx = n;
                        }
                    }
                    "poll_us" => {
                        if let Ok(n) = v.trim().parse::<u64>() {
                            cfg.poll_us = n;
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    ParsedClientTarget {
        endpoints,
        rdma: Some(cfg),
    }
}

/// Ordered chunk reassembler for RC QP messages (single-chunk fast path + multi-chunk fallback).
pub struct ChunkReassembler {
    buf: BytesMut,
    expected_total: usize,
    expected_cnt: u16,
    next_idx: u16,
}

impl ChunkReassembler {
    pub fn new() -> Self {
        Self {
            buf: BytesMut::new(),
            expected_total: 0,
            expected_cnt: 0,
            next_idx: 0,
        }
    }

    pub fn push_chunk(
        &mut self,
        total_len: u32,
        chunk_idx: u16,
        chunk_cnt: u16,
        payload: &[u8],
    ) -> Option<Bytes> {
        let total = total_len as usize;
        if chunk_cnt == 0 || total > MAX_FRAME_LEN {
            self.reset();
            return None;
        }
        if chunk_cnt == 1 && chunk_idx == 0 {
            self.reset();
            if payload.len() >= total {
                return Some(copy_frame(&payload[..total]));
            }
            return None;
        }
        if chunk_idx == 0 {
            self.buf.clear();
            self.buf.reserve(total);
            self.expected_total = total;
            self.expected_cnt = chunk_cnt;
            self.next_idx = 0;
        }
        if chunk_idx != self.next_idx || chunk_cnt != self.expected_cnt {
            self.reset();
            return None;
        }
        self.buf.extend_from_slice(payload);
        self.next_idx += 1;
        if self.next_idx == self.expected_cnt {
            let mut full = self.buf.split();
            let expected = self.expected_total;
            self.reset();
            if full.len() >= expected {
                full.truncate(expected);
                return Some(full.freeze());
            }
        }
        None
    }

    fn reset(&mut self) {
        self.buf.clear();
        self.expected_total = 0;
        self.expected_cnt = 0;
        self.next_idx = 0;
    }
}

impl Default for ChunkReassembler {
    fn default() -> Self {
        Self::new()
    }
}

const UD_REASM_MAX_PARTIALS: usize = 32;

struct UdPartialMsg {
    msg_id: u32,
    total_len: usize,
    chunk_cnt: u16,
    received_cnt: u16,
    mask_lo: u64,
    extra_seen: Vec<bool>,
    buf: Vec<u8>,
}

/// Out-of-order, loss-tolerant, strictly bounded multi-chunk reassembler for `IBV_QPT_UD`.
/// Single-chunk frames (`chunk_cnt == 1`) bypass all state in O(1).
pub struct UdChunkReassembler {
    partials: std::collections::VecDeque<UdPartialMsg>,
}

impl UdChunkReassembler {
    pub fn new() -> Self {
        Self {
            partials: std::collections::VecDeque::new(),
        }
    }

    #[inline]
    pub fn push_chunk(
        &mut self,
        msg_id: u32,
        total_len: u32,
        chunk_idx: u16,
        chunk_cnt: u16,
        chunk_stride: usize,
        payload: &[u8],
    ) -> Option<Bytes> {
        let total = total_len as usize;
        if chunk_cnt == 0 || chunk_idx >= chunk_cnt || total > MAX_FRAME_LEN || chunk_stride == 0 {
            return None;
        }
        // Fast path: 1-chunk datagram (zero map lookup, zero partial allocation).
        if chunk_cnt == 1 {
            if payload.len() >= total {
                return Some(copy_frame(&payload[..total]));
            }
            return None;
        }

        let offset = (chunk_idx as usize).saturating_mul(chunk_stride);
        if offset >= total {
            return None;
        }
        let need = (total - offset).min(chunk_stride);
        if payload.len() < need {
            return None;
        }

        let pos = self.partials.iter().position(|p| p.msg_id == msg_id);
        let idx = match pos {
            Some(i) => {
                if self.partials[i].total_len != total || self.partials[i].chunk_cnt != chunk_cnt {
                    self.partials.remove(i);
                    return None;
                }
                i
            }
            None => {
                if self.partials.len() >= UD_REASM_MAX_PARTIALS {
                    self.partials.pop_front();
                }
                let extra_seen = if chunk_cnt > 64 {
                    vec![false; chunk_cnt as usize]
                } else {
                    Vec::new()
                };
                self.partials.push_back(UdPartialMsg {
                    msg_id,
                    total_len: total,
                    chunk_cnt,
                    received_cnt: 0,
                    mask_lo: 0,
                    extra_seen,
                    buf: vec![0u8; total],
                });
                self.partials.len() - 1
            }
        };

        let slot = &mut self.partials[idx];
        let already_seen = if slot.chunk_cnt <= 64 {
            let bit = 1u64 << (chunk_idx as u32);
            let seen = (slot.mask_lo & bit) != 0;
            slot.mask_lo |= bit;
            seen
        } else {
            let s = slot.extra_seen[chunk_idx as usize];
            slot.extra_seen[chunk_idx as usize] = true;
            s
        };

        if !already_seen {
            slot.buf[offset..offset + need].copy_from_slice(&payload[..need]);
            slot.received_cnt += 1;
        }

        if slot.received_cnt == slot.chunk_cnt {
            let done = self.partials.remove(idx)?;
            return Some(Bytes::from(done.buf));
        }
        None
    }
}

impl Default for UdChunkReassembler {
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
pub fn chunk_count_for_len(len: usize, max_chunk_payload: usize) -> u16 {
    if len == 0 {
        1
    } else {
        len.div_ceil(max_chunk_payload.max(1)) as u16
    }
}

// Keep the C backend selected when both features are enabled.
#[cfg(all(feature = "rdma", target_os = "linux"))]
#[path = "ffi.rs"]
mod imp;

#[cfg(all(feature = "rdma-ibverbs", not(feature = "rdma"), target_os = "linux"))]
#[path = "verbs.rs"]
mod imp;

#[cfg(not(all(target_os = "linux", any(feature = "rdma", feature = "rdma-ibverbs"))))]
#[path = "stub.rs"]
mod imp;

pub use imp::{
    accept_rdma_channel, connect_rdma_channel, PmRdmaContext, RdmaChannel, RdmaUdReactorPool,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_reassembler_single_and_multi_chunk() {
        let mut r = ChunkReassembler::new();

        let small = b"hello-pm-rdma";
        let got = r.push_chunk(small.len() as u32, 0, 1, small).unwrap();
        assert_eq!(&got[..], small);

        let max_pay = RDMA_RAFT_SLOT_SIZE as usize - RDMA_CHUNK_HDR_LEN;
        let big: Vec<u8> = (0..(max_pay * 2 + 123)).map(|i| (i & 0xff) as u8).collect();
        let cnt = chunk_count_for_len(big.len(), max_pay);
        assert_eq!(cnt, 3);

        let mut out = None;
        for idx in 0..cnt {
            let start = idx as usize * max_pay;
            let end = (start + max_pay).min(big.len());
            out = r.push_chunk(big.len() as u32, idx, cnt, &big[start..end]);
            if idx + 1 < cnt {
                assert!(out.is_none());
            }
        }
        let full = out.expect("expected complete reassembled frame");
        assert_eq!(&full[..], &big[..]);
    }

    #[test]
    fn ud_chunk_reassembler_ooo_duplicate_and_bounded_eviction() {
        let mut r = UdChunkReassembler::new();
        let stride = 1008usize; // 1024B MTU - 16B UD header

        // 1. Single-chunk fast path
        let small = b"hello-pm-rdma-ud";
        let got = r
            .push_chunk(1, small.len() as u32, 0, 1, stride, small)
            .unwrap();
        assert_eq!(&got[..], small);

        // 2. Out-of-order + duplicate multi-chunk (3 chunks, delivered 2 -> 0 -> 2 -> 1)
        let big: Vec<u8> = (0..(stride * 2 + 321)).map(|i| (i % 251) as u8).collect();
        let c0 = &big[0..stride];
        let c1 = &big[stride..stride * 2];
        let c2 = &big[stride * 2..];
        assert!(r.push_chunk(7, big.len() as u32, 2, 3, stride, c2).is_none());
        assert!(r.push_chunk(7, big.len() as u32, 0, 3, stride, c0).is_none());
        assert!(r.push_chunk(7, big.len() as u32, 2, 3, stride, c2).is_none()); // dup
        let full = r
            .push_chunk(7, big.len() as u32, 1, 3, stride, c1)
            .expect("expected OOO reassembled frame");
        assert_eq!(&full[..], &big[..]);

        // 3. Bounded partial table under packet loss (never grows past UD_REASM_MAX_PARTIALS)
        for mid in 100..200u32 {
            assert!(r.push_chunk(mid, big.len() as u32, 0, 3, stride, c0).is_none());
        }
        assert_eq!(r.partials.len(), UD_REASM_MAX_PARTIALS);
    }

    #[test]
    fn parse_client_target_tcp_and_rdma_uri() {
        let t = parse_client_target("10.0.0.1:9527, 10.0.0.2:9527");
        assert!(t.rdma.is_none());
        assert_eq!(t.endpoints, vec!["10.0.0.1:9527", "10.0.0.2:9527"]);

        let r = parse_client_target(
            "rdma://10.111.39.14:19527,10.111.39.15:19527?dev=mlx5_bond_0&gid=3&poll_us=25",
        );
        assert_eq!(r.endpoints, vec!["10.111.39.14:19527", "10.111.39.15:19527"]);
        let rc = r.rdma.expect("expected rdma config");
        assert_eq!(rc.dev.as_deref(), Some("mlx5_bond_0"));
        assert_eq!(rc.gid_idx, 3);
        assert_eq!(rc.poll_us, 25);
    }
}

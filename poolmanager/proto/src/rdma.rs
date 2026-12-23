use std::env;
use std::io;
#[allow(unused_imports)]
use std::sync::Arc;
#[cfg(all(feature = "rdma", target_os = "linux"))]
use std::collections::{HashMap, VecDeque};
#[cfg(all(feature = "rdma", target_os = "linux"))]
use std::ffi::{CStr, CString};
#[cfg(all(feature = "rdma", target_os = "linux"))]
use std::fmt;
#[cfg(all(feature = "rdma", target_os = "linux"))]
use std::io::{Read, Write};
#[cfg(all(feature = "rdma", target_os = "linux"))]
use std::net::{Ipv4Addr, SocketAddr, TcpStream, ToSocketAddrs};
#[cfg(all(feature = "rdma", target_os = "linux"))]
use std::os::raw::{c_char, c_int, c_void};
#[cfg(all(feature = "rdma", target_os = "linux"))]
use std::os::unix::io::{FromRawFd, IntoRawFd};
#[cfg(all(feature = "rdma", target_os = "linux"))]
use std::sync::{
    atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering},
    mpsc as std_mpsc, Mutex,
};
#[cfg(all(feature = "rdma", target_os = "linux"))]
use std::thread::JoinHandle;
#[cfg(all(feature = "rdma", target_os = "linux"))]
use std::time::{Duration, Instant};

use bytes::{Bytes, BytesMut};
use thiserror::Error;

use crate::transport::MAX_FRAME_LEN;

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
                return Some(crate::transport::copy_frame(&payload[..total]));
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
                return Some(crate::transport::copy_frame(&payload[..total]));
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

// ============================================================================
// Real Linux libibverbs RDMA backend (`--features rdma`)
// ============================================================================
#[cfg(all(feature = "rdma-ibverbs", not(feature = "rdma"), target_os = "linux"))]
#[path = "rdma_ibverbs.rs"]
mod imp;

#[cfg(all(feature = "rdma", target_os = "linux"))]
mod imp {
    use super::*;

    #[repr(C)]
    struct PmRdmaCtx {
        _private: [u8; 0],
    }

    #[repr(C)]
    struct PmRdmaConn {
        _private: [u8; 0],
    }

    #[repr(C)]
    struct PmRdmaUdReactor {
        _private: [u8; 0],
    }

    #[repr(C)]
    struct PmRdmaUdPeer {
        _private: [u8; 0],
    }

    #[repr(C, packed)]
    #[derive(Clone, Copy)]
    pub struct PmRdmaHandshake {
        pub magic: u32,
        pub version: u16,
        pub mtu: u16,
        pub qpn: u32,
        pub psn: u32,
        pub gid: [u8; 16],
        pub slot_size: u32,
        pub rq_credits: u32,
    }

    #[repr(C, packed)]
    #[derive(Clone, Copy)]
    pub struct PmRdmaUdHandshake {
        pub magic: u32,
        pub version: u16,
        pub mtu: u16,
        pub qpn: u32,
        pub peer_id: u32,
        pub gid: [u8; 16],
        pub max_payload: u32,
        pub reserved: u32,
    }

    type PmRdmaChunkCb = extern "C" fn(
        ctx: *mut c_void,
        total_len: u32,
        chunk_idx: u16,
        chunk_cnt: u16,
        payload: *const u8,
        payload_len: u32,
    );

    type PmRdmaUdChunkCb = extern "C" fn(
        ctx: *mut c_void,
        local_peer_id: u32,
        src_qpn: u32,
        msg_id: u32,
        total_len: u32,
        chunk_idx: u16,
        chunk_cnt: u16,
        payload: *const u8,
        payload_len: u32,
    );

    type PmRdmaUdSendDoneCb = extern "C" fn(ctx: *mut c_void);

    extern "C" {
        fn pm_rdma_ctx_open(
            dev_name: *const c_char,
            port_num: c_int,
            gid_idx: c_int,
            bind_ipv4_be: u32,
            resolved_info_buf: *mut c_char,
            resolved_info_len: usize,
        ) -> *mut PmRdmaCtx;
        fn pm_rdma_ctx_close(ctx: *mut PmRdmaCtx);

        fn pm_rdma_conn_create(
            ctx: *mut PmRdmaCtx,
            ctrl_fd: c_int,
            seed: u32,
            slot_size: u32,
            out_hs: *mut PmRdmaHandshake,
        ) -> *mut PmRdmaConn;
        fn pm_rdma_conn_connect(conn: *mut PmRdmaConn, peer_hs: *const PmRdmaHandshake) -> c_int;
        fn pm_rdma_conn_destroy(conn: *mut PmRdmaConn);
        fn pm_rdma_conn_max_chunk_payload(conn: *const PmRdmaConn) -> u32;
        fn pm_rdma_conn_wake(conn: *mut PmRdmaConn);
        fn pm_rdma_conn_send_budget(conn: *const PmRdmaConn) -> c_int;
        fn pm_rdma_conn_stage_chunk(
            conn: *mut PmRdmaConn,
            total_len: u32,
            chunk_idx: u16,
            chunk_cnt: u16,
            payload: *const u8,
            payload_len: u32,
        ) -> c_int;
        fn pm_rdma_conn_flush_tx(conn: *mut PmRdmaConn) -> c_int;
        fn pm_rdma_conn_maybe_flush_credits(conn: *mut PmRdmaConn, threshold: u32) -> c_int;
        fn pm_rdma_conn_poll(
            conn: *mut PmRdmaConn,
            cb: Option<PmRdmaChunkCb>,
            cb_ctx: *mut c_void,
        ) -> c_int;
        fn pm_rdma_conn_arm_cq(conn: *mut PmRdmaConn) -> c_int;
        fn pm_rdma_conn_wait(conn: *mut PmRdmaConn, timeout_ms: c_int) -> c_int;
        fn pm_rdma_conn_ctrl_closed(conn: *mut PmRdmaConn) -> c_int;

        fn pm_rdma_ud_reactor_create(
            ctx: *mut PmRdmaCtx,
            cq_depth: u32,
            rx_slots: u32,
        ) -> *mut PmRdmaUdReactor;
        fn pm_rdma_ud_reactor_destroy(r: *mut PmRdmaUdReactor);
        fn pm_rdma_ud_reactor_wake(r: *mut PmRdmaUdReactor);
        fn pm_rdma_ud_reactor_fill_handshake(
            r: *const PmRdmaUdReactor,
            local_peer_id: u32,
            out_hs: *mut PmRdmaUdHandshake,
        );
        fn pm_rdma_ud_peer_create(
            r: *mut PmRdmaUdReactor,
            ctrl_fd: c_int,
            local_peer_id: u32,
            peer_hs: *const PmRdmaUdHandshake,
        ) -> *mut PmRdmaUdPeer;
        fn pm_rdma_ud_peer_destroy(peer: *mut PmRdmaUdPeer);
        fn pm_rdma_ud_peer_remote_qpn(peer: *const PmRdmaUdPeer) -> u32;
        fn pm_rdma_ud_peer_max_chunk_payload(peer: *const PmRdmaUdPeer) -> u32;
        fn pm_rdma_ud_peer_ctrl_closed(peer: *const PmRdmaUdPeer) -> c_int;
        fn pm_rdma_ud_reactor_register_peer(
            r: *mut PmRdmaUdReactor,
            peer: *mut PmRdmaUdPeer,
        ) -> c_int;
        fn pm_rdma_ud_reactor_unregister_peer(r: *mut PmRdmaUdReactor, peer: *mut PmRdmaUdPeer);
        fn pm_rdma_ud_reactor_send_budget(r: *const PmRdmaUdReactor) -> c_int;
        fn pm_rdma_ud_reactor_stage_chunk(
            r: *mut PmRdmaUdReactor,
            peer: *mut PmRdmaUdPeer,
            msg_id: u32,
            total_len: u32,
            chunk_idx: u16,
            chunk_cnt: u16,
            payload: *const u8,
            payload_len: u32,
        ) -> c_int;
        fn pm_rdma_ud_reactor_flush_tx(r: *mut PmRdmaUdReactor) -> c_int;
        fn pm_rdma_ud_reactor_poll(
            r: *mut PmRdmaUdReactor,
            on_chunk: Option<PmRdmaUdChunkCb>,
            on_send_done: Option<PmRdmaUdSendDoneCb>,
            cb_ctx: *mut c_void,
        ) -> c_int;
        fn pm_rdma_ud_reactor_arm_cq(r: *mut PmRdmaUdReactor) -> c_int;
        fn pm_rdma_ud_reactor_wait(
            r: *mut PmRdmaUdReactor,
            timeout_ms: c_int,
            maybe_closed_peers: *mut u32,
            max_closed: c_int,
            out_closed_cnt: *mut c_int,
        ) -> c_int;
    }

    pub struct PmRdmaContext {
        raw: *mut PmRdmaCtx,
        pub info: String,
        pub poll_us: u64,
    }

    unsafe impl Send for PmRdmaContext {}
    unsafe impl Sync for PmRdmaContext {}

    impl PmRdmaContext {
        pub fn open(cfg: &RdmaConfig, bind_addr: &str) -> RdmaResult<Arc<Self>> {
            let bind_ipv4_be = bind_addr
                .rsplit_once(':')
                .and_then(|(host, _)| host.parse::<Ipv4Addr>().ok())
                .map(|ip| u32::from_ne_bytes(ip.octets()))
                .unwrap_or(0);

            let c_dev = match &cfg.dev {
                Some(d) if !d.is_empty() => Some(
                    CString::new(d.as_str())
                        .map_err(|_| RdmaError::InvalidDeviceName(d.clone()))?,
                ),
                _ => None,
            };
            let mut info_buf = [0u8; 256];
            let raw = unsafe {
                pm_rdma_ctx_open(
                    c_dev.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
                    cfg.port_num,
                    cfg.gid_idx,
                    bind_ipv4_be,
                    info_buf.as_mut_ptr() as *mut c_char,
                    info_buf.len(),
                )
            };
            if raw.is_null() {
                return Err(RdmaError::OpenDevice {
                    dev: cfg.dev.clone(),
                    port: cfg.port_num,
                    gid_idx: cfg.gid_idx,
                });
            }
            let info = unsafe { CStr::from_ptr(info_buf.as_ptr() as *const c_char) }
                .to_string_lossy()
                .into_owned();
            Ok(Arc::new(Self {
                raw,
                info,
                poll_us: cfg.poll_us,
            }))
        }
    }

    impl Drop for PmRdmaContext {
        fn drop(&mut self) {
            unsafe { pm_rdma_ctx_close(self.raw) };
        }
    }

    impl fmt::Debug for PmRdmaContext {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("PmRdmaContext")
                .field("info", &self.info)
                .field("poll_us", &self.poll_us)
                .finish()
        }
    }

    struct RawConnPtr(*mut PmRdmaConn);
    unsafe impl Send for RawConnPtr {}

    struct TxInProgress {
        frame: Bytes,
        offset: usize,
        chunk_idx: u16,
        chunk_cnt: u16,
    }

    fn hs_to_bytes(hs: &PmRdmaHandshake) -> [u8; RDMA_HANDSHAKE_LEN] {
        let mut out = [0u8; RDMA_HANDSHAKE_LEN];
        unsafe {
            std::ptr::copy_nonoverlapping(
                hs as *const PmRdmaHandshake as *const u8,
                out.as_mut_ptr(),
                RDMA_HANDSHAKE_LEN,
            );
        }
        out
    }

    fn hs_from_bytes(buf: &[u8; RDMA_HANDSHAKE_LEN]) -> RdmaResult<PmRdmaHandshake> {
        if buf[0..4] != RDMA_HANDSHAKE_MAGIC {
            return Err(RdmaError::InvalidHandshakeMagic);
        }
        let mut hs = std::mem::MaybeUninit::<PmRdmaHandshake>::uninit();
        unsafe {
            std::ptr::copy_nonoverlapping(
                buf.as_ptr(),
                hs.as_mut_ptr() as *mut u8,
                RDMA_HANDSHAKE_LEN,
            );
            Ok(hs.assume_init())
        }
    }

    // ========================================================================
    // Unified RdmaChannel (Dedicated RC QP for Raft, O(1) UD Reactor for Client)
    // ========================================================================
    struct DedicatedQueueInner {
        frames: VecDeque<Bytes>,
        wake_ptr: usize,
    }

    struct DedicatedQueue {
        tx: Mutex<DedicatedQueueInner>,
        has_tx: AtomicBool,
        sleeping: AtomicBool,
        alive: AtomicBool,
        close_req: AtomicBool,
    }

    struct RawUdReactorPtr(*mut PmRdmaUdReactor);
    unsafe impl Send for RawUdReactorPtr {}

    struct RawUdPeerPtr(*mut PmRdmaUdPeer);
    unsafe impl Send for RawUdPeerPtr {}

    struct UdReactorReadyInner {
        peer_ids: VecDeque<u32>,
        wake_ptr: usize, // *mut PmRdmaUdReactor while running, 0 on teardown
    }

    struct UdReactorShared {
        ready: Mutex<UdReactorReadyInner>,
        has_ready: AtomicBool,
        cmds: Mutex<VecDeque<UdReactorCmd>>,
        has_cmds: AtomicBool,
        sleeping: AtomicBool,
        shutdown: AtomicBool,
    }

    impl UdReactorShared {
        fn wake_locked(&self, wake_ptr: usize) {
            if wake_ptr != 0 && self.sleeping.load(Ordering::SeqCst) {
                unsafe { pm_rdma_ud_reactor_wake(wake_ptr as *mut PmRdmaUdReactor) };
            }
        }

        fn wake_unconditional(&self) {
            let guard = self.ready.lock().unwrap();
            if guard.wake_ptr != 0 {
                unsafe { pm_rdma_ud_reactor_wake(guard.wake_ptr as *mut PmRdmaUdReactor) };
            }
        }
    }

    struct UdChanState {
        peer_id: u32,
        tx: Mutex<VecDeque<Bytes>>,
        queued: AtomicBool,
        alive: AtomicBool,
        reactor: Arc<UdReactorShared>,
    }

    enum ChannelInner {
        Dedicated(Arc<DedicatedQueue>),
        Ud(Arc<UdChanState>),
    }

    pub struct RdmaChannel {
        inner: ChannelInner,
    }

    impl RdmaChannel {
        #[inline]
        pub fn is_alive(&self) -> bool {
            match &self.inner {
                ChannelInner::Dedicated(q) => q.alive.load(Ordering::SeqCst),
                ChannelInner::Ud(s) => s.alive.load(Ordering::SeqCst),
            }
        }

        /// Actively close this RDMA channel and tear down its underlying QP / AH / `ctrl_fd`.
        /// Idempotent and safe to call from any thread (including `Drop`).
        pub fn close(&self) {
            match &self.inner {
                ChannelInner::Dedicated(q) => {
                    q.alive.store(false, Ordering::SeqCst);
                    if !q.close_req.swap(true, Ordering::SeqCst) {
                        let guard = q.tx.lock().unwrap();
                        if guard.wake_ptr != 0 {
                            unsafe { pm_rdma_conn_wake(guard.wake_ptr as *mut PmRdmaConn) };
                        }
                    }
                }
                ChannelInner::Ud(s) => {
                    if s.alive.swap(false, Ordering::SeqCst) {
                        {
                            let mut cmds_g = s.reactor.cmds.lock().unwrap();
                            if !s.reactor.shutdown.load(Ordering::SeqCst) {
                                cmds_g.push_back(UdReactorCmd::ClosePeer {
                                    peer_id: s.peer_id,
                                    state: s.clone(),
                                });
                                s.reactor.has_cmds.store(true, Ordering::SeqCst);
                            }
                        }
                        s.reactor.wake_unconditional();
                    }
                }
            }
        }

        #[inline]
        pub fn send(&self, frame: Bytes) -> RdmaResult<()> {
            match &self.inner {
                ChannelInner::Dedicated(q) => {
                    if !q.alive.load(Ordering::SeqCst) {
                        return Err(RdmaError::ChannelClosed);
                    }
                    let mut guard = q.tx.lock().unwrap();
                    if guard.wake_ptr == 0 {
                        return Err(RdmaError::ChannelClosing);
                    }
                    guard.frames.push_back(frame);
                    // SeqCst publishes work before checking `sleeping`. Paired with the
                    // reactor's SeqCst sleep store and work recheck, this prevents a
                    // StoreLoad-reordered race from losing the wake-up.
                    q.has_tx.store(true, Ordering::SeqCst);
                    if q.sleeping.load(Ordering::SeqCst) {
                        unsafe { pm_rdma_conn_wake(guard.wake_ptr as *mut PmRdmaConn) };
                    }
                    Ok(())
                }
                ChannelInner::Ud(s) => {
                    if !s.alive.load(Ordering::SeqCst) {
                        return Err(RdmaError::ChannelClosed);
                    }
                    {
                        let mut tx_g = s.tx.lock().unwrap();
                        tx_g.push_back(frame);
                    }
                    if !s.queued.swap(true, Ordering::SeqCst) {
                        let mut r_g = s.reactor.ready.lock().unwrap();
                        if r_g.wake_ptr == 0 {
                            return Err(RdmaError::ChannelClosing);
                        }
                        r_g.peer_ids.push_back(s.peer_id);
                        // Publish ready work with SeqCst before `wake_locked` checks
                        // `sleeping`; the reactor pairs this with its SeqCst sleep
                        // store and ready recheck to avoid a lost wake-up.
                        s.reactor.has_ready.store(true, Ordering::SeqCst);
                        let wp = r_g.wake_ptr;
                        s.reactor.wake_locked(wp);
                    }
                    Ok(())
                }
            }
        }
    }

    // ========================================================================
    // Dedicated-QP Thread Path (Raft inter-node QPs)
    // ========================================================================
    struct PollCbCtx<'a, F: FnMut(Bytes, &Arc<RdmaChannel>)> {
        reasm: &'a mut ChunkReassembler,
        ch: &'a Arc<RdmaChannel>,
        on_frame: &'a mut F,
    }

    extern "C" fn chunk_trampoline<F: FnMut(Bytes, &Arc<RdmaChannel>)>(
        ctx: *mut c_void,
        total_len: u32,
        chunk_idx: u16,
        chunk_cnt: u16,
        payload: *const u8,
        payload_len: u32,
    ) {
        let state = unsafe { &mut *(ctx as *mut PollCbCtx<'_, F>) };
        let slice = if payload_len > 0 && !payload.is_null() {
            unsafe { std::slice::from_raw_parts(payload, payload_len as usize) }
        } else {
            &[]
        };
        if let Some(frame) = state
            .reasm
            .push_chunk(total_len, chunk_idx, chunk_cnt, slice)
        {
            (state.on_frame)(frame, state.ch);
        }
    }

    fn spawn_rdma_io_thread<F, C>(
        ctx: Arc<PmRdmaContext>,
        raw_conn: RawConnPtr,
        poll_us: u64,
        thread_name: &'static str,
        mut on_frame: F,
        on_close: C,
    ) -> RdmaResult<Arc<RdmaChannel>>
    where
        F: FnMut(Bytes, &Arc<RdmaChannel>) + Send + 'static,
        C: FnOnce() + Send + 'static,
    {
        let raw_addr = raw_conn.0 as usize;
        let q = Arc::new(DedicatedQueue {
            tx: Mutex::new(DedicatedQueueInner {
                frames: VecDeque::with_capacity(256),
                wake_ptr: raw_addr,
            }),
            has_tx: AtomicBool::new(false),
            sleeping: AtomicBool::new(false),
            alive: AtomicBool::new(true),
            close_req: AtomicBool::new(false),
        });
        let ch = Arc::new(RdmaChannel {
            inner: ChannelInner::Dedicated(q.clone()),
        });
        let ch_thr = ch.clone();
        let q_thr = q;

        std::thread::Builder::new()
            .name(thread_name.to_string())
            .spawn(move || {
                let _keep_ctx = ctx;
                let raw_conn = raw_conn;
                let conn = raw_conn.0;
                let max_chunk_pay = unsafe { pm_rdma_conn_max_chunk_payload(conn) } as usize;
                let mut reasm = ChunkReassembler::new();
                let mut local_tx: VecDeque<Bytes> = VecDeque::with_capacity(256);
                let mut active_tx: Option<TxInProgress> = None;
                let poll_window = Duration::from_micros(poll_us);
                let mut last_active = Instant::now();
                let mut idle_iters: u32 = 0;

                'io: loop {
                    if q_thr.close_req.load(Ordering::SeqCst) {
                        break 'io;
                    }
                    let mut did_work = false;

                    let mut cb_ctx = PollCbCtx {
                        reasm: &mut reasm,
                        ch: &ch_thr,
                        on_frame: &mut on_frame,
                    };
                    let n = unsafe {
                        pm_rdma_conn_poll(
                            conn,
                            Some(chunk_trampoline::<F>),
                            &mut cb_ctx as *mut PollCbCtx<'_, F> as *mut c_void,
                        )
                    };
                    if n < 0 {
                        break 'io;
                    }
                    if n > 0 {
                        did_work = true;
                    }

                    if q_thr.has_tx.load(Ordering::SeqCst) {
                        let mut guard = q_thr.tx.lock().unwrap();
                        if local_tx.is_empty() {
                            std::mem::swap(&mut guard.frames, &mut local_tx);
                        } else {
                            while let Some(f) = guard.frames.pop_front() {
                                local_tx.push_back(f);
                            }
                        }
                        q_thr.has_tx.store(false, Ordering::SeqCst);
                    }

                    let mut budget = unsafe { pm_rdma_conn_send_budget(conn) };
                    while budget > 0 {
                        if active_tx.is_none() {
                            let Some(frame) = local_tx.pop_front() else {
                                break;
                            };
                            let cnt = chunk_count_for_len(frame.len(), max_chunk_pay);
                            active_tx = Some(TxInProgress {
                                frame,
                                offset: 0,
                                chunk_idx: 0,
                                chunk_cnt: cnt,
                            });
                        }
                        let st = active_tx.as_mut().unwrap();
                        let rem = st.frame.len().saturating_sub(st.offset);
                        let clen = rem.min(max_chunk_pay);
                        let ptr = if clen > 0 {
                            st.frame[st.offset..].as_ptr()
                        } else {
                            std::ptr::null()
                        };
                        let rc = unsafe {
                            pm_rdma_conn_stage_chunk(
                                conn,
                                st.frame.len() as u32,
                                st.chunk_idx,
                                st.chunk_cnt,
                                ptr,
                                clen as u32,
                            )
                        };
                        if rc != 0 {
                            break 'io;
                        }
                        did_work = true;
                        budget -= 1;
                        st.offset += clen;
                        st.chunk_idx += 1;
                        if st.chunk_idx >= st.chunk_cnt {
                            active_tx = None;
                        }
                    }
                    if unsafe { pm_rdma_conn_flush_tx(conn) } != 0 {
                        break 'io;
                    }

                    let credit_thresh = if active_tx.is_some() || !local_tx.is_empty() {
                        8
                    } else {
                        32
                    };
                    if unsafe { pm_rdma_conn_maybe_flush_credits(conn, credit_thresh) } != 0 {
                        break 'io;
                    }

                    if did_work {
                        idle_iters = 0;
                        continue;
                    }

                    if idle_iters == 0 {
                        last_active = Instant::now();
                    }
                    idle_iters = idle_iters.wrapping_add(1);
                    if (idle_iters & 0x0FFF) == 0 {
                        if unsafe { pm_rdma_conn_ctrl_closed(conn) } != 0 {
                            break 'io;
                        }
                    }

                    if poll_us > 0
                        && ((idle_iters & 0x3F) != 0 || last_active.elapsed() < poll_window)
                    {
                        std::hint::spin_loop();
                        continue;
                    }

                    if unsafe { pm_rdma_conn_arm_cq(conn) } != 0 {
                        break 'io;
                    }
                    // On x86-64, Release/Acquire alone permit StoreLoad reordering here:
                    // a producer could miss `sleeping` while this thread misses its work
                    // flag, leaving this thread asleep with queued work. SeqCst orders the
                    // sleep store before the recheck below, so the producer either wakes
                    // us or we skip the wait.
                    q_thr.sleeping.store(true, Ordering::SeqCst);

                    let mut cb_ctx2 = PollCbCtx {
                        reasm: &mut reasm,
                        ch: &ch_thr,
                        on_frame: &mut on_frame,
                    };
                    let n2 = unsafe {
                        pm_rdma_conn_poll(
                            conn,
                            Some(chunk_trampoline::<F>),
                            &mut cb_ctx2 as *mut PollCbCtx<'_, F> as *mut c_void,
                        )
                    };
                    if n2 < 0 {
                        q_thr.sleeping.store(false, Ordering::SeqCst);
                        break 'io;
                    }
                    if q_thr.close_req.load(Ordering::SeqCst) {
                        q_thr.sleeping.store(false, Ordering::SeqCst);
                        break 'io;
                    }
                    if n2 > 0 || q_thr.has_tx.load(Ordering::SeqCst) {
                        q_thr.sleeping.store(false, Ordering::SeqCst);
                        idle_iters = 0;
                        continue;
                    }

                    let wr = unsafe { pm_rdma_conn_wait(conn, 50) };
                    q_thr.sleeping.store(false, Ordering::SeqCst);
                    if wr < 0 {
                        break 'io;
                    }
                    if wr > 0 {
                        idle_iters = 0;
                    }
                }

                q_thr.alive.store(false, Ordering::SeqCst);
                {
                    let mut guard = q_thr.tx.lock().unwrap();
                    guard.wake_ptr = 0;
                    guard.frames.clear();
                }
                on_close();
                unsafe { pm_rdma_conn_destroy(conn) };
            })
            .inspect_err(|_| unsafe {
                pm_rdma_conn_destroy(raw_addr as *mut PmRdmaConn);
            })?;

        Ok(ch)
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn connect_rdma_channel<F, C>(
        ctx: Arc<PmRdmaContext>,
        addr: String,
        timeout: Duration,
        seed: u32,
        slot_size: u32,
        thread_name: &'static str,
        on_frame: F,
        on_close: C,
    ) -> RdmaResult<Arc<RdmaChannel>>
    where
        F: FnMut(Bytes, &Arc<RdmaChannel>) + Send + 'static,
        C: FnOnce() + Send + 'static,
    {
        let ctx_bg = ctx.clone();
        let raw_conn = tokio::task::spawn_blocking(move || -> RdmaResult<RawConnPtr> {
            let sock_addr: SocketAddr = addr
                .to_socket_addrs()?
                .next()
                .ok_or_else(|| RdmaError::InvalidPeerAddr(addr.clone()))?;
            let mut stream = TcpStream::connect_timeout(&sock_addr, timeout)?;
            let _ = stream.set_nodelay(true);
            let _ = stream.set_read_timeout(Some(timeout));
            let _ = stream.set_write_timeout(Some(timeout));

            let ctrl_dup = stream.try_clone()?;
            let ctrl_fd = ctrl_dup.into_raw_fd();

            let mut local_hs = std::mem::MaybeUninit::<PmRdmaHandshake>::zeroed();
            let conn = unsafe {
                pm_rdma_conn_create(ctx_bg.raw, ctrl_fd, seed, slot_size, local_hs.as_mut_ptr())
            };
            if conn.is_null() {
                drop(unsafe { std::fs::File::from_raw_fd(ctrl_fd) });
                return Err(RdmaError::NativeOp("pm_rdma_conn_create".into()));
            }
            let local_hs = unsafe { local_hs.assume_init() };

            let res = (|| -> RdmaResult<()> {
                stream.write_all(&hs_to_bytes(&local_hs))?;
                let mut peer_buf = [0u8; RDMA_HANDSHAKE_LEN];
                stream.read_exact(&mut peer_buf)?;
                let peer_hs = hs_from_bytes(&peer_buf)?;
                if unsafe { pm_rdma_conn_connect(conn, &peer_hs) } != 0 {
                    return Err(RdmaError::NativeOp("pm_rdma_conn_connect".into()));
                }
                stream.write_all(&[1u8])?;
                let mut ack = [0u8; 1];
                stream.read_exact(&mut ack)?;
                Ok(())
            })();

            drop(stream);
            if let Err(e) = res {
                unsafe { pm_rdma_conn_destroy(conn) };
                return Err(e);
            }
            Ok(RawConnPtr(conn))
        })
        .await??;

        let poll_us = ctx.poll_us;
        spawn_rdma_io_thread(ctx, raw_conn, poll_us, thread_name, on_frame, on_close)
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn accept_rdma_channel<F, C>(
        ctx: Arc<PmRdmaContext>,
        std_stream: TcpStream,
        peer_hs_bytes: [u8; RDMA_HANDSHAKE_LEN],
        seed: u32,
        slot_size: u32,
        thread_name: &'static str,
        on_frame: F,
        on_close: C,
    ) -> RdmaResult<Arc<RdmaChannel>>
    where
        F: FnMut(Bytes, &Arc<RdmaChannel>) + Send + 'static,
        C: FnOnce() + Send + 'static,
    {
        let ctx_bg = ctx.clone();
        let raw_conn = tokio::task::spawn_blocking(move || -> RdmaResult<RawConnPtr> {
            let mut stream = std_stream;
            let _ = stream.set_nonblocking(false);
            let _ = stream.set_nodelay(true);
            let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
            let _ = stream.set_write_timeout(Some(Duration::from_secs(3)));

            let peer_hs = hs_from_bytes(&peer_hs_bytes)?;
            let ctrl_dup = stream.try_clone()?;
            let ctrl_fd = ctrl_dup.into_raw_fd();

            let mut local_hs = std::mem::MaybeUninit::<PmRdmaHandshake>::zeroed();
            let conn = unsafe {
                pm_rdma_conn_create(
                    ctx_bg.raw,
                    ctrl_fd,
                    seed,
                    slot_size,
                    local_hs.as_mut_ptr(),
                )
            };
            if conn.is_null() {
                drop(unsafe { std::fs::File::from_raw_fd(ctrl_fd) });
                return Err(RdmaError::NativeOp("pm_rdma_conn_create (server)".into()));
            }
            let local_hs = unsafe { local_hs.assume_init() };

            let res = (|| -> RdmaResult<()> {
                if unsafe { pm_rdma_conn_connect(conn, &peer_hs) } != 0 {
                    return Err(RdmaError::NativeOp("pm_rdma_conn_connect (server)".into()));
                }
                stream.write_all(&hs_to_bytes(&local_hs))?;
                let mut rdy = [0u8; 1];
                stream.read_exact(&mut rdy)?;
                stream.write_all(&[1u8])?;
                Ok(())
            })();

            drop(stream);
            if let Err(e) = res {
                unsafe { pm_rdma_conn_destroy(conn) };
                return Err(e);
            }
            Ok(RawConnPtr(conn))
        })
        .await??;

        let poll_us = ctx.poll_us;
        spawn_rdma_io_thread(ctx, raw_conn, poll_us, thread_name, on_frame, on_close)
    }

    // ========================================================================
    // Standard IBV_QPT_UD O(1)-QP Reactor Pool (cross-vendor IB/RoCE)
    // 1 hardware UD QP per reactor thread serves arbitrarily many peers via ibv_ah.
    // ========================================================================
    type FrameHandler = Box<dyn FnMut(Bytes, &Arc<RdmaChannel>) + Send + 'static>;
    type CloseHandler = Box<dyn FnOnce() + Send + 'static>;
    fn ud_hs_to_bytes(hs: &PmRdmaUdHandshake) -> [u8; RDMA_UD_HANDSHAKE_LEN] {
        let mut out = [0u8; RDMA_UD_HANDSHAKE_LEN];
        unsafe {
            std::ptr::copy_nonoverlapping(
                hs as *const PmRdmaUdHandshake as *const u8,
                out.as_mut_ptr(),
                RDMA_UD_HANDSHAKE_LEN,
            );
        }
        out
    }

    fn ud_hs_from_bytes(buf: &[u8; RDMA_UD_HANDSHAKE_LEN]) -> RdmaResult<PmRdmaUdHandshake> {
        if buf[0..4] != RDMA_UD_HANDSHAKE_MAGIC {
            return Err(RdmaError::InvalidHandshakeMagic);
        }
        let mut hs = std::mem::MaybeUninit::<PmRdmaUdHandshake>::uninit();
        unsafe {
            std::ptr::copy_nonoverlapping(
                buf.as_ptr(),
                hs.as_mut_ptr() as *mut u8,
                RDMA_UD_HANDSHAKE_LEN,
            );
            Ok(hs.assume_init())
        }
    }

    enum UdReactorCmd {
        AddPeer {
            raw_peer: RawUdPeerPtr,
            peer_id: u32,
            state: Arc<UdChanState>,
            ch: Arc<RdmaChannel>,
            on_frame: FrameHandler,
            on_close: CloseHandler,
            ack_tx: std_mpsc::SyncSender<RdmaResult<()>>,
        },
        ClosePeer {
            peer_id: u32,
            state: Arc<UdChanState>,
        },
    }

    struct UdTxInProgress {
        msg_id: u32,
        frame: Bytes,
        offset: usize,
        chunk_idx: u16,
        chunk_cnt: u16,
    }

    struct UdPeerEntry {
        raw_peer: *mut PmRdmaUdPeer,
        remote_qpn: u32,
        max_chunk_pay: usize,
        next_msg_id: u32,
        state: Arc<UdChanState>,
        ch: Arc<RdmaChannel>,
        reasm: UdChunkReassembler,
        local_tx: VecDeque<Bytes>,
        active_tx: Option<UdTxInProgress>,
        on_frame: FrameHandler,
        on_close: Option<CloseHandler>,
        stalled: bool,
    }

    struct UdReactorLoopState {
        peers: HashMap<u32, UdPeerEntry>,
        local_ready: VecDeque<u32>,
        stalled_peers: VecDeque<u32>,
    }

    extern "C" fn ud_chunk_trampoline(
        ctx: *mut c_void,
        local_peer_id: u32,
        src_qpn: u32,
        msg_id: u32,
        total_len: u32,
        chunk_idx: u16,
        chunk_cnt: u16,
        payload: *const u8,
        payload_len: u32,
    ) {
        let st = unsafe { &mut *(ctx as *mut UdReactorLoopState) };
        let Some(entry) = st.peers.get_mut(&local_peer_id) else {
            return;
        };
        if entry.remote_qpn != src_qpn {
            return;
        }
        let slice = if payload_len > 0 && !payload.is_null() {
            unsafe { std::slice::from_raw_parts(payload, payload_len as usize) }
        } else {
            &[]
        };
        if let Some(frame) = entry.reasm.push_chunk(
            msg_id,
            total_len,
            chunk_idx,
            chunk_cnt,
            entry.max_chunk_pay,
            slice,
        ) {
            (entry.on_frame)(frame, &entry.ch);
        }
    }

    extern "C" fn ud_send_done_trampoline(ctx: *mut c_void) {
        let st = unsafe { &mut *(ctx as *mut UdReactorLoopState) };
        while let Some(pid) = st.stalled_peers.pop_front() {
            if let Some(entry) = st.peers.get_mut(&pid) {
                if entry.stalled {
                    entry.stalled = false;
                    st.local_ready.push_back(pid);
                }
            }
        }
    }

    fn close_ud_peer(raw_r: *mut PmRdmaUdReactor, st: &mut UdReactorLoopState, peer_id: u32) {
        let Some(mut entry) = st.peers.remove(&peer_id) else {
            return;
        };
        unsafe { pm_rdma_ud_reactor_unregister_peer(raw_r, entry.raw_peer) };
        entry.state.alive.store(false, Ordering::SeqCst);
        {
            let mut tx_g = entry.state.tx.lock().unwrap();
            tx_g.clear();
        }
        if let Some(cb) = entry.on_close.take() {
            cb();
        }
        unsafe { pm_rdma_ud_peer_destroy(entry.raw_peer) };
    }

    struct UdReactorWorker {
        raw: usize, // *mut PmRdmaUdReactor (valid until join completes in Drop)
        shared: Arc<UdReactorShared>,
        next_peer_id: AtomicU32,
        join: Mutex<Option<JoinHandle<()>>>,
    }

    impl UdReactorWorker {
        fn start(
            ctx: Arc<PmRdmaContext>,
            idx: usize,
            cq_depth: u32,
            rx_slots: u32,
            poll_us: u64,
            name_prefix: &str,
        ) -> RdmaResult<Self> {
            let raw_r = unsafe { pm_rdma_ud_reactor_create(ctx.raw, cq_depth, rx_slots) };
            if raw_r.is_null() {
                return Err(RdmaError::NativeOp(format!(
                    "pm_rdma_ud_reactor_create(cq={cq_depth}, rx={rx_slots})"
                )));
            }
            let raw_addr = raw_r as usize;
            let raw_send = RawUdReactorPtr(raw_r);

            let shared = Arc::new(UdReactorShared {
                ready: Mutex::new(UdReactorReadyInner {
                    peer_ids: VecDeque::with_capacity(256),
                    wake_ptr: raw_addr,
                }),
                has_ready: AtomicBool::new(false),
                cmds: Mutex::new(VecDeque::with_capacity(32)),
                has_cmds: AtomicBool::new(false),
                sleeping: AtomicBool::new(false),
                shutdown: AtomicBool::new(false),
            });
            let sh_thr = shared.clone();

            let jh = std::thread::Builder::new()
                .name(format!("{name_prefix}-{idx}"))
                .spawn(move || {
                    let _keep_ctx = ctx;
                    let raw_send = raw_send;
                    let r = raw_send.0;
                    let mut st = UdReactorLoopState {
                        peers: HashMap::with_capacity(128),
                        local_ready: VecDeque::with_capacity(256),
                        stalled_peers: VecDeque::with_capacity(64),
                    };
                    let poll_window = Duration::from_micros(poll_us);
                    let mut last_active = Instant::now();
                    let mut idle_iters: u32 = 0;
                    let mut closed_buf = [0u32; 32];

                    loop {
                        if sh_thr.shutdown.load(Ordering::SeqCst) {
                            break;
                        }
                        let mut did_work = false;

                        // 0. Process pending AddPeer / ClosePeer commands.
                        if sh_thr.has_cmds.load(Ordering::SeqCst) {
                            let mut cmds_g = sh_thr.cmds.lock().unwrap();
                            while let Some(cmd) = cmds_g.pop_front() {
                                match cmd {
                                    UdReactorCmd::AddPeer {
                                        raw_peer,
                                        peer_id,
                                        state,
                                        ch,
                                        on_frame,
                                        on_close,
                                        ack_tx,
                                    } => {
                                        let rc = unsafe {
                                            pm_rdma_ud_reactor_register_peer(r, raw_peer.0)
                                        };
                                        if rc != 0 {
                                            let _ = ack_tx.send(Err(RdmaError::NativeOp(
                                                "pm_rdma_ud_reactor_register_peer".into(),
                                            )));
                                            unsafe { pm_rdma_ud_peer_destroy(raw_peer.0) };
                                        } else if ack_tx.send(Ok(())).is_err() {
                                            unsafe {
                                                pm_rdma_ud_reactor_unregister_peer(r, raw_peer.0);
                                                pm_rdma_ud_peer_destroy(raw_peer.0);
                                            }
                                        } else {
                                            let remote_qpn = unsafe {
                                                pm_rdma_ud_peer_remote_qpn(raw_peer.0)
                                            };
                                            let max_pay = unsafe {
                                                pm_rdma_ud_peer_max_chunk_payload(raw_peer.0)
                                            } as usize;
                                            st.peers.insert(
                                                peer_id,
                                                UdPeerEntry {
                                                    raw_peer: raw_peer.0,
                                                    remote_qpn,
                                                    max_chunk_pay: max_pay,
                                                    next_msg_id: 1,
                                                    state,
                                                    ch,
                                                    reasm: UdChunkReassembler::new(),
                                                    local_tx: VecDeque::with_capacity(64),
                                                    active_tx: None,
                                                    on_frame,
                                                    on_close: Some(on_close),
                                                    stalled: false,
                                                },
                                            );
                                            did_work = true;
                                        }
                                    }
                                    UdReactorCmd::ClosePeer { peer_id, state } => {
                                        if st
                                            .peers
                                            .get(&peer_id)
                                            .is_some_and(|e| Arc::ptr_eq(&e.state, &state))
                                        {
                                            close_ud_peer(r, &mut st, peer_id);
                                            did_work = true;
                                        }
                                    }
                                }
                            }
                            sh_thr.has_cmds.store(false, Ordering::SeqCst);
                        }

                        // 1. Poll shared UD CQ (up to 64 WCs, 1 batched ibv_post_recv repost).
                        let n = unsafe {
                            pm_rdma_ud_reactor_poll(
                                r,
                                Some(ud_chunk_trampoline),
                                Some(ud_send_done_trampoline),
                                &mut st as *mut UdReactorLoopState as *mut c_void,
                            )
                        };
                        if n > 0 {
                            did_work = true;
                        }

                        // 2. Pull newly ready outbound peer_ids (O(1) swap when local_ready empty).
                        if sh_thr.has_ready.load(Ordering::SeqCst) {
                            let mut rg = sh_thr.ready.lock().unwrap();
                            if st.local_ready.is_empty() {
                                std::mem::swap(&mut rg.peer_ids, &mut st.local_ready);
                            } else {
                                while let Some(pid) = rg.peer_ids.pop_front() {
                                    st.local_ready.push_back(pid);
                                }
                            }
                            sh_thr.has_ready.store(false, Ordering::SeqCst);
                        }

                        // 3. Stage chunks across ALL ready peers onto the SINGLE shared UD QP
                        // and submit them in chained 32-WR ibv_post_send doorbells!
                        let mut budget = unsafe { pm_rdma_ud_reactor_send_budget(r) };
                        let mut n_ready = st.local_ready.len();
                        while n_ready > 0 {
                            n_ready -= 1;
                            let Some(pid) = st.local_ready.pop_front() else {
                                break;
                            };
                            let Some(entry) = st.peers.get_mut(&pid) else {
                                continue;
                            };
                            entry.state.queued.store(false, Ordering::SeqCst);
                            {
                                let mut tx_g = entry.state.tx.lock().unwrap();
                                if entry.local_tx.is_empty() {
                                    std::mem::swap(&mut *tx_g, &mut entry.local_tx);
                                } else {
                                    while let Some(f) = tx_g.pop_front() {
                                        entry.local_tx.push_back(f);
                                    }
                                }
                            }

                            while budget > 0 {
                                if entry.active_tx.is_none() {
                                    let Some(frame) = entry.local_tx.pop_front() else {
                                        break;
                                    };
                                    let cnt =
                                        chunk_count_for_len(frame.len(), entry.max_chunk_pay);
                                    let mid = entry.next_msg_id;
                                    entry.next_msg_id = entry.next_msg_id.wrapping_add(1);
                                    if entry.next_msg_id == 0 {
                                        entry.next_msg_id = 1;
                                    }
                                    entry.active_tx = Some(UdTxInProgress {
                                        msg_id: mid,
                                        frame,
                                        offset: 0,
                                        chunk_idx: 0,
                                        chunk_cnt: cnt,
                                    });
                                }
                                let tx = entry.active_tx.as_mut().unwrap();
                                let rem = tx.frame.len().saturating_sub(tx.offset);
                                let clen = rem.min(entry.max_chunk_pay);
                                let ptr = if clen > 0 {
                                    tx.frame[tx.offset..].as_ptr()
                                } else {
                                    std::ptr::null()
                                };
                                let rc = unsafe {
                                    pm_rdma_ud_reactor_stage_chunk(
                                        r,
                                        entry.raw_peer,
                                        tx.msg_id,
                                        tx.frame.len() as u32,
                                        tx.chunk_idx,
                                        tx.chunk_cnt,
                                        ptr,
                                        clen as u32,
                                    )
                                };
                                if rc != 0 {
                                    break;
                                }
                                did_work = true;
                                budget -= 1;
                                tx.offset += clen;
                                tx.chunk_idx += 1;
                                if tx.chunk_idx >= tx.chunk_cnt {
                                    entry.active_tx = None;
                                }
                            }

                            if entry.active_tx.is_some() || !entry.local_tx.is_empty() {
                                if !entry.stalled {
                                    entry.stalled = true;
                                    st.stalled_peers.push_back(pid);
                                }
                            } else {
                                entry.stalled = false;
                            }
                        }
                        let _ = unsafe { pm_rdma_ud_reactor_flush_tx(r) };

                        if did_work {
                            idle_iters = 0;
                            continue;
                        }

                        if idle_iters == 0 {
                            last_active = Instant::now();
                        }
                        idle_iters = idle_iters.wrapping_add(1);
                        if (idle_iters & 0x0FFF) == 0 {
                            let mut n_closed: c_int = 0;
                            let _ = unsafe {
                                pm_rdma_ud_reactor_wait(
                                    r,
                                    0,
                                    closed_buf.as_mut_ptr(),
                                    closed_buf.len() as c_int,
                                    &mut n_closed,
                                )
                            };
                            if n_closed > 0 {
                                for &pid in &closed_buf[..(n_closed as usize)] {
                                    let is_dead = st
                                        .peers
                                        .get(&pid)
                                        .is_some_and(|e| unsafe {
                                            pm_rdma_ud_peer_ctrl_closed(e.raw_peer) != 0
                                        });
                                    if is_dead {
                                        close_ud_peer(r, &mut st, pid);
                                    }
                                }
                                idle_iters = 0;
                                continue;
                            }
                        }

                        if poll_us > 0
                            && ((idle_iters & 0x3F) != 0 || last_active.elapsed() < poll_window)
                        {
                            std::hint::spin_loop();
                            continue;
                        }

                        // On x86-64, Release/Acquire alone permit StoreLoad reordering
                        // between this sleep store and the work recheck below: a producer
                        // could miss `sleeping` while the reactor misses its queued work.
                        // Paired SeqCst stores prevent that lost wake-up before epoll_wait.
                        let _ = unsafe { pm_rdma_ud_reactor_arm_cq(r) };
                        sh_thr.sleeping.store(true, Ordering::SeqCst);

                        let n2 = unsafe {
                            pm_rdma_ud_reactor_poll(
                                r,
                                Some(ud_chunk_trampoline),
                                Some(ud_send_done_trampoline),
                                &mut st as *mut UdReactorLoopState as *mut c_void,
                            )
                        };
                        if n2 > 0
                            || !st.local_ready.is_empty()
                            || sh_thr.has_ready.load(Ordering::SeqCst)
                            || sh_thr.has_cmds.load(Ordering::SeqCst)
                            || sh_thr.shutdown.load(Ordering::SeqCst)
                        {
                            sh_thr.sleeping.store(false, Ordering::SeqCst);
                            idle_iters = 0;
                            continue;
                        }

                        let mut n_closed: c_int = 0;
                        let wr = unsafe {
                            pm_rdma_ud_reactor_wait(
                                r,
                                50,
                                closed_buf.as_mut_ptr(),
                                closed_buf.len() as c_int,
                                &mut n_closed,
                            )
                        };
                        sh_thr.sleeping.store(false, Ordering::SeqCst);
                        if n_closed > 0 {
                            for &pid in &closed_buf[..(n_closed as usize)] {
                                let is_dead = st
                                    .peers
                                    .get(&pid)
                                    .is_some_and(|e| unsafe {
                                        pm_rdma_ud_peer_ctrl_closed(e.raw_peer) != 0
                                    });
                                if is_dead {
                                    close_ud_peer(r, &mut st, pid);
                                }
                            }
                        }
                        if wr > 0 {
                            idle_iters = 0;
                        }
                    }

                    // Clean shutdown: disable wakes, drain queued AddPeer cmds, destroy all peers & UD QP.
                    {
                        let mut rg = sh_thr.ready.lock().unwrap();
                        rg.wake_ptr = 0;
                        rg.peer_ids.clear();
                    }
                    {
                        let mut cmds_g = sh_thr.cmds.lock().unwrap();
                        while let Some(cmd) = cmds_g.pop_front() {
                            if let UdReactorCmd::AddPeer {
                                raw_peer, ack_tx, ..
                            } = cmd
                            {
                                let _ = ack_tx.send(Err(RdmaError::ChannelClosing));
                                unsafe { pm_rdma_ud_peer_destroy(raw_peer.0) };
                            }
                        }
                        sh_thr.has_cmds.store(false, Ordering::SeqCst);
                    }
                    let all_pids: Vec<u32> = st.peers.keys().copied().collect();
                    for pid in all_pids {
                        close_ud_peer(r, &mut st, pid);
                    }
                    unsafe { pm_rdma_ud_reactor_destroy(r) };
                })
                .inspect_err(|_| unsafe {
                    pm_rdma_ud_reactor_destroy(raw_addr as *mut PmRdmaUdReactor);
                })?;

            Ok(Self {
                raw: raw_addr,
                shared,
                next_peer_id: AtomicU32::new(1),
                join: Mutex::new(Some(jh)),
            })
        }

        fn alloc_peer_id(&self) -> u32 {
            loop {
                let id = self.next_peer_id.fetch_add(1, Ordering::Relaxed) & 0x7FFF_FFFF;
                if id != 0 {
                    return id;
                }
            }
        }

        fn register_peer<F, C>(
            &self,
            peer_id: u32,
            raw_peer: RawUdPeerPtr,
            on_frame: F,
            on_close: C,
        ) -> RdmaResult<Arc<RdmaChannel>>
        where
            F: FnMut(Bytes, &Arc<RdmaChannel>) + Send + 'static,
            C: FnOnce() + Send + 'static,
        {
            let state = Arc::new(UdChanState {
                peer_id,
                tx: Mutex::new(VecDeque::with_capacity(64)),
                queued: AtomicBool::new(false),
                alive: AtomicBool::new(true),
                reactor: self.shared.clone(),
            });
            let ch = Arc::new(RdmaChannel {
                inner: ChannelInner::Ud(state.clone()),
            });
            let (ack_tx, ack_rx) = std_mpsc::sync_channel(1);
            {
                let mut cmds_g = self.shared.cmds.lock().unwrap();
                if self.shared.shutdown.load(Ordering::SeqCst) {
                    unsafe { pm_rdma_ud_peer_destroy(raw_peer.0) };
                    return Err(RdmaError::ChannelClosing);
                }
                cmds_g.push_back(UdReactorCmd::AddPeer {
                    raw_peer,
                    peer_id,
                    state,
                    ch: ch.clone(),
                    on_frame: Box::new(on_frame),
                    on_close: Box::new(on_close),
                    ack_tx,
                });
                self.shared.has_cmds.store(true, Ordering::SeqCst);
            }
            self.shared.wake_unconditional();

            ack_rx
                .recv_timeout(Duration::from_secs(3))
                .map_err(|_| RdmaError::ReactorRegisterTimeout)??;
            Ok(ch)
        }
    }

    impl Drop for UdReactorWorker {
        fn drop(&mut self) {
            self.shared.shutdown.store(true, Ordering::SeqCst);
            self.shared.wake_unconditional();
            if let Some(jh) = self.join.lock().unwrap().take() {
                let _ = jh.join();
            }
        }
    }

    /// Fixed-size pool of standard `IBV_QPT_UD` reactor threads (EXACTLY 1 hardware UD QP per reactor).
    /// Serves arbitrarily many clients via lightweight `ibv_ah` address handles (O(1) hardware QPs).
    pub struct RdmaUdReactorPool {
        pub ctx: Arc<PmRdmaContext>,
        workers: Vec<Arc<UdReactorWorker>>,
        rr: AtomicUsize,
    }

    impl RdmaUdReactorPool {
        pub fn new(
            ctx: Arc<PmRdmaContext>,
            num_reactors: usize,
            cq_depth: u32,
            rx_slots_per_reactor: u32,
            poll_us: u64,
            name_prefix: &str,
        ) -> RdmaResult<Arc<Self>> {
            let n = num_reactors.max(1);
            let mut workers = Vec::with_capacity(n);
            for i in 0..n {
                workers.push(Arc::new(UdReactorWorker::start(
                    ctx.clone(),
                    i,
                    cq_depth,
                    rx_slots_per_reactor,
                    poll_us,
                    name_prefix,
                )?));
            }
            Ok(Arc::new(Self {
                ctx,
                workers,
                rr: AtomicUsize::new(0),
            }))
        }

        #[inline]
        pub fn num_reactors(&self) -> usize {
            self.workers.len()
        }

        fn pick_worker(&self) -> Arc<UdReactorWorker> {
            let idx = self.rr.fetch_add(1, Ordering::Relaxed) % self.workers.len();
            self.workers[idx].clone()
        }

        pub async fn connect<F, C>(
            &self,
            addr: String,
            timeout: Duration,
            on_frame: F,
            on_close: C,
        ) -> RdmaResult<Arc<RdmaChannel>>
        where
            F: FnMut(Bytes, &Arc<RdmaChannel>) + Send + 'static,
            C: FnOnce() + Send + 'static,
        {
            let worker = self.pick_worker();
            tokio::task::spawn_blocking(move || -> RdmaResult<Arc<RdmaChannel>> {
                let sock_addr: SocketAddr = addr
                    .to_socket_addrs()?
                    .next()
                    .ok_or_else(|| RdmaError::InvalidPeerAddr(addr.clone()))?;
                let mut stream = TcpStream::connect_timeout(&sock_addr, timeout)?;
                let _ = stream.set_nodelay(true);
                let _ = stream.set_read_timeout(Some(timeout));
                let _ = stream.set_write_timeout(Some(timeout));

                let local_peer_id = worker.alloc_peer_id();
                let mut local_hs = std::mem::MaybeUninit::<PmRdmaUdHandshake>::zeroed();
                unsafe {
                    pm_rdma_ud_reactor_fill_handshake(
                        worker.raw as *const PmRdmaUdReactor,
                        local_peer_id,
                        local_hs.as_mut_ptr(),
                    );
                }
                let local_hs = unsafe { local_hs.assume_init() };

                stream.write_all(&ud_hs_to_bytes(&local_hs))?;
                let mut peer_buf = [0u8; RDMA_UD_HANDSHAKE_LEN];
                stream.read_exact(&mut peer_buf)?;
                let peer_hs = ud_hs_from_bytes(&peer_buf)?;

                let ctrl_dup = stream.try_clone()?;
                let ctrl_fd = ctrl_dup.into_raw_fd();
                let raw_peer = unsafe {
                    pm_rdma_ud_peer_create(
                        worker.raw as *mut PmRdmaUdReactor,
                        ctrl_fd,
                        local_peer_id,
                        &peer_hs,
                    )
                };
                if raw_peer.is_null() {
                    drop(unsafe { std::fs::File::from_raw_fd(ctrl_fd) });
                    return Err(RdmaError::NativeOp("pm_rdma_ud_peer_create".into()));
                }

                let ch = worker.register_peer(
                    local_peer_id,
                    RawUdPeerPtr(raw_peer),
                    on_frame,
                    on_close,
                )?;

                let rdy_res = (|| -> RdmaResult<()> {
                    stream.write_all(&[1u8])?;
                    let mut ack = [0u8; 1];
                    stream.read_exact(&mut ack)?;
                    Ok(())
                })();
                drop(stream);
                if let Err(e) = rdy_res {
                    ch.close();
                    return Err(e);
                }
                Ok(ch)
            })
            .await?
        }

        pub async fn accept<F, C>(
            &self,
            std_stream: TcpStream,
            peer_hs_bytes: [u8; RDMA_UD_HANDSHAKE_LEN],
            on_frame: F,
            on_close: C,
        ) -> RdmaResult<Arc<RdmaChannel>>
        where
            F: FnMut(Bytes, &Arc<RdmaChannel>) + Send + 'static,
            C: FnOnce() + Send + 'static,
        {
            let worker = self.pick_worker();
            tokio::task::spawn_blocking(move || -> RdmaResult<Arc<RdmaChannel>> {
                let mut stream = std_stream;
                let _ = stream.set_nonblocking(false);
                let _ = stream.set_nodelay(true);
                let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
                let _ = stream.set_write_timeout(Some(Duration::from_secs(3)));

                let peer_hs = ud_hs_from_bytes(&peer_hs_bytes)?;
                let local_peer_id = worker.alloc_peer_id();
                let mut local_hs = std::mem::MaybeUninit::<PmRdmaUdHandshake>::zeroed();
                unsafe {
                    pm_rdma_ud_reactor_fill_handshake(
                        worker.raw as *const PmRdmaUdReactor,
                        local_peer_id,
                        local_hs.as_mut_ptr(),
                    );
                }
                let local_hs = unsafe { local_hs.assume_init() };

                let ctrl_dup = stream.try_clone()?;
                let ctrl_fd = ctrl_dup.into_raw_fd();
                let raw_peer = unsafe {
                    pm_rdma_ud_peer_create(
                        worker.raw as *mut PmRdmaUdReactor,
                        ctrl_fd,
                        local_peer_id,
                        &peer_hs,
                    )
                };
                if raw_peer.is_null() {
                    drop(unsafe { std::fs::File::from_raw_fd(ctrl_fd) });
                    return Err(RdmaError::NativeOp("pm_rdma_ud_peer_create (server)".into()));
                }

                // Register peer BEFORE sending local_hs so server's UD peer map is live first.
                let ch = worker.register_peer(
                    local_peer_id,
                    RawUdPeerPtr(raw_peer),
                    on_frame,
                    on_close,
                )?;

                let rdy_res = (|| -> RdmaResult<()> {
                    stream.write_all(&ud_hs_to_bytes(&local_hs))?;
                    let mut rdy = [0u8; 1];
                    stream.read_exact(&mut rdy)?;
                    stream.write_all(&[1u8])?;
                    Ok(())
                })();
                drop(stream);
                if let Err(e) = rdy_res {
                    ch.close();
                    return Err(e);
                }
                Ok(ch)
            })
            .await?
        }
    }
}

// ============================================================================
// Non-RDMA / non-Linux stub so default builds & macOS work with 0 dependencies
// ============================================================================
#[cfg(not(any(
    all(feature = "rdma", target_os = "linux"),
    all(feature = "rdma-ibverbs", target_os = "linux")
)))]
mod imp {
    use super::*;

    #[derive(Debug)]
    pub struct PmRdmaContext {
        pub info: String,
    }

    impl PmRdmaContext {
        pub fn open(_cfg: &RdmaConfig, _bind_addr: &str) -> RdmaResult<Arc<Self>> {
            Err(RdmaError::NotCompiled)
        }
    }

    pub struct RdmaChannel;

    impl RdmaChannel {
        #[inline]
        pub fn is_alive(&self) -> bool {
            false
        }

        pub fn close(&self) {}

        #[inline]
        pub fn send(&self, _frame: Bytes) -> RdmaResult<()> {
            Err(RdmaError::NotCompiled)
        }
    }

    pub struct RdmaUdReactorPool {
        pub ctx: Arc<PmRdmaContext>,
    }

    impl RdmaUdReactorPool {
        pub fn new(
            _ctx: Arc<PmRdmaContext>,
            _num_reactors: usize,
            _cq_depth: u32,
            _rx_slots_per_reactor: u32,
            _poll_us: u64,
            _name_prefix: &str,
        ) -> RdmaResult<Arc<Self>> {
            Err(RdmaError::NotCompiled)
        }

        #[inline]
        pub fn num_reactors(&self) -> usize {
            0
        }

        pub async fn connect<F, C>(
            &self,
            _addr: String,
            _timeout: std::time::Duration,
            _on_frame: F,
            _on_close: C,
        ) -> RdmaResult<Arc<RdmaChannel>>
        where
            F: FnMut(Bytes, &Arc<RdmaChannel>) + Send + 'static,
            C: FnOnce() + Send + 'static,
        {
            Err(RdmaError::NotCompiled)
        }

        pub async fn accept<F, C>(
            &self,
            _std_stream: std::net::TcpStream,
            _peer_hs_bytes: [u8; RDMA_UD_HANDSHAKE_LEN],
            _on_frame: F,
            _on_close: C,
        ) -> RdmaResult<Arc<RdmaChannel>>
        where
            F: FnMut(Bytes, &Arc<RdmaChannel>) + Send + 'static,
            C: FnOnce() + Send + 'static,
        {
            Err(RdmaError::NotCompiled)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn connect_rdma_channel<F, C>(
        _ctx: Arc<PmRdmaContext>,
        _addr: String,
        _timeout: std::time::Duration,
        _seed: u32,
        _slot_size: u32,
        _thread_name: &'static str,
        _on_frame: F,
        _on_close: C,
    ) -> RdmaResult<Arc<RdmaChannel>>
    where
        F: FnMut(Bytes, &Arc<RdmaChannel>) + Send + 'static,
        C: FnOnce() + Send + 'static,
    {
        Err(RdmaError::NotCompiled)
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn accept_rdma_channel<F, C>(
        _ctx: Arc<PmRdmaContext>,
        _std_stream: std::net::TcpStream,
        _peer_hs_bytes: [u8; RDMA_HANDSHAKE_LEN],
        _seed: u32,
        _slot_size: u32,
        _thread_name: &'static str,
        _on_frame: F,
        _on_close: C,
    ) -> RdmaResult<Arc<RdmaChannel>>
    where
        F: FnMut(Bytes, &Arc<RdmaChannel>) + Send + 'static,
        C: FnOnce() + Send + 'static,
    {
        Err(RdmaError::NotCompiled)
    }
}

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

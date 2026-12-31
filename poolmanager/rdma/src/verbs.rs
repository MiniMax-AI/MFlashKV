use super::*;

use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::fs::File;
use std::io::{Read, Write};
use std::net::{Ipv4Addr, Ipv6Addr, SocketAddr, TcpStream, ToSocketAddrs};
use std::os::fd::{AsFd, FromRawFd, IntoRawFd};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU8, AtomicUsize, Ordering};
use std::sync::{mpsc as std_mpsc, Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use ibverbs::transport::Ud;
use ibverbs::{
    AccessFlags, AddressHandle, AddressHandleAttribute, CompletionChannel, CompletionQueue,
    Context, Gid, MemoryRegion, Mtu, PortState, ProtectionDomain, QueuePair,
};
use nix::poll::{poll, PollFd, PollFlags, PollTimeout};
use nix::sys::eventfd::{EfdFlags, EventFd};
use smallvec::SmallVec;

const RC_DEPTH: usize = 128;
const UD_TX_DEPTH: usize = 1024;
const TX_BATCH: usize = 32;
const CQ_BATCH: usize = 64;
const INLINE_BYTES: usize = 256;

// Consecutive 32 KiB slot headers otherwise all map to the same L1 set.
// The negotiated wire capacity stays unchanged. Only local offsets differ.
fn rc_stride(slot_size: usize) -> usize {
    slot_size.next_multiple_of(128) + 64
}
const SIGNAL_MOD: usize = 16;
const UD_QKEY: u32 = 0x1111_1111;
const UD_GRH_LEN: usize = 40;
const UD_CHUNK_HDR_LEN: usize = 16;
const RECV_FLAG: u64 = 1 << 63;

// Back-to-back sends or receives indicate concurrent RPCs. Require repeated
// bursts before switching to events so an occasional heartbeat or push does
// not penalize otherwise sequential RPCs.
const BURST_COOLDOWN: Duration = Duration::from_millis(2);

struct PollPolicy {
    last_tx: Option<bool>,
    last_burst: Option<Instant>,
    alternating: u8,
    event_until: Instant,
}

impl PollPolicy {
    fn new() -> Self {
        Self {
            last_tx: None,
            last_burst: None,
            alternating: 0,
            event_until: Instant::now(),
        }
    }

    #[inline]
    fn observe(&mut self, tx: bool, count: usize) {
        if count == 0 {
            return;
        }
        if count > 1 || self.last_tx == Some(tx) {
            let now = Instant::now();
            if self
                .last_burst
                .is_some_and(|t| now.duration_since(t) < BURST_COOLDOWN)
            {
                self.event_until = now + BURST_COOLDOWN;
            }
            self.last_burst = Some(now);
            self.alternating = 0;
        } else if self.last_burst.is_some() {
            // Shared Raft heartbeats can briefly look like parallel traffic.
            // Four single-packet round trips are enough to resume normal polling
            // without spending the rest of the cooldown rearming the CQ.
            self.alternating += 1;
            if self.alternating == 8 {
                self.last_burst = None;
                self.event_until = Instant::now();
            }
        }
        self.last_tx = Some(tx);
    }
}

type IbMemory = MemoryRegion<Box<[u8]>>;
type FrameHandler = Box<dyn FnMut(Bytes, &Arc<RdmaChannel>) + Send + 'static>;
type CloseHandler = Box<dyn FnOnce() + Send + 'static>;

fn native(op: &str, err: impl fmt::Display) -> RdmaError {
    RdmaError::NativeOp(format!("{op}: {err}"))
}

fn modify_qp_ptr(
    qp: *mut ibverbs::ffi::ibv_qp,
    attr: &mut ibverbs::ffi::ibv_qp_attr,
    mask: i32,
) -> RdmaResult<()> {
    let rc = unsafe { ibverbs::ffi::ibv_modify_qp(qp, attr, mask) };
    if rc == 0 {
        Ok(())
    } else {
        Err(RdmaError::Io(io::Error::from_raw_os_error(rc)))
    }
}

fn post_recv_ptr(
    qp: *mut ibverbs::ffi::ibv_qp,
    mr: &IbMemory,
    wr_id: u64,
    start: usize,
    len: usize,
) -> RdmaResult<()> {
    let mut sge = ibverbs::ffi::ibv_sge {
        addr: mr.slice(start..start + len).addr(),
        length: len as u32,
        lkey: mr.lkey(),
    };
    let mut wr = ibverbs::ffi::ibv_recv_wr {
        wr_id,
        next: std::ptr::null_mut(),
        sg_list: &mut sge,
        num_sge: 1,
    };
    let mut bad = std::ptr::null_mut();
    let rc = unsafe { ibverbs::ffi::ibv_post_recv(qp, &mut wr, &mut bad) };
    if rc == 0 {
        Ok(())
    } else {
        Err(RdmaError::Io(io::Error::from_raw_os_error(rc)))
    }
}

fn bring_up_raw_rc(
    qp: *mut ibverbs::ffi::ibv_qp,
    ctx: &PmRdmaContext,
    peer: &PmRdmaHandshake,
    rx_mr: &IbMemory,
    slot_size: usize,
    local_psn: u32,
) -> RdmaResult<()> {
    use ibverbs::ffi as f;
    let mut attr = f::ibv_qp_attr::default();
    attr.qp_state = f::ibv_qp_state::IBV_QPS_INIT;
    attr.pkey_index = 0;
    attr.port_num = ctx.port_num;
    attr.qp_access_flags = f::ibv_access_flags::IBV_ACCESS_LOCAL_WRITE.0 as _;
    let mask = (f::ibv_qp_attr_mask::IBV_QP_STATE.0
        | f::ibv_qp_attr_mask::IBV_QP_PKEY_INDEX.0
        | f::ibv_qp_attr_mask::IBV_QP_PORT.0
        | f::ibv_qp_attr_mask::IBV_QP_ACCESS_FLAGS.0) as i32;
    modify_qp_ptr(qp, &mut attr, mask)?;
    for idx in 0..RC_DEPTH {
        post_recv_ptr(
            qp,
            rx_mr,
            RECV_FLAG | idx as u64,
            idx * rc_stride(slot_size),
            slot_size,
        )?;
    }
    attr = f::ibv_qp_attr::default();
    attr.qp_state = f::ibv_qp_state::IBV_QPS_RTR;
    attr.path_mtu = mtu_from_raw(mtu_raw(ctx.mtu).min(peer.mtu)).into();
    attr.dest_qp_num = peer.qpn;
    attr.rq_psn = peer.psn;
    attr.max_dest_rd_atomic = 1;
    attr.min_rnr_timer = 12;
    attr.ah_attr.is_global = 1;
    attr.ah_attr.port_num = ctx.port_num;
    attr.ah_attr.grh.sgid_index = ctx.gid_idx as u8;
    attr.ah_attr.grh.hop_limit = 64;
    attr.ah_attr.grh.dgid.raw = peer.gid;
    let mask = (f::ibv_qp_attr_mask::IBV_QP_STATE.0
        | f::ibv_qp_attr_mask::IBV_QP_AV.0
        | f::ibv_qp_attr_mask::IBV_QP_PATH_MTU.0
        | f::ibv_qp_attr_mask::IBV_QP_DEST_QPN.0
        | f::ibv_qp_attr_mask::IBV_QP_RQ_PSN.0
        | f::ibv_qp_attr_mask::IBV_QP_MAX_DEST_RD_ATOMIC.0
        | f::ibv_qp_attr_mask::IBV_QP_MIN_RNR_TIMER.0) as i32;
    modify_qp_ptr(qp, &mut attr, mask)?;
    attr = f::ibv_qp_attr::default();
    attr.qp_state = f::ibv_qp_state::IBV_QPS_RTS;
    attr.timeout = 12;
    attr.retry_cnt = 7;
    attr.rnr_retry = 7;
    attr.sq_psn = local_psn;
    attr.max_rd_atomic = 1;
    let mask = (f::ibv_qp_attr_mask::IBV_QP_STATE.0
        | f::ibv_qp_attr_mask::IBV_QP_TIMEOUT.0
        | f::ibv_qp_attr_mask::IBV_QP_RETRY_CNT.0
        | f::ibv_qp_attr_mask::IBV_QP_RNR_RETRY.0
        | f::ibv_qp_attr_mask::IBV_QP_SQ_PSN.0
        | f::ibv_qp_attr_mask::IBV_QP_MAX_QP_RD_ATOMIC.0) as i32;
    modify_qp_ptr(qp, &mut attr, mask)?;
    Ok(())
}

// Single-message RPCs only need one WR. Avoid clearing a full batch of
// descriptors for every small append or acknowledgement.
fn post_send_batch_raw<const N: usize>(
    qp: *mut ibverbs::ffi::ibv_qp,
    mr: &IbMemory,
    jobs: &[(u64, usize, usize, bool)],
    inline_bytes: usize,
) -> RdmaResult<()> {
    if jobs.is_empty() {
        return Ok(());
    }
    debug_assert!(jobs.len() <= N);
    let mut sges = [ibverbs::ffi::ibv_sge::default(); N];
    for (i, &(_, offset, len, _)) in jobs.iter().enumerate() {
        let slice = mr.slice(offset..offset + len);
        sges[i] = ibverbs::ffi::ibv_sge {
            addr: slice.addr(),
            length: len as u32,
            lkey: slice.lkey(),
        };
    }
    let mut wrs = [ibverbs::ffi::ibv_send_wr::default(); N];
    for i in 0..jobs.len() {
        let wr_id = jobs[i].0;
        let signaled = jobs[i].3;
        wrs[i] = ibverbs::ffi::ibv_send_wr {
            wr_id,
            next: std::ptr::null_mut(),
            sg_list: std::ptr::null_mut(),
            num_sge: 1,
            opcode: ibverbs::ffi::ibv_wr_opcode::IBV_WR_SEND,
            send_flags: if signaled {
                ibverbs::ffi::ibv_send_flags::IBV_SEND_SIGNALED.0
            } else {
                0
            },
            wr: Default::default(),
            qp_type: Default::default(),
            __bindgen_anon_1: Default::default(),
            __bindgen_anon_2: Default::default(),
        };
        if jobs[i].2 <= inline_bytes {
            wrs[i].send_flags |= ibverbs::ffi::ibv_send_flags::IBV_SEND_INLINE.0;
        }
    }
    // Derive links only after both arrays are fully initialized and stationary.
    let sge_base = sges.as_mut_ptr();
    let wr_base = wrs.as_mut_ptr();
    for i in 0..jobs.len() {
        unsafe {
            (*wr_base.add(i)).sg_list = sge_base.add(i);
            (*wr_base.add(i)).next = if i + 1 < jobs.len() {
                wr_base.add(i + 1)
            } else {
                std::ptr::null_mut()
            };
        }
    }
    let mut bad = std::ptr::null_mut();
    let rc = unsafe { ibverbs::ffi::ibv_post_send(qp, wr_base, &mut bad) };
    if rc == 0 {
        Ok(())
    } else {
        Err(RdmaError::Io(io::Error::from_raw_os_error(rc)))
    }
}

fn mtu_raw(mtu: Mtu) -> u16 {
    ibverbs::ffi::ibv_mtu::from(mtu).0 as u16
}

fn mtu_from_raw(raw: u16) -> Mtu {
    ibverbs::ffi::ibv_mtu(raw as u32).into()
}

fn magic_bytes(magic: [u8; 4]) -> u32 {
    u32::from_ne_bytes(magic)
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
        std::ptr::copy_nonoverlapping(buf.as_ptr(), hs.as_mut_ptr() as *mut u8, RDMA_HANDSHAKE_LEN);
        Ok(hs.assume_init())
    }
}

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

pub struct PmRdmaContext {
    ctx: Context,
    pd: ProtectionDomain,
    port_num: u8,
    gid_idx: u32,
    gid: Gid,
    mtu: Mtu,
    pub info: String,
    pub poll_us: u64,
}

impl PmRdmaContext {
    pub fn open(cfg: &RdmaConfig, bind_addr: &str) -> RdmaResult<Arc<Self>> {
        let devices = ibverbs::devices().map_err(|e| native("ibv_get_device_list", e))?;
        let device = devices
            .iter()
            .find(|device| match (&cfg.dev, device.name()) {
                (Some(expected), Some(name)) => name.to_bytes() == expected.as_bytes(),
                (Some(_), None) => false,
                (None, _) => true,
            })
            .ok_or_else(|| RdmaError::OpenDevice {
                dev: cfg.dev.clone(),
                port: cfg.port_num,
                gid_idx: cfg.gid_idx,
            })?;
        let device_name = device
            .name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| "unknown".to_string());
        let ctx = device.open().map_err(|e| native("ibv_open_device", e))?;
        let port_num = u8::try_from(cfg.port_num.max(1)).unwrap_or(1);
        let port = ctx
            .query_port(port_num)
            .map_err(|e| native("ibv_query_port", e))?;
        if port.state() != PortState::Active {
            return Err(RdmaError::OpenDevice {
                dev: Some(device_name),
                port: cfg.port_num,
                gid_idx: cfg.gid_idx,
            });
        }

        let gid = if cfg.gid_idx >= 0 {
            GidEntryAt {
                gid: ctx
                    .query_gid(port_num, cfg.gid_idx as u32)
                    .map_err(|e| native("ibv_query_gid", e))?,
                gid_index: cfg.gid_idx as u32,
            }
        } else {
            let bind_ip = bind_addr
                .rsplit_once(':')
                .and_then(|(host, _)| host.parse::<Ipv4Addr>().ok());
            let table = ctx
                .gid_table()
                .map_err(|e| native("ibv_query_gid_table", e))?;
            let matching = bind_ip.and_then(|ip| {
                table.iter().find(|entry| {
                    entry.port_num == port_num
                        && Ipv6Addr::from(entry.gid).to_ipv4_mapped() == Some(ip)
                })
            });
            let selected = match matching {
                Some(entry) => GidEntryAt {
                    gid: entry.gid,
                    gid_index: entry.gid_index,
                },
                None => {
                    let entry = ctx
                        .routable_gid(port_num)
                        .map_err(|e| native("ibv_routable_gid", e))?
                        .ok_or_else(|| RdmaError::OpenDevice {
                            dev: Some(device_name.clone()),
                            port: cfg.port_num,
                            gid_idx: cfg.gid_idx,
                        })?;
                    GidEntryAt {
                        gid: entry.gid,
                        gid_index: entry.gid_index,
                    }
                }
            };
            selected
        };

        let info = format!(
            "{device_name}: port={port_num} gid={} mtu={} crate=ibverbs",
            gid.gid_index,
            port.active_mtu()
        );
        Ok(Arc::new(Self {
            pd: ctx.alloc_pd().map_err(|e| native("ibv_alloc_pd", e))?,
            ctx,
            port_num,
            gid_idx: gid.gid_index,
            gid: gid.gid,
            mtu: port.active_mtu(),
            info,
            poll_us: cfg.poll_us,
        }))
    }
}

struct GidEntryAt {
    gid: Gid,
    gid_index: u32,
}

impl fmt::Debug for PmRdmaContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PmRdmaContext")
            .field("info", &self.info)
            .field("poll_us", &self.poll_us)
            .finish()
    }
}

struct WakePipe(EventFd);

impl WakePipe {
    fn new() -> io::Result<Self> {
        Ok(Self(EventFd::from_flags(
            EfdFlags::EFD_CLOEXEC | EfdFlags::EFD_NONBLOCK,
        )?))
    }
    fn wake(&self) {
        // EAGAIN means the counter is already readable.
        while self.0.write(1) == Err(nix::errno::Errno::EINTR) {}
    }
    fn drain(&self) {
        while self.0.read() == Err(nix::errno::Errno::EINTR) {}
    }
}

// RC has a single control socket. Watch its FIN in the same poll as the
// wakeup and completion channel instead of a separate syscall after each event.
// UD shares a QP across peers and checks their sockets in the periodic sweep.
fn wait_fds(channel: &CompletionChannel, wake: &WakePipe, ctrl: Option<&File>) -> RdmaResult<bool> {
    let mut fds = [
        PollFd::new(channel.as_fd(), PollFlags::POLLIN),
        PollFd::new(wake.0.as_fd(), PollFlags::POLLIN),
        PollFd::new(
            ctrl.map_or_else(|| wake.0.as_fd(), |f| f.as_fd()),
            PollFlags::POLLIN,
        ),
    ];
    let nfds = if ctrl.is_some() { 3 } else { 2 };
    match poll(&mut fds[..nfds], PollTimeout::from(50u16)) {
        Ok(_) => (),
        Err(nix::errno::Errno::EINTR) => return Ok(false),
        Err(e) => return Err(native("poll", e)),
    }
    if fds[0]
        .revents()
        .unwrap_or(PollFlags::empty())
        .contains(PollFlags::POLLIN)
    {
        channel
            .poll_event()
            .map_err(|e| native("ibv_get_cq_event", e))?;
    }
    if fds[1]
        .revents()
        .unwrap_or(PollFlags::empty())
        .contains(PollFlags::POLLIN)
    {
        wake.drain();
    }
    Ok(ctrl.is_some() && ctrl_closed(fds[2].revents().unwrap_or(PollFlags::empty())))
}

// No application bytes follow the handshake. POLLIN also reports a TCP FIN.
fn ctrl_closed(revents: PollFlags) -> bool {
    revents.intersects(
        PollFlags::POLLIN | PollFlags::POLLHUP | PollFlags::POLLERR | PollFlags::POLLNVAL,
    )
}

// Own raw handles during setup as well as normal operation. Failed handshakes
// must destroy the QP before the CQ, and both before their channel and PD.
struct RcResources {
    ctx: Arc<PmRdmaContext>,
    qp: *mut ibverbs::ffi::ibv_qp,
    cq: *mut ibverbs::ffi::ibv_cq,
    channel: CompletionChannel,
    ctrl: File,
    slot_size: usize,
    local_psn: u32,
    inline_bytes: usize,
}

impl RcResources {
    fn new(ctx: Arc<PmRdmaContext>, ctrl: File, seed: u32, slot_size: u32) -> RdmaResult<Self> {
        use ibverbs::ffi as f;
        let slot_size = (slot_size as usize).max(256);
        let channel = ctx
            .ctx
            .create_comp_channel()
            .map_err(|e| native("ibv_create_comp_channel", e))?;
        let cq = unsafe {
            f::ibv_create_cq(
                ctx.ctx.as_raw(),
                (2 * RC_DEPTH) as i32,
                std::ptr::null_mut(),
                channel.as_raw(),
                0,
            )
        };
        if cq.is_null() {
            return Err(RdmaError::Io(io::Error::last_os_error()));
        }
        let mut init = f::ibv_qp_init_attr::default();
        init.send_cq = cq;
        init.recv_cq = cq;
        init.qp_type = f::ibv_qp_type::IBV_QPT_RC;
        init.sq_sig_all = 0;
        init.cap.max_send_wr = RC_DEPTH as u32;
        init.cap.max_recv_wr = RC_DEPTH as u32;
        init.cap.max_send_sge = 1;
        init.cap.max_recv_sge = 1;
        init.cap.max_inline_data = INLINE_BYTES as u32;
        let mut qp = unsafe { f::ibv_create_qp(ctx.pd.as_raw(), &mut init) };
        if qp.is_null() {
            init.cap.max_inline_data = 0;
            qp = unsafe { f::ibv_create_qp(ctx.pd.as_raw(), &mut init) };
        }
        if qp.is_null() {
            unsafe { f::ibv_destroy_cq(cq) };
            return Err(RdmaError::Io(io::Error::last_os_error()));
        }
        Ok(Self {
            ctx,
            qp,
            cq,
            channel,
            ctrl,
            slot_size,
            inline_bytes: init.cap.max_inline_data as usize,
            local_psn: seed.wrapping_mul(2_654_435_761) & 0x00ff_ffff,
        })
    }

    fn handshake(&self) -> RdmaResult<PmRdmaHandshake> {
        Ok(PmRdmaHandshake {
            magic: magic_bytes(RDMA_HANDSHAKE_MAGIC),
            version: 1,
            mtu: mtu_raw(self.ctx.mtu),
            qpn: unsafe { (*self.qp).qp_num },
            psn: self.local_psn,
            gid: self.ctx.gid.into(),
            slot_size: self.slot_size as u32,
            rq_credits: RC_DEPTH as u32,
        })
    }

    fn finish(self, peer: PmRdmaHandshake) -> RdmaResult<RcConnection> {
        if peer.version != 1
            || peer.rq_credits < 8
            || mtu_from_raw(peer.mtu).bytes() == 0
            || peer.slot_size < 256
        {
            return Err(RdmaError::NativeOp("invalid RC handshake".into()));
        }
        let slot_size = self.slot_size.min(peer.slot_size as usize);
        // RC segments SENDs at the path MTU in hardware. One WR may fill a receive slot.
        let max_chunk_pay = slot_size - RDMA_CHUNK_HDR_LEN;
        let rx_mr = self
            .ctx
            .pd
            .allocate(RC_DEPTH * rc_stride(slot_size), AccessFlags::LOCAL_WRITE)
            .map_err(|e| native("allocate RC RX ring", e))?;
        let tx_mr = self
            .ctx
            .pd
            .allocate(
                RC_DEPTH * rc_stride(slot_size) + TX_BATCH * INLINE_BYTES,
                AccessFlags::LOCAL_WRITE,
            )
            .map_err(|e| native("allocate RC TX ring", e))?;
        // Declare after the MRs to guarantee teardown ordering on setup failure.
        let resources = self;
        bring_up_raw_rc(
            resources.qp,
            &resources.ctx,
            &peer,
            &rx_mr,
            slot_size,
            resources.local_psn,
        )?;
        Ok(RcConnection {
            resources,
            completions: [ibverbs::ffi::ibv_wc::default(); CQ_BATCH],
            rx_mr,
            tx_mr,
            slot_size,
            stride: rc_stride(slot_size),
            max_chunk_pay,
            remote_recv_credits: peer.rq_credits as usize,
            pending_credits: 0,
            policy: PollPolicy::new(),
            next_tx_seq: 0,
            sq_pending: 0,
            sq_unsignaled: 0,
        })
    }
}

struct RcConnection {
    resources: RcResources,
    completions: [ibverbs::ffi::ibv_wc; CQ_BATCH],
    rx_mr: IbMemory,
    tx_mr: IbMemory,
    slot_size: usize,
    stride: usize,
    max_chunk_pay: usize,
    remote_recv_credits: usize,
    pending_credits: usize,
    policy: PollPolicy,
    next_tx_seq: u64,
    sq_pending: usize,
    sq_unsignaled: usize,
}

// The completed connection moves once to the IO thread, which exclusively
// owns its QP/CQ and registered rings for the rest of their lifetime.
unsafe impl Send for RcConnection {}

struct TxInProgress {
    frame: Bytes,
    offset: usize,
    chunk_idx: u16,
    chunk_cnt: u16,
}

impl TxInProgress {
    #[inline]
    fn new(frame: Bytes, max_pay: usize) -> Self {
        Self {
            chunk_cnt: chunk_count_for_len(frame.len(), max_pay),
            frame,
            offset: 0,
            chunk_idx: 0,
        }
    }
}

fn write_rc_header(
    tx_mr: &mut IbMemory,
    start: usize,
    pending_credits: &mut usize,
    total_len: u32,
    chunk_idx: u16,
    chunk_cnt: u16,
    payload: &[u8],
) {
    let ack = (*pending_credits).min(u16::MAX as usize) as u16;
    *pending_credits -= ack as usize;
    let header = tx_mr.bytes_mut();
    header[start..start + 4].copy_from_slice(&total_len.to_ne_bytes());
    header[start + 4..start + 6].copy_from_slice(&chunk_idx.to_ne_bytes());
    header[start + 6..start + 8].copy_from_slice(&chunk_cnt.to_ne_bytes());
    header[start + 8..start + 10].copy_from_slice(&ack.to_ne_bytes());
    header[start + 10..start + 12].fill(0);
    header[start + RDMA_CHUNK_HDR_LEN..start + RDMA_CHUNK_HDR_LEN + payload.len()]
        .copy_from_slice(payload);
}

impl RcConnection {
    #[inline]
    fn tx_offset(&self, job: usize, wire_len: usize) -> usize {
        // Inline WRs are copied by the provider before post_send returns.
        // Keep one hot slot per WR in this doorbell, disjoint from DMA slots.
        if wire_len <= self.resources.inline_bytes.min(INLINE_BYTES) {
            RC_DEPTH * self.stride + job * INLINE_BYTES
        } else {
            self.next_tx_seq as usize % RC_DEPTH * self.stride
        }
    }

    fn send_budget(&self) -> usize {
        (RC_DEPTH - self.sq_pending)
            .saturating_sub(2)
            .min(self.remote_recv_credits.saturating_sub(2))
    }

    fn flush_tx(
        &mut self,
        local_tx: &mut VecDeque<Bytes>,
        active_tx: &mut Option<TxInProgress>,
        credit_threshold: usize,
    ) -> RdmaResult<bool> {
        if active_tx.is_none() && local_tx.is_empty() && self.pending_credits < credit_threshold {
            return Ok(false);
        }
        let mut allowed = self.send_budget().min(TX_BATCH);
        let mut jobs = SmallVec::<[_; TX_BATCH]>::new();
        while allowed > 0 {
            if active_tx.is_none() {
                let Some(frame) = local_tx.pop_front() else {
                    break;
                };
                *active_tx = Some(TxInProgress::new(frame, self.max_chunk_pay));
            }
            // Cannot panic: `active_tx` was already `Some` or just initialized above (empty `local_tx` breaks out).
            let tx = active_tx.as_mut().unwrap();
            let len = (tx.frame.len() - tx.offset).min(self.max_chunk_pay);
            let start = self.tx_offset(jobs.len(), RDMA_CHUNK_HDR_LEN + len);
            write_rc_header(
                &mut self.tx_mr,
                start,
                &mut self.pending_credits,
                tx.frame.len() as u32,
                tx.chunk_idx,
                tx.chunk_cnt,
                &tx.frame[tx.offset..tx.offset + len],
            );
            self.sq_unsignaled += 1;
            let signaled = self.sq_unsignaled >= SIGNAL_MOD || self.sq_pending + 1 >= RC_DEPTH - 8;
            let wr_id = if signaled {
                let count = self.sq_unsignaled as u64;
                self.sq_unsignaled = 0;
                count
            } else {
                0
            };
            jobs.push((wr_id, start, RDMA_CHUNK_HDR_LEN + len, signaled));
            self.next_tx_seq += 1;
            self.sq_pending += 1;
            self.remote_recv_credits = self.remote_recv_credits.saturating_sub(1);
            tx.offset += len;
            tx.chunk_idx += 1;
            if tx.chunk_idx >= tx.chunk_cnt {
                *active_tx = None;
            }
            allowed -= 1;
        }
        self.policy.observe(true, jobs.len());
        // Reserved SQ/RQ slots allow credit-only traffic when data is backpressured.
        if jobs.len() < TX_BATCH
            && self.pending_credits >= credit_threshold
            && self.remote_recv_credits > 0
            && self.sq_pending < RC_DEPTH - 1
        {
            let start = self.tx_offset(jobs.len(), RDMA_CHUNK_HDR_LEN);
            write_rc_header(
                &mut self.tx_mr,
                start,
                &mut self.pending_credits,
                0,
                0,
                0,
                &[],
            );
            self.sq_unsignaled += 1;
            let wr_id = self.sq_unsignaled as u64;
            self.sq_unsignaled = 0;
            jobs.push((wr_id, start, RDMA_CHUNK_HDR_LEN, true));
            self.next_tx_seq += 1;
            self.sq_pending += 1;
            self.remote_recv_credits = self.remote_recv_credits.saturating_sub(1);
        }
        if jobs.is_empty() {
            Ok(false)
        } else {
            let post = if jobs.len() == 1 {
                post_send_batch_raw::<1>
            } else {
                post_send_batch_raw::<TX_BATCH>
            };
            post(
                self.resources.qp,
                &self.tx_mr,
                &jobs,
                self.resources.inline_bytes,
            )?;
            Ok(true)
        }
    }

    fn poll<F>(
        &mut self,
        reasm: &mut ChunkReassembler,
        on_frame: &mut F,
        ch: &Arc<RdmaChannel>,
    ) -> RdmaResult<bool>
    where
        F: FnMut(Bytes, &Arc<RdmaChannel>),
    {
        use ibverbs::ffi as f;
        let wc = &mut self.completions;
        let n = unsafe { f::ibv_poll_cq(self.resources.cq, wc.len() as i32, wc.as_mut_ptr()) };
        if n < 0 {
            return Err(native("ibv_poll_cq", n));
        }
        let mut received = 0;
        for item in &wc[..n as usize] {
            if item.status != f::ibv_wc_status::IBV_WC_SUCCESS {
                return Err(RdmaError::NativeOp(format!(
                    "RC WC status={:?}",
                    item.status
                )));
            }
            let id = item.wr_id;
            if id & RECV_FLAG == 0 {
                self.sq_pending = self.sq_pending.saturating_sub(id as usize);
                continue;
            }
            let slot = (id & !RECV_FLAG) as usize;
            if slot >= RC_DEPTH
                || item.byte_len < RDMA_CHUNK_HDR_LEN as u32
                || item.byte_len as usize > self.slot_size
            {
                return Err(RdmaError::NativeOp("invalid RC receive completion".into()));
            }
            let start = slot * self.stride;
            let bytes = self.rx_mr.bytes();
            // Cannot panic: `slot < RC_DEPTH` and `item.byte_len >= RDMA_CHUNK_HDR_LEN` (12B) within `rx_mr`, matching 4/2/2/2-byte slices.
            let total_len = u32::from_ne_bytes(bytes[start..start + 4].try_into().unwrap());
            let chunk_idx = u16::from_ne_bytes(bytes[start + 4..start + 6].try_into().unwrap());
            let chunk_cnt = u16::from_ne_bytes(bytes[start + 6..start + 8].try_into().unwrap());
            let ack = u16::from_ne_bytes(bytes[start + 8..start + 10].try_into().unwrap());
            self.remote_recv_credits = self.remote_recv_credits.saturating_add(ack as usize);
            if chunk_cnt > 0 {
                received += 1;
                let payload_start = start + RDMA_CHUNK_HDR_LEN;
                let payload_end = start + item.byte_len as usize;
                if let Some(frame) = reasm.push_chunk(
                    total_len,
                    chunk_idx,
                    chunk_cnt,
                    &bytes[payload_start..payload_end],
                ) {
                    on_frame(frame, ch);
                }
            }
            post_recv_ptr(
                self.resources.qp,
                &self.rx_mr,
                RECV_FLAG | slot as u64,
                start,
                self.slot_size,
            )?;
            self.pending_credits += 1;
        }
        self.policy.observe(false, received);
        Ok(n > 0)
    }
}

impl Drop for RcResources {
    fn drop(&mut self) {
        unsafe {
            ibverbs::ffi::ibv_destroy_qp(self.qp);
            ibverbs::ffi::ibv_destroy_cq(self.cq);
        }
    }
}

// Only producers modify the phase during normal polling. Publish once per
// empty -> nonempty transition. The phase cannot flip again until the sole
// consumer has drained that batch under the same lock.
const PARKED: u8 = 2;
const CLOSED: u8 = 3;

#[repr(align(64))]
struct RcSignal {
    state: AtomicU8,
    wake: WakePipe,
}

struct RcFrames {
    phase: u8,
    first: Option<Bytes>,
    rest: VecDeque<Bytes>,
}

struct DedicatedQueue {
    signal: RcSignal,
    frames: Mutex<RcFrames>,
}

impl DedicatedQueue {
    fn new() -> io::Result<Self> {
        Ok(Self {
            signal: RcSignal {
                state: AtomicU8::new(0),
                wake: WakePipe::new()?,
            },
            frames: Mutex::new(RcFrames {
                phase: 0,
                first: None,
                rest: VecDeque::with_capacity(256),
            }),
        })
    }

    #[inline]
    fn state(&self) -> u8 {
        self.signal.state.load(Ordering::SeqCst)
    }

    #[inline]
    fn send(&self, frame: Bytes) -> RdmaResult<()> {
        // Cannot panic: `frames` critical sections only mutate `RcFrames`/atomics and never panic, so the mutex is never poisoned.
        let mut frames = self.frames.lock().unwrap();
        if self.state() == CLOSED {
            return Err(RdmaError::ChannelClosed);
        }
        if frames.first.is_some() {
            frames.rest.push_back(frame);
            return Ok(());
        }
        frames.first = Some(frame);
        frames.phase ^= 1;
        let prev = self.signal.state.swap(frames.phase, Ordering::SeqCst);
        drop(frames);
        if prev == PARKED {
            self.signal.wake.wake();
        }
        Ok(())
    }

    // On the common one-frame path the first Bytes moves straight into
    // active_tx. Only bursts or a credit stall need a queue of pending frames.
    #[inline]
    fn take(&self, local: &mut VecDeque<Bytes>, active: &mut Option<TxInProgress>, max_pay: usize) {
        // Cannot panic: `frames` critical sections never panic, so the mutex is never poisoned.
        let mut frames = self.frames.lock().unwrap();
        let Some(first) = frames.first.take() else {
            return; // Closed between the phase check and lock acquisition.
        };
        if active.is_none() && local.is_empty() {
            *active = Some(TxInProgress::new(first, max_pay));
            if !frames.rest.is_empty() {
                std::mem::swap(local, &mut frames.rest);
            }
        } else {
            local.push_back(first);
            local.append(&mut frames.rest);
        }
    }

    // A producer publishing before this CAS changes the phase and prevents
    // sleep. One publishing afterwards sees PARKED and signals the eventfd.
    fn park(&self, seen: u8) -> bool {
        self.signal
            .state
            .compare_exchange(seen, PARKED, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
    }

    fn unpark(&self, seen: u8) {
        // Never overwrite a concurrently published batch or a close.
        let _ =
            self.signal
                .state
                .compare_exchange(PARKED, seen, Ordering::SeqCst, Ordering::SeqCst);
    }

    fn close(&self) {
        // Cannot panic: `frames` critical sections never panic, so the mutex is never poisoned.
        let mut frames = self.frames.lock().unwrap();
        let prev = self.signal.state.swap(CLOSED, Ordering::SeqCst);
        frames.first = None;
        frames.rest.clear();
        drop(frames);
        if prev == PARKED {
            self.signal.wake.wake();
        }
    }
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
            ChannelInner::Dedicated(q) => q.state() != CLOSED,
            ChannelInner::Ud(s) => s.alive.load(Ordering::SeqCst),
        }
    }

    pub fn close(&self) {
        match &self.inner {
            ChannelInner::Dedicated(q) => q.close(),
            ChannelInner::Ud(s) => {
                if s.alive.swap(false, Ordering::SeqCst) {
                    // Cannot panic: `cmds` critical sections never panic (callbacks run unlocked), so the mutex is never poisoned.
                    let mut cmds = s.reactor.cmds.lock().unwrap();
                    if !s.reactor.shutdown.load(Ordering::SeqCst) {
                        cmds.push_back(UdReactorCmd::ClosePeer {
                            peer_id: s.peer_id,
                            state: s.clone(),
                        });
                        s.reactor.has_cmds.store(true, Ordering::SeqCst);
                    }
                    drop(cmds);
                    s.reactor.wake.wake();
                }
            }
        }
    }

    #[inline]
    pub fn send(&self, frame: Bytes) -> RdmaResult<()> {
        match &self.inner {
            ChannelInner::Dedicated(q) => q.send(frame),
            ChannelInner::Ud(s) => {
                if !s.alive.load(Ordering::SeqCst) {
                    return Err(RdmaError::ChannelClosed);
                }
                // Cannot panic: `s.tx` critical sections only push/pop `VecDeque<Bytes>` and never panic.
                let mut tx = s.tx.lock().unwrap();
                let pending = !tx.is_empty();
                tx.push_back(frame);
                // Only the first producer for this queue needs to publish.
                // The reactor clears queued and drains tx under the same lock.
                if pending || s.queued.swap(true, Ordering::SeqCst) {
                    return Ok(());
                }
                drop(tx);
                // Cannot panic: `ready` critical sections only touch `VecDeque<u32>`/atomics and never panic.
                let mut ready = s.reactor.ready.lock().unwrap();
                ready.push_back(s.peer_id);
                // Publish ready work with SeqCst before checking `sleeping`;
                // the reactor pairs this with its SeqCst sleep store and recheck.
                s.reactor.has_ready.store(true, Ordering::SeqCst);
                drop(ready);
                if s.reactor.sleeping.load(Ordering::SeqCst) {
                    s.reactor.wake.wake();
                }
                Ok(())
            }
        }
    }
}

fn file_closed(file: &File) -> bool {
    let mut fds = [PollFd::new(file.as_fd(), PollFlags::POLLIN)];
    if let Err(e) = poll(&mut fds, PollTimeout::ZERO) {
        return e != nix::errno::Errno::EINTR;
    }
    ctrl_closed(fds[0].revents().unwrap_or(PollFlags::empty()))
}

fn spawn_rc_io_thread<F, C>(
    mut conn: RcConnection,
    poll_us: u64,
    thread_name: &'static str,
    mut on_frame: F,
    on_close: C,
) -> RdmaResult<Arc<RdmaChannel>>
where
    F: FnMut(Bytes, &Arc<RdmaChannel>) + Send + 'static,
    C: FnOnce() + Send + 'static,
{
    let q = Arc::new(DedicatedQueue::new()?);
    let ch = Arc::new(RdmaChannel {
        inner: ChannelInner::Dedicated(q.clone()),
    });
    let ch_thr = ch.clone();
    let q_thr = q;

    std::thread::Builder::new()
        .name(thread_name.to_string())
        .spawn(move || {
            let mut reasm = ChunkReassembler::new();
            let mut local_tx = VecDeque::with_capacity(256);
            let mut active_tx = None;
            let poll_window = Duration::from_micros(poll_us);
            let mut last_active = Instant::now();
            let mut idle_iters = 0u32;

            let mut seen = 0;
            'io: loop {
                let state = q_thr.state();
                if state == CLOSED {
                    break;
                }

                let mut did_work = match conn.poll(&mut reasm, &mut on_frame, &ch_thr) {
                    Ok(worked) => worked,
                    Err(e) => {
                        eprintln!("[pm-rdma] RC poll failed: {e}");
                        break;
                    }
                };
                if state != seen {
                    q_thr.take(&mut local_tx, &mut active_tx, conn.max_chunk_pay);
                    seen = state;
                }
                let threshold = if active_tx.is_some() || !local_tx.is_empty() {
                    8
                } else {
                    32
                };
                match conn.flush_tx(&mut local_tx, &mut active_tx, threshold) {
                    Ok(worked) => did_work |= worked,
                    Err(e) => {
                        eprintln!("[pm-rdma] RC send failed: {e}");
                        break;
                    }
                }
                if did_work {
                    idle_iters = 0;
                    last_active = Instant::now();
                    continue;
                }
                idle_iters = idle_iters.wrapping_add(1);
                if idle_iters.is_multiple_of(4096) && file_closed(&conn.resources.ctrl) {
                    break;
                }
                // During concurrent replication, give the next CQE a short
                // chance to arrive before paying for an arm + wakeup cycle.
                let window = if last_active < conn.policy.event_until {
                    poll_window.min(Duration::from_micros(3))
                } else {
                    poll_window
                };
                if poll_us > 0 && (!idle_iters.is_multiple_of(32) || last_active.elapsed() < window)
                {
                    std::hint::spin_loop();
                    continue;
                }

                if unsafe { ibverbs::ffi::ibv_req_notify_cq(conn.resources.cq, 0) } != 0 {
                    eprintln!("RC req_notify failed on cq={:?}", conn.resources.cq);
                    break;
                }
                if !q_thr.park(seen) {
                    idle_iters = 0;
                    continue;
                }
                // CQ notification and software publication are independent.
                // Recheck both after arming, including sends from on_frame.
                let result = match conn.poll(&mut reasm, &mut on_frame, &ch_thr) {
                    Ok(false) if q_thr.state() == PARKED => wait_fds(
                        &conn.resources.channel,
                        &q_thr.signal.wake,
                        Some(&conn.resources.ctrl),
                    ),
                    Ok(_) => Ok(false),
                    Err(e) => Err(e),
                };
                q_thr.unpark(seen);
                match result {
                    Ok(false) => (),
                    Ok(true) => break 'io,
                    Err(e) => {
                        eprintln!("[pm-rdma] RC wait failed: {e}");
                        break;
                    }
                }
                idle_iters = 0;
            }

            q_thr.close();
            on_close();
        })
        .map_err(RdmaError::Io)?;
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
    let poll_us = ctx.poll_us;
    let conn = tokio::task::spawn_blocking(move || -> RdmaResult<RcConnection> {
        let sock_addr: SocketAddr = addr
            .to_socket_addrs()?
            .next()
            .ok_or_else(|| RdmaError::InvalidPeerAddr(addr.clone()))?;
        let mut stream = TcpStream::connect_timeout(&sock_addr, timeout)?;
        stream.set_nodelay(true)?;
        stream.set_read_timeout(Some(timeout))?;
        stream.set_write_timeout(Some(timeout))?;
        let ctrl = unsafe { File::from_raw_fd(stream.try_clone()?.into_raw_fd()) };
        let resources = RcResources::new(ctx, ctrl, seed, slot_size)?;
        let local_hs = resources.handshake()?;
        stream.write_all(&hs_to_bytes(&local_hs))?;
        let mut peer_buf = [0u8; RDMA_HANDSHAKE_LEN];
        stream.read_exact(&mut peer_buf)?;
        let conn = resources.finish(hs_from_bytes(&peer_buf)?)?;
        stream.write_all(&[1])?;
        let mut ack = [0u8; 1];
        stream.read_exact(&mut ack)?;
        Ok(conn)
    })
    .await??;
    spawn_rc_io_thread(conn, poll_us, thread_name, on_frame, on_close)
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
    let poll_us = ctx.poll_us;
    let conn = tokio::task::spawn_blocking(move || -> RdmaResult<RcConnection> {
        let mut stream = std_stream;
        stream.set_nonblocking(false)?;
        stream.set_nodelay(true)?;
        stream.set_read_timeout(Some(Duration::from_secs(3)))?;
        stream.set_write_timeout(Some(Duration::from_secs(3)))?;
        let ctrl = unsafe { File::from_raw_fd(stream.try_clone()?.into_raw_fd()) };
        let resources = RcResources::new(ctx, ctrl, seed, slot_size)?;
        let peer_hs = hs_from_bytes(&peer_hs_bytes)?;
        let local_hs = resources.handshake()?;
        let conn = resources.finish(peer_hs)?;
        stream.write_all(&hs_to_bytes(&local_hs))?;
        let mut ready = [0u8; 1];
        stream.read_exact(&mut ready)?;
        stream.write_all(&[1])?;
        Ok(conn)
    })
    .await??;
    spawn_rc_io_thread(conn, poll_us, thread_name, on_frame, on_close)
}

struct UdPeer {
    ah: AddressHandle,
    remote_qpn: u32,
    remote_peer_id: u32,
    max_chunk_pay: usize,
    ctrl: File,
}

struct UdDevice {
    ctx: Arc<PmRdmaContext>,
    qp: QueuePair<Ud>,
    cq: CompletionQueue,
    channel: CompletionChannel,
    rx_mr: IbMemory,
    tx_mr: IbMemory,
    rx_sges: Vec<ibverbs::LocalMemorySlice>,
    completions: [ibverbs::Completion; CQ_BATCH],
    rx_stride: usize,
    tx_stride: usize,
    mtu_bytes: usize,
    inline_bytes: usize,
    policy: PollPolicy,
    next_tx_seq: u64,
    sq_pending: usize,
    sq_unsignaled: usize,
}

impl UdDevice {
    fn new(ctx: Arc<PmRdmaContext>, cq_depth: u32, rx_slots: u32) -> RdmaResult<Self> {
        let channel = ctx
            .ctx
            .create_comp_channel()
            .map_err(|e| native("create UD completion channel", e))?;
        let cq = ctx
            .ctx
            .create_cq(cq_depth.max(2))
            .set_comp_channel(&channel)
            .build()
            .map_err(|e| native("create UD CQ", e))?;
        let build = |inline| {
            ctx.pd
                .create_qp::<Ud>(&cq, &cq, ctx.port_num)
                .set_gid_index(ctx.gid_idx)
                .set_max_send_wr(UD_TX_DEPTH as u32)
                .set_max_recv_wr(rx_slots.max(1))
                .set_max_send_sge(if inline == 0 { 1 } else { 2 })
                .set_max_recv_sge(1)
                .set_max_inline_data(inline)
                .build()
        };
        let (prepared, inline_bytes) = match build(INLINE_BYTES as u32) {
            Ok(qp) => (qp, INLINE_BYTES),
            Err(_) => (build(0).map_err(|e| native("create UD QP", e))?, 0),
        };
        let mtu_bytes = ctx.mtu.bytes();
        if mtu_bytes <= UD_CHUNK_HDR_LEN {
            return Err(RdmaError::NativeOp("UD MTU is too small".into()));
        }
        let rx_slots = rx_slots.max(1) as usize;
        let rx_stride = (UD_GRH_LEN + mtu_bytes).next_multiple_of(64);
        let tx_stride = mtu_bytes.next_multiple_of(64);
        let rx_mr = ctx
            .pd
            .allocate(rx_slots * rx_stride, AccessFlags::LOCAL_WRITE)
            .map_err(|e| native("allocate UD RX ring", e))?;
        let tx_mr = ctx
            .pd
            .allocate(UD_TX_DEPTH * tx_stride, AccessFlags::LOCAL_WRITE)
            .map_err(|e| native("allocate UD TX ring", e))?;
        let rx_sges: Vec<_> = (0..rx_slots)
            .map(|i| rx_mr.slice(i * rx_stride..(i + 1) * rx_stride))
            .collect();
        // If priming fails, tear down the QP before its registered buffers.
        let qp = prepared
            .activate(UD_QKEY)
            .map_err(|e| native("activate UD QP", e))?;
        for (index, group) in rx_sges.chunks(CQ_BATCH).enumerate() {
            let mut reqs = [ibverbs::RecvRequest::new(0, &[]); CQ_BATCH];
            for (i, sge) in group.iter().enumerate() {
                reqs[i] = ibverbs::RecvRequest::new(
                    RECV_FLAG | (index * CQ_BATCH + i) as u64,
                    std::slice::from_ref(sge),
                );
            }
            // Each slot belongs to this QP and stays registered until QP teardown.
            unsafe { qp.post_recv(&mut reqs[..group.len()]) }
                .map_err(|e| native("prime UD RQ", e))?;
        }
        Ok(Self {
            ctx,
            qp,
            cq,
            channel,
            rx_mr,
            tx_mr,
            rx_sges,
            completions: [ibverbs::Completion::default(); CQ_BATCH],
            rx_stride,
            tx_stride,
            mtu_bytes,
            inline_bytes,
            policy: PollPolicy::new(),
            next_tx_seq: 0,
            sq_pending: 0,
            sq_unsignaled: 0,
        })
    }
}

#[repr(align(64))]
struct UdChanState {
    peer_id: u32,
    tx: Mutex<VecDeque<Bytes>>,
    queued: AtomicBool,
    alive: AtomicBool,
    reactor: Arc<UdReactorShared>,
}

struct UdReactorShared {
    ctx: Arc<PmRdmaContext>,
    qpn: u32,
    mtu_bytes: usize,
    ready: Mutex<VecDeque<u32>>,
    has_ready: AtomicBool,
    cmds: Mutex<VecDeque<UdReactorCmd>>,
    has_cmds: AtomicBool,
    sleeping: AtomicBool,
    shutdown: AtomicBool,
    wake: Arc<WakePipe>,
}

enum UdReactorCmd {
    AddPeer {
        peer: UdPeer,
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
    peer: UdPeer,
    next_msg_id: u32,
    state: Arc<UdChanState>,
    ch: Arc<RdmaChannel>,
    reasm: UdChunkReassembler,
    local_tx: VecDeque<Bytes>,
    active_tx: Option<UdTxInProgress>,
    on_frame: FrameHandler,
    on_close: Option<CloseHandler>,
}

struct UdReactorLoopState {
    peers: HashMap<u32, UdPeerEntry>,
    local_ready: VecDeque<u32>,
}

fn close_ud_peer(st: &mut UdReactorLoopState, peer_id: u32) {
    let Some(mut entry) = st.peers.remove(&peer_id) else {
        return;
    };
    entry.state.alive.store(false, Ordering::SeqCst);
    // Cannot panic: `entry.state.tx` critical sections never panic, so the mutex is never poisoned.
    entry.state.tx.lock().unwrap().clear();
    if let Some(callback) = entry.on_close.take() {
        callback();
    }
}

fn ud_poll(device: &mut UdDevice, st: &mut UdReactorLoopState) -> RdmaResult<bool> {
    // Bound RX work per turn so a busy CQ cannot starve queued replies.
    let completed = device
        .cq
        .poll_into(&mut device.completions)
        .map_err(|e| native("poll UD CQ", e))?;
    if completed.is_empty() {
        return Ok(false);
    }
    // poll_into can return at most CQ_BATCH completions. Initialize only
    // actual receive descriptors, with no heap spill even on a full CQ.
    let mut repost = SmallVec::<[_; CQ_BATCH]>::new();
    for wc in completed {
        wc.ok().map_err(|e| native("UD work completion", e))?;
        let id = wc.wr_id();
        if id & RECV_FLAG == 0 {
            device.sq_pending = device.sq_pending.saturating_sub(id as usize);
            continue;
        }
        let slot = (id & !RECV_FLAG) as usize;
        let sge = device
            .rx_sges
            .get(slot)
            .ok_or_else(|| RdmaError::NativeOp("invalid UD receive slot".into()))?;
        repost.push(ibverbs::RecvRequest::new(id, std::slice::from_ref(sge)));
        if wc.len() < UD_GRH_LEN + UD_CHUNK_HDR_LEN || wc.len() > device.rx_stride {
            continue;
        }
        let start = slot * device.rx_stride + UD_GRH_LEN;
        let bytes = device.rx_mr.bytes();
        // Cannot panic: `slot` is in bounds and `wc.len() >= UD_GRH_LEN + UD_CHUNK_HDR_LEN` (56B) within `rx_mr`, matching 4/4/4/2/2-byte slices.
        let peer_id = u32::from_ne_bytes(bytes[start..start + 4].try_into().unwrap());
        let msg_id = u32::from_ne_bytes(bytes[start + 4..start + 8].try_into().unwrap());
        let total_len = u32::from_ne_bytes(bytes[start + 8..start + 12].try_into().unwrap());
        let chunk_idx = u16::from_ne_bytes(bytes[start + 12..start + 14].try_into().unwrap());
        let chunk_cnt = u16::from_ne_bytes(bytes[start + 14..start + 16].try_into().unwrap());
        if let Some(entry) = st.peers.get_mut(&peer_id) {
            if entry.peer.remote_qpn == wc.src_qp() {
                let payload_start = slot * device.rx_stride + UD_GRH_LEN + UD_CHUNK_HDR_LEN;
                let payload_end = slot * device.rx_stride + wc.len();
                if let Some(frame) = entry.reasm.push_chunk(
                    msg_id,
                    total_len,
                    chunk_idx,
                    chunk_cnt,
                    entry.peer.max_chunk_pay,
                    &bytes[payload_start..payload_end],
                ) {
                    (entry.on_frame)(frame, &entry.ch);
                }
            }
        }
    }
    if !repost.is_empty() {
        device.policy.observe(false, repost.len());
        // Only completed slots are reposted. Callbacks own their frames before reuse.
        unsafe { device.qp.post_recv(&mut repost) }.map_err(|e| native("repost UD RQ", e))?;
    }
    Ok(true)
}

fn ud_flush(device: &mut UdDevice, st: &mut UdReactorLoopState) -> RdmaResult<bool> {
    if st.local_ready.is_empty() || (UD_TX_DEPTH - device.sq_pending) == 0 {
        return Ok(false);
    }
    let mut batch = unsafe { device.qp.start_send() };
    let mut staged = 0usize;
    let mut remaining_ready = st.local_ready.len();
    while staged < TX_BATCH && remaining_ready > 0 && (UD_TX_DEPTH - device.sq_pending) > 0 {
        remaining_ready -= 1;
        let Some(pid) = st.local_ready.pop_front() else {
            break;
        };
        let Some(entry) = st.peers.get_mut(&pid) else {
            continue;
        };
        {
            // Cannot panic: `entry.state.tx` critical sections never panic, so the mutex is never poisoned.
            let mut shared = entry.state.tx.lock().unwrap();
            // Clear under the queue lock. The next producer either publishes a
            // ready token or observes the local requeue below.
            entry.state.queued.store(false, Ordering::SeqCst);
            if entry.local_tx.is_empty() {
                std::mem::swap(&mut *shared, &mut entry.local_tx);
            } else {
                entry.local_tx.append(&mut shared);
            }
        }

        while staged < TX_BATCH && (UD_TX_DEPTH - device.sq_pending) > 0 {
            if entry.active_tx.is_none() {
                let Some(frame) = entry.local_tx.pop_front() else {
                    break;
                };
                let msg_id = entry.next_msg_id.max(1);
                entry.next_msg_id = msg_id.wrapping_add(1);
                entry.active_tx = Some(UdTxInProgress {
                    msg_id,
                    chunk_cnt: chunk_count_for_len(frame.len(), entry.peer.max_chunk_pay),
                    frame,
                    offset: 0,
                    chunk_idx: 0,
                });
            }
            // Cannot panic: `entry.active_tx` was already `Some` or just initialized above (empty `local_tx` breaks out).
            let tx = entry.active_tx.as_mut().unwrap();
            let len = (tx.frame.len() - tx.offset).min(entry.peer.max_chunk_pay);
            device.sq_unsignaled += 1;
            let signaled =
                device.sq_unsignaled >= SIGNAL_MOD || device.sq_pending + 1 >= UD_TX_DEPTH - 8;
            let wr_id = if signaled {
                let count = device.sq_unsignaled as u64;
                device.sq_unsignaled = 0;
                count
            } else {
                0
            };
            let mut header = [0u8; UD_CHUNK_HDR_LEN];
            header[..4].copy_from_slice(&entry.peer.remote_peer_id.to_ne_bytes());
            header[4..8].copy_from_slice(&tx.msg_id.to_ne_bytes());
            header[8..12].copy_from_slice(&(tx.frame.len() as u32).to_ne_bytes());
            header[12..14].copy_from_slice(&tx.chunk_idx.to_ne_bytes());
            header[14..16].copy_from_slice(&tx.chunk_cnt.to_ne_bytes());
            let data = &tx.frame[tx.offset..tx.offset + len];
            let op = batch.to(&entry.peer.ah, entry.peer.remote_qpn, UD_QKEY);
            let op = if signaled { op.signaled() } else { op };
            let wire_len = UD_CHUNK_HDR_LEN + len;
            if wire_len <= device.inline_bytes && !data.is_empty() {
                // Provider copies both fragments into the WQE before send returns.
                let parts = [io::IoSlice::new(&header), io::IoSlice::new(data)];
                op.send(wr_id, ibverbs::Payload::InlineList(&parts));
            } else {
                let slot = device.next_tx_seq as usize % UD_TX_DEPTH;
                device.next_tx_seq = device.next_tx_seq.wrapping_add(1);
                let start = slot * device.tx_stride;
                let wire = &mut device.tx_mr.bytes_mut()[start..start + wire_len];
                wire[..UD_CHUNK_HDR_LEN].copy_from_slice(&header);
                wire[UD_CHUNK_HDR_LEN..].copy_from_slice(data);
                op.send(wr_id, &[device.tx_mr.slice(start..start + wire_len)]);
            }
            device.sq_pending += 1;
            tx.offset += len;
            tx.chunk_idx += 1;
            if tx.chunk_idx >= tx.chunk_cnt {
                entry.active_tx = None;
            }
            staged += 1;
        }

        // Either we requeue locally or a producer has already published this peer.
        if (entry.active_tx.is_some() || !entry.local_tx.is_empty())
            && !entry.state.queued.swap(true, Ordering::SeqCst)
        {
            st.local_ready.push_back(pid);
        }
    }
    if staged > 0 {
        batch.submit().map_err(|e| native("UD doorbell batch", e))?;
        device.policy.observe(true, staged);
        Ok(true)
    } else {
        drop(batch);
        Ok(false)
    }
}

fn process_ud_commands(st: &mut UdReactorLoopState, shared: &UdReactorShared) {
    if !shared.has_cmds.load(Ordering::SeqCst) {
        return;
    }
    let mut cmds = {
        // Cannot panic: `cmds` critical sections only swap/push `VecDeque` and set atomics (callbacks run unlocked).
        let mut queue = shared.cmds.lock().unwrap();
        shared.has_cmds.store(false, Ordering::SeqCst);
        std::mem::take(&mut *queue)
    };
    while let Some(cmd) = cmds.pop_front() {
        match cmd {
            UdReactorCmd::AddPeer {
                peer,
                peer_id,
                state,
                ch,
                on_frame,
                on_close,
                ack_tx,
            } => {
                st.peers.insert(
                    peer_id,
                    UdPeerEntry {
                        peer,
                        next_msg_id: 1,
                        state,
                        ch,
                        reasm: UdChunkReassembler::new(),
                        local_tx: VecDeque::with_capacity(64),
                        active_tx: None,
                        on_frame,
                        on_close: Some(on_close),
                    },
                );
                if ack_tx.send(Ok(())).is_err() {
                    close_ud_peer(st, peer_id);
                }
            }
            UdReactorCmd::ClosePeer { peer_id, state } => {
                if st
                    .peers
                    .get(&peer_id)
                    .is_some_and(|entry| Arc::ptr_eq(&entry.state, &state))
                {
                    close_ud_peer(st, peer_id);
                }
            }
        }
    }
}

fn ud_reactor_loop(mut device: UdDevice, shared: Arc<UdReactorShared>, poll_us: u64) {
    let mut st = UdReactorLoopState {
        peers: HashMap::with_capacity(128),
        local_ready: VecDeque::with_capacity(256),
    };
    let poll_window = Duration::from_micros(poll_us);
    let mut last_active = Instant::now();
    let mut idle_iters = 0u32;
    let mut last_check = Instant::now();
    let mut turns = 0u32;
    // A failed submit invalidates the outstanding WR accounting. Close the QP
    // and notify all peers instead of continuing with a partially advanced ring.
    let result = (|| -> RdmaResult<()> {
        loop {
            if shared.shutdown.load(Ordering::SeqCst) {
                break;
            }
            let mut did_work = false;
            process_ud_commands(&mut st, &shared);
            turns = turns.wrapping_add(1);
            if (turns.is_multiple_of(4096) || turns == 1)
                && last_check.elapsed() >= Duration::from_millis(50)
            {
                last_check = Instant::now();
                let closed: Vec<_> = st
                    .peers
                    .iter()
                    .filter_map(|(id, peer)| file_closed(&peer.peer.ctrl).then_some(*id))
                    .collect();
                for id in closed {
                    close_ud_peer(&mut st, id);
                }
            }
            did_work |= ud_poll(&mut device, &mut st)?;
            if shared.has_ready.load(Ordering::SeqCst) {
                // Cannot panic: `ready` critical sections never panic, so the mutex is never poisoned.
                let mut ready = shared.ready.lock().unwrap();
                shared.has_ready.store(false, Ordering::SeqCst);
                if st.local_ready.is_empty() {
                    std::mem::swap(&mut st.local_ready, &mut *ready);
                } else {
                    st.local_ready.append(&mut ready);
                }
            }
            // Limit TX bursts as well. Each batch rings one doorbell.
            for _ in 0..2 {
                if !ud_flush(&mut device, &mut st)? {
                    break;
                }
                did_work = true;
            }
            if did_work {
                idle_iters = 0;
                continue;
            }

            if idle_iters == 0 {
                last_active = Instant::now();
            }
            idle_iters = idle_iters.wrapping_add(1);
            // A short spin catches packets arriving immediately after a burst.
            let window = if last_active < device.policy.event_until {
                poll_window.min(Duration::from_micros(6))
            } else {
                poll_window
            };
            if poll_us > 0 && (!idle_iters.is_multiple_of(32) || last_active.elapsed() < window) {
                std::hint::spin_loop();
                continue;
            }

            device
                .cq
                .req_notify(false)
                .map_err(|e| native("arm UD CQ", e))?;
            // On x86-64, Release/Acquire alone permit StoreLoad reordering between
            // this sleep store and the work recheck below. Paired SeqCst stores prevent
            // a producer from missing the sleeping reactor while it misses queued work.
            shared.sleeping.store(true, Ordering::SeqCst);
            let had_work = ud_poll(&mut device, &mut st)?;
            if had_work
                || (!st.local_ready.is_empty() && device.sq_pending < UD_TX_DEPTH)
                || shared.has_ready.load(Ordering::SeqCst)
                || shared.has_cmds.load(Ordering::SeqCst)
                || shared.shutdown.load(Ordering::SeqCst)
            {
                shared.sleeping.store(false, Ordering::SeqCst);
                idle_iters = 0;
                continue;
            }
            wait_fds(&device.channel, &shared.wake, None)?;
            turns = 0;
            shared.sleeping.store(false, Ordering::SeqCst);
            idle_iters = 0;
        }
        Ok(())
    })();
    shared.shutdown.store(true, Ordering::SeqCst);
    if let Err(err) = result {
        eprintln!("[pm-rdma] UD reactor stopped: {err}");
    }
    // Cannot panic: `cmds` critical sections never panic, so the mutex is never poisoned.
    let mut cmds = shared.cmds.lock().unwrap();
    while let Some(cmd) = cmds.pop_front() {
        if let UdReactorCmd::AddPeer { ack_tx, .. } = cmd {
            let _ = ack_tx.send(Err(RdmaError::ChannelClosing));
        }
    }
    drop(cmds);
    let peer_ids: Vec<u32> = st.peers.keys().copied().collect();
    for peer_id in peer_ids {
        close_ud_peer(&mut st, peer_id);
    }
}

struct UdReactorWorker {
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
        let device = UdDevice::new(ctx, cq_depth, rx_slots)?;
        let wake = Arc::new(WakePipe::new()?);

        let shared = Arc::new(UdReactorShared {
            ctx: device.ctx.clone(),
            qpn: device.qp.qp_num(),
            mtu_bytes: device.mtu_bytes,
            ready: Mutex::new(VecDeque::with_capacity(256)),
            has_ready: AtomicBool::new(false),
            cmds: Mutex::new(VecDeque::with_capacity(32)),
            has_cmds: AtomicBool::new(false),
            sleeping: AtomicBool::new(false),
            shutdown: AtomicBool::new(false),
            wake,
        });
        let sh_thr = shared.clone();
        let join = std::thread::Builder::new()
            .name(format!("{name_prefix}-{idx}"))
            .spawn(move || ud_reactor_loop(device, sh_thr, poll_us))?;
        Ok(Self {
            shared,
            next_peer_id: AtomicU32::new(1),
            join: Mutex::new(Some(join)),
        })
    }

    fn alloc_peer_id(&self) -> u32 {
        loop {
            let id = self.next_peer_id.fetch_add(1, Ordering::Relaxed) & 0x7fff_ffff;
            if id != 0 {
                return id;
            }
        }
    }

    fn register_peer<F, C>(
        &self,
        peer_id: u32,
        peer: UdPeer,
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
            // Cannot panic: `cmds` critical sections never panic, so the mutex is never poisoned.
            let mut cmds = self.shared.cmds.lock().unwrap();
            if self.shared.shutdown.load(Ordering::SeqCst) {
                return Err(RdmaError::ChannelClosing);
            }
            cmds.push_back(UdReactorCmd::AddPeer {
                peer,
                peer_id,
                state,
                ch: ch.clone(),
                on_frame: Box::new(on_frame),
                on_close: Box::new(on_close),
                ack_tx,
            });
            self.shared.has_cmds.store(true, Ordering::SeqCst);
        }
        self.shared.wake.wake();
        ack_rx
            .recv_timeout(Duration::from_secs(3))
            .map_err(|_| RdmaError::ReactorRegisterTimeout)??;
        Ok(ch)
    }
}

impl Drop for UdReactorWorker {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        self.shared.wake.wake();
        // Cannot panic: `join` is only ever locked here in `Drop` to `take()` the handle, so it is never poisoned.
        if let Some(join) = self.join.lock().unwrap().take() {
            let _ = join.join();
        }
    }
}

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
        let mut workers = Vec::with_capacity(num_reactors.max(1));
        for idx in 0..num_reactors.max(1) {
            workers.push(Arc::new(UdReactorWorker::start(
                ctx.clone(),
                idx,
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

    fn worker(&self) -> &Arc<UdReactorWorker> {
        let idx = self.rr.fetch_add(1, Ordering::Relaxed) % self.workers.len();
        &self.workers[idx]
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
        let worker = self.worker().clone();
        tokio::task::spawn_blocking(move || -> RdmaResult<Arc<RdmaChannel>> {
            let sock_addr: SocketAddr = addr
                .to_socket_addrs()?
                .next()
                .ok_or_else(|| RdmaError::InvalidPeerAddr(addr.clone()))?;
            let mut stream = TcpStream::connect_timeout(&sock_addr, timeout)?;
            stream.set_nodelay(true)?;
            stream.set_read_timeout(Some(timeout))?;
            stream.set_write_timeout(Some(timeout))?;
            let peer_id = worker.alloc_peer_id();
            let local_hs = worker_local_handshake(&worker, peer_id)?;
            stream.write_all(&ud_hs_to_bytes(&local_hs))?;
            let mut peer_buf = [0u8; RDMA_UD_HANDSHAKE_LEN];
            stream.read_exact(&mut peer_buf)?;
            stream.write_all(&[1])?;
            let mut ack = [0u8; 1];
            stream.read_exact(&mut ack)?;
            stream.set_nonblocking(true)?;
            let ctrl = unsafe { File::from_raw_fd(stream.try_clone()?.into_raw_fd()) };
            let peer = worker_make_peer(&worker, ud_hs_from_bytes(&peer_buf)?, ctrl)?;
            worker.register_peer(peer_id, peer, on_frame, on_close)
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
        let worker = self.worker().clone();
        tokio::task::spawn_blocking(move || -> RdmaResult<Arc<RdmaChannel>> {
            let mut stream = std_stream;
            stream.set_nonblocking(false)?;
            stream.set_nodelay(true)?;
            stream.set_read_timeout(Some(Duration::from_secs(3)))?;
            stream.set_write_timeout(Some(Duration::from_secs(3)))?;
            let peer_id = worker.alloc_peer_id();
            let local_hs = worker_local_handshake(&worker, peer_id)?;
            let remote_hs = ud_hs_from_bytes(&peer_hs_bytes)?;
            stream.write_all(&ud_hs_to_bytes(&local_hs))?;
            let mut ready = [0u8; 1];
            stream.read_exact(&mut ready)?;
            stream.write_all(&[1])?;
            stream.set_nonblocking(true)?;
            let ctrl = unsafe { File::from_raw_fd(stream.try_clone()?.into_raw_fd()) };
            let peer = worker_make_peer(&worker, remote_hs, ctrl)?;
            worker.register_peer(peer_id, peer, on_frame, on_close)
        })
        .await?
    }
}

fn worker_local_handshake(worker: &UdReactorWorker, peer_id: u32) -> RdmaResult<PmRdmaUdHandshake> {
    let shared = &worker.shared;
    Ok(PmRdmaUdHandshake {
        magic: magic_bytes(RDMA_UD_HANDSHAKE_MAGIC),
        version: 1,
        mtu: mtu_raw(shared.ctx.mtu),
        qpn: shared.qpn,
        peer_id,
        gid: shared.ctx.gid.into(),
        max_payload: shared.mtu_bytes.saturating_sub(UD_CHUNK_HDR_LEN) as u32,
        reserved: 0,
    })
}

fn worker_make_peer(
    worker: &UdReactorWorker,
    remote: PmRdmaUdHandshake,
    ctrl: File,
) -> RdmaResult<UdPeer> {
    let shared = &worker.shared;
    let mut attr = AddressHandleAttribute::new(shared.ctx.port_num);
    attr.set_grh(remote.gid.into(), shared.ctx.gid_idx as u8, 64, 0);
    let ah = shared
        .ctx
        .pd
        .create_address_handle(&attr)
        .map_err(|e| native("create UD address handle", e))?;
    let peer_mtu = mtu_from_raw(remote.mtu).bytes();
    let mut max_chunk_pay = shared
        .mtu_bytes
        .min(if peer_mtu == 0 {
            shared.mtu_bytes
        } else {
            peer_mtu
        })
        .saturating_sub(UD_CHUNK_HDR_LEN);
    if remote.max_payload > 0 {
        max_chunk_pay = max_chunk_pay.min(remote.max_payload as usize);
    }
    if max_chunk_pay == 0 {
        return Err(RdmaError::NativeOp("invalid UD peer MTU".into()));
    }
    Ok(UdPeer {
        ah,
        remote_qpn: remote.qpn,
        remote_peer_id: remote.peer_id,
        max_chunk_pay,
        ctrl,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alternating_packets_end_burst_mode_but_idle_polls_do_not() {
        let mut policy = PollPolicy::new();
        policy.observe(true, 2);
        policy.observe(false, 2);
        for _ in 0..16 {
            policy.observe(true, 0);
        }
        assert!(policy.last_burst.is_some());
        for i in 0..7 {
            policy.observe(i % 2 == 0, 1);
        }
        assert!(policy.last_burst.is_some());
        policy.observe(false, 1);
        assert!(policy.last_burst.is_none());
        assert!(policy.event_until <= Instant::now());
    }

    #[test]
    fn control_probe_returns_without_data_and_detects_eof() {
        let (socket, peer) = std::os::unix::net::UnixStream::pair().unwrap();
        let file = File::from(std::os::fd::OwnedFd::from(socket));
        let (tx, rx) = std_mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send((file_closed(&file), file));
        });
        let (closed, file) = rx.recv_timeout(Duration::from_secs(1)).unwrap();
        assert!(!closed);
        drop(peer);
        assert!(file_closed(&file));
    }

    #[test]
    fn rc_stride_rotates_slot_headers_through_l1_sets() {
        let stride = rc_stride(RDMA_RAFT_SLOT_SIZE as usize);
        assert!(stride >= RDMA_RAFT_SLOT_SIZE as usize);
        let mut sets = [false; 64];
        for index in 0..64 {
            sets[(index * stride / 64) % 64] = true;
        }
        assert!(sets.into_iter().all(|seen| seen));
    }

    #[test]
    fn racing_rc_publication_is_visible_or_signals_eventfd() {
        let q = DedicatedQueue::new().unwrap();
        let barrier = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for _ in 0..4096 {
                    barrier.wait();
                    q.send(Bytes::from_static(b"work")).unwrap();
                    barrier.wait();
                }
            });
            let mut local = VecDeque::new();
            for i in 0..4096 {
                let seen = i & 1;
                barrier.wait();
                let parked = q.park(seen as u8);
                barrier.wait();
                assert_eq!(q.signal.wake.0.read().is_ok(), parked);
                q.unpark(seen as u8);
                assert_eq!(q.state(), (seen ^ 1) as u8);
                let mut active = None;
                q.take(&mut local, &mut active, 256);
                assert_eq!(active.unwrap().frame, b"work"[..]);
                assert!(local.is_empty());
            }
        });
    }

    #[test]
    fn rc_bursts_preserve_fifo_and_close_cannot_be_undone() {
        let q = DedicatedQueue::new().unwrap();
        let mut local = VecDeque::new();
        let mut active = None;
        assert!(q.park(0));
        for msg in [b"a", b"b", b"c"] {
            q.send(Bytes::from_static(msg)).unwrap();
        }
        assert_eq!(q.signal.wake.0.read().unwrap(), 1);
        q.unpark(0);
        assert_eq!(q.state(), 1);
        q.take(&mut local, &mut active, 256);
        for msg in [b"d", b"e"] {
            q.send(Bytes::from_static(msg)).unwrap();
        }
        assert!(!q.park(1));
        q.take(&mut local, &mut active, 256);
        assert_eq!(active.unwrap().frame, b"a"[..]);
        assert_eq!(local.iter().map(|f| f[0]).collect::<Vec<_>>(), b"bcde");
        assert!(q.park(0));
        q.close();
        q.unpark(0);
        assert_eq!(q.signal.wake.0.read().unwrap(), 1);
        assert_eq!(q.state(), CLOSED);
        assert!(q.send(Bytes::new()).is_err());
    }

    #[test]
    fn eventfd_coalesces_notifications() {
        let wake = WakePipe::new().unwrap();
        wake.wake();
        wake.wake();
        assert_eq!(wake.0.read().unwrap(), 2);
        assert_eq!(wake.0.read(), Err(nix::errno::Errno::EAGAIN));
    }
}

use super::*;
use std::sync::Arc;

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

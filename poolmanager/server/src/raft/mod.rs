pub mod batcher;
pub mod log_store;
pub mod network;
pub mod state_machine;

use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, File};
use std::io::{self, Cursor, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use openraft::{Config, Raft, ServerState};
use serde::{Deserialize, Serialize};
use tokio::net::TcpListener;

use log_store::{PmLogStore, WalSyncMode};
use network::{serve_raft_rpc, PmNetworkFactory, RaftConnPool};
use pm_rdma::PmRdmaContext;
use state_machine::{PmCommand, PmResponse, PmStateMachineStore, SmSharedView};

/// Node descriptor stored in Raft membership so every follower knows the leader's
/// business address (`client_addr`) for `NOT_LEADER` redirects and shard topology.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PmNode {
    pub raft_addr: String,
    pub client_addr: String,
}

impl fmt::Display for PmNode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "raft={} client={}", self.raft_addr, self.client_addr)
    }
}

openraft::declare_raft_types!(
    pub TypeConfig:
        D = PmCommand,
        R = PmResponse,
        NodeId = u64,
        Node = PmNode,
);

pub type PmRaft = Raft<TypeConfig>;

#[derive(Clone, Debug)]
pub struct RaftClusterConfig {
    pub node_id: u64,
    pub raft_listen: String,
    pub peers: BTreeMap<u64, PmNode>,
    pub num_shards: usize,
    pub heartbeat_ms: u64,
    pub election_timeout_min_ms: u64,
    pub election_timeout_max_ms: u64,
    pub snapshot_logs_since_last: u64,
    pub num_stripe_groups: u32,
    pub data_dir: Option<PathBuf>,
    pub wal_sync: WalSyncMode,
    pub wal_segment_bytes: u64,
    pub rdma_ctx: Option<Arc<PmRdmaContext>>,
    pub rdma_poll_us: u64,
    pub rdma_stripes: usize,
    pub snapshot_builders: usize,
}

pub struct RaftShardHandle {
    pub shard_id: usize,
    pub raft: PmRaft,
    pub shared: Arc<SmSharedView>,
}

pub struct StartedMultiRaft {
    pub shards: Vec<RaftShardHandle>,
    /// Keep the dedicated Multi-Raft Tokio runtime alive for the lifetime of the server.
    pub raft_rt: tokio::runtime::Runtime,
}

// Bincode field order and command discriminants are part of this on-disk format.
const STORAGE_FORMAT: &[u8] = b"pm-raft-owner-v1\n";

fn ensure_storage_format(dir: &Path) -> io::Result<()> {
    fs::create_dir_all(dir)?;
    let marker = dir.join("pm-storage-format");
    match fs::read(&marker) {
        Ok(version) if version == STORAGE_FORMAT => return Ok(()),
        Ok(_) => {}
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            if fs::read_dir(dir)?.next().is_none() {
                let mut file = File::create_new(marker)?;
                file.write_all(STORAGE_FORMAT)?;
                file.sync_all()?;
                return File::open(dir)?.sync_all();
            }
        }
        Err(err) => return Err(err),
    }
    Err(io::Error::new(
        io::ErrorKind::InvalidData,
        format!(
            "unsupported PM storage format in {}; use a new empty directory",
            dir.display()
        ),
    ))
}

/// Start `num_shards` independent OpenRaft instances multiplexed over a single Raft RPC port,
/// running on a dedicated Multi-Raft Tokio runtime isolated from business-path workers.
/// Initial leadership is balanced evenly across peers (`shard_id % peers.len()`).
pub fn start_multi_raft(cfg: RaftClusterConfig) -> Result<StartedMultiRaft> {
    if let Some(dir) = &cfg.data_dir {
        ensure_storage_format(dir).context("failed to check PM storage format")?;
    }
    let num_shards = cfg.num_shards.max(1);
    let mut builder = tokio::runtime::Builder::new_multi_thread();
    let max_workers = if cfg.rdma_ctx.is_some() {
        // CQ threads submit work from outside this runtime. Check the global
        // queue regularly even while local replication tasks keep it busy.
        builder.global_queue_interval(7);
        6
    } else {
        8
    };
    let raft_workers = (num_shards / 2).clamp(2, max_workers);
    let raft_rt = builder
        .worker_threads(raft_workers)
        .thread_name("pm-raft-rt")
        .enable_all()
        .build()
        .context("failed to build dedicated raft runtime")?;

    let shards: Vec<RaftShardHandle> = raft_rt.block_on(async move {
        let mut or_cfg = Config {
            cluster_name: "kvcache-pm".to_string(),
            heartbeat_interval: cfg.heartbeat_ms,
            election_timeout_min: cfg.election_timeout_min_ms,
            election_timeout_max: cfg.election_timeout_max_ms,
            snapshot_policy: openraft::SnapshotPolicy::LogsSinceLast(cfg.snapshot_logs_since_last),
            max_in_snapshot_log_to_keep: 256,
            max_payload_entries: 1024,
            ..Default::default()
        };
        or_cfg = or_cfg.validate().context("invalid openraft config")?;
        let or_cfg = Arc::new(or_cfg);

        let rdma_ctx = cfg.rdma_ctx;
        let transport_desc = match &rdma_ctx {
            Some(ctx) => format!(
                "rdma({} poll_us={} stripes={})",
                ctx.info, cfg.rdma_poll_us, cfg.rdma_stripes
            ),
            None => "tcp".to_string(),
        };

        let conn_pool = RaftConnPool::new(rdma_ctx.clone(), cfg.rdma_stripes);
        let total_groups = (cfg.num_stripe_groups as usize).max(num_shards);
        let mut handles = Vec::with_capacity(num_shards);
        let mut raw_rafts = Vec::with_capacity(num_shards);

        // All shards on this node compete for the same CPU and memory bandwidth.
        let encoders = match cfg.snapshot_builders {
            0 => num_shards,
            n => n.min(num_shards),
        };
        let snapshot_slots = Arc::new(tokio::sync::Semaphore::new(encoders));

        for s in 0..num_shards {
            let local_groups = ((total_groups + num_shards - 1 - s) / num_shards).max(1) as u32;
            let shard_dir = cfg.data_dir.as_ref().map(|base| {
                if num_shards == 1 {
                    base.clone()
                } else {
                    base.join(format!("shard-{s:03}"))
                }
            });

            let shared = Arc::new(SmSharedView::new_for_shard(s, num_shards, local_groups));
            let log_store = PmLogStore::open(shard_dir.clone(), cfg.wal_sync, cfg.wal_segment_bytes)
                .with_context(|| format!("failed to open Raft log store for shard {s}"))?;
            let sm_store =
                PmStateMachineStore::open(shared.clone(), shard_dir, snapshot_slots.clone())
                    .with_context(|| format!("failed to open Raft SM store for shard {s}"))?;
            let network = PmNetworkFactory::new(s as u32, conn_pool.clone());

            let raft = Raft::new(cfg.node_id, or_cfg.clone(), network, log_store, sm_store)
                .await
                .with_context(|| format!("failed to create openraft shard {s}"))?;

            raw_rafts.push(raft.clone());
            handles.push(RaftShardHandle {
                shard_id: s,
                raft,
                shared,
            });
        }

        let listener = TcpListener::bind(&cfg.raft_listen)
            .await
            .with_context(|| format!("failed to bind raft_listen {}", cfg.raft_listen))?;
        println!(
            "[pm_raft] node={} listening on {} | transport={} shards={} raft_workers={} hb={}ms election={}..{}ms peers={} wal={}",
            cfg.node_id,
            cfg.raft_listen,
            transport_desc,
            num_shards,
            raft_workers,
            cfg.heartbeat_ms,
            cfg.election_timeout_min_ms,
            cfg.election_timeout_max_ms,
            cfg.peers.len(),
            cfg.data_dir
                .as_ref()
                .map(|p| format!("{}({:?})", p.display(), cfg.wal_sync))
                .unwrap_or_else(|| "memory".to_string()),
        );

        let raw_rafts_arc = Arc::new(raw_rafts);
        let rdma_srv_ctx = rdma_ctx.clone();
        tokio::spawn(async move {
            if let Err(e) = serve_raft_rpc(listener, raw_rafts_arc, rdma_srv_ctx).await {
                eprintln!("[pm_raft] raft rpc server exited: {e}");
            }
        });

        // Preferred-leader smart bootstrap:
        // Balance initial leaders evenly across peers (`sorted_ids[s % N]`).
        // With P2 WAL, restarted nodes already have `is_initialized() == true` and skip init.
        let sorted_ids: Vec<u64> = cfg.peers.keys().copied().collect();
        let wait_ms = if sorted_ids.len() <= 1 {
            0
        } else {
            (cfg.heartbeat_ms * 3).clamp(100, 400)
        };

        for h in &handles {
            let s = h.shard_id;
            let pref_id = sorted_ids
                .get(s % sorted_ids.len().max(1))
                .copied()
                .unwrap_or(cfg.node_id);
            if cfg.node_id == pref_id {
                let raft_init = h.raft.clone();
                let peers = cfg.peers.clone();
                let nid = cfg.node_id;
                let multi = num_shards > 1;
                tokio::spawn(async move {
                    if raft_init.is_initialized().await.unwrap_or(false) {
                        return;
                    }
                    if wait_ms > 0 {
                        // Slight stagger across shards to avoid simultaneous burst.
                        let stagger = ((s as u64) % 8) * 8;
                        let deadline = tokio::time::Instant::now()
                            + Duration::from_millis(wait_ms + stagger);
                        while tokio::time::Instant::now() < deadline {
                            if raft_init.is_initialized().await.unwrap_or(false) {
                                return;
                            }
                            tokio::time::sleep(Duration::from_millis(20)).await;
                        }
                    }
                    if !raft_init.is_initialized().await.unwrap_or(false) {
                        match raft_init.initialize(peers).await {
                            Ok(_) => {
                                if !multi || s == 0 {
                                    println!(
                                        "[pm_raft] node={} initialized shard={} (preferred leader)",
                                        nid, s
                                    );
                                }
                                // Trigger immediate election on preferred leader so all shards
                                // start balanced evenly across the cluster nodes.
                                tokio::time::sleep(Duration::from_millis(30)).await;
                                let _ = raft_init.trigger().elect().await;
                            }
                            Err(e) => {
                                eprintln!(
                                    "[pm_raft] node={} shard={} initialize note: {e}",
                                    nid, s
                                );
                            }
                        }
                    }
                });
            }
        }

        Ok::<_, anyhow::Error>(handles)
    })?;

    Ok(StartedMultiRaft {
        shards,
        raft_rt,
    })
}

/// Resolve the current leader's business `client_addr` from OpenRaft metrics.
pub fn current_leader_client_addr(raft: &PmRaft) -> Option<String> {
    let m = raft.metrics().borrow().clone();
    let lid = m.current_leader?;
    m.membership_config
        .membership()
        .get_node(&lid)
        .map(|n| n.client_addr.clone())
}

pub fn current_leader_term_if_self(raft: &PmRaft, my_id: u64) -> Option<u64> {
    let m = raft.metrics().borrow().clone();
    if m.state == ServerState::Leader && m.current_leader == Some(my_id) {
        Some(m.current_term)
    } else {
        None
    }
}

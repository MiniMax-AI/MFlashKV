# Pool Manager (PM) Architecture, Final Performance, and High-Availability Validation Report

This report preserves historical all-TCP versus all-RDMA and high-availability measurements from two three-node clusters: **400GbE ConnectX-7 H200** and **25GbE ConnectX-5 Xeon 6348**. The server-wide `--mode` flag and Fast allocation figures apply to the version measured here. Current `BatchAllocExtents` is always Strong; see the [verification guide](agent-verification-guide.md) for comparing Fast and Strong heartbeats.

---

## 0. Executive Summary

Pool Manager combines Multi-Raft, native RDMA, batched commits, and a low-overhead hot path to deliver high throughput, low latency, and automatic failure recovery for three-replica resource management.

- **Performance**: measurements from both three-node clusters show that all-RDMA significantly improves throughput and reduces latency compared with all-TCP, with Extents/s improving by up to **6×**.
- **Scalability**: clients use RDMA UD, so the number of hardware QPs does not grow with the number of client connections.
- **Reliability**: HA-1 through HA-8 all passed, covering node failures, network partitions, majority recovery, and full-cluster restart, with **zero duplicate allocations**.

See the following sections for detailed data and test environments.

---

## 1. Core Design

### 1.1 Multi-Raft Control Plane

Resource-management requests are distributed across independent Raft shards by `session_id`, with three replicas per shard. Leaders for different shards are distributed across the three nodes, and clients connect directly to the target Leader. Multi-Session batch requests can be split across shards and processed in parallel.

### 1.2 Native RDMA Transport

- **Standard RDMA UD for clients**: a fixed number of hardware QPs supports a large number of client connections, with packet-loss retransmission and coexistence with TCP clients.
- **RDMA RC for internal Raft traffic**: reliable, ordered connections for inter-node log replication and snapshot transfer.
- **Built on standard `libibverbs`**: no vendor-specific interfaces are required, and clients can connect directly through `rdma://` addresses.

### 1.3 Range Reservation and Batched Commits

A Leader first reserves contiguous resource ranges through Raft and then allocates Extents locally, avoiding a separate consensus round for every Extent. Resource ownership is written to Raft in batches using one of two modes:

- **Strong / Quorum Commit**: respond after the ownership record has been committed by a quorum; use `--mode strong`, with `--mode a` retained as a compatibility alias.
- **Fast / Async Commit**: respond immediately after local allocation and commit ownership asynchronously; use `--mode fast`, with `--mode b` retained as a compatibility alias.

Each shard can persist its log to an NVMe WAL and use snapshots to accelerate restarts and replica recovery. The performance tables below use **Strong + In-Memory**, **Strong + NVMe WAL**, **Strong + XFS WAL**, and **Fast** to distinguish the test scenarios.

### 1.4 Low-Overhead Request Hot Path

High-frequency requests such as allocation and Ping are handled directly on I/O threads. Fast mode returns results immediately, while Strong mode sends responses through callbacks after batched commits complete, avoiding the creation of an asynchronous task for every request.

Batched network sends and compact resource and deduplication data structures further reduce memory copies, task scheduling, and CPU overhead.

jemalloc and pprof are integrated to provide online memory statistics and allocation profiling for analyzing memory overhead on the hot path.

---

## 2. Hardware and Network Configuration of the Two Three-Node Test Clusters

| Dimension | Cluster A: 3 × H200 (400GbE ConnectX-7) | Cluster B: 3 × Xeon 6348 (25GbE ConnectX-5) |
|---|---|---|
| **Node count** | 3 physical machines (data plane `100.81.64.239 / .65.68 / .66.20`) | 3 physical machines (data plane `10.111.39.14 / .15 / .16`) |
| **CPU model and core count** | 2 × Intel Xeon Platinum 8558 @ 2.10 GHz (2 sockets × 48 physical cores = **192 logical cores per node**) | 2 × Intel Xeon Gold 6348 @ 2.60 GHz (2 sockets × 28 physical cores = **112 logical cores per node**) |
| **NUMA topology and CPU pinning** | 2 NUMA nodes (Node 0: `0-47,96-143`; Node 1: `48-95,144-191`); Server pinned to `0-47,96-119` (same NUMA node as the NIC, NUMA 0), Client pinned to `48-95,144-191` (NUMA 1) | 2 NUMA nodes (Node 0: `0-27,56-83`; Node 1: `28-55,84-111`); Server pinned to `0-31`, Client pinned to `32-111` |
| **Memory and OS/kernel** | 2.0 TiB RAM; Ubuntu 24.04.4 LTS, Linux `6.8.0-124-generic` | 251 GiB RAM; Rocky Linux 8.6, Linux `4.18.0-425.3.1.el8` |
| **NIC and link speed** | NVIDIA ConnectX-7 **400GbE** RoCEv2 (`eth10` / `mlx5_10`, NUMA 0, FW `28.47.2682`, `active_mtu=4096`, GID idx `3`, `tclass=98`) | Mellanox ConnectX-5 **25GbE** RoCEv2 (`bond1` / `mlx5_bond_0`, NUMA 0, FW `16.35.4030`, `active_mtu=1024`, GID idx `3`) |
| **Baseline network latency** | `ib_send_lat 64B` half-RTT: **2.31 µs** within the same rack / **3.74 µs** across racks; TCP ICMP RTT on the same interface: **45–95 µs** | `ib_send_lat 64B` half-RTT: **2.16 µs**; TCP ICMP RTT on the same interface: **~39 µs** |
| **Local storage (Persistent WAL)** | Local NVMe (`/dev/nvme0n1p1`, real `fdatasync`) | Local XFS storage (`/tmp`, real `fdatasync`) |
| **Key server parameters** | `--raft-shards 16 --stripe-groups 16 --rdma-reactors 8 --rdma-poll-us 50 --workers 32 --batch-size 4096 --batch-inflight 2 --reserve-chunk 2097152` | `--raft-shards 16 --stripe-groups 16 --rdma-reactors 6 --rdma-poll-us 50 --workers 20 --batch-size 4096 --batch-inflight 2 --reserve-chunk 2097152` (`--workers 24` for TCP) |

---

## 3. Final End-to-End Performance Comparison (All-TCP vs. All-RDMA Standard `IBV_QPT_UD`)

Both environments were tested using builds of the same final optimized code. All all-RDMA test cases reported **0 Errors**.

### 3.1 Cluster A: 3 × H200 (192-Core Xeon 8558 + 400GbE ConnectX-7 `mtu=4096` + NVMe)

> **Measured O(1) hardware-QP scalability**: with `--client-transport rdma --rdma-reactors 8`, as the workload increased from 0 to **72 concurrent clients (216 logical connections)** and then all clients exited, each of the three PM servers maintained exactly **`8` client hardware QPs (`ud_qps=8`)**, `VmPin` remained at **`241,188 kB` (0 KB increase)**, and `fds` returned to the baseline of `66` (zero leaks).

| Mode | Test Scenario | **All-RDMA (standard `IBV_QPT_UD`, only 8 QPs per node)** | All-TCP (same `eth10` interface, `c=2`) | RDMA vs. TCP |
|---|---|---|---|---|
| **Fast** | Single-thread latency (`1×1` sync) | **54.68 K QPS, P50 `18.1 µs` (Min `12.7`) / P99 `21.3 µs`** | 12.70 K QPS, P50 `78.6 µs` / P99 `91.7 µs` | **QPS 4.31×, latency -77%** |
| **Fast** | `1×1` peak (36 processes, `i=128`) | **`16.963 M QPS` (P50 `234–279 µs`, P99 `367–507 µs`, 0 Err)** | 5.028 M QPS (P50 `739–863 µs`) | **QPS 3.37×, P50 3.1× lower** |
| **Fast** | `1×64` peak (36 processes, `i=64`) | **`7.125 M QPS` / `456.03 M Ext/s` (P50 `291–375 µs`, 0 Err)** | 1.183 M QPS / 75.73 M Ext/s | **Extents/s 6.02× (456 million/s)** |
| **Strong + In-Memory** | Single-thread latency (`1×1` sync, in-memory) | **7.23 K QPS, P50 `133.4 µs` / P99 `243.3 µs`** | 5.09 K QPS, P50 `193.4 µs` / P99 `285.6 µs` | **QPS +42%, P50 -31%** |
| **Strong + In-Memory** | **Low-latency sweet spot (16 processes, `i=8, 1×16`)** | **`582.2 K QPS` / `9.28 M Ext/s` (P50 `214–215 µs`)** | 281.5 K QPS / 4.51 M Ext/s (P50 `436–461 µs`) | **Throughput 2.07×, P50 -52%** |
| **Strong + In-Memory** | `1×1` peak (36 processes, `i=128`) | **`8.723 M QPS` (P50 `494–520 µs`, P99 `843–877 µs`, 0 Err)** | 2.238 M QPS (P50 `1.94–2.01 ms`, P99 `3.92–4.08 ms`) | **QPS 3.90×, P99 -78%** |
| **Strong + In-Memory** | `1×64` peak (36 processes, `i=64`) | **`5.624 M QPS` / `359.93 M Ext/s` (P50 `373–422 µs`, P99 `597–653 µs`, 0 Err)** | 1.389 M QPS / 88.86 M Ext/s (P50 `1.55–1.65 ms`) | **Extents/s 4.05×, P50 -75%** |
| **Strong + NVMe WAL** | **Real NVMe WAL `1×1` (36 processes, `i=128`)** | **`3.323 M QPS` (P50 `1.31–1.35 ms`, P99 `2.08–2.12 ms`, 0 Err)** | 1.615 M QPS (P50 `2.74–2.80 ms`) | **QPS 2.06×, P50 -52%** |
| **Strong + NVMe WAL** | **Real NVMe WAL `1×64` (36 processes, `i=64`)** | **`1.662 M QPS` / `106.38 M Ext/s` (P50 `1.38–1.40 ms`, P99 `1.83–1.87 ms`, 0 Err)** | 1.081 M QPS / 69.14 M Ext/s (P50 `2.10–2.12 ms`) | **Extents/s 1.54×, P50 -34%** |

### 3.2 Cluster B: 3 × Xeon 6348 (112 Cores + 25GbE ConnectX-5 `mtu=1024` + XFS)

> **Measured O(1) hardware-QP scalability**: with `--client-transport rdma --rdma-reactors 6`, as the workload increased from 0 to **60 concurrent clients (180 logical connections)** and then all clients exited, each of the three PM servers maintained exactly **`6` client hardware QPs (`ud_qps=6`)**, `VmPin` remained at **`105,380 kB` (0 KB increase)**, and `fds` returned to the baseline of `60` (zero leaks).

| Mode | Test Scenario | **All-RDMA (standard `IBV_QPT_UD`, only 6 QPs per node)** | All-TCP (same `bond1` interface, `c=2`) | RDMA vs. TCP |
|---|---|---|---|---|
| **Fast** | Single-thread latency (`1×1` sync) | **96.35 K QPS, P50 `10.3 µs` (Min `9.5`) / P99 `12.8 µs`** | 24.9 K QPS, P50 `39.2 µs` / P99 `50.3 µs` | **QPS 3.87×, latency -74%** |
| **Fast** | `1×1` peak (24 processes, `i=128`) | **`10.564 M QPS` (P50 `260–442 µs`, P99 `394–764 µs`, 0 Err)** | 2.937 M QPS (P50 `846–1,329 µs`) | **QPS 3.60×, P50 3.1× lower** |
| **Fast** | `1×64` peak (24 processes, `i=64`) | **`3.727 M QPS` / `238.51 M Ext/s` (3-chunk, 1024B MTU, 0 Err)** | 2.010 M QPS / 128.63 M Ext/s | **Extents/s 1.85× (line rate)** |
| **Strong + In-Memory** | Single-thread latency (`1×1` sync, in-memory) | **13.77 K QPS, P50 `70.7 µs` (Min `54.3`) / P99 `85.1 µs`** | 8.65 K QPS, P50 `117.4 µs` / P99 `133.9 µs` | **QPS +59%, P50 -40%** |
| **Strong + In-Memory** | **Low-latency sweet spot (16 processes, `i=8, 1×16`)** | **`722.9 K QPS` / `11.56 M Ext/s` (P50 `172–173 µs`, P99 `227–231 µs`)** | 375.6 K QPS / 6.01 M Ext/s (P50 `321–339 µs`) | **Throughput 1.92×, P50 -48%** |
| **Strong + In-Memory** | `1×1` peak (24 processes, `i=128`) | **`5.611 M QPS` (P50 `496–559 µs`, P99 `907–996 µs`, 0 Err)** | 2.413 M QPS (P50 `1.08–1.49 ms`, P99 `2.58–3.67 ms`) | **QPS 2.33×, P99 -69%** |
| **Strong + In-Memory** | `1×64` peak (24 processes, `i=64`) | **`3.271 M QPS` / `209.37 M Ext/s` (3-chunk, P50 `430–493 µs`, 0 Err)** | 1.581 M QPS / 101.19 M Ext/s (P50 `0.82–1.11 ms`) | **Extents/s 2.07×, P50 -52%** |
| **Strong + XFS WAL** | **Real XFS WAL `1×1` (24 processes, `i=128`)** | **`1.248 M QPS` (P50 `2.34–2.66 ms`, P99 `3.11–3.27 ms`, 0 Err)** | 1.192 M QPS (P50 `2.40–2.45 ms`, P99 `5.67–5.84 ms`) | **QPS +5%, P99 -45%** |
| **Strong + XFS WAL** | **Real XFS WAL `1×64` (24 processes, `i=64`)** | **`0.709 M QPS` / `45.38 M Ext/s` (P50 `2.20–2.22 ms`, P99 `2.72–2.80 ms`, 0 Err)** | 0.720 M QPS / 46.06 M Ext/s (P99 `4.16–4.24 ms`) | XFS `fdatasync` limited throughput; RDMA P99 -34% |

> Note: in Cluster A's Fast all-TCP full-load tests with 36 processes, kernel TCP-stack soft interrupts and port-queue congestion caused a small number of timeout retries (`1×1`: 288 / 20.11 million; `1×64`: 1,728 / 4.73 million). All-RDMA maintained **0 Errors** while delivering 3.4×–6.0× higher throughput.

---

## 4. Comprehensive Fault and High-Availability Validation Matrix

All tests were repeated on the three nodes `.14/.15/.16` using the final streamlined binary (client O(1) `IBV_QPT_UD` + Raft Dedicated RC + `twox_hash` XXH3-64 WAL + `jemalloc`), with 16 shards and Persistent `fdatasync` WAL (`--heartbeat-ms 50 --election-timeout-ms 150-300 --lease-scan-ms 500`):

| ID | Transport | Fault-Injection Scenario | Key Measurements | Business Errors | Duplicate Allocations | Result |
|---|---|---|---|---|---|---|
| **HA-1** | All-TCP | **6 rounds of rolling single-node `kill -9` + XXH3 WAL-based rejoin** (3 nodes × 2 rounds) | `1,203,892 OK`, `switches=17 / retries=5,983`, `max_ok_gap=8.42 ms`; all 3 nodes converged to `s0_term=15, sessions=64` | **0** | **0** (2,407,784 ext / 16 groups) | **PASS** |
| **HA-2** | All-TCP | **Network partition and split-brain prevention** (`iptables DROP` blocking one node's business and Raft ports) | Isolated-minority probe: **`0 OK / 5 Errors`**; the majority took over `6+10=16/16` shards; client `698,342 OK`, blackhole failover `Max=803.6 ms`, `max_ok_gap=7.24 ms`; after healing, nodes converged to `s0_term=6, sessions=64` | **0** | **0** (1,396,684 ext / 16 groups) | **PASS** |
| **HA-3** | All-TCP | **Loss of the 2/3 majority (simultaneous `kill -9` on 2 nodes) and recovery** | The isolated node strictly rejected writes (**`0 OK / 5 Errors`**); after recovery to 2/3 nodes, leaders were automatically elected for `1+15=16/16` shards; Phase 1 `136,469 OK` + Phase 2 `131,792 OK`; after all 3/3 nodes recovered, they converged to `s0_term=4, sessions=64` | **0** | **0** (536,522 ext / 16 groups) | **PASS** |
| **HA-4** | All-TCP | **Simultaneous power-off and cold restart of all 3 nodes** (XXH3 WAL + Snapshot) | Verified that all 3 nodes persisted 16 copies each of `snapshot.bin`, `vote.bin`, and `wal-*.log`; the full cluster recovered after cold restart and re-armed `6/5/5=16/16` shards; Phase 1 + Phase 2 produced `273,424 OK`; nodes converged to `s0_term=3, sessions=64` | **0** | **0** (546,848 ext / 16 groups) | **PASS** |
| **HA-5** | All-TCP | **State consistency across leader failover** (deduplication / release / attach / automatic TTL expiry) | After precisely terminating the `shard=2` Leader (node 3) with `kill -9`, the new Leader verified: ① the original `req_id=0xCAFE0001` returned exactly the same 4 Extents; ② `release=4`; ③ `attach=2` + `release=2`; ④ `ttl=2s` was automatically reclaimed after the grace period (`released=0`) | **0** | — | **PASS** |
| **HA-6** | Raft RDMA | **Rolling `kill -9` on 3 nodes + WAL wipe to force multi-chunk RDMA `InstallSnapshot`** | `356,996 OK`, **`max_ok_gap = 20.39 ms`**; the wiped node successfully installed all **`16/16` `snapshot.bin` snapshots** via RDMA; all 3 nodes converged to `s0_term=6, sessions=64` | **0** | **0** (713,992 ext / 16 groups) | **PASS** |
| **HA-7** | All-RDMA (O(1) UD) | **TCP/RDMA coexistence on the same port `:19527` + smoke tests + Server Push** | All 7 `rdma://` smoke tests passed (including 4 Push callbacks); concurrent TCP (`67,049 OK / Push=16`) and RDMA (`67,154 OK / Push=15`) clients on the same port both reported 0 Errors | **0** | — | **PASS** |
| **HA-8** | All-RDMA (O(1) UD, Reactor=6) | **Rolling `kill -9` on 3 nodes with the O(1) UD Reactor pool + XXH3 WAL + Push** | `859,298 OK`, `Push Received: 229`, `switches=9 / retries=2,305`, **`max_ok_gap = 7.47 ms`**; before and after failures, `ud_qps=6→6`, `VmPin=105,380→105,380 kB`, and `fds=75→75` showed zero leaks; all 3 nodes converged to `s0_term=6, sessions=64` | **0** | **0** (1,718,596 ext / 16 groups) | **PASS** |

---

## 5. Historical Deployment Parameters and Tuning Notes

These configurations document the measurements above, not commands for the current branch. For current options, see the three-node startup template in the [verification guide](agent-verification-guide.md).

### 5.1 Configurations Used in the Report

| Deployment Scenario | Key `pm_server` Server Parameters | Client Connection String and Configuration |
|---|---|---|
| **1. General-purpose strong consistency (heterogeneous TCP network + disk-backed WAL)** | `--raft-shards 16 --stripe-groups 16 --mode strong --raft-transport tcp --client-transport tcp --data-dir /var/lib/pm_wal --wal-sync data --wal-segment-mb 64 --snapshot-logs 20000 --heartbeat-ms 50 --election-timeout-ms 150-300 --lease-scan-ms 1000 --reserve-chunk 2097152 --batch-size 4096 --batch-inflight 2 --batch-wait-us 0 --workers 24 --pprof-listen 127.0.0.1:19529` | `ip1:19527,ip2:19527,ip3:19527` (`num_conns=2` recommended for high concurrency; RPC timeout `>= 2000 ms`) |
| **2. 25GbE RoCEv2 strong consistency (large-scale O(1)-QP RDMA + same-port TCP coexistence + WAL)** | `--raft-shards 16 --stripe-groups 16 --mode strong --raft-transport rdma --client-transport rdma --rdma-dev <hca> --rdma-gid-idx <gid> --rdma-reactors 6 --rdma-poll-us 50 --data-dir /var/lib/pm_wal --wal-sync data --wal-segment-mb 64 --snapshot-logs 20000 --heartbeat-ms 50 --election-timeout-ms 150-300 --lease-scan-ms 1000 --reserve-chunk 2097152 --batch-size 4096 --batch-inflight 2 --batch-wait-us 0 --workers 20 --pprof-listen 127.0.0.1:19529` | Recommended RDMA (O(1) `IBV_QPT_UD`) client: `rdma://ip1:19527,ip2:19527,ip3:19527?dev=<hca>&gid=<gid>&poll_us=50` (`num_conns=1`); heterogeneous clients connect directly to `ip1:19527,...` |
| **3. 400GbE ConnectX-7 / H200 high-performance strong consistency (all-RDMA + NVMe WAL)** | Same as Scenario 2, with more concurrency resources: `--rdma-reactors 8 --workers 32`; mount the WAL directory on a dedicated local NVMe device (`--data-dir /mnt/nvme/pm_wal --wal-sync data`) | `rdma://ip1:19527,ip2:19527,ip3:19527?dev=<hca>&gid=<gid>&poll_us=50` (`num_conns=1`, RPC timeout `>= 2000 ms`) |
| **4. Maximum low latency / Fast (all-RDMA, throughput first)** | Switch to `--mode fast` based on Scenario 2 or 3 (in-memory mode can omit `--data-dir`, or retain `--data-dir` for background asynchronous WAL persistence); all other parameters remain unchanged | `rdma://ip1:19527,ip2:19527,ip3:19527?dev=<hca>&gid=<gid>&poll_us=50` (`num_conns=1`) |

### 5.2 Key Operations and Tuning Guidelines
- **NUMA and CPU pinning (critical)**: use `taskset` / `numactl` to pin the `pm_server` process to **physical cores on the same NUMA node as the RDMA NIC** (for example, on the H200 nodes, `mlx5_10` is on NUMA 0 and the Server is pinned to `0-47,96-119`) to avoid cross-socket PCIe / UPI traffic.
- **Sharding and reservation parameters**: `--raft-shards 16` was the measured sweet spot for throughput and overhead; `--reserve-chunk 2097152` reduces slow-path reservations on the hot path to once per 2 million stripes; `--batch-size 4096 --batch-inflight 2 --batch-wait-us 0` balances dynamic batching under high concurrency with zero additional waiting under light load.
- **Failover and client timeouts**: `--heartbeat-ms 50 --election-timeout-ms 150-300` can complete a new Leader election within 200–350 ms. The client has a default 800 ms cap on each attempt during a silent network blackhole; set the business-side `timeout_ms >= 2000` to achieve **zero business errors** during any single-node failure or network blackhole.
- **Memory allocation and online heap profiling**: `pm_server` integrates `tikv-jemallocator` (512 KiB sampling interval, `lg_prof_sample:19`) and `jemalloc_pprof` by default. In production, listen only on the loopback address with `--pprof-listen 127.0.0.1:19529`. To investigate memory, run `curl http://127.0.0.1:19529/debug/pprof/heap > heap.pb.gz` and analyze the result with `pprof`.

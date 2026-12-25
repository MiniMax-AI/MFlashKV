# Pool Manager（PM）技术方案、最终性能与高可用验证报告

本文档保留两套三节点物理集群（**400GbE ConnectX-7 H200** 与 **25GbE ConnectX-5 Xeon 6348**）上的历史性能与高可用数据。文中的全局 `--mode` 和 Fast 分配结果只适用于当时的版本。当前 `BatchAllocExtents` 固定使用 Strong；Fast/Strong 在心跳业务上对比，运行命令见[验证手册](agent-verification-guide.md)。

---

## 0. 结论概览

Pool Manager 通过 Multi-Raft、原生 RDMA、批量提交和低开销热路径，为三副本资源管理提供高吞吐、低延迟与故障自动恢复能力。

- **性能**：两套三节点集群的实测表明，全 RDMA 相比全 TCP 显著提升吞吐并降低延迟，Extents/s 最高提升 **6 倍**。
- **扩展性**：客户端采用 RDMA UD，硬件 QP 数量不随客户端连接数增长。
- **可靠性**：HA-1～HA-8 全部通过，覆盖节点故障、网络分区、多数派恢复和全集群重启，重复分配为 **0**。

详细数据和测试环境见后续章节。

---

## 1. 核心设计

### 1.1 Multi-Raft 控制面

按 `session_id` 将资源管理请求分配到多个独立 Raft 分片，每个分片采用三副本。不同分片的 Leader 分布在三台节点上，客户端直接连接目标 Leader；多 Session 批量请求可以拆分到多个分片并行处理。

### 1.2 原生 RDMA 传输

- **客户端使用标准 RDMA UD**：以固定数量的硬件 QP 承载大量客户端连接，支持丢包重传，并与 TCP 客户端共存。
- **Raft 内部使用 RDMA RC**：为节点间日志复制和快照传输提供可靠、有序的连接。
- **基于标准 `libibverbs`**：不依赖厂商专有接口，客户端可通过 `rdma://` 地址直接接入。

### 1.3 区间预留与批量提交

Leader 先通过 Raft 预留连续资源区间，再在本地完成 Extent 分配，避免每个 Extent 都执行一次共识。资源归属通过批量提交写入 Raft，并提供两种模式：

- **Strong / Quorum Commit（强一致）**：归属记录获得多数派提交后再响应，使用 `--mode strong`，兼容别名 `--mode a`。
- **Fast / Async Commit（快速）**：本地分配后立即响应，归属异步提交，使用 `--mode fast`，兼容别名 `--mode b`。

各分片可将日志持久化到 NVMe WAL，并通过快照加速重启和副本恢复。后续性能表格使用 **Strong + In-Memory**、**Strong + NVMe WAL**、**Strong + XFS WAL** 和 **Fast** 区分测试场景。

### 1.4 低开销请求热路径

分配和 Ping 等高频请求直接在 I/O 线程中处理。Fast 模式就地返回结果，Strong 模式在批量提交完成后通过回调发送响应，避免为每个请求创建异步任务。

批量网络发送、紧凑的资源与去重数据结构进一步减少内存拷贝、任务调度和 CPU 开销。

集成 jemalloc 与 pprof，支持在线内存统计与分配剖析，用于分析热路径中的内存开销。

---

## 2. 两套三节点测试环境硬件与网络配置

| 维度 | 集群 A：3 × H200（400GbE ConnectX-7） | 集群 B：3 × Xeon 6348（25GbE ConnectX-5） |
|---|---|---|
| **节点规模** | 3 台物理机（数据面 `100.81.64.239 / .65.68 / .66.20`） | 3 台物理机（数据面 `10.111.39.14 / .15 / .16`） |
| **CPU 型号与核数** | 2 × Intel Xeon Platinum 8558 @ 2.10 GHz（2 Socket × 48 物理核 = **192 逻辑核/机**） | 2 × Intel Xeon Gold 6348 @ 2.60 GHz（2 Socket × 28 物理核 = **112 逻辑核/机**） |
| **NUMA 拓扑与绑核** | 2 NUMA（Node 0: `0-47,96-143`；Node 1: `48-95,144-191`）；Server 绑 `0-47,96-119`（同 NIC NUMA 0），Client 绑 `48-95,144-191`（NUMA 1） | 2 NUMA（Node 0: `0-27,56-83`；Node 1: `28-55,84-111`）；Server 绑 `0-31`，Client 绑 `32-111` |
| **内存与 OS / 内核** | 2.0 TiB RAM；Ubuntu 24.04.4 LTS，Linux `6.8.0-124-generic` | 251 GiB RAM；Rocky Linux 8.6，Linux `4.18.0-425.3.1.el8` |
| **网卡与链路速率** | NVIDIA ConnectX-7 **400GbE** RoCEv2（`eth10` / `mlx5_10`，NUMA 0，FW `28.47.2682`，`active_mtu=4096`，GID idx `3`，`tclass=98`） | Mellanox ConnectX-5 **25GbE** RoCEv2（`bond1` / `mlx5_bond_0`，NUMA 0，FW `16.35.4030`，`active_mtu=1024`，GID idx `3`） |
| **底层网络延迟基线** | `ib_send_lat 64B` 半程 RTT：同机柜 **2.31 µs** / 跨机柜 **3.74 µs**；同网口 TCP ICMP RTT **45–95 µs** | `ib_send_lat 64B` 半程 RTT：**2.16 µs**；同网口 TCP ICMP RTT **~39 µs** |
| **本地磁盘（Persistent WAL）** | 本地 NVMe（`/dev/nvme0n1p1`，真实 `fdatasync`） | 本地 XFS 盘（`/tmp`，真实 `fdatasync`） |
| **服务端关键参数** | `--raft-shards 16 --stripe-groups 16 --rdma-reactors 8 --rdma-poll-us 50 --workers 32 --batch-size 4096 --batch-inflight 2 --reserve-chunk 2097152` | `--raft-shards 16 --stripe-groups 16 --rdma-reactors 6 --rdma-poll-us 50 --workers 20 --batch-size 4096 --batch-inflight 2 --reserve-chunk 2097152`（TCP 用 `--workers 24`） |

---

## 3. 最终端到端性能对比（全 TCP vs 全 RDMA 标准 `IBV_QPT_UD`）

两套环境均使用同一份最终优化代码编译测得，全 RDMA 用例全部 **0 Errors**。

### 3.1 集群 A：3 × H200（192 核 Xeon 8558 + 400GbE ConnectX-7 `mtu=4096` + NVMe）

> **O(1) 硬件 QP 扩展性实测**：在 `--client-transport rdma --rdma-reactors 8` 下，从 0 客户端增至 **72 并发客户端（216 条逻辑连接）**再全部退出，3 台 PM 服务端每机客户端硬件 QP 恒定为 **`8`（`ud_qps=8`）**、`VmPin` 恒定为 **`241,188 kB`（增量 0 KB）**、`fds` 回归基线 `66`（零泄漏）。

| 模式 | 测试场景 | **全 RDMA（标准 `IBV_QPT_UD`，每机仅 8 QP）** | 全 TCP（同网口 `eth10`, `c=2`） | RDMA vs TCP |
|---|---|---|---|---|
| **Fast** | 单线程延迟（`1×1` sync） | **54.68 K QPS，P50 `18.1 µs`（Min `12.7`）/ P99 `21.3 µs`** | 12.70 K QPS，P50 `78.6 µs` / P99 `91.7 µs` | **QPS 4.31×，延迟 -77%** |
| **Fast** | `1×1` 峰值（36 进程 `i=128`） | **`16.963 M QPS`（P50 `234–279 µs`，P99 `367–507 µs`，0 Err）** | 5.028 M QPS（P50 `739–863 µs`） | **QPS 3.37×，P50 降 3.1×** |
| **Fast** | `1×64` 峰值（36 进程 `i=64`） | **`7.125 M QPS` / `456.03 M Ext/s`（P50 `291–375 µs`，0 Err）** | 1.183 M QPS / 75.73 M Ext/s | **Extents/s 6.02×（4.56 亿/s）** |
| **Strong + In-Memory** | 单线程延迟（`1×1` sync，内存） | **7.23 K QPS，P50 `133.4 µs` / P99 `243.3 µs`** | 5.09 K QPS，P50 `193.4 µs` / P99 `285.6 µs` | **QPS +42%，P50 -31%** |
| **Strong + In-Memory** | **低延迟甜点（16 进程 `i=8, 1×16`）** | **`582.2 K QPS` / `9.28 M Ext/s`（P50 `214–215 µs`）** | 281.5 K QPS / 4.51 M Ext/s（P50 `436–461 µs`） | **吞吐 2.07×，P50 -52%** |
| **Strong + In-Memory** | `1×1` 峰值（36 进程 `i=128`） | **`8.723 M QPS`（P50 `494–520 µs`，P99 `843–877 µs`，0 Err）** | 2.238 M QPS（P50 `1.94–2.01 ms`，P99 `3.92–4.08 ms`） | **QPS 3.90×，P99 -78%** |
| **Strong + In-Memory** | `1×64` 峰值（36 进程 `i=64`） | **`5.624 M QPS` / `359.93 M Ext/s`（P50 `373–422 µs`，P99 `597–653 µs`，0 Err）** | 1.389 M QPS / 88.86 M Ext/s（P50 `1.55–1.65 ms`） | **Extents/s 4.05×，P50 -75%** |
| **Strong + NVMe WAL** | **真实 NVMe WAL `1×1`（36 进程 `i=128`）** | **`3.323 M QPS`（P50 `1.31–1.35 ms`，P99 `2.08–2.12 ms`，0 Err）** | 1.615 M QPS（P50 `2.74–2.80 ms`） | **QPS 2.06×，P50 -52%** |
| **Strong + NVMe WAL** | **真实 NVMe WAL `1×64`（36 进程 `i=64`）** | **`1.662 M QPS` / `106.38 M Ext/s`（P50 `1.38–1.40 ms`，P99 `1.83–1.87 ms`，0 Err）** | 1.081 M QPS / 69.14 M Ext/s（P50 `2.10–2.12 ms`） | **Extents/s 1.54×，P50 -34%** |

### 3.2 集群 B：3 × Xeon 6348（112 核 + 25GbE ConnectX-5 `mtu=1024` + XFS）

> **O(1) 硬件 QP 扩展性实测**：在 `--client-transport rdma --rdma-reactors 6` 下，从 0 客户端增至 **60 并发客户端（180 条逻辑连接）**再全部退出，3 台 PM 服务端每机客户端硬件 QP 恒定为 **`6`（`ud_qps=6`）**、`VmPin` 恒定为 **`105,380 kB`（增量 0 KB）**、`fds` 回归基线 `60`（零泄漏）。

| 模式 | 测试场景 | **全 RDMA（标准 `IBV_QPT_UD`，每机仅 6 QP）** | 全 TCP（同网口 `bond1`, `c=2`） | RDMA vs TCP |
|---|---|---|---|---|
| **Fast** | 单线程延迟（`1×1` sync） | **96.35 K QPS，P50 `10.3 µs`（Min `9.5`）/ P99 `12.8 µs`** | 24.9 K QPS，P50 `39.2 µs` / P99 `50.3 µs` | **QPS 3.87×，延迟 -74%** |
| **Fast** | `1×1` 峰值（24 进程 `i=128`） | **`10.564 M QPS`（P50 `260–442 µs`，P99 `394–764 µs`，0 Err）** | 2.937 M QPS（P50 `846–1,329 µs`） | **QPS 3.60×，P50 降 3.1×** |
| **Fast** | `1×64` 峰值（24 进程 `i=64`） | **`3.727 M QPS` / `238.51 M Ext/s`（3-chunk 1024B MTU，0 Err）** | 2.010 M QPS / 128.63 M Ext/s | **Extents/s 1.85×（线速）** |
| **Strong + In-Memory** | 单线程延迟（`1×1` sync，内存） | **13.77 K QPS，P50 `70.7 µs`（Min `54.3`）/ P99 `85.1 µs`** | 8.65 K QPS，P50 `117.4 µs` / P99 `133.9 µs` | **QPS +59%，P50 -40%** |
| **Strong + In-Memory** | **低延迟甜点（16 进程 `i=8, 1×16`）** | **`722.9 K QPS` / `11.56 M Ext/s`（P50 `172–173 µs`，P99 `227–231 µs`）** | 375.6 K QPS / 6.01 M Ext/s（P50 `321–339 µs`） | **吞吐 1.92×，P50 -48%** |
| **Strong + In-Memory** | `1×1` 峰值（24 进程 `i=128`） | **`5.611 M QPS`（P50 `496–559 µs`，P99 `907–996 µs`，0 Err）** | 2.413 M QPS（P50 `1.08–1.49 ms`，P99 `2.58–3.67 ms`） | **QPS 2.33×，P99 -69%** |
| **Strong + In-Memory** | `1×64` 峰值（24 进程 `i=64`） | **`3.271 M QPS` / `209.37 M Ext/s`（3-chunk，P50 `430–493 µs`，0 Err）** | 1.581 M QPS / 101.19 M Ext/s（P50 `0.82–1.11 ms`） | **Extents/s 2.07×，P50 -52%** |
| **Strong + XFS WAL** | **真实 XFS WAL `1×1`（24 进程 `i=128`）** | **`1.248 M QPS`（P50 `2.34–2.66 ms`，P99 `3.11–3.27 ms`，0 Err）** | 1.192 M QPS（P50 `2.40–2.45 ms`，P99 `5.67–5.84 ms`） | **QPS +5%，P99 -45%** |
| **Strong + XFS WAL** | **真实 XFS WAL `1×64`（24 进程 `i=64`）** | **`0.709 M QPS` / `45.38 M Ext/s`（P50 `2.20–2.22 ms`，P99 `2.72–2.80 ms`，0 Err）** | 0.720 M QPS / 46.06 M Ext/s（P99 `4.16–4.24 ms`） | XFS `fdatasync` 限速，RDMA P99 -34% |

> 注：集群 A 的 Fast 全 TCP 36 进程满压场景因内核 TCP 协议栈软中断与端口队列拥塞伴随少量超时重试（`1×1` 288 / 2,011 万，`1×64` 1,728 / 473 万），而全 RDMA 在 3.4×~6.0× 更高吞吐下保持 **0 Errors**。

---

## 4. 全场景故障与高可用性验证矩阵

基于最终精简版二进制（客户端 O(1) `IBV_QPT_UD` + Raft Dedicated RC + `twox_hash` XXH3-64 WAL + `jemalloc`），全部在 16 分片 + Persistent `fdatasync` WAL（`--heartbeat-ms 50 --election-timeout-ms 150-300 --lease-scan-ms 500`）下于 `.14/.15/.16` 三节点全量复测：

| 编号 | 传输模式 | 故障注入场景 | 核心实测数据 | 业务 Errors | 重复分配 | 结果 |
|---|---|---|---|---|---|---|
| **HA-1** | 全 TCP | **6 轮滚动单节点 `kill -9` + XXH3 WAL 回加**（3 机 × 2 轮） | `1,203,892 OK`，`switches=17 / retries=5,983`，`max_ok_gap=8.42 ms`，3 机收敛于 `s0_term=15, sessions=64` | **0** | **0**（2,407,784 ext / 16 组） | **PASS** |
| **HA-2** | 全 TCP | **网络分区与防脑裂**（`iptables DROP` 阻断单机业务与 Raft 端口） | 孤立少数派探针 **`0 OK / 5 Errors`**；多数派接管 `6+10=16/16` 分片；客户端 `698,342 OK`，黑洞切主 `Max=803.6 ms`、`max_ok_gap=7.24 ms`；愈合后收敛 `s0_term=6, sessions=64` | **0** | **0**（1,396,684 ext / 16 组） | **PASS** |
| **HA-3** | 全 TCP | **2/3 多数派丢失（同时 `kill -9` 2 机）与恢复** | 孤立节点严格拒写（**`0 OK / 5 Errors`**）；恢复至 2/3 自动选出 `1+15=16/16` 分片，Phase 1 `136,469 OK` + Phase 2 `131,792 OK`；恢复 3/3 收敛 `s0_term=4, sessions=64` | **0** | **0**（536,522 ext / 16 组） | **PASS** |
| **HA-4** | 全 TCP | **全集群 3 机同时断电冷启**（XXH3 WAL + Snapshot） | 校验 3 机均落盘 16 份 `snapshot.bin` + 16 份 `vote.bin` + 16 份 `wal-*.log`；全集群冷启恢复并重新武装 `6/5/5=16/16` 分片，Phase 1+2 共 `273,424 OK`，收敛 `s0_term=3, sessions=64` | **0** | **0**（546,848 ext / 16 组） | **PASS** |
| **HA-5** | 全 TCP | **跨切主状态一致性**（去重 / 释放 / 挂载 / 自动 TTL 过期） | 精准 `kill -9` `shard=2` Leader（node 3）后在新主验证：① 原 `req_id=0xCAFE0001` 返回完全相同 4 Extent；② `release=4`；③ `attach=2` + `release=2`；④ `ttl=2s` 过宽限期自动回收（`released=0`） | **0** | — | **PASS** |
| **HA-6** | Raft RDMA | **3 机滚动 `kill -9` + 清空 WAL 强制多 chunk RDMA `InstallSnapshot`** | `356,996 OK`，**`max_ok_gap = 20.39 ms`**，清空盘节点经 RDMA 成功安装全部 **`16/16` 份 `snapshot.bin`**，3 机收敛于 `s0_term=6, sessions=64` | **0** | **0**（713,992 ext / 16 组） | **PASS** |
| **HA-7** | 全 RDMA（O(1) UD） | **同端口 `:19527` TCP/RDMA 共存 + 冒烟 + Server Push** | `rdma://` 7 项冒烟全过（含 4 次 Push 回调）；同端口并发 TCP（`67,049 OK / Push=16`）与 RDMA（`67,154 OK / Push=15`）客户端均 0 Errors | **0** | — | **PASS** |
| **HA-8** | 全 RDMA（O(1) UD, Reactor=6） | **O(1) UD Reactor 池 3 机滚动 `kill -9` + XXH3 WAL + Push** | `859,298 OK`，`Push Received: 229`，`switches=9 / retries=2,305`，**`max_ok_gap = 7.47 ms`**；故障前后 `ud_qps=6→6`、`VmPin=105,380→105,380 kB`、`fds=75→75` 零泄漏，3 机收敛于 `s0_term=6, sessions=64` | **0** | **0**（1,718,596 ext / 16 组） | **PASS** |

---

## 5. 历史部署参数与调优记录

本节保留产生上述数据时的配置，不是当前分支的部署命令。当前参数见[验证手册的三节点启动模板](agent-verification-guide.md)。

### 5.1 当时的分场景配置

| 部署场景 | 服务端 `pm_server` 关键参数 | 客户端连接串与配置 |
|---|---|---|
| **1. 通用强一致（异构网络 TCP + 磁盘 WAL）** | `--raft-shards 16 --stripe-groups 16 --mode strong --raft-transport tcp --client-transport tcp --data-dir /var/lib/pm_wal --wal-sync data --wal-segment-mb 64 --snapshot-logs 20000 --heartbeat-ms 50 --election-timeout-ms 150-300 --lease-scan-ms 1000 --reserve-chunk 2097152 --batch-size 4096 --batch-inflight 2 --batch-wait-us 0 --workers 24 --pprof-listen 127.0.0.1:19529` | `ip1:19527,ip2:19527,ip3:19527`（高并发建议 `num_conns=2`，RPC 超时 `>= 2000 ms`） |
| **2. 25GbE RoCEv2 强一致（大规模 O(1) QP RDMA + 同端口 TCP 共存 + WAL）** | `--raft-shards 16 --stripe-groups 16 --mode strong --raft-transport rdma --client-transport rdma --rdma-dev <hca> --rdma-gid-idx <gid> --rdma-reactors 6 --rdma-poll-us 50 --data-dir /var/lib/pm_wal --wal-sync data --wal-segment-mb 64 --snapshot-logs 20000 --heartbeat-ms 50 --election-timeout-ms 150-300 --lease-scan-ms 1000 --reserve-chunk 2097152 --batch-size 4096 --batch-inflight 2 --batch-wait-us 0 --workers 20 --pprof-listen 127.0.0.1:19529` | 推荐 RDMA（O(1) `IBV_QPT_UD`）客户端：`rdma://ip1:19527,ip2:19527,ip3:19527?dev=<hca>&gid=<gid>&poll_us=50`（`num_conns=1`）；异构客户端直接连 `ip1:19527,...` |
| **3. 400GbE ConnectX-7 / H200 高性能强一致（全 RDMA + NVMe WAL）** | 同场景 2，调大并发资源：`--rdma-reactors 8 --workers 32`；WAL 目录挂载独立本地 NVMe（`--data-dir /mnt/nvme/pm_wal --wal-sync data`） | `rdma://ip1:19527,ip2:19527,ip3:19527?dev=<hca>&gid=<gid>&poll_us=50`（`num_conns=1`，RPC 超时 `>= 2000 ms`） |
| **4. 极致低延迟 / Fast（全 RDMA，吞吐优先）** | 在场景 2/3 基础上切换 `--mode fast`（内存模式可省去 `--data-dir`，或保留 `--data-dir` 做后台异步 WAL 落盘），其余参数不变 | `rdma://ip1:19527,ip2:19527,ip3:19527?dev=<hca>&gid=<gid>&poll_us=50`（`num_conns=1`） |

### 5.2 关键运维与调优要点
- **NUMA 与绑核（关键）**：`pm_server` 进程应通过 `taskset` / `numactl` 绑定到 **与 RDMA 网卡同一 NUMA Node 的物理核**（例如 H200 上 `mlx5_10` 在 NUMA 0，Server 绑 `0-47,96-119`），避免跨 Socket PCIe / UPI 跳转。
- **分片与预留参数**：`--raft-shards 16` 为实测吞吐与开销的最优甜点；`--reserve-chunk 2097152` 将热路径慢速续租频率降至 200 万条带一次；`--batch-size 4096 --batch-inflight 2 --batch-wait-us 0` 兼顾高并发动态攒批与低负载零额外等待。
- **故障切换与客户端超时**：`--heartbeat-ms 50 --election-timeout-ms 150-300` 可在 200–350 ms 内完成新主选举；客户端默认内置 800 ms 单次静默黑洞超时封顶，业务侧建议设置 `timeout_ms >= 2000` 以保证任意单机故障或网络黑洞下 **0 业务报错**。
- **内存分配与在线堆剖析**：`pm_server` 默认集成 `tikv-jemallocator`（512 KiB 采样周期 `lg_prof_sample:19`）与 `jemalloc_pprof`，生产建议仅监听本机回环 `--pprof-listen 127.0.0.1:19529`，排查内存时执行 `curl http://127.0.0.1:19529/debug/pprof/heap > heap.pb.gz` 并用 `pprof` 分析。

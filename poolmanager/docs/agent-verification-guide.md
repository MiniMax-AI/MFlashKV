# Pool Manager（PM）Agent 自动化验证手册

本文档面向 AI Coding Agent（以及希望通过 Agent 一键复现验证的开发者）。将本文档连同你的三台目标主机信息交给 Agent，即可完成 **本地单测 → Linux 构建与 ABI 校验 → 同端口 TCP/RDMA 冒烟 → 性能压测回归 → 全量高可用故障注入 → 环境清理** 全流程。

---

## 0. Agent 执行契约与安全红线

### 0.1 运行前向用户确认的输入参数
在开始远程操作前，先确认（或向用户询问）以下变量：

```bash
NODE1_MGMT="<node1-ssh-ip>"    # 例: 10.111.38.14
NODE2_MGMT="<node2-ssh-ip>"    # 例: 10.111.38.15
NODE3_MGMT="<node3-ssh-ip>"    # 例: 10.111.38.16

NODE1_DATA="<node1-data-ip>"   # 25G/RDMA 数据面 IP，例: 10.111.39.14
NODE2_DATA="<node2-data-ip>"   # 例: 10.111.39.15
NODE3_DATA="<node3-data-ip>"   # 例: 10.111.39.16

DATA_IFACE="<data-nic>"        # 数据面网卡名（仅 HA-2 网络分区用），例: bond1
RDMA_DEV="<rdma-hca>"          # 可选，例: mlx5_bond_0（留空自动选择活跃 HCA）
RDMA_GID_IDX="<gid-idx>"       # 可选，例: 3（留空或 -1 自动匹配 IPv4 RoCEv2 GID）
ALLOW_IPTABLES="yes|no"        # 是否允许在 NODE1 的 DATA_IFACE 上临时注入端口 19527:19528 的 DROP 规则
```

### 0.2 强制安全红线（不可违背）
1. **绝不阻断管理面 SSH 流量**：HA-2 注入 `iptables` 时，必须严格限定 `-i $DATA_IFACE` / `-o $DATA_IFACE` 且仅限 `--dport 19527:19528` / `--sport 19527:19528`，严禁操作管理面网卡（如 `bond0`）或 22 端口。
2. **所有远程脚本必须带 `trap cleanup EXIT`**：只撤销本次添加的规则，只停止本次启动且已核对可执行文件路径的 PID，只清理本次创建的目录。不得按进程名或 `/tmp` 通配符清理。
3. **不污染仓库工作区**：临时测试数据、WAL 目录、extent 导出文件一律放远程 `/tmp/pm_verify_*`，不得在 git 仓库中遗留构建产物或日志。
4. **Rust 代码修改规范（若验证期间需修 bug）**：所有 Rust 文件的 `use` 语句必须按三段空行分组：① `std` 标准库，② 第三方外部 crate，③ 本仓库 crate/模块（`crate::` / `pm_proto::`）。

---

## 1. 环境预检（Pre-flight Check）

在 3 台主机执行一次只读检查，确认 SSH 免密、NUMA 拓扑、RDMA 硬件与编译工具链：

```bash
for ip in $NODE1_MGMT $NODE2_MGMT $NODE3_MGMT; do
  echo "=== $ip ==="
  ssh -o BatchMode=yes -o ConnectTimeout=5 root@$ip "
    lscpu | grep -E 'Model name|NUMA node'
    ulimit -l
    which cargo rustc protoc g++ iptables || true
    ibv_devices 2>/dev/null || echo 'NO_RDMA'
    show_gids 2>/dev/null | grep -E 'v2.*${NODE1_DATA%.*}' | head -n 4 || true
    ls -l /usr/include/infiniband/verbs.h /usr/lib64/libibverbs.so 2>/dev/null || echo 'NO_LIBIBVERBS'
  "
done
```

**判定标准**：
- TCP 验证必需：`cargo`、`rustc`、`protoc`、`g++`、`python3`。
- RDMA 验证额外必需：`ibv_devices` 存在活跃设备、`/usr/include/infiniband/verbs.h` 与 `libibverbs.so` 存在、`ulimit -l` 为 `unlimited`（或 ≥ 1 GB）。若无 RDMA 硬件，跳过 RDMA 相关步骤，仅执行 TCP 验证即可。

---

## 2. 编译、单测与 ABI 校验

### 2.1 本地单元测试（macOS / Linux 通用）
```bash
cd poolmanager
cargo test --workspace --offline
```
**通过标准**：工作区单元测试全部通过且无编译警告。

### 2.2 Linux 构建与分发（含 `--features rdma`）
将 `poolmanager/` 同步到编译机（如 `NODE1_MGMT:/tmp/pm-verify-src/poolmanager`）后编译。

> **避坑提示（EL8 + rustc 1.89 nightly）**：若远程机 `rustc` 版本编译 `zerocopy v0.8.66` 报 AVX-512 cfg 错误，加环境变量 `RUSTFLAGS='--cfg no_zerocopy_simd_x86_avx12_1_89_0'` 即可解决。

```bash
cd /tmp/pm-verify-src/poolmanager

# 1) RDMA 模式（若无 RDMA 硬件则去掉 --features ... 以及 g++ 中的 -libverbs）
cargo test --offline -p pm-proto -p pm-rdma -p kvcache-pm -p pm-server \
  --features pm-rdma/rdma,kvcache-pm/rdma,pm-server/rdma

cargo build --release --offline -p pm-server -p kvcache-pm \
  --features pm-server/rdma,kvcache-pm/rdma

cp target/release/pm_server /tmp/pm_server
g++ -O3 -std=c++17 -pthread -I client/include client/bench/bench_ffi.cc \
  target/release/libkvcache_pm.a -libverbs -ldl -lm -o /tmp/bench_ffi

# 2) ABI 符号洁净校验（必须严格仅输出 10 个 pm_client_* 符号）
nm -D --defined-only target/release/libkvcache_pm.so | awk '$2=="T" {print $3}'
```

**预期 10 个导出符号**：
`pm_client_attach_owner`、`pm_client_batch_alloc_extents`、`pm_client_batch_alloc_extents_async`、`pm_client_batch_renew_owners`、`pm_client_create`、`pm_client_destroy`、`pm_client_get_stats`、`pm_client_ping`、`pm_client_quorum_ping`、`pm_client_release_owner`。

将 `/tmp/pm_server` 与 `/tmp/bench_ffi` 分发至三台机器，并用 `sha256sum` 校验三机二进制完全一致。

---

## 3. 分级验证执行指南

Agent 可根据用户需求选择执行 **L1（1 分钟快速冒烟）**、**L2（5 分钟性能回归）** 或 **L3（5 分钟全量高可用验证）**。

### 通用三节点启动参数模板

```bash
PEERS="1=${NODE1_DATA}:19528,2=${NODE2_DATA}:19528,3=${NODE3_DATA}:19528"
TCP_ADDRS="${NODE1_DATA}:19527,${NODE2_DATA}:19527,${NODE3_DATA}:19527"
RDMA_ADDRS="rdma://${TCP_ADDRS}?dev=${RDMA_DEV}&gid=${RDMA_GID_IDX}&poll_us=50"

# 在 3 台机器分别启动（替换 node-id=1/2/3 与本机 DATA_IP）：
nohup taskset -c 0-31 /tmp/pm_server \
  --node-id 1 --listen 0.0.0.0:19527 --raft-listen ${NODE1_DATA}:19528 \
  --peers "$PEERS" --raft-shards 16 --stripe-groups 16 \
  --raft-transport rdma --client-transport rdma \
  --rdma-dev "${RDMA_DEV}" --rdma-gid-idx "${RDMA_GID_IDX}" \
  --rdma-poll-us 50 --rdma-reactors 6 \
  --heartbeat-ms 50 --election-timeout-ms 150-300 --workers 20 \
  --reserve-chunk 2097152 --batch-size 4096 --batch-inflight 2 --batch-wait-us 0 \
  --lease-scan-ms 500 --stats-sec 2 \
  > /tmp/pm_server.log 2>&1 < /dev/null &
```

> **就绪等待条件**：轮询三台机器的 `grep -c 'ARMED leader' /tmp/pm_server.log` 之和达到 `16`，即表示 16 个分片全部完成选主并武装完毕。

---

### Level 1：快速冒烟与同端口 TCP/RDMA 共存（约 1 分钟）

启动集群时附加 `--push-interval-ms 200`，在 `NODE2` / `NODE3` 执行：

```bash
# 1) TCP 冒烟（两种心跳、跨分片分配、幂等、缓冲区、异步回调及 Owner 生命周期）
/tmp/bench_ffi --addr "$TCP_ADDRS" --node-id smoke-tcp --smoke

# 2) RDMA 冒烟（连同一端口 :19527）
/tmp/bench_ffi --addr "$RDMA_ADDRS" --node-id smoke-rdma --smoke

# 3) TCP 与 RDMA 并发接入 + Server Push 验证
/tmp/bench_ffi --addr "$TCP_ADDRS"  --node-id push-tcp  --mode sync --threads 1 --duration-sec 1 &
/tmp/bench_ffi --addr "$RDMA_ADDRS" --node-id push-rdma --mode sync --threads 1 --duration-sec 1 &
wait
```

**PASS 标准**：两次 `--smoke` 均输出 `[smoke] ALL PASSED.`；并发测试均 `0 Errors` 且 `Push Received > 0`。

---

### Level 2：性能基准回归（约 5 分钟）

对比全 TCP 与全 RDMA 时，仅改变服务端传输和客户端地址；不要同时改变并发、绑核或 WAL 配置。

**心跳 Fast/Strong 对比**：同一套集群、同一客户端节点和连接数下，分别调用本地 `Ping` 和经过分片 0 多数派确认的 `QuorumPing`，不重启集群。以下示例用单线程测延迟，使用相同的多线程数可测吞吐。指标为 QPS、P50/P99、Errors；历史 Fast 分配基线不适用于心跳。

```bash
for workload in heartbeat-fast heartbeat-strong; do
  taskset -c 32-111 /tmp/bench_ffi --addr "$TCP_ADDRS" --node-id "$workload" \
    --workload "$workload" --mode sync --conns 1 --io-workers 1 --threads 1 --duration-sec 3
done
```

**分配写入性能**：`--workload alloc` 固定使用 Strong。分开记录无 WAL 和持久 WAL 结果，报告 QPS、Extents/s、P50/P99、Errors。

| 编号 | 场景 | 服务端配置 | `bench_ffi --workload alloc` 参数（客户端绑 `32-111` 核） |
|---|---|---|---|
| **P3** | 内存单线程延迟 | 无 `--data-dir` | `--mode sync --conns 1 --io-workers 1 --threads 1 --batch-items 1 --count 1 --duration-sec 3` |
| **P4** | 内存低延迟吞吐 | 无 `--data-dir` | 2 机 × 8 进程，`--mode async --inflight 8 --batch-items 1 --count 16 --duration-sec 4` |
| **P5** | 内存峰值 QPS | 无 `--data-dir` | 3 机 × 8 进程，`--mode async --inflight 128 --batch-items 1 --count 1 --duration-sec 4` |
| **P6** | 持久 WAL 峰值 | `--data-dir /tmp/pm_wal --wal-sync data` | 同 P5 |

---

### Level 3：全量高可用与一致性验证（约 5 分钟）

所有用例均开启 `--data-dir /tmp/pm_ha_wal --wal-sync data --lease-scan-ms 500`，并在客户端附加 `--dump-extents /tmp/exts.txt` 后用下方 Python 脚本做**全量零重复断言**：

```python
seen, groups, total, dups = set(), set(), 0, 0
for path in ["/tmp/exts.txt"]:
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) < 3: continue
            g, s = int(p[0]), int(p[1])
            groups.add(g); total += 1
            if (g, s) in seen: dups += 1
            else: seen.add((g, s))
print(f"total={total} unique={len(seen)} dups={dups} groups={len(groups)}")
assert total > 0 and dups == 0 and len(groups) == 16
```

| 用例 | 操作步骤 | 必须满足的 PASS 条件 |
|---|---|---|
| **HA-1 滚动 `kill -9`** | 启动异步压测（28 s，`inflight=64, 1×2, timeout=4000ms`），每隔 ~4.2 s 按 node 1→2→3→1→2→3 停止本次启动的 PM PID，1.4 s 后带原 `--data-dir` 重启 | `Errors == 0`，`duplicates == 0`，`groups == 16`，最终 3 节点 `s0_term` 与 `owners` 一致 |
| **HA-2 网络分区与防脑裂** | 需 `ALLOW_IPTABLES=yes`：在 `NODE1` 对 `$DATA_IFACE` 双向 `DROP` TCP `19527:19528`；① 用 `--workload alloc --addr 127.0.0.1:19527 --timeout-ms 400` 探测孤立的 `NODE1`；② 检查 `NODE2+NODE3` Leader 总数；③ 解除规则并等压测结束 | ① 孤立少数派的分配 **`0 OK`**；② 多数派覆盖 **`16/16`** 分片；③ 业务压测 **`0 Errors`**（依赖客户端 800 ms 黑洞重试）、**`0 duplicates`**；④ 愈合后 `NODE1` 追齐 |
| **HA-3 2/3 多数派丢失** | Phase 1 分配落盘 → 停止本次启动的 node 1、node 2 PM → 直连孤立 node 3，测试两种心跳与同一分配的重放 → 拉起 node 2（恢复 2/3）→ Phase 2 分配落盘 → 拉起 node 1 | ① Fast 心跳成功，Strong 心跳与分配重放不返回成功；② Phase 2 **`0 Errors`**；③ `Phase1 ∪ Phase2` **`0 duplicates`** |
| **HA-4 全集群断电重启** | 开启 `--snapshot-logs 200 --reserve-chunk 4096`，Phase 1 分配 → 同时 `kill -9` 全部 3 机 → 检查 16 份 `snapshot.bin / vote.bin / wal-*.log` → 同时拉起 3 机 → Phase 2 分配 | 日志可见 `[pm_wal]` 与 `[pm_sm] restored snapshot`；Phase 2 **`0 Errors`**；`Phase1 ∪ Phase2` **`0 duplicates`** |
| **HA-5 跨切主状态一致性** | 分配 `owner-alpha`（4 ext，`target_total=4`）与 `owner-ttl`（2 ext，`ttl_sec=2`）→ 停止 `owner-alpha` 所在分片的 Leader → 在新主验证 | ① 相同 `count`、`target_total` 的重试返回完全一致的 4 ext，即使 `req_id` 不同；② `ReleaseOwner("owner-alpha")` 归还 4 个；③ `AttachOwner(2)` 后再次释放归还 2 个；④ 等待租约扫描回收 `owner-ttl` 后，释放返回 0 |
| **HA-6 RDMA 快照与切主** | `--raft-transport rdma --client-transport rdma --rdma-reactors 6 --snapshot-logs 100`，客户端走 `$RDMA_ADDRS`；滚动 `kill -9` 三机并在重启 node 1 前清空其 WAL 目录强制触发多 chunk RDMA `InstallSnapshot` | `Errors == 0`，`duplicates == 0`，node 1 磁盘生成 **16 份 `snapshot.bin`**，3 机状态完全一致 |

---

## 4. Agent 常见坑位与排障清单

1. **WAL 刷盘与选举超时冲突**：16 分片高并发 `fdatasync` 期间若用过激的 `--election-timeout-ms 100-200` 易因磁盘刷盘抖动误切主，验证与生产请统一使用 **`--heartbeat-ms 50 --election-timeout-ms 150-300`**。
2. **`AttachOwner` 分片归属**：Multi-Raft 下 Extent 归属于 `shard_for_owner(owner_id, 16)`，重挂载必须在同一分片，且不能接管其他 Owner 仍持有的 Extent。
3. **RDMA Reactor 核配比**：服务端 `--rdma-reactors` 建议设 `4~6`（默认 `6`），避免与 Tokio `--workers` 和 Raft 线程在有限物理核上过度争抢。
4. **客户端与服务端 RDMA GID 匹配**：若 `show_gids` 存在多个 RoCEv2 GID，显式传 `--rdma-gid-idx <N>` 与 `rdma://...?gid=<N>` 最稳妥；不传时自动匹配绑定 IPv4 的 RoCEv2 GID。
5. **macOS 沙箱限制**：若 Agent 在 macOS 沙箱中执行 `ssh`/`scp`，需申请网络权限（如 `BypassSandbox: true`），而本地 `cargo test --offline` 保持沙箱内运行即可。

---

## 5. 收尾清理与验收汇报模板

从启动时就记录本次运行的独立目录、每个进程的 PID 和可执行文件路径。所有验证结束后必须复检三台机器：

1. 如果执行过 HA-2，仅撤销以本次运行标识添加的规则并确认规则已消失；保留其他规则。
2. 逐个核对已记录 PID 的可执行文件是否仍属于本次运行，停止并等待退出。只在进程退出后清理本次目录。
3. 确认本次 PID、监听端口和规则均已清理，再记为 `CLEAN`。同机运行的其他 PM 不影响此次清理判定。

向用户汇报时，请按如下精简结构输出：
1. **构建与单测结果**：本地/远程单测通过数、编译警告数、`libkvcache_pm.so` 导出符号数。
2. **性能回归表**：实测 QPS / Extents/s / P50 / P99 与本手册参考基线的对比。
3. **高可用验证表**：每项 HA 用例的 `OK / Errors / duplicates / max_ok_gap / PASS or FAIL`。
4. **清理复检证明**：三机 `procs: CLEAN` 与 `iptables: CLEAN` 实测输出。

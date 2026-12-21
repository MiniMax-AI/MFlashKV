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
2. **所有远程脚本必须带 `trap cleanup EXIT`**：无论中途成功还是异常退出，自动删除 `iptables` 规则、清理 `pm_server` / `bench_ffi` 进程，并在结束前复检输出 `CLEAN`。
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
**通过标准**：全部 6 个单测通过且 **0 warnings**（`pm-proto` 2 个 + `pm-server` 4 个）。

### 2.2 Linux 构建与分发（含 `--features rdma`）
将 `poolmanager/` 同步到编译机（如 `NODE1_MGMT:/tmp/pm-verify-src/poolmanager`）后编译。

> **避坑提示（EL8 + rustc 1.89 nightly）**：若远程机 `rustc` 版本编译 `zerocopy v0.8.66` 报 AVX-512 cfg 错误，加环境变量 `RUSTFLAGS='--cfg no_zerocopy_simd_x86_avx12_1_89_0'` 即可解决。

```bash
cd /tmp/pm-verify-src/poolmanager

# 1) RDMA 模式（若无 RDMA 硬件则去掉 --features ... 以及 g++ 中的 -libverbs）
cargo test --offline -p pm-proto -p kvcache-pm -p pm-server \
  --features pm-proto/rdma,kvcache-pm/rdma,pm-server/rdma

cargo build --release --offline -p pm-server -p kvcache-pm \
  --features pm-server/rdma,kvcache-pm/rdma

cp target/release/pm_server /tmp/pm_server
g++ -O3 -std=c++17 -pthread -I client/include client/bench/bench_ffi.cc \
  target/release/libkvcache_pm.a -libverbs -ldl -lm -o /tmp/bench_ffi

# 2) ABI 符号洁净校验（必须严格仅输出 8 个 pm_client_* 符号）
nm -D --defined-only target/release/libkvcache_pm.so | awk '$2=="T" {print $3}'
```

**预期 8 个导出符号**：
`pm_client_attach_session`、`pm_client_batch_alloc_extents`、`pm_client_batch_alloc_extents_async`、`pm_client_create`、`pm_client_destroy`、`pm_client_get_stats`、`pm_client_ping`、`pm_client_release_session`。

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
  --peers "$PEERS" --raft-shards 16 --stripe-groups 16 --mode strong \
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
# 1) TCP 冒烟（ping + 跨分片批量分配 + 幂等去重 + 缓冲区溢出保护 + 异步回调 + release/attach）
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

对比 **全 TCP**（`--raft-transport tcp --client-transport tcp` + `$TCP_ADDRS`）与 **全 RDMA**（`--raft-transport rdma --client-transport rdma --rdma-reactors 6` + `$RDMA_ADDRS`）。

模式名称统一为 **Strong / Quorum Commit**（多数派提交归属后响应，`--mode strong`）和 **Fast / Async Commit**（本地分配后立即响应并异步提交归属，`--mode fast`）；`--mode a` 与 `--mode b` 仅作为兼容别名保留。

| 编号 | 场景 | 服务端配置 | 客户端命令（客户端绑 `32-111` 核） | 参考达标基线（25GbE ConnectX-5） |
|---|---|---|---|---|
| **P1** | Fast 单线程延迟 | `--mode fast` | 单进程 `--mode sync --conns 1 --io-workers 1 --threads 1 --batch-items 1 --count 1 --duration-sec 3` | TCP P50 ≤ 45 µs；**RDMA P50 ≤ 22 µs** |
| **P2** | Fast 极限吞吐 | `--mode fast` | 3 机 × 8 进程（共 24 进程），`--mode async --conns 1 --io-workers 4 --inflight 64 --batch-items 1 --count 64 --duration-sec 4` | **全 RDMA ≥ 180 M Ext/s（~3 M QPS）** |
| **P3** | Strong + In-Memory 单线程延迟 | `--mode strong`（无 `--data-dir`） | 同 P1 | TCP P50 ≤ 115 µs；**RDMA P50 ≤ 98 µs** |
| **P4** | Strong + In-Memory 低延迟甜点 | `--mode strong` | 2 机（`.15+.16`）× 8 进程（共 16 进程），`--mode async --conns 1 --inflight 8 --batch-items 1 --count 16 --duration-sec 4` | TCP ≥ 5.5 M Ext/s；**全 RDMA ≥ 8.5 M Ext/s，P50 ≤ 220 µs** |
| **P5** | Strong + In-Memory 峰值 QPS | `--mode strong` | 3 机 × 8 进程（共 24 进程），`--mode async --inflight 128 --batch-items 1 --count 1 --duration-sec 4` | **全 TCP ≥ 2.0 M QPS；全 RDMA ≥ 2.0 M QPS** |
| **P6** | Strong + Persistent WAL 峰值 | `--mode strong --data-dir /tmp/pm_wal --wal-sync data` | 同 P5 | **0 Errors**，全 TCP ≥ 1.2 M QPS / 全 RDMA ≥ 1.0 M QPS |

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
| **HA-1 滚动 `kill -9`** | 启动异步压测（28 s，`inflight=64, 1×2, timeout=4000ms`），每隔 ~4.2 s 依次对 node 1→2→3→1→2→3 执行 `pkill -9 -x pm_server`，1.4 s 后带原 `--data-dir` 重启 | `Errors == 0`，`duplicates == 0`，`groups == 16`，最终 3 节点 `s0_term` 与 `sessions` 一致 |
| **HA-2 网络分区与防脑裂** | 需 `ALLOW_IPTABLES=yes`：在 `NODE1` 对 `$DATA_IFACE` 双向 `DROP` TCP `19527:19528`；① 用 `--addr 127.0.0.1:19527 --timeout-ms 400` 探测孤立的 `NODE1`；② 检查 `NODE2+NODE3` Leader 总数；③ 解除规则并等压测结束 | ① 孤立少数派 **`0 OK`**；② 多数派覆盖 **`16/16`** 分片；③ 业务压测 **`0 Errors`**（依赖客户端 800 ms 黑洞重试）、**`0 duplicates`**；④ 愈合后 `NODE1` 追齐 |
| **HA-3 2/3 多数派丢失** | Phase 1 分配落盘 → 同时 `kill -9` node 1 和 node 2 → 探测孤立 node 3 → 拉起 node 2（恢复 2/3）→ Phase 2 分配落盘 → 拉起 node 1 | ① 孤立 node 3 **`0 OK`**；② Phase 2 **`0 Errors`**；③ `Phase1 ∪ Phase2` **`0 duplicates`** |
| **HA-4 全集群断电重启** | 开启 `--snapshot-logs 200 --reserve-chunk 4096`，Phase 1 分配 → 同时 `kill -9` 全部 3 机 → 检查 16 份 `snapshot.bin / vote.bin / wal-*.log` → 同时拉起 3 机 → Phase 2 分配 | 日志可见 `[pm_wal]` 与 `[pm_sm] restored snapshot`；Phase 2 **`0 Errors`**；`Phase1 ∪ Phase2` **`0 duplicates`** |
| **HA-5 跨切主状态一致性** | 分配 `sess-alpha`（4 ext，`req_id=0xCAFE0001`）与 `sess-ttl`（2 ext，`ttl_sec=2`）→ 查 `sess-alpha` 所在分片 `G` 的当前 Leader 并精准 `kill -9` → 在新主验证 | ① 同 `req_id` 返回完全一致的 4 ext；② `release("sess-alpha") == 4`；③ `attach(2)` + `release == 2`；④ 等待 `5.5 s`（`ttl 2s + 1×TTL 宽限期 2s + scan 0.5s`）后 `release("sess-ttl") == 0` |
| **HA-6 RDMA 快照与切主** | `--raft-transport rdma --client-transport rdma --rdma-reactors 6 --snapshot-logs 100`，客户端走 `$RDMA_ADDRS`；滚动 `kill -9` 三机并在重启 node 1 前清空其 WAL 目录强制触发多 chunk RDMA `InstallSnapshot` | `Errors == 0`，`duplicates == 0`，node 1 磁盘生成 **16 份 `snapshot.bin`**，3 机状态完全一致 |

---

## 4. Agent 常见坑位与排障清单

1. **WAL 刷盘与选举超时冲突**：16 分片高并发 `fdatasync` 期间若用过激的 `--election-timeout-ms 100-200` 易因磁盘刷盘抖动误切主，验证与生产请统一使用 **`--heartbeat-ms 50 --election-timeout-ms 150-300`**。
2. **`attach_session` 分片归属**：Multi-Raft 下 Extent 归属于 `shard_for_session(session_id, 16)`，验证 `attach_session` 时必须重新挂载到同一分片对应的 session（如同一 `session_id`）。
3. **RDMA Reactor 核配比**：服务端 `--rdma-reactors` 建议设 `4~6`（默认 `6`），避免与 Tokio `--workers` 和 Raft 线程在有限物理核上过度争抢。
4. **客户端与服务端 RDMA GID 匹配**：若 `show_gids` 存在多个 RoCEv2 GID，显式传 `--rdma-gid-idx <N>` 与 `rdma://...?gid=<N>` 最稳妥；不传时自动匹配绑定 IPv4 的 RoCEv2 GID。
5. **macOS 沙箱限制**：若 Agent 在 macOS 沙箱中执行 `ssh`/`scp`，需申请网络权限（如 `BypassSandbox: true`），而本地 `cargo test --offline` 保持沙箱内运行即可。

---

## 5. 收尾清理与验收汇报模板

所有验证结束后，Agent **必须**执行以下清理与复检，确认三机均为 `CLEAN`：

```bash
# 1) 解除 NODE1 测试防火墙规则（若执行过 HA-2）
ssh root@$NODE1_MGMT "
  iptables -D INPUT  -i $DATA_IFACE -p tcp --dport 19527:19528 -j DROP 2>/dev/null || true
  iptables -D OUTPUT -o $DATA_IFACE -p tcp --dport 19527:19528 -j DROP 2>/dev/null || true
  iptables -D INPUT  -i $DATA_IFACE -p tcp --sport 19527:19528 -j DROP 2>/dev/null || true
  iptables -D OUTPUT -o $DATA_IFACE -p tcp --sport 19527:19528 -j DROP 2>/dev/null || true
"

# 2) 停进程并清理临时文件
for ip in $NODE1_MGMT $NODE2_MGMT $NODE3_MGMT; do
  ssh root@$ip "pkill -9 -x pm_server 2>/dev/null || true; pkill -9 -x bench_ffi 2>/dev/null || true; rm -rf /tmp/pm_* /tmp/ha* /tmp/e2e_* /tmp/rx_*"
done

# 3) 双重复检
for ip in $NODE1_MGMT $NODE2_MGMT $NODE3_MGMT; do
  echo -n "$ip procs: "; ssh root@$ip "pgrep -a 'pm_server|bench_ffi' || echo CLEAN"
done
echo -n "$NODE1_MGMT iptables: "; ssh root@$NODE1_MGMT "iptables -S | grep 1952 || echo CLEAN"
```

向用户汇报时，请按如下精简结构输出：
1. **构建与单测结果**：本地/远程单测通过数、编译警告数、`libkvcache_pm.so` 导出符号数。
2. **性能回归表**：实测 QPS / Extents/s / P50 / P99 与本手册参考基线的对比。
3. **高可用验证表**：每项 HA 用例的 `OK / Errors / duplicates / max_ok_gap / PASS or FAIL`。
4. **清理复检证明**：三机 `procs: CLEAN` 与 `iptables: CLEAN` 实测输出。

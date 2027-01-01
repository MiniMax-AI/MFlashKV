# KVCache Pool Manager (PM)

基于裸 RDMA 与 Protobuf 规约的高性能资源池管理服务。

相关文档：
- 架构设计：[docs/raft-design.md](docs/raft-design.md)
- 性能与高可用实测数据：[docs/benchmark-and-ha-report.md](docs/benchmark-and-ha-report.md)
- [Rust 与 C RDMA 后端的三机性能及可用性对比（英文）](docs/rdma-backends.md)
- Agent 自动化验证手册：[docs/agent-verification-guide.md](docs/agent-verification-guide.md)

## 编译

需要 Rust 工具链（`cargo`）、`protoc` 与 C++17 编译器：

```bash
cd poolmanager
make -j

# Linux 开启原生 libibverbs RDMA 支持（同时编译 Raft 内部 + 客户端业务口 RDMA）
cargo build --release -p pm-server -p kvcache-pm --features pm-server/rdma,kvcache-pm/rdma
g++ -O3 -std=c++17 -pthread -I client/include client/bench/bench_ffi.cc \
  target/release/libkvcache_pm.a -libverbs -ldl -lm -o build/bench_ffi
```

构建产物：
- `target/release/pm_server`：Rust PM 服务端可执行文件
- `target/release/libkvcache_pm.so`（macOS 为 `.dylib`）与 `libkvcache_pm.a`：仅导出 `pm_*` C ABI 的客户端库
- `build/bench_ffi`：静态链接 `libkvcache_pm.a` 的单文件 C++17 压测客户端（跨机器拷贝即跑，无需配 `LD_LIBRARY_PATH`）
- `build/bench_ffi_shared`：动态链接版本的 C++17 压测客户端

## 业务接口与性能测试

`BatchAllocExtents` 固定等待多数派提交，按 `owner_id` 隔离归属和租约。分配性能测试仍使用默认 `--workload alloc`。

在同一个 PM 上比较两种心跳，以相同的线程数、连接数和传输分别运行：

```bash
build/bench_ffi --addr "$PM_ADDR" --node-id hb-fast --workload heartbeat-fast --mode sync --threads 1
build/bench_ffi --addr "$PM_ADDR" --node-id hb-strong --workload heartbeat-strong --mode sync --threads 1
```

Fast 心跳读取服务节点的本地拓扑；Strong 心跳由分片 0 Leader 确认多数派后回复。两条路径均不分配、不续租，比较 QPS 和延迟，不使用 Extents/s。服务端没有全局 Fast/Strong 模式开关。

协议演进从当前 [pm.proto](proto/pm.proto) 起算：新增字段使用未使用的字段号；接收端必须能处理旧消息未携带该字段的情况。删除字段时用 `reserved` 保留原号和原名，不复用也不改变现有字段的线类型。此次改动后，请同时重建服务端和 C 客户端，并使用新的空 `--data-dir`；服务端会拒绝打开没有当前格式标记的旧数据目录，不会改写旧 WAL。

## RDMA 同步延迟与吞吐测试

[pm-rdma](rdma/) 提供 RC 和 UD 传输，包含 [Rust verbs 后端](rdma/src/verbs.rs)、[C 后端](rdma/csrc/)及[硬件测试](rdma/tests/rdma_ibverbs.rs)。客户端和服务端直接依赖 pm-rdma。两种后端复用 [pm-proto](proto/) 的帧大小限制和缓冲区。

Rust verbs 构建使用 `--features pm-server/rdma-ibverbs,kvcache-pm/rdma-ibverbs`，C verbs 构建使用上面的 `rdma` 特性。分别构建并重新链接 bench_ffi，避免复用另一后端的静态库。

- Raft 使用 RDMA 时，提交任务在独立的 Raft 运行时执行。该运行时最多使用 6 个工作线程，每 7 次调度检查一次全局队列，以处理 CQ 线程提交的任务。每个节点默认对每个对端建立一条出向 RC 连接，分片共享连接。可以用 `--raft-rdma-stripes 2` 将分片分散到两条连接。每增加一条连接，两端各增加一个 CQ 轮询线程。大消息和小消息相互阻塞时应实测更多连接。
- 对同步单请求，可将默认窗口与服务端 `--rdma-poll-us 130` 做对照，同时设置客户端 `rdma://...?...&poll_us=130` 或 `PM_RDMA_POLL_US=130`。默认仍为 50 μs。延长轮询会占用额外 CPU，设为 0 切换到事件等待。压测时客户端和服务端应使用一致的窗口。
- 多个分片同时生成快照时，可用 `--snapshot-builders 2` 限制每个节点同时复制和编码的快照数。默认 0，按分片数提供名额。排队发生在读取状态前，等待时不占用状态锁和阻塞线程。此选项不改变触发快照的日志条数，可能延后快照发布并增加保留日志的峰值。
- `bench_ffi --mode sync --threads 1 --dump-hist sync.hist` 和异步模式都支持导出 1 μs 分桶的直方图。按微秒值累加各轮计数后再算分位数。定速异步测试还需检查目标请求数、失败数及 `PacerStalls`。

### Raft 合批

每个分片独立合批，计数单位是分片请求。一次 64 项分配可以拆到多个分片，每个涉及的分片各收到一条请求。

- 空闲分片的首条请求和以单项请求开头的批次直接收取已到队列的请求，不启动定时器。提交名额全部占用时，等到有空位再补收已到达的请求。
- 多项请求到达时，如果已经有在途提交或队列中已有后续请求，最多主动等待 `--batch-wait-us` 微秒。RDMA 默认使用 `--batch-wait-us auto`，忙时等待上限为 750 μs。传入正整数可替换该上限，规则不变。设为 0 关闭主动等待，这是 TCP 的默认值。第一条进批后开始计时，后来的请求不重置期限。Linux 上每个启用等待的分片复用一个单调时钟 timerfd。
- 收到 16 条就结束主动等待。队列已积压时，一次可收取更多请求，仍受原有 `--batch-size` 上限约束，默认 4096。上限小于 16 时按更小值执行。计时到期的批次不再补入新请求。
- `--batch-inflight` 仍限制每个分片同时提交的批数，默认 2。主动等待预算不包含等待提交名额和 Raft 写入的时间，实际调度可能晚于定时器到期。比较策略时同时检查 `avg_batch`、`raft_commits/s`、客户端尾延迟和是否达到目标 QPS。

### 验证 Rust RDMA 后端

在 Linux 上将下列设备名和 GID 索引替换为当前机器的有效值。硬件测试会在本机创建临时 RC 和 UD 连接，覆盖空闲后唤醒、信用返还、分片重组、共享 QP 接收和对端关闭。

```bash
cargo test --release --locked --workspace --lib --bins \
  --features pm-server/rdma-ibverbs,kvcache-pm/rdma-ibverbs
PM_RDMA_DEV=mlx5_bond_0 PM_RDMA_GID_IDX=3 \
  cargo test --release --locked -p pm-rdma --features rdma-ibverbs \
  --test rdma_ibverbs -- --ignored --nocapture
```

## OpenTelemetry SDK 和 Collector

可选的 `otel` feature 在 [pm-proto](proto/src/otel.rs) 初始化进程内的 Rust SDK 0.31。
客户端和服务端通过 OTLP/HTTP Protobuf 发送到独立的 [Collector](docs/otel-collector.yaml)。
下列命令在 Linux 的 `poolmanager` 目录执行，已用官方 otelcol 0.167.0 验证。

```bash
cargo build --release --locked -p pm-server -p kvcache-pm \
  --features pm-server/rdma-ibverbs,kvcache-pm/rdma-ibverbs,pm-server/otel,kvcache-pm/otel
mkdir -p build
g++ -O3 -std=c++17 -pthread -I client/include client/bench/bench_ffi.cc \
  target/release/libkvcache_pm.a -libverbs -ldl -lm -o build/bench_ffi
export PM_TRACE_FILE="$(mktemp /tmp/pm-traces.XXXXXXXX)"
echo "$PM_TRACE_FILE"
otelcol validate --config=docs/otel-collector.yaml
otelcol --config=docs/otel-collector.yaml
```

在同机另一个终端，给参与测试的 pm_server 和 bench_ffi 设置以下环境变量并按原参数启动。
切换到 C 后端对照时，将构建命令中的两处 `rdma-ibverbs` 改为 `rdma`，并重新链接客户端。

```bash
export OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=http://127.0.0.1:24618/v1/traces
export PM_OTEL_SAMPLE_EVERY=1024 PM_OTEL_SLOW_US=5000 PM_OTEL_SLOW_EVERY=8
```

- 每次操作结束后再决定是否构造 span。默认普通操作抽取约 1/2048，耗时至少 5 ms 的操作约 1/16，快照全采。两个 EVERY 值各自设 1 全采，0 停采该类。采样数据不直接用于计算总体分位数。
- `pm.ffi` 标注异步调用的提交、开始运行和结果组装。`pm.client.batch` 的子 span `pm.ud.last` 只记录批次任务最后观察到响应的 UD 调用。delivered 是 reactor 交付 oneshot 的时间，结束是任务取回响应的时间。`pm.retransmits` 计入该调用内的超时重发。
- `pm.server.alloc` 覆盖 strong 快路径到响应入队。`pm.commit` 独立记录批次首条排队、收集完成、获得提交名额、命令准备、Raft 返回和回调。`pm.append_rpc` 是 AppendEntries 整体耗时，`pm.rc.wait` 和 `pm.rc.replica` 分别观察 RC 调用方等待和副本调度处理。`pm.apply` 和 `pm.snapshot` 记录锁等待及操作耗时。`pm.snapshot.queue` 单独记录等待快照名额的时间。
- 通过节点、分片和时间窗口分析这些独立 trace。没有修改协议或在 Raft 合批时传递请求上下文。跨进程重叠只表示相关性。时间分析需要同步时钟。
- 不设置 traces endpoint 时不创建 provider。正式性能比较请关闭编译特性。SDK 异步批量发送，队列满或进程被强制终止可能丢弃数据。压测结束后先留出导出时间，再停止服务端和 Collector。文件包含多条 OTLP JSON，按行读取。

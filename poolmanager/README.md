# KVCache Pool Manager (PM)

基于裸 RDMA 与 Protobuf 规约的高性能资源池管理服务。

相关文档：
- 架构设计：[docs/raft-design.md](docs/raft-design.md)
- 性能与高可用实测数据：[docs/benchmark-and-ha-report.md](docs/benchmark-and-ha-report.md)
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


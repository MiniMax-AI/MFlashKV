# MFlashKV

[![License: MIT](https://img.shields.io/badge/License-MIT-007EC6.svg)](LICENSE)
[![Paper: PDF](https://img.shields.io/badge/Paper-PDF-B45309.svg)](docs/MFlashKV-MiniMax.pdf)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C.svg?logo=cplusplus&logoColor=white)](Makefile)
[![CUDA: SM80+](https://img.shields.io/badge/CUDA-SM80%2B-4C7100.svg?logo=nvidia&logoColor=76B900)](#build)
[![AMD HIP](https://img.shields.io/badge/AMD-HIP-ED1C24.svg?logo=amd&logoColor=white)](#hip)
[![MUSA: mp_31](https://img.shields.io/badge/MUSA-mp__31-6741A5.svg)](#musa)
[![Ascend: 950 AIV](https://img.shields.io/badge/Ascend-950_AIV-CF0A2C.svg?logo=huawei&logoColor=white)](#ascend)
[![NVMe: 4 KiB](https://img.shields.io/badge/NVMe-4_KiB-6F42C1.svg)](API_IOLINK.md)

[Read the paper (PDF)](docs/MFlashKV-MiniMax.pdf)

MFlashKV lets accelerator kernels read and write 4 KiB blocks on an NVMe SSD. Each IoLink owns one NVMe I/O queue pair. Applications group requests by link and enqueue two stages on a native stream. The accelerator issues the first wave during submit and drains the batch during finish. The Linux target exports queues, data slots and doorbells.

| Initiator | Data path | Public API |
|---|---|---|
| [NVIDIA CUDA](#cuda) | CUDA kernels drive local NVMe queues directly or use DOCA GPUNetIO for RoCEv2. | [io.hpp](include/mflashkv/io.hpp) |
| [AMD HIP](#hip) | HIP kernels drive local NVMe queues directly or use [ROCm XIO](https://github.com/ROCm/rocm-xio) for RoCEv2. | [io.hpp](include/mflashkv/io.hpp) |
| [Moore Threads MUSA](#musa) | A GPU kernel drives an mlx5 RoCEv2 RC queue pair directly. | [io.hpp](include/mflashkv/io.hpp) |
| [Ascend 950 AIV](#ascend) | An AIV drives a dedicated UDMA queue to segments exported by a local CPU URMA endpoint. | [ascend.hpp](include/mflashkv/ascend.hpp) |

The application owns the payload memory and chooses the link for each request. All backends share the [batch descriptors](include/mflashkv/batch.hpp). CUDA, HIP and MUSA use the same C++ API in `mflashkv`. Ascend provides its URMA API in `mflashkv::ascend`. [API and ownership](API_IOLINK.md) · [Transport design](DESIGN.md)

## 🔥 News

- **[2026/12/15]** Added [Moore Threads MUSA support](#musa) for GPU-initiated NVMe reads and writes over RoCEv2.
- **[2026/12/15]** Added [AMD HIP support](#hip) for GPU-initiated NVMe reads and writes over RoCEv2 via [ROCm XIO](https://github.com/ROCm/rocm-xio).
- **[2026/12/14]** Released [PureLRU](#cuda-purelru), a standalone, high-performance LRU cache manager for GPUs.
- **[2026/12/10]** Added [GPU-initiated local NVMe I/O](#local-ssd) for NVIDIA GPUs without an RDMA NIC.
- **[2026/12/06]** Open-sourced MFlashKV with support for [NVIDIA CUDA over RoCEv2](#cuda) and [Ascend AIV over UDMA](#ascend).

## SSD access while the target module is active

The `mflashkv_target.ko` kernel module runs on the SSD host and exposes `/dev/mflashkv_target`.

- **Exclusive (default)** takes control of the selected NVMe controller and creates I/O queues for the initiator. All NVMe vendors are allowed by default. Use [`vendor_ids`](target/README.md#exclusive-controller-parameters) to restrict the allowed vendors. Before takeover, unmount filesystems, disable swap and stop I/O to all its namespaces. Unbinding the native `nvme` driver removes Linux block-device access to the entire controller.
- **[Shared (experimental)](#shared-local-ssd)** keeps `nvme` bound. CUDA Local borrows its poll queues and reserves one dedicated NVMe partition for raw I/O. Linux continues to serve other partitions through interrupt queues.

**Exclusive takeover preserves the data on the SSD.** Module startup and shutdown reinitialize the controller and its in-memory queues without formatting or erasing the media. After a read-only session, stop the target, unload the module and rebind the native driver. Linux can then rediscover the original partitions and mount any previously intact filesystems.

**A write overwrites the selected block.** The `write` example bypasses the filesystem. Block zero is the start of namespace 1 in Exclusive mode and the start of the selected partition in Shared mode. Writes can destroy file contents, partition tables or filesystem metadata. Use only disposable storage. [Target configuration](target/README.md)

## Build

Run `make` to list the available targets. Each initiator target builds its library and both block I/O examples using its own SDK.

| Component | Requirements | Command |
|---|---|---|
| [CUDA PureLRU](#cuda-purelru) | C++17, CUDA Toolkit 12.2 or later, Hopper or newer GPU | `make -j lru-cuda` |
| CUDA local | Linux x86-64, Ampere or newer GPU, C++17, CUDA Toolkit 12.2 or later, GPU access to the SSD doorbell | `make -j cuda-local DEPTH=256` |
| CUDA host DRAM | Linux x86-64, GPU that can map host memory, C++17, CUDA Toolkit 12.2 or later | `make -j cuda-local ARCH=sm_86 DEPTH=256` |
| CUDA with RoCE | Linux x86-64, Ampere or newer GPU, RoCEv2 NIC supported by DOCA GPUNetIO verbs, C++17, CUDA Toolkit 12.2 or later, DOCA 3.4, libibverbs and libmlx5 development files, and GPUDirect RDMA peer-memory support for GPU buffer registration | `make -j cuda DEPTH=256` |
| HIP local | Linux x86-64, AMD GPU with ROCm and `hipcc`, C++17, GPU access to the SSD doorbell | `make -j hip-local DEPTH=256` |
| HIP with RoCE | Linux x86-64, AMD GPU with ROCm and `hipcc`, C++17, a built [ROCm/rocm-xio](https://github.com/ROCm/rocm-xio) tree with the RDMA provider for the local RoCEv2 NIC, and DMA-BUF export of GPU memory for NIC registration | `make -j hip XIO=$ROCM_XIO DEPTH=256` |
| MUSA initiator | Linux x86-64, MTT S5000 (`mp_31`), MUSA Toolkit with `mcc`, C++17, mlx5 RoCEv2, libibverbs and libmlx5 development files, GPU memory registration (peer memory or DMA-BUF), and GPU mapping of the mlx5 doorbell | `make -j musa DEPTH=256` |
| Ascend initiator | Linux AArch64, Ascend 950 AIV, UDMA, CANN with Bisheng, matching ACLSHMEM source and library, HCCP headers, libRA and liburma | `make -j ascend` |
| SSD target | Kernel build tree matching the running kernel. For verbs, use OFED headers (default) or pass `OFED=` to use the kernel's RDMA headers. URMA requires UBCORE. | `make target TRANSPORT=verbs` / `make target TRANSPORT=urma` / `make target TRANSPORT=local` |
| CUDA HBM target | Verbs or local target requirements plus the CUDA Toolkit | `make target-hbm` |
| HIP HBM target | Verbs or local target requirements plus ROCm, `hipcc` and the HSA runtime | `make target-hbm-hip` |

For a GPU application, include `<mflashkv/io.hpp>` and link one GPU transport library. The Makefiles select the backend for the library and examples. External callers must use the [same backend and queue depth](API_IOLINK.md#gpu-transport) and rebuild against the new header.

## CUDA PureLRU

[PureLRU](include/mflashkv/lru.hpp) is a standalone, high-performance LRU cache manager for GPU workloads. It tracks integer keys and physical slots on the GPU. The application owns the data and decides how to fill misses. The library builds independently of the NVMe target, network stack and inference framework.

```sh
make lru-cuda ARCH=sm_90
```

Include `<mflashkv/lru.hpp>` and link `build/lru/cuda/sm_90/libmflashkv_lru_cuda.a`. The API lives in `mflashkv`.

1. Create an empty pool with `create_lru`. Use `seed_lru` to describe pages already in memory, in order from least to most recently used.
2. Call `access_lru` with distinct keys and a device-side count. One cooperative kernel keeps hits in place, assigns missed keys to the oldest unreferenced slots and updates recency in input order. The same CUDA Graph can replay batches of different sizes.
3. Use the returned slots, miss flags and optional evicted keys to move data. The directory reflects reservations immediately. Order the corresponding fills before consuming the data. Device code can query `lru_view` without updating recency.
4. Finish outstanding work and retire graphs that reference the pool before calling `destroy_lru`.

## Examples

Run commands from the repository root. Each example uses target index 0, queue ID 1 and a zero-based 4 KiB block number. Confirm that `getconf PAGESIZE` reports 4096 on the SSD host. Run `target_ctl` with `CAP_SYS_RAWIO` and access to `/dev/mflashkv_target`. Use a fresh, private directory for endpoint files, which contain access keys.

**Exclusive setup only** — verify `SSD_BDF` and `SSD_SERIAL`, then unbind the offline controller from its native driver and prevent automatic rebinding. For [Shared](#shared-local-ssd), leave the driver bound.

### CUDA

The [read](examples/cuda/read.cc) and [write](examples/cuda/write.cc) examples run a CUDA Graph. The commands below use a remote verbs target. For an SSD on the GPU host, see [Local SSD](#local-ssd).

1. On the initiator, build the examples. `ARCH` defaults to `sm_90`. The default architecture and `DEPTH=256` put `libmflashkv_cuda.a`, `read` and `write` in `build/cuda/sm_90/d256/`. For Ampere or Ada, set `ARCH` to match the GPU (e.g. `sm_80` for A100 or `sm_89` for L40S). For a space-separated list of architectures, the build generates native code for each and joins their names with `+` in the output path. PTX targets the first architecture, with a minimum of `compute_90` to preserve TMA and native DMA write ordering on Hopper and newer GPUs. `DEPTH` selects the maximum queue depth (256, 512, 1024 or 2048, default 2048). Build callers with the same `MFLASHKV_IO_DEPTH`.

   ```sh
   ARCH=sm_90  # sm_80 for A100, sm_89 for L40S
   make -j cuda ARCH="$ARCH" DEPTH=256
   ```

   With `BUILD=DIR`, `make cuda` writes its library and examples to `DIR`, and `make cuda-local` writes them to `DIR/cuda-local`.

2. On the SSD host, load the DRAM-backed target with its local HCA and RoCEv2 GID index. Export the endpoint and copy it to `$RUN_DIRECTORY/target.bin` on the initiator. For an HBM-backed target, follow the [HBM setup](target/README.md#verbs-target-with-hbm).

   ```sh
   make target TRANSPORT=verbs
   sudo insmod target/mflashkv_target.ko bdfs="$SSD_BDF" serials="$SSD_SERIAL" \
       hca="$TARGET_HCA" gid_index="$TARGET_GID_INDEX" queue_count=1 queue_depth=256
   target/target_ctl prepare 0 1 "$RUN_DIRECTORY/target.bin"
   ```

3. On the initiator, use its local GPU, HCA and GID index. Choose one command per connection. A read saves the block to `$RUN_DIRECTORY/block.bin`. A write overwrites the selected block with exactly 4096 bytes from `$INPUT_FILE`.

   ```sh
   "build/cuda/$ARCH/d256/read" "$RUN_DIRECTORY" "$GPU" "$HCA" "$GID_INDEX" "$BLOCK"
   ```

   ```sh
   "build/cuda/$ARCH/d256/write" "$RUN_DIRECTORY" "$GPU" "$HCA" "$GID_INDEX" "$BLOCK" "$INPUT_FILE"
   ```

4. The program creates `$RUN_DIRECTORY/peer.bin` and waits. Copy the file to the SSD host's run directory, connect the target there, then press Enter on the initiator. The program exits after the transfer completes.

   ```sh
   target/target_ctl connect 0 1 "$RUN_DIRECTORY/peer.bin"
   ```

#### Local SSD

The default target (`TRANSPORT=verbs`) serves local CUDA or HIP links and RoCE links from CUDA, HIP or MUSA on separate QIDs of the same SSD. For example, load it with `queue_count=2` and the RoCE options above, open QID 1 with `mflashkv::open_local_link`, and export QID 2 with `target/target_ctl prepare 0 2 "$RUN_DIRECTORY/target.bin"`. For local access alone, omit the HCA and GID parameters. The commands below also build without RDMA dependencies.

On the GPU host, use the same exclusive SSD setup described above. The target chooses the staging memory. The GPU writes the NVMe SQ and rings the SSD doorbell. For reads, `finish` uses 16 warps to copy staging slots to the requested addresses. Each warp loads a 4 KiB page into shared memory using `cp.async` on Ampere and Ada or TMA on Hopper and newer GPUs.

```sh
ARCH=sm_90  # sm_80 for A100, sm_89 for L40S
make -j cuda-local ARCH="$ARCH" DEPTH=256
make target TRANSPORT=local
sudo insmod target/mflashkv_target.ko bdfs="$SSD_BDF" serials="$SSD_SERIAL" queue_count=1 queue_depth=256
sudo "build/cuda-local/$ARCH/d256/read" --local "$GPU" 0 1 "$BLOCK" output.bin
```

For writes, use `write --local "$GPU" 0 1 "$BLOCK" input.bin`. Slots default to DRAM. For GPU HBM, build with `make target-hbm TRANSPORT=local`, load with `hbm=1`, then run `target/target_hbm "$GPU" 0 1` and wait for `HBM READY`. HBM requires SSD peer DMA. On Ampere and Ada, [HBM reads](API_IOLINK.md#local-ssd) use one extra NVMe read per wave to make incoming writes visible to the GPU. The helper owns the HBM allocation for the session. Close the local links before stopping the target. With DRAM slots, the QID is reusable once the queue resets successfully on close. With HBM, reinitialize the target first.

#### Shared local SSD

Use x86-64 Linux 5.15 or 6.8 with matching kernel headers, `bpftool` and `/sys/kernel/btf/nvme`. Set `nvme.poll_queues=1` at boot for one link per controller, or request more queues for concurrent links. This setting applies to all controllers using the driver. Leave `nvme.io_queue_depth` at its default of 1024. See [Shared requirements](target/README.md#shared-mode) before setup.

Set `CACHE_DEVICE` to an existing, unused NVMe partition such as `/dev/nvme0n1p2` with a 4 KiB-aligned start. The target rejects whole devices and leaves the partition table unchanged. Keep `nvme` loaded and stop other polling clients on the controller.

Shared uses DRAM slots and the existing CUDA Local API. The example takes a partition-relative 4 KiB block number. Target index 0, QID 1 selects the first poll queue. The query reports the available queue count, native QID, NSID and depth.

```sh
ARCH=sm_90  # sm_80 for A100, sm_89 for L40S
make -j cuda-local ARCH="$ARCH" DEPTH=1024
make target TRANSPORT=local SHARED=1
sudo insmod target/mflashkv_target.ko shared="${CACHE_DEVICE:?}"
sudo target/target_ctl query 0 1
sudo "build/cuda-local/$ARCH/d1024/read" --local "$GPU" 0 1 "$BLOCK" output.bin
sudo target/target_ctl stop 0
sudo rmmod mflashkv_target
```

Close all links before STOP. It restores Linux polling. Controller reset and recovery from an abandoned queue are unsupported.

#### Host DRAM

`mflashkv::open_host_memory_link` serves an `IoLink` from a 16-byte-aligned host buffer of `block_count` blocks instead of an SSD. It needs no target module or SSD, so it also runs on GPUs older than Ampere. Set `ARCH` to the GPU, for example `sm_75` for T4 or `sm_86` for A10 and RTX 30 series. Pinned or pageable memory works. Memory already pinned by the application, such as a view into a pinned PyTorch tensor, is used in place and stays pinned. Pageable memory is registered with `cudaHostRegister` and unregistered by `close_link`. The same `IoBatch` graphs work unchanged. `finish` copies each request's page between DRAM and the request address over PCIe, one warp per page, and rejects a batch with an out-of-range block with `IoCode::NotCompleted`. Use it for development and CI without an SSD, or as a DRAM tier in front of the SSD.

The [host_memory](examples/cuda/host_memory.cc) example checks reads, unaligned destinations, writes and out-of-range rejection, then compares batched read latency against copying the block IDs to the CPU, gathering on the CPU and sending one H2D copy.

```sh
make -j cuda-local ARCH=sm_86 DEPTH=256
build/cuda-local/sm_86/d256/host_memory "$GPU" [BLOCKS [BATCH [ITERATIONS]]]
```

The separate GPU-selector example exercises requests generated on the GPU
inside the same captured graph as submit/finish. It replays the graph 1,000
times with counts of 0, 1, 8, 64 and 512, verifying selected page contents and
unchanged output beyond the active count. This is a correctness test, not
a latency or inference benchmark.

```sh
build/cuda-local/sm_86/d256/host_memory_gpu_selector
```

### HIP

#### Local NVMe

HIP Local supports Exclusive mode with DRAM or HBM staging. Follow the [Exclusive setup](#examples) on the GPU host. The local-only build needs neither rocm-xio nor an RDMA NIC.

```sh
ARCH=gfx950  # select the architecture of your GPU
make -j hip-local ARCH="$ARCH" DEPTH=256
make target TRANSPORT=local
sudo insmod target/mflashkv_target.ko bdfs="$SSD_BDF" serials="$SSD_SERIAL" queue_count=1 queue_depth=256
sudo "build/hip-local/$ARCH/d256/read" --local "$GPU" 0 1 "$BLOCK" output.bin
```

For writes, use `write --local "$GPU" 0 1 "$BLOCK" input.bin` with a 4096-byte input file. With DRAM staging, closing a link makes its QID reusable once the queue resets successfully.

For HBM staging, build with `make target-hbm-hip TRANSPORT=local` and load the module with `hbm=1`. Start the fine-grained HBM owner in a separate terminal and wait for `HBM READY`.

```sh
sudo env HSA_FORCE_FINE_GRAIN_PCIE=1 target/target_hbm_hip "$GPU" 0 1
```

Use the same GPU for the owner and the local link. Close the link before [stopping the target](#restore-an-exclusive-ssd). Reinitialize the target before reusing an HBM QID. See [HIP memory requirements](API_IOLINK.md#hip).

#### RoCE

The [read](examples/hip/read.cc) and [write](examples/hip/write.cc) examples use the same remote verbs target as CUDA. The SSD host requires an `mlx5` NIC. On the initiator, the [HIP backend](https://github.com/MiniMax-AI/MFlashKV/pull/8) was tested with `mlx5` on hardware and `ionic` in emulation.

1. On the initiator, build rocm-xio with the provider for the local NIC. We recommend [`0a7c944`](https://github.com/ROCm/rocm-xio/commit/0a7c94415e6a3f0b6097eda15008c25eb831a473) or later. This revision includes the `mlx5` fix and fetches NVMe headers from Linux v6.11 by default. Set `ROCM_XIO` to the root of the built tree. `XIO` defaults to `~/rocm-xio` and the provider defines are read from its `build/CMakeCache.txt`. `ARCH` defaults to `native` and takes a space-separated list of GPU architectures. The defaults and `DEPTH=256` put `libmflashkv_hip.a`, `read` and `write` in `build/hip/native/d256/`.

   ```sh
   make -j hip XIO="$ROCM_XIO" DEPTH=256
   ```

2. On the SSD host, prepare the verbs target as in step 2 of the [CUDA](#cuda) example and copy its endpoint to `$RUN_DIRECTORY/target.bin` on the initiator.

3. On the initiator, use its local GPU and HCA. rocm-xio selects the RoCEv2 GID on port 1 of that HCA. Choose one command per connection.

   ```sh
   build/hip/native/d256/read "$RUN_DIRECTORY" "$GPU" "$HCA" "$BLOCK"
   ```

   ```sh
   build/hip/native/d256/write "$RUN_DIRECTORY" "$GPU" "$HCA" "$BLOCK" "$INPUT_FILE"
   ```

4. Exchange `$RUN_DIRECTORY/peer.bin` and connect the target as in step 4 of the CUDA example, then press Enter on the initiator.

### MUSA

The [read](examples/musa/read.cc) and [write](examples/musa/write.cc) examples use an MTT S5000 (`mp_31`) and mlx5 RoCEv2 with the same DRAM-backed verbs target as CUDA.

1. Build the library and examples. Set `MUSA` if the toolkit is not installed at `/usr/local/musa`.

   ```sh
   make -j musa DEPTH=256
   ```

2. Prepare the target and copy `target.bin` as in step 2 of the CUDA RoCE example.

3. Choose one command per connection. A read saves `$RUN_DIRECTORY/block.bin`. A write overwrites the selected block with exactly 4096 bytes from `$INPUT_FILE`.

   ```sh
   build/musa/mp_31/d256/read "$RUN_DIRECTORY" "$GPU" "$HCA" "$GID_INDEX" "$BLOCK"
   ```

   ```sh
   build/musa/mp_31/d256/write "$RUN_DIRECTORY" "$GPU" "$HCA" "$GID_INDEX" "$BLOCK" "$INPUT_FILE"
   ```

4. Exchange `$RUN_DIRECTORY/peer.bin` and connect the target as in step 4 of the CUDA example, then press Enter on the initiator.

### Ascend

The [read](examples/ascend/read.cc) and [write](examples/ascend/write.cc) examples use AIV/UDMA and a DRAM-backed target on the same host. They run two ACLSHMEM ranks on distinct ACL device ordinals. Rank 0 (`DEVICE`) owns the link. Rank 1 (`PEER_DEVICE`) participates in symmetric allocation and runtime setup and teardown.

1. In Bash, load CANN and build `libmflashkv_ascend.so`, `read` and `write` in `build/ascend/`. Use ACLSHMEM headers from the source revision used to build the installed library. The build has been verified with CANN 9.2.0 and HCCP headers from hcomm 9.2.2.

   ```bash
   source /path/to/cann/set_env.sh
   export SHMEM_SRC=/path/to/shmem  # checkout containing src/device/gm2gm/engine/shmemi_device_udma.h
   export SHMEM_PREFIX="$SHMEM_SRC/install/shmem"  # or the prefix containing lib/libshmem.so
   export HCCP_INCLUDE=/path/to/hcomm/src/base_comm/resources/hccp/inc/network  # hcomm tag v9.2.2
   export LD_LIBRARY_PATH="$SHMEM_PREFIX/lib:$LD_LIBRARY_PATH"
   make -j ascend
   ```

   Follow the [ACLSHMEM source build guide](https://github.com/hicann/shmem/blob/master/docs/quickstart_en.md) for Ascend 950. Only the [HCCP headers](https://github.com/hicann/hcomm/tree/v9.2.2/src/base_comm/resources/hccp/inc/network) (`hccp_ctx.h`, `hccp_async.h`, `hccp_async_ctx.h`) come from hcomm; `libra.so` comes from CANN. To check these paths without compiling, run `make -C src/ascend check-deps`. Passing this check does not verify hardware support or version compatibility.

2. Build the UDMA target and load it with the CPU URMA device (`CPU_UDMA`) and its EID (`CPU_EID`). The backend uses depth 256. Set `ENDPOINT` to a new file path in the private run directory. The initiator needs read access to this file.

   ```sh
   make target TRANSPORT=urma
   sudo insmod target/mflashkv_target.ko bdfs="$SSD_BDF" serials="$SSD_SERIAL" \
       hca="$CPU_UDMA" urma_eid="$CPU_EID" queue_count=1 queue_depth=256
   target/target_ctl prepare-urma 0 1 "$ENDPOINT"
   ```

3. Set `PHYSICAL_DEVICE` to the HCCP device ID for rank 0 and `NPU_EID` to its source EID in IPv6 text form. Set `BLOCK` to the decimal block number. Both ranks use the same free bootstrap port and endpoint.

   ```bash
   export SHMEM_UID_SESSION_ID=127.0.0.1:49001
   run_block() {
       local exe="$1" file="$2" peer rc=0
       local args=("tcp://$SHMEM_UID_SESSION_ID" "$ENDPOINT" "$CPU_UDMA"
                   "$PHYSICAL_DEVICE" "$NPU_EID" "$BLOCK" "$file")
       "$exe" 1 "$PEER_DEVICE" "${args[@]}" &
       peer=$!
       "$exe" 0 "$DEVICE" "${args[@]}" || rc=$?
       wait "$peer" || return $?
       return "$rc"
   }
   ```

4. Choose one command per freshly prepared queue. A read creates or replaces `output.bin` after successful completion. A write overwrites the selected block with the 4096 bytes in `input.bin`. Before reusing the queue, stop and reinitialize the target and prepare a fresh endpoint file. Choose a free port in `SHMEM_UID_SESSION_ID` for each new pair of ranks.

   ```bash
   run_block build/ascend/read output.bin
   ```

   ```bash
   run_block build/ascend/write input.bin
   ```

### Restore an exclusive SSD

After the initiator exits, run `target/target_ctl stop 0` on the SSD host. Once STOP succeeds, wait for any HBM owner to exit, unload `mflashkv_target`, rebind the native NVMe driver and verify the device identity. If STOP fails, keep the module and its active memory in place, resolve the error and retry.

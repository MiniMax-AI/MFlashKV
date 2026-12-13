# MFlashKV

[![License: MIT](https://img.shields.io/badge/License-MIT-007EC6.svg)](LICENSE)
[![Paper: PDF](https://img.shields.io/badge/Paper-PDF-B45309.svg)](docs/MFlashKV-MiniMax.pdf)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C.svg?logo=cplusplus&logoColor=white)](Makefile)
[![CUDA: SM90+](https://img.shields.io/badge/CUDA-SM90%2B-4C7100.svg?logo=nvidia&logoColor=76B900)](#build)
[![Ascend: 950 AIV](https://img.shields.io/badge/Ascend-950_AIV-CF0A2C.svg?logo=huawei&logoColor=white)](#ascend)
[![NVMe: 4 KiB](https://img.shields.io/badge/NVMe-4_KiB-6F42C1.svg)](API_IOLINK.md)

[Read the paper (PDF)](docs/MFlashKV-MiniMax.pdf)

MFlashKV lets accelerator kernels read and write 4 KiB blocks on an NVMe SSD. Each IoLink owns one NVMe I/O queue pair. Applications group requests by link and enqueue two stages on a native stream. The accelerator issues the first wave during submit and drains the batch during finish. The Linux target exports queues, data slots and doorbells.

| Initiator | Data path | Public headers |
|---|---|---|
| [NVIDIA CUDA](#cuda) | A GPU warp drives a local NVMe queue or a RoCEv2 RC queue pair through DOCA GPUNetIO. | [Batch descriptors](include/mflashkv/batch.hpp), [CUDA API](include/mflashkv/cuda.hpp) |
| [Ascend 950 AIV](#ascend) | An AIV drives a dedicated UDMA queue to segments exported by a local CPU URMA endpoint. | [Batch descriptors](include/mflashkv/batch.hpp), [Ascend API](include/mflashkv/ascend.hpp) |

The application owns payload memory and chooses the link for each request. Both backends accept the same descriptor array, device-side request counts and per-request status layout. Shared descriptors live in `mflashkv`. The `mflashkv::cuda` and `mflashkv::ascend` APIs supply connection setup and kernel launch on their native streams. [API and ownership](API_IOLINK.md) · [Transport design](DESIGN.md)

## SSD access while the target module is active

The `mflashkv_target.ko` kernel module runs on the SSD host and exposes `/dev/mflashkv_target`.

- **Exclusive (default)** takes control of the selected NVMe controller and creates I/O queues for the initiator. Before takeover, unmount filesystems, disable swap and stop I/O to all its namespaces. Unbinding the native `nvme` driver removes Linux block-device access to the entire controller.
- **[Shared (experimental)](#shared-local-ssd)** keeps `nvme` bound. CUDA Local borrows its poll queues and reserves one dedicated NVMe partition for raw I/O. Linux continues to serve other partitions through interrupt queues.

**Exclusive takeover preserves the data on the SSD.** Module startup and shutdown reinitialize the controller and its in-memory queues without formatting or erasing the media. After a read-only session, stop the target, unload the module and rebind the native driver. Linux can then rediscover the original partitions and mount any previously intact filesystems.

**A write overwrites the selected block.** The `write` example bypasses the filesystem. Block zero is the start of namespace 1 in Exclusive mode and the start of the selected partition in Shared mode. Writes can destroy file contents, partition tables or filesystem metadata. Use only disposable storage. [Target configuration](target/README.md)

## Build

Run `make` to list the available targets. Each initiator target builds its library and both block I/O examples using its own SDK.

| Component | Requirements | Command |
|---|---|---|
| [CUDA PureLRU](#cuda-purelru) | C++17, CUDA Toolkit 12.2 or later, Hopper or newer GPU | `make -j lru-cuda` |
| CUDA local | Linux x86-64, Hopper or newer GPU, C++17, CUDA Toolkit 12.2 or later, GPU access to the SSD doorbell | `make -j cuda-local DEPTH=256` |
| CUDA with RoCE | Linux x86-64, Hopper or newer GPU, RoCEv2 NIC supported by DOCA GPUNetIO verbs, C++17, CUDA Toolkit 12.2 or later, DOCA 3.4, libibverbs and libmlx5 development files, and GPUDirect RDMA peer-memory support for GPU buffer registration | `make -j cuda DEPTH=256` |
| Ascend initiator | Linux AArch64, Ascend 950 AIV, UDMA, CANN with Bisheng, matching ACLSHMEM source and library, HCCP headers, libRA and liburma | `make -j ascend` |
| SSD target | Kernel build tree matching the running kernel, OFED for verbs or UBCORE for URMA (local uses the kernel headers) | `make target TRANSPORT=verbs` / `make target TRANSPORT=urma` / `make target TRANSPORT=local` |
| CUDA HBM target | Verbs or local target requirements plus the CUDA Toolkit | `make target-hbm` |

## CUDA PureLRU

[PureLRU](include/mflashkv/lru/cuda.hpp) is a standalone, high-performance LRU cache manager for GPU workloads. It tracks integer keys and physical slots on the GPU. The application owns the data and decides how to fill misses. The library builds independently of the NVMe target, network stack and inference framework.

```sh
make lru-cuda ARCH=sm_90
```

Include `<mflashkv/lru/cuda.hpp>` and link `build/lru/cuda/sm_90/libmflashkv_lru_cuda.a`. The API lives in `mflashkv::cuda`.

1. Create an empty pool with `create_lru`. Use `seed_lru` to describe pages already in memory, in order from least to most recently used.
2. Call `access_lru` with distinct keys and a device-side count. One cooperative kernel keeps hits in place, assigns missed keys to the oldest unreferenced slots and updates recency in input order. The same CUDA Graph can replay batches of different sizes.
3. Use the returned slots, miss flags and optional evicted keys to move data. The directory reflects reservations immediately. Order the corresponding fills before consuming the data. Device code can query `lru_view` without updating recency.
4. Finish outstanding work and retire graphs that reference the pool before calling `destroy_lru`.

## Examples

Run commands from the repository root. Each example uses target index 0, queue ID 1 and a zero-based 4 KiB block number. Confirm that `getconf PAGESIZE` reports 4096 on the SSD host. Run `target_ctl` with `CAP_SYS_RAWIO` and access to `/dev/mflashkv_target`. Use a fresh, private directory for endpoint files, which contain access keys.

**Exclusive setup only** — verify `SSD_BDF` and `SSD_SERIAL`, then unbind the offline controller from its native driver and prevent automatic rebinding. For [Shared](#shared-local-ssd), leave the driver bound.

### CUDA

The [read](examples/cuda/read.cc) and [write](examples/cuda/write.cc) examples run a CUDA Graph. The commands below use a remote verbs target. For an SSD on the GPU host, see [Local SSD](#local-ssd).

1. On the initiator, build the examples. `ARCH` defaults to `sm_90`. The default architecture and `DEPTH=256` put `libmflashkv_cuda.a`, `read` and `write` in `build/cuda/sm_90/d256/`. A space-separated list builds native code for each architecture and PTX for the first. `DEPTH` selects the maximum queue depth (256, 512, 1024 or 2048, default 2048). Build callers with the same `MFLASHKV_IO_DEPTH`.

   ```sh
   make -j cuda DEPTH=256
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
   build/cuda/sm_90/d256/read "$RUN_DIRECTORY" "$GPU" "$HCA" "$GID_INDEX" "$BLOCK"
   ```

   ```sh
   build/cuda/sm_90/d256/write "$RUN_DIRECTORY" "$GPU" "$HCA" "$GID_INDEX" "$BLOCK" "$INPUT_FILE"
   ```

4. The program creates `$RUN_DIRECTORY/peer.bin` and waits. Copy the file to the SSD host's run directory, connect the target there, then press Enter on the initiator. The program exits after the transfer completes.

   ```sh
   target/target_ctl connect 0 1 "$RUN_DIRECTORY/peer.bin"
   ```

#### Local SSD

The default CUDA target (`TRANSPORT=verbs`) serves local and RoCE links on separate QIDs of the same SSD. For example, load it with `queue_count=2` and the RoCE options above, open QID 1 with `cuda::open_local_link`, and export QID 2 with `target/target_ctl prepare 0 2 "$RUN_DIRECTORY/target.bin"`. For local access alone, omit the HCA and GID parameters. The commands below also build without RDMA dependencies.

On the GPU host, use the same exclusive SSD setup described above. The target chooses the staging memory. The GPU writes the NVMe SQ and rings the SSD doorbell. By default, `finish` takes a CQ snapshot, loads the wave's staging slots into shared memory with Hopper TMA, and scatters the pages to their request addresses using 16 warps. If the snapshot is incomplete, the next pass copies only the slots still awaiting a completion.

```sh
make -j cuda-local DEPTH=256
make target TRANSPORT=local
sudo insmod target/mflashkv_target.ko bdfs="$SSD_BDF" serials="$SSD_SERIAL" queue_count=1 queue_depth=256
sudo build/cuda-local/sm_90/d256/read --local "$GPU" 0 1 "$BLOCK" output.bin
```

For writes, use `write --local "$GPU" 0 1 "$BLOCK" input.bin` on a fresh QID. Slots default to DRAM. For GPU HBM, build with `make target-hbm TRANSPORT=local`, load with `hbm=1`, then run `target/target_hbm "$GPU" 0 1` and wait for `HBM READY`. HBM requires SSD peer DMA and GPU ordering of incoming writes. The helper owns the HBM allocation for the session. Close the local links before stopping the target. A closed QID becomes available again when the target is reinitialized.

#### Shared local SSD

Use x86-64 Linux 5.15 or 6.8 with matching kernel headers, `bpftool` and `/sys/kernel/btf/nvme`. Set `nvme.poll_queues=1` at boot for one link per controller, or request more queues for concurrent links. This setting applies to all controllers using the driver. Leave `nvme.io_queue_depth` at its default of 1024. See [Shared requirements](target/README.md#shared-mode) before setup.

Set `CACHE_DEVICE` to an existing, unused NVMe partition such as `/dev/nvme0n1p2` with a 4 KiB-aligned start. The target rejects whole devices and leaves the partition table unchanged. Keep `nvme` loaded and stop other polling clients on the controller.

Shared uses DRAM slots and the existing CUDA Local API. The example takes a partition-relative 4 KiB block number. Target index 0, QID 1 selects the first poll queue. The query reports the available queue count, native QID, NSID and depth.

```sh
make -j cuda-local DEPTH=1024
make target TRANSPORT=local SHARED=1
sudo insmod target/mflashkv_target.ko shared="${CACHE_DEVICE:?}"
sudo target/target_ctl query 0 1
sudo build/cuda-local/sm_90/d1024/read --local "$GPU" 0 1 "$BLOCK" output.bin
sudo target/target_ctl stop 0
sudo rmmod mflashkv_target
```

Close all links before STOP. It restores Linux polling. Controller reset and recovery from an abandoned queue are unsupported.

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

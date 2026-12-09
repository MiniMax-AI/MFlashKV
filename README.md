# MFlashKV

[![License: MIT](https://img.shields.io/badge/License-MIT-007EC6.svg)](LICENSE)
[![Paper: PDF](https://img.shields.io/badge/Paper-PDF-B45309.svg)](docs/MFlashKV-MiniMax.pdf)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C.svg?logo=cplusplus&logoColor=white)](Makefile)
[![CUDA: SM90+](https://img.shields.io/badge/CUDA-SM90%2B-4C7100.svg?logo=nvidia&logoColor=76B900)](#build)
[![Ascend: 950 AIV](https://img.shields.io/badge/Ascend-950_AIV-CF0A2C.svg?logo=huawei&logoColor=white)](#ascend)
[![NVMe: 4 KiB](https://img.shields.io/badge/NVMe-4_KiB-6F42C1.svg)](API_IOLINK.md)

[Read the paper (PDF)](docs/MFlashKV-MiniMax.pdf)

MFlashKV lets accelerator kernels read and write 4 KiB blocks on an NVMe SSD. Each IoLink owns one NVMe I/O queue pair. Applications group requests by link and enqueue two stages on a native stream. The accelerator issues the first wave during submit and drains the batch during finish. The Linux target owns the controller and exports its queues, data slots and doorbells.

| Initiator | Data path | Public headers |
|---|---|---|
| [NVIDIA CUDA](#cuda) | A GPU warp drives a RoCEv2 RC queue pair through DOCA GPUNetIO. | [Batch descriptors](include/mflashkv/batch.hpp), [CUDA API](include/mflashkv/cuda.hpp) |
| [AMD HIP](#hip) | A GPU wavefront drives a RoCEv2 RC queue pair through [ROCm/rocm-xio](https://github.com/ROCm/rocm-xio)'s rdma-ep. | [Batch descriptors](include/mflashkv/batch.hpp), [HIP API](include/mflashkv/hip.hpp) |
| [AMD HIP, local SSD](#hip-with-a-local-ssd) | A GPU wavefront drives an NVMe queue pair on an SSD in the same host through rocm-xio's nvme-ep. No target module or NIC. | [Batch descriptors](include/mflashkv/batch.hpp), [HIP direct API](include/mflashkv/hip_direct.hpp) |
| [Ascend 950 AIV](#ascend) | An AIV drives a dedicated UDMA queue to segments exported by a local CPU URMA endpoint. | [Batch descriptors](include/mflashkv/batch.hpp), [Ascend API](include/mflashkv/ascend.hpp) |

The application owns payload memory and chooses the link for each request. Every backend accepts the same descriptor array, device-side request counts and per-request status layout. Shared descriptors live in `mflashkv`. The `mflashkv::cuda`, `mflashkv::hip`, `mflashkv::hip::direct` and `mflashkv::ascend` APIs supply connection setup and kernel launch on their native streams. [API and ownership](API_IOLINK.md) · [Transport design](DESIGN.md)

## SSD access while the target module is active

The `mflashkv_target.ko` kernel module runs on the SSD host. It takes exclusive control of the selected NVMe controller, creates I/O queues for the initiator and exposes its control interface at `/dev/mflashkv_target`. Before takeover, unmount filesystems, disable swap on the controller and stop I/O to all its namespaces. Once the native `nvme` driver is unbound, Linux loses block-device access to those namespaces and their filesystems.

**Taking over the controller preserves the data on the SSD.** Module startup and shutdown reinitialize the controller and its in-memory queues without formatting or erasing the media. After a read-only session, stop the target, unload the module and rebind the native driver. Linux can then rediscover the original partitions and mount any previously intact filesystems.

**A write overwrites the selected block.** The `write` example bypasses the filesystem and counts 4 KiB blocks from the start of namespace 1. A block can hold file contents, a partition table or filesystem metadata. Overwriting metadata can make the entire filesystem unmountable. Rebinding the driver cannot undo a write. Run the write example on a dedicated offline SSD whose contents you can overwrite. [Target configuration](target/README.md)

## Build

Run `make` to list the available targets. Each initiator target builds its library and both block I/O examples using its own SDK.

| Component | Requirements | Command |
|---|---|---|
| CUDA initiator | Linux x86-64, Hopper or newer GPU, RoCEv2 NIC supported by DOCA GPUNetIO verbs, C++17, CUDA Toolkit, DOCA 3.4, libibverbs and libmlx5 development files, and GPUDirect RDMA peer-memory support for GPU buffer registration | `make -j cuda DEPTH=256` |
| HIP initiator | Linux x86-64, AMD GPU with ROCm and `hipcc`, C++17, a built [ROCm/rocm-xio](https://github.com/ROCm/rocm-xio) tree with the RDMA provider for the local RoCEv2 NIC, and DMA-BUF export of GPU memory for NIC registration. The local SSD path also needs the rocm-xio kernel module loaded | `make -j hip XIO=$ROCM_XIO DEPTH=256` |
| Ascend initiator | Linux AArch64, Ascend 950 AIV, UDMA, CANN with Bisheng, matching ACLSHMEM source and library, HCCP headers, libRA and liburma | `make -j ascend` |
| SSD target | Kernel build tree matching the running kernel, OFED for verbs or UBCORE for URMA. `TRANSPORT=none` needs neither and serves local HIP queues only | `make target TRANSPORT=verbs`, `make target TRANSPORT=urma` or `make target TRANSPORT=none` |
| CUDA HBM target | Verbs target requirements plus the CUDA Toolkit | `make target-hbm` |

## Examples

Run commands from the repository root. Each example uses controller index 0, queue ID 1, and a zero-based 4 KiB block number in namespace 1. Before loading either target, confirm that `getconf PAGESIZE` reports 4096 on the SSD host, verify `SSD_BDF` and `SSD_SERIAL`, then unbind the offline controller from its native driver and prevent automatic rebinding. Run `target_ctl` with `CAP_SYS_RAWIO` and access to `/dev/mflashkv_target`. Use a fresh, private directory for endpoint files, which contain access keys. [Target configuration](target/README.md)

### CUDA

The [read](examples/cuda/read.cc) and [write](examples/cuda/write.cc) examples each run a CUDA Graph against a remote verbs target.

1. On the initiator, build the examples. `ARCH` defaults to `sm_90`. The default architecture and `DEPTH=256` put `libmflashkv_cuda.a`, `read` and `write` in `build/cuda/sm_90/d256/`. A space-separated list builds native code for each architecture and PTX for the first. `DEPTH` selects the maximum queue depth (256, 512, 1024 or 2048, default 2048). Build callers with the same `MFLASHKV_IO_DEPTH`.

   ```sh
   make -j cuda DEPTH=256
   ```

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

### HIP

The [read](examples/hip/read.cc) and [write](examples/hip/write.cc) examples each run a submit and a finish kernel against the same remote verbs target as the CUDA examples. The transport is ROCm/rocm-xio's rdma-ep, so the NIC can be any provider rocm-xio supports (`bnxt`, `mlx5`, `ionic` or `rocm-ernic`).

1. On the initiator, build rocm-xio with the provider for the local NIC, then build the examples against that tree. `XIO` defaults to `~/rocm-xio` and the provider defines are read from its `build/CMakeCache.txt`. `ARCH` defaults to `native` and takes a space-separated list of GPU architectures. The defaults and `DEPTH=256` put `libmflashkv_hip.a`, `read` and `write` in `build/hip/native/d256/`.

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

### HIP with a local SSD

The [direct_read](examples/hip/direct_read.cc) and [direct_write](examples/hip/direct_write.cc) examples reach an SSD in the initiator's own host. rocm-xio's kernel module adds an NVMe I/O queue pair for the GPU beside the native `nvme` driver, which stays bound, so there is no `mflashkv_target.ko`, no endpoint exchange and no NIC. **A write overwrites the selected block** exactly as described [above](#ssd-access-while-the-target-module-is-active), and here a filesystem on the SSD can be mounted while a block is overwritten underneath it. Write only to an SSD whose contents you can lose.

1. Build as for [HIP](#hip). The same command builds both transports.

2. Load the rocm-xio kernel module and confirm that `/dev/rocm-xio` exists. The examples use namespace 1, the controller's highest I/O queue ID and a queue depth of 256. A QEMU-emulated controller is detected and its doorbells go through rocm-xio's PCI MMIO bridge device.

3. Choose one command. A read saves the block to `$OUTPUT_FILE`. A write overwrites the selected block with exactly 4096 bytes from `$INPUT_FILE`.

   ```sh
   sudo build/hip/native/d256/direct_read "$GPU" /dev/nvme0 "$BLOCK" "$OUTPUT_FILE"
   ```

   ```sh
   sudo build/hip/native/d256/direct_write "$GPU" /dev/nvme0 "$BLOCK" "$INPUT_FILE"
   ```

4. The same examples run against an SSD owned by the MFlashKV target module instead of rocm-xio's kernel module: pass the target's device node as the controller. The target then keeps exclusive ownership of the offline SSD as in the [CUDA](#cuda) setup, the rocm-xio kernel module is not needed, and the QIDs the examples do not take stay available to remote initiators. Each link takes the highest free QID, counting down. [Local queues](target/README.md#local-queues)

   ```sh
   make target TRANSPORT=none
   sudo insmod target/mflashkv_target.ko bdfs="$SSD_BDF" serials="$SSD_SERIAL" queue_count=4 queue_depth=256
   sudo build/hip/native/d256/direct_read "$GPU" /dev/mflashkv_target "$BLOCK" "$OUTPUT_FILE"
   ```

5. To measure throughput, [direct_bench](examples/hip/direct_bench.cc) reads random 4 KiB blocks and never writes. Each round reads `BATCH` blocks on each of `LINKS` queue pairs; the defaults are 256 blocks, 200 rounds, a queue depth of 256 and one link.

   ```sh
   sudo build/hip/native/d256/direct_bench "$GPU" /dev/nvme0 "$BATCH" "$ROUNDS" "$QUEUE_DEPTH" "$LINKS"
   ```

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

### Restore the SSD

After the initiator exits, run `target/target_ctl stop 0` on the SSD host. Once STOP succeeds, wait for any HBM owner to exit, unload `mflashkv_target`, rebind the native NVMe driver and verify the device identity. If STOP fails, keep the module and its active memory in place, resolve the error and retry.

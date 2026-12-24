# SSD target configuration

By default, `mflashkv_target.ko` manages the NVMe controller directly and needs exclusive access to an offline device. Before takeover, run `getconf PAGESIZE` on the SSD host and confirm it reports 4096. Verify the PCI bus, device and function (BDF), serial number and all namespaces on the controller. Check for active mounts, swap and other users, and record the native driver binding. Unbinding the native driver removes filesystem access through this controller. For [Shared mode](#shared-mode), leave the native driver bound.

The root README walks through target setup, endpoint exchange, block I/O and shutdown for the [CUDA](../README.md#cuda), [HIP](../README.md#hip), [MUSA](../README.md#musa) and [Ascend](../README.md#ascend) examples.

## Exclusive controller parameters

| Parameter | Behavior |
|---|---|
| `bdfs`, `serials` | Entries at the same index identify one controller. The module accepts up to eight PCIe NVMe controllers and uses namespace ID (NSID) 1. |
| `vendor_ids` | Optional filter for all selected controllers. Omit it to allow any NVMe vendor, or supply up to 16 comma-separated PCI vendor IDs at module load. For example, `vendor_ids=0x144d,0x1cc4` allows only those two vendors. |
| `queue_depth`, `queue_depths` | The default depth is 256. Use the per-QID list to override individual depths. `queue_count` selects 1–160 NVMe I/O queue pairs per controller (default 160). The controller must support that count and the maximum configured depth. |

Each NVMe QID serves one initiator. The default verbs build supports local CUDA access and RoCE from CUDA, HIP or MUSA. `TRANSPORT=local` omits the verbs dependency. All builds use `target_ctl stop INDEX` after the initiators exit. Endpoint files contain access keys and must stay private.

All transports allocate DRAM data slots in physically contiguous chunks of up to 1 MiB, preferring the SSD's NUMA node. Each chunk has one SSD DMA mapping and holds up to 256 consecutive 4 KiB slots. Queue memory is sized separately for each QID. Setup returns `ENOMEM` if a contiguous allocation fails and `EOPNOTSUPP` if the SSD mapping requires host synchronization.

| | CUDA, HIP and MUSA / verbs | Ascend / URMA |
|---|---|---|
| Build | `make target TRANSPORT=verbs` | `make target TRANSPORT=urma` |
| `hca` | `mlx5` RoCEv2 NIC on the SSD host | CPU URMA device that exports all target segments on the Ascend host |
| Endpoint selector | `gid_index` and `port` on that NIC | `urma_eid` on that CPU device |
| Queues and data slots | DRAM or GPU HBM. Use DRAM for MUSA. | DRAM at queue depth 256 for the AIV initiator |
| Connect | `target_ctl prepare`, exchange peer files, `target_ctl connect` | `target_ctl prepare-urma`, open the exported endpoint on the same host |

## CUDA / local

A trusted initiator with `CAP_SYS_RAWIO` claims one QID per open file. In Exclusive mode with verbs enabled, another QID on the same controller can serve a RoCE initiator. Close all local links before stopping the target. The doorbell mapping covers whole PCI BAR pages, which may include neighboring QIDs. The target owns the SSD DMA mappings for its DRAM or HBM slots. See the [local SSD example](../README.md#local-ssd) for setup and teardown.

With DRAM staging, the target maps all data slots in order into one virtual address range. CUDA registers that range once per link and maps the queues separately.

### Shared mode

This experimental option supports CUDA Local with DRAM slots on one PCIe NVMe controller. See the [Shared example](../README.md#shared-local-ssd). Build the module and CUDA library from the same revision. Use `SHARED=1` and `TRANSPORT=local` or `TRANSPORT=verbs` for the module. Loading with `shared=/dev/nvme0n1p2` selects Shared mode. Loading with `bdfs` and `serials` retains Exclusive mode.

- Build on the target host with x86-64 Linux 5.15 or 6.8, matching headers and the native `nvme` module loaded. The build uses `bpftool` and `/sys/kernel/btf/nvme` to obtain the driver's private queue layout. Rebuild after changing the kernel or driver.
- Provide a dedicated, unmounted NVMe partition with a 4 KiB-aligned start. The module opens the partition exclusively and uses its start and size to define the available range. Keep other raw users off that partition and leave the partition table unchanged during the session.
- Use a disposable test controller and trusted clients only. MFlashKV enforces partition bounds in software. Direct access to the queues and BAR grants controller-wide privileges.
- Set `nvme.poll_queues=N` at boot. Shared borrows all poll queues Linux creates on the selected controller (1–160). The controller's namespaces share these queues. IRQ queues remain available for ordinary filesystem I/O.
- Stop other polling clients across all namespaces before loading the module. Shared disables block-layer polling until STOP. On Linux 6.8, NVMe `io_uring` passthrough with `IOPOLL` can still select a borrowed queue. Keep the namespace layout, driver binding and `io_poll` settings unchanged during the session.
- Use ordinary 64-byte SQ entries, host-memory queues and MMIO doorbells. CMB queues and doorbell buffers are unsupported.
- Shared reads the native queue count and depth from Linux. The CUDA build's `DEPTH` must cover the actual depth, up to 2048. At depth 1024, each link can issue 1023 requests per wave and uses 4 MiB of DRAM slots.

Finish every batch and close each link before `target_ctl stop 0`. STOP restores the original polling flags and releases the block device. If a client exits without returning the queue, STOP retains DMA memory and reports `EIO`. Avoid suspend, controller reset and device removal during a session. There is no automatic recovery. After a reset or lost queue, stop using the device and reboot the test host before reuse.

### Experimental ext4 scratch file

CUDA Local can use a directory on a **disposable test SSD** instead of reserving a raw partition. The module creates an anonymous 0600 file, writes zeros to the entire allocation and releases it on clean STOP. Block IDs start at zero within the file. Existing files cannot be opened this way.

- Keep the Shared build, hardware and trusted-client requirements above. Use a writable ext4 mount with 4 KiB blocks directly on a single-namespace PCIe NVMe device or aligned partition. No LVM, device mapper, RAID, DAX or encryption. Rebuild the module and all CUDA callers together.
- Leave the Linux driver loaded. Existing poll queues take precedence. With no poll queues, the target can create one private pair only if the controller already granted more pairs than Linux uses. It returns `ENOSPC` if all are in use. No boot setting, controller reset or IRQ queue reassignment is requested.
- **Risk of data loss.** Use an isolated host with no valuable data on the controller, including other partitions. Confirm the serial independently. The root check cannot identify every backing device in a layered setup. The module holds a filesystem writer and tracks outstanding direct I/O, but ext4 provides no general guarantee that raw block mappings remain valid. Avoid freeze, resize, defragmentation, CPU hotplug, suspend, reset and device removal. A freeze can block until STOP.
- CPU work includes setup, file initialization, mapping and teardown. The GPU issues commands and polls completions using the existing DRAM slots. A contiguous allocation uses one offset. Fragmented allocations add a lookup table copied to the GPU once per link.

#### Hardware smoke test

Use a fresh checkout and an unloaded target. Set `CACHE_DIR` to an existing directory, `SERIAL` to the expected test SSD serial and `GPU` to the CUDA device index. Check the mount, all users of the controller and free space first. Record a neighboring test file's checksum and stop other polling clients.

```sh
findmnt -T "${CACHE_DIR:?}"
lsblk -o NAME,TYPE,MODEL,SERIAL,LOG-SEC,MOUNTPOINTS
df -h "$CACHE_DIR"
cat /sys/module/nvme/parameters/poll_queues
```

Run this block as a unit after checking the device. It writes two 4 KiB blocks in a 16 MiB scratch file.

```sh
export CACHE_DIR SERIAL GPU
sh -eu <<'SH'
: "${CACHE_DIR:?}" "${SERIAL:?}" "${GPU:?}"
ARCH=sm_80  # sm_120 for RTX 5090
make cuda-local ARCH="$ARCH" DEPTH=2048
make target TRANSPORT=local SHARED=1
bin="build/cuda-local/$ARCH/d2048"
sudo insmod target/mflashkv_target.ko shared="$CACHE_DIR" scratch_mib=16 serials="$SERIAL"
trap 'sudo target/target_ctl stop 0 && sudo rmmod mflashkv_target || exit 1' EXIT
info=$(sudo target/target_ctl query 0 1)
printf '%s\n' "$info" | grep '^scratch_mib=16 shared '
tmp=$(mktemp -d)
head -c 4096 /dev/zero > "$tmp/zero"
for block in 0 4095; do
    sudo "$bin/read" --local "$GPU" 0 1 "$block" "$tmp/before"
    sudo cmp "$tmp/zero" "$tmp/before"
    head -c 4096 /dev/urandom > "$tmp/in-$block"
    sudo "$bin/write" --local "$GPU" 0 1 "$block" "$tmp/in-$block"
done
for block in 0 4095; do
    sudo "$bin/read" --local "$GPU" 0 1 "$block" "$tmp/after"
    sudo cmp "$tmp/in-$block" "$tmp/after"
done
rm "$tmp"/zero "$tmp"/in-* "$tmp"/before "$tmp"/after
rmdir "$tmp"
SH
```

Check that STOP and unload succeeded, free space returned and a neighboring test file kept its checksum. If STOP fails, leave the module and DMA buffers in place. Never force unload. A lost queue can require rebooting the isolated host. Report the GPU, SSD model, kernel, LBA size, poll queue count, query output and any error, with serials redacted.

## CUDA, HIP and MUSA / verbs

The target uses OFED headers by default. Set `OFED=` to build against in-tree verbs headers. Supply `hca` (or `ssd_hcas`) and `gid_index` at module load for RoCE. Local access also works with both parameters omitted. `port` defaults to 1. On the initiator, CUDA and MUSA callers select the HCA and GID index. HIP callers select the HCA and rocm-xio chooses the GID on port 1.

| Parameter | Behavior |
|---|---|
| `path_mtu`, `traffic_class` | Set an MTU limit of 256, 512, 1024, 2048 or 4096 bytes. The default, 0, uses the local active MTU. CUDA and MUSA use the smaller of the initiator and target limits. HIP uses the initiator port's active MTU and rejects a lower target limit. Traffic class defaults to 0. |
| `rd_atomic` | Number of outstanding RDMA Read or Atomic operations per queue pair, from 1 to 16. Configure the same value on both ends. |
| `hbm` | The default, 0, places queues and data slots in DRAM. With `hbm=1`, import GPU DMA-BUFs on the SSD host for each QID in use. The SSD, NIC and GPU must support PCIe peer DMA on that platform. |

ABI version 6 carries the path MTU in a previously reserved field. Update both ends together and export fresh endpoint files. These files contain RDMA addresses and access keys for the connection. Transfer them over a controlled channel between the two hosts participating in the handshake. [Endpoint format](../include/mflashkv/target_uapi.h)

The verbs target maps each DRAM chunk for the RNIC and registers the chunks together as one data memory region.

For the verbs target, both `target_ctl prepare` and `target_ctl query` create endpoint files with mode 0600. If the QID was successfully prepared but the file write failed, export its current endpoint with `target_ctl query INDEX QID NEW_FILE`.

### Verbs target with HBM

For GPU-backed queues and slots, build with `make target-hbm` and add `hbm=1` when loading the module. Run `target/target_hbm "$TARGET_GPU" 0 1` for QID 1 or omit the QID list to select all initialized queues on controller 0. Wait for `HBM READY` before opening the links. Local HBM access uses CUDA IPC on that GPU. A DMA-BUF supplied without an IPC handle can serve a RoCE QID. If HBM queue creation times out or receives a mismatched admin completion, stop and reinitialize that controller before creating another queue on it.

## Ascend / URMA

Build against the UBCORE and UDMA headers and symbols from the running kernel. Configure `hca=UDMA_DEVICE urma_eid=EID`. Each queue uses the same CPU device and EID. This backend accepts DRAM allocations and rejects `hbm=1` and per-SSD `ssd_hcas`.

Export each QID to a new file with `target/target_ctl prepare-urma INDEX QID endpoint.bin`. The endpoint carries NVMe geometry, SSD DMA addresses and a UDMA segment EID, extent, token ID and token value. If the file write fails after the queue is prepared, stop and reinitialize the target before preparing that QID again. [URMA endpoint format](../include/mflashkv/urma_uapi.h)

The driver registers the DRAM buffers and `pci_iomap` mappings with UBCORE `non_pin=1` and a kernel context. SQ and payload segments allow reads and writes. CQ allows reads. Each doorbell has a logical extent of four bytes and allows reads and writes. **The hardware grant covers an entire page, including adjacent doorbells.** Give these tokens only to the trusted queue owner. STOP revokes segments before freeing queues or unmapping BAR. If revocation fails, the mappings stay live for recovery.

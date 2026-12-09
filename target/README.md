# SSD target configuration

The `mflashkv_target.ko` module manages the NVMe controller directly and needs exclusive access to an offline device. Before takeover, run `getconf PAGESIZE` on the SSD host and confirm it reports 4096. Verify the PCI bus, device and function (BDF), serial number and all namespaces on the controller. Check for active mounts, swap and other users, and record the native driver binding. Unbinding the native driver removes filesystem access through this controller. For the effects of takeover, writes and driver restoration, see [SSD access while the target module is active](../README.md#ssd-access-while-the-target-module-is-active).

The root README walks through target setup, endpoint exchange, block I/O and shutdown for the [CUDA](../README.md#cuda) and [Ascend](../README.md#ascend) examples.

## Shared controller parameters

| Parameter | Behavior |
|---|---|
| `bdfs`, `serials` | Entries at the same index identify one controller. The module accepts up to eight NVMe PCI controllers with vendor ID `0x1e3b`, `0x144d` or Huawei `0x19e5` and uses namespace ID (NSID) 1. |
| `vendors` | Additional PCI vendor IDs the module may take over, for SSDs outside the built-in list. |
| `queue_depth`, `queue_depths` | The default depth is 256. Use the per-QID list to override individual depths. `queue_count` selects 1–160 NVMe I/O queue pairs per controller (default 160). The controller must support that count and the maximum configured depth. |

Select the transport when building the SSD target. `make target TRANSPORT=none` builds a target with no remote transport, for a host that only uses [local queues](#local-queues). Both variants use `target_ctl stop INDEX` after the initiator exits. Endpoint files contain access keys and must stay private.

| | CUDA / verbs | Ascend / URMA |
|---|---|---|
| Build | `make target TRANSPORT=verbs` | `make target TRANSPORT=urma` |
| `hca` | RoCEv2 NIC on the SSD host | CPU URMA device that exports all target segments on the Ascend host |
| Endpoint selector | `gid_index` and `port` on that NIC | `urma_eid` on that CPU device |
| Queues and data slots | DRAM or GPU HBM | DRAM at queue depth 256 for the AIV initiator |
| Connect | `target_ctl prepare`, exchange peer files, `target_ctl connect` | `target_ctl prepare-urma`, open the exported endpoint on the same host |

## CUDA / verbs

The target uses OFED headers by default. Set `OFED=` to build against in-tree verbs headers. `port` defaults to 1. Use `ssd_hcas` to assign a separate HCA per SSD. The initiator selects its own local HCA and GID index.

| Parameter | Behavior |
|---|---|
| `path_mtu`, `traffic_class` | Set an MTU limit of 256, 512, 1024, 2048 or 4096 bytes. The default, 0, uses the local active MTU. The initiator selects the smaller of the two limits and returns it in the peer endpoint so both ends use the same MTU. Traffic class defaults to 0. |
| `rd_atomic` | Number of outstanding RDMA Read or Atomic operations per queue pair, from 1 to 16. Configure the same value on both ends. |
| `hbm` | The default, 0, places queues and data slots in DRAM. With `hbm=1`, import GPU DMA-BUFs on the SSD host for each QID in use. The SSD, NIC and GPU must support PCIe peer DMA on that platform. |

ABI version 6 carries the path MTU in a previously reserved field. Update both ends together and export fresh endpoint files. These files contain RDMA addresses and access keys for the connection. Transfer them over a controlled channel between the two hosts participating in the handshake. [Endpoint format](../include/mflashkv/target_uapi.h)

The verbs DRAM target maps the SSD's coherent queue and slot memory for the RNIC with the Linux single-buffer DMA API. It requires a directly mapped CPU address for those allocations. IOMMU configurations that return remapped (vmalloc-backed) CPU addresses for the SSD are unsupported by this path.

For the verbs target, both `target_ctl prepare` and `target_ctl query` create endpoint files with mode 0600. If the QID was successfully prepared but the file write failed, export its current endpoint with `target_ctl query INDEX QID NEW_FILE`.

### Verbs target with HBM

For GPU-backed queues and slots, build with `make target-hbm` and add `hbm=1` when loading the verbs module. Run `target/target_hbm "$TARGET_GPU" 0 1` and wait for `HBM READY` before preparing the endpoint. If HBM queue creation times out or receives a mismatched admin completion, stop and reinitialize that controller before creating another queue on it.

## Local queues

A GPU in the SSD host can take individual QIDs of a verbs or `TRANSPORT=none` target while the other QIDs stay available to remote initiators. The split is per QID and made at run time: a QID that is not prepared for RDMA becomes a local queue when the [HIP local SSD initiator](../API_IOLINK.md#local-ssd) prepares it, and `target_ctl query` then reports state 4. `target_ctl prepare` on that QID returns `EBUSY` until the initiator releases it or exits, after which the QID is ready for either use again.

For a local queue the target deletes the QID's DRAM queue pair and recreates it on GPU memory that the initiator exports as a DMA-BUF. The GPU writes commands, rings the SSD's doorbells through BAR0 and reads completions itself, and the SSD moves payload to and from GPU buffers that the target maps for it. On release, or when the owning process exits for any reason, the target deletes the queue pair before it unmaps the GPU memory and recreates the DRAM queue pair. If a queue pair cannot be deleted, the target stops the controller instead.

Local queues need DMA-BUF export of GPU memory and PCIe peer DMA between the SSD and the GPU. They are not combined with `hbm=1` and are not built for `TRANSPORT=urma`. [Local queue ioctls](../include/mflashkv/target_uapi.h)

## Ascend / URMA

Build against the UBCORE and UDMA headers and symbols from the running kernel. Configure `hca=UDMA_DEVICE urma_eid=EID`. Each queue uses the same CPU device and EID. This backend accepts DRAM allocations and rejects `hbm=1` and per-SSD `ssd_hcas`.

Export each QID to a new file with `target/target_ctl prepare-urma INDEX QID endpoint.bin`. The endpoint carries NVMe geometry, SSD DMA addresses and a UDMA segment EID, extent, token ID and token value. If the file write fails after the queue is prepared, stop and reinitialize the target before preparing that QID again. [URMA endpoint format](../include/mflashkv/urma_uapi.h)

The driver registers coherent allocations and `pci_iomap` mappings with UBCORE `non_pin=1` and a kernel context. SQ and payload segments allow reads and writes. CQ allows reads. Each doorbell has a logical extent of four bytes and allows reads and writes. **The hardware grant covers an entire page, including adjacent doorbells.** Give these tokens only to the trusted queue owner. STOP revokes segments before freeing queues or unmapping BAR. If revocation fails, the mappings stay live for recovery.

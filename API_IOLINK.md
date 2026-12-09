# IoLink and IoBatch API

Use `mflashkv` for shared descriptors and `mflashkv::cuda`, `mflashkv::hip` or `mflashkv::ascend` for the host API. Each request transfers one 4 KiB block. Host calls that return `int` report zero on success or a negative errno on failure.

| | CUDA | HIP | Ascend |
|---|---|---|---|
| Public header | [cuda.hpp](include/mflashkv/cuda.hpp) | [hip.hpp](include/mflashkv/hip.hpp) | [ascend.hpp](include/mflashkv/ascend.hpp) |
| Link and stream | `mflashkv::cuda::IoLink` and `cudaStream_t` | `mflashkv::hip::IoLink` and `hipStream_t` | `mflashkv::ascend::IoLink` and `aclrtStream` |
| Read and write examples | [Read](examples/cuda/read.cc), [write](examples/cuda/write.cc), [setup](examples/cuda/common.hpp) | [Read](examples/hip/read.cc), [write](examples/hip/write.cc), [setup](examples/hip/common.hpp) | [Read](examples/ascend/read.cc), [write](examples/ascend/write.cc), [setup](examples/ascend/block_io.hpp) |

## Requests, counts and graph replay

The [shared types](include/mflashkv/batch.hpp) can be included without either SDK. Each `mflashkv::IoBatch` holds the device handle from one open link, a `RequestView` and a parallel `IoStatus` array. Use the same backend for the link and the launch. The host constructs the same descriptor for either backend.

```cpp
mflashkv::IoBatch batch{link.device, {d_items, d_count, capacity}, d_results};
```

- `d_items` holds `capacity` entries of type `mflashkv::IoRequest`. Each gives a zero-based block number relative to the link's `first_block`, the absolute address of a 4 KiB device page, and its local key (CUDA) or zero (Ascend). One batch can span multiple registered allocations. A read fills the page and a write consumes it.
- `d_count` points to one device-side `uint32_t` per link. Allocate `capacity` results starting at `d_results`. Align the array to `alignof(mflashkv::IoStatus)` and reserve `capacity * sizeof(mflashkv::IoStatus)` bytes. The size and alignment are both 64 bytes, which keeps adjacent results on separate AIV cache lines. Rebuild callers migrating from the old 8-byte layout.
- Copy the descriptors to a contiguous device array. A link can appear once per execution. The caller supplies distinct destination blocks for writes and orders reads with overlapping destination buffers.
- Enqueue submit, any independent work, then finish on the same native stream. Submit samples each device count and issues up to `depth - 1` requests per link. Finish completes the first wave and issues the rest. A zero device count leaves its link idle. A descriptor count of zero enqueues no kernel.
- A CUDA Graph or ACL graph can replay the same pair with different requests and counts. Update the device inputs before replay. Keep descriptors, counts and write-source pages stable through finish. Retain the referenced memory and registrations, and give the execution exclusive use of each link. Check enqueue errors, synchronize the stream or wait on its dependency, then inspect the results. Consume or copy any results you need before the next replay reuses the array.

## Per-request results

| `IoStatus.code` | Meaning |
|---|---|
| `Pending` | The request has been submitted and awaits completion. |
| `Success` | The request succeeded. Read data can be consumed once the corresponding stream dependency completes. |
| `NvmeError` | The SSD returned an error. See `nvme_sct` and `nvme_sc` for the NVMe status. |
| `TransportError` | A transport failure, invalid CQE or timeout occurred, or the link was already faulted. |
| `NotCompleted` | The request was never submitted or did not complete. Examples include a wave rejected for an invalid block or insufficient queue capacity, and a later wave skipped after an earlier error. |

`results[i]` describes `items[i]` on the same link. With a valid count, entries left unsubmitted after an earlier wave fails retain `NotCompleted`. If count exceeds capacity, submit rejects the link's batch and writes results only within capacity. A link failure preserves results from earlier completed waves and from other links. Consume read data only for requests marked `Success`.

## CUDA

### Connection and memory

1. Call `cuda::create_context` with the initiator GPU, local HCA and RoCEv2 GID index. The context owns the protection domain. Serialize its host operations.
2. Import the target QID with `cuda::prepare_link`, exchange the local peer with the SSD host, then call `cuda::activate_link` after the target acknowledges connection. Each link owns one local RC queue pair and one remote NVMe queue pair. The exported depth can be smaller than the build-time maximum.
3. Call `cuda::register_buffer` for each caller-owned GPU allocation or range. Set each request's address and `lkey` from the registration that covers its full page. The context tracks the MR for cleanup. Only payload pages require NIC registration. Batch descriptors, counts and results may use any GPU-accessible memory.

### Execution and completion

```cpp
int read_cuda(const mflashkv::IoBatch* batches, uint32_t n, cudaStream_t stream) {
    int rc = mflashkv::cuda::submit_batches(batches, n, stream, mflashkv::Operation::Read);
    if (rc) return rc;
    return mflashkv::cuda::finish_batches(batches, n, stream);
}
```

Pair the two kernels in stream order, or use an event or graph edge across CUDA streams. One warp drives each link. The optional final argument of `cuda::finish_batches` selects `cuda::ReadPolicy`.

| Read policy | Completion behavior |
|---|---|
| `Fused` (default) | Posts CQ and payload reads in one NIC submission. Polling can reread pending pages and any pages between them. |
| `Pipelined` | Reads the CQ first, then fetches pages for successful NVMe commands in windows. Reports `Success` after the page DMA completes. |

The policy is selected at enqueue or capture time and applies to all waves on all links in that call. Writes read only the NVMe CQ during completion. Each wave's timeout starts when its NVMe commands are published. For the first wave, this includes the interval between submit and finish.

With `Fused`, a destination can be modified before its final NVMe CQE arrives. Read the results after the finish dependency.

### Cleanup and diagnostics

On CUDA, a NIC error, invalid CQE or timeout during completion sets `link.device->state.fault` and stops further I/O on that link. After synchronization, the device descriptor also contains cumulative link statistics. Check `fault` when assessing the whole link's health. A CQ head acknowledgement can fail after individual request results have already been recorded.

A host launch returning 0 means the kernel was enqueued. Check CUDA synchronization for execution errors. If graph capture fails, end capture and discard the graph. If an ordinary enqueue fails partway through execution, an asynchronous CUDA error occurs or the link faults, stop using the link. Keep all referenced memory alive and call `close_context` to isolate the queue pair and release resources.

After outstanding work completes and the associated graphs have been retired, the caller can release descriptors and metadata, deregister payload memory, free its allocations, then close the links and context. An absolute address gives the library no way to track future graph references. Partial initialization can leave cleanup records, so use the corresponding close function even after a setup failure. `close_context` isolates queue pairs and synchronizes the GPU before releasing resources. If deregistration or close fails, retain the affected memory and retry. A return value of `-EOWNERDEAD` requires exiting and restarting the process. A successful `close_context` invalidates all of its link and buffer handles. Release the remote SSD separately with the target's STOP operation.

## HIP

`mflashkv::hip` mirrors the CUDA host API on `hipStream_t` and reaches the same verbs target. It drives the GPU-resident queue pair of ROCm/rocm-xio's rdma-ep, which sets these differences from CUDA:

| | HIP behavior |
|---|---|
| Links per context | rocm-xio opens one protection domain and one RC queue pair per context. A context carries one link in its lifetime; a second `hip::prepare_link` returns `-EBUSY`. Open one context per link and register payload memory in the context of the link that uses it. |
| Local address | `hip::create_context` takes the HCA name and an optional provider name. rocm-xio selects the RoCEv2 GID on port 1 and connects at the port's active MTU, so `hip::prepare_link` returns `-ENOTSUP` for a target whose path MTU limit is lower. |
| NIC work | One block of 32 lanes serves each link and lane 0 posts one WQE per page. The kernels wait on the GPU for NIC completions, including during `hip::submit_batches`, which returns after the NVMe doorbell is posted. |
| Read policy | `Fused` and `Pipelined` both read the CQ first and fetch pages for successful NVMe commands. |
| Timeout | Each wave's NVMe completion deadline is enforced. rocm-xio waits for NIC completions without a deadline, so a NIC that stops completing blocks the kernel. |
| Failures | rocm-xio aborts the process when it cannot open the RDMA device or connect the queue pair. `-EOWNERDEAD` is not used. |

Graph capture is not exercised by the examples. Cleanup follows the CUDA rules: stop submissions, then `hip::close_context` isolates the queue pair, synchronizes the GPU and releases the link, the registrations and the rocm-xio backend.

### Local SSD

`mflashkv::hip::direct` ([hip_direct.hpp](include/mflashkv/hip_direct.hpp)) drives an SSD in the same host through rocm-xio's nvme-ep and uses the same batch descriptors. Examples: [read](examples/hip/direct_read.cc), [write](examples/hip/direct_write.cc), [setup](examples/hip/direct.hpp).

1. Call `direct::create_context` with the GPU and either the NVMe controller, for rocm-xio's kernel module, or the MFlashKV target's device node in `ContextOptions::target`, for an SSD that the target owns. With a target, each link takes one of its QIDs as a [local queue](target/README.md#local-queues) at the depth the target configured, and the target unmaps payload registrations when the context closes. The context maps the controller's doorbells for the GPU and holds up to 64 payload registrations. The queue depth cannot exceed the controller's limit (CAP.MQES).
2. Call `direct::prepare_link` for each NVMe I/O queue pair. There is no peer, so `direct::activate_link` only marks the link ready. A context can hold several links; their queue IDs count down from the first.
3. Call `direct::register_buffer` for each caller-owned GPU range that starts on a 4 KiB boundary. Set each request's `lkey` to the registration's `lkey`, which here is an index into the context's registrations, and its address to a 4 KiB-aligned page inside that range. The SSD transfers the page by peer-to-peer DMA. rocm-xio accepts a range only if the SSD sees it as one contiguous mapping and returns `-ENOTSUP` otherwise; a power-of-two allocation of 2 MiB or more registers as one.

`direct::submit_batches` writes the commands into the submission queue and rings the SSD's doorbell without waiting. `direct::finish_batches` polls the completion queue until each wave's deadline and takes no read policy: a page is complete when its CQE arrives. A request that names an unknown registration, an unaligned page or a page outside its registration rejects its wave before any command is written, and its requests report `NotCompleted`. A timeout or an invalid CQE stops the link and records the reason in `link.device->state.fault`, with the rejected entry in `state.rejected`. `direct::close_link` deletes the queue pair and `direct::close_context` also removes every registration.

## Ascend

### Connection and memory

1. Initialize CANN and ACLSHMEM on the selected NPU. Prepare a local URMA target endpoint per QID at depth 256 with DRAM queues and slots.
2. Allocate `ascend::link_storage_bytes()` of 64-byte-aligned registered symmetric HBM per link. Pass the storage, exported endpoint, local device/EID options and an empty `ascend::IoLink` to `ascend::open_link`. A zero `block_count` selects the rest of the namespace starting at `first_block`.
3. Use a registered symmetric HBM page for each request and set `lkey` to zero. The link supplies the transport credentials. Descriptors, counts and results must be NPU-accessible.

### Execution and completion

```cpp
int read_ascend(const mflashkv::IoBatch* batches, uint32_t n, aclrtStream stream) {
    int rc = mflashkv::ascend::submit_batches(batches, n, stream, mflashkv::Operation::Read);
    if (rc) return rc;
    return mflashkv::ascend::finish_batches(batches, n, stream);
}
```

Use one ordered ACL stream for the pair. One AIV worker drives each link. Finish reads NVMe CQ snapshots and fetches the pages of successful commands as a group. Each request keeps its own destination address. The worker publishes `Success` once the group completes and its data is visible. `LinkOptions::max_polls` bounds stale NVMe CQ polls per wave. Use `aclrtSynchronizeStream` to wait for an ordinary stream run.

### Cleanup and diagnostics

Retire stream and graph users before calling `ascend::close_link`. After a successful close, release the symmetric allocations and runtime. Each new link starts from the initial NVMe queue state. Stop and reinitialize the target and export a fresh endpoint before reconnecting to a previously used queue.

If `close_link` returns `-EIO`, retain the allocations and retry the remaining CPU URMA cleanup. If open or close returns `ascend::kProcessExitRequired` (`-EOWNERDEAD`), keep the symmetric HBM and target registrations alive until the owning process exits. For other setup failures that leave `link.connection` populated, call `close_link` to finish cleanup. [Ascend example](README.md#ascend)

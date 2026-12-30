# IoLink transport design

MFlashKV lets an accelerator read and write 4 KiB blocks on an NVMe SSD. Each IoLink connects an accelerator to one NVMe I/O queue pair. The application chooses a link for each request and owns the payload buffers.

In Exclusive mode the target owns the controller and creates the queues. In Shared mode CUDA Local borrows poll queues from the Linux NVMe driver for a dedicated partition. Both modes expose the same IoLink and batch API.

## Batch interface

An `IoBatch` describes work for one link. It contains a request list, a device-side count and one result per request. Each request names a block relative to the link and supplies its own buffer address.

1. `submit_batches` reads each link's count and issues the first wave of requests. Independent work can run while the SSD processes that wave.
2. `finish_batches` completes the first wave, then issues and completes any remaining waves. Once finish completes on the stream, the application can inspect each result and consume successful reads.

Wave scheduling stays on the accelerator. Updating the requests and counts in device memory lets the application replay the same graph with a different workload. A link with a count of zero stays idle.

## Backends

CUDA, HIP, MUSA and Iluvatar share the GPU API and target memory descriptors. Each backend defines its own options, queue state and execution flow at compile time. Applications pass the opaque `link.device` handle in `IoBatch` and enqueue work on a native stream. Ascend shares the batch descriptors and manages its own URMA connections.

| Backend | Transport | Host API |
|---|---|---|
| NVIDIA CUDA | Local NVMe queue or RoCEv2 to a target on the SSD host | [mflashkv](include/mflashkv/io.hpp) |
| AMD HIP | RoCEv2 to a target on the SSD host, through rocm-xio's rdma-ep | [mflashkv](include/mflashkv/io.hpp) |
| Moore Threads MUSA | mlx5 RoCEv2 to the verbs target on the SSD host | [mflashkv](include/mflashkv/io.hpp) |
| Iluvatar COREX | mlx5 RoCEv2 to the verbs target on the SSD host | [mflashkv](include/mflashkv/io.hpp) |
| Ascend AIV | UDMA to a CPU target on the same host | [mflashkv::ascend](include/mflashkv/ascend.hpp) |

For the public types, buffer lifetimes and error handling, see the [API guide](API_IOLINK.md).

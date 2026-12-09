# IoLink transport design

MFlashKV lets an accelerator read and write 4 KiB blocks on an NVMe SSD. The Linux target owns the SSD controller and exports its queues. Each IoLink connects an accelerator to one NVMe I/O queue pair. The HIP local SSD backend runs in the SSD's own host: the accelerator owns a queue pair on the controller, either beside the native NVMe driver or as a QID that the target hands to it while its other QIDs serve remote initiators. The application chooses a link for each request and owns the payload buffers.

## Batch interface

An `IoBatch` describes work for one link. It contains a request list, a device-side count and one result per request. Each request names a block relative to the link and supplies its own buffer address.

1. `submit_batches` reads each link's count and issues the first wave of requests. Independent work can run while the SSD processes that wave.
2. `finish_batches` completes the first wave, then issues and completes any remaining waves. Once finish completes on the stream, the application can inspect each result and consume successful reads.

Wave scheduling stays on the accelerator. Updating the requests and counts in device memory lets the application replay the same graph with a different workload. A link with a count of zero stays idle.

## Backends

Every backend uses the same batch descriptors in `mflashkv`. Each provides its own link setup and runs submit and finish on its native stream.

| Backend | Transport | Host API |
|---|---|---|
| NVIDIA CUDA | RoCEv2 to a target on the SSD host | [mflashkv::cuda](include/mflashkv/cuda.hpp) |
| AMD HIP | RoCEv2 to a target on the SSD host, through rocm-xio's rdma-ep | [mflashkv::hip](include/mflashkv/hip.hpp) |
| AMD HIP, local SSD | NVMe queue pair on an SSD in the same host, through rocm-xio's nvme-ep | [mflashkv::hip::direct](include/mflashkv/hip_direct.hpp) |
| Ascend AIV | UDMA to a CPU target on the same host | [mflashkv::ascend](include/mflashkv/ascend.hpp) |

For the public types, buffer lifetimes and error handling, see the [API guide](API_IOLINK.md).

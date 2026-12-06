# IoLink transport design

MFlashKV transfers batches of 4 KiB blocks to and from accelerator buffers. On CUDA and Ascend, the Linux target owns the SSD controller and exports its queues. Each IoLink connects an accelerator to one NVMe I/O queue pair. The application chooses a link for each request and owns the payload buffers. The macOS backend maps each link to a regular file and uses Metal I/O for reads and POSIX writes from shared Metal memory.

## Batch interface

On CUDA and Ascend, an `IoBatch` describes work for one link with a request list, a device-side count and one result per request. Each request names a block relative to the link and supplies its own buffer address.

1. `submit_batches` reads each link's count and issues the first wave of requests. Independent work can run while the SSD processes that wave.
2. `finish_batches` completes the first wave, then issues and completes any remaining waves. Once finish completes on the stream, the application can inspect each result and consume successful reads.

On CUDA and Ascend, wave scheduling stays on the accelerator. Updating the requests and counts in device memory lets the application replay the same graph with a different workload. A link with a count of zero stays idle.

macOS shares the descriptor layout but schedules waves on concurrent host workers. Submit validates and snapshots all requests, then starts the complete batch asynchronously. Finish waits for all outstanding links in the context. GPU producers complete before submit, and GPU consumers are enqueued after finish. Metal I/O reads directly into registered shared buffers; writes use their CPU mappings and synchronize the file after each wave by default. File geometry is checked before each wave, and a link publishes both per-request results and a separate health snapshot. See the [macOS guide](docs/MACOS.md) for ownership and timeout behavior.

## Backends

All backends use the batch descriptors in `mflashkv`. Each provides its own link setup and completion mechanism.

| Backend | Transport | Host API |
|---|---|---|
| NVIDIA CUDA | RoCEv2 to a target on the SSD host | [mflashkv::cuda](include/mflashkv/cuda.hpp) |
| Ascend AIV | UDMA to a CPU target on the same host | [mflashkv::ascend](include/mflashkv/ascend.hpp) |
| macOS Metal | Metal I/O reads and filesystem writes, scheduled on the host | [mflashkv::macos](include/mflashkv/macos.hpp) |

For the public types, buffer lifetimes and error handling, see the [API guide](API_IOLINK.md).

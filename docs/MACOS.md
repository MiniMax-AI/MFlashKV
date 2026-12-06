# macOS / Metal backend

The macOS backend transfers 4 KiB blocks between regular files and registered shared Metal buffers. Reads use `MTLIOCommandQueue` to load each destination `MTLBuffer`. Writes use `pwrite` on the CPU mapping of the source buffers. Concurrent host workers schedule bounded waves, and `finish_batches` waits on the CPU. GPU work can run independently while storage work is in flight.

This backend requires macOS 14 or later and a device that can create a Metal I/O command queue. It has been exercised on an Apple M4. The implementation uses Objective-C++17 and automatic reference counting (ARC), and links the Metal and Foundation frameworks. There is no kernel extension or Linux target to configure. File offsets are relative to the backing file, with the filesystem managing the underlying SSD.

## Build and run

```sh
make -j macos
make test-macos
```

The build creates `build/macos/libmflashkv_macos.a`, `read`, `write`, and the integration-test executable. `CXX`, `SDKROOT`, `MACOS_MIN`, `BUILD`, `CXXFLAGS`, and `LDFLAGS` can be supplied to Make. `SDKROOT` defaults to the SDK selected by `xcrun --sdk macosx`; `MACOS_MIN` defaults to 14.0. Use a fresh build directory when changing compiler or SDK flags.

Create a backing file whose positive size is an exact multiple of 4096 bytes. Each example transfers one block:

```sh
mkfile -n 16m blocks.bin
dd if=/dev/urandom of=input.bin bs=4096 count=1
build/macos/write blocks.bin 7 input.bin
build/macos/read blocks.bin 7 output.bin
cmp input.bin output.bin
```

The read example creates a new output file with mode 0600 and refuses to overwrite an existing path. The write example requires exactly 4096 input bytes and opens its backing file with write access. The library accepts regular files only and never creates, resizes, or truncates backing storage. Symlinks are resolved when opening a link; subsequent path replacement does not redirect an existing link because both read and write handles refer to its open file descriptor.

## API and buffers

Include `mflashkv/macos.hpp` from a `.mm` source compiled with `-fobjc-arc`. Host calls return zero or a negative errno. Serialize host calls on each context.

```objective-c++
#include "mflashkv/macos.hpp"

namespace io = mflashkv::macos;
using namespace mflashkv;

// Check every return code in application code.
id<MTLDevice> gpu = MTLCreateSystemDefaultDevice();
io::ContextOptions options;
options.device = gpu;
io::IoContext* context = nullptr;
int rc = io::create_context(options, &context);
```

`ContextOptions::device = nil` selects the system default device. No accessible GPU returns `-ENODEV`; inability to create a Metal I/O command queue returns `-ENOTSUP`. Contexts on the same Metal device share a process-lifetime I/O queue, bounded to 16 simultaneous commands and 64 command buffers. Reusing that queue limits Metal's persistent service threads when contexts are repeatedly opened and closed. `worker_threads` accepts 1 through 64 and defaults to four dedicated host workers per context; these are independent of Metal's own I/O threads. `timeout_ns` bounds each finish call and defaults to five seconds.

Open a link with `open_link(context, options, &link)`. `LinkOptions::path` names an existing regular file. `first_block` and `block_count` restrict the link's range in units of 4096 bytes; zero `block_count` selects the remainder of the file. `queue_depth` accepts 2 through 2048 and limits each wave to `queue_depth - 1` requests. The defaults are depth 256 and read-only access. Set `writable = true` to enable writes. By default, each write wave calls `fsync` before publishing successful results; `sync_writes = false` reports completion after `pwrite`. Durability follows macOS filesystem semantics.

Allocate payloads with `newBufferWithLength:options:`, using `MTLResourceStorageModeShared`, on the same device as the context. Register each allocation:

```objective-c++
io::IoLink link;
io::LinkOptions target;
target.path = "blocks.bin";
rc = io::open_link(context, target, &link);

id<MTLBuffer> page = [gpu newBufferWithLength:kBlockBytes
                                    options:MTLResourceStorageModeShared];
io::IoBuffer buffer;
rc = io::register_buffer(context, page, &buffer);

uint32_t count = 1;
IoRequest request{7, buffer.view.address, 0};
IoStatus result;
IoBatch batch{link.device, {&request, &count, 1}, &result};

rc = io::submit_batches(context, &batch, 1, Operation::Read);
if (rc == 0)
    rc = io::finish_batches(context);
```

The context retains each registered Metal buffer. `IoRequest::address` is its CPU-visible `contents` address, optionally offset into the allocation, and the entire 4096-byte request must fit within that registration. Set `lkey` to zero. A batch can use separate registered buffers for different requests. Private and managed storage modes are rejected. `IoLink::device` is an opaque host handle for `IoBatch::link`.

## Submission and GPU ordering

1. Complete and check any Metal command buffers that produce request metadata or write-source payloads before calling submit. Metadata may live in ordinary host memory or in CPU-accessible shared buffers. Result arrays must be 64-byte aligned, as required by `IoStatus`.
2. Submit validates every descriptor and snapshots its count and requests before starting any I/O. Counts above capacity, invalid blocks or registrations, duplicate links, and writes through a read-only link reject the whole call. On rejection, no requests are issued and result arrays stay unchanged. A zero count leaves the link idle. The caller supplies disjoint result arrays, distinct write block IDs, and ordered reads when destinations overlap.
3. Each nonempty batch starts on a concurrent host worker and may issue several waves. A link can appear only once in a submission and can have one unfinished batch. The input descriptors, request lists, and count scalars may be reused after submit returns; their values have been copied. Keep payloads and result arrays live and exclusively available to the execution until finish drains it.
4. Run independent CPU or Metal work, then call `finish_batches(context)`. Finish waits for every outstanding batch in the context. After it returns without a timeout, inspect per-request results and the link's health before reusing it. Enqueue GPU consumers of successful reads after this dependency completes.

Submission and completion are host operations. CUDA/ACL stream capture, accelerator-side count sampling, and GPU-driven NVMe queues belong to the other backends. Native Metal compute and blit command buffers can use the same registered payload buffers with the explicit ordering above.

## Results, faults, and cleanup

Requests transition from `NotCompleted` to `Pending` to `Success` or `TransportError`. Successful read results are published after the Metal I/O command buffer completes. A Metal read wave has a single completion status, so an error conservatively fails the entire wave. Write results describe each completed page; file synchronization failure marks the affected pages as transport errors. Later waves skipped after an error remain `NotCompleted`. NVMe status fields stay zero because this backend uses file I/O.

I/O errors fault the affected link. `finish_batches` reports the first outstanding I/O error while draining all links it can complete. After finish, `query_link_state` returns the link's fault flag, negative errno, batch/wave counts, and transferred-byte counters. Healthy links continue independently. Close and reopen a faulted link before reuse. Keep the file's size and contents under application control for the link's lifetime. A size change detected before a wave faults the link with `-ESTALE`; external changes during a transfer remain outside the synchronization contract.

If finish returns `-ETIMEDOUT`, work may still be running. Keep the context, payloads, and result arrays alive and retry finish until it returns another status. Completed links are drained even if another link times out. A timeout takes precedence over other errors in that call; inspect the saved results and link states once all work is drained.

`query_link_state` and `close_link` return `-EBUSY` until that link has been drained by finish. `unregister_buffer` and `close_context` return `-EBUSY` while any batch in the context awaits finish. After storage and GPU work complete, unregister buffers, close links, and close the context. Closing a context also releases registrations and links still owned by it and invalidates their handles. The caller continues to own its original Metal allocations.

## Verification

`make test-macos` checks multiwave read/write round trips, replay after writes, scattered allocations, concurrent links, preflight rejection, read-only access, metadata snapshots, retained ownership, timeout cleanup, renamed file identity, asynchronous failures, and Metal compute interoperability. The final test fills data with a GPU kernel, writes and reloads it through storage, and verifies it with another GPU kernel. Exit code 77 means the process cannot access a Metal device; a sandbox may hide GPU access even when the machine has a supported GPU.

Apple references: [Metal resource loading](https://developer.apple.com/documentation/metal/resource-loading), [Metal I/O command buffers](https://developer.apple.com/documentation/metal/mtliocommandbuffer), and [shared resource storage](https://developer.apple.com/documentation/metal/mtlstoragemode/shared).

# Composing PureLRU with IoLink: failed fills

A PureLRU hit is a metadata hit, not a guarantee that the payload is ready.
Keep application-owned readiness alongside each physical slot. For a logical KV
entry composed of several 4 KiB reads, publish readiness only after the
corresponding finish dependency has completed successfully and every constituent
IoStatus is Success (see [IoLink results](../../API_IOLINK.md#per-request-results)).

For a serialized pool and fill path:

1. After access_lru, invalidate a newly reserved slot and associate it with the
   new key and a generation. Keep hits ready only if that exact reservation was
   previously filled successfully.
2. For each invalid hit or miss, enqueue its reads. The enqueue return code is
   not an I/O result. Complete the stream dependency, inspect the per-request
   results, and consume them before the next replay overwrites the results array.
3. Leave partial failures invalid; retry all constituent pages on a usable
   link. On enqueue failure, failed stream synchronization or a faulted link,
   follow the API cleanup rules instead of blindly retrying that link.
4. Drain all writes into a slot and ensure its readers are finished before
   allowing reuse. A generation check rejects stale *metadata* notifications;
   it cannot prevent a delayed DMA write from corrupting a reused physical page.
   In pipelines with overlapped fills, explicitly pin in-flight slots or use
   separate staging buffers and ordered copy/publish. Serialize retry attempts
   for a given reservation or additionally tag each attempt.

The [example](lru_failed_fill.cu) uses a real two-slot PureLRU pool and
injected IoStatus values (no NVMe, no RDMA, no I/O hardware fault injection).
It shows that an unsuccessful fill can still appear as an LRU hit, performs a
retry, then evicts that key and rejects a stale completion. Successful pages
belonging to a different key remain usable. It is not a production cache manager
or an asynchronous transport test.

Build on a CUDA-supported device:

    make lru-cuda ARCH=sm_90
    nvcc -std=c++17 -arch=sm_90 -Iinclude examples/cuda/lru_failed_fill.cu build/lru/cuda/sm_90/libmflashkv_lru_cuda.a -o lru_failed_fill
    ./lru_failed_fill

Also compiled and run on RTX 3060 Laptop (sm_86, WSL2, CUDA 13.5) by directly linking
lru/cuda/lru.cu; no upstream code changes.

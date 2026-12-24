# MiniMax optimisations for 2000/3000 series cards

PureLRU, this repository's GPU LRU cache manager, builds and runs on GeForce
Turing (2000 series) and Ampere (3000 series) after three small patches. Below
are the measured results on two cards, the patches, the benchmark tools, a
reproducible upstream deadlock report, and the exact list of instructions that
still block the NVMe paths on these cards.

## Verified cards

| Card | Architecture | CUDA | Result |
|---|---|---|---|
| RTX 3070 Ti | SM86 (Ampere) | 12.4 | PureLRU builds, smoke test passes, benchmarked |
| RTX 2070 SUPER | SM75 (Turing) | 12.4 | PureLRU builds, smoke test passes, benchmarked |

CUDA toolkit 12.4, driver 595. The same fatbin library serves both
architectures: `make lru-cuda ARCH="sm_75 sm_86" CUDA=/usr`.

## PureLRU throughput

`bench_lru.cu` in this branch. Pool of 1,048,576 keys and 262,144 slots, the
library's own cooperative-kernel batch sizing, CUDA-event timing.

| Workload | SM86, hardware redux | SM86, shuffle fallback | SM75, shuffle fallback |
|---|---|---|---|
| Hit path: 2000 x 4096 keys | 571 M keys/s | 584 M keys/s | 495 M keys/s |
| Churn: 2000 x 4096 refreshed keys | 244 M keys/s | 246 M keys/s | 123 M keys/s |
| Heavy churn: 300 x 65536 refreshed keys | 507 M keys/s | 549 M keys/s | 134 M keys/s |

Three findings in these numbers:

- The shuffle fallback for `__reduce_add_sync` is free. On SM86 the emulated
  butterfly matches the hardware `redux.sync.add` within run-to-run noise, so
  2000-series cards lose nothing from the patch that makes them work at all.
- The hit path is directory-memory bound: SM75 keeps 87% of SM86 throughput.
- The churn path is compute bound and shows the expected 2x generation gap.

## Functional verification

`test_lru.cu` checks the documented semantics: hits keep their slots, misses
take the oldest unreferenced slots, eviction keys are reported, and recency
follows input order. PASS on SM86 and SM75.

## Patches

1. `lru/cuda/lru.cu`: include `cuda_runtime.h`. The file includes
   `cuda_runtime_api.h`, which lacks the templated
   `cudaLaunchCooperativeKernel` overload.
2. `lru/cuda/lru.cu`, `access_lru`: pass the kernel as
   `(const void*)counted_access_kernel`. nvcc 12.4 fails template deduction on
   the bare `__global__` function pointer.
3. `lru/cuda/lru.cuh`: `__reduce_add_sync` needs SM80+ hardware
   (`redux.sync.add`). `warp_reduce_add()` guards the intrinsic with
   `__CUDA_ARCH__ >= 800` and falls back to a `__shfl_xor_sync` butterfly
   (offsets 16, 8, 4, 2, 1), which returns the same total to every lane. All
   three call sites route through it. `-DFORCE_EMULATED_REDUCE` measures the
   fallback on a card that has the hardware path.

## Known issue: flaky deadlock under churn

Sustained high-churn batches occasionally deadlock inside `access_lru`. On
SM86, 300 iterations of 65,536 refreshed keys hung in 2 of 6 runs, at
arbitrary iteration counts (one at iter 256). The launch returns success and
`cudaStreamSynchronize` never completes. Hardware and emulated reduce hang
equally, so the fallback is not implicated; the race is in the eviction and
retire path with its grid-wide sync over CTA retirement totals. Low-churn
loops (2000 x 4096) and single calls complete cleanly in every run; SM75 held
3 clean churn runs, too few to call it immune. Until this is fixed upstream,
keep batches at 32768 or below or wrap `access_lru` in a watchdog.

## What still blocks the NVMe paths

`make cuda-local ARCH=sm_86` compiles cleanly through C++ and fails in ptxas
only. The blockers are four SM90 constructs, all from the two TMA inline-asm
blocks in `src/cuda/local.cuh` (the `finish()` staging path, compiled into
`batch_kernels.cu` through its include):

- `cp.async.bulk`
- `mbarrier.arrive.expect_tx`
- `mbarrier.try_wait`
- `.async` modifiers on the bulk copies

Porting the local-NVMe path to these cards means rewriting that one staging
function with Ampere `cp.async` (16-byte) or vectorized loads plus a fence.
Queue submission, doorbell writes, descriptor batching and the RDMA
descriptor layer are generic CUDA and build unchanged. The RDMA initiator
additionally needs DOCA GPUNetIO with GPUDirect peer-memory, which is its own
hardware question. The `target/mflashkv_target.ko` kernel module takes
exclusive control of the selected NVMe controller; run it only against a
dedicated offline SSD.

## Build and test

```sh
make -j lru-cuda ARCH="sm_75 sm_86" CUDA=/usr
# functional smoke test
nvcc -I include -std=c++17 -O2 -arch=sm_86 lru/cuda/test_lru.cu \
    -Lbuild/lru/cuda/sm_75+sm_86 -lmflashkv_lru_cuda -o test_lru
# throughput benchmark (add -DFORCE_EMULATED_REDUCE to measure the fallback)
nvcc -I include -std=c++17 -O2 -arch=sm_86 lru/cuda/bench_lru.cu \
    -Lbuild/lru/cuda/sm_75+sm_86 -lmflashkv_lru_cuda -o bench_lru
```

`bisect_lru.cu` reproduces the deadlock: pool sizes as argv 1-2, batch as
argv 3, iterations as argv 4, refreshed keys as argv 5. The hang appears
under `1048576 262144 65536 300 1`.

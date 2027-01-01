# MFlashKV Python package and engine integrations

`mflashkv` exposes the CUDA PureLRU cache manager to PyTorch and builds a
bounded KV page store on it. The same store backs out-of-tree adapters for
vLLM, SGLang and TensorRT-LLM, so you can use it without changing engine code.

| Module | Purpose |
| --- | --- |
| `mflashkv.lru` | `CudaLRU` (PureLRU binding, CUDA-graph capturable `access_out`), `ReferenceLRU` (CPU model of the same contract), `create_lru` |
| `mflashkv.slot_store` | `SlotStore`: string keys → PureLRU keys → fixed slots in a host, device or file backend |
| `mflashkv.integrations.vllm` | `MFlashKVConnector` (`KVConnectorBase_V1`) |
| `mflashkv.integrations.sglang` | `MFlashKVStorage` (HiCache L3 `HiCacheStorage`) |
| `mflashkv.integrations.tensorrt_llm` | `MFlashKVConnectorScheduler` / `MFlashKVConnectorWorker` (`KvCacheConnectorConfig`) |

## Install

```bash
pip install torch            # any CUDA build of PyTorch
TORCH_CUDA_ARCH_LIST="8.0;9.0" pip install --no-build-isolation ./python
```

The extension compiles `lru/cuda/lru.cu`. PureLRU uses cooperative launches
and warp reductions (`__reduce_add_sync`), so it builds for `sm_80` and newer
(Ampere, Ada, Hopper, Blackwell), not only Hopper. Architectures older than 8.0
are dropped from `TORCH_CUDA_ARCH_LIST`. Set `MFLASHKV_NO_CUDA=1` to install
just the Python code; `create_lru` then falls back to `ReferenceLRU`.

## How the store works

`SlotStore(num_slots, page_bytes, backend)` keeps at most `num_slots` pages.
Each `put` or `get_into` batch runs one PureLRU `access`: hits keep their
slot and become newest, misses take the oldest slots the batch does not touch,
and evicted keys are dropped. A page becomes visible only after its bytes
are written. A failed write or read is reported as a miss.

Slot `i` starts at byte `i * page_bytes`, with `page_bytes` rounded up to
4 KiB. That is the block layout an MFlashKV IoLink uses, so a raw NVMe backend
that issues GPU-initiated reads and writes for slot LBAs can replace the
`file` backend without changing the adapters.

| Tier (`tier` / `MFLASHKV_TIER`) | Storage |
| --- | --- |
| `host` (default) | pinned host memory |
| `device` | GPU memory |
| `file` | `pread`/`pwrite` on a preallocated file or block device (`path`) |

## vLLM

```bash
vllm serve MODEL --kv-transfer-config '{"kv_connector": "MFlashKVConnector",
  "kv_connector_module_path": "mflashkv.integrations.vllm", "kv_role": "kv_both",
  "kv_connector_extra_config": {"capacity": "32GiB", "tier": "host"}}'
```

One page holds one block for every attention layer. Keys are a chained
SHA-256 over full prompt blocks, mixed with `cache_salt` and multimodal
identifiers. The connector loads matched blocks before the forward pass,
saves newly computed full blocks after it (including chunked-prefill
chunks), and reports blocks that fail to load through
`get_block_ids_with_load_errors`.

## SGLang

```bash
python -m sglang.launch_server --model-path MODEL --enable-hierarchical-cache \
  --hicache-storage-backend dynamic \
  --hicache-storage-backend-extra-config '{"backend_name": "mflashkv",
    "module_path": "mflashkv.integrations.sglang", "class_name": "MFlashKVStorage",
    "capacity": "64GiB", "tier": "file", "path": "/mnt/nvme/mflashkv_{rank}.bin"}'
```

HiCache already computes page hashes and moves pages between GPU and host.
This backend is the L3 tier: `batch_set` stores flat host pages,
`batch_get` fills them back, and `batch_exists` returns the length of the
resident prefix.

## TensorRT-LLM

```python
from tensorrt_llm import LLM
from tensorrt_llm.llmapi.llm_args import KvCacheConnectorConfig

llm = LLM(MODEL, backend="pytorch", kv_connector_config=KvCacheConnectorConfig(
    connector_module="mflashkv.integrations.tensorrt_llm",
    connector_scheduler_class="MFlashKVConnectorScheduler",
    connector_worker_class="MFlashKVConnectorWorker"))
```

Configure it with `MFLASHKV_CAPACITY`, `MFLASHKV_TIER`, `MFLASHKV_PATH` and
`MFLASHKV_LRU_DEVICE`. The worker sets `reports_failed_loads`, so if a page is
evicted between lookup and load, TensorRT-LLM restarts only that request
instead of using incomplete KV. Because of that setting, prefix-aware
scheduling reservations are not implemented. Releases without that protocol
(1.3 and earlier) get an error on a failed load instead.

## Limitations

- The vLLM and TensorRT-LLM scheduler and worker share the store inside one
  process. That holds with tensor parallel size 1 (vLLM `UniProcExecutor`, a
  single-GPU TensorRT-LLM executor). With more workers the scheduler sees no
  pages and nothing is loaded. SGLang keeps one store per rank and works with
  any TP size.
- Loads and saves are synchronous around the forward pass; there is no
  layer-wise overlap yet.
- The `file` tier keeps no index on disk, so its contents do not survive a
  restart.
- vLLM speculative-decoding lookahead tokens are not keyed, so loads turn off
  when `num_hash_lookahead_tokens > 0`.

## Tests

```bash
pip install pytest
pytest python/tests
```

The CUDA tests compare `CudaLRU` with `ReferenceLRU` on random workloads and
under CUDA-graph replay, and they run only when a GPU is present. The adapter
tests import the real vLLM and SGLang base classes when those packages are
installed. The TensorRT-LLM test uses a minimal stand-in module when
TensorRT-LLM is missing.

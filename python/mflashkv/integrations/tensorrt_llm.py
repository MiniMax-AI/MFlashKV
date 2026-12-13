"""TensorRT-LLM KV cache connector backed by a PureLRU-managed SlotStore.

Use it with the LLM API::

    from tensorrt_llm.llmapi.llm_args import KvCacheConnectorConfig
    llm = LLM(model, kv_connector_config=KvCacheConnectorConfig(
        connector_module="mflashkv.integrations.tensorrt_llm",
        connector_scheduler_class="MFlashKVConnectorScheduler",
        connector_worker_class="MFlashKVConnectorWorker"))

Configure the tier with environment variables, since the connector config has
no free-form field: ``MFLASHKV_CAPACITY`` (default ``4GiB``), ``MFLASHKV_TIER``
(``host``, ``device`` or ``file``), ``MFLASHKV_PATH`` and ``MFLASHKV_LRU_DEVICE``.

One store page holds one block of the registered KV cache tensor. The scheduler
and the worker share the store in-process, as with a single-GPU executor.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Set, Tuple

import torch
from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import (
    KvCacheConnectorScheduler,
    KvCacheConnectorWorker,
    SchedulerOutput,
)

from ..slot_store import SlotStore
from . import block_keys, get_or_create_store, get_store, parse_size

try:
    from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_layout import valid_page_slots
except ImportError:  # older releases address every block
    def valid_page_slots(page_indices: Iterable[int]):
        return enumerate(page_indices)

logger = logging.getLogger(__name__)

# Releases before the failed-load protocol cannot restart a request whose load came up short.
_RUNTIME_REPORTS_FAILED_LOADS = hasattr(KvCacheConnectorWorker, "reports_failed_loads")


def _store_name(llm_args) -> str:
    return os.environ.get("MFLASHKV_STORE_NAME", f"trtllm:{getattr(llm_args, 'model', '')}")


@dataclass
class MFlashKVTrtMetadata:
    # (store key, page slot, request id)
    loads: List[Tuple[str, int, int]] = field(default_factory=list)
    saves: List[Tuple[str, int, int]] = field(default_factory=list)


class MFlashKVConnectorWorker(KvCacheConnectorWorker):
    reports_failed_loads = True

    def __init__(self, llm_args):
        super().__init__(llm_args)
        self.kv_cache_tensor: Optional[torch.Tensor] = None
        self.store: Optional[SlotStore] = None
        self._failed: Set[int] = set()
        self._dropped: Set[int] = set()

    def register_kv_caches(self, kv_cache_tensor: torch.Tensor):
        self.kv_cache_tensor = kv_cache_tensor
        block = kv_cache_tensor[0]
        page_bytes = block.numel() * block.element_size()
        capacity = parse_size(os.environ.get("MFLASHKV_CAPACITY", "4GiB"))
        tier = os.environ.get("MFLASHKV_TIER", "host")
        self.store = get_or_create_store(_store_name(self._llm_args), lambda: SlotStore(
            max(1, capacity // page_bytes), page_bytes, tier,
            path=os.environ.get("MFLASHKV_PATH", "/tmp/mflashkv_trtllm.bin"),
            lru_device=os.environ.get("MFLASHKV_LRU_DEVICE")))
        logger.info("MFlashKV: %d slots of %d bytes on %s", self.store.num_slots, page_bytes, tier)

    def start_load_kv(self, stream: torch.cuda.Stream):
        meta: MFlashKVTrtMetadata = self._metadata
        if not meta or not meta.loads:
            return
        targets = [self.kv_cache_tensor[slot] for _, slot, _ in meta.loads]
        ok = self.store.get_into([k for k, _, _ in meta.loads], targets)  # blocking copies
        failed = {rid for (_, _, rid), hit in zip(meta.loads, ok) if not hit}
        if failed and not _RUNTIME_REPORTS_FAILED_LOADS:
            raise RuntimeError(f"MFlashKV could not load KV for requests {sorted(failed)}, and this "
                               "TensorRT-LLM release cannot restart them")
        self._failed.update(failed)

    def take_failed_load_requests(self) -> Set[int]:
        failed, self._failed = self._failed, set()
        return failed

    def take_failed_async_load_requests(self) -> Set[int]:
        return set()  # every load is synchronous

    def drop_bound_saves(self, request_ids: Iterable[int]) -> None:
        self._dropped.update(request_ids)

    def wait_for_layer_load(self, layer_idx: int, stream: torch.cuda.Stream):
        pass

    def save_kv_layer(self, layer_idx: int, stream: torch.cuda.Stream):
        pass

    def wait_for_save(self, stream: torch.cuda.Stream):
        meta: MFlashKVTrtMetadata = self._metadata
        dropped, self._dropped = self._dropped, set()
        if not meta or not meta.saves:
            return
        if stream is not None:
            stream.synchronize()  # the forward pass has written every saved block
        saves = [(k, slot) for k, slot, rid in meta.saves if rid not in dropped]
        if saves:
            self.store.put([k for k, _ in saves], [self.kv_cache_tensor[slot] for _, slot in saves])

    def get_finished(self, finished_gen_req_ids: List[int],
                     started_loading_req_ids: List[int]) -> Tuple[List[int], List[int]]:
        return [], []


@dataclass
class _ReqState:
    salt: str
    tokens: List[int] = field(default_factory=list)
    slots: dict = field(default_factory=dict)  # block ordinal -> page slot
    num_blocks: int = 0
    saved: Set[int] = field(default_factory=set)


class MFlashKVConnectorScheduler(KvCacheConnectorScheduler):
    requires_block_aligned_reuse = True

    def __init__(self, llm_args):
        super().__init__(llm_args)
        self.block_size = self._llm_args.kv_cache_config.tokens_per_block
        self.pending_loads: dict = {}
        self.reqs: dict = {}

    def get_num_new_matched_tokens(self, request, num_computed_tokens: int) -> Tuple[int, bool]:
        self.pending_loads[request.request_id] = []
        store = get_store(_store_name(self._llm_args))
        if store is None or num_computed_tokens % self.block_size:
            return 0, False
        tokens = request.get_tokens(0)
        first = num_computed_tokens // self.block_size
        # The engine must compute at least one prompt token itself.
        limit = (len(tokens) - 1) // self.block_size
        keys = block_keys(tokens, self.block_size, limit, repr(request.cache_salt))
        hits = store.prefix_hits(keys[first:])
        self.pending_loads[request.request_id] = keys[first:first + hits]
        return hits * self.block_size, False

    def _update(self, req, state: _ReqState) -> None:
        state.tokens.extend(req.new_tokens)
        for ordinal, slot in valid_page_slots(req.new_block_ids):
            state.slots[state.num_blocks + ordinal] = slot
        state.num_blocks += len(req.new_block_ids)

    def _plan_saves(self, meta, rid, state: _ReqState, computed_end: int, store) -> None:
        full = min(computed_end, len(state.tokens)) // self.block_size
        todo = [o for o in range(full) if o not in state.saved and o in state.slots]
        if not todo:
            return
        keys = block_keys(state.tokens, self.block_size, full, state.salt)
        for o in todo:
            state.saved.add(o)
            if store is None or keys[o] not in store:
                meta.saves.append((keys[o], state.slots[o], rid))

    def build_connector_meta(self, scheduler_output: SchedulerOutput):
        meta = MFlashKVTrtMetadata()
        store = get_store(_store_name(self._llm_args))
        for req in scheduler_output.new_requests:
            state = self.reqs[req.request_id] = _ReqState(repr(req.cache_salt))
            self._update(req, state)
            first = req.computed_position // self.block_size
            pending = self.pending_loads.get(req.request_id, [])
            for ordinal, key in enumerate(pending, first):
                state.saved.add(ordinal)
                if ordinal in state.slots:
                    meta.loads.append((key, state.slots[ordinal], req.request_id))
            computed = max(req.computed_position, (first + len(pending)) * self.block_size)
            self._plan_saves(meta, req.request_id, state, computed + req.num_scheduled_tokens, store)
        for req in scheduler_output.cached_requests:
            state = self.reqs.get(req.request_id)
            if state is None:
                continue
            self._update(req, state)
            self._plan_saves(meta, req.request_id, state, req.computed_position + req.num_scheduled_tokens,
                             store)
        self.pending_loads = {}
        return meta

    def request_finished(self, request, cache_block_ids: List[int]) -> bool:
        self.reqs.pop(request.request_id, None)
        return False

    def update_state_after_alloc(self, request, block_ids: List[int]):
        pass

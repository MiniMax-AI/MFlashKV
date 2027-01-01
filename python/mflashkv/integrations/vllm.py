"""vLLM v1 KV connector backed by a PureLRU-managed SlotStore.

Run vLLM with::

    vllm serve MODEL --kv-transfer-config '{"kv_connector": "MFlashKVConnector",
        "kv_connector_module_path": "mflashkv.integrations.vllm", "kv_role": "kv_both",
        "kv_connector_extra_config": {"capacity": "32GiB", "tier": "host"}}'

One store page holds one KV block for every attention layer. Pages are keyed
by a chained hash of the prompt's full blocks, so a hit means the whole prefix
up to that block matches. ``kv_connector_extra_config`` accepts ``capacity``,
``tier`` (``host``, ``device`` or ``file``), ``path`` and ``lru_device``.

The scheduler and the worker share the store through this process, which
holds when the engine core runs the model itself (tensor parallel size 1).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
)

from ..slot_store import SlotStore
from . import block_keys, get_or_create_store, get_store, parse_size

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

logger = logging.getLogger(__name__)


@dataclass
class MFlashKVConnectorMetadata(KVConnectorMetadata):
    # (store key, vLLM block id)
    loads: List[Tuple[str, int]] = field(default_factory=list)
    saves: List[Tuple[str, int]] = field(default_factory=list)


@dataclass
class _ReqState:
    tokens: List[int]
    salt: str
    block_ids: List[int] = field(default_factory=list)
    saved: Set[int] = field(default_factory=set)
    load: List[int] = field(default_factory=list)  # ordinals matched externally


class MFlashKVConnector(KVConnectorBase_V1):

    def __init__(self, vllm_config: "VllmConfig", role: KVConnectorRole,
                 kv_cache_config: Optional["KVCacheConfig"] = None):
        super().__init__(vllm_config=vllm_config, role=role, kv_cache_config=kv_cache_config)
        extra = dict(self._kv_transfer_config.kv_connector_extra_config or {})
        self._block_size = vllm_config.cache_config.block_size
        self._capacity = parse_size(extra.get("capacity", "4GiB"))
        self._tier = extra.get("tier", "host")
        self._path = extra.get("path", "/tmp/mflashkv_vllm.bin")
        self._lru_device = extra.get("lru_device")
        self._store_name = extra.get("store_name", f"vllm:{vllm_config.model_config.model}")
        self._num_blocks = getattr(kv_cache_config, "num_blocks", None)
        self._lookahead = getattr(vllm_config, "num_hash_lookahead_tokens", 0) or 0
        if self._lookahead:
            logger.warning("MFlashKVConnector does not key speculative lookahead tokens; loads are disabled")
        # Scheduler state
        self._reqs: Dict[str, _ReqState] = {}
        # Worker state
        self._layers: List[Tuple[str, torch.Tensor, int]] = []
        self._layer_bytes: List[int] = []
        self._store: Optional[SlotStore] = None
        self._load_errors: Set[int] = set()

    # ------------------------------------------------------------------ worker

    def _block_view(self, t: torch.Tensor, dim: int, block: int) -> torch.Tensor:
        return t[block] if dim == 0 else t[:, block]

    def register_kv_caches(self, kv_caches: Dict[str, torch.Tensor]) -> None:
        seen = set()
        for name, t in kv_caches.items():
            if t.data_ptr() in seen:  # layers that share one cache tensor
                continue
            seen.add(t.data_ptr())
            n = self._num_blocks
            if n is not None and t.shape[0] != n and t.dim() > 1 and t.shape[1] == n:
                dim = 1  # [2, num_blocks, ...] layouts
            else:
                dim = 0
            self._layers.append((name, t, dim))
            view = self._block_view(t, dim, 0)
            self._layer_bytes.append(view.numel() * view.element_size())
        page_bytes = sum(self._layer_bytes)
        self._store = get_or_create_store(self._store_name, lambda: SlotStore(
            max(1, self._capacity // page_bytes), page_bytes, self._tier, path=self._path,
            lru_device=self._lru_device))
        logger.info("MFlashKV: %d layers, %d bytes per block page, %d slots on %s", len(self._layers),
                    page_bytes, self._store.num_slots, self._tier)

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs: Any) -> None:
        meta = self._get_connector_metadata()
        assert isinstance(meta, MFlashKVConnectorMetadata)
        if not meta.loads or self._store is None:
            return
        device = self._layers[0][1].device
        staging = torch.empty((len(meta.loads), self._store.page_bytes), dtype=torch.uint8, device=device)
        total = sum(self._layer_bytes)
        rows = [staging[i, :total] for i in range(len(meta.loads))]
        ok = self._store.get_into([k for k, _ in meta.loads], rows)
        for (key, block), row, hit in zip(meta.loads, rows, ok):
            if not hit:
                self._load_errors.add(block)
                continue
            off = 0
            for (_, t, dim), nbytes in zip(self._layers, self._layer_bytes):
                dst = self._block_view(t, dim, block)
                dst.copy_(row[off:off + nbytes].view(dst.dtype).reshape(dst.shape))
                off += nbytes

    def wait_for_layer_load(self, layer_name: str) -> None:
        return  # start_load_kv finishes every load before the forward pass

    def save_kv_layer(self, layer_name: str, kv_layer: torch.Tensor, attn_metadata: Any, **kwargs: Any) -> None:
        return  # whole-block pages are written in wait_for_save

    def wait_for_save(self) -> None:
        meta = self._get_connector_metadata()
        assert isinstance(meta, MFlashKVConnectorMetadata)
        if not meta.saves or self._store is None:
            return
        pages = [torch.cat([self._block_view(t, dim, block).reshape(-1).view(torch.uint8)
                            for _, t, dim in self._layers]) for _, block in meta.saves]
        self._store.put([k for k, _ in meta.saves], pages)

    def get_block_ids_with_load_errors(self) -> Set[int]:
        errors, self._load_errors = self._load_errors, set()
        return errors

    # --------------------------------------------------------------- scheduler

    @staticmethod
    def _salt(request: "Request") -> str:
        mm = [getattr(f, "identifier", "") for f in (getattr(request, "mm_features", None) or [])]
        return repr((getattr(request, "cache_salt", None), mm))

    def get_num_new_matched_tokens(self, request: "Request", num_computed_tokens: int) -> Tuple[int, bool]:
        tokens = list(request.prompt_token_ids or [])
        state = self._reqs[request.request_id] = _ReqState(tokens, self._salt(request))
        store = get_store(self._store_name)
        if store is None or self._lookahead or num_computed_tokens % self._block_size:
            return 0, False
        # vLLM must compute at least one prompt token itself.
        limit = (len(tokens) - 1) // self._block_size
        first = num_computed_tokens // self._block_size
        keys = block_keys(tokens, self._block_size, limit, state.salt)
        hits = store.prefix_hits(keys[first:])
        state.load = list(range(first, first + hits))
        return hits * self._block_size, False

    def update_state_after_alloc(self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int):
        if num_external_tokens == 0 and request.request_id in self._reqs:
            self._reqs[request.request_id].load = []

    def _plan_saves(self, meta: MFlashKVConnectorMetadata, rid: str, state: _ReqState, computed_end: int):
        store = get_store(self._store_name)
        full = min(computed_end, len(state.tokens)) // self._block_size
        full = min(full, len(state.block_ids))
        todo = [o for o in range(full) if o not in state.saved and o not in state.load]
        if not todo:
            return
        keys = block_keys(state.tokens, self._block_size, full, state.salt)
        for o in todo:
            state.saved.add(o)
            if store is None or keys[o] not in store:
                meta.saves.append((keys[o], state.block_ids[o]))

    def build_connector_meta(self, scheduler_output: "SchedulerOutput") -> KVConnectorMetadata:
        meta = MFlashKVConnectorMetadata()
        scheduled = scheduler_output.num_scheduled_tokens
        for new_req in scheduler_output.scheduled_new_reqs:
            rid = new_req.req_id
            state = self._reqs.get(rid)
            if state is None:
                state = self._reqs[rid] = _ReqState(list(new_req.prompt_token_ids or []), self._salt(new_req))
            state.block_ids = list(new_req.block_ids[0])
            if state.load:
                keys = block_keys(state.tokens, self._block_size, state.load[-1] + 1, state.salt)
                meta.loads.extend((keys[o], state.block_ids[o]) for o in state.load)
                state.saved.update(state.load)
            self._plan_saves(meta, rid, state, new_req.num_computed_tokens + scheduled.get(rid, 0))
        cached = scheduler_output.scheduled_cached_reqs
        resumed = set(getattr(cached, "resumed_req_ids", ()) or ())
        resumed_flags = getattr(cached, "resumed_from_preemption", None)
        for i, rid in enumerate(getattr(cached, "req_ids", [])):
            state = self._reqs.get(rid)
            if state is None:
                continue
            new_ids = cached.new_block_ids[i]
            was_resumed = rid in resumed or (resumed_flags is not None and resumed_flags[i])
            if was_resumed:
                state.block_ids, state.saved, state.load = [], set(), []
            if new_ids is not None:
                state.block_ids.extend(new_ids[0])
            self._plan_saves(meta, rid, state, cached.num_computed_tokens[i] + scheduled.get(rid, 0))
            state.load = []
        for new_req in scheduler_output.scheduled_new_reqs:
            self._reqs[new_req.req_id].load = []
        return meta

    def request_finished(self, request: "Request", block_ids: List[int]) -> Tuple[bool, Optional[dict]]:
        self._reqs.pop(request.request_id, None)
        return False, None

    def shutdown(self) -> None:
        self._store = None

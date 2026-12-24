"""SGLang HiCache L3 backend that stores pages in a PureLRU-managed SlotStore.

Launch SGLang with::

    --enable-hierarchical-cache --hicache-storage-backend dynamic \
    --hicache-storage-backend-extra-config '{"backend_name": "mflashkv",
        "module_path": "mflashkv.integrations.sglang", "class_name": "MFlashKVStorage",
        "capacity": "64GiB", "tier": "file", "path": "/mnt/nvme/mflashkv.bin"}'

Extra-config keys besides the three SGLang requires:

``capacity``  total bytes for the tier (default ``"4GiB"``)
``tier``      ``host``, ``device`` or ``file`` (default ``host``)
``path``      file or block device for the ``file`` tier; ``{rank}`` expands per TP rank
``lru_device`` where PureLRU runs (default ``cuda`` when available)
"""

from __future__ import annotations

import logging
from typing import Any, List, Optional

import torch
from sglang.srt.mem_cache.hicache_storage import HiCacheStorage, HiCacheStorageConfig

from ..slot_store import SlotStore
from . import parse_size

logger = logging.getLogger(__name__)


class MFlashKVStorage(HiCacheStorage):

    def __init__(self, storage_config: HiCacheStorageConfig, kwargs: Optional[dict] = None):
        cfg = dict(getattr(storage_config, "extra_config", None) or {})
        cfg.update(kwargs or {})
        self.capacity = parse_size(cfg.get("capacity", "4GiB"))
        self.tier = cfg.get("tier", "host")
        rank = getattr(storage_config, "tp_rank", 0)
        self.path = cfg.get("path", "/tmp/mflashkv_sglang_{rank}.bin").format(rank=rank)
        self.lru_device = cfg.get("lru_device")
        model = "-".join((getattr(storage_config, "model_name", None) or "").split("/"))
        shard = ""
        if getattr(storage_config, "pp_size", 1) > 1:
            shard += f"_{storage_config.pp_size}_{storage_config.pp_rank}"
        if getattr(storage_config, "attn_cp_size", 1) > 1:
            shard += f"_cp{storage_config.attn_cp_rank}_{storage_config.attn_cp_size}"
        replicated = getattr(storage_config, "is_rank_replicated", getattr(storage_config, "is_mla_model", False))
        # The store is private to this rank; the suffix keeps keys from different
        # layouts apart when several ranks share one file tier.
        self.suffix = (f"_{model}{shard}" if replicated
                       else f"_{model}_{rank}_{getattr(storage_config, 'tp_size', 1)}{shard}")
        self.store: Optional[SlotStore] = None

    def _ensure_store(self, page_bytes: int) -> SlotStore:
        if self.store is None:
            num_slots = max(1, self.capacity // page_bytes)
            self.store = SlotStore(num_slots, page_bytes, self.tier, path=self.path, lru_device=self.lru_device)
            logger.info("MFlashKV HiCache tier: %d slots of %d bytes on %s", num_slots,
                        self.store.page_bytes, self.tier)
        return self.store

    def register_mem_pool_host(self, mem_pool_host) -> None:
        super().register_mem_pool_host(mem_pool_host)
        try:
            page = mem_pool_host.get_dummy_flat_data_page()
        except Exception:
            return  # created on the first set instead
        self._ensure_store(page.numel() * page.element_size())

    def _key(self, key: str) -> str:
        return key + self.suffix

    def get(self, key: str, target_location: Optional[Any] = None, target_sizes: Optional[Any] = None):
        return self.batch_get([key], [target_location])[0]

    def batch_get(self, keys: List[str], target_locations: Optional[Any] = None,
                  target_sizes: Optional[Any] = None) -> List[Optional[torch.Tensor]]:
        if self.store is None or target_locations is None:
            return [None] * len(keys)
        ok = self.store.get_into([self._key(k) for k in keys], target_locations)
        return [t if hit else None for t, hit in zip(target_locations, ok)]

    def set(self, key: str, value: Optional[Any] = None, target_location: Optional[Any] = None,
            target_sizes: Optional[Any] = None) -> bool:
        return self.batch_set([key], [value])

    def batch_set(self, keys: List[str], values: Optional[Any] = None, target_locations: Optional[Any] = None,
                  target_sizes: Optional[Any] = None) -> bool:
        if not keys:
            return True
        if values is None:
            return False
        store = self._ensure_store(values[0].numel() * values[0].element_size())
        return all(store.put([self._key(k) for k in keys], values))

    def exists(self, key: str) -> bool:
        return self.store is not None and self._key(key) in self.store

    def batch_exists(self, keys: List[str], extra_info: Optional[Any] = None) -> int:
        if self.store is None:
            return 0
        return self.store.prefix_hits([self._key(k) for k in keys])

    def clear(self) -> None:
        if self.store is not None:
            self.store.clear()

    def close(self) -> None:
        if self.store is not None:
            self.store.close()
            self.store = None

    def mflashkv_stats(self) -> Optional[dict]:
        # Kept apart from get_stats(), whose return type SGLang's metrics collector defines.
        return None if self.store is None else dict(self.store.stats, resident=len(self.store))

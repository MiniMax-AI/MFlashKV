"""Inference-engine adapters built on :class:`mflashkv.slot_store.SlotStore`.

Each adapter is loaded by its engine's out-of-tree plugin mechanism, so no
engine source change is needed:

* ``mflashkv.integrations.vllm`` -- ``KVConnectorBase_V1`` via ``kv_connector_module_path``
* ``mflashkv.integrations.sglang`` -- HiCache L3 storage via ``--hicache-storage-backend dynamic``
* ``mflashkv.integrations.tensorrt_llm`` -- ``KvCacheConnectorConfig`` scheduler and worker
"""

from __future__ import annotations

import hashlib
import threading
from typing import Callable, Dict, List, Optional

from ..slot_store import SlotStore

_stores: Dict[str, SlotStore] = {}
_lock = threading.Lock()


def get_store(name: str) -> Optional[SlotStore]:
    """Return the store a worker published under ``name`` in this process."""
    with _lock:
        return _stores.get(name)


def get_or_create_store(name: str, factory: Callable[[], SlotStore]) -> SlotStore:
    """Share one store between an engine's scheduler-side and worker-side objects."""
    with _lock:
        store = _stores.get(name)
        if store is None:
            store = _stores[name] = factory()
        return store


def release_store(name: str) -> None:
    with _lock:
        store = _stores.pop(name, None)
    if store is not None:
        store.close()


def block_keys(tokens, block_size: int, num_blocks: int, salt: str = "") -> List[str]:
    """Chained keys: key ``i`` covers tokens ``[0, (i + 1) * block_size)`` and ``salt``."""
    keys, prev = [], hashlib.sha256(salt.encode()).digest()
    for i in range(num_blocks):
        chunk = tokens[i * block_size:(i + 1) * block_size]
        prev = hashlib.sha256(prev + repr(list(chunk)).encode()).digest()
        keys.append(prev.hex()[:40])
    return keys


def parse_size(value) -> int:
    """Parse ``4096``, ``"64MiB"`` or ``"2GB"`` into bytes."""
    if isinstance(value, int):
        return value
    text = str(value).strip().upper().replace(" ", "")
    units = {"KIB": 1 << 10, "MIB": 1 << 20, "GIB": 1 << 30, "TIB": 1 << 40,
             "KB": 10**3, "MB": 10**6, "GB": 10**9, "TB": 10**12, "B": 1}
    for unit, scale in units.items():
        if text.endswith(unit):
            return int(float(text[: -len(unit)]) * scale)
    return int(text)

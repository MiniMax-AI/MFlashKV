"""Fixed-capacity page store indexed by PureLRU.

Each page lives in one physical slot of a backend. String keys map to integer
PureLRU keys, and PureLRU decides which slot a new page replaces. Slot ``i``
starts at byte ``i * page_bytes``; with ``page_bytes`` a multiple of 4 KiB this
is the same layout an MFlashKV IoLink uses for 4 KiB NVMe blocks.
"""

from __future__ import annotations

import os
import threading
from typing import Dict, List, Optional, Sequence, Union

import torch

from .lru import create_lru

BLOCK_BYTES = 4096


def _as_bytes(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().reshape(-1).view(torch.uint8)


class TensorBackend:
    """Slots in a tensor on the host (pinned when CUDA is present) or on a GPU."""

    def __init__(self, num_slots: int, page_bytes: int, device: Union[str, torch.device] = "cpu"):
        device = torch.device(device)
        pin = device.type == "cpu" and torch.cuda.is_available()
        self.pool = torch.empty((num_slots, page_bytes), dtype=torch.uint8, device=device, pin_memory=pin)

    def write(self, slot: int, src: torch.Tensor) -> None:
        self.pool[slot, : src.numel()].copy_(src)

    def read(self, slot: int, dst: torch.Tensor) -> None:
        dst.copy_(self.pool[slot, : dst.numel()])

    def flush(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def close(self) -> None:
        self.pool = None


class FileBackend:
    """Slots in one preallocated file or raw block device.

    Point ``path`` at a file on the NVMe drive that should hold the tier. The
    file is sparse until slots are written.
    """

    def __init__(self, num_slots: int, page_bytes: int, path: str):
        self.page_bytes = page_bytes
        self.path = path
        self.fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        size = num_slots * page_bytes
        if os.fstat(self.fd).st_size < size:
            os.ftruncate(self.fd, size)

    def write(self, slot: int, src: torch.Tensor) -> None:
        data = src.cpu().numpy().tobytes()
        if os.pwrite(self.fd, data, slot * self.page_bytes) != len(data):
            raise OSError(f"short write to slot {slot}")

    def read(self, slot: int, dst: torch.Tensor) -> None:
        n = dst.numel()
        data = os.pread(self.fd, n, slot * self.page_bytes)
        if len(data) != n:
            raise OSError(f"short read from slot {slot}")
        dst.copy_(torch.frombuffer(bytearray(data), dtype=torch.uint8))

    def flush(self) -> None:
        os.fsync(self.fd)

    def close(self) -> None:
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1


def make_backend(kind: str, num_slots: int, page_bytes: int, path: Optional[str] = None,
                 device: Optional[str] = None):
    if kind == "host":
        return TensorBackend(num_slots, page_bytes, "cpu")
    if kind == "device":
        return TensorBackend(num_slots, page_bytes, device or "cuda")
    if kind == "file":
        if not path:
            raise ValueError("the file backend needs a path")
        return FileBackend(num_slots, page_bytes, path)
    raise ValueError(f"unknown backend {kind!r}; expected host, device or file")


class SlotStore:
    """A bounded key/page store whose replacement policy runs in PureLRU.

    A page is visible only after its bytes are written. A failed write or read
    reports a miss, never partial data.
    """

    def __init__(self, num_slots: int, page_bytes: int, backend="host", *, path: Optional[str] = None,
                 lru_device: Optional[Union[str, torch.device]] = None, align: int = BLOCK_BYTES):
        if num_slots <= 0 or page_bytes <= 0:
            raise ValueError("num_slots and page_bytes must be positive")
        self.num_slots = num_slots
        self.page_bytes = (page_bytes + align - 1) // align * align if align else page_bytes
        if isinstance(backend, str):
            backend = make_backend(backend, num_slots, self.page_bytes, path)
        self.backend = backend
        # Resident and tombstoned keys together never exceed num_slots, so a
        # batch of up to num_slots new keys always finds free integer keys.
        self.num_keys = 2 * num_slots
        self.lru = create_lru(self.num_keys, num_slots, lru_device)
        self._ids: Dict[str, int] = {}
        self._names: List[Optional[str]] = [None] * self.num_keys
        self._sizes: List[int] = [0] * self.num_keys
        self._free = list(range(self.num_keys - 1, -1, -1))
        self._lock = threading.RLock()
        self.stats = {"puts": 0, "hits": 0, "misses": 0, "evictions": 0, "errors": 0}

    def __len__(self) -> int:
        return len(self._ids)

    def __contains__(self, name: str) -> bool:
        return name in self._ids

    def _ids_tensor(self, ids: Sequence[int]) -> torch.Tensor:
        return torch.tensor(list(ids), dtype=torch.int32, device=self.lru.device)

    def _release(self, evicted: Sequence[int]) -> None:
        for key in evicted:
            if key < 0:
                continue
            name = self._names[key]
            if name is not None:
                del self._ids[name]
                self._names[key] = None
                self.stats["evictions"] += 1
            self._free.append(key)

    def _drop(self, key: int) -> None:
        # The integer key keeps its slot as a tombstone until PureLRU evicts it.
        name = self._names[key]
        if name is not None:
            del self._ids[name]
            self._names[key] = None

    def exists(self, names: Sequence[str]) -> List[bool]:
        with self._lock:
            return [n in self._ids for n in names]

    def prefix_hits(self, names: Sequence[str]) -> int:
        with self._lock:
            for i, n in enumerate(names):
                if n not in self._ids:
                    return i
            return len(names)

    def put(self, names: Sequence[str], pages: Sequence[torch.Tensor], overwrite: bool = False) -> List[bool]:
        """Store pages; existing keys are refreshed and kept unless ``overwrite``."""
        if len(names) != len(pages):
            raise ValueError("names and pages differ in length")
        latest = {n: i for i, n in enumerate(names)}
        order = [i for i, n in enumerate(names) if latest[n] == i]
        ok = [False] * len(names)
        with self._lock:
            for start in range(0, len(order), self.num_slots):
                for i, good in self._put_batch(names, pages, order[start:start + self.num_slots], overwrite):
                    ok[i] = good
        return [ok[latest[n]] for n in names]

    def _put_batch(self, names, pages, idx, overwrite):
        data = []
        for i in idx:
            b = _as_bytes(pages[i])
            if b.numel() > self.page_bytes:
                raise ValueError(f"page {names[i]!r} has {b.numel()} bytes; the slot holds {self.page_bytes}")
            data.append(b)
        keys, fresh = [], []
        for i in idx:
            key = self._ids.get(names[i])
            fresh.append(key is None)
            keys.append(self._free.pop() if key is None else key)
        slots, misses, evicted = (t.tolist() for t in self.lru.access(self._ids_tensor(keys)))
        self._release(evicted)
        for k, i, new in zip(keys, idx, fresh):
            if new:
                self._names[k] = names[i]
                self._ids[names[i]] = k
        results = []
        for k, i, b, slot, new, miss in zip(keys, idx, data, slots, fresh, misses):
            if new != miss:
                raise RuntimeError(f"PureLRU state diverged for {names[i]!r}")
            if not (new or overwrite):
                results.append((i, True))
                continue
            try:
                self.backend.write(slot, b)
                self._sizes[k] = b.numel()
                self.stats["puts"] += 1
                results.append((i, True))
            except Exception:
                self.stats["errors"] += 1
                self._drop(k)
                results.append((i, False))
        return results

    def get_into(self, names: Sequence[str], targets: Sequence[torch.Tensor]) -> List[bool]:
        """Fill ``targets`` from resident pages and refresh their recency."""
        if len(names) != len(targets):
            raise ValueError("names and targets differ in length")
        with self._lock:
            hits = [(i, self._ids[n]) for i, n in enumerate(names) if n in self._ids]
            seen, unique = set(), []
            for i, k in hits:
                if k not in seen:
                    seen.add(k)
                    unique.append(k)
            ok = [False] * len(names)
            slot_of = {}
            for start in range(0, len(unique), self.num_slots):
                part = unique[start:start + self.num_slots]
                slots, misses, evicted = (t.tolist() for t in self.lru.access(self._ids_tensor(part)))
                if any(misses) or any(e >= 0 for e in evicted):
                    raise RuntimeError("PureLRU reported a miss for a resident key")
                slot_of.update(zip(part, slots))
            for i, k in hits:
                dst = targets[i]
                if dst.numel() * dst.element_size() != self._sizes[k]:
                    self.stats["errors"] += 1
                    continue
                buf = dst.reshape(-1).view(torch.uint8) if dst.is_contiguous() else None
                try:
                    if buf is not None:
                        self.backend.read(slot_of[k], buf)
                    else:
                        tmp = torch.empty(self._sizes[k], dtype=torch.uint8, device=dst.device)
                        self.backend.read(slot_of[k], tmp)
                        dst.copy_(tmp.view(dst.dtype).reshape(dst.shape))
                    ok[i] = True
                except Exception:
                    self.stats["errors"] += 1
                    self._drop(k)
            self.stats["hits"] += sum(ok)
            self.stats["misses"] += len(names) - sum(ok)
            return ok

    def clear(self) -> None:
        with self._lock:
            self.lru.seed([])
            self._ids.clear()
            self._names = [None] * self.num_keys
            self._sizes = [0] * self.num_keys
            self._free = list(range(self.num_keys - 1, -1, -1))

    def close(self) -> None:
        with self._lock:
            self.backend.close()
            self.lru.close()

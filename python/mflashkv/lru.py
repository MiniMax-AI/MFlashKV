"""Python front end for the PureLRU cache manager.

``create_lru`` returns the CUDA implementation when the extension is built and a
CUDA device is requested. ``ReferenceLRU`` implements the same contract on the
CPU; it is used for testing and for hosts without a GPU.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Optional, Sequence, Tuple

import torch

try:
    from . import _lru_cuda  # type: ignore[attr-defined]
except ImportError:  # extension not built
    _lru_cuda = None

AccessResult = Tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def cuda_available() -> bool:
    return _lru_cuda is not None and torch.cuda.is_available()


class CudaLRU:
    """PureLRU on one GPU. All key and slot tensors are int32 on that GPU."""

    def __init__(self, num_keys: int, num_slots: int, device: Optional[torch.device] = None):
        if _lru_cuda is None:
            raise RuntimeError("mflashkv was built without the CUDA extension")
        device = torch.device(device if device is not None else "cuda")
        if device.type != "cuda":
            raise ValueError(f"CudaLRU needs a CUDA device, got {device}")
        self.device = torch.device("cuda", device.index if device.index is not None else torch.cuda.current_device())
        self._lru = _lru_cuda.PureLRU(num_keys, num_slots, self.device.index)
        self.num_keys = num_keys
        self.num_slots = num_slots

    def seed(self, keys: Sequence[int], order: Optional[Sequence[int]] = None) -> None:
        self._lru.seed(list(keys), None if order is None else list(order))

    def access_out(self, keys: torch.Tensor, count: torch.Tensor, slots: torch.Tensor,
                   misses: torch.Tensor, evicted: Optional[torch.Tensor] = None) -> None:
        """Graph-capturable form: ``count`` is a one-element device tensor."""
        self._lru.access_out(keys, count, slots, misses, evicted)

    def access(self, keys: torch.Tensor) -> AccessResult:
        keys = keys.to(self.device, torch.int32).contiguous()
        n = keys.numel()
        if n > self.num_slots:
            raise ValueError(f"batch of {n} keys exceeds {self.num_slots} slots")
        count = torch.tensor([n], dtype=torch.int32, device=self.device)
        slots = torch.empty_like(keys)
        misses = torch.empty(n, dtype=torch.bool, device=self.device)
        evicted = torch.empty_like(keys)
        if n:
            self._lru.access_out(keys, count, slots, misses, evicted)
        return slots, misses, evicted

    def lookup(self, keys: torch.Tensor) -> torch.Tensor:
        return self._lru.lookup(keys.to(self.device, torch.int32).contiguous())

    def close(self) -> None:
        self._lru.close()


class ReferenceLRU:
    """CPU implementation of the PureLRU contract.

    Hits keep their slots, misses take the oldest slots that the batch does not
    reference, and input order defines recency with the last key newest.
    """

    def __init__(self, num_keys: int, num_slots: int, device: Optional[torch.device] = None):
        if num_keys <= 0 or num_slots <= 0:
            raise ValueError("num_keys and num_slots must be positive")
        self.num_keys = num_keys
        self.num_slots = num_slots
        self.device = torch.device("cpu")
        self.seed([])

    def seed(self, keys: Sequence[int], order: Optional[Sequence[int]] = None) -> None:
        if len(keys) > self.num_slots:
            raise ValueError("more seed keys than slots")
        if order is None:
            order = list(range(len(keys), self.num_slots)) + list(range(len(keys)))
        elif sorted(order) != list(range(self.num_slots)):
            raise ValueError("order must be a permutation of all slots")
        self._slot_key = [-1] * self.num_slots
        self._directory = {}
        for slot, key in enumerate(keys):
            if key >= 0:
                self._check_key(key)
                if key in self._directory:
                    raise ValueError(f"duplicate seed key {key}")
                self._slot_key[slot] = key
                self._directory[key] = slot
        # Empty slots are older than every resident key.
        empty = [s for s in order if self._slot_key[s] < 0]
        used = [s for s in order if self._slot_key[s] >= 0]
        self._order: "OrderedDict[int, None]" = OrderedDict((s, None) for s in empty + used)

    def _check_key(self, key: int) -> None:
        if not 0 <= key < self.num_keys:
            raise ValueError(f"key {key} out of range [0, {self.num_keys})")

    def access(self, keys: torch.Tensor) -> AccessResult:
        ks = [int(k) for k in keys.reshape(-1).tolist()]
        if len(ks) > self.num_slots:
            raise ValueError(f"batch of {len(ks)} keys exceeds {self.num_slots} slots")
        if len(set(ks)) != len(ks):
            raise ValueError("keys must be distinct")
        for k in ks:
            self._check_key(k)
        referenced = {self._directory[k] for k in ks if k in self._directory}
        num_misses = sum(1 for k in ks if k not in self._directory)
        victims = []
        if num_misses:
            for s in self._order:
                if s not in referenced:
                    victims.append(s)
                    if len(victims) == num_misses:
                        break
        slots, misses, evicted = [], [], []
        it = iter(victims)
        for k in ks:
            if k in self._directory:
                slots.append(self._directory[k])
                misses.append(False)
                evicted.append(-1)
                continue
            s = next(it)
            old = self._slot_key[s]
            if old >= 0:
                del self._directory[old]
            self._slot_key[s] = k
            self._directory[k] = s
            slots.append(s)
            misses.append(True)
            evicted.append(old)
        for s in slots:
            self._order.move_to_end(s)
        return (torch.tensor(slots, dtype=torch.int32), torch.tensor(misses, dtype=torch.bool),
                torch.tensor(evicted, dtype=torch.int32))

    def lookup(self, keys: torch.Tensor) -> torch.Tensor:
        return torch.tensor([self._directory.get(int(k), -1) for k in keys.reshape(-1).tolist()],
                            dtype=torch.int32)

    def close(self) -> None:
        pass


def create_lru(num_keys: int, num_slots: int, device: Optional[torch.device] = None):
    """Create a PureLRU on ``device``; CPU or ``None`` without CUDA selects the reference."""
    device = torch.device(device) if device is not None else None
    if device is None:
        device = torch.device("cuda") if cuda_available() else torch.device("cpu")
    if device.type == "cuda":
        return CudaLRU(num_keys, num_slots, device)
    return ReferenceLRU(num_keys, num_slots, device)

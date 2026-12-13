import pytest
import torch

from mflashkv.lru import cuda_available
from mflashkv.slot_store import SlotStore, TensorBackend

LRU_DEVICES = ["cpu"] + (["cuda"] if cuda_available() else [])


def page(v, n=1024, dtype=torch.float16):
    return torch.full((n,), float(v), dtype=dtype)


@pytest.mark.parametrize("lru_device", LRU_DEVICES)
def test_put_get_round_trip_and_eviction(lru_device):
    store = SlotStore(4, 2048, "host", lru_device=lru_device)
    assert store.page_bytes == 4096
    assert store.put(["a", "b", "c", "d"], [page(i) for i in range(4)]) == [True] * 4
    out = [torch.empty(1024, dtype=torch.float16) for _ in range(2)]
    assert store.get_into(["a", "zz"], out) == [True, False]
    assert torch.equal(out[0], page(0))
    store.put(["e"], [page(4)])  # "b" is now the oldest
    assert store.exists(["a", "b", "c", "d", "e"]) == [True, False, True, True, True]
    assert store.stats["evictions"] == 1


@pytest.mark.parametrize("lru_device", LRU_DEVICES)
def test_batches_larger_than_the_pool_keep_the_newest(lru_device):
    store = SlotStore(3, 4096, "host", lru_device=lru_device)
    names = [f"k{i}" for i in range(8)]
    assert all(store.put(names, [page(i) for i in range(8)]))
    assert store.exists(names) == [False] * 5 + [True] * 3
    for _ in range(5):  # integer keys are recycled without running out
        store.put(names, [page(i) for i in range(8)])
    assert len(store) == 3


def test_prefix_hits_and_duplicates():
    store = SlotStore(8, 4096, "host", lru_device="cpu")
    store.put(["x", "y", "x"], [page(1), page(2), page(3)])
    out = torch.empty(1024, dtype=torch.float16)
    assert store.get_into(["x"], [out]) == [True] and torch.equal(out, page(3))
    assert store.prefix_hits(["x", "y", "q", "x"]) == 2


def test_existing_pages_are_kept_unless_overwritten():
    store = SlotStore(2, 4096, "host", lru_device="cpu")
    store.put(["a"], [page(1)])
    store.put(["a"], [page(2)])
    out = torch.empty(1024, dtype=torch.float16)
    store.get_into(["a"], [out])
    assert torch.equal(out, page(1))
    store.put(["a"], [page(2)], overwrite=True)
    store.get_into(["a"], [out])
    assert torch.equal(out, page(2))


def test_size_mismatch_and_oversized_pages():
    store = SlotStore(2, 4096, "host", lru_device="cpu")
    store.put(["a"], [page(1)])
    assert store.get_into(["a"], [torch.empty(10, dtype=torch.float16)]) == [False]
    with pytest.raises(ValueError):
        store.put(["big"], [torch.zeros(8192, dtype=torch.uint8)])


class FlakyBackend(TensorBackend):
    fail_writes = set()

    def write(self, slot, src):
        if src[0].item() in self.fail_writes:
            raise OSError("injected")
        super().write(slot, src)


def test_failed_write_is_a_miss_and_can_be_retried():
    store = SlotStore(2, 4096, FlakyBackend(2, 4096), lru_device="cpu")
    FlakyBackend.fail_writes = {7}
    bad = torch.full((16,), 7, dtype=torch.uint8)
    ok = store.put(["good", "bad"], [torch.full((16,), 1, dtype=torch.uint8), bad])
    assert ok == [True, False] and store.exists(["good", "bad"]) == [True, False]
    assert store.get_into(["bad"], [torch.empty(16, dtype=torch.uint8)]) == [False]
    FlakyBackend.fail_writes = set()
    assert store.put(["bad"], [bad]) == [True]
    for i in range(10):  # tombstoned integer keys return to the free list
        store.put([f"n{i}"], [torch.ones(16, dtype=torch.uint8)])
    assert len(store) == 2


@pytest.mark.parametrize("lru_device", LRU_DEVICES)
def test_file_backend(tmp_path, lru_device):
    path = str(tmp_path / "tier.bin")
    store = SlotStore(16, 3000, "file", path=path, lru_device=lru_device)
    src = torch.randn(250, 3)
    store.put(["p"], [src])
    out = torch.empty(250, 3)
    assert store.get_into(["p"], [out]) == [True] and torch.equal(out, src)
    t = torch.empty(3, 250).t()  # non-contiguous target
    assert store.get_into(["p"], [t]) == [True] and torch.equal(t, src)
    store.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_gpu_pages_round_trip_through_host_tier():
    store = SlotStore(4, 8192, "host", lru_device="cuda" if cuda_available() else "cpu")
    src = torch.randn(16, 128, device="cuda", dtype=torch.bfloat16)
    store.put(["g"], [src])
    dst = torch.empty_like(src)
    assert store.get_into(["g"], [dst]) == [True] and torch.equal(dst, src)

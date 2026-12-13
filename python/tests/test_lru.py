import random

import pytest
import torch

from mflashkv.lru import ReferenceLRU, create_lru, cuda_available


def access(lru, keys):
    slots, misses, evicted = lru.access(torch.tensor(keys, dtype=torch.int32))
    return slots.tolist(), misses.tolist(), evicted.tolist()


def test_reference_hits_keep_slots_and_misses_take_oldest():
    lru = ReferenceLRU(num_keys=16, num_slots=3)
    slots, misses, evicted = access(lru, [1, 2, 3])
    assert misses == [True] * 3 and evicted == [-1] * 3 and sorted(slots) == [0, 1, 2]
    slot_of = dict(zip([1, 2, 3], slots))
    # 1 becomes newest, so 2 is the oldest unreferenced key.
    assert access(lru, [1])[0] == [slot_of[1]]
    slots, misses, evicted = access(lru, [4])
    assert (slots, misses, evicted) == ([slot_of[2]], [True], [2])


def test_reference_never_evicts_keys_in_the_batch():
    lru = ReferenceLRU(num_keys=16, num_slots=2)
    access(lru, [1, 2])
    slots, misses, evicted = access(lru, [1, 3])  # 1 is oldest but referenced
    assert misses == [False, True] and evicted == [-1, 2]


def test_reference_seed_order_defines_recency():
    lru = ReferenceLRU(num_keys=8, num_slots=3)
    lru.seed([5, 6, 7])  # 5 oldest
    assert access(lru, [0])[2] == [5]
    assert lru.lookup(torch.tensor([6, 5], dtype=torch.int32)).tolist() == [1, -1]


def _check_against_reference(lru, ref, batch, state):
    keys = torch.tensor(batch, dtype=torch.int32, device=lru.device)
    slots, misses, evicted = (t.cpu().tolist() for t in lru.access(keys))
    r_slots, r_misses, r_evicted = (t.tolist() for t in ref.access(torch.tensor(batch, dtype=torch.int32)))
    assert misses == r_misses
    # Concurrent misses may claim the victim slots in any order.
    assert sorted(e for e in evicted if e >= 0) == sorted(e for e in r_evicted if e >= 0)
    assert len(set(slots)) == len(slots)
    for k, s, m in zip(batch, slots, misses):
        if not m:
            assert state[k] == s
    for e in evicted:
        state.pop(e, None)
    state.update(zip(batch, slots))
    assert len(set(state.values())) == len(state) <= lru.num_slots


@pytest.mark.skipif(not cuda_available(), reason="needs the CUDA extension and a GPU")
@pytest.mark.parametrize("num_slots", [7, 300, 5000])
def test_cuda_matches_reference(num_slots):
    rng = random.Random(num_slots)
    num_keys = num_slots * 3
    lru, ref, state = create_lru(num_keys, num_slots, "cuda"), ReferenceLRU(num_keys, num_slots), {}
    for _ in range(60):
        batch = rng.sample(range(num_keys), rng.randint(1, num_slots))
        _check_against_reference(lru, ref, batch, state)
    probe = torch.arange(num_keys, dtype=torch.int32, device="cuda")
    assert lru.lookup(probe).cpu().tolist() == [state.get(k, -1) for k in range(num_keys)]
    lru.close()


@pytest.mark.skipif(not cuda_available(), reason="needs the CUDA extension and a GPU")
def test_cuda_graph_replays_variable_batch_sizes():
    num_slots, capacity = 64, 32
    lru, ref, state = create_lru(256, num_slots, "cuda"), ReferenceLRU(256, num_slots), {}
    keys = torch.zeros(capacity, dtype=torch.int32, device="cuda")
    count = torch.zeros(1, dtype=torch.int32, device="cuda")
    slots = torch.empty_like(keys)
    misses = torch.empty(capacity, dtype=torch.bool, device="cuda")
    evicted = torch.empty_like(keys)
    count.fill_(1)
    lru.access_out(keys, count, slots, misses, evicted)  # warm up outside capture
    ref.access(torch.tensor([0], dtype=torch.int32))
    state[0] = slots[0].item()
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        lru.access_out(keys, count, slots, misses, evicted)
    rng = random.Random(0)
    for _ in range(40):
        n = rng.randint(1, capacity)
        batch = rng.sample(range(256), n)
        keys[:n].copy_(torch.tensor(batch, dtype=torch.int32))
        count.fill_(n)
        graph.replay()
        torch.cuda.synchronize()
        r_slots, r_misses, r_evicted = (t.tolist() for t in ref.access(torch.tensor(batch, dtype=torch.int32)))
        got_m, got_s, got_e = misses[:n].tolist(), slots[:n].tolist(), evicted[:n].tolist()
        assert got_m == r_misses
        assert sorted(e for e in got_e if e >= 0) == sorted(e for e in r_evicted if e >= 0)
        for k, s, m in zip(batch, got_s, got_m):
            if not m:
                assert state[k] == s
        for e in got_e:
            state.pop(e, None)
        state.update(zip(batch, got_s))
    lru.close()

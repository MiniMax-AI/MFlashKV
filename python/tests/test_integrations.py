"""Adapter tests against the frameworks' own base classes, driven by fake engine objects."""

import importlib
import sys
import types
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import List, Optional

import pytest
import torch

from mflashkv.integrations import release_store


# --------------------------------------------------------------------- vLLM

def test_vllm_connector_saves_then_loads_a_prefix():
    pytest.importorskip("vllm.distributed.kv_transfer.kv_connector.v1.base")
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    from mflashkv.integrations.vllm import MFlashKVConnector

    bs, num_blocks = 4, 8
    cfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_connector_extra_config={"capacity": 1 << 20, "lru_device": "cpu",
                                                                      "store_name": "test-vllm"}),
        cache_config=SimpleNamespace(block_size=bs), model_config=SimpleNamespace(model="m"))
    kv_cfg = SimpleNamespace(num_blocks=num_blocks)
    release_store("test-vllm")
    worker = MFlashKVConnector(cfg, KVConnectorRole.WORKER, kv_cfg)
    sched = MFlashKVConnector(cfg, KVConnectorRole.SCHEDULER, kv_cfg)
    kv = {  # flash-attn style [2, num_blocks, ...] and [num_blocks, ...] layouts
        "l0": torch.randn(2, num_blocks, bs, 2, 8),
        "l1": torch.randn(num_blocks, 2, bs, 2, 8),
    }
    kv["l2"] = kv["l1"]  # shared tensor is stored once
    worker.register_kv_caches(kv)

    def request(rid, tokens):
        return SimpleNamespace(request_id=rid, prompt_token_ids=tokens, mm_features=None, cache_salt=None)

    def new_req(rid, tokens, blocks, computed):
        return SimpleNamespace(req_id=rid, prompt_token_ids=tokens, block_ids=(blocks,), num_computed_tokens=computed,
                               mm_features=None)

    def sched_out(new, scheduled):
        return SimpleNamespace(scheduled_new_reqs=new, num_scheduled_tokens=scheduled,
                               scheduled_cached_reqs=SimpleNamespace(req_ids=[], new_block_ids=[],
                                                                     num_computed_tokens=[], resumed_req_ids=set()))

    tokens = list(range(100, 111))  # two full blocks plus three tokens
    assert sched.get_num_new_matched_tokens(request("a", tokens), 0) == (0, False)
    sched.update_state_after_alloc(request("a", tokens), None, 0)
    meta = sched.build_connector_meta(sched_out([new_req("a", tokens, [0, 1, 2], 0)], {"a": 11}))
    assert [b for _, b in meta.saves] == [0, 1] and not meta.loads
    worker.bind_connector_metadata(meta)
    worker.wait_for_save()
    worker.clear_connector_metadata()
    sched.request_finished(request("a", tokens), [0, 1, 2])

    assert sched.get_num_new_matched_tokens(request("b", tokens), 0) == (8, False)
    sched.update_state_after_alloc(request("b", tokens), None, 8)
    meta = sched.build_connector_meta(sched_out([new_req("b", tokens, [5, 6, 7], 8)], {"b": 3}))
    assert [b for _, b in meta.loads] == [5, 6] and not meta.saves
    worker.bind_connector_metadata(meta)
    worker.start_load_kv(None)
    assert torch.equal(kv["l0"][:, 5:7], kv["l0"][:, 0:2]) and torch.equal(kv["l1"][5:7], kv["l1"][0:2])
    assert worker.get_block_ids_with_load_errors() == set()

    # Different salt: no hit.
    salted = request("c", tokens)
    salted.cache_salt = "tenant-2"
    assert sched.get_num_new_matched_tokens(salted, 0) == (0, False)
    release_store("test-vllm")


# ------------------------------------------------------------------- SGLang

def test_sglang_backend_round_trip_and_prefix_exists():
    pytest.importorskip("sglang.srt.mem_cache.hicache_storage")
    from sglang.srt.mem_cache.hicache_storage import HiCacheStorage

    from mflashkv.integrations.sglang import MFlashKVStorage

    cfg = SimpleNamespace(tp_rank=0, tp_size=2, model_name="org/model", is_mla_model=False,
                          extra_config={"backend_name": "mflashkv", "capacity": 3 * 4096, "lru_device": "cpu"})
    backend = MFlashKVStorage(cfg, None)
    assert isinstance(backend, HiCacheStorage)
    pages = [torch.randn(1024) for _ in range(4)]
    assert backend.batch_set(["h0", "h1", "h2", "h3"], pages)  # h0 is evicted
    assert backend.batch_exists(["h0", "h1"]) == 0
    assert backend.batch_exists(["h1", "h2", "h3", "h4"]) == 3
    out = [torch.empty(1024) for _ in range(2)]
    got = backend.batch_get(["h2", "h0"], out)
    assert got[1] is None and torch.equal(got[0], pages[2])
    assert backend.mflashkv_stats()["resident"] == 3
    other = MFlashKVStorage(SimpleNamespace(**{**vars(cfg), "tp_rank": 1}), None)
    assert backend.suffix != other.suffix
    backend.close()


# -------------------------------------------------------------- TensorRT-LLM

def _install_fake_trtllm(monkeypatch):
    """Minimal stand-in for the TensorRT-LLM connector module on hosts without it."""
    base = "tensorrt_llm._torch.pyexecutor.connectors"
    mod = types.ModuleType(base + ".kv_cache_connector")

    class _Base:
        reports_failed_loads = False

        def __init__(self, llm_args):
            self._llm_args = llm_args
            self._metadata = None

        def bind_connector_meta(self, metadata):
            self._metadata = metadata

    @dataclass
    class SchedulerOutput:
        new_requests: list = field(default_factory=list)
        cached_requests: list = field(default_factory=list)

    mod.KvCacheConnectorWorker = type("KvCacheConnectorWorker", (_Base,), {})
    mod.KvCacheConnectorScheduler = type("KvCacheConnectorScheduler", (_Base,), {})
    mod.SchedulerOutput = SchedulerOutput
    for name in ("tensorrt_llm", "tensorrt_llm._torch", "tensorrt_llm._torch.pyexecutor", base):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    monkeypatch.delitem(sys.modules, "mflashkv.integrations.tensorrt_llm", raising=False)


@pytest.fixture
def trtllm(monkeypatch):
    try:
        importlib.import_module("tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector")
    except Exception:
        _install_fake_trtllm(monkeypatch)
    from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import SchedulerOutput

    import mflashkv.integrations.tensorrt_llm as adapter
    return adapter, SchedulerOutput


@dataclass
class _ReqData:
    request_id: int
    new_tokens: List[int]
    new_block_ids: List[int]
    computed_position: int
    num_scheduled_tokens: int
    cache_salt: Optional[str] = None


def test_tensorrt_llm_connector_chunked_save_load_and_failed_load(trtllm, monkeypatch):
    adapter, SchedulerOutput = trtllm
    monkeypatch.setenv("MFLASHKV_CAPACITY", str(16 * 1024))
    monkeypatch.setenv("MFLASHKV_LRU_DEVICE", "cpu")
    monkeypatch.setenv("MFLASHKV_STORE_NAME", "test-trt")
    release_store("test-trt")
    bs = 4
    args = SimpleNamespace(model="m", kv_cache_config=SimpleNamespace(tokens_per_block=bs))
    worker = adapter.MFlashKVConnectorWorker(args)
    sched = adapter.MFlashKVConnectorScheduler(args)
    kv = torch.randn(16, 2, 2, bs, 32)  # 2 KiB blocks
    worker.register_kv_caches(kv)
    assert worker.store.num_slots == 8

    def run(out):
        meta = sched.build_connector_meta(out)
        worker.bind_connector_meta(meta)
        worker.start_load_kv(None)
        worker.wait_for_save(None)
        return meta

    tokens = list(range(13))
    req = SimpleNamespace(request_id=1, get_tokens=lambda beam: tokens, cache_salt=None)
    assert sched.get_num_new_matched_tokens(req, 0) == (0, False)
    # Chunked prefill: 6 tokens, then the remaining 7 in a cached request.
    m1 = run(SchedulerOutput(new_requests=[_ReqData(1, tokens, [0, 1, 2, 3], 0, 6)]))
    assert [s for _, s, _ in m1.saves] == [0]
    m2 = run(SchedulerOutput(cached_requests=[_ReqData(1, [], [], 6, 7)]))
    assert [s for _, s, _ in m2.saves] == [1, 2]
    sched.request_finished(req, [0, 1, 2, 3])

    req2 = SimpleNamespace(request_id=2, get_tokens=lambda beam: tokens, cache_salt=None)
    assert sched.get_num_new_matched_tokens(req2, 0) == (12, False)
    m3 = run(SchedulerOutput(new_requests=[_ReqData(2, tokens, [8, 9, 10, 11], 0, 1)]))
    assert [s for _, s, _ in m3.loads] == [8, 9, 10] and not m3.saves
    assert torch.equal(kv[8:11], kv[0:3])
    assert worker.take_failed_load_requests() == set()

    # A page evicted between lookup and load restarts just that request.
    req3 = SimpleNamespace(request_id=3, get_tokens=lambda beam: tokens, cache_salt=None)
    assert sched.get_num_new_matched_tokens(req3, 0) == (12, False)
    worker.store.clear()
    failing = SchedulerOutput(new_requests=[_ReqData(3, tokens, [12, 13, 14, 15], 0, 1)])
    if adapter._RUNTIME_REPORTS_FAILED_LOADS:
        run(failing)
        assert worker.take_failed_load_requests() == {3}
        worker.drop_bound_saves([3])
    else:  # releases without the protocol must not continue on incomplete KV
        with pytest.raises(RuntimeError):
            run(failing)
    release_store("test-trt")

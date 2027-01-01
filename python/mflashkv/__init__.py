"""MFlashKV PureLRU tier, packaged for vLLM, SGLang and TensorRT-LLM."""

from .lru import CudaLRU, ReferenceLRU, create_lru, cuda_available
from .slot_store import FileBackend, SlotStore, TensorBackend

__all__ = ["CudaLRU", "ReferenceLRU", "create_lru", "cuda_available", "FileBackend", "SlotStore", "TensorBackend"]
__version__ = "0.1.0"

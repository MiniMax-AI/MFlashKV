import os

from setuptools import find_packages, setup

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def extensions():
    if os.environ.get("MFLASHKV_NO_CUDA") == "1":
        return [], {}
    from torch.utils.cpp_extension import CUDA_HOME, BuildExtension, CUDAExtension

    if CUDA_HOME is None:
        print("mflashkv: CUDA toolkit not found, installing the reference LRU only")
        return [], {}
    # PureLRU uses warp reductions (__reduce_add_sync), which need sm_80 or newer.
    archs = os.environ.get("TORCH_CUDA_ARCH_LIST")
    if archs:
        kept = [a for a in archs.replace(";", " ").split() if float(a.split("+")[0]) >= 8.0]
        if not kept:
            raise RuntimeError(f"PureLRU needs compute capability 8.0 or newer; TORCH_CUDA_ARCH_LIST={archs!r}")
        os.environ["TORCH_CUDA_ARCH_LIST"] = ";".join(kept)
    flags = ["-O3", "-std=c++17"]
    ext = CUDAExtension(
        name="mflashkv._lru_cuda",
        # setuptools requires source paths relative to this file.
        sources=[os.path.relpath(os.path.join(ROOT, "lru", "cuda", "lru.cu"), HERE), "csrc/lru_ext.cu"],
        include_dirs=[os.path.join(ROOT, "include"), os.path.join(ROOT, "lru", "cuda")],
        extra_compile_args={"cxx": ["-O3", "-std=c++17"], "nvcc": flags},
    )
    return [ext], {"build_ext": BuildExtension}


ext_modules, cmdclass = extensions()

setup(
    name="mflashkv",
    version="0.1.0",
    description="PyTorch bindings for MFlashKV PureLRU and KV cache connectors for vLLM, SGLang and TensorRT-LLM",
    license="MIT",
    packages=find_packages(include=["mflashkv", "mflashkv.*"]),
    python_requires=">=3.9",
    install_requires=["torch"],
    ext_modules=ext_modules,
    cmdclass=cmdclass,
)

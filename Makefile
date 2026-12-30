.DEFAULT_GOAL := help
.PHONY: help cuda cuda-local lru-cuda musa ascend ascend950 hip iluvatar all examples target target-hbm clean

help:
	@echo "make cuda                      Build the CUDA library and read/write examples"
	@echo "make cuda-local                Build CUDA with local NVMe support only"
	@echo "make lru-cuda                  Build the standalone CUDA PureLRU library"
	@echo "make musa                      Build the MUSA library and read/write examples"
	@echo "make target TRANSPORT=local    Build the CUDA SSD target without RDMA dependencies"
	@echo "make ascend                    Build the Ascend library and read/write examples"
	@echo "make iluvatar                  Build the Iluvatar library and read/write examples"
	@echo "make hip XIO=ROCM_XIO_TREE     Build the AMD HIP library and read/write examples"
	@echo "make target TRANSPORT=verbs    Build the SSD target for RoCE initiators and CUDA local access"
	@echo "make target TRANSPORT=urma     Build the SSD target for Ascend"
	@echo "make target-hbm                Build the CUDA HBM target and owner"

cuda musa ascend hip iluvatar:
	$(MAKE) -C src/$@ $(if $(BUILD),BUILD="$(abspath $(BUILD))")

cuda-local:
	$(MAKE) -C src/cuda LOCAL_ONLY=1 $(if $(BUILD),BUILD="$(abspath $(BUILD))")

lru-cuda:
	$(MAKE) -C lru/cuda $(if $(BUILD),BUILD="$(abspath $(BUILD))")

ascend950: ascend

all examples:
	@echo "Choose a backend with 'make cuda', 'make musa', 'make ascend', 'make hip' or 'make iluvatar'." >&2
	@exit 2

target:
	$(MAKE) -C target
target-hbm:
	$(MAKE) -C target hbm
clean:
	rm -rf build

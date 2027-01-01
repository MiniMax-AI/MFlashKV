.DEFAULT_GOAL := help
.PHONY: help cuda cuda-local lru-cuda lru-hip musa ascend ascend950 hip hip-local all examples target target-hbm target-hbm-hip clean

help:
	@echo "make cuda                      Build the CUDA library and read/write examples"
	@echo "make cuda-local                Build CUDA with local NVMe support only"
	@echo "make lru-cuda                  Build the standalone CUDA PureLRU library"
	@echo "make lru-hip                   Build the standalone HIP PureLRU library"
	@echo "make musa                      Build the MUSA library and read/write examples"
	@echo "make target TRANSPORT=local    Build the CUDA and HIP SSD target without RDMA dependencies"
	@echo "make ascend                    Build the Ascend library and read/write examples"
	@echo "make hip XIO=ROCM_XIO_TREE     Build the AMD HIP library and read/write examples"
	@echo "make hip-local                 Build HIP with local NVMe support only"
	@echo "make target TRANSPORT=verbs    Build the CUDA, HIP and MUSA SSD target with local and RoCE access"
	@echo "make target TRANSPORT=urma     Build the SSD target for Ascend"
	@echo "make target-hbm                Build the CUDA HBM target and owner"
	@echo "make target-hbm-hip            Build the HIP HBM target and owner"

cuda musa ascend hip:
	$(MAKE) -C src/$@ $(if $(BUILD),BUILD="$(abspath $(BUILD))")

cuda-local:
	$(MAKE) -C src/cuda LOCAL_ONLY=1 $(if $(BUILD),BUILD="$(abspath $(BUILD))")

hip-local:
	$(MAKE) -C src/hip LOCAL_ONLY=1 $(if $(BUILD),BUILD="$(abspath $(BUILD))")

lru-cuda lru-hip:
	$(MAKE) -C lru/$(patsubst lru-%,%,$@) $(if $(BUILD),BUILD="$(abspath $(BUILD))")

ascend950: ascend

all examples:
	@echo "Choose a backend with 'make cuda', 'make musa', 'make ascend' or 'make hip'." >&2
	@exit 2

target:
	$(MAKE) -C target
target-hbm:
	$(MAKE) -C target hbm
target-hbm-hip:
	$(MAKE) -C target hbm-hip
clean:
	rm -rf build

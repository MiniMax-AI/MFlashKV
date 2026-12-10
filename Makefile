.DEFAULT_GOAL := help
.PHONY: help cuda cuda-local efa ascend ascend950 all examples target target-hbm target-efa clean

help:
	@echo "make cuda                      Build the CUDA library and read/write examples"
	@echo "make cuda-local                Build CUDA with local NVMe support only"
	@echo "make efa                       Build the CUDA library for AWS EFA and its examples (experimental)"
	@echo "make target TRANSPORT=local    Build the CUDA SSD target without RDMA dependencies"
	@echo "make ascend                    Build the Ascend library and read/write examples"
	@echo "make target TRANSPORT=verbs    Build the CUDA SSD target with local and RoCE access"
	@echo "make target TRANSPORT=urma     Build the SSD target for Ascend"
	@echo "make target-hbm                Build the CUDA HBM target and owner"
	@echo "make target-efa                Build the userspace SSD target for AWS EFA"

cuda efa ascend:
	$(MAKE) -C src/$@ $(if $(BUILD),BUILD="$(abspath $(BUILD))")

cuda-local:
	$(MAKE) -C src/cuda LOCAL_ONLY=1 $(if $(BUILD),BUILD="$(abspath $(BUILD))")

ascend950: ascend

all examples:
	@echo "Choose a backend with 'make cuda' or 'make ascend'." >&2
	@exit 2

target:
	$(MAKE) -C target
target-hbm:
	$(MAKE) -C target hbm
target-efa:
	$(MAKE) -C target/efa
clean:
	rm -rf build

.DEFAULT_GOAL := help
.PHONY: help cuda cuda-local musa ascend ascend950 all examples target target-hbm clean

help:
	@echo "make cuda                      Build the CUDA library and read/write examples"
	@echo "make cuda-local                Build CUDA with local NVMe support only"
	@echo "make musa                      Build the experimental MUSA backend and probes"
	@echo "make ascend                    Build the Ascend library and read/write examples"
	@echo "make target TRANSPORT=local    Build the CUDA SSD target without RDMA dependencies"
	@echo "make target TRANSPORT=verbs    Build the CUDA SSD target with local and RoCE access"
	@echo "make target TRANSPORT=urma     Build the SSD target for Ascend"
	@echo "make target-hbm                Build the CUDA HBM target and owner"

cuda musa ascend:
	$(MAKE) -C src/$@ $(if $(BUILD),BUILD="$(abspath $(BUILD))")

cuda-local:
	$(MAKE) -C src/cuda LOCAL_ONLY=1 $(if $(BUILD),BUILD="$(abspath $(BUILD))")

ascend950: ascend

all examples:
	@echo "Choose a backend with 'make cuda', 'make musa', or 'make ascend'." >&2
	@exit 2

target:
	$(MAKE) -C target
target-hbm:
	$(MAKE) -C target hbm
clean:
	rm -rf build

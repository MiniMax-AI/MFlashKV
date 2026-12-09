.DEFAULT_GOAL := help
.PHONY: help cuda ascend ascend950 hip all examples target target-hbm clean

help:
	@echo "make cuda                      Build the CUDA library and read/write examples"
	@echo "make ascend                    Build the Ascend library and read/write examples"
	@echo "make hip XIO=ROCM_XIO_TREE     Build the AMD HIP library and examples (verbs target, local SSD)"
	@echo "make target TRANSPORT=verbs    Build the SSD target for CUDA and HIP"
	@echo "make target TRANSPORT=urma     Build the SSD target for Ascend"
	@echo "make target TRANSPORT=none     Build the SSD target for local HIP queues only"
	@echo "make target-hbm                Build the CUDA HBM target and owner"

cuda ascend hip:
	$(MAKE) -C src/$@ $(if $(BUILD),BUILD="$(abspath $(BUILD))")

ascend950: ascend

all examples:
	@echo "Choose a backend with 'make cuda', 'make ascend' or 'make hip'." >&2
	@exit 2

target:
	$(MAKE) -C target
target-hbm:
	$(MAKE) -C target hbm
clean:
	rm -rf build

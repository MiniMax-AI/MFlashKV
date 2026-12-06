.DEFAULT_GOAL := help
.PHONY: help cuda ascend ascend950 macos test-macos all examples target target-hbm clean

help:
	@echo "make cuda                      Build the CUDA library and read/write examples"
	@echo "make ascend                    Build the Ascend library and read/write examples"
	@echo "make macos                     Build the Metal/file library and read/write examples"
	@echo "make test-macos                Run the macOS backend integration tests"
	@echo "make target TRANSPORT=verbs    Build the SSD target for CUDA"
	@echo "make target TRANSPORT=urma     Build the SSD target for Ascend"
	@echo "make target-hbm                Build the CUDA HBM target and owner"

cuda ascend macos:
	$(MAKE) -C src/$@ $(if $(BUILD),BUILD="$(abspath $(BUILD))")

test-macos:
	$(MAKE) -C src/macos test $(if $(BUILD),BUILD="$(abspath $(BUILD))")

ascend950: ascend

all examples:
	@echo "Choose a backend with 'make cuda', 'make ascend' or 'make macos'." >&2
	@exit 2

target:
	$(MAKE) -C target
target-hbm:
	$(MAKE) -C target hbm
clean:
	rm -rf build

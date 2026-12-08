.DEFAULT_GOAL := help
.PHONY: help cuda ascend ascend950 all examples target target-hbm cuda-file clean

help:
	@echo "make cuda-file                 Build the host-staged CUDA filesystem backend"
	@echo "make cuda                      Build the CUDA library and read/write examples"
	@echo "make ascend                    Build the Ascend library and read/write examples"
	@echo "make target TRANSPORT=verbs    Build the SSD target for CUDA"
	@echo "make target TRANSPORT=urma     Build the SSD target for Ascend"
	@echo "make target-hbm                Build the CUDA HBM target and owner"

cuda-file:
	cmake -S src/cuda_file -B build/cuda_file -DCMAKE_BUILD_TYPE=Release
	cmake --build build/cuda_file --config Release

cuda ascend:
	$(MAKE) -C src/$@ $(if $(BUILD),BUILD="$(abspath $(BUILD))")

ascend950: ascend

all examples:
	@echo "Choose a backend with 'make cuda' or 'make ascend'." >&2
	@exit 2

target:
	$(MAKE) -C target
target-hbm:
	$(MAKE) -C target hbm
clean:
	rm -rf build

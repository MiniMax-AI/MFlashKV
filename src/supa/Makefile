ROOT := ../..
# Use the first SDK with SUPA headers unless the caller sets SUPA_ROOT.
SUPA_CANDIDATES := /usr/local/birensupa/all/latest /usr/local/birensupa/base/latest /usr/local/supa
SUPA_PRESENT := $(foreach c,$(SUPA_CANDIDATES),$(if $(wildcard $(c)/supa/include/supa.h),$(c)))
SUPA_ROOT ?= $(or $(firstword $(SUPA_PRESENT)),$(firstword $(SUPA_CANDIDATES)))
SUPA_INC := $(SUPA_ROOT)/supa/include
SUPA_LIBDIR := $(SUPA_ROOT)/supa/lib
SUPA_DRVDIR := $(SUPA_ROOT)/brumd/lib
SUPA_GPU_ARCH ?= arch_20
ARCH ?= br2xx
# Each link uses the NVMe depth reported by its endpoint, up to DEPTH.
DEPTH ?= 2048
empty :=
space := $(empty) $(empty)
# Keep non-default GPU architectures in separate build directories.
ARCH_DIR := $(subst $(space),+,$(strip $(ARCH)))$(if $(filter-out arch_20,$(SUPA_GPU_ARCH)),-$(SUPA_GPU_ARCH))
BUILD ?= $(ROOT)/build/supa/$(ARCH_DIR)/d$(DEPTH)
# Honor caller overrides while using g++ for the default C++ compiler.
ifeq ($(origin CXX),default)
CXX := g++
endif
CXX ?= g++
override CPPFLAGS += -I$(ROOT)/include -I$(ROOT)/src/supa -I$(SUPA_INC) \
	-DMFLASHKV_BACKEND_SUPA -DMFLASHKV_IO_DEPTH=$(DEPTH)
CXXFLAGS += -std=c++17 -O2 -Wall -Wextra -fPIC -MMD -MP
# The runtime loads libsupa from the SDK driver directory.
SUPA_LDFLAGS := -L$(SUPA_LIBDIR) -L$(SUPA_DRVDIR) \
	-Wl,-rpath,$(SUPA_LIBDIR) -Wl,-rpath,$(SUPA_DRVDIR)
SUPA_LIBS := -lsupart -lstdc++ -lm -lgcc -lc

LIB := $(BUILD)/libmflashkv_supa.so
EXAMPLES := $(addprefix $(BUILD)/,read write)

# Use matching GPUNetIO-SUPA headers and libraries.
GPUNETIO_ROOT ?= $(SUPA_ROOT)/br_gpunetio
BRCC ?= $(SUPA_ROOT)/brcc/bin/brcc
GPUNETIO_INCLUDES := $(foreach d,include include/host include/common include/device include/compatible/cuda_shim include/compatible,-I$(GPUNETIO_ROOT)/$(d)) \
	-I$(SUPA_ROOT)/supaccl/include -D__SUPA_PLATFORM_BIREN__=1 -D__BRCC__=1
BRCC_FLAGS := -std=c++17 -O2 -fPIC -fgpu-rdc -use-mira=true -soft-fp64 \
	--supa-path=$(SUPA_ROOT)/supa --supa-gpu-arch=$(SUPA_GPU_ARCH)
LIBS := -L$(GPUNETIO_ROOT)/lib -Wl,-rpath,$(GPUNETIO_ROOT)/lib \
	-ldoca_gpunetio_host $(SUPA_LDFLAGS) -lsupart -lsupa -lbesu -libverbs -lmlx5 -ldl -lrt -lpthread

.PHONY: all clean kernels
all: $(LIB) $(EXAMPLES)
kernels: $(BUILD)/batch_kernels.o

$(BUILD)/%.o: $(ROOT)/examples/supa/%.cc $(ROOT)/examples/supa/common.hpp Makefile | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(EXAMPLES): $(BUILD)/%: $(BUILD)/%.o $(LIB)
	$(CXX) $(LDFLAGS) $(SUPA_LDFLAGS) -Wl,-rpath,'$$ORIGIN' $< -L$(BUILD) -lmflashkv_supa $(SUPA_LIBS) $(LDLIBS) -o $@

$(BUILD):
	mkdir -p $@

KERNEL_HEADERS := $(addprefix $(ROOT)/include/mflashkv/,io.hpp supa_compat.hpp \
	batch.hpp nvme.hpp target_uapi.h)
$(BUILD)/batch_kernels.o: batch_kernels.su rdma_queue.hpp $(KERNEL_HEADERS) Makefile | $(BUILD)
	$(BRCC) $(BRCC_FLAGS) $(CPPFLAGS) $(GPUNETIO_INCLUDES) -DGPUNETIO_USE_COMPAT_CUDA_ATOMIC=1 -c -x supa $< -o $@

$(BUILD)/host.o: host.cc Makefile | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(GPUNETIO_INCLUDES) -c $< -o $@

$(LIB): $(BUILD)/host.o $(BUILD)/batch_kernels.o
	$(BRCC) $(BRCC_FLAGS) --supa-link -shared $(LDFLAGS) $^ $(LIBS) $(LDLIBS) -o $@

clean:
	$(RM) -r $(BUILD)

-include $(wildcard $(BUILD)/*.d)

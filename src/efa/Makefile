ROOT := ../..
CUDA ?= /usr/local/cuda
# Directory holding libcudart; pip-installed CUDA uses $(CUDA)/lib.
CUDA_LIB ?= $(CUDA)/lib64
ARCH ?= sm_90
DEPTH ?= 2048
empty :=
space := $(empty) $(empty)
BUILD ?= $(ROOT)/build/efa/$(subst $(space),+,$(strip $(ARCH)))/d$(DEPTH)
ifeq ($(origin CXX),default)
CXX := g++
endif
CXX ?= g++
NVCC := $(CUDA)/bin/nvcc
override CPPFLAGS += -I$(ROOT)/include -I$(CUDA)/include -DMFLASHKV_IO_DEPTH=$(DEPTH)
CXXFLAGS += -std=c++17 -O2 -Wall -Wextra -fPIC -MMD -MP
PTX := $(patsubst sm_%,compute_%,$(firstword $(ARCH)))
GENCODE := $(foreach sm,$(ARCH),-gencode arch=$(patsubst sm_%,compute_%,$(sm)),code=$(sm))
NVFLAGS := -std=c++17 -O2 $(GENCODE) -gencode arch=$(PTX),code=$(PTX) -ccbin $(CXX) -Xcompiler=-Wall,-Wextra,-fPIC
CUDA_LDFLAGS := -L$(CUDA_LIB) -L$(CUDA_LIB)/stubs -Wl,-rpath,$(CUDA_LIB)
CUDA_LIBS := -lcudart
HOST_LIBS := -lefa -libverbs -lcuda
OBJECTS := $(addprefix $(BUILD)/,host.o batch_kernels.o)

EXAMPLES := $(addprefix $(BUILD)/,read write bench)

.PHONY: all
all: $(BUILD)/libmflashkv_efa.a $(EXAMPLES)
$(BUILD):
	mkdir -p $@

$(BUILD)/%.o: %.cc Makefile | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@
$(BUILD)/%.o: %.cu Makefile | $(BUILD)
	$(NVCC) $(CPPFLAGS) $(NVFLAGS) -MMD -MP -c $< -o $@
$(BUILD)/%.o: $(ROOT)/examples/efa/%.cc Makefile | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@
$(BUILD)/libmflashkv_efa.a: $(OBJECTS)
	$(RM) $@
	$(AR) rcs $@ $^

$(EXAMPLES): $(BUILD)/%: $(BUILD)/%.o $(BUILD)/libmflashkv_efa.a
	$(CXX) $(LDFLAGS) $(CUDA_LDFLAGS) $^ $(HOST_LIBS) $(CUDA_LIBS) $(LDLIBS) -o $@

-include $(wildcard $(BUILD)/*.d)

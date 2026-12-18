ROOT := ../..
# XTDK toolchain (provides bin/clang and lib/libxpuhost.a) and torch_xmlir runtime
# (provides xre/include, libcudart.so, libxpurt.so, and libbkcl.so).
XTDK ?= /usr/local/xtdk
XMLIR ?= $(shell python3 -c 'import importlib.util, os; s = importlib.util.find_spec("torch_xmlir"); print(os.path.dirname(s.origin) if s and s.origin else "")' 2>/dev/null)
XMLIR := $(strip $(XMLIR))
XRE_INC ?= $(if $(XMLIR),$(XMLIR)/xre/include)
XRE_SO ?= $(if $(XMLIR),$(XMLIR)/xre/so)
XMLIR_SO ?= $(if $(XMLIR),$(XMLIR)/so)
BKCL_LIB_DIR ?=
TRITON_XPU_SO ?= $(if $(XMLIR),$(dir $(XMLIR))triton/backends/xpu/xpu3/so)
ifeq ($(strip $(XRE_INC)),)
$(error Set XMLIR to the torch_xmlir package directory or provide XRE_INC, XRE_SO and BKCL_LIB_DIR)
endif
ifeq ($(wildcard $(XRE_INC)/cuda_runtime_api.h),)
$(error Cannot find cuda_runtime_api.h in XRE_INC=$(XRE_INC))
endif
ARCH ?= xpu3
ifneq ($(ARCH),xpu3)
$(error Kunlunxin IBGDA backend supports ARCH=xpu3 only)
endif
# Largest queue depth a link may use (storage sizing); each link runs at the
# depth its endpoint reports (256, 512, 1024 or 2048, at most DEPTH).
DEPTH ?= 2048
BUILD ?= $(ROOT)/build/kunlunxin/$(ARCH)/d$(DEPTH)

ifeq ($(origin CXX),default)
CXX := g++
endif
CXX ?= g++
KUNLUNXIN_CLANG := $(XTDK)/bin/clang

override CPPFLAGS += -I$(abspath $(ROOT)/include) -I$(XRE_INC) -DMFLASHKV_IO_DEPTH=$(DEPTH)
CXXFLAGS += -std=c++17 -O2 -Wall -Wextra -fPIC -MMD -MP
KUNLUNXIN_FLAGS := -std=c++17 -O2 --xpu-arch=$(ARCH) --xpu-builtin-lib -D__XPU3__ \
	--target=x86_64-baidu-linux-gnu -fno-builtin -fPIC \
	-Wno-int-to-void-pointer-cast -Wno-int-to-pointer-cast \
	-mllvm --xpu-inline-cost -mllvm --xpu-inline-hot-call

comma := ,
KUNLUNXIN_LIB_DIRS := $(foreach d,$(BKCL_LIB_DIR) $(XRE_SO) $(XMLIR) $(XMLIR_SO) $(TRITON_XPU_SO),$(if $(wildcard $(d)),$(d)))
KUNLUNXIN_LDFLAGS := $(addprefix -L,$(KUNLUNXIN_LIB_DIRS)) \
	-Wl,--disable-new-dtags -Wl,--allow-shlib-undefined \
	$(addprefix -Wl$(comma)-rpath$(comma),$(KUNLUNXIN_LIB_DIRS))
KUNLUNXIN_LIBS := $(XTDK)/lib/libxpuhost.a -lbkcl -lcudart -lxpurt -libverbs -lpthread -lmlx5
ifneq ($(and $(XMLIR),$(wildcard $(XMLIR)/libxpuml.so.1)),)
KUNLUNXIN_LIBS += -Wl,--no-as-needed $(XMLIR)/libxpuml.so.1 -Wl,--as-needed
endif

LIB := $(BUILD)/libmflashkv_kunlunxin.a
EXAMPLES := $(addprefix $(BUILD)/,read write)

.PHONY: all
all: $(LIB) $(EXAMPLES)

$(BUILD):
	mkdir -p $@

$(BUILD)/host.o: host.cc host_internal.hpp ibgda_extern.h $(ROOT)/include/mflashkv/kunlunxin.hpp $(ROOT)/include/mflashkv/kunlunxin_link.hpp Makefile | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(BUILD)/batch_kernels.device.bin.o: $(BUILD)/batch_kernels.o
	@true

$(BUILD)/batch_kernels.o: batch_kernels.xpu $(ROOT)/include/mflashkv/kunlunxin.hpp $(ROOT)/include/mflashkv/kunlunxin_link.hpp $(ROOT)/include/mflashkv/batch.hpp $(ROOT)/include/mflashkv/nvme.hpp Makefile | $(BUILD)
	cd $(BUILD) && LD_LIBRARY_PATH="$(abspath $(XTDK))/lib$${LD_LIBRARY_PATH:+:$$LD_LIBRARY_PATH}" $(KUNLUNXIN_CLANG) $(CPPFLAGS) $(KUNLUNXIN_FLAGS) --basename batch_kernels -c $(abspath $<)

$(LIB): $(BUILD)/host.o $(BUILD)/batch_kernels.o $(BUILD)/batch_kernels.device.bin.o
	$(RM) $@
	$(AR) rcs $@ $^

$(BUILD)/%.o: $(ROOT)/examples/kunlunxin/%.cc $(ROOT)/examples/kunlunxin/common.hpp Makefile | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(EXAMPLES): $(BUILD)/%: $(BUILD)/%.o $(LIB)
	$(CXX) $(LDFLAGS) $(KUNLUNXIN_LDFLAGS) $^ $(KUNLUNXIN_LIBS) $(LDLIBS) -o $@

-include $(wildcard $(BUILD)/*.d)

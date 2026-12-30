ROOT := ../..
COREX ?= /usr/local/corex
# Optional staged OFED userspace tree. Leave empty to use the system libibverbs
# and libmlx5; set it to a root holding usr/include and usr/lib/$(RDMA_ARCH).
RDMA ?=
RDMA_ARCH ?= x86_64-linux-gnu
# Largest queue depth a link may use (storage sizing); each link runs at the
# depth its endpoint reports (256, 512, 1024 or 2048, at most DEPTH).
DEPTH ?= 2048
BUILD ?= $(ROOT)/build/iluvatar/d$(DEPTH)
# Honor caller overrides while using g++ for the default C++ compiler.
ifeq ($(origin CXX),default)
CXX := g++
endif
CXX ?= g++
# COREX ships a clang that selects device compilation with -x ivcore.
IXCC ?= $(COREX)/bin/clang++
ifneq ($(strip $(RDMA)),)
RDMA_LIBDIR := $(RDMA)/usr/lib/$(RDMA_ARCH)
RDMA_CPPFLAGS := -I$(RDMA)/usr/include
RDMA_LDFLAGS := -L$(RDMA_LIBDIR) -Wl,-rpath-link,$(RDMA_LIBDIR) -Wl,-rpath,$(RDMA_LIBDIR)
endif
# Keep the public layout and SDK headers in sync with every caller.
override CPPFLAGS += -I$(ROOT)/include -I$(COREX)/include $(RDMA_CPPFLAGS) \
	-DMFLASHKV_BACKEND_ILUVATAR -DMFLASHKV_IO_DEPTH=$(DEPTH)
CXXFLAGS += -std=c++17 -O2 -Wall -Wextra -fPIC -MMD -MP
IXFLAGS := -std=c++17 -O2 -x ivcore -fPIC -MMD -MP
COREX_LDFLAGS := -L$(COREX)/lib64 -Wl,-rpath,$(COREX)/lib64
COREX_LIBS := -lcudart
# The device posts mlx5 WQEs itself, so the host only needs the verbs provider.
HOST_LIBS := $(RDMA_LDFLAGS) -libverbs -lmlx5 -lcuda -lpthread
OBJECTS := $(addprefix $(BUILD)/,host.o batch_kernels.o)

EXAMPLES := $(addprefix $(BUILD)/,read write)

.PHONY: all
all: $(BUILD)/libmflashkv_iluvatar.a $(EXAMPLES)
$(BUILD):
	mkdir -p $@

$(BUILD)/%.o: %.cc Makefile | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@
$(BUILD)/%.o: %.cu Makefile | $(BUILD)
	$(IXCC) $(CPPFLAGS) $(IXFLAGS) -c $< -o $@
$(BUILD)/%.o: $(ROOT)/examples/iluvatar/%.cc Makefile | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@
$(BUILD)/libmflashkv_iluvatar.a: $(OBJECTS)
	$(RM) $@
	$(AR) rcs $@ $^

$(EXAMPLES): $(BUILD)/%: $(BUILD)/%.o $(BUILD)/libmflashkv_iluvatar.a
	$(CXX) $(LDFLAGS) $(COREX_LDFLAGS) $^ $(HOST_LIBS) $(COREX_LIBS) $(LDLIBS) -o $@

-include $(wildcard $(BUILD)/*.d)

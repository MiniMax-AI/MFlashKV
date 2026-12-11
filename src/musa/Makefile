ROOT := ../..
MUSA ?= /usr/local/musa
ARCH ?= mp_31
ifneq ($(ARCH),mp_31)
$(error Native MUSA doorbell posting supports mp_31 only)
endif
BUILD ?= $(ROOT)/build/musa/$(ARCH)
# Maximum NVMe queue depth per link. Each link uses its endpoint's depth.
DEPTH ?= 2048
CPPFLAGS += -I$(ROOT)/include -I$(MUSA)/include -DMFLASHKV_MUSA_DEPTH=$(DEPTH)
CXXFLAGS += -std=c++17 -O2 -Wall -Wextra -fPIC -MMD -MP
LDLIBS += -L$(MUSA)/lib -Wl,-rpath,$(MUSA)/lib -lmusart -lmusa -libverbs -lmlx5
OBJECTS := $(addprefix $(BUILD)/,host.o batch_kernels.o)
# Private headers: the queue and link layout, the host-side resource structs,
# the RNIC primitives and the NVMe wave logic.
PRIVATE := rdma_queue.hpp host_internal.hpp rdma.muh batch.muh pending_reads.hpp
all: $(BUILD)/libmflashkv_musa.a $(BUILD)/probe $(BUILD)/read $(BUILD)/ram_target $(BUILD)/graph $(BUILD)/scale $(BUILD)/perf $(BUILD)/cpu_baseline
$(BUILD):
	mkdir -p $@
$(BUILD)/%.o: %.cc $(PRIVATE) Makefile | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@
$(BUILD)/%.o: %.mu $(PRIVATE) Makefile | $(BUILD)
	$(MUSA)/bin/mcc -std=c++17 -O2 -fPIC -MMD -MP --offload-arch=$(ARCH) $(CPPFLAGS) -c $< -o $@
$(BUILD)/libmflashkv_musa.a: $(OBJECTS)
	$(AR) rcs $@ $^
$(BUILD)/%: $(ROOT)/examples/musa/%.cc $(BUILD)/libmflashkv_musa.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(BUILD)/libmflashkv_musa.a $(LDFLAGS) $(LDLIBS) -o $@
-include $(wildcard $(BUILD)/*.d)

ROOT := ../..
MUSA ?= /usr/local/musa
ARCH ?= mp_31
ifneq ($(ARCH),mp_31)
$(error Native MUSA doorbell posting supports mp_31 only)
endif
# Maximum NVMe queue depth per link. Each link uses its endpoint's depth.
DEPTH ?= 2048
ifeq ($(origin BUILD),undefined)
BUILD := $(ROOT)/build/$(if $(filter 1,$(LOCAL_ONLY)),musa-local,musa)/$(ARCH)/d$(DEPTH)
else ifeq ($(LOCAL_ONLY),1)
override BUILD := $(BUILD)/musa-local
endif
override CPPFLAGS += -I$(ROOT)/include -I$(MUSA)/include -DMFLASHKV_IO_DEPTH=$(DEPTH)
CXXFLAGS += -std=c++17 -O2 -Wall -Wextra -fPIC -MMD -MP
MCCFLAGS += -std=c++17 -O2 -fPIC -MMD -MP --offload-arch=$(ARCH)
MUSA_LDFLAGS := -L$(MUSA)/lib -Wl,-rpath,$(MUSA)/lib
MUSA_LIBS := $(MUSA_LDFLAGS) -lmusart -lmusa
OBJECTS := $(BUILD)/local_host.o $(BUILD)/batch_kernels.o
ifeq ($(LOCAL_ONLY),1)
override CPPFLAGS += -DMFLASHKV_MUSA_LOCAL_ONLY
else
MUSA_LIBS += -libverbs -lmlx5
OBJECTS += $(BUILD)/host.o
endif
EXAMPLES := $(addprefix $(BUILD)/,read write)

.PHONY: all clean
all: $(BUILD)/libmflashkv_musa.a $(EXAMPLES)
$(BUILD):
	mkdir -p $@
$(BUILD)/%.o: %.cc Makefile | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@
$(BUILD)/%.o: %.mu Makefile | $(BUILD)
	$(MUSA)/bin/mcc $(MCCFLAGS) $(CPPFLAGS) -c $< -o $@
$(BUILD)/libmflashkv_musa.a: $(OBJECTS)
	$(RM) $@
	$(AR) rcs $@ $^
$(EXAMPLES): $(BUILD)/%: $(ROOT)/examples/musa/%.cc $(BUILD)/libmflashkv_musa.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(BUILD)/libmflashkv_musa.a $(LDFLAGS) $(MUSA_LIBS) $(LDLIBS) -o $@
clean:
	rm -rf $(BUILD)
-include $(wildcard $(BUILD)/*.d)

ROOT := ../..
MUSA ?= /usr/local/musa
ARCH ?= mp_31
ifneq ($(ARCH),mp_31)
$(error Native MUSA doorbell posting has only been qualified for mp_31)
endif
BUILD ?= $(ROOT)/build/musa/$(ARCH)
CPPFLAGS += -I$(ROOT)/include -I$(MUSA)/include
CXXFLAGS += -std=c++17 -O2 -Wall -Wextra -fPIC -MMD -MP
LDLIBS += -L$(MUSA)/lib -Wl,-rpath,$(MUSA)/lib -lmusart -lmusa -libverbs -lmlx5
all: $(BUILD)/libmflashkv_musa.a $(BUILD)/probe $(BUILD)/read $(BUILD)/ram_target $(BUILD)/graph
$(BUILD):
	mkdir -p $@
$(BUILD)/host.o: host.cc | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@
$(BUILD)/batch.o: batch.mu | $(BUILD)
	$(MUSA)/bin/mcc -std=c++17 -O2 -fPIC -MMD -MP --offload-arch=$(ARCH) $(CPPFLAGS) -c $< -o $@
$(BUILD)/libmflashkv_musa.a: $(BUILD)/host.o $(BUILD)/batch.o
	$(AR) rcs $@ $^
$(BUILD)/%: $(ROOT)/examples/musa/%.cc $(BUILD)/libmflashkv_musa.a
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(BUILD)/libmflashkv_musa.a $(LDFLAGS) $(LDLIBS) -o $@
-include $(wildcard $(BUILD)/*.d)

ROOT := ../..
ROCM_PATH ?= /opt/rocm
ARCH ?= gfx942
empty :=
space := $(empty) $(empty)
BUILD ?= $(ROOT)/build/lru/hip/$(subst $(space),+,$(strip $(ARCH)))
HIPCC ?= $(ROCM_PATH)/bin/hipcc
OFFLOAD := $(foreach a,$(ARCH),--offload-arch=$(a))
HIPFLAGS := -std=c++17 -O3 $(OFFLOAD) -Wall -Wextra -fPIC

.PHONY: all test
all: $(BUILD)/libmflashkv_lru_hip.a $(BUILD)/test_lru

$(BUILD):
	mkdir -p $@

$(BUILD)/lru.o: lru.hip lru.hpp Makefile | $(BUILD)
	$(HIPCC) -I$(ROOT)/include $(HIPFLAGS) -c $< -o $@

$(BUILD)/libmflashkv_lru_hip.a: $(BUILD)/lru.o
	$(AR) rcs $@ $^

$(BUILD)/test_lru: test_lru.hip $(BUILD)/libmflashkv_lru_hip.a Makefile
	$(HIPCC) -I$(ROOT)/include $(HIPFLAGS) $< -L$(BUILD) -lmflashkv_lru_hip -o $@

test: $(BUILD)/test_lru
	$(BUILD)/test_lru

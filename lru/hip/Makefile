ROOT := ../..
ROCM_PATH ?= /opt/rocm
ARCH ?= gfx942
empty :=
space := $(empty) $(empty)
BUILD ?= $(ROOT)/build/lru/hip/$(subst $(space),+,$(strip $(ARCH)))
HIPCC ?= $(ROCM_PATH)/bin/hipcc
override CPPFLAGS += -DMFLASHKV_BACKEND_HIP -I$(ROOT)/include
OFFLOAD := $(foreach a,$(ARCH),--offload-arch=$(a))
HIPFLAGS := -std=c++17 -O3 $(OFFLOAD) -Wall -Wextra -fPIC

.PHONY: all
all: $(BUILD)/libmflashkv_lru_hip.a

$(BUILD):
	mkdir -p $@

$(BUILD)/lru.o: lru.hip Makefile | $(BUILD)
	$(HIPCC) $(CPPFLAGS) $(HIPFLAGS) -MMD -MP -c $< -o $@

$(BUILD)/libmflashkv_lru_hip.a: $(BUILD)/lru.o
	$(AR) rcs $@ $^

-include $(BUILD)/lru.d

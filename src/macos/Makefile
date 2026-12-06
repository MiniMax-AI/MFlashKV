ifneq ($(shell uname -s),Darwin)
$(error The macOS backend requires macOS 14+ and the Apple Metal SDK)
endif
ROOT := ../..
BUILD ?= $(ROOT)/build/macos
SDKROOT ?= $(shell xcrun --sdk macosx --show-sdk-path)
MACOS_MIN ?= 14.0
ifeq ($(origin CXX),default)
CXX := xcrun --sdk macosx clang++
endif
CXX ?= xcrun --sdk macosx clang++
override CPPFLAGS += -I$(ROOT)/include
CXXFLAGS += -std=c++17 -O2 -Wall -Wextra -Werror -fobjc-arc -fblocks -MMD -MP
PLATFORM_FLAGS := -isysroot $(SDKROOT) -mmacosx-version-min=$(MACOS_MIN)
FRAMEWORKS := -framework Metal -framework Foundation
LIB := $(BUILD)/libmflashkv_macos.a
EXAMPLES := $(BUILD)/read $(BUILD)/write

.PHONY: all test
all: $(LIB) $(EXAMPLES)

$(BUILD):
	mkdir -p $@

$(BUILD)/host.o: host.mm Makefile | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(PLATFORM_FLAGS) -c $< -o $@

$(LIB): $(BUILD)/host.o
	$(RM) $@
	$(AR) rcs $@ $^

$(BUILD)/%.o: $(ROOT)/examples/macos/%.mm $(ROOT)/examples/macos/common.hpp Makefile | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(PLATFORM_FLAGS) -c $< -o $@

$(EXAMPLES): $(BUILD)/%: $(BUILD)/%.o $(LIB)
	$(CXX) $(CXXFLAGS) $(PLATFORM_FLAGS) $(LDFLAGS) $^ $(FRAMEWORKS) $(LDLIBS) -o $@

$(BUILD)/test.o: $(ROOT)/tests/macos/backend.mm Makefile | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(PLATFORM_FLAGS) -c $< -o $@

$(BUILD)/test: $(BUILD)/test.o $(LIB)
	$(CXX) $(CXXFLAGS) $(PLATFORM_FLAGS) $(LDFLAGS) $^ $(FRAMEWORKS) $(LDLIBS) -o $@

test: $(BUILD)/test
	$(BUILD)/test

-include $(wildcard $(BUILD)/*.d)

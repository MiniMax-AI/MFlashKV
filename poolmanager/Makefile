CXX      ?= c++
CXXFLAGS ?= -std=c++17 -O3 -Wall -Wextra -Iclient/include
CARGO    ?= cargo

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Linux)
    LDFLAGS_STATIC := -lpthread -ldl -lm
    SHARED_EXT     := so
    RPATH_FLAG     := -Wl,-rpath,'$$ORIGIN/../target/release'
else
    LDFLAGS_STATIC := -lpthread
    SHARED_EXT     := dylib
    RPATH_FLAG     := -Wl,-rpath,@executable_path/../target/release
endif

RUST_STATIC := target/release/libkvcache_pm.a
RUST_SHARED := target/release/libkvcache_pm.$(SHARED_EXT)
SERVER_BIN  := target/release/pm_server
BENCH_BIN   := build/bench_ffi
BENCH_SHARED_BIN := build/bench_ffi_shared

.PHONY: all rust cpp clean

all: rust cpp

rust:
	$(CARGO) build --release

cpp: rust
	@mkdir -p build
	$(CXX) $(CXXFLAGS) client/bench/bench_ffi.cc $(RUST_STATIC) $(LDFLAGS_STATIC) -o $(BENCH_BIN)
	$(CXX) $(CXXFLAGS) client/bench/bench_ffi.cc -Ltarget/release -lkvcache_pm $(RPATH_FLAG) -lpthread -o $(BENCH_SHARED_BIN)

clean:
	$(CARGO) clean
	rm -rf build

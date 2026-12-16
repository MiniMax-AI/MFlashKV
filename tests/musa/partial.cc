// Link-time doubles: no GPU, sysfs, SSD or real ioctl is accessed.
#include <mflashkv/musa.hpp>
#include "src/musa/p2pio.hpp"
#include <cassert>
#include <cstdio>
#include <cstdarg>
#include <cstdlib>
using namespace mflashkv::musa;
static bool legacy = true, fail_release;
static int prepares, releases, closes;
extern "C" {
int __wrap_musaSetDevice(int) { return 0; }
int __wrap_musaDeviceSynchronize() { return 0; }
int __wrap_musaGetDeviceProperties_v2(musaDeviceProp* p, int) { p->major = 3; p->minor = 1; return 0; }
int __wrap_musaMalloc(void** p, size_t n) { *p = calloc(1, n); return !*p; }
int __wrap_musaFree(void* p) { free(p); return 0; }
int __wrap___musaPushCallConfiguration(dim3, dim3, size_t, musaStream_t) { return 1; }
int __wrap_musaGetLastError() { return 0; }
int __wrap_musaStreamSynchronize(musaStream_t) { return 0; }
int __wrap_musaMemcpy(void* dst, const void*, size_t n, musaMemcpyKind) {
    struct Sample { uint64_t ticks; unsigned domain; };
    for (unsigned i = 0; i < n / sizeof(Sample); ++i)
        static_cast<Sample*>(dst)[i] = {100, i % 8};
    return 0;
}
FILE* __wrap_fopen(const char*, const char*) {
    static char allow[] = "123";
    return fmemopen(allow, sizeof allow, "r");
}
int __wrap_open(const char*, int, ...) { return 42; }
int __wrap_close(int fd) { assert(fd == 42); ++closes; return 0; }
int __wrap_ioctl(int fd, unsigned long cmd, ...) {
    assert(fd == 42);
    if (cmd == detail::kQuiescentRelease) return legacy ? -1 : 0;
    if (cmd == detail::kPrepare) {
        ++prepares;
        va_list args;
        va_start(args, cmd);
        auto* p = va_arg(args, detail::Prepare*);
        va_end(args);
        p->qid = p->nsid = 1;
        p->block_size = 4096;
        p->nsze = 1;
        return 0;
    }
    assert(cmd == detail::kRelease);
    ++releases;
    return fail_release ? -1 : 0;
}
}
int main() {
    LocalLinkOptions o{};
    IoLink links[2]{};
    o.index = 123;
    o.block_count = 2;
    o.ticks_per_us = 1000;
    o.timeout_ns = 1000000;
    assert(open_local_links(o, links, 2) == -EOPNOTSUPP);
    assert(!prepares && !releases && closes == 1);
    legacy = false;
    for (int i = 1; i <= 2; ++i) {
        assert(open_local_links(o, links, 2) == -EINVAL);
        assert(prepares == i && releases == i && closes == i + 1);
        for (auto& link : links) assert(!link.resources && close_link(&link) == 0);
    }
    fail_release = true;
    assert(open_local_links(o, links, 2) == kProcessExitRequired);
    assert(close_link(&links[1]) == kProcessExitRequired);
    assert(releases == 3 && closes == 3);
    puts("PASS legacy rejection, partial rollback, reopen, sticky release failure");
}

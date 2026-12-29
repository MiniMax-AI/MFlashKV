#include "host_internal.hpp"
#include "p2pio.hpp"
#include <musa_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <new>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace mflashkv::musa::detail {
static __global__ void spin(uint64_t ticks) {
    const uint64_t start = clock64();
    while (uint64_t(clock64()) - start < ticks) {
    }
}

extern "C" __device__ unsigned clock_domain() asm("llvm.musa.get.gpu.number");
constexpr unsigned kClockSamples = 512;
constexpr unsigned kCalibrationAttempts = 8;

struct ClockSample {
    uint64_t ticks;
    unsigned domain;
};
static __global__ void sample_domains(ClockSample* out) {
    out[blockIdx.x] = {uint64_t(clock64()), clock_domain()};
}

// The host window bounds sampling skew even when blocks run at different times.
static int collect_offsets(const ClockSample (&samples)[kClockSamples],
                           std::chrono::steady_clock::duration window, ClockOffsets& result) {
    // Limit skew to 100 microseconds. The bound is not scaled down for short
    // timeouts: a kernel launch cannot be timed to a few microseconds, and
    // refusing every timeout below a few milliseconds made such links unusable.
    if (window > std::chrono::microseconds(100))
        return -EAGAIN;
    ClockOffsets candidate{};
    unsigned seen = 0;
    uint64_t first = UINT64_MAX;
    for (auto s : samples) {
        if (s.domain >= 8)
            return -ENOTSUP;
        const unsigned bit = 1u << s.domain;
        auto& tick = candidate.ticks[s.domain];
        if (!(seen & bit) || s.ticks < tick)
            tick = s.ticks;
        seen |= bit;
        if (s.ticks < first)
            first = s.ticks;
    }
    if (seen != 0xff)
        return -EAGAIN;
    for (auto& tick : candidate.ticks)
        tick -= first;
    result = candidate;
    return 0;
}

static int measure_offsets(ClockOffsets& offsets, uint64_t timeout_ns) {
    using Clock = std::chrono::steady_clock;
    ClockSample samples[kClockSamples];
    ClockSample* device = nullptr;
    if (musaMalloc(reinterpret_cast<void**>(&device), sizeof samples) != musaSuccess)
        return -ENOMEM;
    int rc = -EAGAIN;
    for (unsigned i = 0; i < kCalibrationAttempts && rc == -EAGAIN; ++i) {
        const auto start = Clock::now();
        sample_domains<<<kClockSamples, 1>>>(device);
        if (musaGetLastError() != musaSuccess || musaStreamSynchronize(nullptr) != musaSuccess) {
            rc = -EIO;
            break;
        }
        const auto window = Clock::now() - start;
        if (musaMemcpy(samples, device, sizeof samples, musaMemcpyDeviceToHost) != musaSuccess) {
            rc = -EIO;
            break;
        }
        rc = collect_offsets(samples, window, offsets);
    }
    return musaFree(device) == musaSuccess ? rc : -EIO;
}

// The nominal GPU frequency may differ from the clock64() tick rate.
int calibrate_clock(uint32_t& ticks_per_us, ClockOffsets& offsets, uint64_t timeout_ns) {
    if (int rc = measure_offsets(offsets, timeout_ns))
        return rc;
    if (ticks_per_us)
        return 0;
    using Clock = std::chrono::steady_clock;
    constexpr uint64_t ticks = 40000000;
    spin<<<1, 1>>>(0);
    if (musaGetLastError() != musaSuccess || musaStreamSynchronize(nullptr) != musaSuccess)
        return -EIO;
    uint64_t rate = 0;
    for (int i = 0; i < 3; ++i) {
        auto start = Clock::now();
        spin<<<1, 1>>>(ticks);
        if (musaGetLastError() != musaSuccess || musaStreamSynchronize(nullptr) != musaSuccess)
            return -EIO;
        auto us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count();
        if (us > 0 && ticks / us > rate)
            rate = ticks / us;
    }
    if (!rate)
        return -EIO;
    ticks_per_us = rate;
    return 0;
}

inline constexpr unsigned kMaxQueues = 8;
struct LocalController {
    ClockOffsets offsets{};
    int gpu, fd = -1;
    Prepare prep{};
    void *bar{}, *doorbells{};
    size_t bytes{};
    bool registered{}, prepared{}, release_failed{};
    unsigned refs{};
    unsigned qid_stride{1};
    uint32_t doorbell_mode{0};
    DoorbellSerializer* doorbell_serializer{};
    // The driver pins every queue until the controller-wide RELEASE.
    void* raw[kMaxQueues][4]{};
    LinkResources resources[kMaxQueues]{};
};

static int prepare(LocalController& c, const LocalLinkOptions& o, unsigned count) {
    FILE* allowlist = std::fopen("/sys/module/musa_p2pio/parameters/sbdf", "r");
    if (!allowlist)
        return -EPERM;
    unsigned allowed = 0;
    const bool matches = std::fscanf(allowlist, "%u", &allowed) == 1 && allowed == o.index;
    std::fclose(allowlist);
    if (!matches)
        return -EPERM;
    c.fd = open(o.target_device, O_RDWR | O_CLOEXEC);
    if (c.fd < 0)
        return -errno;
    // Legacy RELEASE can return success before DMA stops. Reject it before takeover.
    if (ioctl(c.fd, kQuiescentRelease, 0) != 0)
        return -EOPNOTSUPP;
    auto& p = c.prep;
    p.sbdf = o.index;
    p.depth = o.depth;
    if (ioctl(c.fd, kPrepare, &p))
        return -errno;
    c.prepared = true;
    if (p.sbdf != o.index || p.block_size != kBlockBytes || !p.nsze || !p.nsid || p.depth != o.depth ||
        p.qid != o.qid || p.dstrd > 15)
        return -ENOTSUP;
    if (o.first_block >= p.nsze || o.block_count > p.nsze - o.first_block)
        return -EINVAL;
    if (const char* m = std::getenv("MFLASHKV_DB_MODE"))
        c.doorbell_mode = uint32_t(std::strtoul(m, nullptr, 10));
    if (const char* s = std::getenv("MFLASHKV_QID_STRIDE"))
        c.qid_stride = unsigned(std::strtoul(s, nullptr, 10));
    else if (c.doorbell_mode == 3)
        c.qid_stride = 8;
    if (!c.qid_stride)
        c.qid_stride = 1;
    if (o.qid + (count - 1) * c.qid_stride > 65535u)
        return -EINVAL;

    char path[96];
    std::snprintf(path, sizeof path, "/sys/bus/pci/devices/%04x:%02x:%02x.%u/resource0", o.index >> 16,
                  (o.index >> 8) & 0xff, (o.index >> 3) & 0x1f, o.index & 7);
    const int barfd = open(path, O_RDWR | O_SYNC | O_CLOEXEC);
    if (barfd < 0)
        return -errno;
    struct stat st{};
    const uint64_t end =
        kBlockBytes + (((2ull * (p.qid + (count - 1) * c.qid_stride) + 1) << p.dstrd) + 1) * 4;
    int rc = 0;
    if (fstat(barfd, &st))
        rc = -errno;
    else if (st.st_size <= 0 || end > uint64_t(st.st_size))
        rc = -ENOTSUP;
    else {
        c.bytes = st.st_size;
        void* bar = mmap(nullptr, c.bytes, PROT_READ | PROT_WRITE, MAP_SHARED, barfd, 0);
        if (bar == MAP_FAILED)
            rc = -errno;
        else
            c.bar = bar;
    }
    close(barfd);
    if (rc)
        return rc;
    if (musaHostRegister(c.bar, c.bytes, musaHostRegisterMapped | musaHostRegisterIoMemory) != musaSuccess)
        return -EIO;
    c.registered = true;
    if (musaHostGetDevicePointer(&c.doorbells, c.bar, 0) != musaSuccess)
        return -EIO;
    if (musaMalloc(reinterpret_cast<void**>(&c.doorbell_serializer), sizeof(DoorbellSerializer)) != musaSuccess)
        return -ENOMEM;
    if (musaMemset(c.doorbell_serializer, 0, sizeof(DoorbellSerializer)) != musaSuccess)
        return -EIO;
    return 0;
}

// VERIFY checks that the GPU wrote each mapping's nonce to every page.
static __global__ void seal(Map m) {
    const unsigned i = blockIdx.x;
    auto* words = reinterpret_cast<uint64_t*>(m.va[i]);
    for (unsigned j = threadIdx.x; j < m.len[i] / sizeof(uint64_t); j += blockDim.x)
        words[j] = j % (kBlockBytes / sizeof(uint64_t)) == 0 ? m.nonce[i] : 0;
    __threadfence_system();
}

static int setup_queue(IoLink& link, const LocalLinkOptions& o, unsigned i, bool read_only) {
    auto& r = *link.resources;
    auto& c = *r.controller;
    const auto& p = c.prep;
    Map m{};
    m.qid = p.qid + i * c.qid_stride;
    m.n = 1;
    m.len[0] = p.depth * sizeof(nvme::Command);
    m.len[1] = p.depth * sizeof(nvme::Completion);
    m.len[2] = m.len[3] = p.depth * kBlockBytes; // required PRP pool and payload slots
    for (unsigned j = 0; j < 4; ++j) {
        auto& raw = c.raw[i][j];
        if (musaMalloc(&raw, m.len[j] + kBlockBytes - 1) != musaSuccess)
            return -ENOMEM;
        m.va[j] = (uintptr_t(raw) + kBlockBytes - 1) & ~uintptr_t(kBlockBytes - 1);
    }
    if (ioctl(c.fd, kMap, &m))
        return -errno;
    seal<<<4, 256>>>(m);
    if (musaGetLastError() != musaSuccess || musaDeviceSynchronize() != musaSuccess)
        return -EIO;
    Verify v{};
    v.qid = m.qid;
    if (ioctl(c.fd, kVerify, &v))
        return -errno;
    if (v.lost || v.warm_status || v.admin_status[0] || v.admin_status[1] || v.head >= p.depth ||
        v.head != v.tail || v.phase > 1 || !m.iova[3] || m.iova[3] % kBlockBytes ||
        m.iova[3] > UINT64_MAX - m.len[3])
        return -EIO;

    DeviceLink d{};
    d.transport = LinkTransport::Local;
    d.read_only = read_only;
    d.doorbell_serializer = c.doorbell_serializer;
    d.doorbell_mode = c.doorbell_mode;
    d.timeout_ns = o.timeout_ns;
    d.offsets = c.offsets;
    d.ticks_per_us = o.ticks_per_us;
    d.link_id = (uint64_t(o.index) << 32) | m.qid;
    d.remote.nvme = {o.index,     p.nsid,        m.qid,
                     kBlockBytes, p.nsze,        p.depth,
                     p.depth,     o.first_block, o.block_count ? o.block_count : p.nsze - o.first_block};
    d.state.nvme = {v.tail, v.head, v.phase, 0};
    const auto db = uintptr_t(c.doorbells) + kBlockBytes;
    const uint64_t stride = 4ull << p.dstrd;
    auto& memory = d.remote.memory;
    memory.sq = {m.va[0], 0, uint32_t(m.len[0])};
    memory.cq = {m.va[1], 0, uint32_t(m.len[1])};
    memory.data = {m.va[3], 0, uint32_t(m.len[3])};
    memory.sqdb = {db + 2 * m.qid * stride, 0, 4};
    memory.cqdb = {memory.sqdb.addr + stride, 0, 4};
    memory.buffer_kind = MFLASHKV_BUFFER_HBM;
    for (unsigned j = 0; j < p.depth; ++j)
        memory.data_dma[j] = m.iova[3] + j * kBlockBytes;
    if (musaMalloc(&r.device, sizeof(d)) != musaSuccess)
        return -ENOMEM;
    if (musaMemcpy(r.device, &d, sizeof(d), musaMemcpyHostToDevice) != musaSuccess ||
        musaStreamSynchronize(nullptr) != musaSuccess)
        return -EIO;
    link.remote.nvme = d.remote.nvme;
    link.remote.memory = memory;
    link.device = r.device;
    link.link_id = d.link_id;
    r.lifecycle = LinkLifecycle::Ready;
    return 0;
}

static int release(LocalController& c) {
    if (c.release_failed)
        return kProcessExitRequired;
    if (c.registered && musaHostUnregister(c.bar) != musaSuccess)
        return -EIO;
    c.registered = false;
    if (c.bar && munmap(c.bar, c.bytes))
        return -errno;
    c.bar = nullptr;
    // Even a failed RELEASE can clear driver ownership. Never retry it or
    // free the DMA allocations without proof the controller stopped.
    if (c.prepared && ioctl(c.fd, kRelease)) {
        c.release_failed = true;
        return kProcessExitRequired;
    }
    c.prepared = false;
    if (c.fd >= 0)
        close(c.fd);
    c.fd = -1;
    if (c.doorbell_serializer) {
        if (musaFree(c.doorbell_serializer) != musaSuccess)
            return -EIO;
        c.doorbell_serializer = nullptr;
    }
    for (auto& queue : c.raw)
        for (auto& raw : queue) {
            if (raw && musaFree(raw) != musaSuccess)
                return -EIO;
            raw = nullptr;
        }
    return 0;
}

} // namespace mflashkv::musa::detail

namespace mflashkv::musa {
int query_link_state(const IoLink* link, LinkLifecycle* out) {
    if (!link || !out)
        return -EINVAL;
#ifndef MFLASHKV_MUSA_LOCAL_ONLY
    if (link->transport == LinkTransport::RoCE)
        return detail::query_roce_link(link, out);
#endif
    if (link->transport == LinkTransport::Local && link->resources)
        *out = link->resources->lifecycle;
    else if (link->transport == LinkTransport::None && !link->context && !link->resources)
        *out = LinkLifecycle::Empty;
    else
        return -EINVAL;
    return 0;
}

int close_link(IoLink* link) {
    if (!link)
        return -EINVAL;
#ifndef MFLASHKV_MUSA_LOCAL_ONLY
    if (link->transport == LinkTransport::RoCE)
        return detail::close_roce_link(link);
#endif
    if (link->transport == LinkTransport::None && !link->context && !link->resources)
        return 0;
    if (link->transport != LinkTransport::Local || !link->resources || !link->resources->controller)
        return -EINVAL;
    auto& r = *link->resources;
    auto* c = r.controller;
    r.lifecycle = LinkLifecycle::Closing;
    if (musaSetDevice(c->gpu) != musaSuccess || musaDeviceSynchronize() != musaSuccess)
        return kProcessExitRequired;
    if (r.device && musaFree(r.device) != musaSuccess)
        return -EIO;
    r.device = link->device = nullptr;
    if (c->refs == 1)
        if (int rc = detail::release(*c))
            return rc;
    link->remote = {};
    link->resources = nullptr;
    link->link_id = 0;
    link->transport = LinkTransport::None;
    if (!--c->refs)
        delete c;
    return 0;
}

int open_local_links(const LocalLinkOptions& options, IoLink* links, uint32_t count) {
    auto o = options;
    if (!links || !count || count > detail::kMaxQueues || !o.index || !o.target_device || !*o.target_device ||
        !o.qid || o.qid > 65536u - count || !valid_queue_depth(o.depth) || !o.timeout_ns ||
        o.timeout_ns > INT64_MAX || o.gpu < 0)
        return -EINVAL;
    for (unsigned i = 0; i < count; ++i)
        if (links[i].resources || links[i].context || links[i].transport != LinkTransport::None)
            return -EINVAL;
    if (musaSetDevice(o.gpu) != musaSuccess)
        return -ENODEV;
    musaDeviceProp gpu{};
    if (musaGetDeviceProperties(&gpu, o.gpu) != musaSuccess)
        return -EIO;
    if (gpu.major != 3 || gpu.minor != 1)
        return -ENOTSUP;
    ClockOffsets offsets{};
    if (int rc = detail::calibrate_clock(o.ticks_per_us, offsets, o.timeout_ns))
        return rc;
    auto* c = new (std::nothrow) detail::LocalController{};
    if (!c)
        return -ENOMEM;
    c->offsets = offsets;
    c->gpu = o.gpu;
    c->refs = count;
    for (unsigned i = 0; i < count; ++i) {
        links[i].transport = LinkTransport::Local;
        links[i].resources = &c->resources[i];
        c->resources[i].controller = c;
        c->resources[i].lifecycle = LinkLifecycle::Prepared;
    }
    int rc = detail::prepare(*c, o, count);
    for (unsigned i = 0; !rc && i < count; ++i)
        rc = detail::setup_queue(links[i], o, i, count > 1);
    if (rc)
        for (unsigned i = 0; i < count; ++i)
            if (int cleanup = close_link(&links[i]))
                return cleanup;
    return rc;
}

int open_local_link(const LocalLinkOptions& o, IoLink* link) {
    return open_local_links(o, link, 1);
}
} // namespace mflashkv::musa

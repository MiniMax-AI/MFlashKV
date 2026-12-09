#include "files.hpp"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <cstdint>
#include <musa_runtime_api.h>
#include <sstream>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace sample;
namespace {
// Refuses anything outside the owner-approved scratch range of the test SSD.
constexpr uint32_t kFirstBlock = 4096, kBlocks = 37, kMaxCount = 2048, kWarmup = 10;
constexpr size_t kBlockBytes = 4096;
uint8_t pattern(uint32_t block, uint32_t j) { return uint8_t(block * 131 + j); }
struct Stats {
    double min, median, p99;
    explicit Stats(std::vector<double> v) {
        std::sort(v.begin(), v.end());
        auto at = [&](double q) { return v[size_t(q * (v.size() - 1))]; };
        min = v.front();
        median = at(0.5);
        p99 = at(0.99);
    }
};
using Clock = std::chrono::steady_clock;
double us(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::micro>(b - a).count();
}
struct Sample {
    double wall, ssd; // host time of the whole batch, and of the SSD part
};
// Batches are announced through a counter; only workers below `nthreads` join a batch.
struct Job {
    std::atomic<uint64_t> seq{0}, done{0};
    std::atomic<bool> stop{false};
    uint32_t count = 0, nthreads = 1;
    bool write = false;
};
} // namespace

// CPU reference for perf.cc: O_DIRECT pread or pwrite of the same blocks into or
// out of pinned host memory, with up to THREADS requests in flight, followed or
// preceded by one musaMemcpy that moves the batch to or from the GPU. Worker
// threads are started once, so thread creation is not part of a batch.
int main(int argc, char** argv) {
    if (argc != 7) {
        std::fprintf(stderr, "Usage: cpu_baseline DEVICE FIRST_BLOCK BLOCK_COUNT COUNTS THREADS REPEATS\n");
        return 2;
    }
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    int rc = 1, fd = -1;
    void* pinned = nullptr;
    uint8_t* gpu = nullptr;
    Job job;
    std::vector<std::thread> workers;
    try {
        if (number(argv[2]) != kFirstBlock || number(argv[3]) != kBlocks)
            throw std::runtime_error("this example only touches scratch blocks 4096..4132");
        std::vector<uint32_t> counts;
        std::vector<unsigned> threads;
        for (int a : {4, 5}) {
            std::string item;
            std::istringstream in(argv[a]);
            while (std::getline(in, item, ','))
                (a == 4 ? counts : threads).push_back(unsigned(number(item.c_str())));
        }
        for (uint32_t n : counts)
            if (!n || n > kMaxCount)
                throw std::runtime_error("COUNTS must be in 1.." + std::to_string(kMaxCount));
        if (threads.empty())
            throw std::runtime_error("THREADS must be in 1..1024");
        for (unsigned t : threads)
            if (!t || t > 1024)
                throw std::runtime_error("THREADS must be in 1..1024");
        const uint32_t repeats = number(argv[6]);
        if (repeats < 100)
            throw std::runtime_error("REPEATS must be at least 100");
        const size_t bytes = size_t(kMaxCount) * kBlockBytes;
        fd = open(argv[1], O_RDWR | O_DIRECT | O_EXCL | O_CLOEXEC);
        if (fd < 0)
            throw std::runtime_error(std::string("open ") + strerror(errno));
        check(musaMallocHost(&pinned, bytes), "allocate pinned memory");
        check(musaMalloc(reinterpret_cast<void**>(&gpu), bytes), "allocate device pages");
        if (reinterpret_cast<uintptr_t>(pinned) % kBlockBytes)
            throw std::runtime_error("pinned memory is not 4096-byte aligned");

        auto share = [&](unsigned t, unsigned nthreads) {
            for (uint32_t k = t; k < job.count; k += nthreads) {
                uint8_t* page = static_cast<uint8_t*>(pinned) + size_t(k) * kBlockBytes;
                const off_t offset = off_t(kFirstBlock + k % kBlocks) * kBlockBytes;
                const ssize_t got = job.write ? pwrite(fd, page, kBlockBytes, offset)
                                              : pread(fd, page, kBlockBytes, offset);
                if (got != ssize_t(kBlockBytes)) {
                    std::fprintf(stderr, "%s request %u: %s\n", job.write ? "pwrite" : "pread", k,
                                 strerror(errno));
                    std::_Exit(3);
                }
            }
        };
        const unsigned total = *std::max_element(threads.begin(), threads.end()); // workers 1..total-1; share 0 runs here
        for (unsigned t = 1; t < total; ++t)
            workers.emplace_back([&, t] {
                uint64_t seen = 0;
                for (;;) {
                    while (job.seq.load(std::memory_order_acquire) == seen)
                        std::this_thread::yield();
                    seen = job.seq.load(std::memory_order_relaxed);
                    if (job.stop.load(std::memory_order_relaxed))
                        return;
                    if (t < job.nthreads)
                        share(t, job.nthreads);
                    job.done.fetch_add(1, std::memory_order_acq_rel);
                }
            });
        auto dispatch = [&](unsigned nthreads, uint32_t count, bool write) {
            job.count = count;
            job.nthreads = nthreads;
            job.write = write;
            job.done.store(0, std::memory_order_relaxed);
            job.seq.fetch_add(1, std::memory_order_release);
            share(0, nthreads);
            while (job.done.load(std::memory_order_acquire) < total - 1)
                std::this_thread::yield();
        };
        std::vector<uint8_t> image(bytes);
        for (uint32_t k = 0; k < kMaxCount; ++k)
            for (uint32_t j = 0; j < kBlockBytes; ++j)
                image[size_t(k) * kBlockBytes + j] = pattern(k % kBlocks, j);
        check(musaMemcpy(gpu, image.data(), bytes, musaMemcpyHostToDevice), "seed device pages");
        auto batch = [&](bool write, uint32_t count, unsigned nthreads) {
            const size_t moving = size_t(count) * kBlockBytes;
            if (write) {
                const auto t0 = Clock::now();
                check(musaMemcpy(pinned, gpu, moving, musaMemcpyDeviceToHost), "device to host");
                const auto t1 = Clock::now();
                dispatch(nthreads, count, true);
                const auto t2 = Clock::now();
                return Sample{us(t0, t2), us(t1, t2)};
            }
            const auto t0 = Clock::now();
            dispatch(nthreads, count, false);
            const auto t1 = Clock::now();
            check(musaMemcpy(gpu, pinned, moving, musaMemcpyHostToDevice), "host to device");
            const auto t2 = Clock::now();
            return Sample{us(t0, t2), us(t0, t1)};
        };
        auto verify = [&](uint32_t count) {
            // Every scratch block then holds its pattern, so a read must return it.
            for (uint32_t k = 0; k < count; ++k)
                for (uint32_t j = 0; j < kBlockBytes; ++j)
                    if (static_cast<uint8_t*>(pinned)[size_t(k) * kBlockBytes + j] != pattern(k % kBlocks, j))
                        throw std::runtime_error("payload mismatch at request " + std::to_string(k) + " byte " +
                                                 std::to_string(j));
        };
        std::puts("count,op,threads,samples,wall_min_us,wall_med_us,wall_p99_us,ssd_med_us,proc_cpu_us");
        for (unsigned nthreads : threads)
            for (uint32_t count : counts)
                for (bool write : {true, false}) {
                    for (uint32_t i = 0; i < kWarmup; ++i)
                        batch(write, count, nthreads);
                    if (!write)
                        verify(count);
                    std::vector<double> wall(repeats), ssd(repeats);
                    const clock_t c0 = std::clock();
                    for (uint32_t i = 0; i < repeats; ++i) {
                        const Sample s = batch(write, count, nthreads);
                        wall[i] = s.wall;
                        ssd[i] = s.ssd;
                    }
                    const double cpu = double(std::clock() - c0) * 1e6 / CLOCKS_PER_SEC / repeats;
                    if (!write)
                        verify(count);
                    const Stats w(wall), s(ssd);
                    std::printf("%u,%s,%u,%u,%.2f,%.2f,%.2f,%.2f,%.1f\n", count, write ? "write" : "read",
                                nthreads, repeats, w.min, w.median, w.p99, s.median, cpu);
                }
        rc = 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
    }
    job.stop.store(true, std::memory_order_relaxed);
    job.seq.fetch_add(1, std::memory_order_release);
    for (auto& w : workers)
        if (w.joinable())
            w.join();
    if ((pinned && musaFreeHost(pinned) != musaSuccess) || (gpu && musaFree(gpu) != musaSuccess))
        rc = 1;
    if (fd >= 0 && close(fd))
        rc = 1;
    if (!rc)
        std::puts("cpu_baseline: O_DIRECT reads and writes of scratch blocks 4096..4132 verified");
    return rc;
}

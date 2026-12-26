// Host DRAM backend check and latency comparison. It needs only a CUDA GPU.
#include "common.hpp"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace mflashkv;
using example::check;
namespace io = mflashkv::cuda;

namespace {
using Clock = std::chrono::steady_clock;

uint64_t word(uint64_t block, uint64_t i, uint64_t seed) {
    return (block << 24 | i) ^ seed;
}
void fill(uint8_t* page, uint64_t block, uint64_t seed) {
    auto* words = reinterpret_cast<uint64_t*>(page);
    for (uint64_t i = 0; i < kBlockBytes / sizeof(uint64_t); ++i)
        words[i] = word(block, i, seed);
}
bool holds(const uint8_t* page, uint64_t block, uint64_t seed) {
    uint64_t w;
    for (uint64_t i = 0; i < kBlockBytes / sizeof(uint64_t); ++i) {
        std::memcpy(&w, page + i * sizeof(w), sizeof(w));
        if (w != word(block, i, seed))
            return false;
    }
    return true;
}
double percentile(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, size_t(p * double(v.size())))];
}

struct Device {
    IoRequest* requests = nullptr;
    uint32_t* count = nullptr;
    IoStatus* results = nullptr;
    IoBatch* batch = nullptr;
    uint8_t* pages = nullptr; // one spare byte for the unaligned pass
};
} // namespace

int main(int argc, char** argv) {
    if (argc < 2 || argc > 5) {
        std::fprintf(stderr, "Usage: host_memory GPU [BLOCKS [BATCH [ITERATIONS]]]\n");
        return 2;
    }
    try {
        using S = example::Session;
        const int gpu = S::number<int>(argv[1]);
        const uint64_t blocks = argc > 2 ? S::number<uint64_t>(argv[2]) : 262144; // 1 GiB
        const uint32_t batch = argc > 3 ? S::number<uint32_t>(argv[3]) : 64;
        const uint32_t iterations = argc > 4 ? S::number<uint32_t>(argv[4]) : 1000;
        if (!batch || batch > blocks || !iterations)
            throw std::runtime_error("Require 0 < BATCH <= BLOCKS and ITERATIONS > 0");

        // Pageable memory, so open_host_memory_link performs the CUDA registration itself.
        const size_t bytes = blocks * kBlockBytes;
        auto* store = static_cast<uint8_t*>(std::aligned_alloc(kBlockBytes, bytes));
        if (!store)
            throw std::runtime_error("Cannot allocate host memory");
        for (uint64_t b = 0; b < blocks; ++b)
            fill(store + b * kBlockBytes, b, 0);

        check(cudaSetDevice(gpu));
        io::IoLink link;
        io::HostMemoryLinkOptions options;
        options.gpu = gpu;
        options.address = store;
        options.block_count = blocks;
        check(io::open_host_memory_link(options, &link), "open_host_memory_link");

        Device d;
        check(cudaMalloc(&d.requests, batch * sizeof(IoRequest)));
        check(cudaMalloc(&d.count, sizeof(uint32_t)));
        check(cudaMalloc(&d.results, batch * sizeof(IoStatus)));
        check(cudaMalloc(&d.batch, sizeof(IoBatch)));
        check(cudaMalloc(&d.pages, size_t(batch) * kBlockBytes + 1));
        const IoBatch descriptor{link.device, {d.requests, d.count, batch}, d.results};
        check(cudaMemcpy(d.batch, &descriptor, sizeof(descriptor), cudaMemcpyHostToDevice));
        cudaStream_t stream;
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

        auto capture = [&](Operation op) {
            cudaGraph_t graph;
            cudaGraphExec_t exec;
            check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            int rc = io::submit_batches(d.batch, 1, stream, op);
            if (!rc)
                rc = io::finish_batches(d.batch, 1, stream);
            const auto end = cudaStreamEndCapture(stream, &graph);
            check(rc, "submit/finish");
            check(end);
            check(cudaGraphInstantiate(&exec, graph, 0));
            check(cudaGraphDestroy(graph));
            return exec;
        };
        const auto read_graph = capture(Operation::Read), write_graph = capture(Operation::Write);

        std::mt19937_64 rng(42);
        std::vector<uint64_t> all(blocks);
        std::iota(all.begin(), all.end(), 0);
        std::vector<IoRequest> requests(batch);
        std::vector<IoStatus> results(batch);
        std::vector<uint8_t> pages(size_t(batch) * kBlockBytes);
        // Distinct blocks, so the write pass has a single writer per block.
        auto choose = [&](uint32_t n, uint32_t offset) {
            for (uint32_t i = 0; i < n; ++i) {
                std::swap(all[i], all[i + rng() % (blocks - i)]);
                requests[i] = {all[i], d.pages + offset + size_t(i) * kBlockBytes, 0};
            }
            check(cudaMemcpyAsync(d.requests, requests.data(), n * sizeof(IoRequest), cudaMemcpyHostToDevice,
                                  stream));
            check(cudaMemcpyAsync(d.count, &n, sizeof(n), cudaMemcpyHostToDevice, stream));
            check(cudaStreamSynchronize(stream));
        };
        auto expect = [&](uint32_t n, IoCode code, const char* what) {
            check(cudaMemcpy(results.data(), d.results, n * sizeof(IoStatus), cudaMemcpyDeviceToHost));
            for (uint32_t i = 0; i < n; ++i)
                if (results[i].code != code)
                    throw std::runtime_error(std::string(what) + ": request " + std::to_string(i) +
                                             " IoCode=" + std::to_string(unsigned(results[i].code)));
        };
        auto read_back = [&](uint32_t n, uint32_t offset) {
            check(cudaMemcpy(pages.data(), d.pages + offset, size_t(n) * kBlockBytes, cudaMemcpyDeviceToHost));
        };

        // Correctness: replay one read graph with a new request list each time.
        std::vector<double> gpu_us, cpu_us;
        uint8_t* staging = nullptr;
        check(cudaMallocHost(&staging, size_t(batch) * kBlockBytes));
        uint64_t* d_ids = nullptr;
        check(cudaMalloc(&d_ids, batch * sizeof(uint64_t)));
        std::vector<uint64_t> ids(batch);
        for (uint32_t it = 0; it < iterations; ++it) {
            choose(batch, 0);
            const auto t0 = Clock::now();
            check(cudaGraphLaunch(read_graph, stream));
            check(cudaStreamSynchronize(stream));
            gpu_us.push_back(std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
            expect(batch, IoCode::Success, "read");
            read_back(batch, 0);
            for (uint32_t i = 0; i < batch; ++i)
                if (!holds(pages.data() + size_t(i) * kBlockBytes, requests[i].block_id, 0))
                    throw std::runtime_error("read: wrong data for block " + std::to_string(requests[i].block_id));

            // Baseline without this backend: the block IDs live on the GPU, so copy them to the
            // host, gather the pages on the CPU and send them back in one transfer.
            for (uint32_t i = 0; i < batch; ++i)
                ids[i] = requests[i].block_id;
            check(cudaMemcpyAsync(d_ids, ids.data(), batch * sizeof(uint64_t), cudaMemcpyHostToDevice, stream));
            check(cudaStreamSynchronize(stream));
            const auto t1 = Clock::now();
            check(cudaMemcpyAsync(ids.data(), d_ids, batch * sizeof(uint64_t), cudaMemcpyDeviceToHost, stream));
            check(cudaStreamSynchronize(stream));
            for (uint32_t i = 0; i < batch; ++i)
                std::memcpy(staging + size_t(i) * kBlockBytes, store + ids[i] * kBlockBytes, kBlockBytes);
            check(cudaMemcpyAsync(d.pages, staging, size_t(batch) * kBlockBytes, cudaMemcpyHostToDevice, stream));
            check(cudaStreamSynchronize(stream));
            cpu_us.push_back(std::chrono::duration<double, std::micro>(Clock::now() - t1).count());
        }

        // Unaligned destination pages take the byte-copy path.
        choose(batch, 1);
        check(cudaGraphLaunch(read_graph, stream));
        check(cudaStreamSynchronize(stream));
        expect(batch, IoCode::Success, "unaligned read");
        read_back(batch, 1);
        for (uint32_t i = 0; i < batch; ++i)
            if (!holds(pages.data() + size_t(i) * kBlockBytes, requests[i].block_id, 0))
                throw std::runtime_error("unaligned read: wrong data");

        // Writes land in host DRAM and leave every other block untouched.
        choose(batch, 0);
        for (uint32_t i = 0; i < batch; ++i)
            fill(pages.data() + size_t(i) * kBlockBytes, requests[i].block_id, 0x5a5a);
        check(cudaMemcpyAsync(d.pages, pages.data(), pages.size(), cudaMemcpyHostToDevice, stream));
        check(cudaGraphLaunch(write_graph, stream));
        check(cudaStreamSynchronize(stream));
        expect(batch, IoCode::Success, "write");
        std::vector<bool> written(blocks);
        for (uint32_t i = 0; i < batch; ++i)
            written[requests[i].block_id] = true;
        for (uint64_t b = 0; b < blocks; ++b)
            if (!holds(store + b * kBlockBytes, b, written[b] ? 0x5a5a : 0))
                throw std::runtime_error("write: wrong host data for block " + std::to_string(b));

        // A batch with any out-of-range block is rejected as a whole.
        choose(batch, 0);
        requests[batch - 1].block_id = blocks;
        check(cudaMemcpyAsync(d.requests, requests.data(), batch * sizeof(IoRequest), cudaMemcpyHostToDevice, stream));
        check(cudaGraphLaunch(read_graph, stream));
        check(cudaStreamSynchronize(stream));
        expect(batch, IoCode::NotCompleted, "out-of-range read");

        // Memory the caller already pinned, here a view 16 bytes into a cudaHostAlloc buffer like a
        // K-cache slice of a pinned tensor, is used in place and stays pinned after close_link.
        {
            const uint64_t n = std::min<uint64_t>(blocks, 64);
            uint8_t* pinned = nullptr;
            check(cudaHostAlloc(&pinned, n * kBlockBytes + 16, cudaHostAllocDefault));
            uint8_t* view = pinned + 16;
            for (uint64_t b = 0; b < n; ++b)
                fill(view + b * kBlockBytes, b, 0x77);
            io::IoLink pinned_link;
            io::HostMemoryLinkOptions pinned_options;
            pinned_options.gpu = gpu;
            pinned_options.address = view;
            pinned_options.block_count = n;
            check(io::open_host_memory_link(pinned_options, &pinned_link), "open_host_memory_link (pinned view)");
            check(cudaGetLastError());
            IoBatch pinned_descriptor{pinned_link.device, {d.requests, d.count, batch}, d.results};
            check(cudaMemcpy(d.batch, &pinned_descriptor, sizeof(pinned_descriptor), cudaMemcpyHostToDevice));
            const uint32_t m = uint32_t(std::min<uint64_t>(n, batch));
            for (uint32_t i = 0; i < m; ++i)
                requests[i] = {uint64_t(m - 1 - i), d.pages + size_t(i) * kBlockBytes, 0};
            check(cudaMemcpy(d.requests, requests.data(), m * sizeof(IoRequest), cudaMemcpyHostToDevice));
            check(cudaMemcpy(d.count, &m, sizeof(m), cudaMemcpyHostToDevice));
            check(io::submit_batches(d.batch, 1, stream, Operation::Read), "submit pinned view");
            check(io::finish_batches(d.batch, 1, stream), "finish pinned view");
            check(cudaStreamSynchronize(stream));
            expect(m, IoCode::Success, "pinned view read");
            read_back(m, 0);
            for (uint32_t i = 0; i < m; ++i)
                if (!holds(pages.data() + size_t(i) * kBlockBytes, m - 1 - i, 0x77))
                    throw std::runtime_error("pinned view read: wrong data");
            check(io::close_link(&pinned_link), "close_link (pinned view)");
            unsigned int flags = 0;
            check(cudaHostGetFlags(&flags, pinned));
            check(cudaFreeHost(pinned));
            check(cudaMemcpy(d.batch, &descriptor, sizeof(descriptor), cudaMemcpyHostToDevice));
        }

        cudaDeviceProp prop{};
        check(cudaGetDeviceProperties(&prop, gpu));
        const double mib = double(batch) * kBlockBytes / (1 << 20);
        std::printf("GPU %s (sm_%d%d), %llu blocks (%.1f GiB), batch %u x 4 KiB, %u iterations\n", prop.name,
                    prop.major, prop.minor, (unsigned long long)blocks, double(bytes) / (1 << 30), batch,
                    iterations);
        std::printf("host memory link   p50 %8.1f us  p99 %8.1f us  %6.2f GiB/s at p50\n",
                    percentile(gpu_us, .5), percentile(gpu_us, .99), mib / 1024 / (percentile(gpu_us, .5) / 1e6));
        std::printf("CPU gather + H2D   p50 %8.1f us  p99 %8.1f us  %6.2f GiB/s at p50\n",
                    percentile(cpu_us, .5), percentile(cpu_us, .99), mib / 1024 / (percentile(cpu_us, .5) / 1e6));
        std::printf("PASS: reads, unaligned reads, writes, out-of-range rejection and pinned views\n");

        check(cudaGraphExecDestroy(read_graph));
        check(cudaGraphExecDestroy(write_graph));
        check(io::close_link(&link), "close_link");
        check(cudaFreeHost(staging));
        check(cudaFree(d_ids));
        check(cudaFree(d.pages));
        check(cudaFree(d.batch));
        check(cudaFree(d.results));
        check(cudaFree(d.count));
        check(cudaFree(d.requests));
        check(cudaStreamDestroy(stream));
        std::free(store);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}

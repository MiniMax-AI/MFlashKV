// Random 4 KiB read throughput of mflashkv::hip::direct on a local SSD.
// Reads only: it never writes to the SSD.
#include "direct.hpp"
#include <algorithm>
#include <chrono>
#include <random>
#include <vector>

using namespace mflashkv;
namespace io = mflashkv::hip::direct;
using example::check;

namespace {
uint32_t number(const char* text, const char* name) {
    uint32_t value = 0;
    const char* end = text + std::strlen(text);
    const auto parsed = std::from_chars(text, end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end || !value)
        throw std::runtime_error(std::string(name) + " must be a positive decimal number");
    return value;
}
template <class T> T* device_array(size_t count) {
    T* p = nullptr;
    check(hipMalloc(&p, count * sizeof(T)));
    return p;
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 3 || argc > 7) {
        std::fprintf(stderr, "Usage: direct_bench GPU CONTROLLER [BATCH=256] [ROUNDS=200] [QUEUE_DEPTH=256] "
                             "[LINKS=1]\n"
                             "Each round reads BATCH random 4 KiB blocks on each of LINKS queue pairs.\n");
        return 2;
    }
    io::IoContext* context = nullptr;
    int exit_code = 0;
    try {
        const uint32_t batch = argc > 3 ? number(argv[3], "BATCH") : 256;
        const uint32_t rounds = argc > 4 ? number(argv[4], "ROUNDS") : 200;
        const uint32_t depth = argc > 5 ? number(argv[5], "QUEUE_DEPTH") : 256;
        const uint32_t links = argc > 6 ? number(argv[6], "LINKS") : 1;
        const size_t total = size_t(batch) * links;

        io::ContextOptions options;
        options.gpu = std::stoi(argv[1]);
        example::select_controller(options, argv[2]);
        options.queue_depth = depth;
        check(io::create_context(options, &context), "create_context");
        std::vector<io::IoLink> link(links);
        for (auto& l : link) {
            check(io::prepare_link(context, io::LinkOptions{}, &l), "prepare_link");
            check(io::activate_link(&l), "activate_link");
        }
        const uint64_t blocks = link[0].queue.block_count;

        // rocm-xio registers a range only if the SSD sees it as one contiguous
        // mapping; a power-of-two allocation of 2 MiB or more is one.
        size_t bytes = 2u << 20;
        while (bytes < total * kBlockBytes)
            bytes *= 2;
        auto* aligned = device_array<uint8_t>(bytes);
        if (reinterpret_cast<uintptr_t>(aligned) % kBlockBytes)
            throw std::runtime_error("GPU allocation is not 4 KiB aligned");
        io::IoBuffer buffer;
        check(io::register_buffer(context, aligned, total * kBlockBytes, &buffer), "register_buffer");

        auto* d_requests = device_array<IoRequest>(total);
        auto* d_results = device_array<IoStatus>(total);
        auto* d_counts = device_array<uint32_t>(links);
        auto* d_batches = device_array<IoBatch>(links);
        std::vector<IoRequest> requests(total);
        std::vector<IoStatus> results(total);
        std::vector<uint32_t> counts(links, batch);
        std::vector<IoBatch> batches(links);
        for (uint32_t l = 0; l < links; ++l)
            batches[l] = {link[l].device, {d_requests + size_t(l) * batch, d_counts + l, batch},
                          d_results + size_t(l) * batch};
        check(hipMemcpy(d_counts, counts.data(), links * sizeof(uint32_t), hipMemcpyHostToDevice));
        check(hipMemcpy(d_batches, batches.data(), links * sizeof(IoBatch), hipMemcpyHostToDevice));
        hipStream_t stream = nullptr;
        check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));

        std::mt19937_64 rng(42);
        std::uniform_int_distribution<uint64_t> pick(0, blocks - 1);
        std::vector<double> seconds;
        // The first round warms up the kernels and is not timed.
        for (uint32_t round = 0; round <= rounds; ++round) {
            for (size_t i = 0; i < total; ++i)
                requests[i] = {pick(rng), aligned + i * kBlockBytes, buffer.view.lkey};
            check(hipMemcpy(d_requests, requests.data(), total * sizeof(IoRequest), hipMemcpyHostToDevice));
            const auto start = std::chrono::steady_clock::now();
            int rc = io::submit_batches(d_batches, links, stream, Operation::Read);
            if (!rc)
                rc = io::finish_batches(d_batches, links, stream);
            check(rc, "submit/finish");
            check(hipStreamSynchronize(stream));
            const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
            check(hipMemcpy(results.data(), d_results, total * sizeof(IoStatus), hipMemcpyDeviceToHost));
            for (size_t i = 0; i < total; ++i)
                if (results[i].code != IoCode::Success) {
                    for (uint32_t l = 0; l < links; ++l) {
                        io::DeviceLink state;
                        check(hipMemcpy(&state, link[l].device, sizeof(state), hipMemcpyDeviceToHost));
                        const auto& e = state.state.rejected;
                        std::fprintf(stderr,
                                     "link %u (qid %u): fault %u, rejected CQE cid %u sq_id %u sq_head %u status "
                                     "0x%x, wave base cid %u count %u, cq_head %u phase %u\n",
                                     l, state.queue.qid, unsigned(state.state.fault), e.cid, e.sq_id, e.sq_head,
                                     e.status, state.state.submit.base_cid, state.state.submit.count,
                                     state.state.nvme.cq_head, state.state.nvme.cq_phase);
                    }
                    throw std::runtime_error("request " + std::to_string(i) + " of round " +
                                             std::to_string(round) + " failed, IoCode=" +
                                             std::to_string(unsigned(results[i].code)));
                }
            if (round)
                seconds.push_back(elapsed.count());
        }

        double sum = 0;
        for (double s : seconds)
            sum += s;
        std::sort(seconds.begin(), seconds.end());
        const auto at = [&](double q) { return seconds[size_t(q * (seconds.size() - 1))] * 1e6; };
        const double ios = double(total) * rounds;
        std::printf("controller %s, %u link(s), queue depth %u, %u blocks per link per round, %u rounds\n",
                    argv[2], links, depth, batch, rounds);
        std::printf("%.0f reads in %.3f s: %.0f IOPS, %.1f MiB/s\n", ios, sum, ios / sum,
                    ios * kBlockBytes / sum / (1024.0 * 1024.0));
        std::printf("round latency (us): min %.0f  p50 %.0f  p99 %.0f  max %.0f  mean %.0f\n", at(0), at(0.5),
                    at(0.99), at(1), sum / rounds * 1e6);
        std::printf("mean time per read at this batch size: %.2f us\n", sum / ios * 1e6);
        for (uint32_t l = 0; l < links; ++l) {
            io::DeviceLink state;
            check(hipMemcpy(&state, link[l].device, sizeof(state), hipMemcpyDeviceToHost));
            std::printf("link %u (qid %u): %llu commands, %llu SQ doorbells, %llu CQ doorbells, %llu CQ scans, "
                        "fault %u\n",
                        l, state.queue.qid, (unsigned long long)state.statistics.nvme_submitted,
                        (unsigned long long)state.statistics.sq_doorbells,
                        (unsigned long long)state.statistics.cq_doorbells,
                        (unsigned long long)state.statistics.cq_polls, unsigned(state.state.fault));
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        exit_code = 1;
    }
    // Deletes the queue pairs and registrations; the process exit frees GPU memory.
    if (int rc = io::close_context(&context)) {
        std::fprintf(stderr, "close_context: %s\n", std::strerror(-rc));
        return 1;
    }
    return exit_code;
}

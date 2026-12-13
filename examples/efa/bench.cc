// Batched random 4 KiB reads over one or more EFA links, replaying one CUDA
// Graph with different device-side requests and counts. Requests are spread
// round-robin over the links. With "verify", first writes a pattern to every
// block in [FIRST_BLOCK, FIRST_BLOCK + BLOCKS) through every link
// (destructive) and checks every page read back.
//
// ENDPOINTS is a run directory (target.bin / peer.bin) or a comma-separated
// list of target endpoint files; each peer file is written next to its
// endpoint with "target" replaced by "peer" in the file name.
#include "common.hpp"
#include <algorithm>
#include <chrono>
#include <random>
#include <sstream>
#include <sys/stat.h>
#include <unordered_set>
#include <vector>

using namespace mflashkv;
namespace io = mflashkv::efa;
using example::check;

namespace {
constexpr uint32_t kLinkBatch = 512;             // requests per link per call
constexpr uint64_t kMagic = 0x4d464b56454641ull; // "MFKVEFA"
void fill(uint8_t* page, uint64_t block) {
    auto* w = reinterpret_cast<uint64_t*>(page);
    for (uint32_t i = 0; i < kBlockBytes / 8; ++i)
        w[i] = kMagic ^ (block << 20) ^ i;
}
bool matches(const uint8_t* page, uint64_t block) {
    const auto* w = reinterpret_cast<const uint64_t*>(page);
    for (uint32_t i = 0; i < kBlockBytes / 8; ++i)
        if (w[i] != (kMagic ^ (block << 20) ^ i))
            return false;
    return true;
}
struct Device {
    IoRequest items[kLinkBatch];
    uint32_t count;
    IoStatus results[kLinkBatch];
};
std::vector<std::pair<std::string, std::string>> endpoint_files(const std::string& spec) {
    struct stat st{};
    if (!stat(spec.c_str(), &st) && S_ISDIR(st.st_mode))
        return {{spec + "/target.bin", spec + "/peer.bin"}};
    std::vector<std::pair<std::string, std::string>> files;
    std::stringstream list(spec);
    for (std::string path; std::getline(list, path, ',');) {
        const auto slash = path.rfind('/');
        const auto name = path.find("target", slash == std::string::npos ? 0 : slash);
        if (name == std::string::npos)
            throw std::runtime_error("Endpoint file name must contain 'target': " + path);
        files.emplace_back(path, std::string(path).replace(name, 6, "peer"));
    }
    return files;
}
double pct(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, size_t(v.size() * p))];
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 6) {
        std::fprintf(
            stderr,
            "Usage: bench ENDPOINTS GPU EFA_DEVICE[,EFA_DEVICE...] FIRST_BLOCK BLOCKS [ITERS] [verify]\n");
        return 2;
    }
    const uint64_t first_block = std::stoull(argv[4]), blocks = std::stoull(argv[5]);
    const int iters = argc > 6 ? std::stoi(argv[6]) : 200;
    const bool verify = argc > 7 && !strcmp(argv[7], "verify");
    std::vector<io::IoContext*> contexts;
    std::vector<io::IoLink> links;
    std::vector<io::IoBuffer> buffers;
    uint8_t* pages = nullptr;
    Device* device = nullptr;
    IoBatch* batches = nullptr;
    cudaStream_t stream = nullptr;
    cudaGraphExec_t read_exec = nullptr, write_exec = nullptr;
    int exit_code = 0;
    try {
        const auto files = endpoint_files(argv[1]);
        const uint32_t nlinks = uint32_t(files.size());
        const uint32_t capacity = nlinks * kLinkBatch;
        if (blocks < capacity)
            throw std::runtime_error("BLOCKS must be at least " + std::to_string(capacity));
        io::ContextOptions options;
        options.gpu = std::stoi(argv[2]);
        // EFA_DEVICE may list several local NICs; links are assigned round-robin.
        std::vector<std::string> nics;
        std::stringstream nic_list(argv[3]);
        for (std::string nic; std::getline(nic_list, nic, ',');)
            nics.push_back(nic);
        contexts.resize(nics.size());
        for (size_t c = 0; c < nics.size(); ++c) {
            options.device = nics[c].c_str();
            check(io::create_context(options, &contexts[c]), "create_context");
        }
        links = std::vector<io::IoLink>(nlinks);
        for (uint32_t k = 0; k < nlinks; ++k) {
            io::LinkOptions remote;
            remote.ssd_id = k;
            remote.first_block = first_block;
            remote.block_count = blocks;
            std::ifstream target(files[k].first, std::ios::binary);
            if (!target.read(reinterpret_cast<char*>(&remote.endpoint), sizeof(remote.endpoint)))
                throw std::runtime_error("Cannot read " + files[k].first);
            mflashkv_efa_endpoint peer{};
            check(io::prepare_link(contexts[k % contexts.size()], remote, &links[k], &peer), "prepare_link");
            example::save(files[k].second, &peer, sizeof(peer));
        }
        std::fprintf(stderr, "Connect %u peer file(s) on the target(s), then press Enter.\n", nlinks);
        if (std::getchar() == EOF)
            throw std::runtime_error("Missing target connection acknowledgement");
        for (auto& link : links)
            check(io::activate_link(&link), "activate_link");

        check(cudaMalloc(&pages, size_t(capacity) * kBlockBytes));
        buffers = std::vector<io::IoBuffer>(contexts.size());
        for (size_t c = 0; c < contexts.size(); ++c)
            check(io::register_buffer(contexts[c], pages, size_t(capacity) * kBlockBytes, &buffers[c]),
                  "register_buffer");
        check(cudaMalloc(&device, nlinks * sizeof(Device)));
        check(cudaMalloc(&batches, nlinks * sizeof(IoBatch)));
        std::vector<IoBatch> host_batches(nlinks);
        for (uint32_t k = 0; k < nlinks; ++k)
            host_batches[k] = {
                links[k].device, {device[k].items, &device[k].count, kLinkBatch}, device[k].results};
        check(cudaMemcpy(batches, host_batches.data(), nlinks * sizeof(IoBatch), cudaMemcpyHostToDevice));
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

        auto capture = [&](Operation op, cudaGraphExec_t* exec) {
            cudaGraph_t graph;
            check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            int rc = io::submit_batches(batches, nlinks, stream, op);
            if (!rc)
                rc = io::finish_batches(batches, nlinks, stream);
            const auto ended = cudaStreamEndCapture(stream, &graph);
            check(rc, "submit/finish");
            check(ended);
            check(cudaGraphInstantiate(exec, graph, 0));
            check(cudaGraphDestroy(graph));
        };
        capture(Operation::Read, &read_exec);
        capture(Operation::Write, &write_exec);

        // items[k * kLinkBatch + j] is the j-th request of link k and uses page k * kLinkBatch + j.
        std::vector<IoRequest> items(capacity);
        std::vector<uint32_t> counts(nlinks);
        std::vector<IoStatus> results(kLinkBatch);
        std::vector<uint8_t> host(size_t(capacity) * kBlockBytes);
        for (uint32_t i = 0; i < capacity; ++i)
            items[i] = {0, pages + size_t(i) * kBlockBytes,
                        buffers[(i / kLinkBatch) % contexts.size()].view.lkey};
        double device_us = 0;
        std::vector<double> link_us(nlinks);
        auto run = [&](cudaGraphExec_t exec) {
            for (uint32_t k = 0; k < nlinks; ++k) {
                check(cudaMemcpyAsync(device[k].items, &items[k * kLinkBatch], counts[k] * sizeof(IoRequest),
                                      cudaMemcpyHostToDevice, stream));
                check(cudaMemcpyAsync(&device[k].count, &counts[k], sizeof(uint32_t), cudaMemcpyHostToDevice,
                                      stream));
            }
            check(cudaStreamSynchronize(stream));
            const auto t0 = std::chrono::steady_clock::now();
            check(cudaGraphLaunch(exec, stream));
            check(cudaStreamSynchronize(stream));
            const double us =
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            uint64_t issued = UINT64_MAX, finished = 0;
            for (uint32_t k = 0; k < nlinks; ++k) {
                io::LinkStateDevice state;
                check(cudaMemcpy(&state, &links[k].device->state, sizeof(state), cudaMemcpyDeviceToHost));
                if (counts[k]) {
                    issued = std::min(issued, state.issued_ns);
                    finished = std::max(finished, state.finished_ns);
                    link_us[k] = (state.finished_ns - state.issued_ns) / 1e3;
                }
                check(cudaMemcpy(results.data(), device[k].results, counts[k] * sizeof(IoStatus),
                                 cudaMemcpyDeviceToHost));
                for (uint32_t i = 0; i < counts[k]; ++i)
                    if (results[i].code != IoCode::Success) {
                        std::fprintf(
                            stderr, "link %u: fault=%u nic_error=%#x sq_pc=%u cq_ci=%u rx_ci=%u sq_tail=%u\n",
                            k, state.fault, state.nic_error, state.nic.sq_pc, state.nic.cq_ci,
                            state.nic.rx_ci, state.nvme.sq_tail);
                        throw std::runtime_error(
                            "link " + std::to_string(k) + " request " + std::to_string(i) +
                            " failed, IoCode=" + std::to_string(unsigned(results[i].code)) +
                            " sct=" + std::to_string(results[i].nvme_sct) +
                            " sc=" + std::to_string(results[i].nvme_sc));
                    }
            }
            device_us = (finished - issued) / 1e3;
            return us;
        };
        auto spread = [&](uint32_t n) {
            for (uint32_t k = 0; k < nlinks; ++k)
                counts[k] = n / nlinks + (k < n % nlinks);
        };

        if (verify) {
            const auto t0 = std::chrono::steady_clock::now();
            for (uint64_t b = 0; b < blocks; b += kLinkBatch) {
                const uint32_t n = uint32_t(std::min<uint64_t>(kLinkBatch, blocks - b));
                for (uint32_t k = 0; k < nlinks; ++k) {
                    counts[k] = n;
                    for (uint32_t j = 0; j < n; ++j) {
                        items[k * kLinkBatch + j].block_id = b + j;
                        fill(host.data() + (size_t(k) * kLinkBatch + j) * kBlockBytes, first_block + b + j);
                    }
                }
                check(cudaMemcpy(pages, host.data(), host.size(), cudaMemcpyHostToDevice));
                run(write_exec);
            }
            std::printf("wrote %lu verification blocks on %u link(s) in %.2fs\n", (unsigned long)blocks,
                        nlinks, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }

        std::mt19937_64 rng(1);
        uint64_t checked_pages = 0;
        std::printf("links %u\n%6s %9s %9s %9s %9s %9s %9s\n", nlinks, "batch", "host_p50", "host_p99",
                    "dev_p50", "dev_p99", "us/blk", "MIOPS");
        for (uint32_t n : {1u, 8u, 32u, 64u, 127u, 256u, 512u, 1024u, 2048u, 4096u, 8192u, 16384u, 32768u}) {
            if (n > capacity)
                break;
            spread(n);
            std::vector<double> lat, dev;
            std::vector<std::vector<double>> per_link(nlinks);
            const int warmup = std::max(10, iters / 5); // discarded
            for (int it = -warmup; it < iters; ++it) {
                std::unordered_set<uint64_t> used;
                for (uint32_t k = 0; k < nlinks; ++k)
                    for (uint32_t j = 0; j < counts[k]; ++j) {
                        uint64_t b;
                        do
                            b = rng() % blocks;
                        while (!used.insert(b).second);
                        items[k * kLinkBatch + j].block_id = b;
                    }
                if (verify)
                    check(cudaMemsetAsync(pages, 0, size_t(capacity) * kBlockBytes, stream));
                const double us = run(read_exec);
                if (it >= 0) {
                    lat.push_back(us);
                    dev.push_back(device_us);
                    for (uint32_t k = 0; k < nlinks; ++k)
                        if (counts[k])
                            per_link[k].push_back(link_us[k]);
                }
                if (verify) {
                    check(cudaMemcpy(host.data(), pages, host.size(), cudaMemcpyDeviceToHost));
                    for (uint32_t k = 0; k < nlinks; ++k)
                        for (uint32_t j = 0; j < counts[k]; ++j, ++checked_pages) {
                            const auto& r = items[k * kLinkBatch + j];
                            if (!matches(host.data() + (size_t(k) * kLinkBatch + j) * kBlockBytes,
                                         first_block + r.block_id))
                                throw std::runtime_error("data mismatch on link " + std::to_string(k) +
                                                         " block " + std::to_string(r.block_id));
                        }
                }
            }
            const double p50 = pct(lat, 0.5), d50 = pct(dev, 0.5);
            std::printf("%6u %9.1f %9.1f %9.1f %9.1f %9.2f %9.3f\n", n, p50, pct(lat, 0.99), d50,
                        pct(dev, 0.99), p50 / n, n / d50);
            if (n == nlinks && nlinks > 1) {
                std::printf("       per-link dev_p50:");
                for (uint32_t k = 0; k < nlinks; ++k)
                    std::printf(" %.1f", pct(per_link[k], 0.5));
                std::printf("\n");
            }
        }
        if (verify)
            std::printf("verified %lu pages\n", (unsigned long)checked_pages);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        exit_code = 1;
    }
    if (read_exec)
        (void)cudaGraphExecDestroy(read_exec);
    if (write_exec)
        (void)cudaGraphExecDestroy(write_exec);
    for (auto*& context : contexts)
        if (int rc = io::close_context(&context)) {
            std::fprintf(stderr, "close_context: %s\n", std::strerror(-rc));
            return 1;
        }
    if (stream)
        (void)cudaStreamDestroy(stream);
    if (batches)
        (void)cudaFree(batches);
    if (device)
        (void)cudaFree(device);
    if (pages)
        (void)cudaFree(pages);
    return exit_code;
}

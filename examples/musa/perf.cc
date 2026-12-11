#include "mflashkv/musa.hpp"
#include "files.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <sstream>
#include <utility>
#include <vector>

using namespace mflashkv;
using namespace sample;
namespace io = mflashkv::musa;
namespace {
using Policy = io::ReadPolicy;
using Clock = std::chrono::steady_clock;
constexpr uint32_t kCapacity = 2048, kWarmup = 10, kOraclePages = 32;
struct Input {
    IoRequest requests[kCapacity];
    uint32_t count;
    IoBatch batch;
};
struct Config {
    uint32_t count;
    Operation op;
    const char* peer; // `pre`, `live` at the scripted peer, `ssd` otherwise
    Policy policy;
    uint32_t first; // position of this configuration's first request at the peer
};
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
struct Timing {
    Stats wall, cpu;      // host time of a whole batch, and of the CPU spent inside the launch calls
    double process_cpu;   // process CPU time per batch, all threads
};
// wall and CPU of one launch.
using Sample = std::pair<double, double>;
io::LinkState state(io::IoLink* link) {
    io::LinkState s{};
    check(io::query_link_state(link, &s), "query_link_state");
    return s;
}
double us(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::micro>(b - a).count();
}
} // namespace

// One batch of N 4 KiB requests per iteration. Every configuration runs through
// up to three launch paths: `eager` submits and finishes on the null stream and
// synchronizes the device, `stream` does the same on a non-blocking stream,
// `graph` replays a captured graph. mp_31 offers no device clock that is
// comparable across launches, so all timings are host-side.
int main(int argc, char** argv) {
    const bool script = argc == 11 && !strcmp(argv[9], "--script");
    const bool ssd = argc == 10 && !strcmp(argv[9], "--ssd");
    if (!script && !ssd) {
        std::fprintf(stderr,
                     "Usage: perf RUN_DIR LOCAL_HCA GID_INDEX FIRST_BLOCK BLOCK_COUNT ORACLE COUNTS REPEATS "
                     "--script DEPTH\n"
                     "       perf RUN_DIR LOCAL_HCA GID_INDEX FIRST_BLOCK BLOCK_COUNT - COUNTS REPEATS --ssd\n"
                     "COUNTS is a comma-separated list; REPEATS is at least 100.\n"
                     "Environment PERF_PATHS=eager,stream,graph selects the launch paths.\n");
        return 2;
    }
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    io::IoContext* ctx = nullptr;
    io::IoLink* link = nullptr;
    io::IoBuffer* buf = nullptr;
    musaStream_t stream = nullptr;
    musaGraphExec_t exec = nullptr;
    uint8_t* pool = nullptr;
    uint8_t* scratch = nullptr;
    IoStatus* results = nullptr;
    Input* device = nullptr;
    int rc = 1;
    try {
        std::string dir = argv[1];
        const uint32_t first_block = number(argv[4]), block_count = number(argv[5]);
        if (first_block > (1u << 20) || !block_count || block_count > 4096)
            throw std::runtime_error("bad FIRST_BLOCK or BLOCK_COUNT");
        std::vector<uint32_t> counts;
        {
            std::istringstream list(argv[7]);
            std::string item;
            while (std::getline(list, item, ','))
                counts.push_back(uint32_t(number(item.c_str())));
        }
        for (uint32_t n : counts)
            if (!n || n > kCapacity)
                throw std::runtime_error("COUNTS must be in 1.." + std::to_string(kCapacity));
        const uint32_t repeats = number(argv[8]);
        if (repeats < 100)
            throw std::runtime_error("REPEATS must be at least 100");
        if (script && !io::valid_queue_depth(uint32_t(number(argv[10]))))
            throw std::runtime_error("bad scripted DEPTH");
        std::array<uint8_t, kOraclePages * kBlockBytes> oracle{};
        if (script)
            read_file(argv[6], oracle.data(), oracle.size());

        // Launch paths in the order in which each configuration runs them.
        std::vector<std::pair<const char*, unsigned>> paths; // name, path index
        {
            const char* wanted = std::getenv("PERF_PATHS");
            unsigned index = 0;
            for (const char* name : {"eager", "stream", "graph"})
                if (!wanted || std::strstr(wanted, name))
                    paths.push_back({name, index++});
        }
        if (paths.empty())
            throw std::runtime_error("PERF_PATHS selects no launch path");
        std::vector<Config> configs;
        for (uint32_t count : counts)
            for (Operation op : {Operation::Read, Operation::Write}) {
                const std::vector<const char*> peers = ssd ? std::vector<const char*>{"ssd"}
                                                          : std::vector<const char*>{"pre", "live"};
                const std::vector<Policy> policies = op == Operation::Write
                                                         ? std::vector<Policy>{Policy::Fused}
                                                         : std::vector<Policy>{Policy::Fused, Policy::Pipelined};
                for (const char* peer : peers)
                    for (Policy policy : policies)
                        configs.push_back({count, op, peer, policy, 0});
            }
        if (script) {
            // One plan line per batch: the peer serves a whole line as one or more waves.
            // Requests of all lines share one position counter.
            std::ostringstream text;
            uint32_t position = 0;
            for (auto& c : configs) {
                c.first = position;
                const std::string line = std::string(c.op == Operation::Write ? "w" : "") + c.peer +
                                        (c.policy == Policy::Fused ? "f" : "") + ' ' + std::to_string(c.count) + " 0\n";
                for (uint32_t i = 0; i < (kWarmup + repeats) * paths.size(); ++i)
                    text << line;
                position += c.count * (kWarmup + repeats) * paths.size();
            }
            const auto s = text.str();
            publish(dir + "/plan", s.data(), s.size());
        }

        io::ContextOptions co{};
        co.hca = argv[2];
        co.gid_index = int(number(argv[3]));
        check(io::create_context(co, &ctx), "create_context");
        check(musaStreamCreateWithFlags(&stream, musaStreamNonBlocking), "create stream");
        io::LinkOptions lo{};
        lo.first_block = first_block;
        lo.block_count = block_count;
        await(dir + "/target.bin");
        read_file(dir + "/target.bin", &lo.endpoint, sizeof(lo.endpoint));
        mflashkv_endpoint peer{};
        check(io::prepare_link(ctx, lo, &link, &peer), "prepare_link");
        publish(dir + "/peer.bin", &peer, sizeof(peer));
        await(dir + "/connected");
        check(io::activate_link(link), "activate_link");
        check(musaMalloc(reinterpret_cast<void**>(&pool), size_t(kCapacity) * kBlockBytes), "allocate pages");
        check(io::register_buffer(ctx, pool, size_t(kCapacity) * kBlockBytes, &buf), "register_buffer");
        check(musaMalloc(reinterpret_cast<void**>(&results), size_t(kCapacity) * sizeof(IoStatus)),
              "allocate results");
        check(musaMalloc(reinterpret_cast<void**>(&device), sizeof(Input)), "allocate descriptors");
        check(musaMalloc(reinterpret_cast<void**>(&scratch), kBlockBytes), "allocate scratch");

        const auto timed = [&](auto&& batch, auto&& after) {
            std::vector<double> wall(repeats), cpu(repeats);
            clock_t process = 0;
            for (uint32_t i = 0; i < repeats; ++i) {
                const clock_t c0 = std::clock();
                const Sample s = batch(kWarmup + i); // batch indexes continue after the warm-ups
                process += std::clock() - c0;
                wall[i] = s.first;
                cpu[i] = s.second;
                after(kWarmup + i);
                if (std::getenv("PERF_TRACE")) {
                    io::LinkState l{};
                    check(io::query_link_state(link, &l), "query_link_state");
                    std::fprintf(stderr,
                                 "trace batch %u wall %.1f cpu %.1f waves %llu sq %llu cq %llu submitted %llu rdma %llu "
                                 "failures %llu fault %u\n",
                                 kWarmup + i, s.first, s.second, (unsigned long long)l.statistics.waves,
                                 (unsigned long long)l.statistics.sq_doorbells,
                                 (unsigned long long)l.statistics.cq_doorbells,
                                 (unsigned long long)l.statistics.nvme_submitted,
                                 (unsigned long long)l.statistics.rdma_ops, (unsigned long long)l.statistics.failures,
                                 l.fault);
                }
            }
            return Timing{Stats(wall), Stats(cpu), double(process) * 1e6 / CLOCKS_PER_SEC / repeats};
        };
        auto row = [&](const Timing& t) {
            std::printf(",%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.1f", t.wall.min, t.wall.median, t.wall.p99, t.cpu.min,
                        t.cpu.median, t.cpu.p99, t.process_cpu);
        };
        auto control = [&](const char* path, auto&& launch) {
            for (uint32_t i = 0; i < kWarmup; ++i)
                launch();
            std::printf("0,memset,none,-,%s,%u", path, repeats);
            const Timing t = timed([&](uint32_t) { return launch(); }, [](uint32_t) {});
            row(t);
            std::puts(",,,,0,yes");
        };
        auto sync_stream = [&]() {
            const auto t0 = Clock::now();
            check(musaStreamSynchronize(stream), "stream synchronize");
            return std::pair(us(t0, Clock::now()), 0.0);
        };
        control("stream", [&]() {
            const auto t0 = Clock::now();
            check(musaMemsetAsync(scratch, 0, kBlockBytes, stream), "memset");
            const auto t1 = Clock::now();
            const auto s = sync_stream();
            return std::pair(s.first, us(t0, t1));
        });
        {
            musaGraph_t graph = nullptr;
            check(musaStreamBeginCapture(stream, musaStreamCaptureModeThreadLocal), "begin capture");
            const int set = musaMemsetAsync(scratch, 0, kBlockBytes, stream);
            const int end = musaStreamEndCapture(stream, &graph);
            check(set, "memset capture");
            check(end, "end capture");
            check(musaGraphInstantiate(&exec, graph, 0), "instantiate");
            check(musaGraphDestroy(graph), "destroy graph");
            control("graph", [&]() {
                const auto t0 = Clock::now();
                check(musaGraphLaunch(exec, stream), "graph launch");
                const auto t1 = Clock::now();
                const auto s = sync_stream();
                return std::pair(s.first, us(t0, t1));
            });
            check(musaGraphExecDestroy(exec), "destroy graph exec");
            exec = nullptr;
        }

        std::vector<uint8_t> seeded(size_t(kCapacity) * kBlockBytes), data(seeded.size());
        std::vector<IoStatus> got(kCapacity);
        // The scripted peer expects byte j of write request p to be p * 131 + j.
        std::vector<std::array<uint8_t, kBlockBytes>> wtab(256);
        for (uint32_t p = 0; p < 256; ++p)
            for (uint32_t j = 0; j < kBlockBytes; ++j)
                wtab[p][j] = uint8_t(p * 131 + j);
        const auto ssd_byte = [&](uint32_t k, uint32_t j) { return uint8_t((k % block_count) * 131 + j); };
        // PERF_VERIFY=all checks the read payload after every batch; by default only after the last one.
        const bool verify_all = std::getenv("PERF_VERIFY") && !strcmp(std::getenv("PERF_VERIFY"), "all");
        bool payload = true;
        uint32_t bad = 0;
        // `i` counts this path's batches from zero. Scripted request k of batch i is the peer's request
        // first + i * count + k.
        auto payload_ok = [&](const Config& c, uint32_t first, uint32_t i) {
            if (c.op == Operation::Write)
                return true;
            check(musaMemcpy(data.data(), pool, size_t(c.count) * kBlockBytes, musaMemcpyDeviceToHost),
                  "copy payload");
            for (uint32_t k = 0; k < c.count; ++k)
                for (uint32_t j = 0; j < kBlockBytes; ++j) {
                    uint8_t want;
                    if (script) {
                        const uint32_t p = first + i * c.count + k;
                        want = oracle[(p % kOraclePages) * kBlockBytes + j] ^ uint8_t(p >> (8 * (j & 1)));
                    } else {
                        want = ssd_byte(k, j);
                    }
                    if (data[size_t(k) * kBlockBytes + j] != want) {
                        std::fprintf(stderr, "payload mismatch at request %u byte %u of iteration %u\n", k, j, i);
                        if (j == 0)
                            for (unsigned t = 0; t < 4 && t < c.count; ++t) { // the first bytes seen against the bytes wanted
                                auto expect = [&](unsigned b) {
                                    if (!script)
                                        return ssd_byte(t, b);
                                    const uint32_t p = first + i * c.count + t;
                                    return uint8_t(oracle[(p % kOraclePages) * kBlockBytes + b] ^
                                                   uint8_t(p >> (8 * (b & 1))));
                                };
                                std::fprintf(stderr, "  page %u: got %02x %02x %02x %02x want %02x %02x %02x %02x\n", t,
                                             data[size_t(t) * kBlockBytes], data[size_t(t) * kBlockBytes + 1],
                                             data[size_t(t) * kBlockBytes + 2], data[size_t(t) * kBlockBytes + 3],
                                             expect(0), expect(1), expect(2), expect(3));
                            }
                        return false;
                    }
                }
            return true;
        };
        auto verify = [&](const Config& c, uint32_t i) {
            check(musaMemcpy(got.data(), results, c.count * sizeof(IoStatus), musaMemcpyDeviceToHost),
                  "copy results");
            for (uint32_t k = 0; k < c.count; ++k)
                if (got[k].code != IoCode::Success) {
                    if (!bad)
                        std::fprintf(stderr, "IoCode=%u at request %u of iteration %u\n", unsigned(got[k].code), k, i);
                    ++bad;
                }
        };
        // Descriptors of one batch, and the payload before a write. `i` counts
        // this path's batches from zero.
        auto prepare = [&](const Config& c, uint32_t i, uint32_t first) {
            Input in{};
            in.count = c.count;
            in.batch = {io::device_handle(link), {device->requests, &device->count, kCapacity}, results};
            for (uint32_t k = 0; k < c.count; ++k) {
                const uint32_t block = script ? (c.count - 1 - k) % 4096 : k % block_count;
                in.requests[k] = {block, pool + size_t(k) * kBlockBytes, io::local_key(buf)};
            }
            check(musaMemcpy(device, &in, sizeof(in), musaMemcpyHostToDevice), "copy descriptors");
            // Pending is zero: a batch that does not run cannot pass on stale statuses.
            check(musaMemset(results, 0, c.count * sizeof(IoStatus)), "reset results");
            if (c.op == Operation::Write && (script || i == 0)) {
                for (uint32_t k = 0; k < c.count; ++k) {
                    uint8_t* page = seeded.data() + size_t(k) * kBlockBytes;
                    if (script)
                        std::memcpy(page, wtab[(first + i * c.count + k) % 256].data(), kBlockBytes);
                    else
                        for (uint32_t j = 0; j < kBlockBytes; ++j)
                            page[j] = ssd_byte(k, j);
                }
                check(musaMemcpy(pool, seeded.data(), size_t(c.count) * kBlockBytes, musaMemcpyHostToDevice),
                      "seed write payload");
            }
        };
        auto run = [&](const Config& c, unsigned pi, const char* path, auto&& batch) {
            const uint32_t rounds = kWarmup + repeats;
            const uint32_t first = c.first + pi * rounds * c.count; // this path's first plan line
            bad = 0, payload = true;
            auto after = [&](uint32_t i) {
                verify(c, i);
                if (verify_all)
                    payload = payload_ok(c, first, i) && payload;
            };
            for (uint32_t i = 0; i < kWarmup; ++i) {
                batch(i);
                after(i);
            }
            const auto before = state(link);
            std::printf("%u,%s,%s,%s,%s,%u", c.count, c.op == Operation::Read ? "read" : "write", c.peer,
                        c.op == Operation::Write ? "-" : c.policy == Policy::Fused ? "fused" : "pipelined", path,
                        repeats);
            const Timing t = timed(batch, after);
            const auto now = state(link);
            check(io::check_link(link), "link");
            // The last batch must have landed the expected bytes. Earlier batches count when PERF_VERIFY=all.
            payload = payload_ok(c, first, rounds - 1) && payload;
            row(t);
            auto per_batch = [&](uint64_t io::LinkStatistics::* f) {
                return double(now.statistics.*f - before.statistics.*f) / repeats;
            };
            std::printf(",%.1f,%.1f,%.1f,%.1f,%u,%s\n", per_batch(&io::LinkStatistics::rdma_ops),
                        per_batch(&io::LinkStatistics::cq_reads), per_batch(&io::LinkStatistics::data_reads),
                        per_batch(&io::LinkStatistics::nvme_submitted), bad, payload ? "yes" : "NO");
            if (bad)
                throw std::runtime_error(std::to_string(bad) + " statuses other than Success");
            if (!payload)
                throw std::runtime_error("payload mismatch");
        };

        std::puts("count,op,peer,policy,path,samples,wall_min_us,wall_med_us,wall_p99_us,cpu_min_us,cpu_med_us,"
                  "cpu_p99_us,proc_cpu_us,rdma_ops,cq_reads,data_reads,nvme_submitted,non_success,payload_ok");
        // PERF_CONFIGS=FROM:TO runs the configurations with indexes in [FROM, TO) of the full list. The plan
        // always covers every configuration, so a failed range can be rerun against a fresh peer.
        unsigned from = 0, to = unsigned(configs.size());
        if (const char* range = std::getenv("PERF_CONFIGS")) {
            const std::string spec(range);
            const auto colon = spec.find(':');
            if (colon == std::string::npos || colon + 1 >= spec.size())
                throw std::runtime_error("bad PERF_CONFIGS");
            const int f = int(number(spec.substr(0, colon).c_str())), t = int(number(spec.c_str() + colon + 1));
            if (f < 0 || t < f || unsigned(t) > configs.size() || unsigned(f) >= configs.size())
                throw std::runtime_error("bad PERF_CONFIGS");
            from = unsigned(f), to = unsigned(t);
            // Such a run meets its peer at request zero (the peer skips the earlier plan lines).
            const uint32_t base = configs[from].first;
            for (auto& c : configs)
                c.first -= base;
        }
        for (unsigned ci = from; ci < to; ++ci) {
            auto& c = configs[ci];
            for (const auto& [path, pi] : paths) {
                const uint32_t rounds = kWarmup + repeats;
                const uint32_t first = c.first + pi * rounds * c.count;
                auto prepare_batch = [&](uint32_t i) { prepare(c, i, first); };
                if (std::strcmp(path, "eager") == 0 || std::strcmp(path, "stream") == 0) {
                    const musaStream_t s = std::strcmp(path, "stream") == 0 ? stream : nullptr;
                    run(c, pi, path, [&](uint32_t i) {
                        prepare_batch(i);
                        const auto t0 = Clock::now();
                        const int submit = io::submit_batches(&device->batch, 1, s, c.op);
                        const int finish = submit ? submit : io::finish_batches(&device->batch, 1, s, c.policy);
                        const auto t1 = Clock::now();
                        const int sync = s ? musaStreamSynchronize(s) : musaDeviceSynchronize();
                        const auto t2 = Clock::now();
                        check(submit, "submit");
                        check(finish, "finish");
                        check(sync, "synchronize");
                        return std::pair(us(t0, t2), us(t0, t1));
                    });
                } else {
                    musaGraph_t graph = nullptr;
                    check(musaStreamBeginCapture(stream, musaStreamCaptureModeThreadLocal), "begin capture");
                    const int submit = io::submit_batches(&device->batch, 1, stream, c.op);
                    const int finish = submit ? submit : io::finish_batches(&device->batch, 1, stream, c.policy);
                    const int end = musaStreamEndCapture(stream, &graph);
                    check(submit, "submit capture");
                    check(finish, "finish capture");
                    check(end, "end capture");
                    check(musaGraphInstantiate(&exec, graph, 0), "instantiate");
                    check(musaGraphDestroy(graph), "destroy graph");
                    run(c, pi, path, [&](uint32_t i) {
                        prepare_batch(i);
                        const auto t0 = Clock::now();
                        const int launch = musaGraphLaunch(exec, stream);
                        const auto t1 = Clock::now();
                        const int sync = musaStreamSynchronize(stream);
                        const auto t2 = Clock::now();
                        check(launch, "graph launch");
                        check(sync, "stream synchronize");
                        return std::pair(us(t0, t2), us(t0, t1));
                    });
                    check(musaGraphExecDestroy(exec), "destroy graph exec");
                    exec = nullptr;
                }
            }
        }
        rc = 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
    }
    // Retire graphs and stop submissions before any memory is released.
    if (int close = io::close_context(&ctx)) {
        std::fprintf(stderr, "close_context: %d; retaining memory until exit\n", close);
        return 1;
    }
    if (exec && musaGraphExecDestroy(exec) != musaSuccess)
        rc = 1;
    if ((device && musaFree(device) != musaSuccess) || (results && musaFree(results) != musaSuccess) ||
        (pool && musaFree(pool) != musaSuccess) || (scratch && musaFree(scratch) != musaSuccess) ||
        (stream && musaStreamDestroy(stream) != musaSuccess))
        rc = 1;
    if (!rc)
        std::puts("perf: every batch completed with IoCode::Success, read payloads verified, link healthy");
    return rc;
}

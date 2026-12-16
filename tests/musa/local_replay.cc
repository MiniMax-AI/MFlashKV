// RAM-backed replay of the local NVMe transport. The real submit and finish
// kernels drive a DeviceLink whose SQ, payload slots and pages live in GPU
// memory; the CQ and the doorbells are host memory that a host thread services
// as the SSD would. No musa-p2pio device or SSD is used.
//
//   baseline   every request completes: all Success and the pages are copied
//   timeout    nothing completes: the finish kernel returns near the deadline,
//              faults the link and reports TransportError
//   malformed  one CQE is invalid (foreign QID, repeated CID, CID outside the
//              wave, SQ head past the queue): fault, and neither that request
//              nor any later one becomes Success
//   crosswave  two waves in one batch retire in order, and a second wave that
//              is rejected before posting leaves the first wave's results intact
//   anchor     a full write wave retires within a budget that covers retirement
//              plus half of its preparation, which the doorbell precedes
#include "mflashkv/musa.hpp"
#include "mflashkv/nvme.hpp"
#include "src/musa/host_internal.hpp"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <utility>
#include <vector>
using namespace mflashkv;
using namespace mflashkv::musa;
namespace nv = mflashkv::nvme;
namespace det = mflashkv::musa::detail;
#define CK(x)                                                                                                 \
    do {                                                                                                      \
        int rc_ = (x);                                                                                        \
        if (rc_) {                                                                                            \
            printf("%s:%d %s=%d (%s)\n", __FILE__, __LINE__, #x, rc_, musaGetErrorString(musaError_t(rc_))); \
            exit(2);                                                                                          \
        }                                                                                                     \
    } while (0)
constexpr unsigned N = 4200, D = kQueueDepth;
static_assert(D == 2048, "replay assumes a 2048-deep queue");
struct Mem {
    volatile uint32_t db, ack;
    volatile uint32_t cq[D][4];
};
enum class Mode { Complete, Stall, Qid, DupCid, OutsideCid, BadHead, NvmeError };
struct Result {
    DeviceLink link;
    std::vector<IoStatus> status;
    double finish_ms = 0, prep_ms = 0;
};
struct Env {
    musaStream_t stream{};
    Mem *host = nullptr, *dev = nullptr;
    DeviceLink* links;
    IoBatch* batches;
    unsigned* count;
    IoStatus* out;
    IoRequest* req;
    uint8_t* pages;
    uint8_t* data;
    nv::Command* sq;
    uint32_t ticks_per_us = 0;
    ClockOffsets offsets{};
};
template <class T> T* alloc(size_t n) { T* p; CK(musaMalloc((void**)&p, n * sizeof(T))); return p; }
template <class T> void put(T* p, const void* v, size_t n = 1) {
    CK(musaMemcpy(p, v, n * sizeof(T), musaMemcpyHostToDevice));
}
template <class T> void get(const T* p, void* v, size_t n = 1) {
    CK(musaMemcpy(v, p, n * sizeof(T), musaMemcpyDeviceToHost));
}
static double ms(std::chrono::steady_clock::duration d) {
    return std::chrono::duration<double, std::milli>(d).count();
}
static void pause(unsigned us, const std::atomic<bool>& stop) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(us);
    while (!stop && std::chrono::steady_clock::now() < until)
        std::this_thread::sleep_for(std::chrono::microseconds(20));
}
static unsigned count(const std::vector<IoStatus>& s, IoCode c) {
    unsigned n = 0;
    for (auto x : s)
        n += x.code == c;
    return n;
}
// One run: reset the link, submit and finish back to back, copy out the outcome.
// invalid_tail requests at the end of the batch name blocks outside the namespace.
static Result replay(Env& e, Mode mode, unsigned n, uint64_t timeout_ns, bool write, unsigned bad, unsigned delay_us,
                     unsigned invalid_tail = 0) {
    memset(e.host, 0, sizeof(Mem));
    DeviceLink init{};
    init.transport = LinkTransport::Local;
    init.read_only = !write;
    init.timeout_ns = timeout_ns;
    init.offsets = e.offsets;
    init.ticks_per_us = e.ticks_per_us;
    init.link_id = 7;
    init.remote.nvme = {0x6500, 1, 1, 512, 1u << 20, D, D, 1048576, N};
    init.state.nvme = {0, 0, 1, 0};
    auto& m = init.remote.memory;
    m.sq = {uintptr_t(e.sq), 0, D * 64};
    m.cq = {uintptr_t(&e.dev->cq[0][0]), 0, D * 16};
    m.data = {uintptr_t(e.data), 0, D * uint32_t(kBlockBytes)};
    m.sqdb = {uintptr_t(&e.dev->db), 0, 4};
    m.cqdb = {uintptr_t(&e.dev->ack), 0, 4};
    for (unsigned j = 0; j < D; ++j)
        m.data_dma[j] = 0x100000u + j * kBlockBytes;
    std::vector<IoRequest> req(n);
    for (unsigned i = 0; i < n; i++) {
        const bool outside = i >= n - invalid_tail;
        req[i] = {i + (outside ? N : 0), e.pages + size_t(i) * kBlockBytes, 0};
    }
    put(e.req, req.data(), n);
    put(e.count, &n);
    put(e.links, &init);
    CK(musaMemset(e.pages, 0, size_t(n) * kBlockBytes));
    std::atomic<bool> stop{false};
    std::atomic<double> prep{0};
    Result r;
    std::thread ssd([&] {
        unsigned pos = 0, cid = 0;
        auto rang = std::chrono::steady_clock::now();
        while (!stop) {
            const uint32_t tail = e.host->db;
            if (tail == pos % D) {
                std::this_thread::yield();
                continue;
            }
            prep = ms(std::chrono::steady_clock::now() - rang);
            const unsigned w = (tail + D - pos % D) % D ? (tail + D - pos % D) % D : D;
            std::vector<nv::Command> cmd(w);
            get(e.sq + pos % D, cmd.data(), w <= D - pos % D ? w : D - pos % D);
            if (w > D - pos % D)
                get(e.sq, cmd.data() + (D - pos % D), w - (D - pos % D));
            for (unsigned k = 0; k < w; k++)
                if (cmd[k].opcode != (write ? nv::kWrite : nv::kRead) || cmd[k].cid != uint16_t(cid + k) ||
                    cmd[k].prp1 != 0x100000u + k * kBlockBytes)
                    printf("SSD: unexpected SQE at %u\n", pos + k);
            pause(delay_us, stop);
            if (mode == Mode::Stall) {
                while (!stop)
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                return;
            }
            for (unsigned k = 0; k < w; k++) {
                auto* c = e.host->cq[(pos + k) % D];
                const bool bad_k = pos + k == bad;
                const uint32_t head = mode == Mode::BadHead && bad_k ? D : tail;
                const uint16_t status = mode == Mode::NvmeError && bad_k ? uint16_t((2u << 8) | 0x2du) : 0;
                uint16_t id = uint16_t(cid + k);
                if (mode == Mode::DupCid && bad_k)
                    id = uint16_t(cid + k - 1);
                if (mode == Mode::OutsideCid && bad_k)
                    id = uint16_t(cid + k + 4000);
                c[2] = (mode == Mode::Qid && bad_k ? 2u : 1u) << 16 | head;
                __sync_synchronize();
                // dword 3 as this repository decodes it: phase and SCT/SC in bits 31:16, CID in bits 15:0
                c[3] = ((1u ^ ((pos + k) / D & 1u)) | uint32_t(status) << 1) << 16 | id;
            }
            cid += w;
            pos += w;
            if (mode == Mode::Stall)
                return;
            // CQ doorbell: the initiator acknowledges exactly the consumed head.
            while (!stop && e.host->ack != pos % D)
                std::this_thread::sleep_for(std::chrono::microseconds(20));
            if (pos >= n)
                break;
        }
    });
    const auto start = std::chrono::steady_clock::now();
    CK(submit_batches(e.batches, 1, e.stream, write ? Operation::Write : Operation::Read));
    CK(finish_batches(e.batches, 1, e.stream, ReadPolicy::Pipelined));
    CK(musaStreamSynchronize(e.stream));
    r.finish_ms = ms(std::chrono::steady_clock::now() - start);
    stop = true;
    ssd.join();
    get(e.links, &r.link);
    r.status.resize(n);
    get(e.out, r.status.data(), n);
    r.prep_ms = prep;
    if (getenv("MFLASHKV_REPLAY_DEBUG")) {
        printf("debug n=%u db=%u ack=%u sq_tail=%u cq_head=%u phase=%u fault=%u prep=%u finish_ms=%.3f reads=%lu cq0=%08x %08x %08x %08x\n",
               n, e.host->db, e.host->ack, r.link.state.nvme.sq_tail, r.link.state.nvme.cq_head,
               r.link.state.nvme.cq_phase, r.link.state.fault, unsigned(r.link.state.submit.count), r.finish_ms,
               r.link.statistics.cq_reads, e.host->cq[0][0], e.host->cq[0][1], e.host->cq[0][2], e.host->cq[0][3]);
        printf("debug codes=%u,%u,%u,%u,%u cq_addr=%llx dev=%llx sqdb=%llx\n", count(r.status, IoCode::Pending),
               count(r.status, IoCode::Success), count(r.status, IoCode::NvmeError),
               count(r.status, IoCode::TransportError), count(r.status, IoCode::NotCompleted),
               (unsigned long long)r.link.remote.memory.cq.addr, (unsigned long long)&e.dev->cq[0][0],
               (unsigned long long)r.link.remote.memory.sqdb.addr);
    }
    return r;
}
int main() try {
    setbuf(stdout, nullptr);
    Env e;
    CK(musaSetDevice(0));
    CK(det::calibrate_clock(e.ticks_per_us, e.offsets, 5000000000ULL));
    printf("clock ticks_per_us=%u\n", e.ticks_per_us);
    // Non-blocking: the emulated SSD reads the SQ with copies on the default stream.
    CK(musaStreamCreateWithFlags(&e.stream, musaStreamNonBlocking));
    e.links = alloc<DeviceLink>(1);
    e.batches = alloc<IoBatch>(1);
    e.count = alloc<unsigned>(1);
    e.out = alloc<IoStatus>(N);
    e.req = alloc<IoRequest>(N);
    e.pages = alloc<uint8_t>(size_t(N) * kBlockBytes);
    e.data = alloc<uint8_t>(size_t(D) * kBlockBytes);
    e.sq = alloc<nv::Command>(D);
    CK(musaHostAlloc((void**)&e.host, sizeof(Mem), musaHostAllocMapped));
    CK(musaHostGetDevicePointer((void**)&e.dev, e.host, 0));
    CK(musaMemset(e.data, 0x2b, size_t(D) * kBlockBytes));
    const IoBatch batch{e.links, {e.req, e.count, N}, e.out};
    put(e.batches, &batch);
    unsigned failures = 0;
    const auto check = [&](const std::string& name, bool ok) {
        printf("%s %s\n", ok ? "PASS" : "FAIL", name.c_str());
        failures += !ok;
    };
    const uint64_t never = 5000000000ULL;
    { // Baseline: two waves of reads, every page copied from the slot pattern.
        auto r = replay(e, Mode::Complete, 4094, never, false, ~0u, 0);
        std::vector<uint8_t> pages(size_t(4094) * kBlockBytes);
        get(e.pages, pages.data(), pages.size());
        bool all = true;
        for (auto x : pages)
            all &= x == 0x2b;
        check("baseline read n=4094", !r.link.state.fault && count(r.status, IoCode::Success) == 4094 && all &&
                                         r.link.statistics.sq_doorbells == 2 && e.host->ack == 4094 % D);
    }
    { // Timeout: the finish kernel must return near the deadline and fault the link.
        auto r = replay(e, Mode::Stall, 64, 20000000ULL, false, ~0u, 0);
        check("timeout: finish returns, faults, no success",
              r.link.state.fault && !count(r.status, IoCode::Success) &&
              count(r.status, IoCode::TransportError) == 64 && r.finish_ms > 10 && r.finish_ms < 60);
    }
    for (auto [mode, name] : {std::pair{Mode::Qid, "foreign QID"}, {Mode::DupCid, "repeated CID"},
                             {Mode::OutsideCid, "CID outside the wave"}, {Mode::BadHead, "SQ head past the queue"}}) {
        // Malformed CQEs: requests before the bad entry retire, the rest fault.
        auto r = replay(e, mode, 64, never, false, 9, 0);
        unsigned lead = 0;
        while (lead < 64 && r.status[lead].code == IoCode::Success)
            ++lead;
        check(std::string("malformed CQE: ") + name,
              r.link.state.fault && lead == 9 && r.status[9].code == IoCode::TransportError &&
              count(r.status, IoCode::TransportError) == 55);
    }
    { // A failed command is reported as such, not as a transport fault.
        auto r = replay(e, Mode::NvmeError, 64, never, false, 9, 0);
        check("failed command: NvmeError at index 9 only",
              !r.link.state.fault && count(r.status, IoCode::Success) == 63 &&
              r.status[9].code == IoCode::NvmeError && r.status[9].nvme_sc == 0x2d && r.status[9].nvme_sct == 2);
    }
    { // Cross-wave retirement: wave two is rejected before posting; wave one retires.
        auto r = replay(e, Mode::Complete, D - 1 + 6, never, false, ~0u, 0, 6);
        check("cross-wave: rejected second wave keeps wave one",
              !r.link.state.fault && count(r.status, IoCode::Success) == D - 1 &&
              count(r.status, IoCode::NotCompleted) == 6 && r.link.statistics.sq_doorbells == 1 &&
              e.host->ack == (D - 1) % D);
    }
    { // Cross-wave retirement: both waves retire, the second after the first.
        auto r = replay(e, Mode::Complete, D + 5, never, false, ~0u, 0);
        check("cross-wave: two waves retire in order",
              !r.link.state.fault && count(r.status, IoCode::Success) == D + 5 && e.host->ack == (D + 5) % D);
    }
    { // Anchor: the budget of a wave starts at the doorbell, not at the clock read before it.
        // A full write wave needs P (preparation) + F (retirement); P precedes the doorbell.
        const auto dry = replay(e, Mode::Complete, D - 1, never, true, ~0u, 0);
        const double retire = dry.finish_ms - dry.prep_ms;
        const uint64_t timeout = uint64_t((retire + dry.prep_ms * 0.5) * 1e6); // F + P/2
        const auto r = replay(e, Mode::Complete, D - 1, timeout, true, ~0u, 0);
        printf("anchor prep_ms=%.3f retire_ms=%.3f timeout_us=%llu finish_ms=%.3f\n", dry.prep_ms, retire,
               (unsigned long long)(timeout / 1000), r.finish_ms);
        check("anchor: preparation does not consume the wave budget",
              !r.link.state.fault && count(r.status, IoCode::Success) == D - 1);
    }
    printf("%s failures=%u\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
} catch (const std::exception& x) {
    printf("ERROR %s\n", x.what());
    return 2;
}

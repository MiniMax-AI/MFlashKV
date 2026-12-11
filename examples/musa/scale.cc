#include "mflashkv/musa.hpp"
#include "files.hpp"
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <sys/stat.h>
#include <vector>

using namespace mflashkv;
using namespace sample;
namespace io = mflashkv::musa;
namespace {
using Policy = io::ReadPolicy;
constexpr uint32_t capacity = 4096, pages_per_key = 1024, chunk = 2047;
constexpr uint8_t kPoison = 0xab;
struct Input {
    IoRequest requests[capacity];
    IoStatus results[capacity];
    uint32_t count;
    IoBatch batch;
};
// Script line of the RAM target: KIND COUNT FAULT. A suffix `f` selects Fused.
struct Line {
    const char* kind;
    uint32_t count, fault;
};
enum class Layout { Mixed, Write, Single };
// Every line runs through a captured graph. Requests of a peer are numbered
// from a position that continues over all of its lines.
const Line kMixed[] = {{"pre", 37, 0},    {"pref", 37, 0},   {"partial", 150, 0}, {"partialf", 150, 0},
                       {"live", 150, 0},  {"livef", 150, 0}, {"wpre", 90, 0},     {"pre", 2048, 0},
                       {"pref", 2048, 0}, {"pre", 65540, 0}};
// Statistics delta of one line. -1 skips a field; CQ reads and fetched pages
// (Fused may fetch a page again) may be ranges. The 2048-request lines are two
// launches, 2047 then 1. Each launch posts ceil(n/6) page WQEs plus the SQ
// write, an ordering read, the SQ doorbell, the CQ snapshot and the CQ
// doorbell. A transfer that crosses the NVMe ring is posted as two WQEs.
struct Expect {
    int64_t waves, submitted, cq_min, cq_max, data_min, data_max, sq, cq, rdma, failures;
};
const Expect kMixedExpect[] = {
    {1, 37, 1, 1, 37, 37, 1, 1, 12, 0},     {1, 37, 1, 1, 37, 37, 1, 1, 12, 0},
    {1, 150, 2, -1, 150, 150, 1, 1, -1, 0}, {1, 150, 3, -1, -1, -1, 1, 1, -1, 0},
    {1, 150, 1, -1, 150, 150, 1, 1, -1, 0}, {1, 150, 1, -1, -1, -1, 1, 1, -1, 0},
    // The RAM peer serves a write after the SQ doorbell, so the first snapshot
    // can be empty; each further snapshot adds one RDMA READ (45 at one snapshot).
    {1, 90, 1, -1, 0, 0, 1, 1, -1, 0},
    // 764 requests went before, so the tail and the CQ head sit mid-ring: in the
    // first launch both the SQ write and the CQ snapshot split at the ring wrap
    // (342 page WQEs + 2 + 1 + 2 + 1 + 1, then 1 + 5 in the second launch).
    {2, 2048, 2, 2, 2048, 2048, 2, 2, 355, 0}, {2, 2048, 2, 2, 2048, 2048, 2, 2, 355, 0},
    {33, 65540, 33, 33, 65540, 65540, 33, 33, -1, 0}};
static_assert(sizeof(kMixed) / sizeof(kMixed[0]) == sizeof(kMixedExpect) / sizeof(kMixedExpect[0]));
const Line kFaults[] = {{"nvme", 3000, 5},     {"qid", 37, 9},         {"dupcid", 37, 9},
                        {"ackfail", 37, 0},    {"ackfailf", 37, 0},     {"mwackfail", 3000, 0},
                        {"stop", 9, 0}};
struct Oracle {
    std::array<uint8_t, 32 * 4096> bytes{};
    uint8_t at(unsigned page, unsigned j) const {
        return bytes[(page % 32) * 4096 + j] ^ uint8_t(page >> (8 * (j & 1)));
    }
};
struct Link {
    io::IoLink* handle = nullptr;
    io::IoBuffer* keys[3]{};
    uint8_t* pool[3]{};
    Input* input = nullptr;
    musaGraphExec_t graph[2][2]{}; // [ReadPolicy][Operation]
};
struct Session {
    io::IoContext* ctx = nullptr;
    musaStream_t stream = nullptr;
    std::vector<Link*> links;
    bool* close_flag = nullptr;
    ~Session() {
        // Memory is retained on failure so that a live device link is never freed.
        if (ctx && io::close_context(&ctx)) {
            if (close_flag)
                *close_flag = true;
            return;
        }
        for (auto* l : links) {
            for (auto& p : l->graph)
                for (auto* g : p)
                    if (g)
                        musaGraphExecDestroy(g);
            if (l->input)
                musaFree(l->input);
            for (auto* p : l->pool)
                if (p)
                    musaFree(p);
            delete l;
        }
        if (stream)
            musaStreamDestroy(stream);
    }
};
void plan(const std::string& path, const Line* lines, size_t n) {
    std::ostringstream text;
    for (size_t i = 0; i < n; ++i)
        text << lines[i].kind << ' ' << lines[i].count << ' ' << lines[i].fault << '\n';
    const auto s = text.str();
    publish(path, s.data(), s.size());
}
io::LinkState state(const Link& l) {
    io::LinkState s{};
    check(io::query_link_state(l.handle, &s), "query_link_state");
    return s;
}
bool same(const io::LinkStatistics& a, const io::LinkStatistics& b) {
    return a.nvme_submitted == b.nvme_submitted && a.cq_reads == b.cq_reads && a.data_reads == b.data_reads &&
           a.sq_doorbells == b.sq_doorbells && a.cq_doorbells == b.cq_doorbells && a.rdma_ops == b.rdma_ops &&
           a.waves == b.waves && a.failures == b.failures;
}
void expect(const io::LinkState& before, const io::LinkState& after, const Expect& e, const std::string& what) {
    const auto &a = before.statistics, &b = after.statistics;
    auto is = [](uint64_t d, int64_t w) { return w < 0 || int64_t(d) == w; };
    const int64_t cq = int64_t(b.cq_reads - a.cq_reads), data = int64_t(b.data_reads - a.data_reads);
    const bool data_ok = e.data_max >= 0 ? data >= e.data_min && data <= e.data_max : is(data, e.data_min);
    if (!is(b.waves - a.waves, e.waves) || !is(b.nvme_submitted - a.nvme_submitted, e.submitted) || !data_ok ||
        !is(b.sq_doorbells - a.sq_doorbells, e.sq) || !is(b.cq_doorbells - a.cq_doorbells, e.cq) ||
        !is(b.rdma_ops - a.rdma_ops, e.rdma) || !is(b.failures - a.failures, e.failures) ||
        (e.cq_min >= 0 && cq < e.cq_min) ||
        (e.cq_max >= 0 && cq > e.cq_max))
        throw std::runtime_error(what + ": statistics waves=" + std::to_string(b.waves - a.waves) + " submitted=" +
                                std::to_string(b.nvme_submitted - a.nvme_submitted) + " cq_reads=" +
                                std::to_string(b.cq_reads - a.cq_reads) + " data=" +
                                std::to_string(b.data_reads - a.data_reads) + " sq=" +
                                std::to_string(b.sq_doorbells - a.sq_doorbells) + " cq=" +
                                std::to_string(b.cq_doorbells - a.cq_doorbells) + " rdma=" +
                                std::to_string(b.rdma_ops - a.rdma_ops) + " failures=" +
                                std::to_string(b.failures - a.failures));
}
// Destination of request k. Pages of one launch never repeat within a registration.
std::pair<unsigned, unsigned> where(Layout layout, uint32_t k) {
    if (layout == Layout::Single) // two registrations of 1024 pages cover one wave
        return {k / pages_per_key, k % pages_per_key};
    if (layout == Layout::Write)
        return k < 30 ? std::pair<unsigned, unsigned>(k % 2, k) : std::pair<unsigned, unsigned>(2, k - 30);
    return k % 5 < 2   ? std::pair<unsigned, unsigned>(0, k / 5 * 2 + k % 5)
           : k % 5 < 4 ? std::pair<unsigned, unsigned>(1, k / 5 * 2 + k % 5 - 2)
                       : std::pair<unsigned, unsigned>(2, k / 5);
}
void capture(Session& s, const IoBatch* batches, uint32_t n, Policy policy, Operation op, musaGraphExec_t& exec) {
    musaGraph_t g = nullptr;
    check(musaStreamBeginCapture(s.stream, musaStreamCaptureModeThreadLocal), "begin capture");
    int rc = io::submit_batches(batches, n, s.stream, op);
    int rc2 = rc ? rc : io::finish_batches(batches, n, s.stream, policy);
    const auto end = musaStreamEndCapture(s.stream, &g);
    check(rc, "submit capture");
    check(rc2, "finish capture");
    check(end, "end capture");
    check(musaGraphInstantiate(&exec, g, 0), "instantiate");
    check(musaGraphDestroy(g), "destroy graph");
}
void start(Session& s, const char* hca, int gid) {
    io::ContextOptions o{};
    o.hca = hca;
    o.gid_index = gid;
    check(io::create_context(o, &s.ctx), "create_context");
    check(musaStreamCreateWithFlags(&s.stream, musaStreamNonBlocking), "create stream");
}
IoBatch batch_of(const Link& l) {
    return {io::device_handle(l.handle), {l.input->requests, &l.input->count, capacity}, l.input->results};
}
Link& open(Session& s, const std::string& dir, uint32_t ssd_id, uint32_t max_polls = 10000000) {
    auto* l = new Link{};
    s.links.push_back(l);
    io::LinkOptions lo{};
    lo.first_block = 4096;
    lo.block_count = 4096;
    lo.ssd_id = ssd_id;
    lo.max_polls = max_polls;
    await(dir + "/target.bin");
    read_file(dir + "/target.bin", &lo.endpoint, sizeof(lo.endpoint));
    mflashkv_endpoint peer{};
    check(io::prepare_link(s.ctx, lo, &l->handle, &peer), "prepare_link");
    const auto st = state(*l);
    if (st.lifecycle != io::LinkLifecycle::Prepared || st.depth != lo.endpoint.depth || st.ssd_id != ssd_id ||
        !st.path_mtu || st.fault || !same(st.statistics, io::LinkStatistics{}))
        throw std::runtime_error("wrong state after prepare_link");
    publish(dir + "/peer.bin", &peer, sizeof(peer));
    await(dir + "/connected");
    check(io::activate_link(l->handle), "activate_link");
    if (state(*l).lifecycle != io::LinkLifecycle::Ready)
        throw std::runtime_error("wrong state after activate_link");
    for (int r = 0; r < 3; ++r) {
        check(musaMalloc(reinterpret_cast<void**>(&l->pool[r]), size_t(pages_per_key) * kBlockBytes),
              "allocate pages");
        check(io::register_buffer(s.ctx, l->pool[r], size_t(pages_per_key) * kBlockBytes, &l->keys[r]),
              "register_buffer");
        io::BufferView view{};
        check(io::local_view(l->keys[r], &view), "local_view");
        if (view.address != l->pool[r] || view.bytes != size_t(pages_per_key) * kBlockBytes ||
            view.lkey != io::local_key(l->keys[r]))
            throw std::runtime_error("wrong buffer view");
    }
    check(musaMalloc(reinterpret_cast<void**>(&l->input), sizeof(Input)), "allocate descriptors");
    Input in{};
    in.batch = batch_of(*l);
    check(musaMemcpy(l->input, &in, sizeof(in), musaMemcpyHostToDevice), "copy descriptors");
    for (unsigned p = 0; p < 2; ++p)
        for (unsigned o = 0; o < 2; ++o)
            capture(s, &l->input->batch, 1, Policy(p), Operation(o), l->graph[p][o]);
    return *l;
}
// Copy n requests of one line, starting at request `offset` of the line, and
// poison every page for a graph replay.
void prepare(Session& s, Link& l, const Line& line, unsigned offset, uint32_t n, Layout layout) {
    Input in{};
    in.count = n;
    in.batch = batch_of(l);
    for (uint32_t k = 0; k < n; ++k) {
        const auto [r, page] = where(layout, k);
        // Block ids stay inside the link's range of 4096 blocks, whatever the line's length.
        in.requests[k] = {(line.count - 1 - offset - k) % 4096, l.pool[r] + size_t(page) * kBlockBytes,
                          io::local_key(l.keys[r])};
    }
    check(musaMemcpyAsync(l.input, &in, sizeof(in), musaMemcpyHostToDevice, s.stream), "copy inputs");
    for (auto* p : l.pool)
        check(musaMemsetAsync(p, kPoison, size_t(pages_per_key) * kBlockBytes, s.stream), "poison");
}
Input results(const Link& l) {
    Input in{};
    check(musaMemcpy(&in, l.input, sizeof(in), musaMemcpyDeviceToHost), "copy results");
    return in;
}
// n requests of a line whose first request is page `position`, through this
// link's own captured graph. Pages of a write carry uint8_t(p*131+j), which the
// target checks.
Input launch(Session& s, Link& l, const Line& line, unsigned offset, uint32_t n, Layout layout, Policy policy,
             unsigned position = 0) {
    prepare(s, l, line, offset, n, layout);
    if (layout == Layout::Write) {
        // Poison is queued on the capture stream. Finish it before the fills,
        // which complete before the graph launch below.
        check(musaStreamSynchronize(s.stream), "poison");
        for (uint32_t k = 0; k < n; ++k) {
            const auto [r, page] = where(layout, k);
            std::array<uint8_t, kBlockBytes> bytes{};
            for (unsigned j = 0; j < kBlockBytes; ++j)
                bytes[j] = uint8_t((position + k) * 131 + j);
            check(musaMemcpy(l.pool[r] + size_t(page) * kBlockBytes, bytes.data(), kBlockBytes, musaMemcpyHostToDevice),
                  "fill page");
        }
    }
    check(musaGraphLaunch(l.graph[unsigned(policy)][unsigned(line.kind[0] == 'w')], s.stream), "launch");
    check(musaStreamSynchronize(s.stream), "synchronize");
    return results(l);
}
// With an oracle the page must hold page `p`; otherwise it must be untouched poison.
bool page_matches(const Link& l, Layout layout, uint32_t k, const Oracle* oracle, unsigned p) {
    const auto [r, page] = where(layout, k);
    std::array<uint8_t, kBlockBytes> got{};
    check(musaMemcpy(got.data(), l.pool[r] + size_t(page) * kBlockBytes, kBlockBytes, musaMemcpyDeviceToHost),
          "copy page");
    for (unsigned j = 0; j < kBlockBytes; ++j)
        if (got[j] != (oracle ? oracle->at(p, j) : kPoison)) {
            uint64_t g = 0, w = 0;
            for (unsigned t = 0; t < 8; ++t)
                g |= uint64_t(got[t]) << (8 * t), w |= uint64_t(oracle ? oracle->at(p, t) : kPoison) << (8 * t);
            throw std::runtime_error("page mismatch: request " + std::to_string(k) + " page " + std::to_string(page) +
                                     " of key " + std::to_string(r) + " first byte " + std::to_string(j) + " got " +
                                     std::to_string(g) + " want " + std::to_string(w));
        }
    return true;
}
Policy policy_of(const Line& line) {
    return line.kind[std::strlen(line.kind) - 1] == 'f' ? Policy::Fused : Policy::Pipelined;
}
void expect_codes(const Input& in, uint32_t n, IoCode code) {
    for (uint32_t k = 0; k < n; ++k)
        if (in.results[k].code != code)
            throw std::runtime_error("request " + std::to_string(k) + " has IoCode=" +
                                    std::to_string(unsigned(in.results[k].code)) + ", expected " +
                                    std::to_string(unsigned(code)));
}
void expect_read(const Link& l, const Input& in, uint32_t n, Layout layout, const Oracle& oracle, unsigned position) {
    expect_codes(in, n, IoCode::Success);
    for (uint32_t k = 0; k < n; ++k)
        if (!page_matches(l, layout, k, &oracle, position + k))
            throw std::runtime_error("wrong payload at request " + std::to_string(k));
}
void mixed(Session& s, const std::string& dir, const Oracle& oracle) {
    plan(dir + "/plan", kMixed, sizeof(kMixed) / sizeof(kMixed[0]));
    Link& l = open(s, dir, 7);
    unsigned position = 0;
    for (size_t i = 0; i < sizeof(kMixed) / sizeof(kMixed[0]); ++i) {
        const Line& line = kMixed[i];
        const bool write = line.kind[0] == 'w';
        const Layout layout = write ? Layout::Write : line.count > capacity ? Layout::Single : Layout::Mixed;
        const auto before = state(l);
        for (uint32_t done = 0; done < line.count;) {
            const uint32_t n = line.count - done < chunk ? line.count - done : chunk;
            const Input in = launch(s, l, line, done, n, layout, policy_of(line), position);
            // A chunked line reuses its pages, so only its last chunk keeps its bytes.
            if (!write && done + n == line.count)
                expect_read(l, in, n, layout, oracle, position);
            else
                expect_codes(in, n, IoCode::Success);
            done += n;
            position += n;
        }
        expect(before, state(l), kMixedExpect[i], line.kind);
        std::printf("scale: %s %u ok\n", line.kind, line.count);
        std::fflush(stdout);
    }
    check(io::check_link(l.handle), "link");
}
void depths(Session& s, const std::string& dir, const Oracle& oracle) {
    if (mkdir((dir + "/b").c_str(), 0700) && errno != EEXIST) // the runner starts the second peer first
        throw std::runtime_error("cannot create second peer directory");
    const Line lines[] = {{"pre", 700, 0}, {"pref", 700, 0}};
    plan(dir + "/plan", lines, 2);
    plan(dir + "/b/plan", lines, 2);
    Link& a = open(s, dir, 1);
    Link& b = open(s, dir + "/b", 2);
    if (state(a).depth != 256 || state(b).depth != 512)
        throw std::runtime_error("wrong negotiated depths");
    // One submission and one finish launch drive both links.
    const IoBatch host[] = {batch_of(a), batch_of(b)};
    IoBatch* device = nullptr;
    check(musaMalloc(reinterpret_cast<void**>(&device), sizeof(host)), "allocate batches");
    check(musaMemcpy(device, host, sizeof(host), musaMemcpyHostToDevice), "copy batches");
    musaGraphExec_t exec[2]{};
    for (auto p : {Policy::Pipelined, Policy::Fused})
        capture(s, device, 2, p, Operation::Read, exec[unsigned(p)]);
    // The target publishes the next wave after the previous one's CQ-head
    // acknowledgement, so every wave but the last may need a second snapshot.
    // Fused fetches at most 64 candidate pages again per snapshot.
    // ReadPolicy numbers Fused first.
    const Expect expect_a[] = {{3, 700, 3, 8, 700, 1212, 3, 3, -1, 0}, {3, 700, 3, 8, 700, 700, 3, 3, -1, 0}},
                 expect_b[] = {{2, 700, 2, 6, 700, 1084, 2, 2, -1, 0}, {2, 700, 2, 6, 700, 700, 2, 2, -1, 0}};
    for (auto p : {Policy::Pipelined, Policy::Fused}) {
        // The second line continues the peer's request numbering.
        const unsigned position = p == Policy::Fused ? 700 : 0;
        const Line line{p == Policy::Fused ? "pref" : "pre", 700, 0};
        prepare(s, a, line, 0, 700, Layout::Single);
        prepare(s, b, line, 0, 700, Layout::Single);
        const auto before_a = state(a), before_b = state(b);
        check(musaGraphLaunch(exec[unsigned(p)], s.stream), "launch");
        check(musaStreamSynchronize(s.stream), "synchronize");
        expect_read(a, results(a), 700, Layout::Single, oracle, position);
        expect_read(b, results(b), 700, Layout::Single, oracle, position);
        expect(before_a, state(a), expect_a[unsigned(p)], "depth 256 link");
        expect(before_b, state(b), expect_b[unsigned(p)], "depth 512 link");
    }
    check(musaFree(device), "free batches");
}
// Slot 5 fails. With Fused its page was fetched before the completion was parsed.
void expect_nvme(const Link& l, const Input& in, uint32_t n, Policy policy, const Oracle& oracle, unsigned position) {
    for (uint32_t k = 0; k < n; ++k) {
        const IoStatus& st = in.results[k];
        const IoCode want = k == 5 ? IoCode::NvmeError : IoCode::Success;
        if (st.code != want)
            throw std::runtime_error("request " + std::to_string(k) + " has IoCode=" + std::to_string(unsigned(st.code)) +
                                     ", expected " + std::to_string(unsigned(want)));
        if (k == 5) {
            if (st.nvme_sct != 2 || st.nvme_sc != 0x2d)
                throw std::runtime_error("slot 5 lost the NVMe status");
            if (!page_matches(l, Layout::Mixed, k, policy == Policy::Fused ? &oracle : nullptr, position + k))
                throw std::runtime_error("unexpected content in the failed request's page");
        } else if (want == IoCode::Success && !page_matches(l, Layout::Mixed, k, &oracle, position + k))
            throw std::runtime_error("wrong payload at request " + std::to_string(k));
    }
}
void fault(Session& s, const std::string& stage, const std::string& dir, const Oracle& oracle) {
    const Line* fault_line = nullptr;
    for (const auto& f : kFaults)
        if (stage == f.kind)
            fault_line = &f;
    if (!fault_line)
        throw std::runtime_error("unknown stage " + stage);
    const Line& line = *fault_line;
    // An NVMe error leaves the link usable; every other fault requires recovery.
    const bool nvme = stage == "nvme", multi = stage == "mwackfail";
    // The second launch of the nvme stage continues the same line.
    plan(dir + "/plan", &line, 1);
    Link& l = open(s, dir, 1, stage == "stop" ? 20000 : 10000000);
    const auto before = state(l);
    // A two-wave line needs a layout that stays inside the registrations.
    const Layout layout = multi ? Layout::Single : Layout::Mixed;
    const Policy policy = policy_of(line);
    const Input in = launch(s, l, line, 0, line.count, layout, policy);
    const auto after = state(l);
    const bool ack_failure = stage == "ackfail" || stage == "ackfailf" || multi;
    const uint32_t last_wave = multi ? 2047 : 0;
    if (nvme)
        expect_nvme(l, in, 2047, Policy::Pipelined, oracle, 0);
    else {
        for (uint32_t k = 0; k < line.count; ++k) {
            // The final wave's CQEs arrive in descending CID order. Fused
            // confirms the first CQE's page with the snapshot; Pipelined's
            // last CQE requires a page read covered only by the failed ACK.
            const bool must_succeed = k < last_wave || (policy == Policy::Fused && k == line.count - 1);
            const bool must_fail = !ack_failure || (policy == Policy::Pipelined && k == last_wave);
            const IoCode code = in.results[k].code;
            if ((!must_fail && code == IoCode::Success) || (!must_succeed && code == IoCode::TransportError)) {
                if (code == IoCode::Success)
                    page_matches(l, layout, k, &oracle, k);
            } else {
                throw std::runtime_error("request " + std::to_string(k) + " has IoCode=" +
                                         std::to_string(unsigned(code)) + " after fault " + stage);
            }
        }
    }
    if (nvme) {
        if (after.lifecycle != io::LinkLifecycle::Ready)
            throw std::runtime_error("an NVMe error must not stop the link");
        expect(before, after, {1, 2047, 1, 1, 2046, 2046, 1, 1, -1, 0}, stage);
        const auto mid = state(l);
        expect_nvme(l, launch(s, l, line, 2047, line.count - 2047, Layout::Mixed, Policy::Fused),
                   line.count - 2047, Policy::Fused, oracle, 2047);
        expect(mid, state(l), {1, 953, 1, -1, 953, 1017, 1, 1, -1, 0}, "nvme fused");
        return;
    }
    if (after.lifecycle != io::LinkLifecycle::RecoveryRequired || io::check_link(l.handle) != -EIO)
        throw std::runtime_error("a fault must require recovery");
    expect(before, after,
            {multi ? 2 : 1, line.count, -1, -1, stage == "stop" ? 0 : multi ? 3000 : -1, multi ? 3000 : -1,
             multi ? 2 : -1, multi ? 2 : -1, -1, 1},
            stage);
    // A batch submitted after the fault is refused without traffic.
    expect_codes(launch(s, l, line, 0, line.count, layout, Policy::Fused), line.count, IoCode::TransportError);
    if (!same(after.statistics, state(l).statistics))
        throw std::runtime_error("a refused batch used the link");
}
int rejects(const char* hca, int gid) {
    io::IoContext* ctx = nullptr;
    io::IoLink* link = nullptr;
    int rc = 1;
    try {
        io::ContextOptions o{};
        o.hca = hca;
        o.gid_index = gid;
        for (int v = 0; v < 2; ++v) {
            auto bad = o;
            if (v)
                bad.traffic_class = 256;
            else
                bad.path_mtu = 3000;
            io::IoContext* leaked = nullptr;
            if (io::create_context(bad, &leaked) != -EINVAL || leaked)
                throw std::runtime_error("create_context accepted an invalid option");
        }
        check(io::create_context(o, &ctx), "create_context");
        io::LinkOptions lo{};
        auto& e = lo.endpoint;
        e.abi = MFLASHKV_ABI;
        e.qpn = e.qid = e.nsid = 1;
        e.depth = e.buffer_slots = 512;
        e.lba_bytes = 4096;
        e.ns_blocks = 1 << 20;
        e.path_mtu = 1024;
        e.buffer_kind = MFLASHKV_BUFFER_DRAM;
        e.sq = {0x100000, 1, 512 * 64};
        e.cq = {0x200000, 1, 512 * 16};
        e.data = {0x300000, 1, 512 * 4096};
        e.sqdb = {0x400000, 1, 4};
        e.cqdb = {0x500000, 1, 4};
        for (unsigned i = 0; i < 512; ++i)
            e.data_dma[i] = 0x1000000 + 4096 * i;
        mflashkv_endpoint peer{};
        auto rejected = [&](int want) {
            lo.endpoint = e;
            const int got = io::prepare_link(ctx, lo, &link, &peer);
            if (got != want || link)
                throw std::runtime_error("prepare_link returned " + std::to_string(got) + ", expected " +
                                         std::to_string(want));
        };
        lo.endpoint = e;
        // Deadlines, HBM targets and unsupported depths are refused before any queue pair exists.
        rejected(-EINVAL);
        lo.deadline_us = 1;
        rejected(-ENOTSUP);
        lo.deadline_us = 0;
        e.gid[0] = 0xff; // the all-zero GID of the template is refused like an invalid region
        e.gid[15] = 1;
        e.buffer_kind = MFLASHKV_BUFFER_HBM;
        rejected(-ENOTSUP);
        e.buffer_kind = MFLASHKV_BUFFER_DRAM;
        // Only 256, 512, 1024 and 2048, within the build-time maximum, are supported.
        e.depth = e.buffer_slots = 2 * io::kQueueDepth;
        rejected(-ENOTSUP);
        e.depth = e.buffer_slots = 300;
        rejected(-ENOTSUP);
        e.depth = e.buffer_slots = 512;
        e.data_dma[511] = 0;
        rejected(-EINVAL);
        e.data_dma[511] = 0x1000000 + 4096 * 511;
        lo.max_polls = 0;
        rejected(-EINVAL);
        lo.max_polls = 10000000;
        lo.block_count = (1 << 20) + 1; // one block beyond the namespace
        rejected(-EINVAL);
        lo.block_count = 4096;
        lo.ssd_id = 9;
        lo.endpoint = e;
        lo.ssd_id = 9;
        check(io::prepare_link(ctx, lo, &link, &peer), "prepare_link");
        auto st = io::LinkState{};
        check(io::query_link_state(link, &st), "query_link_state");
        if (st.lifecycle != io::LinkLifecycle::Prepared || st.depth != 512 || st.ssd_id != 9 || !st.path_mtu)
            throw std::runtime_error("wrong state of a prepared link");
        io::IoLink* again = nullptr;
        if (io::prepare_link(ctx, lo, &again, &peer) != -EBUSY || again)
            throw std::runtime_error("a second link to one endpoint was accepted");
        check(io::activate_link(link), "activate_link");
        if (io::activate_link(link) != -EINVAL)
            throw std::runtime_error("a link was activated twice");
        // A request outside the link's block range is not submitted.
        IoRequest* request = nullptr;
        IoStatus* status = nullptr;
        uint32_t* count = nullptr;
        check(musaMalloc(reinterpret_cast<void**>(&request), sizeof(*request)), "allocate request");
        check(musaMalloc(reinterpret_cast<void**>(&status), sizeof(*status)), "allocate status");
        check(musaMalloc(reinterpret_cast<void**>(&count), sizeof(*count)), "allocate count");
        const IoRequest host{4096, nullptr, 0};
        const uint32_t one = 1;
        const IoStatus pending{IoCode::Pending};
        check(musaMemcpy(request, &host, sizeof(host), musaMemcpyHostToDevice), "copy request");
        check(musaMemcpy(count, &one, sizeof(one), musaMemcpyHostToDevice), "copy count");
        check(musaMemcpy(status, &pending, sizeof(pending), musaMemcpyHostToDevice), "copy status");
        const IoBatch batch{io::device_handle(link), {request, count, 1}, status};
        if (io::finish_batches(&batch, 1, nullptr, Policy(9)) != -EINVAL ||
            io::submit_batches(&batch, 1, nullptr, Operation(9)) != -EINVAL ||
            io::submit_batches(&batch, 1, nullptr, Operation::Read) != -EINVAL)
            throw std::runtime_error("an invalid policy, operation or host-side batch array was accepted");
        IoBatch* dev = nullptr;
        check(musaMalloc(reinterpret_cast<void**>(&dev), sizeof(batch)), "allocate batch");
        check(musaMemcpy(dev, &batch, sizeof(batch), musaMemcpyHostToDevice), "copy batch");
        check(io::submit_batches(dev, 1, nullptr, Operation::Read), "submit");
        check(io::finish_batches(dev, 1, nullptr), "finish");
        check(musaDeviceSynchronize(), "synchronize");
        IoStatus got{};
        check(musaMemcpy(&got, status, sizeof(got), musaMemcpyDeviceToHost), "copy status");
        if (got.code != IoCode::NotCompleted)
            throw std::runtime_error("an out-of-range request was submitted");
        check(io::check_link(link), "link");
        check(io::query_link_state(link, &st), "query_link_state");
        if (!same(st.statistics, io::LinkStatistics{}))
            throw std::runtime_error("a refused request changed the statistics");
        rc = 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
    }
    if (io::close_context(&ctx)) {
        std::fputs("mflashkv: close_context failed; retaining memory until exit\n", stderr);
        return 1;
    }
    return rc;
}
} // namespace
// Usage: scale STAGE RUN_DIR LOCAL_HCA GID_INDEX ORACLE_32x4096B
// Stages: mixed, depths, nvme, qid, dupcid, ackfail, ackfailf, mwackfail, stop, rejects.
// Every stage except rejects needs ram_target --script peers; see tests/musa_ram_e2e.sh.
int main(int argc, char** argv) {
    if (argc != 6) {
        std::fprintf(stderr, "Usage: scale STAGE RUN_DIR LOCAL_HCA GID_INDEX ORACLE_32x4096B\n");
        return 2;
    }
    const std::string stage = argv[1], dir = argv[2];
    int rc = 1;
    bool close_failed = false;
    try {
        if (stage == "rejects")
            rc = rejects(argv[3], int(number(argv[4]))) ? 1 : 0;
        else {
            const auto gid = number(argv[4]);
            if (gid > 255)
                throw std::runtime_error("bad GID index");
            Oracle oracle{};
            read_file(argv[5], oracle.bytes.data(), oracle.bytes.size());
            Session s;
            s.close_flag = &close_failed;
            start(s, argv[3], int(gid));
            if (stage == "mixed")
                mixed(s, dir, oracle);
            else if (stage == "depths")
                depths(s, dir, oracle);
            else
                fault(s, stage, dir, oracle);
            rc = 0;
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        rc = 1;
    }
    if (close_failed) {
        std::fputs("mflashkv: close_context failed; retaining memory until exit\n", stderr);
        _exit(1);
    }
    if (!rc)
        std::printf("scale %s: verified\n", stage.c_str());
    return rc;
}

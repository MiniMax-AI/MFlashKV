// Per-request read latency of a local mflashkv::hip link, for comparison with fio.
// The sliding and wave engines only read. Engines over one link:
//   sliding  one kernel keeps QD commands outstanding, as fio does, and stamps each request
//            on the GPU clock; one NVMe READ per request of 4 to 128 KiB
//   wave     the library's submit_batches/finish_batches with QD 4 KiB blocks per batch
//   write    DESTRUCTIVE: writes READS distinct random 4 KiB blocks of the span through the
//            library in batches of QD, reads them back and compares. REFERENCE is then an
//            output: offset and data of every block written, for a later check through the kernel
// The target owns the SSD, so data is checked against REFERENCE, a file holding the bytes of
// the span (SPAN_MIB from OFFSET_MIB) read through the kernel before the target was loaded.
// IOLOG receives the offsets as an fio iolog for NAMESPACE, so fio can replay them later:
//   fio --name=x --filename=NAMESPACE --readonly --direct=1 --ioengine=io_uring \
//       --iodepth=QD --read_iolog=IOLOG
#include "common.hpp"
#include "../../src/hip/local.hpp"
#include <algorithm>
#include <chrono>
#include <random>
#include <unordered_set>
#include <vector>

using namespace mflashkv;
namespace io = mflashkv::hip;
using example::check;

namespace {
enum : uint32_t {
    kSystemCopy = 1,  // copy staging slots with system-scope loads instead of plain loads
    kSerialBuild = 2, // the leader builds every command instead of the lanes together
    kNoCopy = 4,      // leave the data in the staging slots (no verification)
    kWideBlock = 8,   // 512 lanes in the block instead of 32: 16 pages are copied at once
    kSerialCopy = 16, // one load at a time per lane for the slot copy, instead of the library's copy_page
    kSerialScan = 32, // the leader reads every CQE itself instead of the lanes taking a snapshot
};
inline constexpr uint32_t kMaxQd = 64, kListsPerPage = 16, kListBytes = kBlockBytes / kListsPerPage;

struct Params {
    uint32_t qd, pages, total, flags;
    uint8_t* out; // qd * pages pages of GPU memory, one I/O per slot
    uint64_t timeout_ticks;
};
struct Stats {
    uint64_t loops, empty_polls, sq_doorbells, cq_doorbells, t_total;
    uint32_t errors, timed_out, max_burst, done;
    uint32_t last_request[kMaxQd]; // the request whose data each slot holds at the end
};

template <class T> T* device_array(size_t count) {
    T* p = nullptr;
    check(hipMalloc(&p, count * sizeof(T)));
    return p;
}

__device__ inline void copy_slot(const io::detail::Lanes& L, uint8_t* dst, const uint8_t* src, bool system,
                                 bool serial) {
    if (serial) {
        for (uint32_t i = L.rank; i < kBlockBytes / sizeof(uint64_t); i += L.size)
            reinterpret_cast<uint64_t*>(dst)[i] = reinterpret_cast<const uint64_t*>(src)[i];
        return;
    }
    if (!system) {
        io::detail::copy_page(L, dst, src);
        return;
    }
    for (uint32_t i = L.rank; i < kBlockBytes / sizeof(uint64_t); i += L.size)
        reinterpret_cast<uint64_t*>(dst)[i] = __hip_atomic_load(reinterpret_cast<const uint64_t*>(src) + i,
                                                                 __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// Slot s owns staging pages [s * pages, (s + 1) * pages) and, above 8 KiB, a PRP list in the
// pages after the data. The leader owns the queue; the lanes copy data and build commands.
__global__ void sliding(io::DeviceLink* q, Params p, const uint64_t* blocks, uint64_t* t_submit, uint64_t* t_cqe,
                        uint64_t* t_done, Stats* out) {
    using namespace io::detail;
    __shared__ Scratch scratch;
    __shared__ uint32_t s_request_of[kMaxQd], s_free[kMaxQd], s_done_slot[kMaxQd];
    __shared__ uint32_t s_done_count, s_free_count, s_posted, s_issued, s_tail, s_stop, s_head;
    __shared__ uint64_t s_snapshot[kMaxQd];
    const Lanes L = group(&scratch);
    const auto& nv = q->remote.nvme;
    const auto& mem = q->remote.memory;
    auto* sq = reinterpret_cast<nvme::Command*>(mem.sq.addr);
    const auto* cq = reinterpret_cast<const nvme::Completion*>(mem.cq.addr);
    const uint32_t depth = nv.depth, lbas = kBlockBytes / nv.lba_bytes, list0 = p.qd * p.pages;
    if (p.pages > 2)
        for (uint32_t s = L.rank; s < p.qd; s += L.size) {
            auto* list = reinterpret_cast<uint64_t*>(slot_address(q, list0 + s / kListsPerPage) +
                                                     (s % kListsPerPage) * kListBytes);
            for (uint32_t k = 1; k < p.pages; ++k)
                list[k - 1] = mem.data_dma[s * p.pages + k];
        }
    __threadfence_system();
    Stats st{};
    uint32_t sq_tail = q->state.nvme.sq_tail, cq_head = q->state.nvme.cq_head, phase = q->state.nvme.cq_phase;
    uint32_t issued = 0, done = 0;
    if (!L.rank) {
        s_free_count = p.qd;
        s_stop = 0;
        for (uint32_t s = 0; s < p.qd; ++s)
            s_free[s] = p.qd - 1 - s;
    }
    sync();
    const uint64_t start = wall_clock64();
    for (;;) {
        // The lanes read the next QD entries together; the leader then walks the snapshot.
        const bool snapshot = !(p.flags & kSerialScan);
        if (snapshot) {
            if (!L.rank)
                s_head = cq_head;
            sync();
            const uint32_t head = s_head;
            for (uint32_t pos = L.rank; pos < p.qd; pos += L.size)
                s_snapshot[pos] = cqe_word(cq + (head + pos) % depth);
            sync();
        }
        if (!L.rank) {
            uint32_t n = 0, seen = 0;
            while (n < p.qd && seen < p.qd) {
                const uint64_t entry = snapshot ? s_snapshot[seen] : cqe_word(cq + cq_head);
                ++seen;
                const uint32_t status = uint32_t(entry >> 48);
                if ((status & 1u) != phase)
                    break;
                const uint32_t slot = uint16_t(entry >> 32);
                if (slot >= p.qd || (status >> 1) || uint16_t(entry >> 16) != nv.qid)
                    ++st.errors;
                else {
                    t_cqe[s_request_of[slot]] = wall_clock64();
                    s_done_slot[n++] = slot;
                }
                ++done;
                if (++cq_head == depth) {
                    cq_head = 0;
                    phase ^= 1u;
                }
            }
            s_done_count = n;
            if (n) {
                nvme_doorbell(mem.cqdb.addr, cq_head);
                ++st.cq_doorbells;
            } else
                ++st.empty_polls;
            if (n > st.max_burst)
                st.max_burst = n;
        }
        sync();
        const uint32_t done_count = s_done_count;
        if (!(p.flags & kNoCopy)) {
            // Each group of kLanes lanes copies one page at a time.
            const uint32_t groups = L.size / kLanes;
            const Lanes sub{L.rank % kLanes, kLanes, L.shared};
            for (uint32_t n = L.rank / kLanes; n < done_count * p.pages; n += groups) {
                const uint32_t page = s_done_slot[n / p.pages] * p.pages + n % p.pages;
                copy_slot(sub, p.out + size_t(page) * kBlockBytes, slot_address(q, page), p.flags & kSystemCopy,
                          p.flags & kSerialCopy);
            }
        }
        sync();
        if (!L.rank) {
            const uint64_t now = wall_clock64();
            for (uint32_t j = 0; j < done_count; ++j) {
                t_done[s_request_of[s_done_slot[j]]] = now;
                s_free[s_free_count++] = s_done_slot[j];
            }
            s_posted = umin(s_free_count, p.total - issued);
            s_issued = issued;
            s_tail = sq_tail;
        }
        sync();
        const uint32_t posted = s_posted;
        if (posted) {
            const uint32_t free_count = s_free_count, first = s_issued, tail = s_tail;
            const bool serial = p.flags & kSerialBuild;
            for (uint32_t i = serial ? 0 : L.rank; i < posted && (!serial || !L.rank); i += serial ? 1 : L.size) {
                const uint32_t slot = s_free[free_count - 1 - i];
                nvme::Command cmd{};
                cmd.opcode = nvme::kRead;
                cmd.cid = uint16_t(slot);
                cmd.nsid = nv.nsid;
                cmd.prp1 = mem.data_dma[slot * p.pages];
                cmd.prp2 = p.pages == 1   ? 0
                           : p.pages == 2 ? mem.data_dma[slot * p.pages + 1]
                                          : mem.data_dma[list0 + slot / kListsPerPage] +
                                                (slot % kListsPerPage) * kListBytes;
                cmd.slba = (nv.first_block + blocks[first + i]) * lbas;
                cmd.nlb = uint16_t(p.pages * lbas - 1);
                s_request_of[slot] = first + i;
                sq[(tail + i) % depth] = cmd;
                t_submit[first + i] = wall_clock64();
            }
            sync();
            if (!L.rank) {
                s_free_count = free_count - posted;
                issued += posted;
                sq_tail = (tail + posted) % depth;
                nvme_doorbell(mem.sqdb.addr, sq_tail);
                ++st.sq_doorbells;
            }
        }
        if (!L.rank) {
            ++st.loops;
            if (done >= p.total)
                s_stop = 1;
            else if ((st.loops & 1023) == 0 && wall_clock64() - start > p.timeout_ticks) {
                st.timed_out = 1;
                s_stop = 1;
            }
        }
        sync();
        if (s_stop)
            break;
    }
    if (!L.rank) {
        st.t_total = wall_clock64() - start;
        st.done = done;
        for (uint32_t s = 0; s < p.qd; ++s)
            st.last_request[s] = s_request_of[s];
        q->state.nvme.sq_tail = sq_tail;
        q->state.nvme.cq_head = cq_head;
        q->state.nvme.cq_phase = phase;
        *out = st;
    }
}

double at(const std::vector<double>& sorted, double q) {
    return sorted[size_t(q * (sorted.size() - 1))];
}
void report(const char* what, std::vector<double> v) {
    double sum = 0;
    for (double x : v)
        sum += x;
    std::sort(v.begin(), v.end());
    std::printf(" %s_p50=%.1f %s_p90=%.1f %s_p99=%.1f %s_max=%.1f %s_mean=%.1f", what, at(v, 0.5), what, at(v, 0.9),
                what, at(v, 0.99), what, v.back(), what, sum / v.size());
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 11) {
        std::fprintf(stderr,
                     "Usage: local_latency GPU INDEX QID sliding|wave|write IO_KIB QD READS OFFSET_MIB SPAN_MIB REFERENCE "
                     "[FLAGS=0] [SEED=42] [IOLOG NAMESPACE]\n"
                     "FLAGS: 1 system-scope loads for the slot copy, 2 leader builds every command, 4 no slot copy.\n");
        return 2;
    }
    io::IoLink link;
    int exit_code = 0;
    try {
        const std::string mode = argv[4];
        const uint32_t io_kib = std::stoul(argv[5]), qd = std::stoul(argv[6]), reads = std::stoul(argv[7]);
        const uint64_t offset_mib = std::stoull(argv[8]), span_mib = std::stoull(argv[9]);
        const uint32_t flags = argc > 11 ? std::stoul(argv[11]) : 0;
        const uint64_t seed = argc > 12 ? std::stoull(argv[12]) : 42;
        const uint32_t pages = io_kib / 4, warm = 4 * qd;
        if (!pages || pages > 32 || io_kib % 4 || !qd || qd > kMaxQd)
            throw std::runtime_error("IO_KIB is 4..128 in 4 KiB steps and QD is 1..64");
        const uint32_t total = reads + warm;
        const size_t io_bytes = size_t(pages) * kBlockBytes;

        io::LocalLinkOptions options;
        options.gpu = std::stoi(argv[1]);
        options.index = std::stoul(argv[2]);
        options.qid = std::stoul(argv[3]);
        options.first_block = offset_mib * 256;
        options.block_count = span_mib * 256;
        check(io::open_local_link(options, &link), "open_local_link");
        const uint32_t needed = qd * pages + (pages > 2 ? (qd + kListsPerPage - 1) / kListsPerPage : 0);
        if (mode == "sliding" && needed > link.remote.nvme.buffer_slots)
            throw std::runtime_error("the queue has " + std::to_string(link.remote.nvme.buffer_slots) +
                                     " staging slots and this case needs " + std::to_string(needed));
        io::DeviceLink state;
        check(hipMemcpy(&state, link.device, sizeof(state), hipMemcpyDeviceToHost));
        const double hz = double(state.wall_clock_hz);
        std::printf("LINK qid=%u depth=%u staging=%s\n", link.remote.nvme.qid, link.remote.nvme.depth,
                    link.remote.memory.buffer_kind == MFLASHKV_BUFFER_HBM ? "hbm" : "dram");

        // Offsets aligned to the I/O size inside the span, the same list fio replays.
        std::mt19937_64 rng(seed);
        std::uniform_int_distribution<uint64_t> pick(0, options.block_count / pages - 1);
        std::vector<uint64_t> blocks(total);
        for (auto& b : blocks)
            b = pick(rng) * pages;
        if (argc > 14) {
            std::FILE* f = std::fopen(argv[13], "w");
            if (!f)
                throw std::runtime_error("cannot write IOLOG");
            const char* ns = argv[14];
            std::fprintf(f, "fio version 2 iolog\n%s add\n%s open\n", ns, ns);
            for (uint64_t b : blocks)
                std::fprintf(f, "%s read %llu %u\n", ns,
                             (unsigned long long)((options.first_block + b) * kBlockBytes), io_kib * 1024);
            std::fprintf(f, "%s close\n", ns);
            std::fclose(f);
        }
        std::FILE* reference = mode == "write" ? nullptr : std::fopen(argv[10], "rb");
        if (!reference && mode != "write")
            throw std::runtime_error("cannot open REFERENCE");
        // The data each slot holds at the end must be the reference bytes of its last request.
        const auto verify = [&](const uint8_t* gpu_data, const uint32_t* request_of, uint32_t slots, size_t bytes) {
            std::vector<uint8_t> host(size_t(slots) * bytes), expect(bytes);
            check(hipMemcpy(host.data(), gpu_data, host.size(), hipMemcpyDeviceToHost));
            uint32_t mismatched = 0, nonzero = 0;
            for (uint32_t s = 0; s < slots; ++s) {
                if (std::fseek(reference, long(blocks[request_of[s]] * kBlockBytes), SEEK_SET) ||
                    std::fread(expect.data(), 1, bytes, reference) != bytes)
                    throw std::runtime_error("verify: REFERENCE is shorter than the span");
                mismatched += std::memcmp(expect.data(), host.data() + s * bytes, bytes) != 0;
                nonzero += std::any_of(expect.begin(), expect.end(), [](uint8_t b) { return b != 0; });
            }
            std::printf("VERIFY slots=%u mismatched=%u nonzero=%u\n", slots, mismatched, nonzero);
            if (mismatched)
                throw std::runtime_error("verify: GPU data differs from the reference");
        };
        hipStream_t stream = nullptr;
        check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
        auto* data = device_array<uint8_t>(size_t(qd) * io_bytes);

        if (mode == "sliding") {
            auto* d_blocks = device_array<uint64_t>(total);
            auto* d_submit = device_array<uint64_t>(total);
            auto* d_cqe = device_array<uint64_t>(total);
            auto* d_done = device_array<uint64_t>(total);
            auto* d_stats = device_array<Stats>(1);
            check(hipMemcpy(d_blocks, blocks.data(), total * sizeof(uint64_t), hipMemcpyHostToDevice));
            const Params p{qd, pages, total, flags, data, uint64_t(20 * hz)};
            sliding<<<1, (flags & kWideBlock) ? 512 : io::detail::kLanes, 0, stream>>>(link.device, p, d_blocks, d_submit, d_cqe, d_done, d_stats);
            check(hipGetLastError());
            check(hipStreamSynchronize(stream));
            std::vector<uint64_t> submit(total), cqe(total), done(total);
            Stats st{};
            check(hipMemcpy(submit.data(), d_submit, total * sizeof(uint64_t), hipMemcpyDeviceToHost));
            check(hipMemcpy(cqe.data(), d_cqe, total * sizeof(uint64_t), hipMemcpyDeviceToHost));
            check(hipMemcpy(done.data(), d_done, total * sizeof(uint64_t), hipMemcpyDeviceToHost));
            check(hipMemcpy(&st, d_stats, sizeof(st), hipMemcpyDeviceToHost));
            if (st.timed_out || st.errors)
                throw std::runtime_error("sliding: timed_out=" + std::to_string(st.timed_out) +
                                         " errors=" + std::to_string(st.errors) + " done=" + std::to_string(st.done));
            if (!(flags & kNoCopy))
                verify(data, st.last_request, qd, io_bytes);
            std::vector<double> to_done, to_cqe;
            for (uint32_t i = warm; i < total; ++i) {
                to_done.push_back(double(done[i] - submit[i]) / hz * 1e6);
                to_cqe.push_back(double(cqe[i] - submit[i]) / hz * 1e6);
            }
            const double seconds = double(*std::max_element(done.begin() + warm, done.end()) - submit[warm]) / hz;
            std::printf("RESULT mode=sliding io_kib=%u qd=%u flags=%u n=%zu", io_kib, qd, flags, to_done.size());
            report("lat", to_done);
            report("cqe", to_cqe);
            std::printf(" iops=%.0f\n", double(to_done.size()) / seconds);
            std::printf("STATS loops=%llu empty=%llu sqdb=%llu cqdb=%llu max_burst=%u total_ms=%.2f\n",
                        (unsigned long long)st.loops, (unsigned long long)st.empty_polls,
                        (unsigned long long)st.sq_doorbells, (unsigned long long)st.cq_doorbells, st.max_burst,
                        st.t_total / hz * 1e3);
        } else if (mode == "wave") {
            if (pages != 1)
                throw std::runtime_error("the library issues 4 KiB commands only");
            auto* d_requests = device_array<IoRequest>(qd);
            auto* d_results = device_array<IoStatus>(qd);
            auto* d_count = device_array<uint32_t>(1);
            auto* d_batch = device_array<IoBatch>(1);
            const IoBatch batch{link.device, {d_requests, d_count, qd}, d_results};
            check(hipMemcpy(d_count, &qd, sizeof(qd), hipMemcpyHostToDevice));
            check(hipMemcpy(d_batch, &batch, sizeof(batch), hipMemcpyHostToDevice));
            std::vector<IoRequest> requests(qd);
            std::vector<IoStatus> results(qd);
            std::vector<uint32_t> request_of(qd);
            std::vector<double> latency;
            double seconds = 0;
            for (uint32_t first = 0; first + qd <= total; first += qd) {
                for (uint32_t i = 0; i < qd; ++i) {
                    requests[i] = {blocks[first + i], data + size_t(i) * kBlockBytes, 0};
                    request_of[i] = first + i;
                }
                check(hipMemcpy(d_requests, requests.data(), qd * sizeof(IoRequest), hipMemcpyHostToDevice));
                const auto t0 = std::chrono::steady_clock::now();
                int rc = io::submit_batches(d_batch, 1, stream, Operation::Read);
                if (!rc)
                    rc = io::finish_batches(d_batch, 1, stream);
                check(rc, "submit/finish");
                check(hipStreamSynchronize(stream));
                const std::chrono::duration<double> dt = std::chrono::steady_clock::now() - t0;
                check(hipMemcpy(results.data(), d_results, qd * sizeof(IoStatus), hipMemcpyDeviceToHost));
                for (const auto& r : results)
                    if (r.code != IoCode::Success)
                        throw std::runtime_error("wave: request failed, IoCode=" + std::to_string(unsigned(r.code)));
                if (first >= warm) {
                    latency.push_back(dt.count() * 1e6);
                    seconds += dt.count();
                }
            }
            verify(data, request_of.data(), qd, kBlockBytes);
            std::printf("RESULT mode=wave io_kib=4 qd=%u flags=0 n=%zu", qd, latency.size());
            const double ios = double(latency.size()) * qd;
            report("lat", latency);
            std::printf(" iops=%.0f\n", ios / seconds);
        } else if (mode == "write") {
            if (pages != 1)
                throw std::runtime_error("the library issues 4 KiB commands only");
            const uint32_t count = reads / qd * qd;
            if (!count)
                throw std::runtime_error("READS is at least QD");
            // Distinct blocks: a wave must not write one block twice.
            std::unordered_set<uint64_t> used;
            std::vector<uint64_t> ids;
            std::uniform_int_distribution<uint64_t> any_block(0, options.block_count - 1);
            while (ids.size() < count) {
                const uint64_t b = any_block(rng);
                if (used.insert(b).second)
                    ids.push_back(b);
            }
            std::vector<uint8_t> payload(size_t(count) * kBlockBytes);
            for (size_t i = 0; i < payload.size(); i += sizeof(uint64_t)) {
                const uint64_t word = rng();
                std::memcpy(payload.data() + i, &word, sizeof(word));
            }
            auto* d_requests = device_array<IoRequest>(qd);
            auto* d_results = device_array<IoStatus>(qd);
            auto* d_count = device_array<uint32_t>(1);
            auto* d_batch = device_array<IoBatch>(1);
            const IoBatch batch{link.device, {d_requests, d_count, qd}, d_results};
            check(hipMemcpy(d_count, &qd, sizeof(qd), hipMemcpyHostToDevice));
            check(hipMemcpy(d_batch, &batch, sizeof(batch), hipMemcpyHostToDevice));
            std::vector<IoRequest> requests(qd);
            std::vector<IoStatus> results(qd);
            std::vector<uint8_t> back(size_t(qd) * kBlockBytes);
            const auto run = [&](Operation op, uint32_t first, std::vector<double>* latency) {
                for (uint32_t i = 0; i < qd; ++i)
                    requests[i] = {ids[first + i], data + size_t(i) * kBlockBytes, 0};
                check(hipMemcpy(d_requests, requests.data(), qd * sizeof(IoRequest), hipMemcpyHostToDevice));
                if (op == Operation::Write)
                    check(hipMemcpy(data, payload.data() + size_t(first) * kBlockBytes, back.size(),
                                    hipMemcpyHostToDevice));
                else
                    check(hipMemset(data, 0, back.size()));
                const auto t0 = std::chrono::steady_clock::now();
                int rc = io::submit_batches(d_batch, 1, stream, op);
                if (!rc)
                    rc = io::finish_batches(d_batch, 1, stream);
                check(rc, "submit/finish");
                check(hipStreamSynchronize(stream));
                const std::chrono::duration<double> dt = std::chrono::steady_clock::now() - t0;
                check(hipMemcpy(results.data(), d_results, qd * sizeof(IoStatus), hipMemcpyDeviceToHost));
                for (const auto& r : results)
                    if (r.code != IoCode::Success)
                        throw std::runtime_error(std::string(op == Operation::Write ? "write" : "read back") +
                                                 ": request failed, IoCode=" + std::to_string(unsigned(r.code)) +
                                                 " sct=" + std::to_string(r.nvme_sct) + " sc=" +
                                                 std::to_string(r.nvme_sc));
                if (latency)
                    latency->push_back(dt.count() * 1e6);
            };
            std::vector<double> latency;
            for (uint32_t first = 0; first < count; first += qd)
                run(Operation::Write, first, &latency);
            uint32_t mismatched = 0;
            for (uint32_t first = 0; first < count; first += qd) {
                run(Operation::Read, first, nullptr);
                check(hipMemcpy(back.data(), data, back.size(), hipMemcpyDeviceToHost));
                for (uint32_t i = 0; i < qd; ++i)
                    mismatched += std::memcmp(back.data() + size_t(i) * kBlockBytes,
                                              payload.data() + size_t(first + i) * kBlockBytes, kBlockBytes) != 0;
            }
            std::FILE* expect = std::fopen(argv[10], "wb");
            if (!expect)
                throw std::runtime_error("cannot write the expected-data file");
            for (uint32_t i = 0; i < count; ++i) {
                const uint64_t offset = (options.first_block + ids[i]) * kBlockBytes;
                std::fwrite(&offset, sizeof(offset), 1, expect);
                std::fwrite(payload.data() + size_t(i) * kBlockBytes, 1, kBlockBytes, expect);
            }
            std::fclose(expect);
            std::printf("VERIFY written=%u mismatched=%u (read back through the library)\n", count, mismatched);
            if (mismatched)
                throw std::runtime_error("write: data read back differs from the data written");
            double sum = 0;
            for (double v : latency)
                sum += v;
            std::printf("RESULT mode=write io_kib=4 qd=%u flags=0 n=%zu", qd, latency.size());
            report("lat", latency);
            std::printf(" iops=%.0f\n", double(count) / (sum / 1e6));
        } else
            throw std::runtime_error("mode is sliding, wave or write");
        if (reference)
            std::fclose(reference);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        exit_code = 1;
    }
    if (int rc = io::close_link(&link)) {
        std::fprintf(stderr, "close_link: %s\n", std::strerror(-rc));
        return 1;
    }
    return exit_code;
}

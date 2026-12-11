#include "mflashkv/musa.hpp"
#include "files.hpp"
#include <array>
#include <cstdio>
#include <vector>

using namespace mflashkv;
using namespace sample;
namespace io = mflashkv::musa;
namespace {
// One wave on a depth-256 target; the link accepts at most depth - 1 requests.
constexpr uint32_t kMaxReadCount = 255;
// Fixed so the device descriptor block has a known size for any count.
struct Metadata {
    IoRequest reqs[kMaxReadCount];
    IoStatus results[kMaxReadCount];
    uint32_t count;
    IoBatch batch;
};
constexpr uint8_t kCanary = 0xA5;
} // namespace

int main(int argc, char** argv) {
    const bool write = argc == 7 && !strcmp(argv[6], "--overwrite-one-scratch-block");
    const bool multi = argc == 8 && !strcmp(argv[6], "--read-count");
    if ((argc != 6 && !write && !multi) || argc < 6) {
        std::fprintf(stderr,
                     "Usage: read RUN_DIR LOCAL_HCA GID_INDEX BLOCK EXPECTED_4096B "
                     "[--overwrite-one-scratch-block]\n"
                     "       read RUN_DIR LOCAL_HCA GID_INDEX FIRST_BLOCK ORACLE_Nx4096B "
                     "--read-count N\n");
        return 2;
    }
    io::IoContext* ctx = nullptr;
    io::IoLink* link = nullptr;
    uint8_t* page = nullptr;
    io::IoBuffer* buf = nullptr;
    uint8_t* pages[2] = {nullptr, nullptr};
    Metadata* device = nullptr;
    int rc = 1;
    try {
        std::string dir = argv[1];
        uint32_t count = 1;
        if (multi) {
            count = number(argv[7]);
            if (count < 2 || count > kMaxReadCount)
                throw std::runtime_error("--read-count must be 2.." + std::to_string(kMaxReadCount));
        }
        std::vector<uint8_t> expected(size_t(count) * kBlockBytes), got(expected.size());
        read_file(argv[5], expected.data(), expected.size());
        io::ContextOptions opts{};
        opts.hca = argv[2];
        auto gid = number(argv[3]);
        if (gid > 255)
            throw std::runtime_error("bad GID index");
        opts.gid_index = gid;
        io::LinkOptions lo{};
        lo.first_block = number(argv[4]);
        lo.block_count = count;
        // Qualification never touches the first block of the namespace.
        if (multi && lo.first_block == 0)
            throw std::runtime_error("--read-count needs a nonzero FIRST_BLOCK");
        await(dir + "/target.bin");
        read_file(dir + "/target.bin", &lo.endpoint, sizeof(lo.endpoint));
        check(io::create_context(opts, &ctx), "create_context");
        mflashkv_endpoint peer{};
        check(io::prepare_link(ctx, lo, &link, &peer), "prepare_link");
        publish(dir + "/peer.bin", &peer, sizeof(peer));
        await(dir + "/connected");
        check(io::activate_link(link), "activate_link");
        Metadata meta{};
        meta.count = count;
        if (!multi) {
            check(musaMalloc(reinterpret_cast<void**>(&page), kBlockBytes), "allocate page");
            check(io::register_buffer(ctx, page, kBlockBytes, &buf), "register_buffer");
            meta.reqs[0] = {0, page, io::local_key(buf)};
            check(musaMalloc(reinterpret_cast<void**>(&device), sizeof(meta)), "allocate descriptors");
            meta.batch.link = io::device_handle(link);
            meta.batch.requests.items = device->reqs;
            meta.batch.requests.count = &device->count;
            meta.batch.requests.capacity = 1;
            meta.batch.results = device->results;
            check(musaMemcpy(device, &meta, sizeof(meta), musaMemcpyHostToDevice), "copy descriptors");
        } else {
            // Two separately registered allocations. Page 0 and the last page of each are guards.
            const size_t body = (count + 1) / 2;
            io::IoBuffer* bufs[2] = {nullptr, nullptr};
            for (auto& p : pages)
                check(musaMalloc(reinterpret_cast<void**>(&p), (body + 2) * kBlockBytes), "allocate pages");
            for (int b = 0; b < 2; ++b) {
                check(io::register_buffer(ctx, pages[b], (body + 2) * kBlockBytes, &bufs[b]), "register_buffer");
                check(musaMemset(pages[b], kCanary, (body + 2) * kBlockBytes), "canaries");
            }
            check(musaMalloc(reinterpret_cast<void**>(&device), sizeof(meta)), "allocate descriptors");
            // One result slot per request; all must be Success.
            meta.batch.link = io::device_handle(link);
            meta.batch.requests.items = device->reqs;
            meta.batch.requests.count = &device->count;
            meta.batch.requests.capacity = count;
            meta.batch.results = device->results;
            // Request i lands in registration i % 2, so neighboring blocks never share a buffer.
            for (uint32_t i = 0; i < count; ++i) {
                uint8_t* dst = pages[i % 2] + (1 + i / 2) * kBlockBytes;
                check(musaMemset(dst, uint8_t(0xC3 + i), kBlockBytes), "poison");
                meta.reqs[i] = {i, dst, io::local_key(bufs[i % 2])};
            }
            check(musaMemcpy(device, &meta, sizeof(meta), musaMemcpyHostToDevice), "copy descriptors");
        }
        auto run = [&](Operation op) {
            check(io::submit_batches(&device->batch, 1, nullptr, op), "submit");
            check(io::finish_batches(&device->batch, 1, nullptr), "finish");
            check(musaDeviceSynchronize(), "synchronize");
            for (uint32_t i = 0; i < count; ++i)
                check(musaMemcpy(&meta.results[i], &device->results[i], sizeof(IoStatus), musaMemcpyDeviceToHost),
                      "result");
            for (uint32_t i = 0; i < count; ++i)
                if (meta.results[i].code != IoCode::Success)
                    throw std::runtime_error("IoCode=" + std::to_string(unsigned(meta.results[i].code)));
            check(io::check_link(link), "link");
        };
        if (write) {
            check(musaMemcpy(page, expected.data(), expected.size(), musaMemcpyHostToDevice), "seed");
            run(Operation::Write);
        }
        // Poison every payload page before the read.
        if (!multi) {
            for (size_t i = 0; i < got.size(); ++i)
                got[i] = ~expected[i];
            check(musaMemcpy(page, got.data(), got.size(), musaMemcpyHostToDevice), "poison");
        }
        run(Operation::Read);
        if (!multi) {
            check(musaMemcpy(got.data(), page, got.size(), musaMemcpyDeviceToHost), "readback");
            if (expected != got)
                throw std::runtime_error("4096-byte readback mismatch");
        } else {
            const size_t bytes = ((count + 1) / 2 + 2) * kBlockBytes;
            std::vector<uint8_t> raw(bytes);
            for (int b = 0; b < 2; ++b) {
                check(musaMemcpy(raw.data(), pages[b], bytes, musaMemcpyDeviceToHost), "readback");
                // Guards: page 0, the last page and, when count is odd, B's unused last payload page.
                for (size_t p = 0; p < bytes; p += kBlockBytes) {
                    const size_t requests = count / 2 + (b == 0 ? count % 2 : 0);
                    const bool payload = p >= kBlockBytes && p / kBlockBytes <= requests;
                    for (size_t o = 0; o < kBlockBytes; ++o) {
                        const size_t at = p + o;
                        if (payload) {
                            // Request index for registration b, page (p / 4096 - 1).
                            const size_t i = 2 * (p / kBlockBytes - 1) + b;
                            got[i * kBlockBytes + o] = raw[at];
                        } else if (raw[at] != kCanary) {
                            throw std::runtime_error("destination guard modified");
                        }
                    }
                }
            }
            if (expected != got)
                throw std::runtime_error("multi-block readback mismatch");
        }
        rc = 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
    }
    if (int close = io::close_context(&ctx)) {
        std::fprintf(stderr, "close_context: %d; retaining memory until exit\n", close);
        return 1;
    }
    if ((device && musaFree(device) != musaSuccess) || (page && musaFree(page) != musaSuccess))
        return 1;
    for (uint8_t* p : pages)
        if (p && musaFree(p) != musaSuccess)
            return 1;
    if (!rc)
        std::puts(multi ? "verified multi-block read, guards and healthy link"
                        : "verified 4096 bytes and healthy link");
    return rc;
}

#include "mflashkv/musa.hpp"
#include "files.hpp"
#include <array>
#include <cstdio>

using namespace mflashkv;
using namespace sample;
namespace io = mflashkv::musa;
int main(int argc, char** argv) {
    bool write = argc == 7 && !strcmp(argv[6], "--overwrite-one-scratch-block");
    if (argc != 6 && !write) {
        std::fprintf(
            stderr,
            "Usage: read RUN_DIR LOCAL_HCA GID_INDEX BLOCK EXPECTED_4096B [--overwrite-one-scratch-block]\n");
        return 2;
    }
    io::IoContext* ctx = nullptr;
    io::IoLink* link = nullptr;
    io::IoBuffer* buf = nullptr;
    uint8_t* page = nullptr;
    struct Metadata {
        IoRequest req;
        uint32_t count;
        IoStatus result;
        IoBatch batch;
    } meta{}, *device = nullptr;
    int rc = 1;
    try {
        std::string dir = argv[1];
        std::array<uint8_t, kBlockBytes> expected{}, got{};
        read_file(argv[5], expected.data(), expected.size());
        io::ContextOptions opts{};
        opts.hca = argv[2];
        auto gid = number(argv[3]);
        if (gid > 255)
            throw std::runtime_error("bad GID index");
        opts.gid_index = gid;
        io::LinkOptions lo{};
        lo.first_block = number(argv[4]);
        lo.block_count = 1;
        await(dir + "/target.bin");
        read_file(dir + "/target.bin", &lo.endpoint, sizeof(lo.endpoint));
        check(io::create_context(opts, &ctx), "create_context");
        mflashkv_endpoint peer{};
        check(io::prepare_link(ctx, lo, &link, &peer), "prepare_link");
        publish(dir + "/peer.bin", &peer, sizeof(peer));
        await(dir + "/connected");
        check(io::activate_link(link), "activate_link");
        check(musaMalloc(reinterpret_cast<void**>(&page), kBlockBytes), "allocate page");
        check(io::register_buffer(ctx, page, kBlockBytes, &buf), "register_buffer");
        check(musaMalloc(reinterpret_cast<void**>(&device), sizeof(meta)), "allocate descriptors");
        meta.req = {0, page, io::local_key(buf)};
        meta.count = 1;
        meta.batch = {io::device_handle(link), {&device->req, &device->count, 1}, &device->result};
        check(musaMemcpy(device, &meta, sizeof(meta), musaMemcpyHostToDevice), "copy descriptors");
        auto run = [&](Operation op) {
            check(io::submit_batches(&device->batch, 1, nullptr, op), "submit");
            check(io::finish_batches(&device->batch, 1, nullptr), "finish");
            check(musaDeviceSynchronize(), "synchronize");
            check(musaMemcpy(&meta.result, &device->result, sizeof(IoStatus), musaMemcpyDeviceToHost),
                  "result");
            if (meta.result.code != IoCode::Success)
                throw std::runtime_error("IoCode=" + std::to_string(unsigned(meta.result.code)));
            check(io::check_link(link), "link");
        };
        if (write) {
            check(musaMemcpy(page, expected.data(), expected.size(), musaMemcpyHostToDevice), "seed");
            run(Operation::Write);
        }
        for (size_t i = 0; i < got.size(); ++i)
            got[i] = ~expected[i];
        check(musaMemcpy(page, got.data(), got.size(), musaMemcpyHostToDevice), "poison");
        run(Operation::Read);
        check(musaMemcpy(got.data(), page, got.size(), musaMemcpyDeviceToHost), "readback");
        if (expected != got)
            throw std::runtime_error("4096-byte readback mismatch");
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
    if (!rc)
        std::puts("verified 4096 bytes and healthy link");
    return rc;
}

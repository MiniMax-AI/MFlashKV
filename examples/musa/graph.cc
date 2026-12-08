#include "mflashkv/musa.hpp"
#include "files.hpp"
#include <array>
#include <vector>

using namespace mflashkv;
using namespace sample;
namespace io = mflashkv::musa;
namespace {
constexpr unsigned capacity = 257;
struct Input {
    IoRequest requests[capacity];
    IoStatus results[capacity + 1];
    unsigned count;
    IoBatch batch;
};
} // namespace
// Read-only graph/replay oracle for ram_target --graph.
int main(int argc, char** argv) {
    if (argc != 5) {
        fprintf(stderr, "Usage: graph RUN_DIR HCA GID_INDEX ORACLE\n");
        return 2;
    }
    io::IoContext* ctx = nullptr;
    io::IoLink* link = nullptr;
    io::IoBuffer* buf = nullptr;
    musaStream_t stream = nullptr;
    musaGraph_t graph = nullptr;
    musaGraphExec_t exec = nullptr;
    Input* device = nullptr;
    uint8_t* pages = nullptr;
    int rc = 1;
    try {
        std::string dir = argv[1];
        std::array<uint8_t, kBlockBytes> oracle{};
        read_file(argv[4], oracle.data(), oracle.size());
        io::ContextOptions opts{};
        auto gid = number(argv[3]);
        if (gid > 255)
            throw std::runtime_error("bad GID index");
        opts.hca = argv[2];
        opts.gid_index = gid;
        io::LinkOptions lo{};
        lo.block_count = capacity;
        await(dir + "/target.bin");
        read_file(dir + "/target.bin", &lo.endpoint, sizeof(lo.endpoint));
        check(io::create_context(opts, &ctx), "context");
        mflashkv_endpoint peer{};
        check(io::prepare_link(ctx, lo, &link, &peer), "prepare");
        publish(dir + "/peer.bin", &peer, sizeof(peer));
        await(dir + "/connected");
        check(io::activate_link(link), "activate");
        std::vector<uint8_t> got(kBlockBytes * capacity);
        check(musaMalloc(reinterpret_cast<void**>(&pages), got.size()), "pages");
        check(io::register_buffer(ctx, pages, got.size(), &buf), "registration");
        check(musaMalloc(reinterpret_cast<void**>(&device), sizeof(Input)), "input");
        check(musaStreamCreateWithFlags(&stream, musaStreamNonBlocking), "stream");
        check(musaStreamBeginCapture(stream, musaStreamCaptureModeThreadLocal), "begin capture");
        int issue = io::submit_batches(&device->batch, 1, stream, Operation::Read);
        int finish = issue ? issue : io::finish_batches(&device->batch, 1, stream);
        auto end = musaStreamEndCapture(stream, &graph);
        check(finish, "enqueue");
        check(end, "end capture");
        check(musaGraphInstantiate(&exec, graph, 0), "instantiate");
        Input in{};
        in.batch = {io::device_handle(link), {device->requests, &device->count, capacity}, device->results};
        for (unsigned n : {0u, capacity + 1, 1u, 255u, 256u, capacity}) {
            in.count = n;
            for (unsigned i = 0; i < capacity; ++i)
                in.requests[i] = {i, pages + (capacity - 1 - i) * kBlockBytes, io::local_key(buf)};
            for (auto& s : in.results)
                s = {IoCode::Pending};
            check(musaMemcpyAsync(device, &in, sizeof(in), musaMemcpyHostToDevice, stream), "inputs");
            check(musaMemsetAsync(pages, 0xab, got.size(), stream), "poison");
            check(musaGraphLaunch(exec, stream), "launch");
            check(musaStreamSynchronize(stream), "sync");
            check(io::check_link(link), "link fault");
            check(musaMemcpy(&in, device, sizeof(in), musaMemcpyDeviceToHost), "results");
            check(musaMemcpy(got.data(), pages, got.size(), musaMemcpyDeviceToHost), "payload");
            for (unsigned i = 0; i <= capacity; ++i) {
                auto code = i >= n || i == capacity ? IoCode::Pending
                            : n > capacity          ? IoCode::NotCompleted
                                                    : IoCode::Success;
                if (in.results[i].code != code)
                    throw std::runtime_error("wrong result at " + std::to_string(i));
                if (i == capacity)
                    continue;
                for (unsigned j = 0; j < kBlockBytes; ++j) {
                    auto byte = code == IoCode::Success ? uint8_t(oracle[j] ^ (i >> (8 * (j & 1)))) : 0xab;
                    if (got[(capacity - 1 - i) * kBlockBytes + j] != byte)
                        throw std::runtime_error("wrong payload at " + std::to_string(i));
                }
            }
        }
        rc = 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "%s\n", e.what());
    }
    if (exec && musaGraphExecDestroy(exec) != musaSuccess)
        rc = 1;
    if (graph && musaGraphDestroy(graph) != musaSuccess)
        rc = 1;
    if (io::close_context(&ctx))
        return 1;
    if ((stream && musaStreamDestroy(stream) != musaSuccess) || (device && musaFree(device) != musaSuccess) ||
        (pages && musaFree(pages) != musaSuccess))
        return 1;
    if (!rc)
        puts("graph replay: count bounds, CQ reorder, multi-wave wrap, statuses and bytes verified");
    return rc;
}

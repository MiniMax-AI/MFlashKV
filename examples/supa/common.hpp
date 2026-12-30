#pragma once
#include "mflashkv/io.hpp"
#include <charconv>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>

namespace example {
using namespace mflashkv;

// Backend calls return 0 or -errno.
inline void check(int rc, const char* call) {
    if (rc)
        throw std::runtime_error(std::string(call) + ": " + std::strerror(-rc));
}
// Runtime calls return their own error enum. Converting to long keeps this
// helper independent of its exact spelling across releases.
inline void check_runtime(long rc, const char* call) {
    if (rc != long(supaSuccess))
        throw std::runtime_error(std::string(call) + " failed, error code " + std::to_string(rc));
}
inline void save(const std::string& path, const void* data, size_t size) {
    std::ofstream file(path, std::ios::binary);
    file.write(static_cast<const char*>(data), size);
    file.close();
    if (!file)
        throw std::runtime_error("Cannot write " + path);
}
inline std::string code_name(IoCode code) {
    switch (code) {
    case IoCode::Pending:
        return "Pending";
    case IoCode::Success:
        return "Success";
    case IoCode::NvmeError:
        return "NvmeError";
    case IoCode::TransportError:
        return "TransportError";
    default:
        return "NotCompleted";
    }
}

// Capture one 4 KiB request in a SUPA graph and replay it on the same stream.
struct Session {
    // Only page is registered with the NIC; the kernels read every descriptor
    // from device memory.
    struct Input {
        IoRequest request;
        uint32_t count;
        IoStatus result;
        IoBatch batch;
    };
    Input input{};
    Input* device = nullptr;
    uint8_t* page = nullptr;
    IoContext* context = nullptr;
    IoLink link{};
    IoBuffer buffer{};
    Stream stream = nullptr;
    supaGraph_t graph = nullptr;
    supaGraphExec_t exec = nullptr;

    static uint64_t block_id_of(const char* arg) {
        uint64_t block_id;
        const char* end = arg + std::strlen(arg);
        const auto parsed = std::from_chars(arg, end, block_id);
        if (parsed.ec != std::errc{} || parsed.ptr != end)
            throw std::runtime_error("BLOCK_ID must be an unsigned decimal block number");
        return block_id;
    }

    // Context, endpoint exchange, link activation, page registration and the
    // stream. Registration must precede the first submit.
    void open(char** argv) {
        const std::string dir = argv[1];
        ContextOptions options{};
        options.gpu = std::stoi(argv[2]);
        options.hca = argv[3];
        options.backend.gid_index = std::stoi(argv[4]);
        check(create_context(options, &context), "create_context");

        LinkOptions remote{};
        std::ifstream target(dir + "/target.bin", std::ios::binary);
        if (!target.read(reinterpret_cast<char*>(&remote.endpoint), sizeof(remote.endpoint)))
            throw std::runtime_error("Cannot read " + dir + "/target.bin");
        // Use absolute block IDs over the whole namespace.
        remote.first_block = 0;
        remote.block_count = 0;

        const auto qid = remote.endpoint.qid;
        check(prepare_link(context, remote, &link, &remote.endpoint), "prepare_link");
        LinkLifecycle state{};
        check(query_link_state(&link, &state), "query_link_state");
        if (state != LinkLifecycle::Prepared || remote.endpoint.qid != qid || link.remote.nvme.qid != qid)
            throw std::runtime_error("Unexpected prepared link state or queue ID");
        save(dir + "/peer.bin", &remote.endpoint, sizeof(remote.endpoint));
        std::fprintf(stderr, "Connect peer.bin on the target, then press Enter.\n");
        if (std::getchar() == EOF)
            throw std::runtime_error("Missing target connection acknowledgement");
        check(activate_link(&link), "activate_link");
        check(query_link_state(&link, &state), "query_link_state");
        if (state != LinkLifecycle::Ready || !link.device)
            throw std::runtime_error("Link is not ready");

        check_runtime(supaStreamCreateWithFlags(&stream, supaStreamNonBlocking), "create stream");
        check_runtime(supaMallocDevice(&page, kBlockBytes), "allocate GPU payload");
        // Use the GPU registration key for the payload transfer.
        check(register_buffer(context, page, kBlockBytes, &buffer), "register device memory");
        check_runtime(supaMallocDevice(&device, sizeof(Input)), "allocate GPU descriptors");

        input.request = {block_id_of(argv[5]), buffer.view.address, buffer.view.lkey};
        input.count = 1;
        input.batch = {link.device, {&device->request, &device->count, 1}, &device->result};
        check_runtime(supaMemcpyAsync(device, &input, sizeof(input), supaMemcpyHostToDevice, stream),
                      "copy descriptors");
    }

    // Synchronize the replay before inspecting request status and NIC counters.
    template <class Enqueue> void run_graph(Enqueue enqueue) {
        check_runtime(supaStreamBeginCapture(stream, supaStreamCaptureModeThreadLocal), "BeginCapture");
        const int rc = enqueue(&device->batch, stream);
        const auto capture = supaStreamEndCapture(stream, &graph);
        check(rc, "submit/finish");
        check_runtime(capture, "EndCapture");
        check_runtime(supaGraphInstantiate(&exec, graph, 0), "GraphInstantiate");
        check_runtime(supaGraphLaunch(exec, stream), "GraphLaunch");
        check_runtime(
            supaMemcpyAsync(&input.result, &device->result, sizeof(IoStatus), supaMemcpyDeviceToHost, stream),
            "result copy");
        check_runtime(supaStreamSynchronize(stream), "StreamSynchronize");
        if (input.result.code != IoCode::Success)
            throw std::runtime_error("I/O failed, IoCode=" + std::to_string(unsigned(input.result.code)));

        // One payload transfer, one SQ write, one ordering read, two doorbell
        // writes and at least one NVMe CQ read must have completed on the NIC.
        uint32_t fault = 0;
        LinkStatistics stats{};
        check_runtime(supaMemcpy(&fault, link.diagnostics.fault, sizeof(fault), supaMemcpyDeviceToHost),
                      "copy link fault");
        check_runtime(supaMemcpy(&stats, link.diagnostics.statistics, sizeof(stats), supaMemcpyDeviceToHost),
                      "copy link statistics");
        std::fprintf(stderr, "rdma_ops=%llu fault=%u status=%s sct=%u sc=%u\n",
                     static_cast<unsigned long long>(stats.rdma_ops), fault,
                     code_name(input.result.code).c_str(), unsigned(input.result.nvme_sct),
                     unsigned(input.result.nvme_sc));
        if (fault || stats.failures || stats.nvme_submitted != 1 || stats.rdma_ops < 6)
            throw std::runtime_error("GPU NVMe I/O did not complete");
    }

    // Page traffic is outside the graph: a copy before capture is ordered ahead
    // of the replay, and a copy after it runs once the stream is idle.
    void upload(const void* src, size_t bytes) const {
        check_runtime(supaMemcpy(page, src, bytes, supaMemcpyHostToDevice), "supaMemcpy H2D");
    }
    void download(void* dst, size_t bytes) const {
        check_runtime(supaMemcpy(dst, page, bytes, supaMemcpyDeviceToHost), "supaMemcpy D2H");
    }

    int close(int exit_code) {
        if (exec && supaGraphExecDestroy(exec) != supaSuccess)
            exit_code = 1;
        if (graph && supaGraphDestroy(graph) != supaSuccess)
            exit_code = 1;
        // Quiesce the QP and drop its registrations before freeing the memory
        // the GPU and the NIC still reference.
        if (int rc = close_context(&context)) {
            std::fprintf(stderr, "close_context: %d; retaining allocations until process exit\n", rc);
            return 1;
        }
        if (stream && supaStreamDestroy(stream) != supaSuccess)
            exit_code = 1;
        if (device && supaFree(device) != supaSuccess)
            exit_code = 1;
        if (page && supaFree(page) != supaSuccess)
            exit_code = 1;
        return exit_code;
    }
};
} // namespace example

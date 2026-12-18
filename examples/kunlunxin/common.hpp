#pragma once
#include "mflashkv/kunlunxin.hpp"
#include <cuda_runtime.h>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>

namespace example {
using namespace mflashkv;
namespace io = mflashkv::kunlunxin;

inline void check(int rc, const char* call) {
    if (rc)
        throw std::runtime_error(std::string(call) + ": " + std::strerror(-rc));
}
inline void check(cudaError_t rc) {
    if (rc != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(rc));
}
inline void save(const std::string& path, const void* data, size_t size) {
    std::ofstream file(path, std::ios::binary);
    file.write(static_cast<const char*>(data), size);
    file.close();
    if (!file)
        throw std::runtime_error("Cannot write " + path);
}
template <class T> T number(const char* text) {
    const char* end = text + std::strlen(text);
    T value;
    const auto parsed = std::from_chars(text, end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end)
        throw std::runtime_error(std::string("Invalid decimal number: ") + text);
    return value;
}

struct Session {
    // Only the payload page is registered with the NIC via Kunlun PeerMem.
    // Each graph reads its metadata from device memory.
    struct Input {
        IoRequest request;
        uint32_t count;
        IoStatus result;
        IoBatch batch;
    };
    Input input{};
    Input* device = nullptr;
    uint8_t* page = nullptr;
    io::IoContext* context = nullptr;
    io::IoLink link;
    io::IoBuffer buffer;
    cudaStream_t stream = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;

    // Both commands start with RUN_DIRECTORY KUNLUNXIN_DEVICE HCA GID_INDEX BLOCK_ID.
    // Pass -1 for GID_INDEX when connecting over native InfiniBand.
    void open(char** argv) {
        const std::string dir = argv[1];
        const auto block_id = number<uint64_t>(argv[5]);
        io::ContextOptions options;
        options.gpu = number<int>(argv[2]);
        options.hca = argv[3];
        options.gid_index = number<int>(argv[4]);
        check(io::create_context(options, &context), "create_context");

        io::LinkOptions remote;
        std::ifstream target(dir + "/target.bin", std::ios::binary);
        if (!target.read(reinterpret_cast<char*>(&remote.endpoint), sizeof(remote.endpoint)))
            throw std::runtime_error("Cannot read " + dir + "/target.bin");
        if (mflashkv_endpoint_block_bytes(&remote.endpoint) != kBlockBytes)
            throw std::runtime_error("This example requires a 4096-byte target block");
        mflashkv_endpoint peer{};
        check(io::prepare_link(context, remote, &link, &peer), "prepare_link");
        save(dir + "/peer.bin", &peer, sizeof(peer));
        std::fprintf(stderr, "Connect peer.bin on the target, then press Enter.\n");
        if (std::getchar() == EOF)
            throw std::runtime_error("Missing target connection acknowledgement");
        check(io::activate_link(&link), "activate_link");

        check(cudaMalloc(&page, kBlockBytes));
        check(io::register_buffer(context, page, kBlockBytes, &buffer), "register_buffer");
        check(cudaMalloc(&device, sizeof(Input)));
        input.request = {block_id, buffer.view.address, buffer.view.lkey};
        input.count = 1;
        input.batch = {link.device, {&device->request, &device->count, 1}, &device->result};
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        check(cudaMemcpyAsync(device, &input, sizeof(input), cudaMemcpyHostToDevice, stream));
    }

    template <class Enqueue> void run_graph(Enqueue enqueue) {
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        const int rc = enqueue(&device->batch, stream);
        const auto capture = cudaStreamEndCapture(stream, &graph);
        check(rc, "submit/finish");
        check(capture);
        check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        check(cudaGraphLaunch(exec, stream));
        check(cudaMemcpyAsync(&input.result, &device->result, sizeof(IoStatus), cudaMemcpyDeviceToHost,
                              stream));
        check(cudaStreamSynchronize(stream));
        if (input.result.code != IoCode::Success)
            throw std::runtime_error("I/O failed, IoCode=" + std::to_string(unsigned(input.result.code)));
        // A CQ acknowledgement failure can fault the link after a successful request.
        uint32_t fault = 0;
        check(cudaMemcpy(&fault, &link.device->state.fault, sizeof(fault), cudaMemcpyDeviceToHost));
        if (fault)
            throw std::runtime_error("Link fault after I/O");
    }

    int close(int exit_code) {
        if (exec && cudaGraphExecDestroy(exec) != cudaSuccess)
            exit_code = 1;
        if (graph && cudaGraphDestroy(graph) != cudaSuccess)
            exit_code = 1;
        // Destroy the IBGDA QP and release its registrations before freeing caller memory.
        if (int rc = io::close_context(&context)) {
            std::fprintf(stderr, "close_context: %s\n", std::strerror(-rc));
            return 1;
        }
        if (stream && cudaStreamDestroy(stream) != cudaSuccess)
            exit_code = 1;
        if (device && cudaFree(device) != cudaSuccess)
            exit_code = 1;
        if (page && cudaFree(page) != cudaSuccess)
            exit_code = 1;
        return exit_code;
    }
};
} // namespace example

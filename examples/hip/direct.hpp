#pragma once
#include "mflashkv/hip_direct.hpp"
#include <hip/hip_runtime.h>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>

namespace example {
using namespace mflashkv;
namespace io = mflashkv::hip::direct;

inline void check(int rc, const char* call) {
    if (rc)
        throw std::runtime_error(std::string(call) + ": " + std::strerror(-rc));
}
inline void check(hipError_t rc) {
    if (rc != hipSuccess)
        throw std::runtime_error(hipGetErrorString(rc));
}
inline void save(const std::string& path, const void* data, size_t size) {
    std::ofstream file(path, std::ios::binary);
    file.write(static_cast<const char*>(data), size);
    file.close();
    if (!file)
        throw std::runtime_error("Cannot write " + path);
}

// CONTROLLER names an NVMe controller for rocm-xio's kernel module, or the
// MFlashKV target's device node when that module owns the SSD.
inline void select_controller(io::ContextOptions& options, const char* path) {
    if (!std::strncmp(path, "/dev/mflashkv_target", 20))
        options.target = path;
    else
        options.controller = path;
}

struct Session {
    // Only page is registered for the SSD. The kernels read their metadata from device.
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
    hipStream_t stream = nullptr;

    // Both commands start with GPU CONTROLLER BLOCK_ID.
    void open(char** argv) {
        uint64_t block_id;
        const char* end = argv[3] + std::strlen(argv[3]);
        const auto parsed = std::from_chars(argv[3], end, block_id);
        if (parsed.ec != std::errc{} || parsed.ptr != end)
            throw std::runtime_error("BLOCK_ID must be an unsigned decimal block number");
        io::ContextOptions options;
        options.gpu = std::stoi(argv[1]);
        select_controller(options, argv[2]);
        check(io::create_context(options, &context), "create_context");
        check(io::prepare_link(context, io::LinkOptions{}, &link), "prepare_link");
        check(io::activate_link(&link), "activate_link");

        // Twice the page so a 4 KiB-aligned one lies inside the allocation.
        check(hipMalloc(&page, 2 * kBlockBytes));
        auto* aligned = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(page) + kBlockBytes - 1) &
                                                   ~uintptr_t(kBlockBytes - 1));
        check(io::register_buffer(context, aligned, kBlockBytes, &buffer), "register_buffer");
        check(hipMalloc(&device, sizeof(Input)));
        input.request = {block_id, buffer.view.address, buffer.view.lkey};
        input.count = 1;
        input.batch = {link.device, {&device->request, &device->count, 1}, &device->result};
        check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
        check(hipMemcpyAsync(device, &input, sizeof(input), hipMemcpyHostToDevice, stream));
    }

    void run(Operation op) {
        int rc = io::submit_batches(&device->batch, 1, stream, op);
        if (!rc)
            rc = io::finish_batches(&device->batch, 1, stream);
        check(rc, "submit/finish");
        check(hipMemcpyAsync(&input.result, &device->result, sizeof(IoStatus), hipMemcpyDeviceToHost,
                             stream));
        check(hipStreamSynchronize(stream));
        if (input.result.code != IoCode::Success)
            throw std::runtime_error("I/O failed, IoCode=" + std::to_string(unsigned(input.result.code)));
    }

    int close(int exit_code) {
        // Delete the queue pair and the registration before freeing caller memory.
        if (int rc = io::close_context(&context)) {
            std::fprintf(stderr, "close_context: %s\n", std::strerror(-rc));
            return 1;
        }
        if (stream && hipStreamDestroy(stream) != hipSuccess)
            exit_code = 1;
        if (device && hipFree(device) != hipSuccess)
            exit_code = 1;
        if (page && hipFree(page) != hipSuccess)
            exit_code = 1;
        return exit_code;
    }
};
} // namespace example

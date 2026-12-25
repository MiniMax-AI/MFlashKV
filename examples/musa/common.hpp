#pragma once
#include "mflashkv/musa.hpp"
#include <musa_runtime.h>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>

namespace example {
using namespace mflashkv;
namespace io = mflashkv::musa;

inline void check(int rc, const char* call) {
    if (rc)
        throw std::runtime_error(std::string(call) + ": " + std::strerror(-rc));
}
inline void check(musaError_t rc) {
    if (rc != musaSuccess)
        throw std::runtime_error(musaGetErrorString(rc));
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

template <uint32_t Capacity = 1> struct Session {
    // Only the payload page needs NIC registration on RoCE links.
    struct Input {
        IoRequest requests[Capacity];
        uint32_t count;
        IoStatus results[Capacity];
        IoBatch batch;
    };
    Input input{};
    Input* device = nullptr;
    uint8_t* page_raw = nullptr;
    uint8_t* page = nullptr;
    io::IoContext* context = nullptr;
    io::IoLink link;
    io::IoBuffer buffer;
    musaStream_t stream = nullptr;

    void alloc_payload() {
        // Allocate an extra page so the registered payload buffer is always 4 KiB
        // aligned (required by MUSA DMA-BUF export when peer-memory is absent).
        constexpr size_t bytes = size_t(Capacity) * kBlockBytes;
        check(musaMalloc(&page_raw, bytes + kBlockBytes));
        page = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(page_raw) + kBlockBytes - 1) &
                                          ~uintptr_t(kBlockBytes - 1));
    }

#ifndef MFLASHKV_MUSA_LOCAL_ONLY
    void open_roce(char** argv, bool hbm) {
        const std::string dir = argv[1];
        io::ContextOptions options;
        options.gpu = number<int>(argv[2]);
        options.hca = argv[3];
        options.gid_index = number<int>(argv[4]);
        io::LinkOptions remote;
        remote.target_buffer = hbm ? MFLASHKV_BUFFER_HBM : MFLASHKV_BUFFER_DRAM;
        std::ifstream target(dir + "/target.bin", std::ios::binary);
        if (!target.read(reinterpret_cast<char*>(&remote.endpoint), sizeof(remote.endpoint)) ||
            target.peek() != EOF || target.bad())
            throw std::runtime_error("Cannot read " + dir + "/target.bin");
        if (remote.endpoint.buffer_kind != remote.target_buffer)
            throw std::runtime_error("Unexpected target buffer type (check --hbm and target.bin)");
        check(io::create_context(options, &context), "create_context");
        mflashkv_endpoint peer{};
        check(io::prepare_link(context, remote, &link, &peer), "prepare_link");
        save(dir + "/peer.bin", &peer, sizeof(peer));
        std::fprintf(stderr, "Connect peer.bin on the target, then press Enter.\n");
        if (std::getchar() == EOF)
            throw std::runtime_error("Missing target connection acknowledgement");
        check(io::activate_link(&link), "activate_link");

        alloc_payload();
        constexpr size_t bytes = size_t(Capacity) * kBlockBytes;
        check(io::register_buffer(context, page, bytes, &buffer), "register_buffer");
    }
#endif

    void open(char** argv, bool hbm = false) {
        const auto block_id = number<uint64_t>(argv[5]);
        if (std::strcmp(argv[1], "--local") == 0) {
            io::LocalLinkOptions options;
            options.gpu = number<int>(argv[2]);
            options.index = number<uint32_t>(argv[3]);
            options.qid = number<uint32_t>(argv[4]);
            check(io::open_local_link(options, &link), "open_local_link");
            alloc_payload();
        } else {
#ifdef MFLASHKV_MUSA_LOCAL_ONLY
            (void)hbm;
            throw std::runtime_error("Use --local with the local-only build");
#else
            open_roce(argv, hbm);
#endif
        }
        check(musaMalloc(&device, sizeof(Input)));
        input.requests[0] = {block_id, page, buffer.view.lkey};
        input.count = 1;
        input.batch = {link.device, {device->requests, &device->count, Capacity}, device->results};
        check(musaStreamCreateWithFlags(&stream, musaStreamNonBlocking));
        check(musaMemcpyAsync(device, &input, sizeof(input), musaMemcpyHostToDevice, stream));
    }

    void run(Operation op) {
        check(io::submit_batches(&device->batch, 1, stream, op), "submit_batches");
        check(io::finish_batches(&device->batch, 1, stream), "finish_batches");
        check(musaMemcpyAsync(input.results, device->results, sizeof(input.results), musaMemcpyDeviceToHost,
                              stream));
        check(musaStreamSynchronize(stream));
        check_results();
    }

    void check_results() {
        for (uint32_t slot = 0; slot < input.count; ++slot)
            if (input.results[slot].code != IoCode::Success)
                throw std::runtime_error("I/O failed, slot=" + std::to_string(slot) +
                                         " IoCode=" + std::to_string(unsigned(input.results[slot].code)));
        // The CQ acknowledgement can fail after a successful request.
        uint32_t fault;
        check(musaMemcpy(&fault, &link.device->state.fault, sizeof(fault), musaMemcpyDeviceToHost));
        if (fault)
            throw std::runtime_error("Link fault after I/O");
    }

    int close(int exit_code) {
        int rc = 0;
#ifndef MFLASHKV_MUSA_LOCAL_ONLY
        if (context)
            rc = io::close_context(&context);
        else
#endif
            rc = io::close_link(&link);
        if (rc) {
            std::fprintf(stderr, "close: %s\n", std::strerror(-rc));
            return 1;
        }
        if (stream && musaStreamDestroy(stream) != musaSuccess)
            exit_code = 1;
        if (device && musaFree(device) != musaSuccess)
            exit_code = 1;
        if (page_raw && musaFree(page_raw) != musaSuccess)
            exit_code = 1;
        return exit_code;
    }
};
} // namespace example

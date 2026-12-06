#pragma once
#include "mflashkv/macos.hpp"
#import <Foundation/Foundation.h>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace example {
namespace io = mflashkv::macos;
inline void check(int rc, const char* action) {
    if (rc)
        throw std::runtime_error(std::string(action) + ": " + std::strerror(-rc));
}
inline uint64_t block_number(const char* text) {
    uint64_t block = 0;
    const char* end = text + std::strlen(text);
    const auto parsed = std::from_chars(text, end, block);
    if (parsed.ec != std::errc{} || parsed.ptr != end)
        throw std::runtime_error("BLOCK must be an unsigned decimal block number");
    return block;
}
inline int run(mflashkv::Operation op, int argc, char** argv) {
    using namespace mflashkv;
    if (argc != 4) {
        std::fprintf(stderr, "Usage: %s BACKING_FILE BLOCK %s\n", argv[0],
                     op == Operation::Read ? "OUTPUT_FILE" : "INPUT_FILE");
        return 2;
    }
    // A timeout can leave a worker using result storage. Retain the entire
    // session until finish drains it, including when another operation fails.
    io::IoContext* context = nullptr;
    io::IoLink link;
    io::IoBuffer registration;
    IoStatus status;
    id<MTLBuffer> page = nil;
    int result = 0;
    try {
        const uint64_t block = block_number(argv[2]);
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device)
            throw std::runtime_error("No Metal device available");
        io::ContextOptions options;
        options.device = device;
        check(io::create_context(options, &context), "create context");
        io::LinkOptions file;
        file.path = argv[1];
        file.writable = op == Operation::Write;
        check(io::open_link(context, file, &link), "open backing file");
        page = [device newBufferWithLength:kBlockBytes options:MTLResourceStorageModeShared];
        check(io::register_buffer(context, page, &registration), "register Metal buffer");
        if (op == Operation::Write) {
            std::ifstream input(argv[3], std::ios::binary);
            if (!input.read(static_cast<char*>(page.contents), kBlockBytes) || input.peek() != EOF ||
                input.bad())
                throw std::runtime_error("INPUT_FILE must contain exactly 4096 bytes");
        }
        const uint32_t count = 1;
        const IoRequest request{block, registration.view.address, 0};
        const IoBatch batch{link.device, {&request, &count, 1}, &status};
        check(io::submit_batches(context, &batch, 1, op), "submit");
        check(io::finish_batches(context), "finish");
        if (status.code != IoCode::Success)
            throw std::runtime_error("Block transfer did not complete");
        if (op == Operation::Read) {
            // A fresh output also prevents accidentally truncating the backing file.
            const int fd = ::open(argv[3], O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0600);
            if (fd < 0)
                throw std::runtime_error("Cannot create OUTPUT_FILE (it must not already exist)");
            size_t done = 0;
            int error = 0;
            while (done < kBlockBytes) {
                const ssize_t n = ::write(fd, static_cast<const uint8_t*>(page.contents) + done,
                                          kBlockBytes - done);
                if (n < 0 && errno == EINTR)
                    continue;
                if (n <= 0) {
                    error = n < 0 ? -errno : -EIO;
                    break;
                }
                done += size_t(n);
            }
            if (::close(fd) && !error)
                error = -errno;
            if (error)
                ::unlink(argv[3]);
            check(error, "write output file");
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        result = 1;
    }
    if (context) {
        int rc;
        while ((rc = io::finish_batches(context)) == -ETIMEDOUT)
            std::fprintf(stderr, "Waiting for outstanding file I/O before cleanup\n");
        if (rc)
            result = 1;
        if (io::close_context(&context))
            result = 1;
    }
    return result;
}
} // namespace example

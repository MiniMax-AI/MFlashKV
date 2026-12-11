#pragma once
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>

namespace sample {
inline uint64_t number(const char* text) {
    uint64_t n = 0;
    auto* end = text + strlen(text);
    auto r = std::from_chars(text, end, n);
    if (r.ec != std::errc{} || end != r.ptr)
        throw std::runtime_error("invalid unsigned number");
    return n;
}
inline void check(int rc, const char* name) {
    if (rc)
        throw std::runtime_error(std::string(name) + ": " + std::to_string(rc));
}
inline void read_file(const std::string& path, void* data, size_t bytes) {
    std::ifstream in(path, std::ios::binary);
    if (!in.read(static_cast<char*>(data), bytes) || in.peek() != EOF)
        throw std::runtime_error("wrong size or cannot read " + path);
}
// Private, fresh run directory. Never expose a partially written endpoint.
inline void publish(const std::string& path, const void* data, size_t bytes) {
    auto tmp = path + ".tmp";
    int fd = open(tmp.c_str(), O_CREAT | O_EXCL | O_WRONLY, 0600);
    if (fd < 0)
        throw std::runtime_error("cannot create " + tmp);
    bool ok = write(fd, data, bytes) == ssize_t(bytes);
    if (close(fd) || !ok || link(tmp.c_str(), path.c_str()) || unlink(tmp.c_str()))
        throw std::runtime_error("cannot publish " + path);
}
inline void await(const std::string& path) {
    auto end = std::chrono::steady_clock::now() + std::chrono::seconds(90);
    while (access(path.c_str(), F_OK)) {
        if (errno != ENOENT || std::chrono::steady_clock::now() > end)
            throw std::runtime_error("cannot find " + path);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}
} // namespace sample

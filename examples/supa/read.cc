#include "common.hpp"

#include <array>

using namespace mflashkv;

int main(int argc, char** argv) {
    if (argc != 6 && argc != 7) {
        std::fprintf(stderr, "Usage: read RUN_DIRECTORY GPU HCA GID_INDEX BLOCK_ID [REFERENCE_FILE]\n"
                             "REFERENCE_FILE is an independently captured 4 KiB copy of BLOCK.\n");
        return 2;
    }
    example::Session session;
    int exit_code = 0;
    try {
        std::array<uint8_t, kBlockBytes> expected{};
        const bool compare = argc == 7;
        if (compare) {
            std::ifstream reference(argv[6], std::ios::binary);
            if (!reference.read(reinterpret_cast<char*>(expected.data()), expected.size()) ||
                reference.peek() != std::char_traits<char>::eof())
                throw std::runtime_error("REFERENCE_FILE must contain exactly 4096 bytes");
        }
        session.open(argv);
        session.run_graph([](const IoBatch* batch, Stream stream) {
            const int rc = mflashkv::submit_batches(batch, 1, stream, Operation::Read);
            return rc ? rc : mflashkv::finish_batches(batch, 1, stream);
        });
        std::array<uint8_t, kBlockBytes> block{};
        session.download(block.data(), block.size());
        example::save(std::string(argv[1]) + "/block.bin", block.data(), block.size());
        if (compare) {
            if (block != expected)
                throw std::runtime_error("Read failed the 4 KiB reference comparison");
            std::fprintf(stderr, "PASS: GPU NVMe Read matched the 4 KiB reference\n");
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        exit_code = 1;
    }
    return session.close(exit_code);
}

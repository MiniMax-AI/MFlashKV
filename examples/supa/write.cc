#include "common.hpp"

#include <array>

using namespace mflashkv;

// This overwrites a raw block. Verify its contents independently after
// stopping the target and restoring the native NVMe driver.
int main(int argc, char** argv) {
    if (argc != 7) {
        std::fprintf(stderr, "Usage: write RUN_DIRECTORY GPU HCA GID_INDEX BLOCK_ID INPUT_FILE\n"
                             "INPUT_FILE is the 4 KiB pattern to write. This overwrites BLOCK; "
                             "use only a dedicated offline test SSD.\n");
        return 2;
    }
    std::array<uint8_t, kBlockBytes> block{};
    example::Session session;
    int exit_code = 0;
    try {
        // Validate the payload before the interactive endpoint exchange.
        std::ifstream source(argv[6], std::ios::binary);
        if (!source)
            throw std::runtime_error("Cannot open " + std::string(argv[6]));
        if (!source.read(reinterpret_cast<char*>(block.data()), block.size()) ||
            source.peek() != std::char_traits<char>::eof() || source.bad())
            throw std::runtime_error("INPUT_FILE must contain exactly 4096 bytes");
        session.open(argv);
        session.upload(block.data(), block.size());
        session.run_graph([](const IoBatch* batch, Stream stream) {
            const int rc = mflashkv::submit_batches(batch, 1, stream, Operation::Write);
            return rc ? rc : mflashkv::finish_batches(batch, 1, stream);
        });
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        exit_code = 1;
    }
    exit_code = session.close(exit_code);
    if (!exit_code)
        std::fprintf(stderr, "GPU NVMe Write completed; independent SSD readback required\n");
    return exit_code;
}

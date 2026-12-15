#include "common.hpp"

using namespace mflashkv;

int main(int argc, char** argv) {
    const bool local = argc == 7 && !std::strcmp(argv[1], "--local");
    if (argc != 6 && !local) {
        std::fprintf(stderr, "Usage: write RUN_DIRECTORY GPU HCA BLOCK_ID INPUT_FILE\n"
                             "       write --local GPU INDEX QID BLOCK_ID INPUT_FILE\n");
        return 2;
    }
    example::Session session;
    uint8_t block[kBlockBytes];
    int exit_code = 0;
    try {
        const char* input = argv[local ? 6 : 5];
        std::ifstream source(input, std::ios::binary);
        if (!source)
            throw std::runtime_error(std::string("Cannot open ") + input);
        if (!source.read(reinterpret_cast<char*>(block), sizeof(block)) || source.peek() != EOF ||
            source.bad())
            throw std::runtime_error("INPUT_FILE must contain exactly 4096 bytes");

        if (local)
            session.open_local(argv);
        else
            session.open(argv);
        example::check(
            hipMemcpyAsync(session.page, block, sizeof(block), hipMemcpyHostToDevice, session.stream));
        session.run(Operation::Write);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        exit_code = 1;
    }
    return session.close(exit_code);
}

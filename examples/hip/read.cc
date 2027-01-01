#include "common.hpp"

using namespace mflashkv;

int main(int argc, char** argv) {
    const bool local = argc > 1 && !std::strcmp(argv[1], "--local");
    if (argc != (local ? 7 : 5)) {
        std::fprintf(stderr, "Usage: read RUN_DIRECTORY GPU HCA BLOCK_ID\n"
                             "       read --local GPU INDEX QID BLOCK_ID OUTPUT_FILE\n");
        return 2;
    }
    example::Session session;
    int exit_code = 0;
    try {
        session.open(argv, local);
        session.run(Operation::Read);

        uint8_t block[kBlockBytes];
        example::check(hipMemcpy(block, session.page, sizeof(block), hipMemcpyDeviceToHost));
        example::save(local ? std::string(argv[6]) : std::string(argv[1]) + "/block.bin", block,
                      sizeof(block));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        exit_code = 1;
    }
    return session.close(exit_code);
}

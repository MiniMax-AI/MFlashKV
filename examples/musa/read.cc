#include "common.hpp"

using namespace mflashkv;

int main(int argc, char** argv) {
    const bool local = argc > 1 && std::strcmp(argv[1], "--local") == 0;
    const bool hbm = !local && argc == 7 && std::strcmp(argv[6], "--hbm") == 0;
    if ((local && argc != 7) || (!local && argc != 6 && !hbm)) {
        std::fprintf(stderr, "Usage: read RUN_DIRECTORY GPU HCA GID_INDEX BLOCK_ID [--hbm]\n"
                             "       read --local GPU INDEX QID BLOCK_ID OUTPUT_FILE\n");
        return 2;
    }
    example::Session session;
    int exit_code = 0;
    try {
        session.open(argv, hbm);
        session.run(Operation::Read);

        uint8_t block[kBlockBytes];
        example::check(musaMemcpy(block, session.page, sizeof(block), musaMemcpyDeviceToHost));
        example::save(local ? argv[6] : std::string(argv[1]) + "/block.bin", block, sizeof(block));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        exit_code = 1;
    }
    return session.close(exit_code);
}

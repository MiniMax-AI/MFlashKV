#include "direct.hpp"

using namespace mflashkv;

int main(int argc, char** argv) {
    if (argc != 5) {
        std::fprintf(stderr, "Usage: direct_read GPU CONTROLLER BLOCK_ID OUTPUT_FILE\n");
        return 2;
    }
    example::Session session;
    int exit_code = 0;
    try {
        session.open(argv);
        session.run(Operation::Read);

        uint8_t block[kBlockBytes];
        example::check(hipMemcpy(block, session.buffer.view.address, sizeof(block), hipMemcpyDeviceToHost));
        example::save(argv[4], block, sizeof(block));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        exit_code = 1;
    }
    return session.close(exit_code);
}

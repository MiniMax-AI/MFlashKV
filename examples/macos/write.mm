#include "common.hpp"
int main(int argc, char** argv) {
    @autoreleasepool {
        return example::run(mflashkv::Operation::Write, argc, argv);
    }
}

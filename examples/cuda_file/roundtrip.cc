#include <mflashkv/cuda_file.hpp>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

static void check(bool success, const char* where) {
    if (!success) { fprintf(stderr, "failed: %s\n", where); std::exit(1); }
}

int main(int argc, char** argv) {
    if (argc != 2) { fprintf(stderr, "pass a new scratch filename\n"); return 2; }
    FILE* fp = fopen(argv[1], "w+bx");
    check(fp != nullptr, "create exclusive scratch file");
#ifdef _WIN32
    intptr_t handle = _get_osfhandle(_fileno(fp));
#else
    intptr_t handle = fileno(fp);
#endif
    int dev = 0;
    check(cudaGetDevice(&dev) == cudaSuccess, "get GPU");
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, dev) == cudaSuccess, "device properties");
    MFlashKVFile* file = nullptr;
    check(mflashkv_file_open(handle, dev, 4096, &file) == 0, "open file backend");
    constexpr uint32_t n = 256, page = mflashkv::kBlockBytes;
    std::vector<uint8_t> expected(n * page), actual(n * page);
    for (size_t i = 0; i < expected.size(); ++i)
        expected[i] = uint8_t((i * 31 + i / page * 7) % 251);
    uint8_t* gpu = nullptr;
    check(cudaMalloc(reinterpret_cast<void**>(&gpu), actual.size()) == cudaSuccess, "allocate GPU payload");
    cudaStream_t stream{};
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess, "create stream");
    check(cudaMemcpyAsync(gpu, expected.data(), expected.size(), cudaMemcpyHostToDevice, stream) == cudaSuccess,
          "enqueue source payload");
    std::vector<mflashkv::IoRequest> req(n);
    std::vector<mflashkv::IoStatus> status(n);
    for (uint32_t i = 0; i < n; ++i) req[i] = {uint64_t((i * 37) % n), gpu + i * page, 0};
    check(mflashkv_file_batch(file, mflashkv::Operation::Write, req.data(), status.data(), n, stream) == 0,
          "write shuffled blocks");
    // Check backing offsets independently of the read path.
    check(fseek(fp, 0, SEEK_SET) == 0, "seek to first file block");
    check(fread(actual.data(), 1, actual.size(), fp) == actual.size(), "read backing file");
    for (uint32_t i = 0; i < n; ++i) {
        check(memcmp(actual.data() + req[i].block_id * page, expected.data() + i * page, page) == 0,
              "logical block mapped to requested file offset");
    }
    check(cudaMemsetAsync(gpu, 0, actual.size(), stream) == cudaSuccess, "clear GPU payload");
    check(mflashkv_file_batch(file, mflashkv::Operation::Read, req.data(), status.data(), n, stream) == 0,
          "read shuffled blocks");
    for (const auto& s : status) check(s.code == mflashkv::IoCode::Success, "block completion");
    check(cudaMemcpy(actual.data(), gpu, actual.size(), cudaMemcpyDeviceToHost) == cudaSuccess, "copy result");
    check(actual == expected, "all GPU bytes restored");

    // More than one transfer window, sub-block updates, repeated slots, and masked input.
    constexpr uint32_t row = 1024;
    std::vector<int64_t> ids{1, 3, -1, 0, 3, 4, 5, 6, 7};
    check(mflashkv_file_rows(file, mflashkv::Operation::Write, ids.data(), uint32_t(ids.size()), row,
                            gpu, stream) == 0, "update packed rows");
    std::vector<int64_t> pick{3, 1, 0, 7, 5};
    check(mflashkv_file_rows(file, mflashkv::Operation::Read, pick.data(), uint32_t(pick.size()), row,
                            gpu, stream) == 0, "restore selected rows");
    check(cudaMemcpy(actual.data(), gpu, pick.size()*row, cudaMemcpyDeviceToHost) == cudaSuccess, "verify rows");
    const unsigned source[] = {4, 0, 3, 8, 6};
    for (size_t i = 0; i < pick.size(); ++i)
        check(memcmp(&actual[i*row], &expected[source[i]*row], row) == 0, "overwritten row content");
    req[1].block_id = n + 5;
    check(mflashkv_file_batch(file, mflashkv::Operation::Read, req.data(), status.data(), 3, stream) < 0,
          "read past EOF fails");
    check(status[0].code == mflashkv::IoCode::Success && status[1].code == mflashkv::IoCode::TransportError
          && status[2].code == mflashkv::IoCode::NotCompleted, "partial batch status");
    check(mflashkv_file_close(file) == 0 && fclose(fp) == 0, "close files");
    check(cudaStreamDestroy(stream) == cudaSuccess && cudaFree(gpu) == cudaSuccess, "release CUDA resources");
    check(std::remove(argv[1]) == 0, "remove scratch");
    printf("PASS %s SM%d%d: 256 shuffled 4KiB GPU blocks; packed-row overwrite, padding and partial failure\n",
           prop.name, prop.major, prop.minor);
}

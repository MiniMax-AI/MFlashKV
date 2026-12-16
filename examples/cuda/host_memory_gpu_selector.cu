// Verify that a captured graph can generate host-DRAM requests on the GPU.
#include "common.hpp"
#include <cstdlib>
#include <vector>

using namespace mflashkv;
using example::check;
namespace io = mflashkv::cuda;
constexpr uint32_t blocks = 16384;
constexpr uint32_t capacity = 512;
constexpr uint32_t words = kBlockBytes / sizeof(uint32_t);

__host__ __device__ uint32_t selected(uint32_t epoch, uint32_t i) {
    return (epoch * 541u + i * 1031u) & (blocks - 1);
}
__host__ __device__ uint32_t count_for(uint32_t epoch) {
    switch (epoch % 5) {
        case 0: return 0; case 1: return 1; case 2: return 8;
        case 3: return 64; default: return capacity;
    }
}
__global__ void select_requests(uint32_t* epoch, uint32_t* count,
                                IoRequest* requests, uint8_t* out) {
    __shared__ uint32_t step;
    if (!threadIdx.x) {
        step = ++*epoch;
        *count = count_for(step);
    }
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < *count; i += blockDim.x)
        requests[i] = {selected(step, i), out + size_t(i) * kBlockBytes, 0};
}

int main() try {
    constexpr uint32_t rounds = 1000;
    constexpr size_t bytes = size_t(blocks) * kBlockBytes;
    constexpr size_t capacity_bytes = size_t(capacity) * kBlockBytes;
    check(cudaSetDevice(0));
    auto* ram = static_cast<uint32_t*>(std::aligned_alloc(kBlockBytes, bytes));
    if (!ram) throw std::runtime_error("host allocation failed");
    for (uint32_t i = 0; i < blocks * words; ++i) ram[i] = i;
    io::IoLink link{};
    io::HostMemoryLinkOptions options{};
    options.address = ram;
    options.block_count = blocks;
    check(io::open_host_memory_link(options, &link), "open_host_memory_link");

    uint32_t *epoch, *count;
    IoRequest* requests;
    IoStatus* results;
    uint8_t* out;
    IoBatch* device_batch;
    check(cudaMalloc(&epoch, sizeof(*epoch)));
    check(cudaMalloc(&count, sizeof(*count)));
    check(cudaMalloc(&requests, capacity * sizeof(*requests)));
    check(cudaMalloc(&results, capacity * sizeof(*results)));
    check(cudaMalloc(&out, capacity_bytes));
    check(cudaMalloc(&device_batch, sizeof(*device_batch)));
    check(cudaMemset(epoch, 0, sizeof(*epoch)));
    IoBatch host_batch{link.device, {requests, count, capacity}, results};
    check(cudaMemcpy(device_batch, &host_batch, sizeof(host_batch), cudaMemcpyHostToDevice));

    cudaStream_t stream;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cudaDeviceSynchronize());
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    check(cudaMemsetAsync(out, 0xff, capacity_bytes, stream));
    select_requests<<<1, 128, 0, stream>>>(epoch, count, requests, out);
    check(cudaGetLastError());
    check(io::submit_batches(device_batch, 1, stream, Operation::Read), "submit");
    check(io::finish_batches(device_batch, 1, stream), "finish");
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&exec, graph, 0));

    uint64_t checked = 0;
    std::vector<uint32_t> pages(capacity * words);
    std::vector<IoStatus> status(capacity);
    for (uint32_t t = 1; t <= rounds; ++t) {
        check(cudaGraphLaunch(exec, stream));
        check(cudaStreamSynchronize(stream));
        uint32_t actual_epoch = 0, actual_count = 0;
        check(cudaMemcpy(&actual_epoch, epoch, sizeof(actual_epoch), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(&actual_count, count, sizeof(actual_count), cudaMemcpyDeviceToHost));
        const auto n = count_for(t);
        if (actual_epoch != t || actual_count != n) throw std::runtime_error("wrong GPU epoch or count");
        check(cudaMemcpy(status.data(), results, n * sizeof(IoStatus), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(pages.data(), out, capacity_bytes, cudaMemcpyDeviceToHost));
        for (uint32_t i = 0; i < capacity; ++i) {
            if (i < n && status[i].code != IoCode::Success) throw std::runtime_error("request did not finish successfully");
            for (uint32_t j = 0; j < words; ++j) {
                const auto expected = i < n ? selected(t, i) * words + j : 0xffffffffu;
                if (pages[i * words + j] != expected)
                    throw std::runtime_error("page mismatch: replay=" + std::to_string(t) + " slot=" + std::to_string(i));
            }
        }
        checked += n;
    }
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
    check(io::close_link(&link), "close_link");
    check(cudaFree(device_batch)); check(cudaFree(out)); check(cudaFree(results));
    check(cudaFree(requests)); check(cudaFree(count)); check(cudaFree(epoch));
    check(cudaStreamDestroy(stream));
    std::free(ram);
    std::printf("PASS: %u replays, %llu selected pages; counts 0/1/8/64/512; all active and untouched slots validated\n",
                rounds, static_cast<unsigned long long>(checked));
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}

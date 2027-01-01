// nvcc -std=c++17 -O3 -arch=sm_90 -I../../include lru.cu test_single_cta.cu -o test_single_cta
#include <mflashkv/lru.hpp>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <iterator>
#include <cstdlib>
#include <numeric>
#include <vector>

using namespace mflashkv;

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

static void replay(int slots) {
    constexpr int width = 513;
    const int counts[] = {0, 1, 31, 32, 33, 256, 511, 512, 0, 512, 513, 257, 512, 1, 513};
    const int num_keys = slots + width * int(std::size(counts));
    PureLRU* pool = nullptr;
    check(create_lru(&pool, num_keys, slots));
    std::vector<int> order(slots), location(num_keys, -1), resident(slots);
    std::iota(order.begin(), order.end(), 0);
    std::iota(location.begin(), location.begin() + slots, 0);
    resident = order;
    check(seed_lru(pool, order.data(), slots));

    int *keys, *count, *result, *evicted;
    bool* misses;
    check(cudaMallocManaged(&keys, width * sizeof(int)));
    check(cudaMallocManaged(&count, sizeof(int)));
    check(cudaMallocManaged(&result, width * sizeof(int)));
    check(cudaMallocManaged(&evicted, width * sizeof(int)));
    check(cudaMallocManaged(&misses, width * sizeof(bool)));

    *count = 0;
    // Alternate captured launch bounds on the same pool. Only the device count changes within a graph.
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cudaGraphExec_t exec[2];
    for (int i = 0; i < 2; ++i) {
        cudaGraph_t graph;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        check(access_lru(pool, keys, count, 512 + i, result, misses, evicted, stream));
        check(cudaStreamEndCapture(stream, &graph));
        check(cudaGraphInstantiateWithFlags(&exec[i], graph, 0));
        check(cudaGraphDestroy(graph));
    }

    std::vector<int> candidate(slots, -1);
    for (int step = 0; step < int(std::size(counts)); ++step) {
        const int n = counts[step];
        *count = n;
        std::fill_n(result, width, -1);
        // Request only hits in the oldest n slots and brand-new keys. Those n slots must be
        // returned exactly once, regardless of how the GPU assigns concurrent misses.
        for (int i = 0; i < n; ++i) {
            const int old = order[i];
            candidate[location[old]] = step;
            const bool hit = step % 4 == 0 || (step % 4 != 1 && i % 3 == 0);
            keys[i] = hit ? old : slots + width * step + i;
        }
        check(cudaGraphLaunch(exec[n == width || step % 3 == 0], stream));
        check(cudaStreamSynchronize(stream));
        for (int i = 0; i < n; ++i) {
            const int s = result[i], key = keys[i];
            const bool miss = location[key] == -1;
            if (s < 0 || s >= slots || candidate[s] != step || misses[i] != miss ||
                (!miss && location[key] != s) || evicted[i] != (miss ? resident[s] : -1))
                std::abort();
            candidate[s] = -1;
        }
        for (int i = 0; i < n; ++i) {
            const int s = result[i], key = keys[i];
            location[resident[s]] = -1;
            location[key] = s;
            resident[s] = key;
        }
        for (int i = n; i < width; ++i)
            if (result[i] != -1)
                std::abort();
        order.erase(order.begin(), order.begin() + n);
        order.insert(order.end(), keys, keys + n);
    }
    for (auto instance : exec)
        check(cudaGraphExecDestroy(instance));
    check(cudaStreamDestroy(stream));
    check(destroy_lru(pool));
    check(cudaFree(keys));
    check(cudaFree(count));
    check(cudaFree(result));
    check(cudaFree(evicted));
    check(cudaFree(misses));
}

int main() {
    // The descriptor count alone changes the launch from one block to two.
    for (int slots : {513, 64 * 256, 1022 * 256, 1022 * 256 + 1})
        replay(slots);
}

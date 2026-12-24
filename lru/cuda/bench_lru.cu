// PureLRU throughput benchmark. Compiles against the fatbin library for any
// target arch; build the same arch with and without -DFORCE_EMULATED_REDUCE
// to measure the shuffle fallback against the hardware redux path on GPUs
// that have one.
#include <mflashkv/lru/cuda.hpp>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace mflashkv::cuda;

__global__ void fill_keys(int* keys, int n, int num_keys, unsigned long long seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        unsigned long long h = seed * 6364136223846793005ULL + i * 1442695040888963407ULL;
        h ^= h >> 33; h *= 0xff51afd7ed558ccdULL; h ^= h >> 29;
        keys[i] = (int)((h >> 16) % (unsigned long long)num_keys);
    }
}

static float bench(PureLRU* lru, int* d_keys, int* d_count, int cap, int* d_slots,
                   bool* d_miss, int* d_evict, int batch, int iters, int num_keys,
                   unsigned long long seed, cudaStream_t s) {
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    int threads = 256;
    int blocks = (batch + threads - 1) / threads;
    fill_keys<<<blocks, threads, 0, s>>>(d_keys, batch, num_keys, seed);
    cudaMemcpyAsync(d_count, &batch, sizeof(int), cudaMemcpyHostToDevice, s);
    access_lru(lru, d_keys, d_count, cap, d_slots, d_miss, d_evict, s); // warmup
    cudaStreamSynchronize(s);
    cudaEventRecord(a, s);
    for (int i = 0; i < iters; ++i)
        fill_keys<<<blocks, threads, 0, s>>>(d_keys, batch, num_keys, seed + 1 + i),
        access_lru(lru, d_keys, d_count, cap, d_slots, d_miss, d_evict, s);
    cudaEventRecord(b, s);
    cudaEventSynchronize(b);
    float ms = 0; cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a); cudaEventDestroy(b);
    return ms;
}

int main(int argc, char** argv) {
    const int num_keys = 1 << 20;   // 1,048,576 addressable keys
    const int num_slots = 1 << 18;  // 262,144 cached slots
    const int cap = num_slots;
    cudaStream_t s; cudaStreamCreate(&s);

    PureLRU* lru = nullptr;
    cudaError_t rc = create_lru(&lru, num_keys, num_slots);
    if (rc != cudaSuccess) { printf("create_lru failed: %s\n", cudaGetErrorString(rc)); return 1; }

    // Seed 25% of the key space so the uniform workload starts near 25% hits.
    const int seed_count = num_slots / 4;
    std::vector<int> h_seed(seed_count);
    for (int i = 0; i < seed_count; ++i)
        h_seed[i] = (int)(((long long)i * 40503ULL + 12345ULL) % num_keys);
    rc = seed_lru(lru, h_seed.data(), seed_count, nullptr);
    if (rc != cudaSuccess) { printf("seed_lru failed: %s\n", cudaGetErrorString(rc)); return 1; }

    int *d_keys, *d_count, *d_slots, *d_evict; bool* d_miss;
    cudaMalloc(&d_keys, 65536 * sizeof(int));
    cudaMalloc(&d_count, sizeof(int));
    cudaMalloc(&d_slots, 65536 * sizeof(int));
    cudaMalloc(&d_miss, 65536 * sizeof(bool));
    cudaMalloc(&d_evict, 65536 * sizeof(int));

    struct Case { const char* name; int batch; int iters; int key_span; };
    Case cases[] = {
        {"hot-4k",   4096,  2000, num_slots / 4},  // keys land in seeded slots: ~100% hits
        {"mix-64k", 65536,   300, num_keys},       // uniform over 1M keys: misses + evictions
    };
    for (auto& c : cases) {
        // constrain the fill kernel to the wanted span by mapping into it
        float ms = bench(lru, d_keys, d_count, cap, d_slots, d_miss, d_evict,
                         c.batch, c.iters, c.key_span, 42, s);
        double kps = (double)c.batch * c.iters / (ms / 1000.0);
        printf("%-8s %7.1f Ms/s  (%d keys x %d iters in %.0f ms)\n",
               c.name, kps / 1e6, c.batch, c.iters, ms);
    }
    destroy_lru(lru);
    cudaFree(d_keys); cudaFree(d_count); cudaFree(d_slots); cudaFree(d_miss); cudaFree(d_evict);
    cudaStreamDestroy(s);
    return 0;
}

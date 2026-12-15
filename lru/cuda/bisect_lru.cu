// Stage-by-stage hang bisect for PureLRU at various pool sizes.
#include <ctime>
#include <mflashkv/lru/cuda.hpp>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace mflashkv::cuda;

int main(int argc, char** argv) {
    int num_keys = argc > 1 ? atoi(argv[1]) : 1048576;
    int num_slots = argc > 2 ? atoi(argv[2]) : 262144;
    int batch = argc > 3 ? atoi(argv[3]) : 4096;
    int seed_count = num_slots / 4;
    cudaStream_t s; cudaStreamCreate(&s);

    fflush(stdout);
    PureLRU* lru = nullptr;
    cudaError_t rc = create_lru(&lru, num_keys, num_slots);
    printf("create(%d,%d) rc=%d %s\n", num_keys, num_slots, rc, cudaGetErrorString(cudaGetLastError())); fflush(stdout);

    std::vector<int> h_seed(seed_count);
    for (int i = 0; i < seed_count; ++i)
        h_seed[i] = (int)(((long long)i * 40503ULL + 12345ULL) % num_keys);
    rc = seed_lru(lru, h_seed.data(), seed_count, nullptr);
    printf("seed(%d) rc=%d %s\n", seed_count, rc, cudaGetErrorString(cudaGetLastError())); fflush(stdout);

    int *d_keys, *d_count, *d_slots, *d_evict; bool* d_miss;
    cudaMalloc(&d_keys, batch * sizeof(int));
    cudaMalloc(&d_count, sizeof(int));
    cudaMalloc(&d_slots, batch * sizeof(int));
    cudaMalloc(&d_miss, batch * sizeof(bool));
    cudaMalloc(&d_evict, batch * sizeof(int));
    cudaMemcpy(d_count, &batch, sizeof(int), cudaMemcpyHostToDevice);
    // simple deterministic keys
    std::vector<int> h_keys(batch);
    for (int i = 0; i < batch; ++i) h_keys[i] = (i * 2654435761u) % num_keys;
    cudaMemcpy(d_keys, h_keys.data(), batch * sizeof(int), cudaMemcpyHostToDevice);
    printf("launching access...\n"); fflush(stdout);

    rc = access_lru(lru, d_keys, d_count, num_slots, d_slots, d_miss, d_evict, s);
    cudaError_t sync = cudaStreamSynchronize(s);
    printf("access rc=%d sync=%d %s\n", rc, sync, cudaGetErrorString(sync)); fflush(stdout);

    int iters = argc > 4 ? atoi(argv[4]) : 0;
    int refresh = argc > 5 ? atoi(argv[5]) : 0;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < iters; ++i) {
        if (refresh) {
            for (int j = 0; j < batch; ++j) {
                unsigned long long h = (unsigned long long)(i + 1) * 6364136223846793005ULL + j * 1442695040888963407ULL;
                h ^= h >> 33; h *= 0xff51afd7ed558ccdULL; h ^= h >> 29;
                h_keys[j] = (int)((h >> 16) % (unsigned long long)num_keys);
            }
            cudaMemcpyAsync(d_keys, h_keys.data(), batch * sizeof(int), cudaMemcpyHostToDevice, s);
        }
        rc = access_lru(lru, d_keys, d_count, num_slots, d_slots, d_miss, d_evict, s);
        if (rc != cudaSuccess) { printf("iter %d rc=%d\n", i, rc); fflush(stdout); break; }
    }
    sync = cudaStreamSynchronize(s);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    printf("%d iters x %d keys in %.3f s = %.2f M keys/s (final sync=%d %s)\n",
           iters, batch, sec, (double)iters * batch / sec / 1e6, sync, cudaGetErrorString(sync)); fflush(stdout);

    destroy_lru(lru);
    return 0;
}

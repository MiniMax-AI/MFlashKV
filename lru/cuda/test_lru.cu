#include <mflashkv/lru/cuda.hpp>
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>

using namespace mflashkv::cuda;

int main() {
    PureLRU* lru = nullptr;
    cudaError_t rc = create_lru(&lru, 64, 16);
    if (rc != cudaSuccess) { printf("create failed: %s\n", cudaGetErrorString(rc)); return 1; }
    std::vector<int> seed(16);
    for (int i = 0; i < 16; ++i) seed[i] = i;   // key i lives in slot i, oldest first
    rc = seed_lru(lru, seed.data(), 16, nullptr);
    if (rc != cudaSuccess) { printf("seed failed: %s\n", cudaGetErrorString(rc)); return 1; }

    const int n = 4;
    // 0 hits slot 0; 16 misses -> oldest unreferenced slot 1 (evicts key 1);
    // 17 misses -> slot 2 (evicts key 2); 0 hits slot 0 again.
    int keys[n] = {0, 16, 17, 0};
    int expect_slots[n] = {0, 1, 2, 0};
    bool expect_miss[n] = {false, true, true, false};
    int expect_evict[n] = {-1, 1, 2, -1};

    int *d_keys, *d_count, *d_slots, *d_evict; bool* d_miss;
    cudaMalloc(&d_keys, n * sizeof(int));
    cudaMalloc(&d_count, sizeof(int));
    cudaMalloc(&d_slots, n * sizeof(int));
    cudaMalloc(&d_miss, n * sizeof(bool));
    cudaMalloc(&d_evict, n * sizeof(int));
    cudaMemcpy(d_keys, keys, n * sizeof(int), cudaMemcpyHostToDevice);
    int count = n;
    cudaMemcpy(d_count, &count, sizeof(int), cudaMemcpyHostToDevice);

    rc = access_lru(lru, d_keys, d_count, 16, d_slots, d_miss, d_evict, 0);
    if (rc != cudaSuccess) { printf("access failed: %s\n", cudaGetErrorString(rc)); return 1; }
    int slots[n], evict[n]; bool miss[n];
    cudaMemcpy(slots, d_slots, n * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(miss, d_miss, n * sizeof(bool), cudaMemcpyDeviceToHost);
    cudaMemcpy(evict, d_evict, n * sizeof(int), cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();

    int fails = 0;
    for (int i = 0; i < n; ++i) {
        bool ok = slots[i] == expect_slots[i] && miss[i] == expect_miss[i] && evict[i] == expect_evict[i];
        printf("key=%2d slot=%2d miss=%d evicted=%2d  expect slot=%2d miss=%d evicted=%2d  %s\n",
               keys[i], slots[i], miss[i], evict[i], expect_slots[i], expect_miss[i], expect_evict[i],
               ok ? "ok" : "MISMATCH");
        if (!ok) ++fails;
    }
    destroy_lru(lru);
    printf(fails ? "FAIL (%d)\n" : "PASS\n", fails);
    return fails ? 1 : 0;
}

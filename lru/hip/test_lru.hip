// Randomized check of PureLRU against a host model, plus an optional latency sweep.
#include <mflashkv/lru/hip.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace mflashkv::hip;

#define HIP(x)                                                                                     \
    do {                                                                                           \
        hipError_t e_ = (x);                                                                       \
        if (e_ != hipSuccess) {                                                                    \
            fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_));      \
            exit(2);                                                                               \
        }                                                                                          \
    } while (0)

namespace {

struct Model {
    int slots;
    std::vector<int> order;    // slots, least to most recently used
    std::vector<int> slot_key; // key held by each slot, -1 if empty
    std::vector<int> where;    // slot of each key, -1 if absent

    Model(int keys, int slots_) : slots(slots_), order(slots_), slot_key(slots_, -1), where(keys, -1) {
        std::iota(order.begin(), order.end(), 0);
    }
    void seed(const std::vector<int>& keys) {
        std::fill(slot_key.begin(), slot_key.end(), -1);
        std::fill(where.begin(), where.end(), -1);
        const int count = int(keys.size());
        for (int i = 0; i < count; ++i) {
            slot_key[i] = keys[i];
            where[keys[i]] = i;
        }
        for (int i = 0; i < slots; ++i)
            order[i] = (i + count) % slots;
    }
};

int failures = 0;
#define EXPECT(c, ...)                                                                             \
    do {                                                                                           \
        if (!(c)) {                                                                                \
            if (failures++ < 10) {                                                                 \
                fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                               \
                fprintf(stderr, __VA_ARGS__);                                                      \
                fprintf(stderr, "\n");                                                             \
            }                                                                                      \
        }                                                                                          \
    } while (0)

struct Buffers {
    int *keys, *count, *slots, *evicted;
    bool* misses;
    explicit Buffers(int cap) {
        HIP(hipMalloc(&keys, cap * sizeof(int)));
        HIP(hipMalloc(&count, sizeof(int)));
        HIP(hipMalloc(&slots, cap * sizeof(int)));
        HIP(hipMalloc(&evicted, cap * sizeof(int)));
        HIP(hipMalloc(&misses, cap));
    }
    ~Buffers() {
        (void)hipFree(keys);
        (void)hipFree(count);
        (void)hipFree(slots);
        (void)hipFree(evicted);
        (void)hipFree(misses);
    }
};

// Run one batch and check every documented property against the model.
void run_batch(PureLRU* lru, Model& m, Buffers& b, const std::vector<int>& keys, int cap, const char* tag) {
    const int n = int(keys.size());
    if (n)
        HIP(hipMemcpy(b.keys, keys.data(), n * sizeof(int), hipMemcpyHostToDevice));
    HIP(hipMemcpy(b.count, &n, sizeof n, hipMemcpyHostToDevice));
    HIP(access_lru(lru, b.keys, b.count, cap, b.slots, b.misses, b.evicted, nullptr));
    HIP(hipDeviceSynchronize());
    std::vector<int> slots(n), evicted(n);
    std::vector<char> miss(n);
    if (n) {
        HIP(hipMemcpy(slots.data(), b.slots, n * sizeof(int), hipMemcpyDeviceToHost));
        HIP(hipMemcpy(evicted.data(), b.evicted, n * sizeof(int), hipMemcpyDeviceToHost));
        HIP(hipMemcpy(miss.data(), b.misses, n, hipMemcpyDeviceToHost));
    }

    std::vector<char> hit_slot(m.slots, 0), used(m.slots, 0);
    int misses = 0;
    for (int i = 0; i < n; ++i) {
        const int was = m.where[keys[i]];
        EXPECT(miss[i] == (was < 0), "%s: key %d miss flag %d, expected %d", tag, keys[i], int(miss[i]),
               was < 0);
        if (was >= 0) {
            hit_slot[was] = 1;
            EXPECT(slots[i] == was, "%s: hit key %d moved from slot %d to %d", tag, keys[i], was, slots[i]);
        } else
            ++misses;
    }
    std::vector<int> rest;
    rest.reserve(m.slots);
    for (int s : m.order)
        if (!hit_slot[s])
            rest.push_back(s);
    std::vector<char> victim(m.slots, 0);
    for (int i = 0; i < misses; ++i)
        victim[rest[i]] = 1;
    for (int i = 0; i < n; ++i) {
        if (slots[i] < 0 || slots[i] >= m.slots) {
            EXPECT(false, "%s: slot %d out of range", tag, slots[i]);
            continue;
        }
        EXPECT(!used[slots[i]], "%s: slot %d assigned twice", tag, slots[i]);
        used[slots[i]] = 1;
        if (miss[i]) {
            EXPECT(victim[slots[i]], "%s: miss key %d took slot %d, not among the %d oldest", tag, keys[i],
                   slots[i], misses);
            EXPECT(evicted[i] == m.slot_key[slots[i]], "%s: evicted %d, expected %d", tag, evicted[i],
                   m.slot_key[slots[i]]);
        } else {
            EXPECT(evicted[i] == -1, "%s: hit reports evicted key %d", tag, evicted[i]);
        }
    }
    // Advance the model with the slots the device actually chose.
    for (int i = 0; i < n; ++i) {
        if (miss[i]) {
            const int old = m.slot_key[slots[i]];
            if (old >= 0)
                m.where[old] = -1;
            m.slot_key[slots[i]] = keys[i];
        }
    }
    std::vector<int> order(rest.begin() + misses, rest.end());
    for (int i = 0; i < n; ++i) {
        m.where[keys[i]] = slots[i];
        order.push_back(slots[i]);
    }
    m.order.swap(order);

    // The directory must match the model for every key.
    static std::vector<int2> dir;
    dir.resize(m.where.size());
    HIP(hipMemcpy(dir.data(), lru_view(lru).directory, dir.size() * sizeof(int2), hipMemcpyDeviceToHost));
    long bad = 0;
    for (size_t k = 0; k < dir.size(); ++k)
        bad += dir[k].y != m.where[k];
    EXPECT(bad == 0, "%s: %ld directory entries differ", tag, bad);
}

std::vector<int> pick(std::mt19937& rng, int key_space, int n) {
    std::vector<int> all(key_space);
    std::iota(all.begin(), all.end(), 0);
    for (int i = 0; i < n; ++i)
        std::swap(all[i], all[i + rng() % (key_space - i)]);
    all.resize(n);
    return all;
}

void check(int num_keys, int num_slots, const std::vector<int>& sizes, int rounds, bool seeded,
           uint32_t seed) {
    std::mt19937 rng(seed);
    PureLRU* lru = nullptr;
    HIP(create_lru(&lru, num_keys, num_slots));
    Model m(num_keys, num_slots);
    if (seeded) {
        std::vector<int> keys = pick(rng, num_keys, num_slots / 2);
        HIP(seed_lru(lru, keys.data(), int(keys.size())));
        m.seed(keys);
    }
    Buffers b(num_slots);
    char tag[96];
    const int before = failures;
    for (int r = 0; r < rounds; ++r) {
        const int n = std::min(num_slots, sizes[r % sizes.size()]);
        snprintf(tag, sizeof tag, "keys=%d slots=%d round=%d n=%d", num_keys, num_slots, r, n);
        run_batch(lru, m, b, pick(rng, num_keys, n), num_slots, tag);
    }
    run_batch(lru, m, b, {}, num_slots, "empty batch");
    HIP(destroy_lru(lru));
    printf("keys=%-8d slots=%-7d %-7s %s\n", num_keys, num_slots, seeded ? "seeded" : "empty",
           failures == before ? "ok" : "FAIL");
}

void bench(int num_slots) {
    const int num_keys = 4 * num_slots;
    PureLRU* lru = nullptr;
    HIP(create_lru(&lru, num_keys, num_slots));
    Buffers b(num_slots);
    std::mt19937 rng(7);
    hipEvent_t t0, t1;
    HIP(hipEventCreate(&t0));
    HIP(hipEventCreate(&t1));
    printf("bench: %d slots, %d keys, working set half the key space\n  %8s %10s %10s\n", num_slots,
           num_keys, "batch", "us/call", "Mkeys/s");
    for (int n : {1, 16, 256, 1024, 4096, 16384, 65536}) {
        if (n > num_slots)
            break;
        std::vector<int> keys = pick(rng, num_keys / 2, n);
        HIP(hipMemcpy(b.keys, keys.data(), n * sizeof(int), hipMemcpyHostToDevice));
        HIP(hipMemcpy(b.count, &n, sizeof n, hipMemcpyHostToDevice));
        const int iters = 200;
        for (int i = 0; i < 20; ++i)
            HIP(access_lru(lru, b.keys, b.count, num_slots, b.slots, b.misses, nullptr, nullptr));
        HIP(hipEventRecord(t0));
        for (int i = 0; i < iters; ++i)
            HIP(access_lru(lru, b.keys, b.count, num_slots, b.slots, b.misses, nullptr, nullptr));
        HIP(hipEventRecord(t1));
        HIP(hipEventSynchronize(t1));
        float ms;
        HIP(hipEventElapsedTime(&ms, t0, t1));
        printf("  %8d %10.2f %10.1f\n", n, ms * 1e3 / iters, double(n) * iters / (ms * 1e3));
    }
    HIP(destroy_lru(lru));
}

} // namespace

int main(int argc, char** argv) {
    hipDeviceProp_t prop;
    HIP(hipGetDeviceProperties(&prop, 0));
    int coop = 0;
    HIP(hipDeviceGetAttribute(&coop, hipDeviceAttributeCooperativeLaunch, 0));
    printf("%s (%s) wave=%d cooperative=%d\n", prop.name, prop.gcnArchName, prop.warpSize, coop);
    if (!coop) {
        fprintf(stderr, "cooperative launch unsupported\n");
        return 2;
    }
    const bool full = argc > 1 && !strcmp(argv[1], "--full");
    if (argc > 1 && !strcmp(argv[1], "--bench")) {
        bench(262144);
        return 0;
    }
    check(2000, 1000, {1, 7, 32, 33, 300, 1000, 5, 512}, 40, false, 1);
    check(2000, 1000, {1, 7, 32, 33, 300, 1000, 5, 512}, 40, true, 2);
    check(40000, 8192, {1, 100, 255, 256, 257, 700, 4096, 8192, 31}, 40, false, 3);
    check(40000, 8192, {1, 100, 255, 256, 257, 700, 4096, 8192, 31}, 40, true, 4);
    check(300000, 65536, {1, 1000, 20000, 30000, 65536, 257, 12345}, 24, true, 5);
    if (full)
        check(1000000, 262144, {1, 1000, 100000, 120000, 262144, 99999, 200000}, 16, true, 6);
    printf("%s\n", failures ? "FAILED" : "PASSED");
    return failures ? 1 : 0;
}

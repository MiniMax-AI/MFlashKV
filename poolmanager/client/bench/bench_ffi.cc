#include "kvcache_pm.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using Clock = std::chrono::steady_clock;

struct PushStats {
    std::atomic<uint64_t> push_count{0};
    std::atomic<uint64_t> latest_ver{0};
    std::atomic<uint64_t> latest_push_req_id{0};
};

struct OutageTracker {
    std::atomic<uint64_t> last_ok_ns{0};
    std::atomic<uint64_t> max_gap_ns{0};
    std::mutex gaps_mu;
    std::vector<double> big_gaps_ms; // gaps >= 20 ms

    void reset(uint64_t start_ns) {
        last_ok_ns.store(start_ns, std::memory_order_relaxed);
        max_gap_ns.store(0, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(gaps_mu);
        big_gaps_ms.clear();
    }

    void record_ok(uint64_t ts_ns) {
        uint64_t prev = last_ok_ns.load(std::memory_order_relaxed);
        while (ts_ns > prev) {
            if (last_ok_ns.compare_exchange_weak(prev, ts_ns, std::memory_order_acq_rel,
                                                 std::memory_order_relaxed)) {
                if (prev > 0) {
                    uint64_t gap = ts_ns - prev;
                    uint64_t cur_max = max_gap_ns.load(std::memory_order_relaxed);
                    while (gap > cur_max &&
                           !max_gap_ns.compare_exchange_weak(cur_max, gap,
                                                             std::memory_order_relaxed)) {
                    }
                    if (gap >= 20000000ULL) { // >= 20 ms
                        std::lock_guard<std::mutex> lk(gaps_mu);
                        big_gaps_ms.push_back(static_cast<double>(gap) / 1e6);
                    }
                }
                break;
            }
        }
    }
};

struct ExtentRecord {
    uint32_t group_id;
    uint64_t base_stripe_idx;
    uint64_t generation;
};

static void on_server_push(void* user_ctx, uint16_t /*op*/, uint64_t push_req_id,
                           uint64_t config_version, const char* /*reason_ptr*/,
                           size_t /*reason_len*/) {
    auto* st = static_cast<PushStats*>(user_ctx);
    st->push_count.fetch_add(1, std::memory_order_relaxed);
    st->latest_ver.store(config_version, std::memory_order_relaxed);
    st->latest_push_req_id.store(push_req_id, std::memory_order_relaxed);
}

static uint64_t now_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch())
            .count());
}

static void write_extent_dump(const std::string& path,
                              const std::vector<ExtentRecord>& records) {
    if (path.empty()) {
        return;
    }
    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) {
        std::fprintf(stderr, "Failed to open --dump-extents file '%s'\n", path.c_str());
        return;
    }
    for (const auto& r : records) {
        std::fprintf(fp, "%u %llu %llu\n", r.group_id,
                     static_cast<unsigned long long>(r.base_stripe_idx),
                     static_cast<unsigned long long>(r.generation));
    }
    std::fclose(fp);
    std::printf("Dumped %zu allocated extents to %s\n", records.size(), path.c_str());
}

static void write_lat_hist(const std::string& path, const std::vector<uint64_t>& lat_ns) {
    if (path.empty()) {
        return;
    }
    constexpr size_t MAX_US = 200000; // 1 us buckets up to 200 ms
    std::vector<uint64_t> buckets(MAX_US, 0);
    std::vector<uint64_t> overflow_us;
    uint64_t min_ns = UINT64_MAX;
    uint64_t max_ns = 0;
    long double sum_ns = 0.0;
    for (uint64_t ns : lat_ns) {
        if (ns < min_ns) min_ns = ns;
        if (ns > max_ns) max_ns = ns;
        sum_ns += static_cast<long double>(ns);
        uint64_t us = ns / 1000ULL;
        if (us < MAX_US) {
            buckets[us]++;
        } else {
            overflow_us.push_back(us);
        }
    }
    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) {
        std::fprintf(stderr, "Failed to open --dump-hist file '%s'\n", path.c_str());
        return;
    }
    std::fprintf(fp, "# count=%zu min_ns=%llu max_ns=%llu sum_ns=%.0Lf\n", lat_ns.size(),
                 static_cast<unsigned long long>(lat_ns.empty() ? 0 : min_ns),
                 static_cast<unsigned long long>(max_ns), sum_ns);
    for (size_t us = 0; us < MAX_US; ++us) {
        if (buckets[us] > 0) {
            std::fprintf(fp, "%zu %llu\n", us, static_cast<unsigned long long>(buckets[us]));
        }
    }
    for (uint64_t us : overflow_us) {
        std::fprintf(fp, "%llu 1\n", static_cast<unsigned long long>(us));
    }
    std::fclose(fp);
}

static void print_report(PmClientHandle* cli, const char* mode, const std::string& addr,
                         uint32_t conns, uint32_t io_workers, uint32_t concurrency,
                         uint32_t batch_items, uint32_t count_per_item, double elapsed_sec,
                         uint64_t ok_reqs, uint64_t err_reqs, uint64_t push_events,
                         std::vector<uint64_t>& lat_ns, OutageTracker& outage) {
    double qps = elapsed_sec > 0.0 ? static_cast<double>(ok_reqs) / elapsed_sec : 0.0;
    double extents_per_req = static_cast<double>(batch_items) * static_cast<double>(count_per_item);
    double ext_rate = qps * extents_per_req;

    uint64_t switches = 0, retries = 0;
    pm_client_get_stats(cli, &switches, &retries);

    std::printf("\n==================== KVCache PM C-FFI Benchmark ====================\n");
    std::printf("Mode            : %s\n", mode);
    std::printf("Server          : %s\n", addr.c_str());
    std::printf("TCP Conns       : %u  | Tokio I/O Workers : %u\n", conns, io_workers);
    std::printf("Concurrency     : %u (%s) | BatchItems : %u x %u Extents/Item\n", concurrency,
                std::strcmp(mode, "sync") == 0 ? "OS threads" : "async in-flight", batch_items,
                count_per_item);
    std::printf("Elapsed         : %.3f s\n", elapsed_sec);
    std::printf("Requests        : %llu OK  |  %llu Errors  |  Push Received: %llu\n",
                static_cast<unsigned long long>(ok_reqs),
                static_cast<unsigned long long>(err_reqs),
                static_cast<unsigned long long>(push_events));
    std::printf("Throughput      : %.1f req/s (%.2f K QPS) | %.2f M Extents/s\n", qps,
                qps / 1000.0, ext_rate / 1e6);

    if (!lat_ns.empty()) {
        std::sort(lat_ns.begin(), lat_ns.end());
        auto pct = [&](double p) -> double {
            size_t idx = static_cast<size_t>(p * static_cast<double>(lat_ns.size() - 1));
            return static_cast<double>(lat_ns[idx]) / 1000.0; // ns -> us
        };
        long double sum_ns = 0.0;
        for (uint64_t v : lat_ns) {
            sum_ns += static_cast<long double>(v);
        }
        double avg_us = static_cast<double>(sum_ns / lat_ns.size()) / 1000.0;
        double min_us = static_cast<double>(lat_ns.front()) / 1000.0;
        double max_us = static_cast<double>(lat_ns.back()) / 1000.0;

        std::printf("Latency (us)    : Avg=%7.1f | Min=%6.1f | P50=%7.1f | P90=%7.1f\n",
                    avg_us, min_us, pct(0.50), pct(0.90));
        std::printf("Tail Lat (us)   : P95=%7.1f | P99=%7.1f | P99.9=%7.1f | Max=%8.1f\n",
                    pct(0.95), pct(0.99), pct(0.999), max_us);
    }

    double max_gap_ms = static_cast<double>(outage.max_gap_ns.load(std::memory_order_relaxed)) / 1e6;
    std::printf("Failover        : switches=%llu | retries=%llu | max_ok_gap=%.2f ms",
                static_cast<unsigned long long>(switches),
                static_cast<unsigned long long>(retries), max_gap_ms);
    {
        std::lock_guard<std::mutex> lk(outage.gaps_mu);
        if (!outage.big_gaps_ms.empty()) {
            std::printf(" | gaps>=20ms: [");
            for (size_t i = 0; i < outage.big_gaps_ms.size(); ++i) {
                std::printf("%s%.1f", i > 0 ? ", " : "", outage.big_gaps_ms[i]);
            }
            std::printf("]");
        }
    }
    std::printf("\n======================================================================\n");
}

static int run_smoke_test(PmClientHandle* cli, PushStats& push_stats, uint32_t wait_push_ms) {
    std::printf("[smoke] 1. Testing pm_client_ping (explicit req_id=0x1001)...\n");
    uint64_t srv_ver = 0;
    int32_t rc = pm_client_ping(cli, 0x1001ULL, 2000, &srv_ver);
    if (rc != PM_OK) {
        std::fprintf(stderr, "[smoke] FAIL: ping returned %d\n", rc);
        return 1;
    }
    std::printf("[smoke]    OK: server_config_version = %llu\n",
                static_cast<unsigned long long>(srv_ver));

    std::printf("[smoke] 2. Testing pm_client_batch_alloc_extents (sync, 3 items -> 6 extents)...\n");
    // A grow starts a session or continues one by its total; it never adopts a session that an
    // earlier run left on the server. Sessions are therefore named after this process.
    const std::string run = std::to_string(static_cast<long>(getpid()));
    const std::string sess_a = "smoke-sess-A-" + run;
    const std::string sess_b = "smoke-sess-B-" + run;
    const std::string sess_c = "smoke-sess-C-" + run;
    // target_total is the session total once the item is applied: 0 + count here.
    PmAllocItem items[3] = {
        {sess_a.c_str(), 2, 1, 600, 2},
        {sess_b.c_str(), 1, 2, 600, 1},
        {sess_c.c_str(), 3, 3, 600, 3},
    };
    PmExtentDesc exts[6]{};
    uint32_t written = 0;
    rc = pm_client_batch_alloc_extents(cli, 0x2002ULL, items, 3, 2000, exts, 6, &written);
    if (rc != PM_OK || written != 6) {
        std::fprintf(stderr, "[smoke] FAIL: batch_alloc rc=%d written=%u\n", rc, written);
        return 1;
    }
    for (uint32_t i = 0; i < written; ++i) {
        std::printf("[smoke]    extent[%u]: group=%u base_stripe=%llu gen=%llu\n", i,
                    exts[i].stripe_group_id,
                    static_cast<unsigned long long>(exts[i].base_stripe_idx),
                    static_cast<unsigned long long>(exts[i].generation));
    }
    if (exts[0].stripe_group_id != exts[1].stripe_group_id ||
        exts[3].stripe_group_id != exts[4].stripe_group_id ||
        exts[4].stripe_group_id != exts[5].stripe_group_id) {
        std::fprintf(stderr, "[smoke] FAIL: inconsistent stripe_group_id within same item\n");
        return 1;
    }

    std::printf("[smoke] 3. Testing idempotent retry (same count and target_total)...\n");
    PmExtentDesc exts_retry[6]{};
    uint32_t written_retry = 0;
    rc = pm_client_batch_alloc_extents(cli, 0x2002ULL, items, 3, 2000, exts_retry, 6,
                                       &written_retry);
    if (rc != PM_OK || written_retry != 6) {
        std::fprintf(stderr, "[smoke] FAIL: retry batch_alloc rc=%d written=%u\n", rc,
                     written_retry);
        return 1;
    }
    for (uint32_t i = 0; i < 6; ++i) {
        if (exts_retry[i].stripe_group_id != exts[i].stripe_group_id ||
            exts_retry[i].base_stripe_idx != exts[i].base_stripe_idx ||
            exts_retry[i].generation != exts[i].generation) {
            std::fprintf(stderr, "[smoke] FAIL: idempotent retry returned different extent[%u]\n",
                         i);
            return 1;
        }
    }
    std::printf("[smoke]    OK: retry returned identical 6 extents (replayed by target_total)\n");

    std::printf("[smoke] 3b. Testing a target that does not extend the session...\n");
    PmAllocItem skipped[1] = {{sess_a.c_str(), 2, 1, 600, 9}};
    written_retry = 0;
    rc = pm_client_batch_alloc_extents(cli, 0x2005ULL, skipped, 1, 2000, exts_retry, 6,
                                       &written_retry);
    if (rc != PM_ERR_SESSION_MISMATCH || written_retry != 0) {
        std::fprintf(stderr, "[smoke] FAIL: expected PM_ERR_SESSION_MISMATCH (-7), got %d\n", rc);
        return 1;
    }
    std::printf("[smoke]    OK: rejected with PM_ERR_SESSION_MISMATCH (-7)\n");

    std::printf("[smoke] 4. Testing buffer overflow protection (total=6 > cap=4)...\n");
    rc = pm_client_batch_alloc_extents(cli, 0x2003ULL, items, 3, 2000, exts, 4, &written);
    if (rc != PM_ERR_BUF_TOO_SMALL) {
        std::fprintf(stderr, "[smoke] FAIL: expected PM_ERR_BUF_TOO_SMALL (-4), got %d\n", rc);
        return 1;
    }
    std::printf("[smoke]    OK: rejected with PM_ERR_BUF_TOO_SMALL (-4)\n");

    std::printf("[smoke] 5. Testing pm_client_batch_alloc_extents_async (2 items -> 3 extents)...\n");
    struct AsyncWait {
        std::mutex mu;
        std::condition_variable cv;
        bool done = false;
        uint64_t echoed_req_id = 0;
        int32_t status = -999;
        uint32_t written = 0;
    } aw;

    PmExtentDesc async_exts[6]{};
    // A further grow of two sessions: totals go 2 -> 4 and 1 -> 2.
    PmAllocItem grow[2] = {
        {sess_a.c_str(), 2, 1, 600, 4},
        {sess_b.c_str(), 1, 2, 600, 2},
    };
    rc = pm_client_batch_alloc_extents_async(
        cli, 0x3004ULL, grow, 2, 2000, async_exts, 6,
        [](void* ctx, uint64_t req_id, int32_t st, uint32_t wr) {
            auto* w = static_cast<AsyncWait*>(ctx);
            {
                std::lock_guard<std::mutex> lk(w->mu);
                w->echoed_req_id = req_id;
                w->status = st;
                w->written = wr;
                w->done = true;
            }
            w->cv.notify_one();
        },
        &aw);
    if (rc != PM_OK) {
        std::fprintf(stderr, "[smoke] FAIL: async submit returned %d\n", rc);
        return 1;
    }
    {
        std::unique_lock<std::mutex> lk(aw.mu);
        aw.cv.wait_for(lk, std::chrono::seconds(3), [&] { return aw.done; });
    }
    if (!aw.done || aw.status != PM_OK || aw.written != 3 || aw.echoed_req_id != 0x3004ULL) {
        std::fprintf(stderr,
                     "[smoke] FAIL: async callback done=%d status=%d written=%u req_id=0x%llx\n",
                     aw.done ? 1 : 0, aw.status, aw.written,
                     static_cast<unsigned long long>(aw.echoed_req_id));
        return 1;
    }
    std::printf("[smoke]    OK: async callback echoed req_id=0x%llx total_written=%u\n",
                static_cast<unsigned long long>(aw.echoed_req_id), aw.written);

    std::printf("[smoke] 6. Testing pm_client_release_session & pm_client_attach_session...\n");
    uint64_t released = 0;
    rc = pm_client_release_session(cli, 0x4005ULL, sess_c.c_str(), 2000, &released);
    if (rc != PM_OK || released != 3) {
        std::fprintf(stderr, "[smoke] FAIL: release_session rc=%d released=%llu (expected 3)\n", rc,
                     static_cast<unsigned long long>(released));
        return 1;
    }
    uint32_t attached = 0;
    rc = pm_client_attach_session(cli, 0x4006ULL, sess_c.c_str(), 600, &exts[3], 2, 2000,
                                  &attached);
    if (rc != PM_OK || attached != 2) {
        std::fprintf(stderr, "[smoke] FAIL: attach_session rc=%d attached=%u (expected 2)\n", rc,
                     attached);
        return 1;
    }
    std::printf("[smoke]    OK: released=%llu extents, re-attached=%u extents\n",
                static_cast<unsigned long long>(released), attached);

    if (wait_push_ms > 0) {
        std::printf("[smoke] 7. Waiting %u ms to verify Server Push callback...\n", wait_push_ms);
        std::this_thread::sleep_for(std::chrono::milliseconds(wait_push_ms));
        uint64_t pushes = push_stats.push_count.load();
        if (pushes == 0) {
            std::fprintf(stderr, "[smoke] FAIL: expected >=1 Server Push, got 0\n");
            return 1;
        }
        std::printf(
            "[smoke]    OK: received %llu Server Push events (latest_ver=%llu push_req_id=0x%llx)\n",
            static_cast<unsigned long long>(pushes),
            static_cast<unsigned long long>(push_stats.latest_ver.load()),
            static_cast<unsigned long long>(push_stats.latest_push_req_id.load()));
    }

    std::printf("[smoke] ALL PASSED.\n");
    return 0;
}

// Sessions start with no extents, so the first target of every item is its count. Each process
// works on its own sessions: one left behind by an earlier run has a total this run cannot know.
static void build_thread_items(uint32_t owner_id, uint32_t batch_items, uint32_t count_per_item,
                               std::vector<std::string>& sids, std::vector<PmAllocItem>& items) {
    sids.resize(batch_items);
    items.resize(batch_items);
    const std::string prefix =
        "sess-" + std::to_string(static_cast<long>(getpid())) + "-" + std::to_string(owner_id) + "-";
    for (uint32_t b = 0; b < batch_items; ++b) {
        sids[b] = prefix + std::to_string(b);
    }
    for (uint32_t b = 0; b < batch_items; ++b) {
        items[b] = PmAllocItem{sids[b].c_str(), count_per_item, owner_id + b, 600, count_per_item};
    }
}

// Only a granted grow moves a session's total. A failed call is resent with the same
// target, which the server answers with the extents of that grow instead of allocating.
static void advance_targets(std::vector<PmAllocItem>& items, uint32_t count_per_item) {
    for (auto& it : items) {
        it.target_total += count_per_item;
    }
}

static void run_sync_bench(PmClientHandle* cli, const std::string& addr, uint32_t conns,
                           uint32_t io_workers, uint32_t threads, uint32_t batch_items,
                           uint32_t count_per_item, uint32_t warmup_sec, uint32_t duration_sec,
                           uint32_t timeout_ms, PushStats& push_stats,
                           const std::string& dump_path, const std::string& hist_path) {
    const uint32_t cap = std::max<uint32_t>(batch_items * count_per_item, 1);
    const bool dump_enabled = !dump_path.empty();

    // The warmup and the measurement grow the same sessions, so the targets carry over.
    std::vector<std::vector<std::string>> thread_sids(threads);
    std::vector<std::vector<PmAllocItem>> thread_items(threads);
    for (uint32_t t = 0; t < threads; ++t) {
        build_thread_items(t, batch_items, count_per_item, thread_sids[t], thread_items[t]);
    }

    if (warmup_sec > 0) {
        std::atomic<bool> warm_run{true};
        std::vector<std::thread> wthreads;
        for (uint32_t t = 0; t < threads; ++t) {
            wthreads.emplace_back([&, t]() {
                auto& items = thread_items[t];
                std::vector<PmExtentDesc> buf(cap);
                uint32_t wr = 0;
                while (warm_run.load(std::memory_order_relaxed)) {
                    if (pm_client_batch_alloc_extents(cli, 0, items.data(), batch_items, timeout_ms,
                                                      buf.data(), cap, &wr) == PM_OK) {
                        advance_targets(items, count_per_item);
                    }
                }
            });
        }
        std::this_thread::sleep_for(std::chrono::seconds(warmup_sec));
        warm_run.store(false, std::memory_order_relaxed);
        for (auto& th : wthreads) {
            th.join();
        }
    }

    push_stats.push_count.store(0, std::memory_order_relaxed);
    std::atomic<bool> running{true};
    std::atomic<uint64_t> total_ok{0};
    std::atomic<uint64_t> total_err{0};
    std::vector<std::vector<uint64_t>> thread_lats(threads);
    std::vector<std::vector<ExtentRecord>> thread_exts(threads);

    uint64_t t_start = now_ns();
    OutageTracker outage;
    outage.reset(t_start);

    std::vector<std::thread> workers;
    for (uint32_t t = 0; t < threads; ++t) {
        workers.emplace_back([&, t]() {
            auto& items = thread_items[t];
            std::vector<PmExtentDesc> buf(cap);
            auto& lats = thread_lats[t];
            auto& exts_out = thread_exts[t];
            lats.reserve(500000);
            uint64_t ok = 0;
            uint64_t err = 0;
            uint32_t wr = 0;

            while (running.load(std::memory_order_relaxed)) {
                uint64_t s = now_ns();
                int32_t rc = pm_client_batch_alloc_extents(cli, 0, items.data(), batch_items,
                                                           timeout_ms, buf.data(), cap, &wr);
                uint64_t e = now_ns();
                if (rc == PM_OK) {
                    ++ok;
                    lats.push_back(e - s);
                    outage.record_ok(e);
                    advance_targets(items, count_per_item);
                    if (dump_enabled) {
                        for (uint32_t k = 0; k < wr; ++k) {
                            exts_out.push_back(ExtentRecord{
                                buf[k].stripe_group_id, buf[k].base_stripe_idx, buf[k].generation});
                        }
                    }
                } else {
                    ++err;
                }
            }
            total_ok.fetch_add(ok, std::memory_order_relaxed);
            total_err.fetch_add(err, std::memory_order_relaxed);
        });
    }

    std::this_thread::sleep_for(std::chrono::seconds(duration_sec));
    running.store(false, std::memory_order_relaxed);
    for (auto& th : workers) {
        th.join();
    }
    double elapsed_sec = static_cast<double>(now_ns() - t_start) / 1e9;

    size_t total_samples = 0;
    for (const auto& v : thread_lats) {
        total_samples += v.size();
    }
    std::vector<uint64_t> merged;
    merged.reserve(total_samples);
    for (const auto& v : thread_lats) {
        merged.insert(merged.end(), v.begin(), v.end());
    }

    write_lat_hist(hist_path, merged);
    print_report(cli, "sync", addr, conns, io_workers, threads, batch_items, count_per_item,
                 elapsed_sec, total_ok.load(), total_err.load(), push_stats.push_count.load(),
                 merged, outage);

    if (dump_enabled) {
        std::vector<ExtentRecord> all_exts;
        for (const auto& v : thread_exts) {
            all_exts.insert(all_exts.end(), v.begin(), v.end());
        }
        write_extent_dump(dump_path, all_exts);
    }
}

struct AsyncBenchCtrl {
    PmClientHandle* cli = nullptr;
    uint32_t batch_items = 1;
    uint32_t count_per_item = 1;
    uint32_t timeout_ms = 2000;
    uint64_t target_qps = 0;
    bool dump_enabled = false;
    std::atomic<uint64_t> measure_start_ns{0};
    std::atomic<uint64_t> stop_at_ns{0};
    std::atomic<int64_t> inflight{0};
    std::atomic<bool> pacer_done{false};
    std::atomic<uint64_t> pacer_stalls{0};
    OutageTracker outage;
    std::mutex free_mu;
    std::vector<uint32_t> free_slots;
    std::mutex done_mu;
    std::condition_variable done_cv;
};

struct AsyncSlot {
    AsyncBenchCtrl* ctrl = nullptr;
    uint32_t slot_id = 0;
    std::vector<std::string> sids;
    std::vector<PmAllocItem> items;
    std::vector<PmExtentDesc> buf;
    uint64_t req_start_ns = 0;
    uint64_t ok = 0;
    uint64_t err = 0;
    std::vector<uint64_t> lats;
    std::vector<ExtentRecord> exts;
};

static void submit_async_slot(AsyncSlot* slot);

static void on_async_slot_done(void* cb_ctx, uint64_t /*req_id*/, int32_t status,
                               uint32_t written) {
    auto* slot = static_cast<AsyncSlot*>(cb_ctx);
    auto* ctrl = slot->ctrl;
    uint64_t end_ns = now_ns();
    uint64_t m_start = ctrl->measure_start_ns.load(std::memory_order_relaxed);
    uint64_t m_stop = ctrl->stop_at_ns.load(std::memory_order_relaxed);

    bool in_window = (ctrl->target_qps > 0)
                         ? (slot->req_start_ns >= m_start && slot->req_start_ns < m_stop)
                         : (slot->req_start_ns >= m_start && end_ns <= m_stop);
    if (in_window) {
        if (status == PM_OK) {
            ++slot->ok;
            slot->lats.push_back(end_ns >= slot->req_start_ns ? (end_ns - slot->req_start_ns) : 0);
            ctrl->outage.record_ok(end_ns);
            advance_targets(slot->items, ctrl->count_per_item);
            if (ctrl->dump_enabled) {
                for (uint32_t k = 0; k < written; ++k) {
                    slot->exts.push_back(ExtentRecord{slot->buf[k].stripe_group_id,
                                                      slot->buf[k].base_stripe_idx,
                                                      slot->buf[k].generation});
                }
            }
        } else {
            ++slot->err;
        }
    }

    if (ctrl->target_qps > 0) {
        {
            std::lock_guard<std::mutex> lk(ctrl->free_mu);
            ctrl->free_slots.push_back(slot->slot_id);
        }
        int64_t rem = ctrl->inflight.fetch_sub(1, std::memory_order_acq_rel) - 1;
        if (rem == 0 && ctrl->pacer_done.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lk(ctrl->done_mu);
            ctrl->done_cv.notify_all();
        }
        return;
    }

    if (end_ns < m_stop) {
        submit_async_slot(slot);
    } else {
        if (ctrl->inflight.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            std::lock_guard<std::mutex> lk(ctrl->done_mu);
            ctrl->done_cv.notify_all();
        }
    }
}

static void submit_async_slot(AsyncSlot* slot) {
    auto* ctrl = slot->ctrl;
    slot->req_start_ns = now_ns();
    int32_t rc = pm_client_batch_alloc_extents_async(
        ctrl->cli, 0, slot->items.data(), ctrl->batch_items, ctrl->timeout_ms, slot->buf.data(),
        static_cast<uint32_t>(slot->buf.size()), on_async_slot_done, slot);
    if (rc != PM_OK) {
        ++slot->err;
        if (ctrl->inflight.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            std::lock_guard<std::mutex> lk(ctrl->done_mu);
            ctrl->done_cv.notify_all();
        }
    }
}

static void run_async_bench(PmClientHandle* cli, const std::string& addr, uint32_t conns,
                            uint32_t io_workers, uint32_t inflight_target, uint32_t batch_items,
                            uint32_t count_per_item, uint32_t warmup_sec, uint32_t duration_sec,
                            uint32_t timeout_ms, uint64_t target_qps, PushStats& push_stats,
                            const std::string& dump_path, const std::string& hist_path) {
    const uint32_t cap = std::max<uint32_t>(batch_items * count_per_item, 1);
    AsyncBenchCtrl ctrl;
    ctrl.cli = cli;
    ctrl.batch_items = batch_items;
    ctrl.count_per_item = count_per_item;
    ctrl.timeout_ms = timeout_ms;
    ctrl.target_qps = target_qps;
    ctrl.dump_enabled = !dump_path.empty();

    uint64_t t0 = now_ns();
    uint64_t m_start = t0 + static_cast<uint64_t>(warmup_sec) * 1000000000ULL;
    uint64_t m_stop = m_start + static_cast<uint64_t>(duration_sec) * 1000000000ULL;
    ctrl.measure_start_ns.store(m_start, std::memory_order_relaxed);
    ctrl.stop_at_ns.store(m_stop, std::memory_order_relaxed);
    ctrl.outage.reset(m_start);

    std::vector<AsyncSlot> slots(inflight_target);
    for (uint32_t i = 0; i < inflight_target; ++i) {
        slots[i].ctrl = &ctrl;
        slots[i].slot_id = i;
        build_thread_items(i, batch_items, count_per_item, slots[i].sids, slots[i].items);
        slots[i].buf.resize(cap);
        slots[i].lats.reserve(target_qps > 0 ? 16384 : 250000);
    }

    push_stats.push_count.store(0, std::memory_order_relaxed);
    if (target_qps > 0) {
        // Open-loop paced async mode (coordinated-omission-free latency measurement).
        ctrl.free_slots.reserve(inflight_target);
        for (uint32_t i = 0; i < inflight_target; ++i) {
            ctrl.free_slots.push_back(i);
        }
        ctrl.inflight.store(0, std::memory_order_release);

        // Spread phase across processes using PID so parallel client processes don't burst in lockstep.
        uint64_t interval_ns = std::max<uint64_t>(1, 1000000000ULL / target_qps);
        uint64_t phase_ns = (static_cast<uint64_t>(getpid()) * 2654435761ULL) % interval_ns;
        uint64_t base_ns = t0 + phase_ns;
        uint64_t seq = 0;

        while (true) {
            uint64_t sched_ns =
                base_ns + static_cast<uint64_t>(
                              (static_cast<unsigned __int128>(seq) * 1000000000ULL) / target_qps);
            if (sched_ns >= m_stop) {
                break;
            }
            ++seq;

            uint64_t cur = now_ns();
            while (cur < sched_ns) {
                uint64_t diff = sched_ns - cur;
                if (diff > 200000ULL) {
                    std::this_thread::sleep_for(std::chrono::microseconds((diff - 100000ULL) / 1000ULL));
                }
                cur = now_ns();
            }

            uint32_t sid = UINT32_MAX;
            while (true) {
                {
                    std::lock_guard<std::mutex> lk(ctrl.free_mu);
                    if (!ctrl.free_slots.empty()) {
                        sid = ctrl.free_slots.back();
                        ctrl.free_slots.pop_back();
                        break;
                    }
                }
                ctrl.pacer_stalls.fetch_add(1, std::memory_order_relaxed);
                if (now_ns() >= m_stop) {
                    break;
                }
                std::this_thread::yield();
            }
            if (sid == UINT32_MAX) {
                break;
            }

            AsyncSlot* sl = &slots[sid];
            sl->req_start_ns = sched_ns;
            ctrl.inflight.fetch_add(1, std::memory_order_acq_rel);
            int32_t rc = pm_client_batch_alloc_extents_async(
                ctrl.cli, 0, sl->items.data(), ctrl.batch_items, ctrl.timeout_ms, sl->buf.data(),
                static_cast<uint32_t>(sl->buf.size()), on_async_slot_done, sl);
            if (rc != PM_OK) {
                ++sl->err;
                {
                    std::lock_guard<std::mutex> lk(ctrl.free_mu);
                    ctrl.free_slots.push_back(sid);
                }
                ctrl.inflight.fetch_sub(1, std::memory_order_acq_rel);
            }
        }

        ctrl.pacer_done.store(true, std::memory_order_release);
        {
            std::unique_lock<std::mutex> lk(ctrl.done_mu);
            ctrl.done_cv.wait(lk, [&] { return ctrl.inflight.load(std::memory_order_acquire) == 0; });
        }
    } else {
        ctrl.inflight.store(static_cast<int64_t>(inflight_target), std::memory_order_release);
        for (uint32_t i = 0; i < inflight_target; ++i) {
            submit_async_slot(&slots[i]);
        }

        {
            std::unique_lock<std::mutex> lk(ctrl.done_mu);
            ctrl.done_cv.wait(lk, [&] { return ctrl.inflight.load(std::memory_order_acquire) == 0; });
        }
    }

    uint64_t total_ok = 0;
    uint64_t total_err = 0;
    size_t total_samples = 0;
    for (const auto& s : slots) {
        total_ok += s.ok;
        total_err += s.err;
        total_samples += s.lats.size();
    }
    std::vector<uint64_t> merged;
    merged.reserve(total_samples);
    for (const auto& s : slots) {
        merged.insert(merged.end(), s.lats.begin(), s.lats.end());
    }

    write_lat_hist(hist_path, merged);
    print_report(cli, target_qps > 0 ? "async-paced" : "async", addr, conns, io_workers,
                 inflight_target, batch_items, count_per_item, static_cast<double>(duration_sec),
                 total_ok, total_err, push_stats.push_count.load(), merged, ctrl.outage);
    if (target_qps > 0 && ctrl.pacer_stalls.load() > 0) {
        std::printf("PacerStalls     : %llu (increase --inflight if non-zero)\n",
                    static_cast<unsigned long long>(ctrl.pacer_stalls.load()));
    }

    if (ctrl.dump_enabled) {
        std::vector<ExtentRecord> all_exts;
        for (const auto& s : slots) {
            all_exts.insert(all_exts.end(), s.exts.begin(), s.exts.end());
        }
        write_extent_dump(dump_path, all_exts);
    }
}

static void usage(const char* prog) {
    std::fprintf(
        stderr,
        "Usage: %s [options]\n"
        "  --addr LIST           Server address(es), comma-separated (default: 127.0.0.1:9527)\n"
        "  --node-id NAME        Client node ID (default: bench-<pid>)\n"
        "  --smoke               Run functional smoke tests instead of benchmark\n"
        "  --wait-push-ms MS     In --smoke mode, wait MS to verify Server Push (default: 0)\n"
        "  --mode sync|async     Benchmark mode: sync OS threads or async pipelined (default: async)\n"
        "  --conns N             Connections per host inside PmClient (default: 1)\n"
        "  --io-workers N        Tokio I/O threads inside PmClient (default: 2)\n"
        "  --threads N           OS threads in --mode sync (default: 32)\n"
        "  --inflight N          Concurrent in-flight requests / slot pool in --mode async (default: 256)\n"
        "  --target-qps N        Open-loop target QPS per process in --mode async (0 = unthrottled)\n"
        "  --batch-items B       Sessions/items per batch RPC (default: 1)\n"
        "  --count N             Extents requested per item (default: 1)\n"
        "  --warmup-sec S        Warmup duration in seconds (default: 1)\n"
        "  --duration-sec S      Measurement duration in seconds (default: 5)\n"
        "  --timeout-ms MS       Per-RPC timeout in milliseconds (default: 2000)\n"
        "  --dump-extents FILE   Dump all granted (group, base_stripe, gen) for a double-allocation check.\n"
        "                        A retried request is answered once, with the extents of its first grant.\n"
        "  --dump-hist FILE      Dump 1-us latency histogram for cross-process aggregation\n",
        prog);
}

int main(int argc, char** argv) {
    std::string addr = "127.0.0.1:9527";
    std::string node_id = "bench-" + std::to_string(static_cast<long>(getpid()));
    std::string mode = "async";
    std::string dump_path;
    std::string hist_path;
    bool smoke = false;
    uint32_t wait_push_ms = 0;
    uint32_t conns = 1;
    uint32_t io_workers = 2;
    uint32_t threads = 32;
    uint32_t inflight = 256;
    uint64_t target_qps = 0;
    uint32_t batch_items = 1;
    uint32_t count_per_item = 1;
    uint32_t warmup_sec = 1;
    uint32_t duration_sec = 5;
    uint32_t timeout_ms = 2000;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_u32 = [&]() -> uint32_t {
            if (i + 1 >= argc) {
                usage(argv[0]);
                std::exit(1);
            }
            return static_cast<uint32_t>(std::stoul(argv[++i]));
        };
        if (a == "--addr" && i + 1 < argc) {
            addr = argv[++i];
        } else if (a == "--node-id" && i + 1 < argc) {
            node_id = argv[++i];
        } else if (a == "--dump-extents" && i + 1 < argc) {
            dump_path = argv[++i];
        } else if (a == "--dump-hist" && i + 1 < argc) {
            hist_path = argv[++i];
        } else if (a == "--smoke") {
            smoke = true;
        } else if (a == "--wait-push-ms") {
            wait_push_ms = next_u32();
        } else if (a == "--mode" && i + 1 < argc) {
            mode = argv[++i];
        } else if (a == "--conns") {
            conns = next_u32();
        } else if (a == "--io-workers") {
            io_workers = next_u32();
        } else if (a == "--threads") {
            threads = next_u32();
        } else if (a == "--inflight") {
            inflight = next_u32();
        } else if (a == "--target-qps" && i + 1 < argc) {
            target_qps = std::stoull(argv[++i]);
        } else if (a == "--batch-items") {
            batch_items = std::max<uint32_t>(1, next_u32());
        } else if (a == "--count") {
            count_per_item = next_u32();
        } else if (a == "--warmup-sec") {
            warmup_sec = next_u32();
        } else if (a == "--duration-sec") {
            duration_sec = next_u32();
        } else if (a == "--timeout-ms") {
            timeout_ms = next_u32();
        } else if (a == "-h" || a == "--help") {
            usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown option: %s\n", a.c_str());
            usage(argv[0]);
            return 1;
        }
    }

    PushStats push_stats;
    PmClientHandle* cli = nullptr;
    int32_t rc = pm_client_create(addr.c_str(), node_id.c_str(), conns, io_workers, 2000,
                                  on_server_push, &push_stats, &cli);
    if (rc != PM_OK || cli == nullptr) {
        std::fprintf(stderr, "Failed to connect PmClient to %s (rc=%d)\n", addr.c_str(), rc);
        return 1;
    }

    int exit_code = 0;
    if (smoke) {
        exit_code = run_smoke_test(cli, push_stats, wait_push_ms);
    } else if (mode == "sync") {
        run_sync_bench(cli, addr, conns, io_workers, threads, batch_items, count_per_item,
                       warmup_sec, duration_sec, timeout_ms, push_stats, dump_path, hist_path);
    } else if (mode == "async") {
        run_async_bench(cli, addr, conns, io_workers, inflight, batch_items, count_per_item,
                        warmup_sec, duration_sec, timeout_ms, target_qps, push_stats, dump_path,
                        hist_path);
    } else {
        std::fprintf(stderr, "Invalid --mode '%s' (expected sync or async)\n", mode.c_str());
        exit_code = 1;
    }

    pm_client_destroy(cli);
    return exit_code;
}

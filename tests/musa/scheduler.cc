// Single-lane CPU replay. Only GPU primitives, the clock and NIC CQ are simulated.
#include <cstdio>
#include <musa_runtime.h>
#include <mflashkv/musa.hpp>
using namespace mflashkv;
using namespace mflashkv::musa;
static DeviceLink* link_under_test;
static unsigned long long now_ns;
static bool late;
static unsigned long long tick() {
    auto& q = *link_under_test;
    auto& n = q.state.nic;
    auto* c = q.remote.connection->cq + 64 * n.consumer;
    c[60] = n.signal >> 8;
    c[61] = n.signal;
    if (late && n.consumer == 1 && n.signal > 4)
        now_ns = 30000000;
    return now_ns;
}
#define threadIdx (dim3(0))
#define blockDim (dim3(1))
#define clock64 tick
#define __syncthreads() ((void)0)
#define __threadfence_system() ((void)0)
#define atomicOr(p, v) (*(p) |= (v))
#include "src/musa/schedule.muh"
namespace mflashkv::musa::detail {
extern "C" unsigned clock_domain() { return 0; }
}
static bool run(unsigned count, int bad, bool expired, bool delay, ReadPolicy policy) {
    LocalStorage s{};
    DeviceLink q{};
    link_under_test = &q;
    uint32_t sq[512 * 16]{}, db{}, ack{};
    uint64_t uar{};
    uint8_t cq[64 * 16]{};
    s.connection = {sq, cq, &db, &ack, &uar, 512, 16, 1, 0};
    q.local.storage = &s;
    q.remote.connection = &s.connection;
    q.remote.nvme.depth = 256;
    q.remote.nvme.qid = 1;
    q.remote.nvme.lba_bytes = 4096;
    q.remote.nvme.block_count = 256;
    q.ticks_per_us = 1000;
    q.timeout_ns = 20000000;
    IoRequest items[256]{};
    IoStatus results[256]{};
    IoBatch b{&q, {items, &count, count}, results};
    musa::detail::Scratch sh{};
    musa::detail::Lanes l{0, 1, &sh};
    now_ns = 0;
    late = delay;
    issue_link(b, l, Operation::Read);
    const auto ops = q.statistics.rdma_ops;
    for (unsigned i = 0; i < count; ++i) {
        auto& c = s.nvme_cq_snapshot[i];
        c.status = 1;
        c.cid = i;
        c.sq_id = int(i) == bad ? 2 : 1;
    }
    now_ns = expired ? 50000000 : 19500000;
    finish_link(b, l, policy);
    unsigned good = 0, error = 0;
    for (unsigned i = 0; i < count; ++i) {
        good += results[i].code == IoCode::Success;
        error += results[i].code == IoCode::TransportError;
    }
    printf("count=%u bad=%d expired=%d late=%d ops=%llu pages=%llu success=%u errors=%u submitted=%llu\n",
           count, bad, expired, delay, (unsigned long long)(q.statistics.rdma_ops - ops),
           (unsigned long long)q.statistics.data_reads, good, error, (unsigned long long)q.statistics.nvme_submitted);
    if (expired)
        return q.state.fault && q.statistics.rdma_ops == ops && !q.statistics.data_reads && error == count;
    if (delay)
        return q.state.fault && q.statistics.nvme_submitted == 255 && error == 255 && results[255].code == IoCode::NotCompleted;
    return q.state.fault && good == unsigned(bad) && error == count - good && q.statistics.cq_reads == 1;
}
int main() {
    bool ok = run(40, -1, true, false, ReadPolicy::Fused);
    ok &= run(40, 39, false, false, ReadPolicy::Fused);
    ok &= run(40, 39, false, false, ReadPolicy::Pipelined);
    ok &= run(40, 0, false, false, ReadPolicy::Fused);
    ok &= run(256, -1, false, true, ReadPolicy::Pipelined);
    return !ok;
}

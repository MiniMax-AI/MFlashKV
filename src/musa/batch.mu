#include <musa_runtime.h>
#include "queue.hpp"
#include <cerrno>

namespace mflashkv::musa {
using namespace detail;
namespace {
__device__ uint32_t be(uint32_t v) {
    return __builtin_bswap32(v);
}

// One 64-byte mlx5 WQEBB: control, remote address, one local SGE.
__device__ void post(DeviceLink& d, bool write, mflashkv_region region, uint32_t off, void* local,
                     uint32_t key, uint32_t bytes, uint8_t flags) {
    auto& q = d.nic;
    uint32_t pi = q.producer++;
    auto* w = q.sq + 16 * (pi & (q.sq_size - 1));
    uint64_t ra = region.addr + off, la = reinterpret_cast<uintptr_t>(local);
    w[0] = be(((pi & 0xffff) << 8) | (write ? 0x08 : 0x10));
    w[1] = be((q.qpn << 8) | 3);
    w[2] = uint32_t(flags) << 24; // fm_ce_se is byte 11
    w[3] = 0;
    w[4] = be(ra >> 32);
    w[5] = be(ra);
    w[6] = be(region.rkey);
    w[7] = 0;
    w[8] = be(bytes);
    w[9] = be(key);
    w[10] = be(la >> 32);
    w[11] = be(la);
}
__device__ void ring(Queue& q) {
    __threadfence_system();
    *q.send_db = be(q.producer & 0xffff);
    __threadfence_system();
    auto* w = q.sq + 16 * ((q.producer - 1) & (q.sq_size - 1));
    uint64_t value = uint64_t(w[0]) | (uint64_t(w[1]) << 32);
    auto* db = q.uar + q.bf_offset;
#if __MUSA_ARCH__ == 310
    asm volatile("LSU.ATOM_64.XCHG %0, %1, slc=byp;" ::"R"(db), "R"(value) : "memory");
#else
    *db = value;
#endif
    q.bf_offset ^= q.bf_stride;
    __threadfence_system();
}
// Only the last WQE of each window signals success. An earlier error CQE
// must never retire the rest of the window.
__device__ bool wait(DeviceLink& d) {
    auto& q = d.nic;
    auto* c = q.cq + 64 * (q.consumer & (q.cq_size - 1));
    for (;;) {
        if (!d.polls) {
            printf("mflashkv: RNIC poll budget exhausted pi=%u ci=%u owner/op=%x\n", q.producer, q.consumer,
                   c[63]);
            return false;
        }
        --d.polls;
        uint8_t tag = c[63];
        if ((tag >> 4) == 15 || (tag & 1) != bool(q.consumer & q.cq_size))
            continue;
        __threadfence_system();
        if ((tag >> 4) != 0 || ((uint32_t(c[60]) << 8) | c[61]) != uint16_t(q.producer - 1)) {
            printf("mflashkv: RNIC CQ error pi=%u ci=%u op=%x syndrome=%x counter=%u\n", q.producer,
                   q.consumer, tag, c[55], (unsigned(c[60]) << 8) | c[61]);
            return false;
        }
        *q.cq_db = be(++q.consumer & 0xffffff);
        __threadfence_system();
        return true;
    }
}
__device__ bool issue_wave(DeviceLink& d, const IoRequest* req, IoStatus* out, unsigned remaining) {
    unsigned n = nvme::wave_size(remaining, depth);
    // One WQE per payload, two SQ pieces, readback, SQ DB and first CQ read.
    if (n > d.nic.sq_size - 5)
        n = d.nic.sq_size - 5;
    for (unsigned i = 0; i < n; ++i)
        if (req[i].block_id >= d.blocks)
            return false;
    auto& s = *d.local;
    d.polls = d.max_polls;
    d.base = d.cid;
    for (unsigned i = 0; i < n; ++i) {
        if (d.op == Operation::Write)
            post(d, true, d.data, i * kBlockBytes, req[i].address, req[i].lkey, kBlockBytes, 0);
        nvme::fill_rw(s.cmd[i], d.op == Operation::Write ? nvme::kWrite : nvme::kRead, d.cid, d.nsid,
                      d.dma[i], d.first + req[i].block_id, d.lbas);
        d.cid = nvme::advance_cid(d.cid, 1);
        out[i] = {IoCode::Pending};
    }
    unsigned part = depth - d.tail < n ? depth - d.tail : n;
    post(d, true, d.sq, d.tail * 64, s.cmd, d.key, part * 64, 0);
    if (part < n)
        post(d, true, d.sq, 0, s.cmd + part, d.key, (n - part) * 64, 0);
    d.tail = nvme::ring_advance(d.tail, n, depth);
    s.sq_tail = d.tail;
    post(d, false, d.sq, ((d.tail + depth - 1) % depth) * 64, &s.scratch, d.key, 4, 0);
    post(d, true, d.sqdb, 0, &s.sq_tail, d.key, 4, 0x80); // fence after ordering read
    ring(d.nic);
    d.count = n;
    return true;
}
__device__ bool finish_wave(DeviceLink& d, const IoRequest* req, IoStatus* out, bool& nvme_error) {
    auto& s = *d.local;
    for (unsigned done = 0; done < d.count;) {
        post(d, false, d.cq, d.head * 16, &s.cqe, d.key, 16, 8);
        ring(d.nic);
        if (!wait(d))
            return false;
        auto* c = static_cast<volatile nvme::Completion*>(&s.cqe);
        const unsigned status = c->status;
        if ((status & 1) != d.phase)
            continue;
        unsigned i = nvme::cid_slot(c->cid, d.base);
        if (i >= d.count || c->sq_id != d.qid || c->sq_head >= depth || out[i].code != IoCode::Pending)
            return false;
        if (status >> 1) {
            out[i] = {IoCode::NvmeError, uint8_t((status >> 9) & 7), uint8_t(status >> 1)};
            nvme_error = true;
        } else {
            if (d.op == Operation::Read) {
                post(d, false, d.data, i * kBlockBytes, req[i].address, req[i].lkey, kBlockBytes, 8);
                ring(d.nic);
                if (!wait(d))
                    return false;
            }
            out[i] = {IoCode::Success};
        }
        ++done;
        d.head = (d.head + 1) % depth;
        if (!d.head)
            d.phase ^= 1;
    }
    s.cq_head = d.head;
    post(d, true, d.cqdb, 0, &s.cq_head, d.key, 4, 8);
    ring(d.nic);
    return wait(d);
}
__global__ void issue(const IoBatch* batches, Operation op) {
    auto b = batches[blockIdx.x];
    auto& d = *static_cast<DeviceLink*>(b.link);
    unsigned total = *b.requests.count;
    d.count = 0;
    for (unsigned i = 0; i < total && i < b.requests.capacity; ++i)
        b.results[i] = {d.fault ? IoCode::TransportError : IoCode::NotCompleted};
    d.op = op;
    if (total && total <= b.requests.capacity && !d.fault)
        issue_wave(d, b.requests.items, b.results, total);
}
__global__ void finish(const IoBatch* batches) {
    auto b = batches[blockIdx.x];
    auto& d = *static_cast<DeviceLink*>(b.link);
    unsigned first = 0;
    while (d.count) {
        bool error = false;
        if (!finish_wave(d, b.requests.items + first, b.results + first, error)) {
            d.fault = 1;
            for (unsigned i = 0; i < d.count; ++i)
                if (b.results[first + i].code == IoCode::Pending)
                    b.results[first + i] = {IoCode::TransportError};
            error = true;
        }
        first += d.count;
        d.count = 0;
        if (error || first == *b.requests.count)
            break;
        issue_wave(d, b.requests.items + first, b.results + first, *b.requests.count - first);
    }
}
} // namespace
int submit_batches(const IoBatch* b, uint32_t n, musaStream_t s, Operation op) {
    if (!n)
        return 0;
    if (!b || (op != Operation::Read && op != Operation::Write))
        return -EINVAL;
    issue<<<n, 1, 0, s>>>(b, op);
    return musaGetLastError() == musaSuccess ? 0 : -EIO;
}
int finish_batches(const IoBatch* b, uint32_t n, musaStream_t s) {
    if (!n)
        return 0;
    if (!b)
        return -EINVAL;
    finish<<<n, 1, 0, s>>>(b);
    return musaGetLastError() == musaSuccess ? 0 : -EIO;
}
} // namespace mflashkv::musa

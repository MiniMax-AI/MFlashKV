#include "queue_protocol.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstring>
#include <vector>

using namespace mflashkv;
using namespace mflashkv::ascend;

namespace {
using Page = std::array<uint8_t, page_bytes>;
constexpr uint64_t first_block = 1ull << 32, dma_base = 1ull << 36;
constexpr unsigned nsid = 17, qid = 3, lbas = page_bytes / 512;
enum class Failure { None, ReadPages, CqAck, SqReadback, WritePage, ReadCq };

Page pattern(unsigned i) {
    Page page;
    page.fill(uint8_t(i));
    page.back() = uint8_t(i >> 8);
    return page;
}

// Remote SQ, CQ and DMA slots. Only an SQ doorbell executes commands; the controller
// uses their SLBA and PRP, never the initiator's Link or request list. Complete in reverse
// order within each doorbell so that CQ position is not a substitute for CID.
struct Transport {
    std::array<nvme::Command, depth> sq{};
    std::array<nvme::Completion, depth> cq{};
    std::vector<Page> slots, disk;
    std::vector<unsigned> sq_bells, cq_bells;
    unsigned produced = 0, sq_writes = 0, cq_reads = 0, pages_requested = 0;
    unsigned last_readback = depth;
    Failure fail = Failure::None;

    explicit Transport(unsigned blocks) : slots(depth), disk(blocks) {}

    bool write_page(unsigned slot, uintptr_t address) {
        if (fail == Failure::WritePage)
            return false;
        std::memcpy(slots.at(slot).data(), reinterpret_cast<const void*>(address), page_bytes);
        return true;
    }
    bool read_pages(const Request* r, const uint16_t* ids, unsigned n) {
        pages_requested += n;
        if (n && fail == Failure::ReadPages)
            return false;
        for (unsigned i = 0; i < n; ++i) {
            unsigned slot = ids[i];
            const auto& page = slots.at(slot);
            std::memcpy(r[slot].address, page.data(), page_bytes);
        }
        return true;
    }
    bool write_sq(unsigned tail, nvme::Command* src, unsigned n) {
        assert(tail < depth && n <= depth - tail);
        ++sq_writes;
        std::copy_n(src, n, sq.begin() + tail);
        return true;
    }
    bool read_sq_word(unsigned slot, uint32_t* dst) {
        last_readback = slot;
        std::memcpy(dst, &sq.at(slot), sizeof(*dst));
        return fail != Failure::SqReadback;
    }
    bool read_cq(unsigned head, nvme::Completion* dst, unsigned n) {
        ++cq_reads;
        if (fail == Failure::ReadCq)
            return false;
        assert(cq_reads <= depth && head < depth && n && n <= depth - head);
        std::copy_n(cq.begin() + head, n, dst);
        return true;
    }
    bool ring(bool submission, Doorbell* db) {
        const unsigned tail = db->value;
        assert(tail < depth);
        if (!submission) {
            cq_bells.push_back(tail);
            return fail != Failure::CqAck;
        }
        const unsigned start = sq_bells.empty() ? 0 : sq_bells.back();
        const unsigned n = (tail + depth - start) % depth;
        assert(n && last_readback == (tail + depth - 1) % depth);
        last_readback = depth;
        sq_bells.push_back(tail);
        for (unsigned i = 0; i < n; ++i) {
            const auto& cmd = sq[(tail + depth - 1 - i) % depth];
            assert(cmd.nsid == nsid && cmd.nlb == lbas - 1 && cmd.slba % lbas == 0);
            assert(cmd.prp1 >= dma_base && (cmd.prp1 - dma_base) % page_bytes == 0);
            auto& slot = slots.at((cmd.prp1 - dma_base) / page_bytes);
            auto& block = disk.at(cmd.slba / lbas - first_block);
            if (cmd.opcode == nvme::kWrite) {
                assert(cmd.control & nvme::kForceUnitAccess);
                block = slot;
            } else {
                assert(cmd.opcode == nvme::kRead);
                slot = block;
            }
            const auto phase = uint16_t(1 ^ ((produced / depth) & 1));
            cq[produced % depth] = {0, 0, uint16_t(tail), qid, cmd.cid, phase};
            ++produced;
        }
        return true;
    }
};

struct Batch {
    Link link{};
    Transport xfer;
    std::vector<Page> pages;
    std::vector<Request> r;
    std::vector<Status> s;

    explicit Batch(unsigned n, uint16_t cid = 0) : xfer(n), pages(n), r(n), s(n) {
        Geometry g{first_block, n, nsid, qid, 512, {}};
        for (unsigned i = 0; i < depth; ++i)
            g.slot_dma[i] = dma_base + uint64_t(i) * page_bytes;
        const int rc = initialize_link(link, g, cid);
        assert(rc == 0);
        for (unsigned i = 0; i < n; ++i) {
            r[i] = {n - 1 - i, pages[i].data(), 0};
            s[i].code = Result::Success; // Make even a transition to NotCompleted observable.
            xfer.disk[i] = pattern(1 + i);
        }
    }
    void submit(uint8_t op) { protocol::submit(xfer, &link, r.data(), s.data(), r.size(), r.size(), op); }
    void finish() { protocol::finish(xfer, &link, r.data(), s.data(), 2); }
};

void test_read(Failure fail) {
    Batch b(2);
    auto& x = b.xfer;
    x.fail = fail;
    b.submit(nvme::kRead);
    for (const auto& s : b.s)
        assert(s.code == Result::Pending);
    assert(b.pages[0] == Page{} && b.pages[1] == Page{});
    b.finish();
    assert(x.pages_requested == 2);
    if (fail == Failure::ReadPages)
        assert(x.cq_bells.empty());
    else
        assert(x.cq_bells == std::vector<unsigned>{2});
    for (unsigned i = 0; i < 2; ++i) {
        const bool copied = fail != Failure::ReadPages;
        assert(b.s[i].code == (copied ? Result::Success : Result::TransportError));
        assert(b.pages[i] == (copied ? pattern(2 - i) : Page{}));
    }
    assert(bool(b.link.fault) == (fail != Failure::None));
    if (fail != Failure::None) {
        const unsigned writes = x.sq_writes;
        assert(writes && x.sq_bells.size() == 1);
        b.submit(nvme::kRead);
        b.finish();
        assert(b.s[0].code == Result::TransportError && b.s[1].code == Result::TransportError);
        assert(x.sq_writes == writes && x.sq_bells.size() == 1);
    }
}

void test_write_waves() {
    Batch b(depth + 1, UINT16_MAX - 1);
    auto& x = b.xfer;
    for (unsigned i = 0; i < b.pages.size(); ++i)
        b.pages[i] = pattern(0x300 + i);
    b.submit(nvme::kWrite);
    assert(x.sq_bells == std::vector<unsigned>{depth - 1});
    assert(x.sq[0].cid == UINT16_MAX - 1 && x.sq[1].cid == 0);
    for (unsigned i = 0; i <= depth; ++i) {
        const bool published = i < depth - 1;
        assert(b.s[i].code == (published ? Result::Pending : Result::NotCompleted));
        assert(x.disk[depth - i] == (published ? b.pages[i] : pattern(1 + depth - i)));
    }
    b.finish();
    const std::vector<unsigned> bells{depth - 1, 1};
    assert(x.sq_bells == bells && x.cq_bells == bells);
    assert(x.sq[depth - 1].cid == depth - 2 && x.sq[0].cid == depth - 1);
    assert(!b.link.fault && b.link.phase == 0 && x.pages_requested == 0);
    for (unsigned i = 0; i <= depth; ++i) {
        assert(b.s[i].code == Result::Success);
        assert(x.disk[depth - i] == b.pages[i]);
    }
}

void test_failed_sq_readback() {
    Batch b(2);
    b.pages[0] = pattern(42);
    b.xfer.fail = Failure::SqReadback;
    b.submit(nvme::kWrite);
    b.finish();
    assert(b.link.fault && b.xfer.sq_writes && b.xfer.sq_bells.empty());
    assert(b.xfer.disk[1] == pattern(2) && b.xfer.disk[0] == pattern(1));
    for (const auto& s : b.s)
        assert(s.code == Result::TransportError);
}

void test_rejected_batches() {
    Batch b(3);
    protocol::submit(b.xfer, &b.link, b.r.data(), b.s.data(), 0, 2, nvme::kRead);
    b.finish();
    for (const auto& s : b.s)
        assert(s.code == Result::Success);
    protocol::submit(b.xfer, &b.link, b.r.data(), b.s.data(), 3, 2, nvme::kRead);
    b.finish();
    assert(b.s[0].code == Result::NotCompleted && b.s[1].code == Result::NotCompleted);
    assert(b.s[2].code == Result::Success);

    b.submit(0xff);
    b.finish();
    for (const auto& s : b.s)
        assert(s.code == Result::NotCompleted);
    for (auto& s : b.s)
        s.code = Result::Success;
    b.r.back().block_id = b.link.geometry.block_count;
    b.submit(nvme::kWrite);
    b.finish();
    for (const auto& s : b.s)
        assert(s.code == Result::NotCompleted);
    assert(!b.link.fault && !b.xfer.sq_writes && !b.xfer.cq_reads && b.xfer.sq_bells.empty());
}

void test_nvme_error() {
    Batch b(depth);
    b.submit(nvme::kRead);
    // The first CQE belongs to the last request in wave one, not to request zero.
    constexpr unsigned failed = depth - 2;
    b.xfer.cq[0].status |= (3u << 9) | (0xadu << 1);
    b.finish();
    assert(!b.link.fault && b.xfer.sq_bells == std::vector<unsigned>{depth - 1});
    assert(b.xfer.cq_bells == b.xfer.sq_bells && b.xfer.pages_requested == failed);
    assert(b.s[failed].code == Result::NvmeError && b.s[failed].nvme_sct == 3 && b.s[failed].nvme_sc == 0xad);
    assert(b.s.back().code == Result::NotCompleted && b.pages[failed] == Page{} && b.pages.back() == Page{});
    for (unsigned i = 0; i < failed; ++i) {
        assert(b.s[i].code == Result::Success);
        assert(b.pages[i] == pattern(depth - i));
    }
}

void test_second_write_wave_failure() {
    Batch b(depth);
    b.submit(nvme::kWrite);
    b.xfer.fail = Failure::WritePage; // First wave is already on the SQ.
    b.finish();
    assert(b.link.fault && b.xfer.sq_bells == std::vector<unsigned>{depth - 1});
    for (unsigned i = 0; i < depth - 1; ++i)
        assert(b.s[i].code == Result::Success);
    assert(b.s.back().code == Result::TransportError);
}

void test_cq_read_failure() {
    Batch b(1);
    b.submit(nvme::kRead);
    b.xfer.fail = Failure::ReadCq;
    b.finish();
    assert(b.link.fault && b.s.front().code == Result::TransportError);
    assert(!b.xfer.pages_requested && b.xfer.cq_bells.empty());
}

void test_bad_completion(bool stale) {
    Batch b(2);
    b.submit(nvme::kRead);
    auto& cq = b.xfer.cq;
    if (stale)
        cq[1].status ^= 1; // Never becomes ready within the poll budget.
    else
        cq[1].cid = cq[0].cid; // Duplicate after one valid completion.
    b.finish();
    assert(b.link.fault && b.xfer.cq_bells.empty());
    assert(b.xfer.cq_reads == (stale ? 2u : 1u));
    assert(b.s[1].code == Result::Success && b.pages[1] == pattern(1));
    assert(b.s[0].code == Result::TransportError && b.pages[0] == Page{});
}
} // namespace

int main() {
    test_read(Failure::None);
    test_read(Failure::CqAck);
    test_read(Failure::ReadPages);
    test_write_waves();
    test_failed_sq_readback();
    test_rejected_batches();
    test_nvme_error();
    test_second_write_wave_failure();
    test_cq_read_failure();
    test_bad_completion(false);
    test_bad_completion(true);
}

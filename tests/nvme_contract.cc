#include "mflashkv/batch.hpp"
#include "mflashkv/nvme.hpp"
#include "../src/musa/pending_reads.hpp"
#include <cstdio>
#include <initializer_list>

using namespace mflashkv;

int main() {
    for (const unsigned depth : {256u, 512u, 1024u, 2048u}) {
        if (nvme::wave_size(0, depth) != 0 || nvme::wave_size(depth - 1, depth) != depth - 1 ||
            nvme::wave_size(depth, depth) != depth - 1 || nvme::wave_size(depth + 1, depth) != depth - 1 ||
            nvme::ring_advance(depth - 2, 3, depth) != 1)
            return 1;
    }
    for (unsigned slot = 0; slot < 2048; ++slot) {
        const auto cid = nvme::advance_cid(65534, slot);
        if (cid != (slot == 0 ? 65534 : slot - 1) || nvme::cid_slot(cid, 65534) != slot)
            return 1;
    }
    if (nvme::cid_slot(65535, 65534) != 65535)
        return 1;
    for (unsigned lba_bytes : {512u, 4096u}) {
        nvme::Command cmd{};
        for (const auto opcode : {nvme::kWrite, nvme::kRead}) {
            nvme::fill_rw(cmd, opcode, 42, 1, 0x12345000, 19, kBlockBytes / lba_bytes);
            if (cmd.opcode != opcode || cmd.cid != 42 || cmd.nsid != 1 || cmd.prp1 != 0x12345000 ||
                cmd.prp2 != 0 || cmd.slba != (lba_bytes == 512 ? 152u : 19u) ||
                cmd.nlb != (lba_bytes == 512 ? 7 : 0) || cmd.control != (opcode == nvme::kWrite ? 0x4000 : 0))
                return 1;
        }
    }
    using musa::detail::PendingReads;
    using musa::detail::fail_pending;
    IoStatus results[8] = {{IoCode::Pending}, {IoCode::Pending}, {IoCode::Pending}, {IoCode::Pending},
                           {IoCode::Pending}, {IoCode::Pending}, {IoCode::Pending}, {IoCode::NotCompleted}};
    // The first snapshot fetches sparse, out-of-order CIDs in wave one.
    uint16_t slots[] = {3, 0, 2};
    PendingReads pending{slots, results, 3};
    pending.settle(IoCode::Success);
    if (pending.count != 0 || results[3].code != IoCode::Success || results[0].code != IoCode::Success ||
        results[1].code != IoCode::Pending)
        return 1;
    // Its final read is still in flight when the next wave's chain fails.
    slots[0] = 1;
    pending.count = 1;
    pending.settle(IoCode::TransportError);
    fail_pending(results + 4, 3);
    for (unsigned i : {1u, 4u, 5u, 6u})
        if (results[i].code != IoCode::TransportError)
            return 1;
    if (results[0].code != IoCode::Success || results[3].code != IoCode::Success ||
        results[2].code != IoCode::Success || results[7].code != IoCode::NotCompleted)
        return 1;
    // A final ACK failure in the same wave must also leave confirmed reads and NVMe errors alone.
    results[1] = {IoCode::Pending};
    results[4] = {IoCode::NvmeError, 2, 0x2d};
    fail_pending(results, 5);
    if (results[0].code != IoCode::Success || results[3].code != IoCode::Success ||
        results[1].code != IoCode::TransportError || results[4].code != IoCode::NvmeError ||
        results[4].nvme_sct != 2 || results[4].nvme_sc != 0x2d)
        return 1;
    std::puts("NVMe host contract passed");
}

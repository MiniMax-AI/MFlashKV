#include "mflashkv/batch.hpp"
#include "mflashkv/nvme.hpp"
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
    std::puts("NVMe host contract passed");
}

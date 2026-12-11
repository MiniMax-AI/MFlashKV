#include "mflashkv/nvme.hpp"
#include <cassert>

using namespace mflashkv::nvme;

int main() {
    // 0xffff is reserved. Map out-of-order completions back to their slots across wrap.
    assert(advance_cid(65534, 0) == 65534 && advance_cid(65534, 1) == 0);
    assert(advance_cid(65534, 2) == 1 && cid_slot(1, 65534) == 2);
    assert(cid_slot(65534, 65534) == 0 && cid_slot(0, 65534) == 1);
    assert(cid_slot(65535, 65534) == 65535);

    assert(wave_size(0, 256) == 0 && wave_size(1, 256) == 1);
    assert(wave_size(255, 256) == 255 && wave_size(256, 256) == 255);
    assert(wave_size(257, 256) == 255 && ring_advance(255, 2, 256) == 1);

    Command cmd{};
    constexpr uint64_t block = 1ull << 32, dma = 1ull << 40;
    fill_rw(cmd, kWrite, 17, 5, dma, block, 8); // 512-byte sectors per 4 KiB block.
    assert(cmd.opcode == kWrite && cmd.cid == 17 && cmd.nsid == 5 && cmd.prp1 == dma);
    assert(cmd.slba == block * 8 && cmd.nlb == 7 && cmd.control == kForceUnitAccess);
    fill_rw(cmd, kRead, 18, 3, dma + 4096, block + 1, 1); // Reuse the slot; clear write-only FUA.
    assert(cmd.opcode == kRead && cmd.cid == 18 && cmd.nsid == 3 && cmd.prp1 == dma + 4096);
    assert(cmd.slba == block + 1 && cmd.nlb == 0 && cmd.control == 0);
}

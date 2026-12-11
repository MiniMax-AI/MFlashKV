#include "queue.hpp"
#include <cassert>
#include <cerrno>
#include <initializer_list>

using namespace mflashkv::ascend;

int main() {
    Geometry g{9, 2, 1, 1, 512, {}};
    g.slot_dma[depth - 1] = 0x1000;
    Link link{};
    for (unsigned lba : {512u, 1024u, 2048u, 4096u}) {
        g.lba_bytes = lba;
        link.head = link.tail = link.fault = 1;
        assert(initialize_link(link, g, 65534) == 0);
        assert(link.phase == 1 && link.next_cid == 65534 && !link.fault && !link.head && !link.tail);
        assert(link.geometry.first_block == 9 && link.geometry.block_count == 2);
        assert(link.geometry.lba_bytes == lba && link.geometry.slot_dma[depth - 1] == 0x1000);
    }

    assert(initialize_link(link, g, UINT16_MAX) == -EINVAL);
    auto invalid = [&](auto field, auto value) {
        Geometry bad = g;
        bad.*field = value;
        assert(initialize_link(link, bad) == -EINVAL);
    };
    invalid(&Geometry::nsid, 0);
    invalid(&Geometry::qid, 0);
    invalid(&Geometry::qid, 65536);
    invalid(&Geometry::block_count, 0);
    invalid(&Geometry::lba_bytes, 1000);

    g.lba_bytes = 512;
    const auto last = UINT64_MAX / 8;
    g.first_block = last - 1;
    assert(initialize_link(link, g) == 0); // Exactly two addressable blocks left.
    g.first_block = last;
    assert(initialize_link(link, g) == -ERANGE);
    g.first_block = last + 1;
    g.block_count = 1;
    assert(initialize_link(link, g) == -ERANGE);
}

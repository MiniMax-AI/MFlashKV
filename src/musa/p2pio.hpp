#pragma once
#include <sys/ioctl.h>

// SmartIO musa-p2pio takeover ABI. MAP always has room for the three
// control regions and fourteen payload regions, even with one payload pool.
namespace mflashkv::musa::detail {
struct Prepare {
    unsigned sbdf, depth, flags, pad;
    unsigned qid, nsid, block_size, dstrd, admin_status[2], mdts_blocks;
    unsigned long long nsze;
    char model[40];
};
struct Map {
    unsigned long long va[17], len[17];
    unsigned qid, n;
    unsigned long long iova[17];
    unsigned segs[17];
    unsigned long long nonce[17];
};
struct Verify {
    unsigned qid, pad;
    unsigned admin_status[2], warm_status, tail, head, phase, lost;
};
static_assert(sizeof(Prepare) == 96 && sizeof(Map) == 624 && sizeof(Verify) == 36);
inline constexpr auto kQuiescentRelease = _IO('M', 0x79);
inline constexpr auto kPrepare = _IOWR('N', 0x51, Prepare);
inline constexpr auto kMap = _IOWR('N', 0x52, Map);
inline constexpr auto kRelease = _IO('N', 0x54);
inline constexpr auto kVerify = _IOWR('N', 0x55, Verify);
} // namespace mflashkv::musa::detail

#pragma once
#include <cstdint>
#include <type_traits>

// Bisheng and XTDK encode global-memory address space in the pointee type.
#if defined(__CCE_AICORE__)
#define MFLASHKV_GM __gm__
#elif defined(__xpu__)
#define MFLASHKV_GM __global_ptr__
#else
#define MFLASHKV_GM
#endif

namespace mflashkv {
// Backend device links share this handle in IoBatch. Each backend owns its concrete layout.
struct IoLinkDevice {};
inline constexpr uint32_t kBlockBytes = 4096;
enum class Operation : uint32_t { Read, Write };
enum class IoCode : uint32_t { Pending, Success, NvmeError, TransportError, NotCompleted };
// One result per AIV cache line, including between adjacent per-link arrays.
struct alignas(64) IoStatus {
    IoCode code = IoCode::NotCompleted;
    uint8_t nvme_sct = 0;
    uint8_t nvme_sc = 0;
    uint16_t reserved = 0;
};
struct IoRequest {
    uint64_t block_id = 0;                  // relative to first_block in units of the link's block size
    MFLASHKV_GM uint8_t* address = nullptr; // one full block (4 KiB by default, optionally 8 KiB on Kunlunxin)
    uint32_t lkey = 0;                      // RoCE registration key, zero for local NVMe and Ascend
};
struct RequestView {
    MFLASHKV_GM const IoRequest* items = nullptr;
    MFLASHKV_GM const uint32_t* count = nullptr; // Device scalar, stable from submit through finish
    uint32_t capacity = 0;
};
struct IoBatch {
    MFLASHKV_GM IoLinkDevice* link = nullptr;
    RequestView requests{};
    MFLASHKV_GM IoStatus* results =
        nullptr; // Device array of capacity entries; results[i] describes items[i]
};
static_assert(sizeof(IoRequest) == 24);
static_assert(sizeof(IoStatus) == 64 && alignof(IoStatus) == 64);
static_assert(std::is_trivially_copyable_v<IoBatch>);

} // namespace mflashkv

#undef MFLASHKV_GM

#pragma once

#include <cstdint>

namespace FiMlaQkvPrologKv {

inline constexpr uint32_t kMaxHeads = 20;
inline constexpr uint32_t kHead = 256;
inline constexpr uint32_t kContent = 192;
inline constexpr uint32_t kRope = kHead - kContent;
inline constexpr uint32_t kPackedA = 1344;
inline constexpr uint32_t kPackedKvHead = kContent + kHead;
inline constexpr uint32_t kLatentWidth = 512;
inline constexpr uint32_t kMaxTokens = 16384;
inline constexpr uint32_t kTilingVersion = 2;

}  // namespace FiMlaQkvPrologKv

struct FiMlaQkvPrologKvEpilogueTilingData {
    uint32_t version;
    uint32_t tokens;
    uint32_t prefix;
    uint32_t frequencies;
    uint32_t heads;
    uint32_t headsPerTask;
};

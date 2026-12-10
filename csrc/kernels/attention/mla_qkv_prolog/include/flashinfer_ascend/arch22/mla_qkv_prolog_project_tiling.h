#pragma once

#include <cstdint>

#ifndef FI_MLA_QKV_PROLOG_PROJECT_TILE_M
#define FI_MLA_QKV_PROLOG_PROJECT_TILE_M 64
#endif

inline constexpr uint32_t kFiMlaQkvPrologProjectTileM = FI_MLA_QKV_PROLOG_PROJECT_TILE_M;
inline constexpr uint32_t kFiMlaQkvPrologProjectTileN = 128;
inline constexpr uint32_t kFiMlaQkvPrologProjectTileK = 256;
inline constexpr uint32_t kFiMlaQkvPrologQHeadWidth = 256;
inline constexpr uint32_t kFiMlaQkvPrologKvHeadWidth = 448;
inline constexpr uint32_t kFiMlaQkvPrologFullHeads = 20;
inline constexpr uint32_t kFiMlaQkvPrologQbInner = 768;
inline constexpr uint32_t kFiMlaQkvPrologQbLargeMinTokens = 256;
inline constexpr uint32_t kFiMlaQkvPrologQbLargeTileM = 128;
inline constexpr uint32_t kFiMlaQkvPrologQbLargeTileN = 256;
inline constexpr uint32_t kFiMlaQkvPrologProjectTilingVersion = 1;

struct FiMlaQkvPrologProjectTilingData {
    uint32_t version;
    uint32_t tokens;
    uint32_t width;
    uint32_t inner;
};

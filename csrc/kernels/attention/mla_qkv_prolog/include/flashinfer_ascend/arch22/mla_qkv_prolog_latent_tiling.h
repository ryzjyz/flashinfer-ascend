#pragma once

#include <cstdint>

// Both host registration and device compilation receive the package target.
#define FI_MLA_QKV_PROLOG_LATENT_910B_ascend910b 1
#define FI_MLA_QKV_PROLOG_LATENT_JOIN_IMPL(a, b) a##b
#define FI_MLA_QKV_PROLOG_LATENT_JOIN(a, b) FI_MLA_QKV_PROLOG_LATENT_JOIN_IMPL(a, b)
#define FI_MLA_QKV_PROLOG_LATENT_910B FI_MLA_QKV_PROLOG_LATENT_JOIN(FI_MLA_QKV_PROLOG_LATENT_910B_, FI_COMPUTE_UNIT)

namespace FiMlaQkvPrologLatent {
inline constexpr uint32_t kHidden = 2048;
inline constexpr uint32_t kQWidth = 768;
inline constexpr uint32_t kKvWidth = 512;
inline constexpr uint32_t kLatentWidth = kQWidth + kKvWidth;
inline constexpr uint32_t kPackedWidth = 1344;
inline constexpr uint32_t kTileM = 64;
inline constexpr uint32_t kTileN = 128;
inline constexpr uint32_t kMaxShortTokens = 128;
inline constexpr uint32_t kWideTileM = 128;
inline constexpr uint32_t kWideTileN = 256;
inline constexpr uint32_t kTilesPerWave = 4;
inline constexpr uint32_t kWideMinTokens = kTilesPerWave * kWideTileM;
inline constexpr uint32_t kMaxFusedTokens = 16384;
inline constexpr uint32_t kTilingVersion = 1;
inline constexpr uint32_t kSplit48Key = 3;
inline constexpr uint32_t kSplit64Key = 4;
}  // namespace FiMlaQkvPrologLatent

struct FiMlaQkvPrologLatentTilingData {
    uint32_t version;
    uint32_t tokens;
    float epsQ;
    float epsKv;
};

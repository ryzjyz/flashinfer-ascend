#pragma once

#include <cstdint>

inline constexpr uint32_t kFiMlaQkvPrologFusedTilingVersion = 1;

struct FiMlaQkvPrologFusedTilingData {
    uint32_t version;
    uint32_t tokens;
    uint32_t prefix;
    uint32_t heads;
    uint32_t frequencies;
    uint32_t headsPerTask;
    uint32_t hasResidual;
    uint32_t largeQb;
    uint64_t hardwareSyncAddr;
    float epsInput;
    float epsQ;
    float epsKv;
};

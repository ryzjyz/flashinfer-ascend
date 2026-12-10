#pragma once

#include <cstdint>

constexpr uint32_t kFiMlaQkvPrologHidden = 2048;
constexpr uint32_t kFiMlaQkvPrologMaxRows = 16384;

struct FiMlaQkvPrologInputNormTilingData {
    uint32_t rows;
    float epsilon;
};

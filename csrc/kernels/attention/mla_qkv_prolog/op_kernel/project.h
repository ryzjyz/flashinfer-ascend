#pragma once

#include "kernel_operator.h"
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/gemm/kernel/basic_matmul.hpp"
#include "catlass/layout/layout.hpp"
#include "flashinfer_ascend/arch22/mla_qkv_prolog_project_tiling.h"

namespace FiMlaQkvPrologProject {
template <uint32_t TileM, uint32_t TileN>
__aicore__ inline void Project(GM_ADDR activations, GM_ADDR weight, GM_ADDR projection,
                              const FiMlaQkvPrologProjectTilingData& data)
{
    using namespace Catlass;
    using Policy = Gemm::MmadAtlasA2Pingpong<true>;
    using L1Tile = GemmShape<TileM, TileN, kFiMlaQkvPrologProjectTileK>;
    using L0Tile = GemmShape<TileM, TileN, 64>;
    using Row = layout::RowMajor;
    using Column = layout::ColumnMajor;
    using Activations = Gemm::GemmType<bfloat16_t, Row>;
    using Weight = Gemm::GemmType<bfloat16_t, Column>;
    using Projection = Gemm::GemmType<bfloat16_t, Row>;
    using Mmad = Gemm::Block::BlockMmad<Policy, L1Tile, L0Tile, Activations, Weight, Projection>;
    using Scheduler = Gemm::Block::GemmIdentityBlockSwizzle<3, 0>;
    using Kernel = Gemm::Kernel::BasicMatmul<Mmad, void, Scheduler>;

    // The physical [width, inner] weight is the column-major view of [inner, width].
    typename Kernel::Params params{
        GemmCoord{data.tokens, data.width, data.inner},
        activations, Row{data.tokens, data.inner},
        weight, Column{data.inner, data.width},
        projection, Row{data.tokens, data.width},
    };
    Kernel{}(params);
}
}  // namespace

#pragma once

#include "kernel_operator.h"
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "flashinfer_ascend/arch22/mla_qkv_prolog_latent_tiling.h"

namespace FiMlaQkvPrologLatent {

__aicore__ inline void ProjectLatents(GM_ADDR hidden, GM_ADDR weight, GM_ADDR packed, uint32_t tokens)
{
    using namespace Catlass;
    using Policy = Gemm::MmadAtlasA2Pingpong<true>;
    using L1Tile = GemmShape<kTileM, kTileN, 256>;
    using L0Tile = GemmShape<kTileM, kTileN, 64>;
    using Row = layout::RowMajor;
    using Column = layout::ColumnMajor;
    using Activations = Gemm::GemmType<bfloat16_t, Row>;
    using Weight = Gemm::GemmType<bfloat16_t, Column>;
    using Mmad = Gemm::Block::BlockMmad<Policy, L1Tile, L0Tile, Activations, Weight, Activations>;
    using Scheduler = Gemm::Block::GemmIdentityBlockSwizzle<3, 0>;

    Scheduler scheduler(GemmCoord{tokens, kPackedWidth, kHidden}, MakeCoord(kTileM, kTileN));
    const auto block = static_cast<uint32_t>(AscendC::GetBlockIdx());
    const auto blocks = static_cast<uint32_t>(AscendC::GetBlockNum());
    const uint32_t mTiles = (tokens + kTileM - 1) / kTileM;
    const uint32_t latentTiles = mTiles * (kLatentWidth / kTileN);
    const uint32_t totalTiles = scheduler.GetCoreLoops();
    const Row layoutA{tokens, kHidden};
    const Column layoutB{kHidden, kPackedWidth};
    const Row layoutC{tokens, kPackedWidth};
    AscendC::GlobalTensor<bfloat16_t> a, b, c;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hidden));
    b.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight));
    c.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(packed));
    Arch::Resource<typename Mmad::ArchTag> resource;
    Mmad mm(resource);

    // T <= 128 maps to one swizzle group in N-major order.
    bool ready = false;
    for (uint32_t tile = block; tile < totalTiles; tile += blocks) {
        if (!ready && tile >= latentTiles) {
            // Publish only after the latent FIXP stores. The AIV pairs then use
            // an AIV-only barrier to wait for the other pairs' strips.
            AscendC::CrossCoreSetFlag<0x02, PIPE_FIX>(0);
            ready = true;
        }
        const GemmCoord coord = scheduler.GetBlockCoord(tile);
        const uint32_t m = coord.m() * kTileM;
        const uint32_t n = coord.n() * kTileN;
        mm(a[layoutA.GetOffset(MatrixCoord{m, 0})], layoutA,
           b[layoutB.GetOffset(MatrixCoord{0, n})], layoutB,
           c[layoutC.GetOffset(MatrixCoord{m, n})], layoutC,
           scheduler.GetActualBlockShape(coord));
    }
    if (!ready) {
        AscendC::CrossCoreSetFlag<0x02, PIPE_FIX>(0);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

}  // namespace FiMlaQkvPrologLatent

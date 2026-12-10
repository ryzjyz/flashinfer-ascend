#pragma once

#include "ordered_kv_a_mmad.h"
#include "project_latents.h"

namespace FiMlaQkvPrologLatent {

// Host tiling selects this schedule only when both Q and KV have two row tiles.
template <uint32_t KvTileRows>
__aicore__ inline void ProjectSplitLatents(GM_ADDR hidden, GM_ADDR weight, GM_ADDR packed, uint32_t rows)
{
    using namespace Catlass;
    using namespace KvProjection;
    using QTile = Gemm::Block::BlockMmad<Policy, GemmShape<kTileM, kTileN, 256>,
        GemmShape<kTileM, kTileN, 128>, A, B, A>;
    constexpr uint32_t mTiles = 2;
    constexpr uint32_t qTiles = mTiles * (kQWidth / kTileN);
    constexpr uint32_t kvLatentTiles = mTiles * (kKvWidth / kTileColumns);
    constexpr uint32_t kvTiles = mTiles * ((kPackedWidth - kQWidth) / kTileColumns);
    const uint32_t block = AscendC::GetBlockIdx();
    const uint32_t blocks = AscendC::GetBlockNum();
    const Row layoutA{rows, kHidden};
    const Column layoutB{kHidden, kPackedWidth};
    const Row layoutC{rows, kPackedWidth};
    AscendC::GlobalTensor<bfloat16_t> a, b, c;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hidden));
    b.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight));
    c.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(packed));
    Arch::Resource<Arch::AtlasA2> resource;
    bool notified = false;
    for (uint32_t tile = block; tile < qTiles + kvTiles; tile += blocks) {
        if (tile < qTiles) {
            const uint32_t m = (tile % mTiles) * kTileM;
            const uint32_t n = (tile / mTiles) * kTileN;
            const uint32_t tileRows = AscendC::Std::min(kTileM, rows - m);
            QTile mm(resource);
            mm(a[layoutA.GetOffset(MatrixCoord{m, 0})], layoutA,
               b[layoutB.GetOffset(MatrixCoord{0, n})], layoutB,
               c[layoutC.GetOffset(MatrixCoord{m, n})], layoutC, GemmCoord{tileRows, kTileN, kHidden});
            continue;
        }
        if (tile >= qTiles + kvLatentTiles && !notified) {
            // Publish the latent tiles before computing the shared rotary tail.
            AscendC::CrossCoreSetFlag<0x02, PIPE_FIX>(0);
            notified = true;
        }
        const uint32_t local = tile - qTiles;
        const uint32_t m = (local % mTiles) * KvTileRows;
        const uint32_t columnTile = local / mTiles;
        const uint32_t n = kQWidth + columnTile * kTileColumns;
        const uint32_t tileRows = AscendC::Std::min(KvTileRows, rows - m);
        OrderedMmad<KvTileRows> mm(resource);
        mm(a[layoutA.GetOffset(MatrixCoord{m, 0})], layoutA,
           b[layoutB.GetOffset(MatrixCoord{0, n})], layoutB,
           c[layoutC.GetOffset(MatrixCoord{m, n})], layoutC, tileRows, columnTile);
    }
    if (!notified) {
        AscendC::CrossCoreSetFlag<0x02, PIPE_FIX>(0);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

}  // namespace FiMlaQkvPrologLatent

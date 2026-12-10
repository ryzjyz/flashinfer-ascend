#pragma once

#include "catlass/arch/cross_core_sync.hpp"
#include "batched_rms_norm.h"
#include "project_latents.h"

namespace FiMlaQkvPrologLatent {

// The counter can hold 15 outstanding signals. Ack within eight waves
// so a fast producer cannot exhaust the ready flag counter.
using WaveFlag = Catlass::Arch::CrossCoreFlagWithReverse<8>;
constexpr uint32_t kRmsBatch = 16;

template <uint32_t TileM, uint32_t TileN>
__aicore__ inline void ProjectLatentWaves(GM_ADDR hidden, GM_ADDR weight, GM_ADDR packed, uint32_t tokens)
{
    using namespace Catlass;
    using Policy = Gemm::MmadAtlasA2Pingpong<true>;
    using L1Tile = GemmShape<TileM, TileN, 256>;
    using L0Tile = GemmShape<TileM, TileN, 64>;
    using Row = layout::RowMajor;
    using Column = layout::ColumnMajor;
    using Activations = Gemm::GemmType<bfloat16_t, Row>;
    using Weight = Gemm::GemmType<bfloat16_t, Column>;
    using Mmad = Gemm::Block::BlockMmad<Policy, L1Tile, L0Tile, Activations, Weight, Activations>;

    constexpr uint32_t kWaveRows = kTilesPerWave * TileM;
    constexpr uint32_t kLatentColumns = kLatentWidth / TileN;
    constexpr uint32_t kTailWidth = kPackedWidth - kLatentWidth;
    const uint32_t block = AscendC::GetBlockIdx();
    const uint32_t blocks = AscendC::GetBlockNum();
    const Row layoutA{tokens, kHidden};
    const Column layoutB{kHidden, kPackedWidth};
    const Row layoutC{tokens, kPackedWidth};
    AscendC::GlobalTensor<bfloat16_t> a, b, c;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hidden));
    b.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight));
    c.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(packed));
    Arch::Resource<typename Mmad::ArchTag> resource;
    Mmad mm(resource);
    WaveFlag ready(0, 1);

    for (uint32_t start = 0; start < tokens; start += kWaveRows) {
        const uint32_t waveTokens = AscendC::Std::min(kWaveRows, tokens - start);
        const uint32_t mTiles = (waveTokens + TileM - 1) / TileM;
        const uint32_t waveTiles = mTiles * kLatentColumns;
        for (uint32_t tile = block; tile < waveTiles; tile += blocks) {
            const uint32_t m = (tile % mTiles) * TileM;
            const uint32_t n = (tile / mTiles) * TileN;
            const uint32_t row = start + m;
            const uint32_t rows = AscendC::Std::min(TileM, waveTokens - m);
            mm(a[layoutA.GetOffset(MatrixCoord{row, 0})], layoutA,
               b[layoutB.GetOffset(MatrixCoord{0, n})], layoutB,
               c[layoutC.GetOffset(MatrixCoord{row, n})], layoutC,
               GemmCoord{rows, TileN, kHidden});
        }
        Arch::CrossCoreSetFlagWithReverse<0x02, PIPE_FIX>(ready);
    }
    // Tail consumers wait for the entire op. Assign every AIC its share
    // of the shared K tails while AIV processes the last latent rows.
    for (uint32_t row = block * TileM; row < tokens; row += blocks * TileM) {
        const uint32_t rows = AscendC::Std::min(TileM, tokens - row);
        mm(a[layoutA.GetOffset(MatrixCoord{row, 0})], layoutA,
           b[layoutB.GetOffset(MatrixCoord{0, kLatentWidth})], layoutB,
           c[layoutC.GetOffset(MatrixCoord{row, kLatentWidth})], layoutC,
           GemmCoord{rows, kTailWidth, kHidden});
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

template <uint32_t TileM, uint32_t Width, uint32_t Offset>
__aicore__ inline void RunLatentWaves(GM_ADDR packed, GM_ADDR gamma, GM_ADDR output,
                                     float eps, uint32_t tokens, uint32_t worker, uint32_t workers)
{
    constexpr uint32_t kWaveRows = kTilesPerWave * TileM;
    AscendC::TPipe pipe;
    BatchedLatentNorm<Width, Offset, kRmsBatch> norm;
    norm.Init(packed, gamma, output, pipe);
    WaveFlag ready(0, 1);
    for (uint32_t start = 0; start < tokens; start += kWaveRows) {
        Catlass::Arch::CrossCoreWaitFlagWithReverse<0x02, PIPE_MTE3>(ready);
        AscendC::SyncAll<true>();
        const uint32_t waveTokens = AscendC::Std::min(kWaveRows, tokens - start);
        const uint32_t rows = (waveTokens + workers - 1) / workers;
        const uint32_t first = start + worker * rows;
        const uint32_t last = start + AscendC::Std::min(waveTokens, (worker + 1) * rows);
        for (uint32_t row = first; row < last; row += kRmsBatch) {
            norm.Run(row, AscendC::Std::min(kRmsBatch, last - row), eps);
        }
    }
}

template <uint32_t TileM>
__aicore__ inline void ComputeLatentWaves(
    GM_ADDR packed, GM_ADDR gammaQ, GM_ADDR gammaKv, GM_ADDR q, GM_ADDR kv,
    uint32_t tokens, float epsQ, float epsKv)
{
    const uint32_t block = AscendC::GetBlockIdx();
    const uint32_t worker = block / 2;
    const uint32_t workers = AscendC::GetBlockNum();
    if (block % 2 == 0) {
        RunLatentWaves<TileM, kQWidth, 0>(packed, gammaQ, q, epsQ, tokens, worker, workers);
    } else {
        RunLatentWaves<TileM, kKvWidth, kQWidth>(packed, gammaKv, kv, epsKv, tokens, worker, workers);
    }
}

}  // namespace FiMlaQkvPrologLatent

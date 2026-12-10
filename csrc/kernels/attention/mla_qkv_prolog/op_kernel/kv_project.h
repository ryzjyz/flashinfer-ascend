#pragma once

#include "kernel_operator.h"
#include "catlass/arch/arch.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/block/block_swizzle.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "flashinfer_ascend/arch22/mla_qkv_prolog_kv_epilogue_tiling.h"

namespace FiMlaQkvPrologKvProject {
using namespace AscendC;
using namespace Catlass;
using namespace FiMlaQkvPrologKv;

using Policy = Gemm::MmadAtlasA2Pingpong<true>;
using Row = layout::RowMajor;
using Column = layout::ColumnMajor;
using Act = Gemm::GemmType<bfloat16_t, Row>;
using Weight = Gemm::GemmType<bfloat16_t, Column>;
using Scheduler = Gemm::Block::GemmIdentityBlockSwizzle<3, 0>;

template <uint32_t TileM>
__aicore__ inline void DirectKvProducer(
    GM_ADDR x, GM_ADDR w, GM_ADDR k, GM_ADDR v, uint32_t tokens, uint32_t prefix, uint32_t heads)
{
    constexpr uint32_t kOutputTileN = 256;
    // Each head owns two tiles in the scheduler. The K tile consumes only
    // the first 192 packed columns and the V tile consumes the next 256.
    const uint32_t logicalN = heads * 2 * kOutputTileN;
    using DirectMmad = Gemm::Block::BlockMmad<Policy,
        GemmShape<TileM, kOutputTileN, 256>, GemmShape<TileM, kOutputTileN, 64>, Act, Weight, Act>;

    Scheduler schedule(GemmCoord{tokens, logicalN, kLatentWidth}, MatrixCoord{TileM, kOutputTileN});
    Arch::Resource<Arch::AtlasA2> resource;
    DirectMmad mm(resource);

    GlobalTensor<bfloat16_t> gmX, gmW, gmK, gmV;
    gmX.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x));
    gmW.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(w));
    gmK.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k));
    gmV.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v));
    const uint32_t outputRow = heads * kHead;
    Row xLayout{tokens, kLatentWidth}, outputLayout{tokens + prefix, outputRow};
    Column wLayout{kLatentWidth, heads * kPackedKvHead};
    const uint32_t tiles = schedule.GetCoreLoops();
    for (uint32_t tile = GetBlockIdx(); tile < tiles; tile += GetBlockNum()) {
        const auto coord = schedule.GetBlockCoord(tile);
        const auto nominal = schedule.GetActualBlockShape(coord);
        const uint32_t row = coord.m() * TileM;
        const uint32_t head = coord.n() / 2;
        const bool value = (coord.n() % 2) != 0;
        const uint32_t column = head * kPackedKvHead + (value ? kContent : 0);
        GemmCoord actual{nominal.m(), value ? kHead : kContent, kLatentWidth};
        const auto out = static_cast<uint64_t>(row + prefix) * outputRow + head * kHead;
        mm(gmX[static_cast<uint64_t>(row) * kLatentWidth], xLayout,
           gmW[static_cast<uint64_t>(column) * kLatentWidth], wLayout,
           value ? gmV[out] : gmK[out], outputLayout, actual);
    }
    PipeBarrier<PIPE_ALL>();
}

}  // namespace

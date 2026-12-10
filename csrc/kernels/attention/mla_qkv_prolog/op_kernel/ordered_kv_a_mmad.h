/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Adapted from CATLASS v2.2.0, block_mmad_pingpong.hpp.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSES/CANN-Open-Software-License-2.0.txt for the full text of the License.
 */
#pragma once

#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "flashinfer_ascend/arch22/mla_qkv_prolog_latent_tiling.h"

namespace FiMlaQkvPrologLatent {
namespace KvProjection {
using namespace Catlass;
using Row = layout::RowMajor;
using Column = layout::ColumnMajor;
using A = Gemm::GemmType<bfloat16_t, Row>;
using B = Gemm::GemmType<bfloat16_t, Column>;
using Policy = Gemm::MmadAtlasA2Pingpong<true>;
inline constexpr uint32_t kTileColumns = 64;
inline constexpr uint32_t kChunkK = 512;
inline constexpr uint32_t kMmadK = 128;
inline constexpr uint32_t kChunks = kHidden / kChunkK;
inline constexpr uint32_t kStepsPerChunk = kChunkK / kMmadK;
static_assert(kHidden == 4 * kChunkK);

template <uint32_t TileRows>
using Pingpong = Gemm::Block::BlockMmad<Policy, GemmShape<TileRows, kTileColumns, kChunkK>,
    GemmShape<TileRows, kTileColumns, kMmadK>, A, B, A>;

// The native KV projection reverses the outer K traversal for odd N tiles.
// Each K512 chunk still issues four ascending K128 MMADs.
template <uint32_t TileRows>
struct OrderedMmad : Pingpong<TileRows> {
    using Base = Pingpong<TileRows>;
    using Base::Base;

    __aicore__ inline void operator()(const AscendC::GlobalTensor<bfloat16_t>& a, const Row& layoutA,
                                    const AscendC::GlobalTensor<bfloat16_t>& b, const Column& layoutB,
                                    const AscendC::GlobalTensor<bfloat16_t>& c, const Row& layoutC,
                                    uint32_t rows, uint32_t columnTile)
    {
        using namespace AscendC;
        using Hard = HardEvent;
        static_assert(Base::STAGES == 2);
        const uint32_t paddedRows = RoundUp<Base::L1AAlignHelper::M_ALIGNED>(rows);
        const auto aL1 = Base::LayoutAInL1::template MakeLayout<bfloat16_t>(TileRows, kChunkK);
        const auto bL1 = Base::LayoutBInL1::template MakeLayout<bfloat16_t>(kChunkK, kTileColumns);
        const auto aL0 = Base::LayoutAInL0::template MakeLayout<bfloat16_t>(paddedRows, kMmadK);
        const auto bL0 = Base::LayoutBInL0::template MakeLayout<bfloat16_t>(kMmadK, kTileColumns);
        const auto cL0 = Base::LayoutCInL0::MakeLayoutInL0C(MakeCoord(paddedRows, kTileColumns));
        const auto cTile = layoutC.GetTileLayout(MakeCoord(rows, kTileColumns));
        LoadChunk(a, layoutA, b, layoutB, rows, 0, ChunkIndex(columnTile, 0));
        for (uint32_t step = 0; step < kChunks; ++step) {
            const uint32_t l1 = step % Base::STAGES;
            if (step + 1 < kChunks) {
                LoadChunk(a, layoutA, b, layoutB, rows, 1 - l1, ChunkIndex(columnTile, step + 1));
            }
            for (uint32_t part = 0; part < kStepsPerChunk; ++part) {
                const uint32_t l0 = part % Base::STAGES;
                const uint32_t k = part * kMmadK;
                const bool lastPart = part + 1 == kStepsPerChunk;
                WaitFlag<Hard::M_MTE1>(this->l0AEventList[l0]);
                if (part == 0) {
                    WaitFlag<Hard::MTE2_MTE1>(this->l1AEventList[l1]);
                }
                this->copyL1ToL0A(this->l0ATensorList[l0],
                    this->l1ATensorList[l1][aL1.GetOffset(MatrixCoord{0, k})], aL0, aL1);
                if (lastPart) {
                    SetFlag<Hard::MTE1_MTE2>(this->l1AEventList[l1]);
                }
                WaitFlag<Hard::M_MTE1>(this->l0BEventList[l0]);
                if (part == 0) {
                    WaitFlag<Hard::MTE2_MTE1>(this->l1BEventList[l1]);
                }
                this->copyL1ToL0B(this->l0BTensorList[l0],
                    this->l1BTensorList[l1][bL1.GetOffset(MatrixCoord{k, 0})], bL0, bL1);
                if (lastPart) {
                    SetFlag<Hard::MTE1_MTE2>(this->l1BEventList[l1]);
                }
                SetFlag<Hard::MTE1_M>(EVENT_ID0);
                WaitFlag<Hard::MTE1_M>(EVENT_ID0);
                const bool lastMmad = step + 1 == kChunks && lastPart;
                this->tileMmad(this->l0CTensor, this->l0ATensorList[l0], this->l0BTensorList[l0],
                    paddedRows, kTileColumns, kMmadK, step == 0 && part == 0, lastMmad ? 0b11 : 0b10);
                SetFlag<Hard::M_MTE1>(this->l0BEventList[l0]);
                SetFlag<Hard::M_MTE1>(this->l0AEventList[l0]);
            }
        }
        this->copyL0CToGm(c, this->l0CTensor, cTile, cL0, 0b11);
    }

private:
    __aicore__ static inline uint32_t ChunkIndex(uint32_t columnTile, uint32_t step)
    {
        const uint32_t orderedStep = columnTile % 2 == 0 ? step : kChunks - 1 - step;
        return (orderedStep + columnTile / 2) % kChunks;
    }

    __aicore__ inline void LoadChunk(AscendC::GlobalTensor<bfloat16_t> a, const Row& layoutA,
                                    AscendC::GlobalTensor<bfloat16_t> b, const Column& layoutB,
                                    uint32_t rows, uint32_t slot, uint32_t chunk)
    {
        using namespace AscendC;
        const uint32_t k = chunk * kChunkK;
        const auto aL1 = Base::LayoutAInL1::template MakeLayout<bfloat16_t>(TileRows, kChunkK);
        const auto bL1 = Base::LayoutBInL1::template MakeLayout<bfloat16_t>(kChunkK, kTileColumns);
        const auto aTile = layoutA.GetTileLayout(MakeCoord(rows, kChunkK));
        const auto bTile = layoutB.GetTileLayout(MakeCoord(kChunkK, kTileColumns));
        WaitFlag<HardEvent::MTE1_MTE2>(this->l1AEventList[slot]);
        this->copyGmToL1A(this->l1ATensorList[slot], a[layoutA.GetOffset(MatrixCoord{0, k})], aL1, aTile);
        SetFlag<HardEvent::MTE2_MTE1>(this->l1AEventList[slot]);
        WaitFlag<HardEvent::MTE1_MTE2>(this->l1BEventList[slot]);
        this->copyGmToL1B(this->l1BTensorList[slot], b[layoutB.GetOffset(MatrixCoord{k, 0})], bL1, bTile);
        SetFlag<HardEvent::MTE2_MTE1>(this->l1BEventList[slot]);
    }
};
}  // namespace KvProjection
}  // namespace FiMlaQkvPrologLatent

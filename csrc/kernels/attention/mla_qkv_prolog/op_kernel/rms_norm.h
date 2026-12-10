#pragma once

#include "kernel_operator.h"
#include "flashinfer_ascend/arch22/mla_qkv_prolog_latent_tiling.h"

namespace FiMlaQkvPrologLatent {

template <AscendC::HardEvent event>
__aicore__ inline void Synchronize()
{
    AscendC::SetFlag<event>(0);
    AscendC::WaitFlag<event>(0);
}

template <uint32_t Width, uint32_t Offset>
class LatentNorm {
public:
    __aicore__ inline void Init(GM_ADDR gamma, AscendC::TPipe& pipe)
    {
        using namespace AscendC;
        pipe.InitBuffer(bf16_, Width * sizeof(bfloat16_t));
        pipe.InitBuffer(input_, Width * sizeof(float));
        pipe.InitBuffer(gamma_, Width * sizeof(float));
        pipe.InitBuffer(squared_, Width * sizeof(float));
        pipe.InitBuffer(reduceScratch_, Width * sizeof(float));
        pipe.InitBuffer(sum_, 24 * sizeof(float));

        GlobalTensor<bfloat16_t> gammaGm;
        gammaGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gamma));
        auto bf16 = bf16_.Get<bfloat16_t>();
        DataCopy(bf16, gammaGm, Width);
        Synchronize<HardEvent::MTE2_V>();
        Cast(gamma_.Get<float>(), bf16, RoundMode::CAST_NONE, Width);
        Synchronize<HardEvent::V_MTE2>();
    }

    __aicore__ inline void Run(
        GM_ADDR packed, GM_ADDR output, float eps, uint32_t tokens,
        uint32_t firstRow, uint32_t stride)
    {
        using namespace AscendC;
        GlobalTensor<bfloat16_t> packedGm, outputGm;
        packedGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(packed));
        outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
        auto bf16 = bf16_.Get<bfloat16_t>();
        auto x = input_.Get<float>();
        auto gamma = gamma_.Get<float>();
        auto squared = squared_.Get<float>();
        auto reduceScratch = reduceScratch_.Get<float>();
        auto sum = sum_.Get<float>();
        for (uint32_t row = firstRow; row < tokens; row += stride) {
            const uint64_t packedOffset = static_cast<uint64_t>(row) * kPackedWidth + Offset;
            const uint64_t outputOffset = static_cast<uint64_t>(row) * Width;
            DataCopy(bf16, packedGm[packedOffset], Width);
            Synchronize<HardEvent::MTE2_V>();
            Cast(x, bf16, RoundMode::CAST_NONE, Width);
            PipeBarrier<PIPE_V>();
            Mul(squared, x, x, Width);
            PipeBarrier<PIPE_V>();
            // CANN MergeN accumulates each lane across the 64-column groups first.
            constexpr uint32_t lanes = 64;
            Duplicate(reduceScratch, 0.0F, lanes);
            PipeBarrier<PIPE_V>();
            for (uint32_t col = 0; col < Width; col += lanes) {
                Add(reduceScratch, squared[col], reduceScratch, lanes);
                PipeBarrier<PIPE_V>();
            }
            WholeReduceSum(sum, reduceScratch, lanes, 1, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            Muls(sum, sum, 1.0f / static_cast<float>(Width), 1);
            PipeBarrier<PIPE_V>();
            Adds(sum, sum, eps, 1);
            PipeBarrier<PIPE_V>();
            Sqrt(sum[8], sum, 1);
            Duplicate(sum[16], 1.0f, 1);
            PipeBarrier<PIPE_V>();
            Div(sum, sum[16], sum[8], 1);
            Synchronize<HardEvent::V_S>();
            const float inverseDeviation = sum.GetValue(0);
            Synchronize<HardEvent::S_V>();
            Muls(x, x, inverseDeviation, Width);
            PipeBarrier<PIPE_V>();
            Mul(x, x, gamma, Width);
            PipeBarrier<PIPE_V>();
            Cast(bf16, x, RoundMode::CAST_RINT, Width);
            Synchronize<HardEvent::V_MTE3>();
            DataCopy(outputGm[outputOffset], bf16, Width);
            Synchronize<HardEvent::MTE3_MTE2>();
        }
    }

private:
    AscendC::TBuf<AscendC::TPosition::VECCALC> bf16_, input_, gamma_, squared_, reduceScratch_, sum_;
};

template <bool WaitForProjection>
__aicore__ inline void WaitForLatents()
{
    if constexpr (WaitForProjection) {
        AscendC::CrossCoreWaitFlag(0);
        AscendC::SyncAll<true>();
    }
}

template <bool WaitForProjection, uint32_t Width, uint32_t Offset>
__aicore__ inline void ComputeLatent(
    GM_ADDR packed, GM_ADDR gamma, GM_ADDR output, float eps, uint32_t tokens,
    uint32_t firstRow, uint32_t stride)
{
    AscendC::TPipe pipe;
    LatentNorm<Width, Offset> norm;
    if (firstRow < tokens) {
        // Prefetch gamma while A computes the latent tiles.
        norm.Init(gamma, pipe);
    }
    WaitForLatents<WaitForProjection>();
    if (firstRow < tokens) {
        norm.Run(packed, output, eps, tokens, firstRow, stride);
    }
}

template <bool WaitForProjection>
__aicore__ inline void ComputeLatents(
    GM_ADDR packed, GM_ADDR gammaQ, GM_ADDR gammaKv, GM_ADDR q, GM_ADDR kv,
    uint32_t tokens, float epsQ, float epsKv, uint32_t aivBlocks)
{
    const auto block = static_cast<uint32_t>(AscendC::GetBlockIdx());
    const uint32_t firstRow = block / 2;
    const uint32_t stride = aivBlocks / 2;
    if (block % 2 == 0) {
        ComputeLatent<WaitForProjection, kQWidth, 0>(packed, gammaQ, q, epsQ, tokens, firstRow, stride);
    } else {
        ComputeLatent<WaitForProjection, kKvWidth, kQWidth>(packed, gammaKv, kv, epsKv, tokens, firstRow, stride);
    }
}

}  // namespace FiMlaQkvPrologLatent

#pragma once

#include "kernel_operator.h"
#include "flashinfer_ascend/arch22/mla_qkv_prolog_input_norm_tiling.h"

namespace FiMlaQkvPrologInputNorm {
using namespace AscendC;

template <HardEvent event>
__aicore__ inline void Sync()
{
    SetFlag<event>(0);
    WaitFlag<event>(0);
}

__aicore__ inline void Run(GM_ADDR hidden, GM_ADDR residual, GM_ADDR gamma, GM_ADDR normalized,
                          uint32_t rows, float epsilon, uint32_t block, uint32_t blocks)
{
    GlobalTensor<bfloat16_t> xGm, rGm, gGm, yGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hidden));
    rGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(residual));
    gGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gamma));
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(normalized));

    TPipe pipe;
    TBuf<TPosition::VECCALC> bfBuf, fpBuf;
    constexpr uint32_t width = kFiMlaQkvPrologHidden;
    pipe.InitBuffer(bfBuf, 3 * width * sizeof(bfloat16_t));
    pipe.InitBuffer(fpBuf, (4 * width + 32) * sizeof(float));
    auto xBf = bfBuf.Get<bfloat16_t>();
    auto residualBf = xBf[width];
    auto gammaBf = xBf[2 * width];
    auto x = fpBuf.Get<float>();
    auto tmp = x[width];
    auto gammaFp = x[2 * width];
    auto scratch = x[3 * width];
    auto scalar = x[4 * width];
    DataCopy(gammaBf, gGm, width);
    Sync<HardEvent::MTE2_V>();
    Cast(gammaFp, gammaBf, RoundMode::CAST_NONE, width);

    for (uint32_t row = block; row < rows; row += blocks) {
        const uint32_t offset = row * width;
        DataCopy(xBf, xGm[offset], width);
        DataCopy(residualBf, rGm[offset], width);
        Sync<HardEvent::MTE2_V>();
        Cast(x, xBf, RoundMode::CAST_NONE, width);
        Cast(tmp, residualBf, RoundMode::CAST_NONE, width);
        PipeBarrier<PIPE_V>();
        Add(x, x, tmp, width);
        PipeBarrier<PIPE_V>();
        Mul(tmp, x, x, width);
        PipeBarrier<PIPE_V>();
        ReduceSum(scalar, tmp, scratch, static_cast<int32_t>(width));
        PipeBarrier<PIPE_V>();
        Muls(scalar, scalar, 1.0F / width, 1);
        PipeBarrier<PIPE_V>();
        Adds(scalar, scalar, epsilon, 1);
        PipeBarrier<PIPE_V>();
        Sqrt(scalar[8], scalar, 1);
        Duplicate(scalar[16], 1.0F, 1);
        PipeBarrier<PIPE_V>();
        Div(scalar, scalar[16], scalar[8], 1);
        Sync<HardEvent::V_S>();
        const float invRms = scalar.GetValue(0);
        Muls(x, x, invRms, width);
        PipeBarrier<PIPE_V>();
        // The capture rounds to BF16 before applying the learned gamma.
        Cast(xBf, x, RoundMode::CAST_RINT, width);
        PipeBarrier<PIPE_V>();
        Cast(x, xBf, RoundMode::CAST_NONE, width);
        PipeBarrier<PIPE_V>();
        Mul(tmp, x, gammaFp, width);
        PipeBarrier<PIPE_V>();
        Cast(xBf, tmp, RoundMode::CAST_RINT, width);
        Sync<HardEvent::V_MTE3>();
        DataCopy(yGm[offset], xBf, width);
        Sync<HardEvent::MTE3_MTE2>();
    }
}

}  // namespace FiMlaQkvPrologInputNorm

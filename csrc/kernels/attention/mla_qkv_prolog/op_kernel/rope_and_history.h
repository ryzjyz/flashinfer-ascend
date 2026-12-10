#pragma once

#include "kernel_operator.h"
#include "flashinfer_ascend/arch22/mla_qkv_prolog_kv_epilogue_tiling.h"

namespace FiMlaQkvPrologRope {
using namespace AscendC;
using namespace FiMlaQkvPrologKv;

constexpr uint32_t kCopyRows = 4;
constexpr uint32_t kBf16PerBlock = 16;

class RopeAndHistory {
public:
    __aicore__ inline void Process(
        GM_ADDR qInput, GM_ADDR packedA, GM_ADDR cos, GM_ADDR sin,
        GM_ADDR prefixK, GM_ADDR prefixV, GM_ADDR qOutput, GM_ADDR k, GM_ADDR v,
        const FiMlaQkvPrologKvEpilogueTilingData& data, TPipe& pipe)
    {
        qAliasesInput_ = qInput == qOutput;
        qInput_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qInput));
        a_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(packedA));
        cos_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cos));
        sin_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sin));
        q_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qOutput));
        k_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k));
        v_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v));
        if (data.prefix) {
            prefixK_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(prefixK));
            prefixV_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(prefixV));
        }

        const auto block = static_cast<uint32_t>(GetBlockIdx());
        const auto blocks = static_cast<uint32_t>(GetBlockNum()) * GetSubBlockNum();
        const uint32_t headGroups = data.heads / data.headsPerTask;
        const uint32_t outputRow = data.heads * kHead;
        const uint32_t tasks = data.tokens * headGroups;
        const uint32_t ropeElements = (data.headsPerTask + 1) * kRope;
        pipe.InitBuffer(ropeInput_, ropeElements * sizeof(bfloat16_t));
        pipe.InitBuffer(ropeX_, ropeElements * sizeof(float));
        pipe.InitBuffer(ropeDirect_, ropeElements * sizeof(float));
        pipe.InitBuffer(ropeOther_, ropeElements * sizeof(float));
        pipe.InitBuffer(offsets_, ropeElements * sizeof(uint32_t));
        pipe.InitBuffer(freqOffsets_, kRope * sizeof(uint32_t));
        pipe.InitBuffer(freqInput_, 2 * kRope * sizeof(float));
        pipe.InitBuffer(freqExpanded_, 2 * kRope * sizeof(float));
        pipe.InitBuffer(sign_, kRope * sizeof(float));
        const uint32_t stagingElements = data.prefix ? kCopyRows * outputRow : data.headsPerTask * kHead;
        if (!qAliasesInput_) {
            pipe.InitBuffer(qContent_, data.headsPerTask * kContent * sizeof(bfloat16_t));
        }
        pipe.InitBuffer(key_, stagingElements * sizeof(bfloat16_t));
        pipe.InitBuffer(value_, stagingElements * sizeof(bfloat16_t));

        if (block < tasks) {
            PrepareRope(data.frequencies, ropeElements);
            for (uint32_t i = block; i < tasks; i += blocks) {
                ProcessToken(i / headGroups, (i % headGroups) * data.headsPerTask, data, ropeElements);
            }
        }
        if (data.prefix) {
            const uint32_t rowsPerBlock = (data.prefix + blocks - 1) / blocks;
            const uint32_t end = Min(data.prefix, (block + 1) * rowsPerBlock);
            auto kLocal = key_.Get<bfloat16_t>();
            auto vLocal = value_.Get<bfloat16_t>();
            for (uint32_t row = block * rowsPerBlock; row < end; row += kCopyRows) {
                const uint32_t elements = Min(end - row, kCopyRows) * outputRow;
                const uint64_t offset = static_cast<uint64_t>(row) * outputRow;
                DataCopy(kLocal, prefixK_[offset], elements);
                DataCopy(vLocal, prefixV_[offset], elements);
                Synchronize<HardEvent::MTE2_MTE3>();
                DataCopy(k_[offset], kLocal, elements);
                DataCopy(v_[offset], vLocal, elements);
                Synchronize<HardEvent::MTE3_MTE2>();
            }
        }
    }

private:
    __aicore__ static inline uint32_t Min(uint32_t a, uint32_t b)
    {
        return a < b ? a : b;
    }

    template <HardEvent event>
    __aicore__ static inline void Synchronize()
    {
        // Each event is immediately consumed before this ID is reused.
        SetFlag<event>(0);
        WaitFlag<event>(0);
    }

    __aicore__ inline void PrepareRope(uint32_t frequencies, uint32_t ropeElements)
    {
        auto offset = offsets_.Get<uint32_t>();
        auto freq = freqOffsets_.Get<uint32_t>();
        auto sign = sign_.Get<float>();
        for (uint32_t lane = 0; lane < kRope; ++lane) {
            offset.SetValue(lane, (lane ^ 1U) * sizeof(float));
            freq.SetValue(lane, (lane / 2) * (frequencies / 32) * sizeof(float));
            sign.SetValue(lane, (lane & 1U) ? 1.0f : -1.0f);
        }
        Synchronize<HardEvent::S_V>();
        auto offsetSigned = offset.ReinterpretCast<int32_t>();
        for (uint32_t count = kRope; count < ropeElements; count *= 2) {
            Adds(offsetSigned[count], offsetSigned, static_cast<int32_t>(count * sizeof(float)),
                 Min(count, ropeElements - count));
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void ProcessToken(
        uint32_t row, uint32_t firstHead, const FiMlaQkvPrologKvEpilogueTilingData& data, uint32_t ropeElements)
    {
        const auto heads = static_cast<uint16_t>(data.headsPerTask);
        const uint32_t qRopeElements = data.headsPerTask * kRope;
        const uint64_t qOffset = (static_cast<uint64_t>(row) * data.heads + firstHead) * kHead;
        const uint64_t kvOutput = (static_cast<uint64_t>(row + data.prefix) * data.heads + firstHead) * kHead;
        const uint64_t freqOffset = static_cast<uint64_t>(row) * data.frequencies;
        auto rope = ropeInput_.Get<bfloat16_t>();
        auto freqInput = freqInput_.Get<float>();
        auto freq = freqExpanded_.Get<float>();
        auto key = key_.Get<bfloat16_t>();

        if (!qAliasesInput_) {
            DataCopy(qContent_.Get<bfloat16_t>(), qInput_[qOffset],
                     DataCopyParams(heads, kContent / kBf16PerBlock, kRope / kBf16PerBlock, 0));
        }
        DataCopy(rope, qInput_[qOffset + kContent],
                 DataCopyParams(heads, kRope / kBf16PerBlock, kContent / kBf16PerBlock, 0));
        DataCopy(rope[qRopeElements], a_[static_cast<uint64_t>(row) * kPackedA + kPackedA - kRope], kRope);
        DataCopy(freqInput, cos_[freqOffset], data.frequencies);
        DataCopy(freqInput[kRope], sin_[freqOffset], data.frequencies);
        Synchronize<HardEvent::MTE2_V>();

        auto x = ropeX_.Get<float>();
        auto direct = ropeDirect_.Get<float>();
        auto other = ropeOther_.Get<float>();
        const auto indices = freqOffsets_.Get<uint32_t>();
        // Each frequency is shared by the real/imaginary parts of one interleaved pair.
        Gather(freq, freqInput, indices, 0U, kRope);
        Gather(freq[kRope], freqInput[kRope], indices, 0U, kRope);
        Cast(x, rope, RoundMode::CAST_NONE, ropeElements);
        PipeBarrier<PIPE_V>();
        Mul(freq[kRope], freq[kRope], sign_.Get<float>(), kRope);
        Gather(other, x, offsets_.Get<uint32_t>(), 0U, ropeElements);

        // Keep both FP32 products and their sum distinct before rounding to BF16.
        const uint8_t repeats = static_cast<uint8_t>(data.headsPerTask + 1);
        const BinaryRepeatParams freqBroadcast(1, 1, 1, 8, 8, 0);
        Mul(direct, x, freq, static_cast<uint64_t>(kRope), repeats, freqBroadcast);
        PipeBarrier<PIPE_V>();
        Mul(other, other, freq[kRope], static_cast<uint64_t>(kRope), repeats, freqBroadcast);
        PipeBarrier<PIPE_V>();
        Add(direct, direct, other, ropeElements);
        PipeBarrier<PIPE_V>();
        Cast(rope, direct, RoundMode::CAST_RINT, ropeElements);
        PipeBarrier<PIPE_V>();
        // The shared K rotary tail fills the missing 64 channels of each head.
        Copy(key[kContent].ReinterpretCast<uint16_t>(), rope[qRopeElements].ReinterpretCast<uint16_t>(),
             static_cast<uint64_t>(kRope), static_cast<uint8_t>(data.headsPerTask), {1, 1, kHead / kBf16PerBlock, 0});
        Synchronize<HardEvent::V_MTE3>();

        if (!qAliasesInput_) {
            DataCopy(q_[qOffset], qContent_.Get<bfloat16_t>(),
                     DataCopyParams(heads, kContent / kBf16PerBlock, 0, kRope / kBf16PerBlock));
        }
        DataCopy(q_[qOffset + kContent], rope,
                 DataCopyParams(heads, kRope / kBf16PerBlock, 0, kContent / kBf16PerBlock));
        DataCopy(k_[kvOutput + kContent], key[kContent],
                 DataCopyParams(heads, kRope / kBf16PerBlock, kContent / kBf16PerBlock, kContent / kBf16PerBlock));
        Synchronize<HardEvent::MTE3_MTE2>();
    }

    bool qAliasesInput_;
    GlobalTensor<bfloat16_t> qInput_, a_, prefixK_, prefixV_, q_, k_, v_;
    GlobalTensor<float> cos_, sin_;
    TBuf<TPosition::VECCALC> ropeInput_, ropeX_, ropeDirect_, ropeOther_, offsets_;
    TBuf<TPosition::VECCALC> freqOffsets_, freqInput_, freqExpanded_, sign_, qContent_, key_, value_;
};

}  // namespace FiMlaQkvPrologRope

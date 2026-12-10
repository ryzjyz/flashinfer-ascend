#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

#if !defined(__CCE_AICORE__) || __CCE_AICORE__ != 220
#error "MLA QKV Prolog requires Ascend A2/A3"
#endif

#include "flashinfer_ascend/arch22/mla_qkv_prolog_fused_tiling.h"
#include "input_norm.h"
#include "kv_project.h"
#include "latent_dispatch.h"
#include "project.h"
#include "rope_and_history.h"

extern "C" __global__ __aicore__ void fi_mla_qkv_prolog_fused(
    GM_ADDR hidden, GM_ADDR weightA, GM_ADDR weightQb, GM_ADDR weightKvB, GM_ADDR gammaQ, GM_ADDR gammaKv,
    GM_ADDR cos, GM_ADDR sin, GM_ADDR prefixK, GM_ADDR prefixV, GM_ADDR residual, GM_ADDR gammaInput,
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR workspace, GM_ADDR tiling)
{
    using namespace AscendC;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(FiMlaQkvPrologFusedTilingData);
    GET_TILING_DATA(data, tiling);
    if (data.version != kFiMlaQkvPrologFusedTilingVersion || workspace == nullptr || data.hardwareSyncAddr == 0) {
        return;
    }
    SetSysWorkspace(workspace);
    SetSyncBaseAddr(data.hardwareSyncAddr);
    GM_ADDR scratch = GetUserWorkspace(workspace);
    const uint32_t rows = data.tokens;

    if (data.hasResidual) {
        if ASCEND_IS_AIV {
            const auto block = static_cast<uint32_t>(GetBlockIdx());
            const auto blocks = static_cast<uint32_t>(GetBlockNum() * GetSubBlockNum());
            if (block < rows) {
                FiMlaQkvPrologInputNorm::Run(hidden, residual, gammaInput, scratch, rows, data.epsInput, block, blocks);
            }
        }
        SyncAll<false>();
        hidden = scratch;
        scratch += static_cast<uint64_t>(rows) * kFiMlaQkvPrologHidden * sizeof(bfloat16_t);
    }

    using namespace FiMlaQkvPrologLatent;
    GM_ADDR packed = scratch;
    GM_ADDR qNorm = packed + static_cast<uint64_t>(rows) * kPackedWidth * sizeof(bfloat16_t);
    GM_ADDR kvNorm = qNorm + static_cast<uint64_t>(rows) * kQWidth * sizeof(bfloat16_t);
    const FiMlaQkvPrologLatentTilingData latent{kTilingVersion, rows, data.epsQ, data.epsKv};
    Run(hidden, weightA, gammaQ, gammaKv, packed, qNorm, kvNorm, latent);

    // All Q/KV latent rows are visible before the output projections read them.
    SyncAll<false>();
    constexpr uint16_t kQProjectionDone = 3;
    constexpr uint16_t kKvProjectionDone = 2;
    if ASCEND_IS_AIC {
        const FiMlaQkvPrologProjectTilingData projection{
            kFiMlaQkvPrologProjectTilingVersion, rows, data.heads * kFiMlaQkvPrologQHeadWidth, kQWidth};
        if (data.largeQb) {
            FiMlaQkvPrologProject::Project<kFiMlaQkvPrologQbLargeTileM, kFiMlaQkvPrologQbLargeTileN>(
                qNorm, weightQb, q, projection);
        } else {
            FiMlaQkvPrologProject::Project<kFiMlaQkvPrologProjectTileM, kFiMlaQkvPrologProjectTileN>(
                qNorm, weightQb, q, projection);
        }
        CrossCoreSetFlag<0x2, PIPE_FIX>(kQProjectionDone);
        if (rows <= 32) {
            FiMlaQkvPrologKvProject::DirectKvProducer<32>(kvNorm, weightKvB, k, v, rows, data.prefix, data.heads);
        } else {
            FiMlaQkvPrologKvProject::DirectKvProducer<128>(kvNorm, weightKvB, k, v, rows, data.prefix, data.heads);
        }
        CrossCoreSetFlag<0x2, PIPE_FIX>(kKvProjectionDone);
    }
    if ASCEND_IS_AIV {
        // Each pair signals its Q stores. The AIV barrier waits for all pairs.
        CrossCoreWaitFlag(kQProjectionDone);
        SyncAll<true>();
        const FiMlaQkvPrologKvEpilogueTilingData epilogue{
            FiMlaQkvPrologKv::kTilingVersion, rows, data.prefix, data.frequencies, data.heads, data.headsPerTask};
        TPipe pipe;
        FiMlaQkvPrologRope::RopeAndHistory{}.Process(q, packed, cos, sin, prefixK, prefixV, q, k, v, epilogue, pipe);
        CrossCoreWaitFlag(kKvProjectionDone);
    }
}

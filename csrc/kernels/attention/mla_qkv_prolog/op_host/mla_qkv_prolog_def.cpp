#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>

#include "acl/acl_rt.h"
#include "platform/platform_infos_def.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "flashinfer_ascend/arch22/mla_qkv_prolog_fused_tiling.h"
#include "flashinfer_ascend/arch22/mla_qkv_prolog_project_tiling.h"
#include "flashinfer_ascend/arch22/mla_qkv_prolog_latent_tiling.h"

#define FI_STRING_INNER(value) #value
#define FI_STRING(value) FI_STRING_INNER(value)

namespace {
using namespace FiMlaQkvPrologLatent;

bool Vector(const gert::Shape* shape, int64_t width)
{
    return shape && shape->GetDimNum() == 1 && shape->GetDim(0) == width;
}

bool Matrix(const gert::Shape* shape, int64_t rows, int64_t width)
{
    return shape && shape->GetDimNum() == 2 && shape->GetDim(0) == rows && shape->GetDim(1) == width;
}

bool HeadTensor(const gert::Shape* shape, int64_t rows, int64_t heads)
{
    return shape && shape->GetDimNum() == 3 && shape->GetDim(0) == rows &&
           shape->GetDim(1) == heads && shape->GetDim(2) == kFiMlaQkvPrologQHeadWidth;
}

const gert::Shape* DenseShape(const gert::StorageShape* storage)
{
    if (!storage || storage->GetOriginShape() != storage->GetStorageShape()) {
        return nullptr;
    }
    return &storage->GetStorageShape();
}

bool IsSupportedHeadCount(int64_t heads)
{
    return heads > 0 && kFiMlaQkvPrologFullHeads % heads == 0;
}

bool Epsilon(const float* value)
{
    return value && std::isnormal(*value) && *value > 0.0F;
}

uint32_t LatentTilingKey(gert::TilingContext* context, uint32_t rows, uint32_t cores)
{
    if (rows > kMaxShortTokens) {
        return rows < kWideMinTokens ? 1 : 2;
    }
#if FI_MLA_QKV_PROLOG_LATENT_910B
    if (cores == 20 && context->GetDeterministicLevel() < 2) {
        const char* closeShift = std::getenv("CLOSE_MATMUL_K_SHIFT");
        if (closeShift && std::strcmp(closeShift, "1") == 0) {
            return 0;
        }
        std::string soc;
        if (context->GetPlatformInfo()->GetPlatformRes("version", "SoC_version", soc) && soc == "Ascend910B3") {
            switch (rows) {
                case 83:
                case 89:
                case 91:
                case 94:
                    return kSplit48Key;
                case 97:
                    return kSplit64Key;
            }
        }
    }
#endif
    return 0;
}

ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const auto* hidden = context->GetInputShape(0);
    const auto* weightQb = context->GetInputShape(2);
    const auto* prefixK = context->GetOptionalInputShape(8);
    const auto* prefixV = context->GetOptionalInputShape(9);
    if (!hidden || hidden->GetDimNum() != 2 || !weightQb || weightQb->GetDimNum() != 2 ||
        (prefixK == nullptr) != (prefixV == nullptr) ||
        (prefixK && (prefixK->GetDimNum() != 3 || prefixV->GetDimNum() != 3))) {
        return ge::GRAPH_FAILED;
    }

    const auto tokens = hidden->GetDim(0);
    const auto width = weightQb->GetDim(0);
    const auto heads = width == -1 ? -1 : width / kFiMlaQkvPrologQHeadWidth;
    const auto prefix = prefixK ? prefixK->GetDim(0) : 0;
    if ((tokens != -1 && (tokens < 1 || tokens > kMaxFusedTokens)) ||
        (width != -1 && (width % kFiMlaQkvPrologQHeadWidth != 0 || !IsSupportedHeadCount(heads))) ||
        prefix < -1 || prefix > kMaxFusedTokens) {
        return ge::GRAPH_FAILED;
    }

    const auto total = tokens == -1 || prefix == -1 ? -1 : tokens + prefix;
    for (size_t i = 0; i < 3; ++i) {
        auto* output = context->GetOutputShape(i);
        if (!output) {
            return ge::GRAPH_FAILED;
        }
        output->SetDimNum(3);
        output->SetDim(0, i == 0 ? tokens : total);
        output->SetDim(1, heads);
        output->SetDim(2, kFiMlaQkvPrologQHeadWidth);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferType(gert::InferDataTypeContext* context)
{
    for (size_t i = 0; i < 3; ++i) {
        if (context->SetOutputDataType(i, ge::DT_BF16) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}
}  // namespace

ge::graphStatus FiMlaQkvPrologFusedTiling(gert::TilingContext* context)
{
    const auto* hidden = DenseShape(context->GetInputShape(0));
    const auto* weightQb = DenseShape(context->GetInputShape(2));
    const auto* cos = DenseShape(context->GetInputShape(6));
    const auto* prefixK = context->GetOptionalInputShape(8);
    const auto* prefixV = context->GetOptionalInputShape(9);
    const auto* residual = context->GetOptionalInputShape(10);
    const auto* gammaInput = context->GetOptionalInputShape(11);
    if (!context->GetPlatformInfo() || !hidden || hidden->GetDimNum() != 2 ||
        !weightQb || weightQb->GetDimNum() != 2 || !cos || cos->GetDimNum() != 2 ||
        (prefixK == nullptr) != (prefixV == nullptr) ||
        (prefixK && prefixK->GetStorageShape().GetDimNum() != 3) ||
        (residual == nullptr) != (gammaInput == nullptr)) {
        return ge::GRAPH_FAILED;
    }

    const auto tokens = hidden->GetDim(0);
    const auto width = weightQb->GetDim(0);
    const auto heads = width / kFiMlaQkvPrologQHeadWidth;
    const auto prefix = prefixK ? prefixK->GetStorageShape().GetDim(0) : 0;
    const auto frequencies = cos->GetDim(1);
    if (tokens < 1 || tokens > kMaxFusedTokens || prefix < 0 || prefix > kMaxFusedTokens ||
        width % kFiMlaQkvPrologQHeadWidth != 0 || !IsSupportedHeadCount(heads) ||
        (frequencies != 32 && frequencies != 64) ||
        !Matrix(hidden, tokens, kHidden) || !Matrix(DenseShape(context->GetInputShape(1)), kPackedWidth, kHidden) ||
        !Matrix(weightQb, width, kQWidth) ||
        !Matrix(DenseShape(context->GetInputShape(3)), heads * kFiMlaQkvPrologKvHeadWidth, kKvWidth) ||
        !Vector(DenseShape(context->GetInputShape(4)), kQWidth) ||
        !Vector(DenseShape(context->GetInputShape(5)), kKvWidth) ||
        !Matrix(cos, tokens, frequencies) || !Matrix(DenseShape(context->GetInputShape(7)), tokens, frequencies) ||
        (prefixK && (!HeadTensor(DenseShape(prefixK), prefix, heads) ||
                     !HeadTensor(DenseShape(prefixV), prefix, heads))) ||
        (residual && (!Matrix(DenseShape(residual), tokens, kHidden) || !Vector(DenseShape(gammaInput), kHidden))) ||
        !HeadTensor(DenseShape(context->GetOutputShape(0)), tokens, heads) ||
        !HeadTensor(DenseShape(context->GetOutputShape(1)), prefix + tokens, heads) ||
        !HeadTensor(DenseShape(context->GetOutputShape(2)), prefix + tokens, heads)) {
        return ge::GRAPH_FAILED;
    }

    const auto* attrs = context->GetAttrs();
    const auto* epsInput = attrs ? attrs->GetAttrPointer<float>(0) : nullptr;
    const auto* epsQ = attrs ? attrs->GetAttrPointer<float>(1) : nullptr;
    const auto* epsKv = attrs ? attrs->GetAttrPointer<float>(2) : nullptr;
    auto* tiling = context->GetTilingData<FiMlaQkvPrologFusedTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    const uint32_t cores = std::min(platform.GetCoreNumAic(), platform.GetCoreNumAiv() / 2);
    if (!Epsilon(epsInput) || !Epsilon(epsQ) || !Epsilon(epsKv) || !tiling || !workspace || cores == 0) {
        return ge::GRAPH_FAILED;
    }
    void* hardwareSyncAddr = nullptr;
    if (aclrtGetHardwareSyncAddr(&hardwareSyncAddr) != ACL_SUCCESS || !hardwareSyncAddr) {
        return ge::GRAPH_FAILED;
    }

    const auto rows = static_cast<uint32_t>(tokens);
    const auto headCount = static_cast<uint32_t>(heads);
    const uint32_t wholeTokenThreshold = cores == 24 ? 40 : 2 * cores;
    const uint32_t headsPerTask = rows >= wholeTokenThreshold ? headCount : std::min(headCount, 5U);
    const auto wideTiles = ((tokens + kFiMlaQkvPrologQbLargeTileM - 1) / kFiMlaQkvPrologQbLargeTileM) *
                           ((width + kFiMlaQkvPrologQbLargeTileN - 1) / kFiMlaQkvPrologQbLargeTileN);
    const bool largeQb = rows >= kFiMlaQkvPrologQbLargeMinTokens && wideTiles >= cores;
    *tiling = {
        kFiMlaQkvPrologFusedTilingVersion, rows, static_cast<uint32_t>(prefix),
        headCount, static_cast<uint32_t>(frequencies), headsPerTask,
        uint32_t(residual != nullptr), uint32_t(largeQb),
        reinterpret_cast<uint64_t>(hardwareSyncAddr), *epsInput, *epsQ, *epsKv,
    };
    // BF16 GM buffers in order: optional normalized input, packed A, normalized Q and KV.
    const uint64_t rowElements = (residual ? kHidden : 0) + kPackedWidth + kQWidth + kKvWidth;
    workspace[0] = platform.GetLibApiWorkSpaceSize() + uint64_t(rows) * rowElements * sizeof(uint16_t);
    context->SetBlockDim(cores);
    context->SetTilingKey(LatentTilingKey(context, rows, cores));
    context->SetScheduleMode(1);
    return ge::GRAPH_SUCCESS;
}

namespace ops {
class FiMlaQkvPrologFused : public OpDef {
public:
    explicit FiMlaQkvPrologFused(const char* name) : OpDef(name)
    {
        const auto addInput = [this](const char* name, ge::DataType dtype, bool optional = false) {
            Input(name).ParamType(optional ? OPTIONAL : REQUIRED).DataType({dtype})
                .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        };
        for (const char* name : {"hidden", "weight_a", "weight_q_b", "weight_kv_b", "gamma_q", "gamma_kv"}) {
            addInput(name, ge::DT_BF16);
        }
        addInput("cos", ge::DT_FLOAT);
        addInput("sin", ge::DT_FLOAT);
        for (const char* name : {"prefix_k", "prefix_v", "residual", "gamma_input"}) {
            addInput(name, ge::DT_BF16, true);
        }
        for (const char* name : {"q", "k", "v"}) {
            Output(name).ParamType(REQUIRED).DataType({ge::DT_BF16})
                .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        }
        Attr("eps_input").AttrType(OPTIONAL).Float(1e-5F);
        Attr("eps_q").AttrType(OPTIONAL).Float(1e-6F);
        Attr("eps_kv").AttrType(OPTIONAL).Float(1e-6F);
        SetInferShape(InferShape).SetInferDataType(InferType);
        OpAICoreConfig config;
        config.DynamicShapeSupportFlag(true);
        AICore().SetTiling(FiMlaQkvPrologFusedTiling).AddConfig(FI_STRING(FI_COMPUTE_UNIT), config);
    }
};
OP_ADD(FiMlaQkvPrologFused);
}  // namespace ops

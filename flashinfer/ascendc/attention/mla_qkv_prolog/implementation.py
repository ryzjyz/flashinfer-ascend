"""A2 and A3 mixed CATLASS and Ascend C MLA QKV prolog."""

from flashinfer.ascendc.definition import AscendCImplementation, BuildConfig, NativeBinding
from flashinfer.jit.recipe import (
    AttributeParameter, BuildDependency, CATLASS_REVISION, ShapeConstraint, TensorParameter,
)
from flashinfer.operators.attention.mla_qkv_prolog.operator import (
    DTYPE_SIGNATURES, MAX_TOKENS, OPERATOR, SUPPORTED_HEADS,
    _FLOAT32_MAX, _FLOAT32_MIN_NORMAL, shape_contract,
)
from flashinfer.operators.author_api import Support
from flashinfer.runtime import GraphCapability, ShapeRange
from flashinfer.runtime.schema import GraphReplaySpec
from flashinfer.runtime.targets import ARCH22_SOCS

from .runner import make_runner


def _admit(_recipe, signature):
    if len(signature.shapes) != 15:
        return ("MLA QKV Prolog requires its complete Tensor signature",)
    reason = shape_contract(signature.shapes, signature.dtypes)
    if reason:
        return (reason,)
    if (len(signature.physical_layouts) != len(signature.dtypes)
            or "0" in dict(signature.specializations).get("tensor_contiguity", "")
            or any(dtype != "none" and layout != "ND"
                   for dtype, layout in zip(signature.dtypes, signature.physical_layouts))):
        return ("MLA QKV Prolog requires contiguous ND Tensors",)
    return ()


_NATIVE_SYSTEM_WORKSPACE = 32 * 1024 * 1024
_NATIVE_USER_WORKSPACE = 2 * MAX_TOKENS * (2048 + 1344 + 768 + 512)


_IMPLEMENTATION_OPTIONS = dict(
    operator=OPERATOR,
    name="catlass",
    build=BuildConfig(
        device="op_kernel/mla_qkv_prolog.cpp",
        host=("op_host/mla_qkv_prolog_def.cpp",),
        op_type="FiMlaQkvPrologFused",
        tiling="FiMlaQkvPrologFusedTiling",
        includes=("include", "op_kernel"),
        implementation="catlass",
        dependencies=(BuildDependency("catlass", CATLASS_REVISION),),
        definitions=("CATLASS_ARCH=2201",),
        compile_options=("-O2",),
        link_options=("-lascendcl",),
        device_entry="fi_mla_qkv_prolog_fused",
        task_type="aic_aiv",
        sync_policy="cross_core_flags",
        workspace_bytes="dynamic",
    ),
    binding=NativeBinding(
        tensors=(
            TensorParameter("hidden", "input", "bfloat16", ("T", 2048)),
            TensorParameter("weight_a", "input", "bfloat16", (1344, 2048)),
            TensorParameter("weight_q_b", "input", "bfloat16", ("NQ", 768)),
            TensorParameter("weight_kv_b", "input", "bfloat16", ("NKV", 512)),
            TensorParameter("gamma_q", "input", "bfloat16", (768,)),
            TensorParameter("gamma_kv", "input", "bfloat16", (512,)),
            TensorParameter("cos", "input", "float32", ("T", "C")),
            TensorParameter("sin", "input", "float32", ("T", "C")),
            TensorParameter("prefix_k", "input", "bfloat16", ("P", "H", 256), optional=True),
            TensorParameter("prefix_v", "input", "bfloat16", ("P", "H", 256), optional=True),
            TensorParameter("residual", "input", "bfloat16", ("T", 2048), optional=True),
            TensorParameter("gamma_input", "input", "bfloat16", (2048,), optional=True),
            TensorParameter("q", "output", "bfloat16", ("T", "H", 256)),
            TensorParameter("k", "output", "bfloat16", ("S", "H", 256)),
            TensorParameter("v", "output", "bfloat16", ("S", "H", 256)),
        ),
        dimensions=(
            ShapeConstraint("T", 1, MAX_TOKENS),
            ShapeConstraint("P", 1, MAX_TOKENS),
            ShapeConstraint("S", 1, 2 * MAX_TOKENS),
            ShapeConstraint("C", 32, 64, 32),
            ShapeConstraint("H", 1, SUPPORTED_HEADS[-1]),
            ShapeConstraint("NQ", 256, SUPPORTED_HEADS[-1] * 256, 256),
            ShapeConstraint("NKV", 448, SUPPORTED_HEADS[-1] * 448, 448),
        ),
        attributes=tuple(
            AttributeParameter(name, "float64", default, _FLOAT32_MIN_NORMAL, _FLOAT32_MAX)
            for name, default in (("eps_input", 1e-5), ("eps_q", 1e-6), ("eps_kv", 1e-6))
        ),
    ),
    admission=_admit,
    runner_factory=make_runner,
    workspace_bound=_NATIVE_SYSTEM_WORKSPACE + _NATIVE_USER_WORKSPACE,
)


def _implementation(target):
    implementation, = AscendCImplementation.for_targets(
        default_target="Ascend910B" if target == "Ascend910B" else None,
        support=Support(
            soc_models=(target,),
            dtypes=("bfloat16", "float32", "none"),
            dtype_signatures=DTYPE_SIGNATURES,
            specializations=(("tensor_contract", ("supported",)),),
            shape_ranges=tuple(ShapeRange("T", index, 0, 1, MAX_TOKENS) for index in (0, 6, 7, 12)),
        ),
        graph_capability=GraphCapability.CAPTURE_SAFE,
        graph_replay=GraphReplaySpec(
            validated_kernel_id=f"ascendc/attention/mla_qkv_prolog/catlass/{target}",
            validation_tests=(
                "tests/operators/test_mla_qkv_prolog.py::test_public_fixed_shape_graph_replay",
            ),
            validated_environment=(
                "Single-launch arch22 capture and replay on Ascend910B3 with CANN 9.3.0 "
                "and TorchNPU 2.10.0. Ascend910C package compiled."
            ),
            strategy="none",
        ),
        **_IMPLEMENTATION_OPTIONS,
    )
    return implementation


IMPLEMENTATIONS = tuple(_implementation(target) for target in ARCH22_SOCS)
IMPLEMENTATION = IMPLEMENTATIONS[0]

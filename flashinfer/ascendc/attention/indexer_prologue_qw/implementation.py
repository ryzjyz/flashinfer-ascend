"""Caller-prequantized IndexerPrologueQW declaration and lazy runner binding."""

from dataclasses import replace

from flashinfer.ascendc.definition import AscendCImplementation, BuildConfig, NativeBinding
from flashinfer.jit.aclnn_contract import AttributeParameter
from flashinfer.jit.recipe import ShapeConstraint, TensorParameter
from flashinfer.operators.attention.indexer_prologue_qw.operator import OPERATOR
from flashinfer.operators.author_api import Support
from flashinfer.runtime import CapabilityCase, GraphCapability
from flashinfer.runtime.schema import GraphReplaySpec
from flashinfer.runtime.targets import ARCH22_SOCS
from .runner import make_prequantized_runner, prequantized_admission

# Native tiling keeps user workspace near 13 MiB at the A2/A3 core counts;
# the bound also covers CANN's system workspace and is checked at build time
# against the observed GetWorkspaceSize result.
MAX_WORKSPACE_BYTES = 128 * 1024 * 1024


def _tensor(name, role, dtype, shape, layouts=("ND",)):
    return TensorParameter(name=name, role=role, dtype=dtype, shape=shape,
                           physical_layouts=layouts)


def _mark_capture_safe(implementations):
    result = []
    for implementation in implementations:
        metadata = dict(implementation.native.descriptor_metadata or {})
        metadata["graph_capability"] = GraphCapability.CAPTURE_SAFE
        metadata["graph_replay"] = GraphReplaySpec(
            validated_kernel_id=implementation.kernel_id,
            validation_tests=(
                "tests/operators/test_indexer_prologue_qw.py::test_graph_capture_replay",
            ),
            validated_environment="Ascend910B/Ascend910C, CANN 9.2, torch_npu 2.9/2.10",
            strategy="none",
        )
        object.__setattr__(
            implementation, "native",
            replace(implementation.native, descriptor_metadata=metadata),
        )
        result.append(implementation)
    return tuple(result)


PREQUANTIZED_IMPLEMENTATIONS = _mark_capture_safe(AscendCImplementation.for_targets(
    operator=OPERATOR,
    name="prequantized/native/op_package",
    default_target="Ascend910B",
    support=Support(
        soc_models=ARCH22_SOCS,
        dtype=("bfloat16", "int8", "float16", "float32"),
        cases=(CapabilityCase(
            name="caller_prequantized_nz_mixed",
            compute_dtypes=("int8",),
            accumulator_dtypes=("int32",),
            fusion_ops=("quantized_matmul", "rope", "dynamic_quantize"),
            auxiliary_outputs=("q_descale", "weights"),
            specializations=(("quant.weight", ("caller_prequantized_nz",)),),
        ),),
    ),
    build=BuildConfig(
        device="op_kernel/indexer_prologue_qw.cpp",
        host=("op_host/indexer_prologue_qw_def.cpp",),
        op_type="FiIndexerPrologueQWPrequantized",
        tiling="TilingForIndexerPrologueQWFullFusion",
        cmake="CMakeLists.txt",
        device_entry="fi_indexer_prologue_qw_prequantized",
        host_entry="aclnnFiIndexerPrologueQWPrequantized",
        launch_abi="aclnn.indexer_prologue_qw_prequantized.v2",
        package_vendor="flashinfer_indexer_prologue_qw_prequantized",
        recipe_id="indexer_prologue_qw_prequantized",
        definitions=("INDEXER_PROLOGUE_QW_PREQUANTIZED=1",),
    ),
    source_dir="csrc/kernels/attention/indexer_prologue_qw",
    binding=NativeBinding(
        tensors=(
            _tensor("qr", "input", "bfloat16", ("T", 1280)),
            _tensor("activation_q", "input", "int8", ("T", 1280)),
            _tensor("weight_q", "input", "int8", (1280, 4096), layouts=("NZ",)),
            _tensor("wq_b_nz", "input", "int8", (1280, 4096), layouts=("NZ",)),
            _tensor("wq_b_scale", "input", "float32", (4096,)),
            _tensor("activation_scale", "input", "float32", ("T",)),
            _tensor("qb", "input", "bfloat16", ("T", 4096)),
            _tensor("x", "input", "bfloat16", ("T", 5120)),
            _tensor("w_w", "input", "bfloat16", (32, 5120)),
            _tensor("wb", "input", "bfloat16", ("T", 32)),
            _tensor("rope_sin", "input", "float32", ("T", 64)),
            _tensor("rope_cos", "input", "float32", ("T", 64)),
            _tensor("q", "output", "int8", ("T", 32, 128)),
            _tensor("q_descale", "output", "float16", ("T", 32)),
            _tensor("weights", "output", "float32", ("T", 32)),
        ),
        dimensions=(ShapeConstraint("T", 1, 1048576),),
        attributes=(
            AttributeParameter("w_scale", "float64", 1.0, -3.4028234663852886e38,
                               3.4028234663852886e38),
        ),
    ),
    runner_factory=make_prequantized_runner,
    admission=prequantized_admission,
    workspace_bound=MAX_WORKSPACE_BYTES,
))

PREQUANTIZED_IMPLEMENTATION = PREQUANTIZED_IMPLEMENTATIONS[0]
IMPLEMENTATIONS = PREQUANTIZED_IMPLEMENTATIONS
IMPLEMENTATION = PREQUANTIZED_IMPLEMENTATION
NATIVE = IMPLEMENTATION.native

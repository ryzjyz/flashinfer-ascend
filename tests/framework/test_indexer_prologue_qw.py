"""Public QW contracts, FakeTensor metadata and native ABI declarations."""

import inspect
from dataclasses import replace

import pytest
import torch

import flashinfer
from flashinfer.ascendc import load_contract
from flashinfer.ascendc.attention.indexer_prologue_qw.implementation import IMPLEMENTATION
from flashinfer.operators.attention.indexer_prologue_qw.operator import OPERATOR
from flashinfer.operators.runtime import fake, signature
from flashinfer.runtime import GraphCapability, HardwareSignature, dispatch

QW_ID = "ascendc/attention/indexer_prologue_qw/prequantized/native/op_package/Ascend910B"


def qw_arguments(tokens=3, softmax_scale=128 ** -0.5, x_dtype=torch.bfloat16):
    return dict(
        x=torch.zeros(tokens, 5120, dtype=x_dtype),
        qr=torch.zeros(tokens, 1280, dtype=torch.bfloat16),
        wq_b_nz=torch.zeros(1280, 4096, dtype=torch.int8),
        wq_b_scale=torch.zeros(4096, dtype=torch.float32),
        w_w=torch.zeros(32, 5120, dtype=torch.bfloat16),
        rope_sin=torch.zeros(tokens, 64),
        rope_cos=torch.zeros(tokens, 64),
        softmax_scale=softmax_scale,
    )


def test_public_exports_share_the_declared_interface():
    assert flashinfer.indexer_prologue_qw is flashinfer.attention.indexer_prologue_qw
    assert not hasattr(flashinfer, "indexer_prologue_qw_prequantized")
    assert not hasattr(flashinfer, "prepare_indexer_prologue_qw_weight")
    assert inspect.signature(flashinfer.indexer_prologue_qw) == OPERATOR.public_signature
    assert "prequantized" not in OPERATOR.public_signature.parameters
    assert OPERATOR.output_names == ("q", "q_descale", "weights")


@pytest.mark.parametrize("x_dtype", [torch.bfloat16, torch.float16])
def test_fake_shapes_dtypes_and_dispatch(x_dtype):
    arguments = qw_arguments(x_dtype=x_dtype)
    outputs = fake(OPERATOR.op, arguments)
    assert [tuple(t.shape) for t in outputs] == [(3, 32, 128), (3, 32), (3, 32)]
    assert [t.dtype for t in outputs] == [torch.int8, torch.float16, torch.float32]
    request, _, _ = signature(OPERATOR.op, arguments)
    request = replace(request, physical_layouts=(
        "ND", "ND", "NZ", "ND", "ND", "ND", "ND", "ND", "ND", "ND"))
    assert dispatch(request, HardwareSignature("Ascend910B", 20)).kernel_id == QW_ID
    with pytest.raises(RuntimeError):
        dispatch(request, HardwareSignature("Ascend950", 32), kernel_id=QW_ID)


def test_native_abi_and_graph_capability_are_exact():
    native = load_contract(QW_ID)[1]
    expected = (
        "qr", "activation_q", "weight_q", "wq_b_nz", "wq_b_scale", "activation_scale",
        "qb", "x", "w_w", "wb", "rope_sin", "rope_cos", "q", "q_descale", "weights",
    )
    assert native.tensor_parameter_names == expected
    assert native.tensor_parameters[2].physical_layouts == ("NZ",)
    assert native.tensor_parameters[3].physical_layouts == ("NZ",)
    assert native.tensor_parameters[2].shape == (1280, 4096)
    assert native.tensor_parameters[3].shape == (1280, 4096)
    assert native.tensor_parameters[-1].dtype == "float32"
    bound = IMPLEMENTATION.bind()
    assert bound.graph_capability is GraphCapability.CAPTURE_SAFE
    assert bound.graph_replay is not None


@pytest.mark.parametrize("change", [
    {"softmax_scale": float("nan")},
    {"softmax_scale": float("inf")},
    {"x": torch.zeros(3, 5120, dtype=torch.float32)},
    {"qr": torch.zeros(3, 64, dtype=torch.bfloat16)},
    {"wq_b_nz": torch.zeros(1280, 4096, dtype=torch.float16)},
    {"wq_b_nz": torch.zeros(4096, 1280, dtype=torch.int8)},
    {"wq_b_scale": torch.zeros(4096, dtype=torch.float16)},
    {"w_w": torch.zeros(32, 5120, dtype=torch.float16)},
    {"rope_sin": torch.zeros(3, 64, dtype=torch.bfloat16)},
])
def test_invalid_metadata_is_rejected(change):
    with pytest.raises(ValueError):
        fake(OPERATOR.op, dict(qw_arguments(), **change))


def test_zero_tokens_are_rejected_for_qw():
    with pytest.raises(ValueError):
        fake(OPERATOR.op, qw_arguments(tokens=0))


@pytest.mark.parametrize("x_dtype", [torch.bfloat16, torch.float16])
def test_cpu_golden_weights_are_fp32_and_match_explicit_bf16_projection(x_dtype):
    from flashinfer.operators.attention.indexer_prologue_qw import cases

    generator = torch.Generator().manual_seed(20261209)
    x = torch.randn(1, 5120, generator=generator).to(x_dtype)
    w_w = torch.randn(32, 5120, generator=generator).to(torch.bfloat16)
    _, _, weights = cases.golden(
        torch, x, torch.zeros(1, 1280, dtype=torch.bfloat16),
        torch.zeros(1280, 4096, dtype=torch.int8), torch.ones(4096), w_w,
        torch.zeros(1, 64), torch.ones(1, 64))
    expected = torch.matmul(x.to(torch.bfloat16), w_w.t()).float() * (
        cases.DEFAULT_SOFTMAX_SCALE * cases.N_HEADS ** -0.5)
    assert weights.dtype == torch.float32
    torch.testing.assert_close(weights, expected, atol=0, rtol=0)


def test_device_user_workspace_and_public_token_length_proofs():
    from pathlib import Path

    source = (Path(__file__).resolve().parents[2]
              / "csrc/kernels/attention/indexer_prologue_qw/op_kernel/indexer_prologue_qw.cpp").read_text()
    assert "reinterpret_cast<__gm__ int32_t*>(GetUserWorkspace(workspace))" in source
    normalized = " ".join(source.split())
    for expression in (
        "static_cast<uint64_t>(tilingData->get_totalInGroup()) * tilingData->get_k()",
        "static_cast<uint64_t>(tilingData->get_totalInGroup()) * 5120",
        "static_cast<uint64_t>(tilingData->get_totalInGroup()) * 32",
    ):
        assert expression in normalized

    max_tokens = 1048576
    assert max_tokens * 1280 == 1342177280
    assert max_tokens * 5120 == 5368709120 > 2 ** 32 - 1
    assert max_tokens * 32 == 33554432
    # uint64_t covers every public-T element count with ample headroom.
    assert max(max_tokens * 1280, max_tokens * 5120, max_tokens * 32) < 2 ** 64

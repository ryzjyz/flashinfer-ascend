"""Real NPUGraph capture/replay tests for latest-main attention.mla_prolog."""
import os
import pytest
import torch
import torch_npu

from flashinfer.ascendc import load_contract
from flashinfer.ascendc.attention.mla_prolog.implementation import KERNEL_ID
from flashinfer.attention.mla_prolog import mla_prolog
from flashinfer.operators.attention.mla_prolog import cases
from flashinfer.runtime import GraphCapability

pytestmark = [pytest.mark.real_compile, pytest.mark.requires_soc("Ascend910B", "Ascend910C")]


@pytest.fixture(autouse=True)
def require_prebuilt_aot(monkeypatch):
    aot = os.environ.get("FLASHINFER_AOT_PATHS")
    adapter = os.environ.get("FLASHINFER_ACLNN_ADAPTER_PATH")
    if not aot or not adapter:
        pytest.fail("set FLASHINFER_AOT_PATHS and FLASHINFER_ACLNN_ADAPTER_PATH")
    monkeypatch.setenv("FLASHINFER_AOT_PATHS", aot)
    monkeypatch.setenv("FLASHINFER_ACLNN_ADAPTER_PATH", adapter)
    monkeypatch.setenv("FLASHINFER_NPU_JIT_DISABLE", "1")


def assert_bitwise(actual, expected):
    left = actual.detach().cpu().view(torch.uint16)
    right = expected.detach().cpu().view(torch.uint16)
    assert torch.equal(left, right)


def test_graph_capability_is_declared_from_replay_evidence():
    descriptor, _, _ = load_contract(KERNEL_ID)
    assert descriptor.graph_capability == GraphCapability.CAPTURE_SAFE


def capture_expected(args, options, out, qr):
    for _ in range(3):
        mla_prolog(*args, q_out=out, qr_out=qr, validate=True, **options)
    torch.npu.synchronize()
    cache = args[-1]
    slots = args[-2]
    return (
        out.clone(), qr.clone(),
        cache[slots[:, 0].long(), slots[:, 1].long(), 0].clone(),
        cache[-1, -1, 0].clone(),
    )


def replay_and_check(args, options, out, qr, expected):
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        mla_prolog(*args, q_out=out, qr_out=qr, validate=False, **options)
    out.zero_()
    qr.zero_()
    for _ in range(20):
        graph.replay()
    torch.npu.synchronize()
    cache = args[-1]
    slots = args[-2]
    expected_q, expected_qr, expected_cache, expected_sentinel = expected
    assert_bitwise(out, expected_q)
    assert_bitwise(qr, expected_qr)
    assert_bitwise(cache[slots[:, 0].long(), slots[:, 1].long(), 0], expected_cache)
    assert_bitwise(cache[-1, -1, 0], expected_sentinel)


@pytest.mark.parametrize("weight_layout", ["nd", "nz"])
@pytest.mark.parametrize("t,heads", [(36, 64), (96, 64), (128, 64), (129, 64),
                                    (192, 64), (193, 64), (384, 64), (385, 64),
                                    (512, 64), (2048, 64), (96, 32), (96, 1)])
def test_capture_and_twenty_replays_match_eager(t, heads, weight_layout):
    args, options, _ = cases.sample(
        torch, torch_npu, t=t, q_head_num=heads, weight_layout=weight_layout)
    out = torch.empty((t, heads, 512), dtype=torch.bfloat16, device="npu")
    qr = torch.empty((t, 1280), dtype=torch.bfloat16, device="npu")
    expected = capture_expected(args, options, out, qr)
    replay_and_check(args, options, out, qr, expected)


@pytest.mark.parametrize("weight_layout", ["nd", "nz"])
def test_capture_replay_after_inplace_x_update(weight_layout):
    args, options, _ = cases.sample(
        torch, torch_npu, t=129, q_head_num=64, weight_layout=weight_layout)
    out = torch.empty((129, 64, 512), dtype=torch.bfloat16, device="npu")
    qr = torch.empty((129, 1280), dtype=torch.bfloat16, device="npu")
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        mla_prolog(*args, q_out=out, qr_out=qr, validate=False, **options)

    # Keep every captured address unchanged while changing the input values.
    args[0].mul_(1.25)
    expected = capture_expected(args, options, out, qr)
    replay_and_check(args, options, out, qr, expected)


def test_validate_must_be_bool():
    args, options, _ = cases.sample(torch, torch_npu, t=1)
    with pytest.raises(ValueError, match="validate must be a bool"):
        mla_prolog(*args, validate=1, **options)

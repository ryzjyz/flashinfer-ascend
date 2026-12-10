"""Fixed-shape graph capture and replay checks for MLA QKV Prolog."""

from types import SimpleNamespace

import pytest
import flashinfer

from flashinfer.ascendc.attention.mla_qkv_prolog import runner as runner_module
from flashinfer.npu import graph_requirements
from flashinfer.operators.attention.mla_qkv_prolog.cases import TOLERANCES, cpu_inputs, golden, verify_effect
from flashinfer.runtime import GraphCapability, current_hardware, get_global_registry
from tests.inventory.mla_qkv_prolog import KERNELS

LOCAL_HEAD_COUNTS = (1, 2, 4, 5, 10, 20)
TP_CASES = ((1, 91, True, 64), (257, 0, False, 32))


@pytest.mark.parametrize("prefix", (0, 91))
@pytest.mark.parametrize("raw", (False, True))
def test_runner_submits_complete_prolog_once(monkeypatch, prefix, raw):
    calls = []
    module, expected_spec, recipe = object(), object(), object()

    def bind(got_module, got_recipe, *, spec):
        assert (got_module, got_recipe, spec) == (module, recipe, expected_spec)

        def launch(*args, **attributes):
            calls.append((args, attributes))

        return launch

    monkeypatch.setattr(runner_module, "package_tensor_runner", bind)
    runner = runner_module.make_runner(module, expected_spec, recipe)
    args = tuple(object() for _ in range(8))
    history = tuple(SimpleNamespace(shape=(prefix, 20, 256)) for _ in range(2))
    normalization = (object(), object()) if raw else (None, None)
    outputs = tuple(object() for _ in range(3))
    attributes = {"eps_input": 1e-5, "eps_q": 2e-6, "eps_kv": 3e-6}

    runner(*args, *history, *normalization, *outputs, **attributes)

    expected_history = history if prefix else (None, None)
    assert calls == [(args + expected_history + normalization + outputs, attributes)]


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend910B", "Ascend910C")
@pytest.mark.parametrize("heads,tokens,prefix,raw,rope_cols", [
    pytest.param(heads, tokens, prefix, raw, rope_cols, id=f"h{heads}-{'decode' if raw else 'prefill'}")
    for heads in LOCAL_HEAD_COUNTS
    for tokens, prefix, raw, rope_cols in TP_CASES
] + [pytest.param(5, 1025, 17, False, 32, id="h5-long-prefill")])
@pytest.mark.parametrize("preallocate", (False, True), ids=("functional", "out"))
def test_public_fixed_shape_graph_replay(npu_runtime, aot_runtime, heads, tokens, prefix, raw, rope_cols, preallocate):
    torch, torch_npu = npu_runtime
    device = f"npu:{torch.npu.current_device()}"
    inputs, options = cpu_inputs(torch, tokens=tokens, prefix=prefix, raw=raw, rope_cols=rope_cols, heads=heads)

    def to_nd(tensor):
        return torch_npu.npu_format_cast(tensor.contiguous().to(device), 2)

    device_inputs = tuple(to_nd(tensor) for tensor in inputs)
    device_options = {name: to_nd(tensor) for name, tensor in options.items()}
    mutable_indices = (0, 6, 7, 8, 9)
    alternate = (-inputs[0], *inputs[1:6], -inputs[7], inputs[6], -inputs[8], -inputs[9])
    alternate_options = {**options, "residual": -options["residual"]} if raw else options
    payloads = ((inputs, options), (alternate, alternate_options))
    mutable_inputs = [device_inputs[index] for index in mutable_indices]
    if raw:
        mutable_inputs.append(device_options["residual"])

    device_payloads = []
    for arguments, attrs in payloads:
        values = [to_nd(arguments[index]) for index in mutable_indices]
        if raw:
            values.append(to_nd(attrs["residual"]))
        device_payloads.append(values)

    def update(index):
        for tensor, value in zip(mutable_inputs, device_payloads[index]):
            tensor.copy_(value)

    expected = [golden(*arguments, **attrs) for arguments, attrs in payloads]

    soc = current_hardware().soc_model
    reviewed = next(kernel for kernel in KERNELS if soc in kernel.capability.soc_models)
    descriptor = get_global_registry().get(reviewed.kernel_id)
    assert graph_requirements(descriptor.kernel_id) == (GraphCapability.CAPTURE_SAFE, ())

    call = flashinfer.attention.mla_qkv_prolog
    out = tuple(to_nd(torch.empty_like(tensor)) for tensor in expected[0]) if preallocate else None

    def run(buffer):
        return call(*device_inputs, out=buffer, backend="ascendc", kernel_id=descriptor.kernel_id, **device_options)

    eager = []
    with torch.inference_mode():
        for index, reference in enumerate(expected):
            update(index)
            snapshot = tuple(tensor.cpu() for tensor in run(out))
            eager.append(snapshot)
            for actual, result, (atol, rtol) in zip(snapshot, reference, TOLERANCES):
                torch.testing.assert_close(actual, result, atol=atol, rtol=rtol)
        assert all(not torch.equal(first, second) for first, second in zip(*eager))

        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        try:
            with torch.npu.graph(graph):
                captured = run(out)
            if preallocate:
                assert all(actual is buffer for actual, buffer in zip(captured, out))
            for index in (0, 1, 0, 1):
                update(index)
                for tensor in captured:
                    tensor.fill_(float("nan"))
                graph.replay()
                torch.npu.synchronize()
                replayed = tuple(tensor.cpu() for tensor in captured)
                for actual, reference in zip(replayed, eager[index]):
                    assert torch.equal(actual.view(torch.int16), reference.view(torch.int16))
                arguments, attrs = payloads[index]
                verify_effect(torch, call, arguments, attrs, replayed)
        finally:
            graph.reset()

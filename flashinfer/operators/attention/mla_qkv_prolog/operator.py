"""Tensor contract for the single-device MLA QKV prolog."""

import math

from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec

OP = "attention.mla_qkv_prolog"
MAX_TOKENS = 16384
SUPPORTED_HEADS = (1, 2, 4, 5, 10, 20)
INPUT_NAMES = (
    "hidden", "weight_a", "weight_q_b", "weight_kv_b", "gamma_q", "gamma_kv",
    "cos", "sin", "prefix_k", "prefix_v", "residual", "gamma_input",
)
OUTPUT_NAMES = ("q", "k", "v")
INPUT_DTYPES = ("bfloat16",) * 6 + ("float32",) * 2 + ("bfloat16",) * 2
DTYPE_SIGNATURES = tuple(
    INPUT_DTYPES + optional + ("bfloat16",) * 3
    for optional in (("none", "none"), ("bfloat16", "bfloat16"))
)
_FLOAT32_MIN_NORMAL = 1.1754943508222875e-38
_FLOAT32_MAX = 3.4028234663852886e38


def shape_contract(shapes, dtypes):
    """Validate the shared logical Tensor signature used by infer and dispatch."""
    names = INPUT_NAMES + OUTPUT_NAMES if len(shapes) == 15 else INPUT_NAMES
    if len(shapes) != len(names) or len(dtypes) != len(names):
        return "MLA QKV Prolog requires its complete Tensor signature"
    hidden, weight_q_b, cos, prefix = (shapes[i] for i in (0, 2, 6, 8))
    if len(hidden) != 2 or not 1 <= hidden[0] <= MAX_TOKENS:
        return f"hidden must have shape [T, 2048] with T in [1, {MAX_TOKENS}]"
    if len(weight_q_b) != 2:
        return "weight_q_b must have shape [H*256, 768]"
    heads, remainder = divmod(weight_q_b[0], 256)
    if remainder or heads not in SUPPORTED_HEADS:
        return f"weight_q_b must have shape [H*256, 768] with H in {SUPPORTED_HEADS}"
    if len(prefix) != 3 or not 0 <= prefix[0] <= MAX_TOKENS:
        return f"prefix_k must have shape [P, {heads}, 256] with P in [0, {MAX_TOKENS}]"
    if len(cos) != 2 or cos[1] not in (32, 64):
        return "cos and sin must have 32 or 64 columns"
    if (dtypes[10] == "none") != (dtypes[11] == "none"):
        return "residual and gamma_input must be provided together"
    tokens, prefix_rows, rope_cols = hidden[0], prefix[0], cos[1]
    raw = dtypes[10] != "none"
    expected_shapes = (
        (tokens, 2048), (1344, 2048), (heads * 256, 768), (heads * 448, 512), (768,), (512,),
        (tokens, rope_cols), (tokens, rope_cols), (prefix_rows, heads, 256), (prefix_rows, heads, 256),
        (tokens, 2048) if raw else (), (2048,) if raw else (),
        (tokens, heads, 256), (prefix_rows + tokens, heads, 256), (prefix_rows + tokens, heads, 256),
    )
    expected_dtypes = DTYPE_SIGNATURES[raw]
    for index, name in enumerate(names):
        if shapes[index] != expected_shapes[index]:
            return f"{name} must have shape {expected_shapes[index]}, got {shapes[index]}"
        if dtypes[index] != expected_dtypes[index]:
            return f"{name} must have dtype {expected_dtypes[index]}, got {dtypes[index]}"
    return None


def _check_output_storage(out, *, physical):
    import torch

    if (not isinstance(out, (tuple, list)) or len(out) != len(OUTPUT_NAMES)
            or any(not isinstance(tensor, torch.Tensor) for tensor in out)):
        raise ValueError("out must supply Q, K and V Tensors")
    for name, tensor in zip(OUTPUT_NAMES, out):
        if physical and tensor.device.type == torch._C._get_privateuse1_backend_name():
            import torch_npu

            if torch_npu.get_npu_format(tensor) != 2:
                raise ValueError(f"out {name} must use contiguous ND storage")
        if not tensor.is_contiguous():
            raise ValueError(f"out {name} must use contiguous ND storage")


def infer(arguments, layouts):
    tensors = tuple(arguments.get(name) for name in INPUT_NAMES)
    shapes = tuple(tuple(t.shape) if t is not None else () for t in tensors)
    dtypes = tuple(str(t.dtype).removeprefix("torch.") if t is not None else "none" for t in tensors)
    problem = shape_contract(shapes, dtypes)
    if problem:
        raise ValueError(problem)
    for name, tensor in zip(INPUT_NAMES, tensors):
        if tensor is not None and (
            not tensor.is_contiguous() or (layouts is not None and layouts.get(name) != "ND")
        ):
            raise ValueError(f"{name} must use contiguous ND storage")
    if arguments.get("out") is not None:
        _check_output_storage(arguments["out"], physical=layouts is not None)

    attributes = {}
    for name in ("eps_input", "eps_q", "eps_kv"):
        value = arguments[name]
        if not math.isfinite(value) or not _FLOAT32_MIN_NORMAL <= value <= _FLOAT32_MAX:
            raise ValueError(f"{name} must be a finite positive normal FP32 value")
        attributes[name] = value

    tokens = shapes[0][0]
    prefix, heads, _ = shapes[8]
    device = tensors[0].device
    return Invocation(
        inputs=tensors,
        outputs=tuple(OutputSpec((rows, heads, 256), "bfloat16", device)
                      for rows in (tokens, prefix + tokens, prefix + tokens)),
        attributes=attributes,
        inference=None,
    )


OPERATOR = OperatorDefinition(
    name="mla_qkv_prolog",
    domain="attention",
    op=OP,
    schema=(
        "(Tensor hidden, Tensor weight_a, Tensor weight_q_b, Tensor weight_kv_b, "
        "Tensor gamma_q, Tensor gamma_kv, Tensor cos, Tensor sin, Tensor prefix_k, Tensor prefix_v, "
        "*, Tensor? residual=None, Tensor? gamma_input=None, float eps_input=1e-5, "
        "float eps_q=1e-6, float eps_kv=1e-6) -> (Tensor, Tensor, Tensor)"
    ),
    output_names=OUTPUT_NAMES,
    infer=infer,
    description=(
        "Rank-local MLA QKV prolog with 1, 2, 4, 5, 10, or 20 heads. The optional residual and gamma_input "
        "apply input RMSNorm before projection. Returns BF16 Q and expanded K/V "
        "with caller-supplied history rows first."
    ),
)

"""Caller-prequantized W8A8 IndexerPrologueQW public contract.

The launch consumes an INT8 FRACTAL_NZ weight and its FP32 per-channel scale.
Only activation DynamicQuant is performed internally; dense BF16 weight
quantization and weight-preparation helpers are outside this operator's ABI.
"""

import math

from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec
from flashinfer.runtime import InferenceSpec

OP = "attention.indexer_prologue_qw"
N_HEADS = 32
HEAD_DIM = 128
ROPE_DIM = 64
DIM_X = 5120
DIM_QR = 1280
DIM_Q = N_HEADS * HEAD_DIM
DEFAULT_SOFTMAX_SCALE = 128 ** -0.5


def _dtype(tensor):
    return str(tensor.dtype).removeprefix("torch.")


def _validate_common(x, qr, wq_b_nz, wq_b_scale, w_w, rope_sin, rope_cos, tokens):
    if _dtype(x) not in ("bfloat16", "float16"):
        raise ValueError("x must be bfloat16 or float16")
    if tuple(x.shape) != (tokens, DIM_X):
        raise ValueError("x must have shape %s; got %s" % ((tokens, DIM_X), tuple(x.shape)))
    expected = (
        ("qr", qr, "bfloat16", (tokens, DIM_QR)),
        ("wq_b_nz", wq_b_nz, "int8", (DIM_QR, DIM_Q)),
        ("wq_b_scale", wq_b_scale, "float32", (DIM_Q,)),
        ("w_w", w_w, "bfloat16", (N_HEADS, DIM_X)),
        ("rope_sin", rope_sin, "float32", (tokens, ROPE_DIM)),
        ("rope_cos", rope_cos, "float32", (tokens, ROPE_DIM)),
    )
    for name, tensor, dtype, shape in expected:
        if _dtype(tensor) != dtype:
            raise ValueError("%s must be %s" % (name, dtype))
        if tuple(tensor.shape) != shape:
            raise ValueError("%s must have shape %s; got %s" % (name, shape, tuple(tensor.shape)))


def infer(arguments, layouts):
    x, qr, wq_b_nz, wq_b_scale, w_w, rope_sin, rope_cos = (
        arguments[name] for name in (
            "x", "qr", "wq_b_nz", "wq_b_scale", "w_w", "rope_sin", "rope_cos",
        )
    )
    softmax_scale = arguments.get("softmax_scale", DEFAULT_SOFTMAX_SCALE)
    tokens = int(x.shape[0]) if len(x.shape) else 0
    if tokens < 1:
        raise ValueError("IndexerPrologueQW requires T >= 1")
    _validate_common(x, qr, wq_b_nz, wq_b_scale, w_w, rope_sin, rope_cos, tokens)
    if layouts is not None:
        import torch
        npu = torch._C._get_privateuse1_backend_name()
        if wq_b_nz.device.type == npu and layouts.get("wq_b_nz") != "NZ":
            raise ValueError("wq_b_nz must carry physical FRACTAL_NZ")
        if layouts.get("wq_b_scale") != "ND":
            raise ValueError("wq_b_scale requires physical ND")
        if any(layouts.get(name) != "ND" for name in
               ("x", "qr", "w_w", "rope_sin", "rope_cos")):
            raise ValueError("QW activations and RoPE tables require physical ND")
    if isinstance(softmax_scale, bool) or not isinstance(softmax_scale, (int, float)):
        raise ValueError("softmax_scale must be a finite float")
    if not math.isfinite(float(softmax_scale)):
        raise ValueError("softmax_scale must be a finite float")
    inputs = (x, qr, wq_b_nz, wq_b_scale, w_w, rope_sin, rope_cos)
    inference = InferenceSpec(
        compute_dtype="int8", accumulator_dtype="int32",
        fusion_ops=("quantized_matmul", "rope", "dynamic_quantize"),
        auxiliary_outputs=("q_descale", "weights"),
    )
    specializations = (("quant.weight", "caller_prequantized_nz"),)
    return Invocation(
        inputs,
        (
            OutputSpec((tokens, N_HEADS, HEAD_DIM), "int8", x.device),
            OutputSpec((tokens, N_HEADS), "float16", x.device),
            OutputSpec((tokens, N_HEADS), "float32", x.device),
        ),
        {"softmax_scale": float(softmax_scale)},
        inference,
        specializations=specializations,
    )


def validate_values(arguments):
    softmax_scale = arguments.get("softmax_scale", DEFAULT_SOFTMAX_SCALE)
    if not isinstance(softmax_scale, bool) and math.isfinite(float(softmax_scale)):
        return None
    raise ValueError("softmax_scale must be a finite float")


OPERATOR = OperatorDefinition(
    name="indexer_prologue_qw", domain="attention", op=OP,
    schema="(Tensor x, Tensor qr, Tensor wq_b_nz, Tensor wq_b_scale, Tensor w_w, "
           "Tensor rope_sin, Tensor rope_cos, float softmax_scale=0.08838834764831845) "
           "-> (Tensor, Tensor, Tensor)",
    output_names=("q", "q_descale", "weights"), infer=infer, validate_values=validate_values,
    description="Caller-prequantized W8A8 Q projection, query RoPE/quantization and "
                "FP32 W projection from an INT8 NZ weight and FP32 channel scale.",
)

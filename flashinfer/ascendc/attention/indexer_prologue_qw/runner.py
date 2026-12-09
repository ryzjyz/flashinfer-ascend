"""Map caller-prequantized public QW tensors onto the 15-Tensor mixed ABI."""

from dataclasses import dataclass
import math

from flashinfer.jit.tensor_adapter import package_tensor_runner

N_HEADS = 32
HEAD_DIM = 128
ROPE_DIM = 64
DIM_X = 5120
DIM_QR = 1280
DIM_Q = N_HEADS * HEAD_DIM


def _scratch(torch, shape, dtype, device):
    return torch.empty(shape, dtype=dtype, device=device)


def prequantized_admission(recipe, signature):
    names = recipe.tensor_parameter_names
    attrs = dict(signature.specializations)
    try:
        softmax_scale = float(attrs["attribute.softmax_scale"])
    except (KeyError, TypeError, ValueError):
        return ("prequantized QW requires a finite softmax_scale",)
    if not math.isfinite(softmax_scale):
        return ("prequantized QW requires a finite softmax_scale",)
    if len(signature.shapes) != 10 or len(signature.dtypes) != 10:
        return ("public QW signature must contain seven inputs and three outputs",)
    if len(names) != 15:
        return ("prequantized QW native ABI requires 15 Tensors",)
    if signature.dtypes[0] not in ("bfloat16", "float16"):
        return ("QW x must be bfloat16 or float16",)
    tokens = signature.shapes[0][0]
    shapes = {
        "qr": signature.shapes[1],
        "activation_q": (tokens, DIM_QR),
        "weight_q": signature.shapes[2],
        "wq_b_nz": signature.shapes[2],
        "wq_b_scale": signature.shapes[3],
        "activation_scale": (tokens,),
        "qb": (tokens, DIM_Q),
        "x": signature.shapes[0],
        "w_w": signature.shapes[4],
        "wb": (tokens, N_HEADS),
        "rope_sin": signature.shapes[5],
        "rope_cos": signature.shapes[6],
        "q": signature.shapes[7],
        "q_descale": signature.shapes[8],
        "weights": signature.shapes[9],
    }
    dtypes = {
        "qr": "bfloat16", "activation_q": "int8", "weight_q": "int8",
        "wq_b_nz": "int8", "wq_b_scale": "float32", "activation_scale": "float32",
        "qb": "bfloat16", "x": "bfloat16", "w_w": "bfloat16", "wb": "bfloat16",
        "rope_sin": "float32", "rope_cos": "float32", "q": "int8",
        "q_descale": "float16", "weights": "float32",
    }
    if signature.physical_layouts[2] != "NZ":
        return ("prequantized QW requires a physical FRACTAL_NZ wq_b_nz",)
    try:
        recipe.validate_tensor_metadata(shapes=shapes, dtypes=dtypes)
        recipe.validate_attributes({"w_scale": softmax_scale * (32 ** -0.5)})
    except (ValueError, TypeError) as error:
        return (str(error),)
    return ()


@dataclass(frozen=True)
class IndexerPrologueQwPrequantizedRunner:
    native: object

    def __call__(self, x, qr, wq_b_nz, wq_b_scale, w_w, rope_sin, rope_cos,
                 q, q_descale, weights, *, softmax_scale):
        import torch

        tokens = x.shape[0]
        device = x.device
        # The native W Matmul is BF16-only. FP16 x therefore incurs one explicit
        # BF16 cast here; BF16 x is passed through without an additional cast.
        native_x = x.to(torch.bfloat16) if x.dtype == torch.float16 else x
        activation_q = _scratch(torch, (tokens, DIM_QR), torch.int8, device)
        activation_scale = _scratch(torch, (tokens,), torch.float32, device)
        qb = _scratch(torch, (tokens, DIM_Q), torch.bfloat16, device)
        wb = _scratch(torch, (tokens, N_HEADS), torch.bfloat16, device)
        return self.native(
            qr, activation_q, wq_b_nz, wq_b_nz, wq_b_scale, activation_scale, qb,
            native_x, w_w, wb, rope_sin, rope_cos, q, q_descale, weights,
            w_scale=softmax_scale * (32 ** -0.5),
        )


def make_prequantized_runner(module, spec, recipe):
    return IndexerPrologueQwPrequantizedRunner(
        package_tensor_runner(module, recipe, spec=spec))

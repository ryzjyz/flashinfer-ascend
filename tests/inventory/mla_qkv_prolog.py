"""Reviewed single-device MLA QKV Prolog, including the raw AR input contract."""

from flashinfer.runtime import CapabilitySpec, InputSignature, ShapeRange
from tests.inventory import ReviewedKernel

_REQUIRED = ("bfloat16",) * 6 + ("float32",) * 2 + ("bfloat16",) * 2
_RAW_DTYPES = _REQUIRED + ("bfloat16",) * 5
_NORMALIZED_DTYPES = _REQUIRED + ("none", "none") + ("bfloat16",) * 3
_SHAPES = (
    (1, 2048), (1344, 2048), (5120, 768), (8960, 512), (768,), (512,),
    (1, 64), (1, 64), (91, 20, 256), (91, 20, 256), (1, 2048), (2048,),
    (1, 20, 256), (92, 20, 256), (92, 20, 256),
)
_OP = "attention.mla_qkv_prolog"

KERNELS = tuple(
    ReviewedKernel(
        "ascendc/attention/mla_qkv_prolog/catlass/" + soc,
        CapabilitySpec(
            op=_OP,
            dtypes=("bfloat16", "float32", "none"),
            dtype_signatures=(_NORMALIZED_DTYPES, _RAW_DTYPES),
            soc_models=(soc,),
            shape_ranges=tuple(ShapeRange("T", index, 0, 1, 16384) for index in (0, 6, 7, 12)),
            specializations=(("tensor_contract", ("supported",)),),
        ),
        backend="ascendc",
        native_recipe=("mla_qkv_prolog", "catlass"),
        smoke_signature=InputSignature(
            _OP, dtypes=_RAW_DTYPES, shapes=_SHAPES, physical_layouts=("ND",) * len(_SHAPES),
            specializations=(("tensor_contract", "supported"),),
        ),
    )
    for soc in ("Ascend910B", "Ascend910C")
)

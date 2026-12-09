# IndexerPrologueQW

DS4.1 Indexer Query/W prologue 融合算子。一次 launch 完成 activation 动态量化、
W8A8 Q 投影、query RoPE 与 per-head INT8 量化，以及 FP32 W 投影。公开 ABI 只接收
caller-prequantized INT8 NZ 权重，不在 kernel 内执行 BF16→INT8 weight quant。

## 产品支持情况

| 产品 | 是否支持 |
| --- | :---: |
| Atlas A3 系列产品 | √ |
| Atlas A2 系列产品 | √ |
| Ascend950 系列 | × |

## 接口

```python
import flashinfer

q, q_descale, weights = flashinfer.indexer_prologue_qw(
    x, qr, wq_b_nz, wq_b_scale, w_w, rope_sin, rope_cos,
    softmax_scale=128 ** -0.5,
)
```

`wq_b_nz` 为 INT8 `[1280,4096]` 的物理 FRACTAL_NZ，`wq_b_scale` 为 FP32 `[4096]`。
调用方负责在 launch 前完成权重量化与 NZ 转换；本算子不提供 dense BF16 weight
入口或 `prepare_weight` helper。

## 形状与约束

- 固定维度：`DIM_X = 5120`、`DIM_QR = 1280`、`N_HEADS = 32`、`HEAD_DIM = 128`、`ROPE_DIM = 64`。
- `T = x.shape[0] >= 1`；`qr`、`rope_sin`、`rope_cos` 的第 0 维必须等于 `T`。
- `x` 支持 BF16/FP16，`qr` 与 `w_w` 为 BF16，RoPE 表为 FP32；除 `wq_b_nz` 外输入均为物理 ND。
- `softmax_scale` 必须是有限 float；默认 `128 ** -0.5`。

## 功能说明

```text
q_act, q_act_scale = per_token_dynamic_quant(qr)
acc = q_act @ wq_b_nz                             # INT32 accumulate, caller-prequantized NZ
q_bf16 = dequant(acc, q_act_scale, wq_b_scale).to(bf16).view(T, 32, 128)
q_bf16[..., -64:] = interleave_rope(q_bf16[..., -64:], rope_sin, rope_cos)
q, q_descale = per_head_int8_quant(q_bf16)
x_bf16 = x if x.dtype == bf16 else x.to(bf16)     # runner 内一次显式 cast
wb = x_bf16 @ w_w^T                               # BF16 Matmul scratch
weights = wb.float() * (softmax_scale / sqrt(32)) # FP32 muls + FP32 output
return q, q_descale, weights
```

FP16 `x` 的上述 BF16 cast 是公开 BF16 W Matmul 适配所需的额外操作，不是无偿的
mixed-dtype Matmul；BF16 `x` 不执行该 cast。

## 参数说明

### 输入

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `x` | `[T, 5120]` | BF16/FP16 | ND | W 投影输入；FP16 在 runner 内显式转 BF16 |
| `qr` | `[T, 1280]` | BF16 | ND | Q-LoRA 输入 |
| `wq_b_nz` | `[1280, 4096]` | INT8 | NZ | 调用方预量化的 Q 权重，逻辑形状 |
| `wq_b_scale` | `[4096]` | FP32 | ND | per-output-channel 反量化 scale，QBM 必需 |
| `w_w` | `[32, 5120]` | BF16 | ND | W 投影权重 |
| `rope_sin` | `[T, 64]` | FP32 | ND | interleave RoPE sin |
| `rope_cos` | `[T, 64]` | FP32 | ND | interleave RoPE cos |

### 输出

| 参数 | 形状 | 数据类型 | 格式 | 说明 |
| --- | --- | --- | :---: | --- |
| `q` | `[T, 32, 128]` | INT8 | ND | 量化后的 query，尾部 64 维已做 RoPE |
| `q_descale` | `[T, 32]` | FP16 | ND | per-head query 反量化 scale |
| `weights` | `[T, 32]` | FP32 | ND | W 投影输出（已乘 `softmax_scale / sqrt(32)`） |

### 属性

| 属性 | 类型 | 默认值 | 约束 |
| --- | --- | --- | --- |
| `softmax_scale` | float | `128 ** -0.5` | 有限 float；native `w_scale = softmax_scale / sqrt(32)` |

## 实现要点

- 单个 `MIX_AIC` launch；只保留 activation DynamicQuant，QBM 直接消费 INT8 NZ weight 与 FP32 scale。
- Q 的 RoPE 只作用于最后 64 维；`q_descale` 按 head 生成，`weights` 使用 FP32 输出。
- E3c Post 输入预取为 kernel 内部优化，不改变公开 ABI 或输出布局；声明保持 `CAPTURE_SAFE`。

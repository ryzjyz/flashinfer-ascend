"""Independent CPU golden and shape coverage for MLA QKV Prolog."""

def golden(hidden, weight_a, weight_q_b, weight_kv_b, gamma_q, gamma_kv,
           cos, sin, prefix_k, prefix_v, *, residual=None, gamma_input=None,
           eps_input=1e-5, eps_q=1e-6, eps_kv=1e-6):
    import torch
    from torch.nn.functional import linear

    def normalize(values, eps):
        values = values.float()
        return values * (values.square().mean(-1, keepdim=True) + eps).rsqrt()

    if residual is not None:
        hidden = normalize(hidden.float() + residual.float(), eps_input).bfloat16() * gamma_input
    if cos.shape[-1] == 64:
        cos, sin = cos[:, ::2], sin[:, ::2]

    def rotate(tail):
        even, odd = tail.float().unflatten(-1, (32, 2)).unbind(-1)
        cosine, sine = cos[:, None, :], sin[:, None, :]
        return torch.stack((even * cosine - odd * sine, odd * cosine + even * sine), -1).flatten(-2).bfloat16()

    a = linear(hidden, weight_a)
    q_latent, kv_latent, k_tail = a.split((768, 512, 64), dim=-1)
    q_latent = (normalize(q_latent, eps_q) * gamma_q.float()).bfloat16()
    kv_latent = (normalize(kv_latent, eps_kv) * gamma_kv.float()).bfloat16()
    heads = weight_q_b.shape[0] // 256
    q = linear(q_latent, weight_q_b).reshape(-1, heads, 256)
    content, v = linear(kv_latent, weight_kv_b).reshape(-1, heads, 448).split((192, 256), dim=-1)
    q = torch.cat((q[..., :192], rotate(q[..., 192:])), dim=-1)
    k = torch.cat((content, rotate(k_tail[:, None, :]).expand(-1, heads, -1)), dim=-1)
    return q, torch.cat((prefix_k, k)), torch.cat((prefix_v, v))


def cpu_inputs(torch, *, tokens, prefix=0, raw=False, rope_cols=32, zero_hidden=False, heads=20):
    rng = torch.Generator(device="cpu").manual_seed(317)

    def bf16(shape, scale=1.0):
        return (torch.randn(shape, generator=rng) * scale).bfloat16()

    hidden = bf16((tokens, 2048))
    if zero_hidden:
        hidden.zero_()
    phase = torch.randn((tokens, 32), generator=rng)
    cos, sin = phase.cos(), phase.sin()
    if rope_cols == 64:
        cos, sin = cos.repeat_interleave(2, dim=-1), sin.repeat_interleave(2, dim=-1)
    inputs = (
        hidden, bf16((1344, 2048), 2048 ** -0.5), bf16((heads * 256, 768), 768 ** -0.5),
        bf16((heads * 448, 512), 512 ** -0.5), bf16((768,), 0.02) + 1,
        bf16((512,), 0.02) + 1, cos, sin,
        bf16((prefix, heads, 256)), bf16((prefix, heads, 256)),
    )
    kwargs = dict(residual=bf16((tokens, 2048)), gamma_input=bf16((2048,), 0.02) + 1) if raw else {}
    return inputs, kwargs


def sample(torch, torch_npu, **configuration):
    tensors, options = cpu_inputs(torch, **configuration)
    expected = golden(*tensors, **options)
    device = torch.device("npu", torch.npu.current_device())

    def on_device(tensor):
        return torch_npu.npu_format_cast(tensor.to(device), 2)

    return tuple(map(on_device, tensors)), {key: on_device(value) for key, value in options.items()}, expected


def verify_effect(torch, _call, args, _options, outputs):
    prefix_k, prefix_v = args[-2:]
    _, k, v = outputs
    prefix = prefix_k.shape[0]
    assert torch.equal(k[:prefix].cpu().view(torch.int16), prefix_k.cpu().view(torch.int16))
    assert torch.equal(v[:prefix].cpu().view(torch.int16), prefix_v.cpu().view(torch.int16))
    shared = k[prefix:, :, 192:].cpu()
    assert torch.equal(shared, shared[:, :1, :].expand_as(shared))


CASE_PARAMETERS = (
    dict(tokens=1, zero_hidden=True),
    dict(tokens=17, prefix=3),
    dict(tokens=64),
    dict(tokens=65, prefix=3, raw=True),
    dict(tokens=91, raw=True),
    dict(tokens=1, prefix=91, raw=True, rope_cols=64),
    dict(tokens=129, prefix=163),
    dict(tokens=4097, prefix=163),
)
TOLERANCES = ((0.015625, 0.015625),) * 3

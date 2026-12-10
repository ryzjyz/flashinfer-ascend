"""Adapt the public prolog arguments to one ACLNN launch."""

from flashinfer.jit.tensor_adapter import package_tensor_runner


def make_runner(module, spec, recipe):
    fused = package_tensor_runner(module, recipe, spec=spec)

    def run(
        hidden, weight_a, weight_q_b, weight_kv_b, gamma_q, gamma_kv, cos, sin,
        prefix_k, prefix_v, residual, gamma_input, q, k, v, *, eps_input, eps_q, eps_kv,
    ):
        if prefix_k.shape[0] == 0:
            prefix_k = prefix_v = None
        return fused(
            hidden, weight_a, weight_q_b, weight_kv_b, gamma_q, gamma_kv, cos, sin,
            prefix_k, prefix_v, residual, gamma_input, q, k, v,
            eps_input=eps_input, eps_q=eps_q, eps_kv=eps_kv,
        )

    return run

"""Reduced shared GDP geometry for CPU replay tests."""

import torch


def reduced_gdp(g):
    cfg = dict(
        norm_eps=1e-5,
        gdp=dict(
            n_qk_heads=2,
            n_v_heads=2,
            qk_head_dim=8,
            v_head_dim=4,
            num_householder=3,
            conv_kernel_size=4,
            decay=dict(lower_bound=-20),
        ),
    )
    t = {
        k + ".weight": torch.randn(n, d, generator=g).bfloat16()
        for k, n, d in (
            ("wq", 16, 8),
            ("wk", 48, 8),
            ("wv", 24, 8),
            ("w_decay", 2, 8),
            ("w_beta", 6, 8),
            ("wo_gate", 8, 8),
            ("wo", 8, 8),
            ("q_conv1d", 16, 4),
            ("k_conv1d", 48, 4),
            ("v_conv1d", 24, 4),
        )
    }
    t.update({"decay.A_log": torch.zeros(2), "decay.dt_bias": torch.zeros(2), "o_norm.weight": torch.ones(8)})
    return cfg, t

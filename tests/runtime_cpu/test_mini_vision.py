"""Check the shape of each BF16 projection with device kernels stubbed."""

from importlib.util import find_spec, module_from_spec

import torch


@torch.inference_mode()
def test_per_image_projections_keep_attention_packed(monkeypatch):
    from vllm.v1.attention.backends import fa_utils

    # CPU vLLM omits FlashAttention. Load a private copy so the stub cannot
    # leak into other tests via the cached vision module.
    spec = find_spec("vllm_cdna2.models.inkling2.backend.vision")
    vision = module_from_spec(spec)
    with monkeypatch.context() as imports:
        imports.setattr(fa_utils, "flash_attn_varlen_func", None, raising=False)
        spec.loader.exec_module(vision)

    config = dict(
        native_patch_size=2,
        adapter_merge_size=2,
        posemb_grid_size=2,
        hidden_size=8,
        num_attention_heads=2,
        num_hidden_layers=1,
        mlp_ratio=2,
        layer_norm_eps=1e-5,
        projection_hidden_dim=8,
        projector_bias=True,
    )
    encoder = vision.Inkling2VisionEncoder(config, 8)
    grid = torch.tensor([[1, 1, 2], [1, 1, 1]])
    pixels = torch.ones(3, 4, 4, 3, dtype=torch.bfloat16)
    pixels[2].neg_()
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda x: x)
    monkeypatch.setattr(vision, "gather_patches", lambda x, *args: x.reshape(-1, 12))
    monkeypatch.setattr(vision, "apply_rotary_qk_", lambda *args: None)
    monkeypatch.setattr(vision, "scaled_residual_norm_", lambda hidden, update, *args: update)

    def embed(x, rows, *args):
        hidden = x.index_select(0, rows)
        return hidden, hidden.clone()

    boundaries = []

    def flash(q, k, v, **kwargs):
        assert not kwargs["causal"]
        assert torch.equal(kwargs["cu_seqlens_q"], kwargs["cu_seqlens_k"])
        boundaries.append(kwargs["cu_seqlens_q"].tolist())
        return v.contiguous()

    monkeypatch.setattr(vision, "embed_tokens", embed)
    monkeypatch.setattr(vision, "flash_attn_varlen_func", flash)
    rows = []
    for layer in encoder.modules():
        if isinstance(layer, torch.nn.Linear):
            layer.register_forward_pre_hook(lambda module, args: rows.append(len(args[0])))

    encoder(pixels, grid)
    assert rows == [12] + [14] * 4 + [3] * 2
    rows.clear()
    encoder.per_image_linears = True
    pair = encoder(pixels, grid)
    assert rows == [8, 4] + [9, 5] * 4 + [2, 1] * 2
    separate = [encoder(p, g) for p, g in zip(pixels.split([2, 1]), grid.split(1), strict=True)]
    assert torch.equal(pair, torch.cat(separate))
    assert boundaries == [[0, 9, 14], [0, 9, 14], [0, 9], [0, 5]]

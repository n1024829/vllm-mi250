"""Check ordered Nano arithmetic using the pinned Triton CPU interpreter."""

import json
import os

from vllm_cdna2.models.mistral5_nano.kernel_search import CHOICES, EXPERTS, WIDTHS


def truncate(x):
    # The pinned interpreter truncates BF16 stores. Device checks must use RNE.
    import torch

    return (x.contiguous().view(torch.int32) & -65536).view(torch.float32)


def gdp(options):
    import torch

    from vllm_cdna2.models.mistral5_nano.ordered_device import _step

    # One head at full state dimensions. Dyadic keys keep the FMA products exact.
    state = torch.randn(64, 128)
    keys = torch.randint(-1, 2, (3, 128)).float() / 8
    value = torch.randn(3, 64).bfloat16()
    beta = torch.rand(3)
    for j in range(3):
        out = torch.full_like(state, torch.nan)
        _step[(1, 4)](state, keys, value, beta, out, j, False, **options)
        dot = torch.zeros(64)
        for c in range(128):
            dot += state[:, c] * keys[j, c]
        step = beta[j] * (value[j].float() - dot)
        expected = state + step[:, None] * keys[j]
        if not torch.equal(out, expected):
            return False
        state = out
    return True


def attention(score, options):
    import torch

    from vllm_cdna2.models.mistral5_nano.ordered_attention import _mix, _score

    for width in WIDTHS:
        # Four independent requests, head zero. Exercise paired edges and serial fallback.
        lengths = torch.tensor([256, 257, width - 1, width], dtype=torch.int32)
        cache = torch.randn(4, width, 512).bfloat16().float()
        inner, cols = (256, width) if score else (width, 256)
        x = torch.randn(4, 16, inner).bfloat16()
        if not score:
            x = x.float()
            x.masked_fill_(torch.arange(width)[None, None, :] >= lengths[:, None, None], 0)
        result = torch.full((4, 16, cols), torch.nan, dtype=torch.float32 if score else torch.bfloat16)
        kernel = _score if score else _mix
        serial = torch.zeros(4, cols)
        even, odd = torch.zeros_like(serial), torch.zeros_like(serial)
        for j in range(inner):
            b = cache[:, :, j] if score else cache[:, j, 256:]
            term = x[:, 0, j, None].float() * b
            serial += term
            if j % 2:
                odd += term
            else:
                even += term
        pair = even + odd
        serial[0, :8] = pair[0, :8]
        serial[0, 248:256] = pair[0, 248:256]
        expected = serial / 16 if score else truncate(serial)
        for rows in (1, 4):
            kernel[(rows, 1)](x, cache, result, lengths, width, **options)
            if not torch.equal(result[:rows, 0].float(), expected[:rows]):
                return False
            if not result[rows:].isnan().all() or not result[:, 1:].isnan().all():
                return False
            result.fill_(torch.nan)
    return True


def experts(op, tile, options):
    import torch

    from vllm_cdna2.models.mistral5.mistral5_fast import _decode_pairs
    from vllm_cdna2.models.mistral5_nano.ordered_mx import _expert_four

    k, _, repeat = EXPERTS[op]
    # Two routes in reverse order, one complete output tile, full reduction depth.
    weights = torch.randint(0, 256, (2, tile, k // 2), dtype=torch.uint8)
    scales = torch.randint(124, 130, (2, tile, k // 32), dtype=torch.uint8)
    ids = torch.tensor([1, 0], dtype=torch.int32)
    a = torch.randn(2, k).bfloat16()
    out = torch.full((2, tile), torch.nan, dtype=torch.bfloat16)
    _expert_four[(2, 1)](a, weights, scales, ids, out, k, tile, repeat, tile, **options)
    for slot, expert in enumerate(ids.tolist()):
        decoded = _decode_pairs(weights[expert], scales[expert])
        sums = torch.zeros(tile, 4)
        for term in (decoded.float() * a[slot // repeat].float()).split(4, dim=1):
            sums += term
        p, q, r, s = sums.unbind(1)
        if not torch.equal(out[slot].float(), truncate(p + q + r + s)):
            return False
    return True


def check():
    if os.environ.get("TRITON_INTERPRET") != "1":
        raise RuntimeError("Requires TRITON_INTERPRET=1")
    import torch

    torch.manual_seed(220)
    # num_warps changes code generation only. Interpret each distinct arithmetic shape once.
    verdicts, cache = {}, {}
    for name, choice in CHOICES.items():
        key = choice.op, choice.tile
        if key not in cache:
            opts = choice.options()
            if choice.op == "gdp":
                cache[key] = gdp(opts)
            elif choice.op in EXPERTS:
                cache[key] = experts(*key, opts)
            else:
                cache[key] = attention(choice.op == "score", opts)
        verdicts[name] = cache[key]
    return verdicts


if __name__ == "__main__":
    print(json.dumps(check()))

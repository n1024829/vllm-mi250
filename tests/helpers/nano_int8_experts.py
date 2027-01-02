"""Independent W1 arithmetic and fixed routes for the interpreter and MI210."""

import math


def quantize(x):
    import torch

    codes, steps = [], []
    for group in x.reshape(-1, 32).tolist():
        peak = max(map(abs, group))
        step = 2.0 ** max(-126, math.frexp(peak)[1] - 7) if peak else 1.0
        steps.append(step)
        codes.extend(max(-127, min(127, round(v / step))) for v in group)
    return torch.tensor(codes, dtype=torch.int8).view_as(x), torch.tensor(steps).view(len(x), 24)


def reference(x, ids, w, s):
    import torch

    q, step = quantize(x)
    # Bound host memory when checking every device column.
    if w.size(1) > 128:
        outputs = [
            reference(x, ids, bank, scale)[2]
            for bank, scale in zip(w.split(128, 1), s.split(128, 1), strict=True)
        ]
        return q, step, torch.cat(outputs, 1)
    packed = w[ids.flatten().long()].int()
    raw = torch.stack((packed % 16, packed // 16), -1).flatten(-2)
    values = torch.tensor([0, 1, 2, 3, 4, 6, 8, 12], dtype=torch.int32)
    weight = torch.where(raw >= 8, -1, 1) * values[raw % 8]
    product = weight * q.int().repeat_interleave(10, 0)[:, None]
    partial = product.unflatten(-1, (24, 32)).sum(-1)
    assert partial.abs().max() <= 48768
    power = torch.exp2(s[ids.flatten().long()].float() - 127)
    z = partial.float() * 0.5 * power * step.repeat_interleave(10, 0)[:, None]
    while z.shape[-1] > 3:
        z = z[..., ::2] + z[..., 1::2]
    result = (z[..., 0] + z[..., 1] + z[..., 2]).bfloat16()
    assert torch.isfinite(result).all()
    return q, step, result


def fixture(rows, n):
    import torch

    rng = torch.Generator().manual_seed(409)
    ids = torch.arange(rows * 10, dtype=torch.int32).reshape(rows, 10) % 13
    x = torch.randn((rows, 768), generator=rng).bfloat16()
    w = torch.randint(0, 256, (13, n, 384), dtype=torch.uint8, generator=rng)
    s = torch.randint(116, 128, (13, n, 24), dtype=torch.uint8, generator=rng)
    x[0, :32] = torch.tensor([127.5, -127.5, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5] * 4)
    x[0, 32:64] = torch.tensor([-0.0, 0.0] * 16)
    x[0, 64:96] = 127
    x[0, 96:128] = 2.0**-133
    x[0, 128:160] = torch.tensor([2.0**-127, -65 * 2.0**-133] * 16)
    w[0, :2] = 0x80
    w[0, 0, 32:48] = 0x77
    w[0, 1, 32:48] = 0xFF
    s[0, :2, 2] = 127
    s[0, 2, :] = 0
    w[0, 3, :256] = torch.arange(256, dtype=torch.uint8)
    return x, ids, w, s


def check(device, rows, n):
    import torch

    from scripts.nano_int8_experts import OPTIONS, bind, pack, project

    captured = fixture(rows, n)
    x, ids, w, s = (v.to(device, copy=True) for v in captured)
    out = x.new_empty(rows * 10, n)
    for order in (ids, ids.flip(1), ids):
        codes, scales, expected = reference(captured[0], order.cpu(), *captured[2:])
        replay, q, steps = bind(x, order, (w, s), out)
        q.fill_(-128)
        steps.fill_(torch.nan)
        out.fill_(torch.nan)
        if device == "cpu":
            pack[(rows * 24,)](x, q, steps, **OPTIONS)
            project[(rows * 10, n // 4)](
                q.view(torch.int32),
                steps,
                w.view(torch.uint16),
                s,
                order,
                out,
                N=n,
                B=4,
                EMULATE=True,
                **OPTIONS,
            )
        else:
            prep, kernel = replay()
            assert prep.n_spills == kernel.n_spills == 0
            assert "v_dot4_i32_i8" in kernel.asm["amdgcn"]
        assert torch.equal(q.cpu(), codes)
        assert torch.equal(steps.cpu(), scales)
        assert torch.equal(out.cpu().view(torch.int16), expected.view(torch.int16))
    for before, after in zip(captured, (x, ids, w, s), strict=True):
        assert torch.equal(before, after.cpu())


def check_pack(device):
    import torch

    from scripts.nano_int8_experts import OPTIONS, pack

    # Every finite BF16 pattern. Include positive and negative maxima.
    source = torch.arange(65536, dtype=torch.int32).short().view(torch.bfloat16)
    x = source[torch.isfinite(source)].reshape(85, 768)
    expected, scales = quantize(x)
    q = torch.empty_like(expected, device=device)
    steps = torch.empty_like(scales, device=device)
    kernel = pack[(steps.numel(),)](x.to(device), q, steps, **OPTIONS)
    if device != "cpu":
        assert kernel.n_spills == 0
    assert torch.equal(q.cpu(), expected)
    assert torch.equal(steps.cpu(), scales)


if __name__ == "__main__":
    check_pack("cpu")
    check("cpu", 2, 4)

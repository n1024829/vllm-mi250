"""One Small TP8 rank's synthetic BF16 attention rows on a single gfx90a."""
import argparse
import math
from pathlib import Path

from cdna2.io import save


def fixture(torch, local):
    """Scramble disjoint pages. Round inputs to BF16 before the FP64 oracle."""
    page, heads, width, extent = 256, 6, 128, 1280
    lengths = [270336, 1025]
    groups = [math.ceil(n / page) for n in lengths]
    gen = torch.Generator().manual_seed(610)
    pages = torch.randperm(sum(groups), generator=gen) + 1
    table = torch.zeros((2, max(groups)), dtype=torch.int32)
    bf = torch.bfloat16
    keys = torch.zeros((len(pages) + 1, page, 1, width), dtype=bf)
    values = torch.zeros_like(keys)
    values[0] = 1000
    query = torch.zeros((2, heads, width), dtype=bf)
    query[:, :, 0] = torch.linspace(.5, 1., heads)
    bias = torch.zeros((2, heads, extent), dtype=bf)
    reference = torch.zeros(query.shape, dtype=torch.float64)
    for user, length in enumerate(lengths):
        pos = torch.arange(length)
        first = max(0, length - 1024) if local else 0
        physical = pages[sum(groups[:user]):sum(groups[:user+1])]
        table[user, first // page:len(physical)] = physical[first // page:]
        block, offset = physical[pos // page], pos % page
        k = ((pos % 23 - 11) / 32).to(bf)
        k[[0, length // 2, -1]] = torch.tensor([13, 12, 10], dtype=bf)
        v = torch.stack([pos / length, pos.double().cos(), pos % 7,
                         torch.full_like(pos, user + 1)], dim=1).to(bf)
        keys[block, offset, 0, 0] = k
        values[block, offset, 0, :4] = v
        diagonal = length - 1 + extent - math.ceil(length / 128) * 128
        bias[user, :, diagonal] = 1.5
        logits = query[user, :, :1].double() * k[first:].double()
        logits[:, -1] += 1.5
        weights = logits.exp()
        reference[user, :, :4] = .5 * (weights @ v[first:].double()) / (1 + weights.sum(1, keepdim=True))
    return query, keys, values, bias, table, torch.tensor(lengths, dtype=torch.int32), reference


def run(torch, attention, local):
    *data, reference = fixture(torch, local)
    q, k, v, bias, table, lengths = [x.cuda() for x in data]
    splits = 17 if local else 104

    def launch(users):
        batch = q[users]
        offsets = torch.arange(len(users) + 1, dtype=torch.int32, device="cuda")
        parts, lse = attention._launch(batch, k, v, bias[users], None, None, table[users],
                                       lengths[users], offsets, 1, 1., 1023 if local else -1,
                                       draft=False, num_splits=splits)
        out = torch.full_like(batch, float("nan"))
        attention._combine(parts, lse, torch.zeros_like(batch), batch.new_zeros(batch.shape[:2]),
                           out, offsets, splits, True)
        return out

    batched = launch([0, 1])
    reverse = launch([1, 0]).flip(0)
    alone = torch.cat([launch([0]), launch([1])])
    # The second row must be invariant to changing the first request's complete value bank.
    pages = table[0].long().unique()
    pages = pages[pages > 0]
    v[pages] = -v[pages]
    changed = launch([0, 1])
    result = batched.double().cpu()
    diff = (result - reference).abs()
    same = torch.equal
    return dict(local=local, lengths=lengths.tolist(), splits=splits, elements=result.numel(),
                max_abs=diff.max().item(), exact=same(batched, reference.bfloat16().cuda()),
                finite=bool(result.isfinite().all()),
                # One BF16 rounding interval plus allowance for the softmax weight cast.
                passed=bool((diff <= .0005 + .008 * reference.abs()).all()),
                isolation=(same(batched, reverse) and same(batched, alone)
                           and same(changed[1], batched[1]) and same(changed[0], -batched[0])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    if output.exists():
        parser.error("Use a new receipt")
    from cdna2.bench import build_identity
    from cdna2.components import gpu
    from cdna2_inkling.ops import attention

    torch, devices = gpu()
    if len(devices) != 1 or "MI210" not in torch.cuda.get_device_name():
        parser.error("Require one MI210")
    torch.set_num_threads(4)
    checks = [run(torch, attention, local) for local in (True, False)]
    save(output, dict(checks=checks, diagnostic=True, **build_identity()))
    if not all(r["finite"] and r["passed"] and r["isolation"] for r in checks):
        raise ValueError("Review Small BF16 attention rows")


if __name__ == "__main__":
    main()

"""Create independent Small TP8 BF16 and W2 operand fixtures with CPU PyTorch."""
import argparse
import ast
from pathlib import Path

import numpy as np
import torch

from cdna2.io import save, sha
from cdna2.layouts import SMALL
from cdna2.models import models
from cdna2.numerics import route
from cdna2.small_fusion import HIDDEN, INNER, LOCAL, TOP, TP, generate
from fusion_torch import architecture
import fusion_reference as ref


def routing(tokens):
    # Every expert gets selected in the 65-token case. Include ties, crossed
    # shard boundaries and reversed visits to the same local experts.
    logits = torch.full((tokens, TP * LOCAL), -8.)
    bias = torch.zeros(TP * LOCAL)
    for token in range(tokens):
        chosen = [LOCAL * rank + token % LOCAL for rank in range(TP)]
        if tokens != 65 or token >= LOCAL:
            if token == 0:
                logits[0].zero_()
                continue
            if token in (1, 2):
                chosen = [0, 47, 48, 95, 96, 191, 192, 383]
            if token >= 3 and tokens == 17:
                chosen = list(range(376, 384))
        scores = torch.linspace(-2, 2, TOP)
        logits[token, chosen] = scores.flip(0) if token % 2 else scores
    if tokens == 65:
        # Small asymmetric selection bias. It must not be applied to gains.
        bias[42] = .04
    ids = torch.argsort(logits.sigmoid() + bias, dim=1, descending=True, stable=True)[:, :TOP].contiguous()
    gamma = torch.nn.functional.logsigmoid(logits.gather(1, ids)).softmax(-1) * 8
    for row, expected, gains in zip(logits, ids, gamma, strict=True):
        selected, weights = route(row.tolist(), bias.tolist(), TOP, 8)
        assert expected.tolist() == selected
        np.testing.assert_allclose(gains.numpy(), weights, atol=1e-6, rtol=0)
    return ids, gamma


def candidate_table(source):
    tree = ast.parse(source.read_text(encoding="utf8"))
    tree.body = [n for n in tree.body if getattr(n, "name", "") == "activation_table"]
    ns = {"torch": torch}
    exec(compile(tree, str(source), "exec"), ns)
    table = ns["activation_table"]("cpu")
    grid = torch.arange(65536).to(torch.uint16).view(torch.bfloat16).float()
    factors = torch.stack((4 * (grid / 4).tanh() * grid.sigmoid(), 25 * (grid / 25).tanh()))
    assert torch.equal(table.view(torch.int32), factors.view(torch.int32))
    return table


def oracle(tokens, table, quantizer):
    ids, gamma = routing(tokens)
    mask = torch.arange(tokens) % 11 == 7
    if tokens == 65:
        mask[:LOCAL] = False
    rng = torch.Generator().manual_seed(2520 + tokens)
    pairs = (torch.randn(tokens * TOP, HIDDEN, generator=rng) * 5).bfloat16()
    pairs[0, :8] = torch.tensor([0., -0., -0., 1., 10., -30., 4., 25.])
    pairs[1].zero_()
    pairs[2, -2:] = torch.tensor([32., -64.])
    pairs[mask.repeat_interleave(TOP)] = torch.nan
    g, u = pairs[:, ::2].float(), pairs[:, 1::2].float()
    raw = (4 * (g / 4).tanh() * g.sigmoid()) * (25 * (u / 25).tanh())
    activation = (raw * gamma.reshape(-1, 1)).bfloat16()
    index = pairs.view(torch.uint16).long()
    approx = (table[0, index[:, ::2]] * table[1, index[:, 1::2]] * gamma.reshape(-1, 1)).bfloat16()
    valid = ~mask.repeat_interleave(TOP)
    assert torch.equal(approx[valid], activation[valid])
    activation[~valid] = 0
    data = dict(ids=ids.numpy(), gamma=gamma.numpy(), padding=mask.numpy(),
                pairs=pairs.view(torch.uint16).numpy(), activation=activation.view(torch.uint16).numpy())
    for nv in (True, False):
        result, peak = quantizer(activation, nv)
        assert result.shape == (tokens * TOP, INNER) and result.isfinite().all()
        operand = result.to(torch.float16 if nv else torch.bfloat16).view(torch.uint16).numpy()
        other, maxima = ref.quantize(activation.float().numpy(), nv)
        np.testing.assert_array_equal(operand, other)
        ref.scalar_check(activation[0].float().numpy(), nv, operand[0])
        data["nv" if nv else "mx"] = operand
        if nv:
            np.testing.assert_array_equal(peak.numpy(), maxima)
            data["peak"] = maxima
    return data


@torch.inference_mode()
def run(out):
    torch.set_num_threads(2)
    out.mkdir(parents=True)
    source = out / "candidate.py"
    source.write_text(generate(), encoding="utf8", newline="\n")
    table = candidate_table(source)
    np.save(out / "table.npy", table.numpy())
    quantizer, test = architecture()
    report = dict(device_execution=False, synthetic=True, model=SMALL, revision=models()[SMALL]["revision"],
                  torch=torch.__version__, numpy=np.__version__, table_patterns=65536, tp=TP,
                  source=sha(source), architecture=sha(test), table=sha(out / "table.npy"), cases=[])
    for tokens in (1, 8, 15, 16, 17, 65):
        data = oracle(tokens, table, quantizer)
        name = out / f"tokens-{tokens}.npz"
        np.savez(name, **data)
        experts = np.unique(data["ids"][~data["padding"]])
        if tokens == 65:
            assert len(experts) == TP * LOCAL
        report["cases"].append(dict(tokens=tokens, distinct_active_experts=len(experts),
                                    slots=int(data["ids"].size), fixture=sha(name)))
    save(out / "oracle.json", report)
    print("CPU references verified", report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    if not __debug__:
        cli.error("Assertions required")
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        run(cli.parse_args().directory)

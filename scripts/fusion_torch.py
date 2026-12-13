"""Optional cross-check against CPU PyTorch and the architecture test oracle."""
import argparse
import hashlib
import ast
from pathlib import Path

import numpy as np
import torch

from cdna2.io import save, sha
from cdna2.models import ROOT
import fusion_reference as ref


def architecture():
    source = ROOT / "tests/tiers/architecture/test_cdna2.py"
    tree = ast.parse(source.read_text(encoding="utf8"))
    tree.body = [n for n in tree.body if getattr(n, "name", "") in ("activation_reference", "round_nv")]
    ns = {"torch": torch}
    exec(compile(tree, str(source), "exec"), ns)
    return ns["activation_reference"], source


def main(path):
    quantizer, source = architecture()
    ns = {"torch": torch}
    torch.set_num_threads(2)
    # Exhaust all possible BF16 inputs before generating a single fixture.
    grid = torch.arange(65536).to(torch.uint16).view(torch.bfloat16).float()
    raw_sigmoid = grid.sigmoid()
    expected = torch.stack(((4 * (grid / 4).tanh()) * raw_sigmoid, 25 * (grid / 25).tanh()))
    helper = ROOT / "cdna2/fusion_ops.py"
    t = ast.parse(helper.read_text(encoding="utf8"))
    t.body = [n for n in t.body if getattr(n, "name", "") == "activation_table"]
    exec(compile(t, str(helper), "exec"), ns)
    table = ns["activation_table"]("cpu")
    assert torch.equal(expected.view(torch.int32), table.view(torch.int32))
    np.save(path.with_suffix(".npy"), table.numpy())
    rows, gold = [], {}
    for t in (1, 8, 15, 16, 17, 65, 128):
        seed = 7120 + t
        pairs, gamma, ids, padding = ref.inputs(t, seed)
        p = torch.from_numpy(pairs).view(torch.bfloat16)
        g, u = p[:, ::2].float(), p[:, 1::2].float()
        sig = g.sigmoid()
        g = 4 * (g / 4).tanh()
        u = 25 * (u / 25).tanh()
        act = (((g * sig) * u) * torch.from_numpy(gamma).reshape(-1, 1)).bfloat16()
        # Compare finite rows. Nonfinite poison policy is outside the finite
        # architecture oracle, checked separately on the interpreter.
        finite = act.isfinite().all(1)
        boundary = ref.bf(ref.activate(pairs, gamma))
        def diff(a, b):
            where = np.argwhere(a != b)
            if len(where):
                i, j = map(int, where[0])
                return dict(row=i, slot=i % 8, column=j, count=len(where),
                            expected=hex(int(a[i, j])), actual=hex(int(b[i, j])))
        actual = act.view(torch.uint16).numpy()
        gold[str(t)] = ref.bf(act.float().numpy())
        first = diff(np.where(finite[:, None].numpy(), actual, 0), np.where(finite[:, None].numpy(), boundary, 0))
        index = torch.from_numpy(pairs.astype(np.int64))
        emulated = ((table[0, index[:, ::2]] * table[1, index[:, 1::2]]) *
                    torch.from_numpy(gamma).reshape(-1, 1)).bfloat16()
        expanded = emulated.view(torch.uint16).numpy()
        emu_diff = diff(actual[finite.numpy()], expanded[finite.numpy()])
        if first:
            i, j = first["row"], first["column"]
            a, b = map(np.float32, (p[i, 2*j].item(), p[i, 2*j+1].item()))
            first.update(gate=float(a), up=float(b), gamma=float(gamma.reshape(-1)[i]),
                         pytorch=[sig[i,j].item(), g[i,j].item(), u[i,j].item()],
                         numpy=[float(x) for x in (1 / (1 + np.exp(-a)), 4*np.tanh(a/4),
                                                   25*np.tanh(b*np.float32(1/25)))])
        for nv in (True, False):
            quant, maximum = quantizer(act[finite], nv)
            quant = quant.to(torch.float16 if nv else torch.bfloat16).view(torch.uint16).numpy()
            expected, maxima = ref.quantize(ref.unpack(actual[finite.numpy()]), nv)
            qdiff = diff(quant, expected)
            if nv:
                np.testing.assert_array_equal(maximum.numpy(), maxima)
            # CPU sum is a separate implementation, not the ROCm reduction.
            data, mx = ref.quantize(ref.unpack(actual), nv)
            down = ref.down(data, mx, ids)
            total = torch.from_numpy(down).view(torch.bfloat16).view(t, 8, -1).sum(1, dtype=torch.float32)
            summed = total.bfloat16().view(torch.uint16).numpy()
            summed[padding] = 0
            expected_sum = ref.combine(down, padding)
            valid = np.isfinite(ref.unpack(expected_sum))
            row = dict(tokens=t, seed=seed, format="nvfp4" if nv else "mxfp8", numpy_vs_torch=first, table_vs_torch=emu_diff,
                       activation_sha=hashlib.sha256(np.where(finite[:, None].numpy(), actual, 0)).hexdigest(),
                       operands=qdiff, cpu_sum_vs_four_accumulators=diff(np.where(valid, summed, 0),
                                                                      np.where(valid, expected_sum, 0)))
            rows.append(row)
            print(row, flush=True)
            save(path, dict(device_execution=False, torch=torch.__version__, architecture_sha256=sha(source),
                            numpy=np.__version__, helper_sha=sha(helper), table_sha=sha(path.with_suffix(".npy")),
                            patterns=65536, comparisons=rows))
    np.savez(path.with_suffix(".npz"), **gold)
    if any(r["operands"] or r["table_vs_torch"] for r in rows):
        raise ValueError("Inspect divergences, no tolerance applied")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        main(cli.parse_args().output)

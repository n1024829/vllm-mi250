"""Full-width sparse projection checks. CPU by default, no timing or serving."""

import argparse
from pathlib import Path

from vllm_cdna2.catalog import MINI, model_shape, models
from vllm_cdna2.io import save
from vllm_cdna2.kernels.common.nvfp4 import packed
from vllm_cdna2.layouts import ERGO, SMALL
from vllm_cdna2.models.inkling2_mini import expert_gpu
from vllm_cdna2.models.inkling2_mini.expert_fixture import inputs, sparse_project
from vllm_cdna2.plugin import capability


def compare(expected, actual):
    actual = actual.cpu()
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise ValueError("Wrong projection shape or dtype")
    changed = (actual != expected).nonzero()
    result = dict(values=expected.numel(), different=len(changed))
    if len(changed):
        r, n = changed[0].tolist()
        result["first"] = dict(
            slot=r, column=n, expected=str(expected[r, n].item()), actual=str(actual[r, n].item())
        )
    return result


def case(torch, model, fmt, down, device):
    """Two tokens, reversed route order, eight compacted experts including both endpoints."""
    shape = model_shape(models()[model])
    top, count = shape["topk"], shape["experts"]
    hidden, inner = shape["hidden"], shape["intermediate"]
    ergo = model == ERGO
    n, k = (hidden, inner) if down else (inner if ergo else 2 * inner, hidden)
    span = count // 8 if model == SMALL else count
    bank = [i * (span - 1) // (top - 1) for i in range(top)]
    repeat = 1 if down else top
    ids = list(range(top)) + list(reversed(range(top)))
    rows = inputs(len(ids) // repeat, k)
    # Independent analytic solution for a single signed nonzero per weight row.
    expected = torch.tensor(
        [sparse_project(rows[i // repeat], n, bank[e], fmt, ergo) for i, e in enumerate(ids)],
        dtype=torch.bfloat16,
    )
    x = torch.tensor(rows, dtype=torch.bfloat16, device=device)
    w, s = expert_gpu._weights(torch, bank, n, k, fmt, device=device)
    routing = tuple(torch.tensor(v, dtype=torch.int32, device=device) for v in packed.align(ids, 0, top))
    if fmt == "nvfp4":
        peaks, den = torch.ones(top, device=device), torch.ones(1, device=device)
    else:
        peaks = den = None

    def run(variant):
        if ergo:
            return packed.ergo_project(x, w, s, routing, repeat, variant=variant)
        return packed.inkling_project(x, w, s, peaks, den, routing, len(ids), repeat, variant=variant)

    checks = {}
    if device == "cpu":
        checks["torch"] = compare(expected, run("lookup"))
    else:
        local = torch.tensor(ids, dtype=torch.int32, device=device).reshape(2, top)
        control = (
            expert_gpu._ergo(torch, fmt, local, top)
            if ergo
            else expert_gpu._small(torch, fmt, bank, local, top)
        )
        checks["control"] = compare(expected, control(x, (w, s), down=down))
        for variant in ("direct", "lookup", "packed") if fmt == "nvfp4" else ("direct", "lookup"):
            checks[variant] = compare(expected, run(variant))
    return dict(model=model, fmt=fmt, down=down, n=n, k=k, repeat=repeat, bank=bank, checks=checks)


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cpu", "gfx90a"), default="cpu")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh report file")
    gpu = args.device == "gfx90a"
    devices = capability(torch) if gpu else []
    if gpu and (not devices or not devices[0]["supported"]):
        parser.error("Expected a visible ROCm gfx90a device")
    torch.set_num_threads(4)
    cases = []
    with torch.inference_mode():
        for model in (MINI, SMALL, ERGO):
            for fmt in ("mxfp4",) if model == ERGO else ("nvfp4", "mxfp8"):
                for down in (False, True):
                    result = case(torch, model, fmt, down, "cuda:0" if gpu else "cpu")
                    cases.append(result)
                    print(model, fmt, "down" if down else "up", result["checks"], flush=True)
    exact = all(check["different"] == 0 for row in cases for check in row["checks"].values())
    save(
        args.output,
        dict(
            torch=torch.__version__,
            device_execution=gpu,
            device=devices[0] if gpu else None,
            cases=cases,
            exact=exact,
        ),
    )
    if not exact:
        raise ValueError(f"Inspect first differing coordinates in {args.output}")


if __name__ == "__main__":
    main()

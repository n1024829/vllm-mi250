"""Standalone MI210 component test. Never installs a controller dispatch."""

import argparse
from hashlib import sha256
import math
import os
from pathlib import Path
import re
from statistics import median

from cdna2.io import save, sha
from cdna2.models import MINI, models
from scripts.loop_down import CASES, K, LAYERS, N, SAMPLES, SHORTLIST, STREAMS, WIDTHS, arms, spec


def dispatch(obj, arm):
    from scripts.fusion_compile import text_section

    asm = obj.asm["amdgcn"]
    name = "_loop_down" if arm in SHORTLIST else "_grouped_linear_kernel"
    if (not re.search(r"\.name:\s+" + name + r"\b", asm) or "gfx90a" not in asm
            or not re.search(r"\.wavefront_size:\s+64\b", asm)
            or set(re.findall(r"\bv_mfma\w+", asm)) != {"v_mfma_f32_16x16x16bf16_1k"}
            or any(not re.search(r"\." + field + r":\s+0\b", asm)
                   for field in ("vgpr_spill_count", "sgpr_spill_count", "private_segment_fixed_size"))):
        raise ValueError(f"Unexpected compiled controller for {arm}")
    return dict(name=name, text_sha256=sha256(text_section(obj.asm["hsaco"])).hexdigest(),
                shared=obj.metadata.shared, assembly_sha256=sha256(asm.encode()).hexdigest())


def compare(samples, base, arm):
    a, b = samples[base], samples[arm]
    if (len(a) != SAMPLES or len(b) != SAMPLES
            or not all(type(t) in (float, int) and math.isfinite(t) and t > 0 for t in a + b)):
        raise ValueError("Invalid controller event samples")
    ratios = [u / v for u, v in zip(a, b, strict=True)]
    return dict(speedup=median(ratios), forward=median(ratios[::2]), reverse=median(ratios[1::2]),
                wins=sum(x > 1 for x in ratios))


def comparisons(samples):
    return {base: {arm: compare(samples, base, arm) for arm in samples if arm != base}
            for base in samples if base not in SHORTLIST}


def timed(torch, graphs, count):
    """All events share the replay stream. Wait once for the whole balanced sequence."""
    order = tuple(graphs)
    events = [(arm, torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
              for i in range(SAMPLES) for arm in order[::1 if i % 2 == 0 else -1]]
    for graph in graphs.values():
        for _ in range(4):
            graph.replay()
    for arm, start, end in events:
        start.record()
        graphs[arm].replay()
        end.record()
    events[-1][2].synchronize()
    samples = {arm: [] for arm in order}
    for arm, start, end in events:
        samples[arm].append(start.elapsed_time(end) * 1000 / count)
    return samples


def measure(torch, ops, candidate, bank, pairs, width, rotate):
    """12 calls per graph. Reuse one weight or visit the 12 distinct loop layers."""
    count, streams, n, k = bank.shape
    if (count != len(LAYERS) or streams not in STREAMS or (n, k) != (N, K) or width not in WIDTHS
            or pairs.shape != (count, streams, 16, K) or bank.dtype != torch.bfloat16
            or pairs.dtype != bank.dtype or pairs.device != bank.device):
        raise ValueError("Unexpected Mini controller fixture")
    x = pairs[:, :, :width].contiguous().clone()
    w = bank.contiguous().clone()
    storage = x.new_empty((count, streams * width * N + 128))
    y = storage[:, 64:-64].view(count, streams, width, N)
    targets = [i if rotate else 0 for i in range(count)]
    if len({w[i].data_ptr() for i in targets}) != (count if rotate else 1):
        raise ValueError("Unexpected weight aliases")

    def expect():
        return torch.stack([ops.grouped_linear(x[i], w[j], torch.bfloat16) for i, j in enumerate(targets)])

    def check(label, ref):
        if not (torch.equal(y.view(torch.int16), ref.view(torch.int16))
                and (storage[:, :64] == -123).all() and (storage[:, -64:] == -123).all()):
            raise ValueError(f"Controller mismatch or guard overwrite in {label}")

    ref = expect()
    full = torch.stack([ops.grouped_linear(pairs[i].contiguous(), w[j], torch.bfloat16)
                        for i, j in enumerate(targets)])
    if not torch.isfinite(ref).all() or not torch.equal(ref.view(torch.int16), full[:, :, :width].view(torch.int16)):
        raise ValueError("Nonfinite or batch-dependent control")
    info, graphs = {}, {}
    for arm in arms(width):
        grid, constants, options = spec(arm, streams, width)

        def launch():
            for i, j in enumerate(targets):
                args = (x[i], w[j], y[i])
                if arm in SHORTLIST:
                    obj = candidate[grid](*args, **constants, **options)
                else:
                    obj = ops._grouped_linear_kernel[grid](*args, width, **constants, **options)
            return obj

        storage.fill_(-123)
        code = dispatch(launch(), arm)
        check(arm + " eager", ref)
        if any(code["text_sha256"] == v["code"]["text_sha256"] for v in info.values()):
            raise ValueError(f"{arm} repeated a previous binary")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launch()
        graphs[arm] = graph
        info[arm] = dict(code=code, grid=grid, constants=constants, options=options)

    for step in ("changed inputs", "changed weights", "restored"):
        if step == "changed inputs":
            x.copy_(x.flip(-1))
        elif step == "changed weights":
            x.copy_(pairs[:, :, :width])
            w.copy_(w.flip(0))
        else:
            w.copy_(bank)
        wanted = expect()
        if not torch.isfinite(wanted).all() or torch.equal(ref.view(torch.int16), wanted.view(torch.int16)) != (
                step == "restored"):
            raise ValueError("Ineffective controller replay fixture")
        for arm, graph in graphs.items():
            storage.fill_(-123)
            graph.replay()
            check(arm + " " + step, wanted)

    samples = timed(torch, graphs, count)
    return dict(width=width, streams=streams, rotate=rotate, calls=count, words_per_check=ref.numel(),
                launches=info, samples_us=samples, ratios=comparisons(samples))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--execute", action="store_true")
    cli.add_argument("--admitted", action="store_true", help="Queue already verified the full checkpoint")
    for key in ("site", "checkpoint", "dest"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    if not args.execute or not __debug__ or os.environ.get("TRITON_INTERPRET", "0") != "0":
        cli.error("Require explicit --execute, assertions and real device mode")
    from cdna2 import fusion
    from cdna2.components import gpu
    from cdna2.runtime import check_version
    from scripts.loop_down_cpu import inputs, weights
    import numpy as np
    import triton

    site = args.site.resolve()
    identity = fusion.verify(site, "control", site)
    torch, devices = gpu()
    if len(devices) != 1 or "MI210" not in devices[0]["name"] or triton.__version__ != "3.9.0":
        cli.error("Require the pinned single MI210 runtime")
    from cdna2_inkling.ops import loop
    from scripts.loop_down_ops import _loop_down

    if Path(loop.__file__).resolve() != site / "cdna2_inkling/ops/loop.py":
        cli.error("Wrong controller module")
    args.dest.mkdir(parents=True)
    raw = weights(args.checkpoint, admitted=args.admitted)
    banks = torch.from_numpy(raw.view(np.int16)).view(torch.bfloat16).cuda()
    data = np.stack([inputs(layer) for layer in LAYERS])
    pairs = torch.from_numpy(data.view(np.int16)).view(torch.bfloat16).cuda()
    result = dict(site=identity, devices=devices, vllm=check_version(), triton=triton.__version__,
                  weights_sha256=sha256(raw).hexdigest(), source=sha(Path(__file__).with_name("loop_down_ops.py")),
                  revision=models()[MINI]["revision"], component_only=True, qualifies=False, cases=[], complete=False)
    for width, streams, rotate in CASES:
        s = slice(0, 3) if streams == 3 else slice(3, 4)
        row = measure(torch, loop, _loop_down, banks[:, s], pairs[:, s], width, rotate)
        result["cases"].append(row)
        save(args.dest / "summary.json", result)
    result["complete"] = True
    save(args.dest / "summary.json", result)


if __name__ == "__main__":
    main()

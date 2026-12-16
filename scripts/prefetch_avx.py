"""Opt-in AVX2 projection reuse and an alternating, bit-checked CPU benchmark."""

import argparse
import copy
import ctypes
import statistics
import time
from pathlib import Path

import torch
from safetensors import safe_open

from cdna2.io import read, save, sha
from cdna2.models import checkpoint_check
from scripts.dspark_trajectories import PackedCPU
from scripts.prefetch_traffic import validate


class ReuseCPU(PackedCPU):
    """Dispatch the same CPU reference epilogue with disjoint output column slices."""

    def __init__(self, library, threads):
        super().__init__(library, threads)
        self.reuse = ctypes.CDLL(str(library.resolve(strict=True))).projection_reuse
        self.reuse.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 6
        self.reuse.restype = None

    def __call__(self, tensors, name, ids, values, maximum, repetitions):
        if tensors[name].size(0) != 128 or not len(ids):
            raise ValueError("Expected non-empty Mini expert routes")
        # A per-call view leaves the original function pointer and worker pool intact.
        view = copy.copy(self)
        count = len(ids)

        def grouped(*args):
            start, end = args[-2:]
            self.reuse(*args[:-2], count, start // count, end // count)

        view.fn = grouped
        return PackedCPU.__call__(view, tensors, name, ids, values, maximum, repetitions)


def raw_check(project, w, s, ids, x, nv):
    table = project.half_scale if nv else project.mx
    rows = w.shape[1]
    cols = x.shape[1]
    if (
        w.shape != (128, rows, cols // (2 if nv else 1))
        or cols % 32
        or s.shape != (128, rows, cols // (16 if nv else 32))
        or ids.shape != (x.shape[0],)
        or int(ids.min()) < 0
        or int(ids.max()) >= 128
        or ids.dtype != torch.int64
        or w.element_size() != 1
        or s.element_size() != 1
        or x.dtype != torch.float32
        or not all(y.is_contiguous() and y.device.type == "cpu" for y in (w, s, ids, x, table))
    ):
        raise ValueError("Unsafe AVX2 inputs")
    a, b = [torch.full((len(ids), rows), float("nan")) for _ in range(2)]
    args = [y.data_ptr() for y in (w, s, ids, x, table)]
    project.fn(*args, a.data_ptr(), rows, cols, nv, 0, a.numel())
    # Non-divisible partition sizes exercise the same boundaries as worker dispatch.
    for j in range(3):
        project.reuse(*args, b.data_ptr(), rows, cols, nv, len(ids), j * rows // 3, (j + 1) * rows // 3)
    if not a.isfinite().all() or not torch.equal(a.view(torch.int32), b.view(torch.int32)):
        raise ValueError("AVX2 raw output mismatch")
    return a.numel()


WIDTHS = (1, 2, 4, 8, 16, 32, 256, 512)
ARMS = ("control", "reuse", "selective")


def choose(policy, name, ids, nv):
    """A policy contains the minimum mean assignments per distinct expert."""
    threshold = policy.get(("nv/" if nv else "mx/") + name)
    if threshold is None or len(ids) < (64 if nv else 16):
        return False
    return len(ids) >= threshold * len(set(ids.tolist()))


def apply(project, mode, policy, tensors, name, ids, values, maximum, repetitions):
    if mode == "selective":
        mode = "reuse" if choose(policy, name, ids, maximum is not None) else "control"
    if mode not in ARMS[:2]:
        raise ValueError("Unknown CPU projection")
    fn = ReuseCPU if mode == "reuse" else PackedCPU
    return fn.__call__(project, tensors, name, ids, values, maximum, repetitions)


def fit(rows):
    """Keep only a consistent winning suffix of the controlled reuse sweep."""
    limit = None
    for row in sorted(rows, key=lambda r: -r["multiplicity"]):
        ratios = row["ratios"]["reuse"]
        if statistics.median(ratios) < 1.04 or sum(v > 1 for v in ratios) < .75 * len(ratios):
            break
        limit = row["multiplicity"]
    return limit


def measure(project, tensors, name, ids, x, maximum, repeat, pairs, policy):
    args = (tensors, name, ids, x, maximum, repeat)
    arms = ARMS if policy is not None else ARMS[:2]
    expected = apply(project, "control", policy, *args)

    def check(output):
        if not output.isfinite().all() or not torch.equal(output.view(torch.int16), expected.view(torch.int16)):
            raise ValueError("AVX2 rounded output mismatch")

    times = {key: [] for key in arms}
    for key in arms:
        check(apply(project, key, policy, *args))
    for i in range(pairs):
        for key in arms[::(-1 if i%2 else 1)]:
            start = time.perf_counter_ns()
            output = apply(project, key, policy, *args)
            times[key].append((time.perf_counter_ns()-start)*1e-6)
            check(output)
    ratios = {key: [a/b for a,b in zip(times["control"], times[key], strict=True)] for key in arms[1:]}
    return dict(milliseconds=times, ratios=ratios, multiplicity=len(ids)/len(set(ids.tolist())),
                words=expected.numel(), pairs=pairs, unequal=0)


@torch.inference_mode()
def run(routes, target, library, checkpoint, output, threads, pairs):
    if (
        output.exists()
        or pairs < 4
        or pairs % 2
        or threads < 1
        or checkpoint_check(checkpoint, hash_weights=True)
    ):
        raise ValueError("Use a fresh output, complete pairs and the pinned Mini checkpoint")
    torch.set_num_threads(1)
    torch.manual_seed(12152026)
    arrays, _, schedule = validate(read(routes), target / "trajectories.json")
    project = ReuseCPU(library, threads)
    (path,) = checkpoint.glob("model-*.safetensors")
    rows = []
    policy = {}
    report = dict(policy=policy, seed=12152026, manifest=sha(target/'trajectories.json'),
        cpu_only=True,
        library=sha(library),
        threads=threads,
        routes_sha256=sha(routes),
        complete=False,
        rows=rows,
        raw_words=0,
        torch=str(torch.__version__),
    )
    try:
        with safe_open(path, framework="pt", device="cpu") as model:
            for layer in (0, 20):
                nv = layer == 0
                visit = schedule.index((layer, 0))
                for name, repeat, k in (("w13_weight", 8, 2304), ("w2_weight", 1, 1152)):
                    prefix = f"model.llm.layers.{layer}.mlp.experts."
                    extra = ["_amax", "_outer_scale_denominator"] if nv else []
                    bank = {name + s: model.get_tensor(prefix + name + s) for s in ["", "_scale"] + extra}
                    # CPUProjection indexes both packed payloads and FP8 scales by their raw bytes.
                    for suffix in ("", "_scale"):
                        bank[name + suffix] = bank[name + suffix].view(torch.uint8)

                    def take(n):
                        return {key: (t[:, :n].contiguous() if t.ndim == 3 else t) for key, t in bank.items()}

                    mixed = torch.tensor([0, 1, 2, 2, 127, 0, 2, 2, 127, 3, 4, 3, 127, 4, 3, 3, 4])
                    test = take(67)
                    report["raw_words"] += raw_check(
                        project, test[name], test[name + "_scale"], mixed, torch.randn(len(mixed), k), nv
                    )
                    key = ("nv/" if nv else "mx/") + name
                    training = []
                    for fold, sizes in (("fit", (1, 2, 4, 8, 16)), ("validation", WIDTHS)):
                        for size in sizes:
                            tokens = 16 if fold == "fit" else size
                            tensors = take(2304)
                            if fold == "fit":
                                ids = torch.randperm(128)[:128//size].repeat(size)
                            else:
                                source = arrays["chunk" + str(max(256, tokens))]
                                ids = torch.tensor(source[visit, :tokens].flatten(), dtype=torch.int64)
                            values = torch.randn(tokens * 8 // repeat, k)
                            x = values.repeat_interleave(repeat, dim=0)
                            maximum = values.abs().amax(1, keepdim=True) if nv else None
                            report["raw_words"] += raw_check(
                                project, tensors[name], tensors[name + "_scale"], ids, x, nv
                            )
                            item = measure(project, tensors, name, ids, x, maximum, repeat, pairs,
                                           policy if fold == "validation" else None)
                            rows.append(dict(item, fold=fold, key=key, tokens=tokens, layer=layer,
                                             selected=choose(policy, name, ids, nv) if fold=="validation" else None))
                            if fold == "fit":
                                training.append(item)
                            print(key, fold, size, *(round(statistics.median(v), 3)
                                                    for v in item["ratios"].values()), flush=True)
                            save(output, report)
                        if fold == "fit":
                            policy[key] = fit(training)
    finally:
        project.pool.shutdown()
    report["complete"] = True
    save(output, report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("routes", "target", "library", "checkpoint", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--threads", type=int, default=4)
    cli.add_argument("--pairs", type=int, default=8)
    run(**vars(cli.parse_args()))

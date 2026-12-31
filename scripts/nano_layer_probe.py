"""One-layer counterfactuals for a fixed, public calibration prompt."""

from contextlib import ExitStack, contextmanager
from functools import partial
from unittest.mock import patch

from vllm_cdna2.models.mistral5_nano.layout import layers
from vllm_cdna2.models.mistral5_nano.nano_full import require


def plan(sites):
    for i, kind, _ in layers():
        if kind == "M":
            for part in "qkv":
                yield "matrix", f"layers.{i}.attention.w{part}"
    for name in sites:
        if ".experts." in name:
            yield "estimate", name
    for name in sites:
        yield "operand", name


def rescue(raw, mx):
    import torch

    require(
        raw.shape == mx.shape and raw.dtype == mx.dtype == torch.bfloat16 and raw.ndim == 2, "Bad operand"
    )
    magnitude = raw.abs()
    threshold = magnitude.amax(-1, keepdim=True) * 0.875
    keep = (magnitude >= threshold) & (magnitude > 0)
    return torch.where(keep, raw, mx), keep


def stamp():
    import torch

    event = torch.cuda.Event(enable_timing=True)
    event.record()
    return event


def contract(x, w):
    import nano_prefill_mfma as kernel
    import torch
    import triton

    n, k = w.shape
    require(
        k == x.shape[1] == 3072
        and n in (3072, 9216, 4608)
        and x.is_contiguous()
        and w.is_contiguous()
        and 16 < len(x) <= 512
        and x.dtype == w.dtype == torch.bfloat16,
        "Bad GDP operands",
    )
    out = torch.empty((len(x), n), dtype=torch.float32, device=x.device)
    compiled = kernel._project[(triton.cdiv(len(x), 64), n // 64)](x, w, out, len(x), n, k, **kernel.OPTIONS)
    return out, compiled


def screen():
    import torch

    for n in (3072, 9216, 4608):
        x = torch.ones((17, 3072), device="cuda", dtype=torch.bfloat16)
        w = x.new_full((n, 3072), -2)
        out, compiled = contract(x, w)
        require((out == -6144).all() and "v_mfma" in compiled.asm["amdgcn"], "Failed MFMA control")


class Tap:
    """Wrap a single grouped launch without changing the route permutation."""

    def __init__(self, kernel, observe):
        self.kernel = kernel
        self.observe = observe

    def __getitem__(self, grid):
        return partial(self.observe, self.kernel[grid])


@contextmanager
def change(kind, name, bank, launch, records):
    import torch
    from nano_operand_probe import check_rows, delta

    from scripts import nano_grouped_repair as kernels

    local = []
    current = None
    linear, block, prepare = bank.linear, bank.partial, launch.prepare
    starts = []
    samples = []

    def track(x, key, activate=False):
        nonlocal current
        current = key
        return linear(x, key, activate)

    def dense(x, key, activate=False):
        nonlocal current
        current = key
        if key != name or len(x) == 1:
            return linear(x, key, activate)
        require(not activate and kind == "matrix", "Bad GDP target")
        weight = bank[key + ".weight"]
        start = stamp()
        base = linear(x, key, activate)
        mid = stamp()
        out, _ = contract(x, weight)
        value = out.bfloat16()
        end = stamp()
        local.append((start, mid, end, delta(base, value)))
        return value

    def expert(x, ids, gains, prefix):
        nonlocal current
        current = prefix + "experts."
        return block(x, ids, gains, prefix)

    def hit(repeat):
        return current + ("w1" if repeat == 10 else "w2") == name

    def estimate(fn, *args, **kw):
        if hit(args[-2]):
            starts.append(stamp())
        result = fn(*args, **kw)
        if hit(args[-2]):
            starts.append(stamp())
        return result

    def uncorrected(fn, x, w, s, ids, y, mask, k, n, repeat, **kw):
        if not hit(repeat):
            return fn(x, w, s, ids, y, mask, k, n, repeat, **kw)
        require(len(starts) == 2 and len(ids) == 512, "Wrong repair site")
        fixed = torch.empty_like(y)
        start = stamp()
        # repair_packed writes only marked columns, so seed the private control first.
        fixed.copy_(y)
        before = stamp()
        result = fn(x, w, s, ids, fixed, mask, k, n, repeat, **kw)
        end = stamp()
        ordered = torch.empty_like(y)
        bank.ordered.project(x, w, s, ids, ordered, "packed", repeat=repeat)
        samples.append(
            (
                starts[0],
                starts[1],
                start,
                before,
                end,
                torch.cat((delta(fixed, y), delta(ordered, fixed), delta(ordered, y))),
            )
        )
        starts.clear()
        return result

    def observe(x, table, out, *, activate=False, mx=True):
        prepare(x, table, out, activate=activate, mx=mx)
        key = current + ("w2" if activate else "w1") if current.endswith(".") else current
        if key != name or samples:
            return
        # The bypassed buffer is already activated, with the original clamp.
        source = out
        rounded = torch.empty_like(source)
        from vllm_cdna2.models.mistral5 import mistral5_ops

        start = stamp()
        mistral5_ops.prepare_rows[(len(source), (source.shape[1] + 255) // 256)](
            source, source, rounded, K=source.shape[1], B=256, ACT=False, MX=True, **launch.OPTIONS
        )
        mid = stamp()
        mixed, mask = rescue(source, rounded)
        end = stamp()
        samples.append(
            (
                start,
                mid,
                end,
                torch.stack(
                    (mask.sum(), (rounded != source).sum(), (mixed != source).sum(), (mixed != rounded).sum())
                ),
            )
        )

    with ExitStack() as stack:
        stack.enter_context(patch.object(bank, "linear", dense if kind == "matrix" else track))
        stack.enter_context(patch.object(bank, "partial", expert))
        if kind == "estimate":
            stack.enter_context(patch.object(kernels, "estimate", Tap(kernels.estimate, estimate)))
            stack.enter_context(
                patch.object(kernels, "repair_packed", Tap(kernels.repair_packed, uncorrected))
            )
        if kind == "operand":
            stack.enter_context(patch.object(launch, "prepare", observe))
        yield
    torch.cuda.synchronize()
    if kind == "matrix":
        require(len(local) == 5, "Missing GDP exposure")
        rows = [[a.elapsed_time(b), b.elapsed_time(c), *d.tolist()] for a, b, c, d in local]
    elif kind == "estimate":
        require(len(samples) == 4 and not starts, "Missing grouped exposure")
        rows = [
            [a.elapsed_time(c) + d.elapsed_time(e), a.elapsed_time(b), *v.tolist()]
            for a, b, c, d, e, v in samples
        ]
    else:
        require(len(samples) == 1, "Missing outlier screen")
        rows = [[a.elapsed_time(b), b.elapsed_time(c), *v.tolist()] for a, b, c, v in samples]
    check_rows(rows)
    records["local"] = rows


def run(llm, target, root):
    import nano_operand_probe as probe

    from vllm_cdna2.io import digest, save
    from vllm_cdna2.models.mistral5_nano import nano_full as nf

    engine = llm.llm_engine
    ids = probe.prompt(llm.get_tokenizer(), "S405", 384)
    with probe.matched(target, engine) as counts:

        def replay(tag, arm=None, extension=None, measure=False):
            counts.clear()
            row = probe.capture(engine, target, ids, arm or set(), tag, extension=extension, measure=measure)
            if not measure:
                require(counts == dict(panels=400, grouped=224, other=56), f"Dispatch drift {counts}")
            return row

        ref = replay("reference")
        control = replay("profile", measure=True)
        probe.compare(ref, control, ids, rollback=True)
        save(
            root / "reference.json",
            dict(
                prompt=digest(ids[:-2]),
                cost=control["cost"],
                dispatch=control["dispatch"],
                timing=control["time"],
            ),
        )
        del control
        for i, (kind, name) in enumerate(plan(tuple(probe.sites()))):
            trial = {name} if kind == "operand" else set()
            row = replay(f"trial-{i}", trial, partial(change, kind, name))
            result = probe.compare(ref, row, ids)
            local = row["local"]
            del row
            restored = replay(f"rollback-{i}")
            probe.compare(ref, restored, ids, rollback=True)
            del restored
            save(root / f"{i:03}.json", dict(kind=kind, name=name, local=local, result=result))
            print(
                "restored",
                i,
                kind,
                name,
                len(result["routes"]),
                len(result["states"]),
                max(result["teacher"]["kl"]),
                flush=True,
            )
    require(nf.clear_state(engine, target) == 72, "Dirty rollback")

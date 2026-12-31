"""One-worker calibration probe. Never import from serving code."""

from collections import Counter
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

from vllm_cdna2.models.mistral5_nano import quality
from vllm_cdna2.models.mistral5_nano.layout import layers
from vllm_cdna2.models.mistral5_nano.nano_full import require


def sites():
    for i, kind, moe in layers():
        if kind == "*":
            for key in ("wq", "wk", "wv", "wo", "indexer.wq_b"):
                yield f"layers.{i}.attention.{key}"
        if moe or kind == "-":
            for key in ("shared_experts", "experts") if moe else ("ffn.ffn",):
                for part in (1, 2):
                    yield f"layers.{i}.{key}.w{part}"


def family(name):
    return name.split(".", 2)[2]


def prompt(tokenizer, tag, tail):
    text = "".join(
        f"Batch {tag}-{tail}-{i}. Place {i * 7 % 113} brass pins in tray {i % 13}. Record the balance.\n"
        for i in range(220)
    )
    ids = list(tokenizer.encode(text))[: 2048 + tail + 2]
    require(len(ids) == 2050 + tail, "Short calibration input")
    return ids


def delta(a, b):
    import torch

    require(a.shape == b.shape and a.dtype == b.dtype and a.is_floating_point(), "Unmatched observations")
    return torch.stack(
        (
            (
                a.contiguous().view(torch.uint8).reshape(a.numel(), -1)
                != b.contiguous().view(torch.uint8).reshape(b.numel(), -1)
            )
            .any(1)
            .sum()
            .double(),
            (a - b).abs().max().double(),
        )
    )


def check_rows(rows):
    import math

    require(all(math.isfinite(x) for row in rows for x in row), "Nonfinite observation")


def routes(a, b):
    import torch

    (ids, gains, gap), (other, alt, second) = a, b
    require(
        ids.shape == other.shape == gains.shape == alt.shape == (len(gap), 10) and gap.shape == second.shape,
        "Incomplete routes",
    )
    changed = (ids != other).any(1)
    membership = (ids.sort(1).values != other.sort(1).values).any(1)
    first = changed.int().argmax()
    return torch.stack(
        (
            membership.sum(),
            (changed & ~membership).sum(),
            (gains != alt).any(1).sum(),
            gap.min(),
            second.min(),
            first,
            gap[first],
            second[first],
        )
    ).double()


@contextmanager
def matched(target, engine):
    """Reuse the 512 repair, signed panel and convolution experiments."""
    import torch
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

    from scripts import nano_cold_panels, nano_prefill_memory
    from scripts import nano_grouped_repair as kernels
    from vllm_cdna2.models.mistral5 import mistral5_launch as launch
    from vllm_cdna2.models.mistral5_nano import ordered_panel

    base, original = ordered_panel.project, launch.expert_block
    ordered = target.model.ordered
    require(not ordered.expert_reuse and not any(target.model.tiles), "Wrong expert path")
    shapes = ((4096, 3072), (3072, 4096), (12288, 3072), (3072, 12288))
    counts = Counter()

    def panel(x, w, s, ids, out, mode, repeat=1, *, prefill_tile=False):
        if (
            mode == "trunc_signed"
            and repeat == 1
            and not prefill_tile
            and 384 <= len(x) <= 512
            and tuple(w.shape) in shapes
        ):
            counts["panels"] += 1
            nano_cold_panels.launch(x, w, s, out, (16, 16))
            return
        return base(x, w, s, ids, out, mode, repeat, prefill_tile=prefill_tile)

    def repaired(x, w, s, ids, y, mode, *, repeat=1, routing=None):
        slots, cols = y.shape
        k = x.shape[1]
        require(
            mode == "packed" and len(ids) == 512 and (k, cols, repeat) in ((768, 4096, 10), (4096, 768, 1)),
            "Unexpected grouped projection",
        )
        counts["grouped"] += 1
        mask = torch.empty_like(y, dtype=torch.uint8)
        opts = dict(num_stages=1, enable_fp_fusion=False)
        kernels.estimate[(len(routing[1]), cols // 32)](
            x, w, s, *routing, y, mask, slots, k, cols, repeat, 32, num_warps=2, **opts
        )
        kernels.compact[(slots, cols // 128)](mask, cols, num_warps=1, **opts)
        kernels.repair_packed[(slots, cols // 8)](x, w, s, ids, y, mask, k, cols, repeat, num_warps=1, **opts)

    def block(x, ids, gains, up, down, table, scratch, out, *, routing=None, projector=None):
        require(routing is None and projector == ordered.project, "Wrong routing")
        if len(x) == 512:
            routing = moe_align_block_size(ids, 32, 512, pad_sorted_ids=True)
            projector = repaired
        else:
            counts["other"] += 1
        return original(x, ids, gains, up, down, table, scratch, out, routing=routing, projector=projector)

    with (
        nano_prefill_memory.prefill(target, engine),
        patch.object(ordered_panel, "project", panel),
        patch.object(launch, "expert_block", block),
        patch.object(target, "decode_graph", None),
    ):
        yield counts


@contextmanager
def direct(launch, active, record):
    """Alias the projector input only when no activation table is required."""
    linear, block, prepare = launch.linear, launch.expert_block, launch.prepare

    def dense(x, *args, **kw):
        if active(False) and kw["activation"] is None:
            kw["scratch"] = x
        return linear(x, *args, **kw)

    def routed(x, ids, gains, up, down, table, scratch, out, **kw):
        if active(False):
            scratch = (x, *scratch[1:])
        return block(x, ids, gains, up, down, table, scratch, out, **kw)

    def operand(x, table, out, *, activate=False, mx=True):
        bypass = active(activate)
        require(mx and (out is x) == (bypass and not activate), "Unsafe scratch alias")
        finish = record(x, activate, bypass)
        if activate or not bypass:
            prepare(x, table, out, activate=activate, mx=not bypass)
        if finish:
            finish()

    with (
        patch.object(launch, "linear", dense),
        patch.object(launch, "expert_block", routed),
        patch.object(launch, "prepare", operand),
    ):
        yield


def screen(device):
    import torch

    from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
    from vllm_cdna2.models.mistral5 import mistral5_fast as fast

    for routed in (False, True):
        table = fast.activation_table(routed=routed, device="cpu")
        for n in (1, 384, 504, 512):
            x = torch.linspace(-32, 32, 4096).bfloat16().repeat(n, 1)
            y = cpu.activate(x, 16.0, routed=routed)
            source = x.to(device)
            if device == "cpu":
                actual = table[x.view(torch.int16).long() & 65535]
            else:
                from vllm_cdna2.models.mistral5 import mistral5_launch as launch

                actual = torch.empty_like(source)
                launch.prepare(source, table.to(device), actual, activate=True, mx=False)
            require(torch.equal(y.view(torch.int16), actual.cpu().view(torch.int16)), "Activation mismatch")


def capture(engine, target, ids, trial, tag, *, measure=False, extension=None):
    """Run a teacher-forced continuation. Keep just the committed state per window."""
    import torch

    from vllm_cdna2.models.mistral5 import mistral5_launch as launch
    from vllm_cdna2.models.mistral5_nano import nano_full as nf
    from vllm_cdna2.models.mistral5_nano import ordered_router, ordered_sigmoid
    from vllm_cdna2.models.mistral5_nano import qualification_worker as worker

    bank = target.model
    ordered = bank.ordered
    require(target.decode_graph is None and nf.clear_state(engine, target) == 72, "Dirty worker")
    original, expert, window, route, forward = (
        bank.linear,
        bank.partial,
        ordered.window,
        ordered_router.ordered_route,
        target.forward,
    )
    selected = set(sites())
    records = {k: {} for k in ("states", "mixed", "routes", "logits", "dispatch", "cost")}
    phase = -1
    current = None
    override = None
    margins = []
    plan = []

    def actual(activate):
        return current + ("w2" if activate else "w1") if current.endswith(".") else current

    def enabled(activate):
        name = actual(activate)
        if override is not None:
            return override == name
        return name in trial

    def record(x, activate, bypass):
        name = actual(activate)
        require(name in selected and activate == name.endswith(".w2"), "Unexpected preparation")
        if override is None:
            key = f"{phase}/{name}"
            require(key not in records["dispatch"], "Duplicate preparation")
            records["dispatch"][key] = (bypass, x.numel() * x.element_size(), activate)
        elif name == sampled:
            tick()
            plan.append((x, activate, bypass))
            return tick

    def tick():
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        events.append(event)

    def replay(names, fn, args):
        nonlocal override, sampled, events
        for sampled in names:
            for j, direct_input in enumerate((False, True, True, False)):
                override = sampled if direct_input else ""
                plan.clear()
                events = []
                tick()
                value = fn(*args)
                tick()
                require(len(plan) == 1 and len(events) == 4, "Missing projector")
                if j == 0:
                    baseline = value
                change = delta(baseline, value)
                samples.append((f"{phase}/{sampled}", j, events, change))
            override = None
            plan.clear()

    def dense(x, name, activate=False):
        nonlocal current
        current = name
        if measure and phase in (0, 4, 5) and name in selected:
            replay([name], original, (x, name, activate))
        return original(x, name, activate)

    def partial(x, ids, gains, prefix):
        nonlocal current
        current = prefix + "experts."
        key = f"{phase}/{prefix}experts"
        require(len(margins) == 1, "Missing route")
        records["routes"][key] = (ids, gains, margins.pop())
        if measure and phase in (0, 4, 5):
            replay([current + "w1", current + "w2"], expert, (x, ids, gains, prefix))
        value = expert(x, ids, gains, prefix)
        records["mixed"][key] = value
        return value

    def router(x, bias, *, vector_exp=False):
        gains, ids = route(x, bias, vector_exp=vector_exp)
        require(vector_exp, "Wrong router")
        scores = ordered_sigmoid.sigmoid(x) + bias.float()
        top = scores.topk(11).values
        margins.append(top[:, 9] - top[:, 10])
        return gains, ids

    def gdp(w, a, x, conv, state):
        result = window(w, a, x, conv, state)
        records["states"][f"{phase}/{a}"] = result[2][-1].clone()
        return result

    inputs, positions = [], []

    def step(input_ids, positions_arg=None, *args, **kwargs):
        nonlocal phase
        phase += 1
        pos = kwargs.pop("positions", positions_arg)
        inputs.append(input_ids.detach().clone())
        positions.append(pos.detach().clone())
        out = forward(input_ids, pos, *args, **kwargs)
        require(len(out) == (512, 512, 512, 512, len(ids) - 2050, 1)[phase], "Wrong chunk")
        records["logits"][phase] = target._eager_logits(out[-1:]).float().clone()
        return out

    def force(hidden_states):
        logits = target._eager_logits(hidden_states)
        if phase < 4:
            return logits
        logits.fill_(-1000)
        logits[:, ids[-2 if phase < 5 else -1]] = 0
        return logits

    samples = []
    sampled = events = None
    with ExitStack() as stack:
        for obj, key, fn in (
            (bank, "linear", dense),
            (bank, "partial", partial),
            (ordered, "window", gdp),
            (ordered_router, "ordered_route", router),
            (target, "forward", step),
            (target, "compute_logits", force),
        ):
            stack.enter_context(patch.object(obj, key, fn))
        stack.enter_context(direct(launch, enabled, record))
        if extension:
            stack.enter_context(extension(bank, launch, records))
        row = nf.generate(engine, ids[:-2], tag, worker.sampling(2, ignore_eos=True))
    records["time"] = {k: row[k] for k in ("ttft", "elapsed", "decode_tps")}
    require(
        row["tokens"] == ids[-2:]
        and phase == 5
        and row["finish"] == "length"
        and torch.cat(inputs).tolist() == ids[:-1]
        and torch.cat(positions).tolist() == list(range(len(ids) - 1)),
        "Wrong common history",
    )
    require(len(records["routes"]) == 28 * 6 and len(records["states"]) == 32 * 6, "Missing checkpoints")
    require(
        records["dispatch"].keys() == {f"{p}/{name}" for p in range(6) for name in selected}
        and all(v[0] == (k.split("/", 1)[1] in trial) for k, v in records["dispatch"].items()),
        "Bad exposure",
    )
    torch.cuda.synchronize()
    for key, j, (start, prep, done, end), change in samples:
        records["cost"].setdefault(key, []).append(
            [start.elapsed_time(end), prep.elapsed_time(done), *change.tolist()]
        )
    for costs in records["cost"].values():
        check_rows(costs)
        require(
            len(costs) == 4 and costs[0][2:] == costs[3][2:] == [0, 0] and costs[1][2:] == costs[2][2:],
            "Unstable local output",
        )
    return records


def compare(ref, alt, ids, *, rollback=False):
    import torch

    result = {}
    for key in ("routes", "mixed", "states", "logits"):
        a, b = ref[key], alt[key]
        require(a.keys() == b.keys(), "Missing checkpoint")
        values = torch.stack([(routes if key == "routes" else delta)(v, b[k]) for k, v in a.items()]).tolist()
        check_rows(values)
        if rollback:
            require(not any(any(row[: 3 if key == "routes" else 1]) for row in values), "Rollback mismatch")
        result[key] = {k: row for k, row in zip(a, values) if any(row[: 3 if key == "routes" else 1])}
    result["teacher"] = quality.distributions(
        *(torch.cat(list(t["logits"].values())) for t in (ref, alt)),
        [ids[512 * i] for i in range(1, 5)] + ids[-2:],
    )
    return result


def run(llm, target, root):
    import torch

    from vllm_cdna2.io import digest, save
    from vllm_cdna2.models.mistral5_nano import nano_full as nf

    engine = llm.llm_engine
    groups = {f: {name for name in sites() if family(name) == f} for f in sorted(set(map(family, sites())))}
    for tail in (504, 384):
        ids = prompt(llm.get_tokenizer(), "D404", tail)
        with matched(target, engine) as counts:
            ref = capture(engine, target, ids, set(), f"warm-{tail}")
            require(counts == dict(panels=400, grouped=224, other=56), f"Wrong dispatch {counts}")
            local = capture(engine, target, ids, set(), f"profile-{tail}", measure=True)
            compare(ref, local, ids, rollback=True)
            save(
                root / f"profile-{tail}.json",
                dict(cost=local["cost"], dispatch=ref["dispatch"], prompt=digest(ids[:-2])),
            )
            del local
            for key, trial in groups.items():
                timing = []
                for i, arm in enumerate((set(), trial, trial, set())):
                    counts.clear()
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    base = torch.cuda.memory_allocated()
                    obs = capture(engine, target, ids, arm, f"{tail}-{key}-{i}")
                    torch.cuda.synchronize()
                    require(counts == dict(panels=400, grouped=224, other=56), f"Dispatch drift {counts}")
                    timing.append(
                        dict(
                            **obs["time"],
                            peak=torch.cuda.max_memory_allocated(),
                            base=base,
                            reserved=torch.cuda.max_memory_reserved(),
                        )
                    )
                    data = compare(ref, obs, ids, rollback=not arm)
                    if i == 1:
                        first = data
                    if i == 2:
                        require(data == first, "Unstable trial")
                    del obs
                print(
                    "observed",
                    tail,
                    key,
                    len(first["routes"]),
                    len(first["states"]),
                    max(first["teacher"]["kl"]),
                    flush=True,
                )
                save(root / f"{tail}-{key}.json", dict(result=first, time=timing))
            del ref
        require(nf.clear_state(engine, target) == 72, "Dirty rollback")

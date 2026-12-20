"""Separate eager-only diagnostic for the seven fixed chunked requests."""

import os

from vllm_cdna2.catalog import MINI, models
from vllm_cdna2.io import append, digest, rows, save
from vllm_cdna2.kernels.common.reference.numerics import visits


def prompts():
    return [
        [151 + i, 181 + i] * size + [200 + i] for i, size in enumerate((32, 510, 513, 630, 1023, 1024, 1025))
    ]


def schedule(ids, starts, lengths, positions, slots, expected):
    """Use absolute logical rows, validating each scheduler interval and its physical slots."""
    if (
        len(starts) < len(ids) + 1
        or not ids
        or len(set(ids)) != len(ids)
        or starts[0] != 0
        or starts[len(ids)] > min(len(positions), len(slots))
    ):
        raise ValueError("Ambiguous request identity or incomplete offsets")
    result, occupied = [], set()
    for i, name in enumerate(ids):
        a, b = starts[i : i + 2]
        first = lengths[i] - (b - a)
        if (
            name not in expected
            or not 0 <= first < lengths[i] <= expected[name]
            or a >= b
            or positions[a:b] != list(range(first, lengths[i]))
        ):
            raise ValueError("Sequence gap or wrong position")
        for j in range(a, b):
            if slots[j] < 0 or slots[j] in occupied:
                raise ValueError("Padding or duplicate slot in live rows")
            occupied.add(slots[j])
        result.append((name, a, b, first))
    return result


STAGES = ("input", "attention", "conv", "expert_input", "expert", "residual")


def validate_steps(steps, expected, order):
    coverage = {}
    requests = {}
    padding = 0
    for step in steps:
        if step["visits"] != order:
            raise ValueError("Missing or reordered visits")
        padding += step["padding"]
        for name, a, b, start in step["parts"]:
            identity = step["requests"][name]
            if requests.setdefault(name, identity) != identity:
                raise ValueError("Restarted request")
            seen = coverage.setdefault(name, set())
            interval = range(start, start + b - a)
            if seen.intersection(interval):
                raise ValueError("Duplicate logical row")
            seen.update(interval)
    if coverage != {k: set(range(v)) for k, v in expected.items()}:
        raise ValueError("Gaps in scheduled rows")
    return padding


def order():
    return ["embed"] + [
        f"{i}.{p}.{stage}" for i, p in visits(models()[MINI]["config"]["text_config"]) for stage in STAGES
    ]


def install(model, directory):
    import torch
    import vllm.model_executor.determinism.batch_invariant as batch_invariant
    from vllm.forward_context import get_forward_context
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from vllm_cdna2.models.inkling2.backend import attention

    original = GPUModelRunner.prepare_inputs
    state, names, baseline = {}, {}, {}
    expected = {digest(p): len(p) for p in prompts()}
    stages = order()

    def prepare(runner, scheduler_output, *args, **kwargs):
        batch = original(runner, scheduler_output, *args, **kwargs)
        state.clear()
        if not (directory / "compare.ready").exists():
            return batch
        for request in scheduler_output.scheduled_new_reqs:
            # vLLM 0.35 uses an int32 TokenBuffer (array), not a JSON list.
            names[request.req_id] = digest(list(request.prompt_token_ids))
        state.update(ids=batch.req_ids, mixed=(directory / "mixed.ready").exists())
        return batch

    GPUModelRunner.prepare_inputs = prepare

    def capture(stage, tensor):
        if not state.get("ids"):
            return
        record = state["record"]
        if stage != stages[len(record["visits"])]:
            raise ValueError(f"Missing or reordered stage before {stage}")
        record["visits"].append(stage)
        for key, a, b, first in record["parts"]:
            data = tensor[a:b].detach().to("cpu", copy=True).contiguous()
            if not torch.isfinite(data).all():
                raise ValueError(f"Nonfinite row at {stage}")
            if not state["mixed"]:
                if (key, stage) not in baseline:
                    baseline[key, stage] = data.new_empty((expected[key], *data.shape[1:]))
                baseline[key, stage][first : first + b - a].copy_(data)
                continue
            old = baseline[key, stage][first : first + b - a]
            if old.dtype != data.dtype or old.shape != data.shape:
                raise ValueError("Stage layout changed")
            mask = (old.view(torch.uint8) != data.view(torch.uint8)).flatten(1).any(1)
            if mask.any():
                j = int(mask.int().argmax())
                delta = (data[j].float() - old[j].float()).abs().flatten()
                bits = (data[j].view(torch.uint8) ^ old[j].view(torch.uint8)).flatten()
                record["changes"].append(
                    dict(
                        request=key,
                        stage=stage,
                        position=first + j,
                        coordinate=int(delta.argmax()),
                        max_abs=float(delta.max()),
                        differing_bits=sum(int(x).bit_count() for x in bits.tolist()),
                    )
                )
        if len(record["visits"]) == len(stages):
            append(directory / "steps.jsonl", record)
            state.clear()

    def embed(module, args, value):
        if state.get("ids"):
            state["embed"] = value.clone()

    def before(module, args, kwargs):
        if not state.get("ids"):
            return
        md = get_forward_context().attn_metadata[module.prefix]
        ids = [names[i] for i in state["ids"]]
        pos, slots = args[0].tolist(), md.slot_mapping.tolist()
        starts, lengths = md.query_start_loc.tolist(), md.seq_lens.tolist()
        parts = schedule(ids, starts, lengths, pos, slots, expected)
        state["record"] = dict(
            mixed=state["mixed"],
            requests=dict(zip(ids, state["ids"])),
            parts=parts,
            padding=len(pos) - starts[len(ids)],
            starts=starts,
            lengths=lengths,
            slots=slots,
            positions=pos,
            visits=[],
            changes=[],
            paths=[],
            invariant=os.getenv("VLLM_BATCH_INVARIANT"),
            overrides=getattr(batch_invariant, "_batch_invariant_LIB", None) is not None,
        )
        capture("embed", state.pop("embed"))

    def wrap(function):
        def kernel(*args, **kwargs):
            value = function(*args, **kwargs)
            if "record" in state:
                state["record"]["paths"].append([function.__name__, kwargs.get("num_splits", 0)])
            return value

        return kernel

    attention.rel_decode_attention = wrap(attention.rel_decode_attention)
    attention.gated_rel_attention = wrap(attention.gated_rel_attention)
    model.embed_tokens.register_forward_hook(embed)
    model.layers[0].attn.register_forward_pre_hook(before, with_kwargs=True)

    def stage(i, label, tensor):
        if "record" in state:
            capture(f"{i}.{state['pass']}.{label}", tensor)

    def begin(module, args, kwargs):
        if "record" in state:
            state["pass"] = kwargs.get("pass_idx", 0)
            stage(indices[module], "input", args[1])

    indices = {layer.attn: i for i, layer in enumerate(model.layers)}
    for i, layer in enumerate(model.layers):
        layer.attn.register_forward_pre_hook(begin, with_kwargs=True)
        layer.mlp.register_forward_pre_hook(lambda m, a, j=i: stage(j, "expert_input", a[0]))
        for label, module in zip(
            ("attention", "conv", "expert", "residual"),
            (layer.attn, layer.attn_sconv, layer.mlp, layer.mlp_sconv),
        ):
            module.register_forward_hook(lambda m, a, t, j=i, name=label: stage(j, name, t))


def run(directory, invariant):
    from vllm_cdna2 import isolation, serve

    items = prompts()
    singles = [serve.greedy_batch([p], max_tokens=1)[0] for p in items]
    expected = {digest(p): len(p) for p in items}
    stages = order()
    validate_steps(rows(directory / "steps.jsonl"), expected, stages)
    (directory / "mixed.ready").touch()
    mixed = serve.greedy_batch(items, max_tokens=1)
    steps = rows(directory / "steps.jsonl")
    padding = validate_steps([r for r in steps if r["mixed"]], expected, stages)
    if any(
        s["invariant"] != invariant or s["overrides"] != bool(invariant) or len(s["paths"]) != 48
        for s in steps
    ):
        raise ValueError("Missing worker override or kernel dispatch evidence")
    result = []
    for p, x, y in zip(items, singles, mixed, strict=True):
        check = isolation.compare_continuations(f"chunked-{len(p)}", x, y)
        changes = [c for s in steps for c in s["changes"] if c["request"] == digest(p)]
        first = min(changes, key=lambda c: (stages.index(c["stage"]), c["position"]), default=None)
        result.append(dict(check, solo=x, mixed=y, first=first, padding=padding))
    save(directory / "chunked.json", result)
    if any(r["verdict"] != "pass" or (r["first"] and r["first"]["stage"] == "embed") for r in result):
        raise ValueError("Chunked score, token or embedding mismatch")

"""Private, untimed TP1 quality probes. Run inside the Nano qualification worker."""

from unittest.mock import patch

from vllm_cdna2.io import digest
from vllm_cdna2.models.mistral5_nano import nano_full as nf
from vllm_cdna2.models.mistral5_nano import qualification, qualification_worker
from vllm_cdna2.models.mistral5_nano.quality import (
    ANSWER_CAP,
    ANSWER_PROTOCOL,
    CAP,
    RETRIEVAL_CAP,
    SIZES,
    SLICES,
    STEPS,
    VOCAB,
    check_candidate,
    free_cap,
)


def fixture(tokenizer, split, name, i, *, answers=False, candidate=None):
    """Public synthetic tasks, with disjoint versioned calibration and holdout seeds."""
    nf.require(name in SLICES and type(i) is int and 0 <= i < SIZES[split], "Invalid quality case")
    key = [split, name, i]
    nf.require(type(answers) is bool, "Expected explicit answer protocol selection")
    version = ANSWER_PROTOCOL if answers else "nano-quality-v1"
    if candidate is not None:
        nf.require(answers, "Candidate draw requires answer protocol")
        check_candidate(candidate)
    seed = int(digest([version, key] if candidate is None else [version, candidate, key]), 16)
    a, b, c = 10 + seed % 89, 2 + (seed >> 16) % 18, 1 + (seed >> 32) % 9
    code = 10000 + (seed >> 48) % 90000
    answer = None
    if name == "code":
        answer = str((a + b) * c)
        question = (
            f"Give the printed integer first, then explain this Python program.\n"
            f"def adjust_{code}(x):\n    return (x + {b}) * {c}\nprint(adjust_{code}({a}))"
        )
        continuation = (
            f"{answer}\nThe function receives the integer {a}. It first adds {b} to the input, "
            f"giving {a + b}. It then multiplies this result by {c}, returns the product, and "
            "the print call displays that integer on one line."
        )
    elif name == "reasoning":
        answer = str(a * b - c)
        question = (
            f"Depot {code} packed {a} boxes with {b} pins each and then removed {c} pins in total. "
            "How many pins remain? Give the integer first, then show your calculation."
        )
        continuation = (
            f"{answer}\nEach of the {a} boxes started with {b} pins. The starting inventory "
            f"was {a} times {b}, or {a * b} pins. Subtracting the {c} pins removed from that "
            f"inventory leaves {answer} pins."
        )
    elif name == "prose":
        noun = ("lanterns", "notebooks", "maps", "baskets", "kites", "posters")[seed % 6]
        question = (
            f"Draft a brief notice for workshop {code}. We have {a} {noun} for {b} groups. "
            f"Ask each group to return them by {c} pm and explain why."
        )
        continuation = (
            f"Workshop {code} notice\nWe have {a} {noun} to share among {b} groups. "
            f"Please return all borrowed {noun} by {c} pm so the volunteers can inspect "
            "them and prepare the equipment for the next session."
        )
    else:
        answer = str(code)
        question = "What was the lighthouse inventory number? Give the number first and explain the source."
        continuation = (
            f"{code}\nThe lighthouse entry states that its inventory number was {code}. "
            "I used the entry marked lighthouse, not the survey entries recording bird counts "
            "at the other stations along the river."
        )
    options = {"reasoning_effort": "low"} if answers else {}
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}], add_generation_prompt=True, **options
    )
    if name == "retrieval":
        # Retain BOS and the full question. Insert a unique entry at variable depth.
        marker = tokenizer.encode(f"\nLighthouse inventory number: {code}.\n")[1:]
        filler = tokenizer.encode(
            "".join(
                f"Survey entry {j}. At station {j % 37}, the team counted {(j * 17) % 103} nesting birds along the river.\n"
                for j in range(240)
            )
        )[1:]
        context = 4096 - RETRIEVAL_CAP if answers else 3968
        remaining = context - len(prompt) - len(marker)
        pos = (seed >> 80) % remaining
        prompt = [1] + filler[:pos] + marker + filler[pos:remaining] + prompt[1:]
        nf.require(len(prompt) == context, "Short retrieval history")
    budget = (RETRIEVAL_CAP if name == "retrieval" else ANSWER_CAP) if answers else CAP
    target = tokenizer.encode(continuation)[1 : 1 + STEPS]
    nf.require(
        len(target) == STEPS
        and len(prompt) <= 4096 - budget
        and prompt[0] == 1
        and all(type(t) is int and 0 <= t < VOCAB for t in prompt + target)
        and not {1, 2}.intersection(target),
        "Invalid Tekken history",
    )
    case = dict(id=key, prompt=prompt, teacher=target, answer=answer)
    if answers:
        case["protocol"] = ANSWER_PROTOCOL
    if candidate is not None:
        case["candidate"] = candidate
    return case


def fixtures(tokenizer, *, answers=False, candidate=None):
    qualification.check_tokenizer(tokenizer)
    cases = {}
    seen = set()
    for split, n in SIZES.items():
        cases[split] = {}
        for name in SLICES:
            for i in range(n):
                case = fixture(tokenizer, split, name, i, answers=answers, candidate=candidate)
                h = digest(case["prompt"])
                nf.require(h not in seen, "Duplicate prompt across quality fixtures")
                seen.add(h)
                cases[split][name, i] = case
    return cases


def free_history(case, free, inputs, positions):
    """Match actual forwards, including at most one consumption of the final EOS."""
    tokens = free["tokens"]
    history = case["prompt"] + tokens[:-1]
    terminal = (
        free["finish"] == "stop"
        and len(tokens) < free_cap(case)
        and tokens[-1] == 2
        and inputs == history + [2]
    )
    nf.require(
        (inputs == history or terminal) and positions == list(range(len(inputs))),
        f"Wrong free history ({len(inputs)} inputs for {len(history)} committed positions)",
    )
    return terminal


def capture(engine, target, reset, case, tag, tokenizer, *, audit=False):
    """Observe original logits and force only the sampler copy. Never time this request."""
    import torch

    prompt = case["prompt"]
    teacher = case["teacher"]
    original = target.compute_logits
    forward = target.forward
    rows = []
    inputs = []
    positions = []
    consumed = 0

    def record(input_ids, positions_arg=None, *args, **kwargs):
        nonlocal consumed
        consumed += len(input_ids)
        pos = kwargs.pop("positions", positions_arg)
        inputs.append(input_ids.detach().clone())
        positions.append(pos.detach().clone())
        return forward(input_ids, pos, *args, **kwargs)

    def force(hidden_states):
        logits = original(hidden_states)
        # vLLM can project a provisional row for an unfinished prompt chunk.
        # Its sampler discards that token. Keep the unmodified logits there.
        if consumed < len(prompt):
            return logits
        nf.require(
            consumed == len(prompt) + len(rows)
            and logits.shape == (1, VOCAB)
            and logits.dtype == torch.float32
            and len(rows) < STEPS,
            "Expected a single full logit row",
        )
        rows.append(logits.detach().clone())
        forced = torch.full_like(logits, -torch.inf)
        forced[0, teacher[len(rows) - 1]] = 0
        return forced

    traces = {}

    def request(name, ids, cap, **sampling):
        def generate():
            params = qualification_worker.sampling(cap, **sampling)
            return nf.generate(engine, ids, tag + "-" + name, params, cap=cap)

        if not audit:
            return generate()
        result, traces[name] = audited_request(target.model, generate)
        return result

    reset()
    with patch.object(target, "forward", record), patch.object(target, "compute_logits", force):
        row = request("teacher", prompt, STEPS, ignore_eos=True)
    history = prompt + teacher[:-1]
    nf.require(
        row["tokens"] == teacher
        and row["finish"] == "length"
        and len(rows) == STEPS
        and torch.cat(inputs).tolist() == history
        and torch.cat(positions).tolist() == list(range(len(history))),
        "Wrong teacher history",
    )
    reset()
    inputs.clear()
    positions.clear()
    with patch.object(target, "forward", record):
        free = request("free", prompt, free_cap(case))
    terminal = free_history(case, free, torch.cat(inputs).tolist(), torch.cat(positions).tolist())
    return dict(
        trace=traces,
        terminal_eos=terminal,
        fixture=digest(case),
        correct=grade(tokenizer, case, free["tokens"]),
        logits=torch.cat(rows),
        tokens=free["tokens"],
        scores=free["scores"],
        finish=free["finish"],
    )


def grade(tokenizer, case, tokens):
    """Match the requested leading integer. Never execute a generated program."""
    import re

    if free_cap(case) != CAP:
        # Keep every generated decision in the numerical comparison. Only
        # the answer grade uses the text after Tekken v15's closing marker.
        if tokens[-1] != 2:
            return False if case["answer"] is not None else None
        visible = tokens[:-1]
        marks = [t for t in visible if t in (34, 35)]
        if marks:
            nf.require(marks == [34, 35] and visible[0] == 34, "Malformed reasoning delimiters")
            visible = visible[visible.index(35) + 1 :]
        nf.require(visible and not {1, 2}.intersection(visible), "Missing answer")
        text = tokenizer.decode(visible)
        nf.require(text.strip(), "Empty answer")
    else:
        if case["answer"] is None:
            return None
        text = tokenizer.decode(tokens[:-1] if tokens[-1] == 2 else tokens)
    if case["answer"] is None:
        return None
    number = re.match(r"\s*([0-9]+)(?![\w]|[.,][0-9])", text)
    return bool(number and number.group(1) == case["answer"])


def audited_request(bank, generate):
    """Run one untimed eager request. Match gate outputs to real expert dispatch."""
    import torch

    from vllm_cdna2.models.mistral5_nano import ordered_panel, quality
    from vllm_cdna2.models.mistral5_nano.layout import layers

    nf.require(bank.tp == 1 and bank.ordered is not None, "Expected ordered TP1")
    project = ordered_panel.router_logits
    partial = bank.partial
    pending = []
    rows = {f"layers.{i}.": [] for i, _, moe in layers() if moe}

    def gate(x, weight):
        nf.require(not pending, "Missing dispatch")
        logits = project(x, weight)
        pending.append((weight, logits.detach().clone()))
        return logits

    def observe(x, ids, gains, prefix):
        nf.require(prefix in rows and len(pending) == 1, "Missing gate")
        weight, logits = pending.pop()
        nf.require(weight is bank[prefix + "gate.weight"], "Wrong gate layer")
        inputs = [v.detach().cpu().clone() for v in (logits, ids, gains)]
        mixed = partial(x, ids, gains, prefix)
        rows[prefix].append((*inputs, mixed.detach().cpu().clone()))
        return mixed

    with patch.object(ordered_panel, "router_logits", gate), patch.object(bank, "partial", observe):
        result = generate()
    nf.require(not pending and all(rows.values()), "Incomplete router capture")
    trace = {}
    for prefix, samples in rows.items():
        bias = bank[prefix + "router_biases"].detach().cpu()
        logits, ids, gains, mixed = (torch.cat(tensors) for tensors in zip(*samples))
        trace[int(prefix.split(".")[1])] = quality.dispatch(logits, bias, ids, gains, mixed)
        samples.clear()
    return result, trace


def check_dispatch(case, control, trial):
    """Report each trajectory separately. Free comparisons end at the first differing input."""
    from vllm_cdna2.models.mistral5_nano import quality

    first = quality.differences(control, trial, cap=free_cap(case))
    terminal = []
    for arm in (control, trial):
        extra = arm.get("terminal_eos", False)
        nf.require(
            type(extra) is bool
            and (
                not extra
                or (
                    arm["finish"] == "stop" and arm["tokens"][-1] == 2 and len(arm["tokens"]) < free_cap(case)
                )
            ),
            "Invalid terminal input",
        )
        terminal.append(extra)
    nf.require(first is not None or terminal[0] == terminal[1], "Different terminal lookahead")
    report = {}
    for name in ("teacher", "free"):
        traces = []
        prefix = len(case["prompt"])
        common = STEPS if name == "teacher" else first or len(control["tokens"])
        # Compare *all* rows for identical output, including the EOS input
        # when both workers scheduled it. Never credit an extra decision.
        count = prefix + common - 1 + int(name == "free" and first is None and terminal[0])
        for arm, extra in zip((control, trial), terminal, strict=True):
            expected = prefix + (STEPS if name == "teacher" else len(arm["tokens"]) + extra) - 1
            nf.require(
                set(arm["trace"]) == {"teacher", "free"} and arm["fixture"] == digest(case),
                "Missing or unrelated expert trace",
            )
            trace = arm["trace"][name]
            for fields in trace.values():
                nf.require(
                    set(fields) == {"ids", "gains", "mixed", "gap"}
                    and all(len(v) == expected for v in fields.values()),
                    f"Incomplete expert trace for {name}, expected {expected} inputs",
                )
            traces.append({i: {k: v[:count] for k, v in fields.items()} for i, fields in trace.items()})
        report[name] = quality.route_comparison(*traces, count)
    return report


def review_eager(cases, records, *, expected_inventory):
    """Join independently checked dispatch and paired statistics before any eager claim."""
    from vllm_cdna2.models.mistral5_nano import quality

    result = quality.review(cases, records, split="heldout", expected_inventory=expected_inventory)
    changes = {}
    for key, row in records.items():
        trace = row["dispatch"]
        nf.require(set(trace) == {"teacher", "free"}, "Incomplete dispatch")
        for history, fields in trace.items():
            nf.require(set(fields) == {"ids", "gains", "mixed"}, "Incomplete dispatch")
            for field, counts in fields.items():
                n = counts["rows"]
                nf.require(
                    type(n) is int and n >= 0 and (counts["first"] is None) == (n == 0),
                    "Invalid dispatch count",
                )
                if n:
                    changes.setdefault(f"{key[0]}-{key[1]}", {}).setdefault(history, {})[field] = counts
    result["dispatch_changes"] = changes
    # For exact positive controls gains and mixtures must also be identical.
    # An arithmetic experiment with changes requires separate localization.
    result["exact_dispatch_and_quality_pass"] = result["distribution_and_generation_pass"] and not changes
    return result


def check_prefill_control(case, row):
    """Check the v2 ordered one-row vs 16-row positive control before pooling."""
    from vllm_cdna2.models.mistral5_nano import quality

    quality.check_record(case, row)
    nf.require(
        case.get("protocol") == ANSWER_PROTOCOL
        and row["within"]
        and row["exact_logits"] is True
        and row["exact_free"] is True
        and not row["flips"]
        and row["free_max"] == 0
        and min(row["overlap"]) == 10
        and all(not any(row[k]) for k in ("kl", "winner_error", "delta_nll")),
        "Ordered prefill control changed",
    )
    count = row["free_count"]
    cap = free_cap(case)
    stopped = row["reference_stop"] == "stop"
    nf.require(
        type(count) is int
        and 0 < count <= cap
        and (stopped or count == cap)
        and type(row["terminal_eos"]) is bool
        and (not row["terminal_eos"] or (stopped and count < cap)),
        "Invalid terminal step",
    )
    # Locked TP1 control. Each GDP layer has seven dense products (five
    # wide), each sparse layer two index products (one wide), and each
    # MoE layer two wide routed projections. Exclude the MXFP4 banks.
    projections = 32 * 7 + 8 * 2 + 28 * 2
    wide = 32 * 5 + 8 + 28 * 2
    length = len(case["prompt"])
    full, tail = divmod(length, 512)
    # Both teacher and free requests process the entire prompt. Short
    # tails and post-prompt rows always use the one-row implementation.
    chunks = 2 * (full + int(tail > 16))
    serial_tail = tail if tail <= 16 else 0
    rows = 2 * (length - serial_tail) * wide
    serial = 2 * serial_tail + (STEPS - 1) + (count - 1) + int(row["terminal_eos"])
    calls = (chunks + serial) * projections
    shared = dict(w1=28 * chunks, w2=28 * chunks, stream=56 * chunks)
    ordinary, tiled = row["launches"]
    nf.require(
        chunks > 0
        and all(type(n) is int and n >= 0 for arm in (ordinary, tiled) for n in arm.values())
        and all(type(n) is int for n in row["order"])
        and row["order"] == ([16, 1] if case["id"][2] % 2 else [1, 16])
        and ordinary == {**shared, "single": calls, "ordinary-rows": rows}
        and tiled == {**shared, "single": calls - chunks * wide, "tile": chunks * wide, "tiled-rows": rows},
        "Wrong prefill control dispatch",
    )
    empty = {k: dict(rows=0, first=None) for k in ("ids", "gains", "mixed")}
    nf.require(
        digest(row["dispatch"]) == digest(dict(teacher=empty, free=empty)), "Nonidentical expert trajectories"
    )

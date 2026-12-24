"""One isolated qualification arm, started only by the bounded controller."""

import time
from contextlib import nullcontext
from importlib.metadata import version

from vllm_cdna2 import runtime
from vllm_cdna2.io import digest, read, save, sha
from vllm_cdna2.models.mistral5_nano import nano_full as nf
from vllm_cdna2.models.mistral5_nano import performance, rollback
from vllm_cdna2.models.mistral5_nano import qualification as q
from vllm_cdna2.models.mistral5_nano.nano_full import CASES, require
from vllm_cdna2.models.mistral5_nano.nano_study import check_triton
from vllm_cdna2.models.mistral5_nano.reference_4k import DECISIONS, prefix


def sampling(cap, *, scored=True, ignore_eos=False):
    from vllm import SamplingParams

    return SamplingParams(
        temperature=0.0,
        max_tokens=cap,
        logprobs=2 if scored else None,
        detokenize=False,
        stop_token_ids=[] if ignore_eos else [2],
        ignore_eos=ignore_eos,
    )


def text_check(llm, expected):
    from vllm import SamplingParams

    tokenizer = llm.get_tokenizer()
    template = q.check_tokenizer(tokenizer)
    english = CASES["english"]
    (response,) = llm.generate(
        [english[0]], SamplingParams(temperature=0.0, max_tokens=nf.CAP, stop_token_ids=[2]), use_tqdm=False
    )
    (completion,) = response.outputs
    require(
        response.finished
        and list(response.prompt_token_ids) == english[1]
        and list(completion.token_ids) == expected["english"]["tokens"]
        and completion.finish_reason == expected["english"]["finish"]
        and completion.text.strip(),
        "Text completion drift",
    )
    (chat,) = llm.chat(
        [{"role": "user", "content": "What is 2+2?"}],
        sampling_params=SamplingParams(temperature=0.0, max_tokens=32),
        use_tqdm=False,
    )
    (answer,) = chat.outputs
    require(
        chat.finished
        and digest(list(chat.prompt_token_ids)) == template
        and answer.finish_reason in ("length", "stop")
        and answer.text.strip(),
        "Invalid chat response",
    )
    return dict(
        template=template, tokens=list(answer.token_ids), finish=answer.finish_reason, text=answer.text
    )


def simultaneous(engine, prompts, expected, tag, *, limit_case=None):
    ids = {f"{tag}-{name}": name for name in prompts}
    for request, name in ids.items():
        engine.add_request(
            request,
            {"prompt_token_ids": prompts[name].copy()},
            sampling(len(expected[name]["tokens"]), ignore_eos=name == limit_case),
        )
    seen = {}
    overlap = False
    while engine.has_unfinished_requests():
        batch = engine.step()
        overlap |= len({r.request_id for r in batch if r.outputs[0].token_ids}) == len(prompts)
        for r in batch:
            name = ids[r.request_id]
            require(list(r.prompt_token_ids) == prompts[name] and name not in seen, "Mixed requests")
            (out,) = r.outputs
            tokens = list(out.token_ids)
            require(tokens == expected[name]["tokens"][: len(tokens)], "Cross-request drift")
            if r.finished:
                seen[name] = dict(
                    tokens=tokens,
                    finish=out.finish_reason,
                    scores=[float(out.logprobs[i][t].logprob) for i, t in enumerate(tokens)],
                )
                q.check_pair(seen[name], expected[name])
    require(overlap and set(seen) == set(prompts), "No overlapping independent completions")
    return seen


def concurrent(engine, expected, tag):
    seen = simultaneous(engine, {n: CASES[n][1] for n in q.TIMED}, expected, tag)
    engine.add_request(tag + "-abort", {"prompt_token_ids": CASES["code"][1].copy()}, sampling(64))
    while engine.has_unfinished_requests():
        if any(r.outputs[0].token_ids and not r.finished for r in engine.step()):
            engine.abort_request([tag + "-abort"])
            break
    else:
        raise ValueError("Missing live cancellation")
    require(not engine.has_unfinished_requests(), "Abort left pending requests")
    recovery = nf.generate(engine, CASES["json"][1], tag + "-recovery", sampling(nf.CAP))
    q.check_pair(recovery, expected["json"])
    return dict(overlap=True, completed=sorted(seen), recovered=True)


def trial(engine, name, tag, ref, *, suffix=False):
    import torch

    prompt = CASES[name][1]
    if suffix:
        prompt = prompt + ref["tokens"][: -nf.CAP]
        ref = dict(tokens=ref["tokens"][-nf.CAP :], finish=ref["finish"])
    params = sampling(len(ref["tokens"]), scored=False)
    torch.cuda.synchronize()
    start = time.perf_counter()
    engine.add_request(tag, {"prompt_token_ids": prompt.copy()}, params)
    times = []
    finish = None
    tokens = []
    while engine.has_unfinished_requests():
        for row in engine.step():
            (out,) = row.outputs
            current = list(out.token_ids)
            require(
                row.request_id == tag
                and list(row.prompt_token_ids) == prompt
                and current[: len(tokens)] == tokens
                and finish is None,
                "Unmatched timed request",
            )
            now = time.perf_counter() - start
            times.extend([now] * (len(current) - len(tokens)))
            tokens = current
            if row.finished:
                finish = out.finish_reason
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    require(
        tokens == ref["tokens"] and finish == ref["finish"] and len(times) > 1 and times[-1] > times[0],
        "Timed output drift",
    )
    return dict(
        digest=digest(tokens),
        length=len(tokens),
        finish=finish,
        ttft=times[0],
        prompt_tps=len(prompt) / times[0],
        last_token_seconds=times[-1],
        elapsed=elapsed,
        decode_tps=(len(tokens) - 1) / (times[-1] - times[0]),
    )


def check_environment(torch):
    try:
        require(
            version("vllm") == runtime.rocm_build()
            and torch.__version__ == "2.13.0+rocm10.1.0"
            and torch.version.hip
            and torch.cuda.device_count() == 1
            and torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx90a",
            "Wrong device or runtime",
        )
        return check_triton()
    except (ValueError, ImportError) as exc:
        raise RuntimeError("Invalid qualification environment") from exc


def solo_4k(engine, target, out, report, measure, reset):
    arm, mode = report["arm"], report["mode"]
    captures = report["capture_seconds"]
    report["boundary_perf"] = {}
    base = performance.control(mode) + "-1"
    control = None if arm == base else read(out.parent / base / "boundary.json")
    for phase in ("first", "warm"):
        reset()
        count = len(captures)
        before = performance.counters(target)
        if mode in performance.KERNELS:
            kernels = performance.kernel_counts(target)
        with measure():
            row = nf_generate_boundary(engine, arm + "-" + phase)
        save(out / f"boundary-{phase}.json", row)
        if control is None:
            control = row
        q.check_pair(row, control)
        sample = dict(
            dispatch=[before, performance.counters(target)],
            captures=captures[count:],
            digest=digest(row["tokens"]),
            max_error=max(abs(x - y) for x, y in zip(row["scores"], control["scores"], strict=True)),
            ttft=row["ttft"],
            prompt_tps=4088 / row["ttft"],
            elapsed=row["elapsed"],
            decode_tps=row["decode_tps"],
        )
        if mode in performance.KERNELS:
            sample["kernels"] = [kernels, performance.kernel_counts(target)]
        report["boundary_perf"][phase] = sample
        save(out / "boundary-perf.json", report["boundary_perf"])
        performance.check_boundary(mode, phase, sample)
        if phase == "first":
            first = row
    return first


def run(model, kit, root, arm, identity, *, mode=None, level=None, manifest=None):
    import torch
    from vllm import LLM
    from vllm.plugins import load_general_plugins

    from vllm_cdna2.models.mistral5_nano.integration import CDNA2NanoForCausalLM

    out = root / arm
    screen = level == "screen"
    initial = arm.endswith("-1") if mode else arm == "target-1"
    control_dir = root / (f"{mode}-1" if mode else "target-1")
    depth = int(arm.startswith("mtp"))
    baseline, expected = q.worker_inputs(kit, model, identity)
    environment = check_environment(torch)
    load_general_plugins()
    settings = q.settings(model, depth)
    report = dict(
        arm=arm,
        device=torch.cuda.get_device_name(0),
        settings=settings,
        **environment,
        passes=[],
        clears=[],
        trials={},
    )

    captures = []
    if mode:
        report.update(
            mode=mode,
            flags=performance.flags(mode),
            full=not screen,
            manifest=manifest,
            capture_seconds=captures,
            dispatch={},
            kernels={},
        )

    def measure():
        return (
            performance.capture_times(torch, captures)
            if mode and performance.VARIANTS[mode][0]
            else nullcontext()
        )

    started = time.monotonic()
    report["stage_seconds"] = {}

    def stage(name):
        nonlocal started
        now = time.monotonic()
        if "stage" in report:
            report["stage_seconds"][report["stage"]] = now - started
        started = now
        print(arm, name, flush=True)
        report["stage"] = name
        report["peak_bytes"] = torch.cuda.max_memory_allocated()
        report["free_bytes"], report["total_bytes"] = torch.cuda.mem_get_info()
        save(out / "progress.json", report)

    report["identity"] = digest(identity)
    report["traces"] = {}
    stage("load")
    with measure():
        llm = LLM(**settings)
    engine = llm.llm_engine
    (target,) = llm.apply_model(lambda m: m)
    require(
        isinstance(target, CDNA2NanoForCausalLM)
        and target.model.ordered is not None
        and target.model.serial_projections
        and target.tp == 1,
        "Missing ordered target",
    )
    ctx = engine.vllm_config.compilation_config.static_forward_context
    drafts = [layer for layer in ctx.values() if getattr(layer, "is_draft_layer", False)]
    require(len(drafts) == depth, "Missing or unexpected MTP cache")

    def reset():
        count = nf.clear_state(engine, target, draft=drafts[0] if depth else None)
        require(count == 72 + depth, "Wrong cache count")
        report["clears"].append(count)

    def cases(tag, cap, trace=False):
        rows = {}
        for name, (_, prompt) in CASES.items():
            records = []
            if trace:
                observe = nf.layer_observer(records, decisions=cap)
                target.model.observer = (
                    rollback.observer(records, observe, decisions=cap) if depth else observe
                )
            try:
                row = nf.generate(engine, prompt, tag + "-" + name, sampling(cap), cap=cap)
            finally:
                if trace:
                    target.model.observer = None
                    trace_path = out / f"states-{name}.json"
                    save(trace_path, records)
                    report["traces"][name] = sha(trace_path)
            save(out / f"{tag}-{name}.json", row)
            checks = [
                (prefix(row), baseline[name]),
                (row, expected[name] if cap == DECISIONS else baseline[name]),
            ]
            for actual, ref in checks:
                diff = q.first_difference(actual, ref)
                if diff:
                    save(out / "failure.json", dict(case=name, stage=tag, **diff))
                    if not depth and not trace and target.decode_graph is None:
                        # Replay exactly the same shape on the still-loaded engine.
                        # Diagnostics never convert a failed untraced pass to a pass.
                        reset()
                        target.model.observer = nf.layer_observer(records, decisions=cap)
                        try:
                            traced = nf.generate(engine, prompt, "diagnose-" + name, sampling(cap), cap=cap)
                            save(out / "diagnostic.json", traced)
                        finally:
                            target.model.observer = None
                            save(out / "failure-states.json", records)
                    raise nf.NumericalMismatch(f"{tag} {name}: {diff}")
                q.check_pair(actual, ref)
            rows[name] = row
        return rows

    stage("short")
    reset()
    with measure():
        short = cases("original", nf.CAP)
    nf.compare(short, baseline)
    if arm in ("target-1", "mtp-1", "mtp-2"):
        stage("trace")
        reset()
        traced = cases("trace", DECISIONS, trace=True)
        if depth:
            controls = rollback.controls(root / "target-1", report["identity"])
            windows = {
                name: rollback.verify(
                    controls[name],
                    read(out / f"states-{name}.json"),
                    len(prompt),
                    len(traced[name]["tokens"]),
                    depth,
                )
                for name, (_, prompt) in CASES.items()
            }
            save(out / "windows.json", windows)
            report["rollback"] = q.rollback_gate(windows, after=nf.CAP)
    if mode:
        before = performance.counters(target)
    if mode in performance.KERNELS:
        kernel_start = performance.kernel_counts(target)
    for rep in range(1 if screen else 2):
        stage(f"extended-{rep}")
        reset()
        with measure():
            rows = cases(f"long-{rep}", DECISIONS)
        gaps = nf.compare(rows, expected, cap=DECISIONS)
        signature = digest({n: [r["tokens"], r["scores"], r["finish"]] for n, r in rows.items()})
        if rep:
            require(signature == report["passes"][0]["digest"], "Non-repeatable clean passes")
        report["passes"].append(dict(errors=gaps, digest=signature))
    stage("prefill")
    # Replay the final eight decisions from a longer prefill to exercise the
    # multirow kernels against the independent autoregressive history.
    reset()
    for name in q.TIMED:
        ref = expected[name]
        split = len(ref["tokens"]) - nf.CAP
        prompt = CASES[name][1] + ref["tokens"][:split]
        require(split > 0 and len(prompt) > 16, "Extended prefill fixture too short")
        with measure():
            suffix = nf.generate(engine, prompt, arm + "-prefill-" + name, sampling(nf.CAP))
        save(out / f"prefill-{name}.json", suffix)
        q.check_pair(
            suffix, dict(tokens=ref["tokens"][split:], scores=ref["scores"][split:], finish=ref["finish"])
        )
    if mode:
        report["dispatch"]["parity"] = [before, performance.counters(target)]
        performance.dispatch(mode, *report["dispatch"]["parity"])
        if mode in performance.KERNELS:
            report["kernels"]["parity"] = [kernel_start, performance.kernel_counts(target)]
            performance.check_kernels(mode, report["kernels"]["parity"])
    if not screen:
        stage("isolation")
        reset()
        report["isolation"] = concurrent(engine, baseline, arm)
        stage("text")
        reset()
        report["chat"] = text_check(llm, baseline)
        if not initial:
            require(report["chat"] == read(control_dir / "result.json")["chat"], "Chat drift across launches")
        if not depth:
            stage("4096")
            begin = time.monotonic()
            if mode:
                long = solo_4k(engine, target, out, report, measure, reset)
            elif initial:
                reset()
                long = nf_generate_boundary(engine, arm)
            if not initial:
                reset()
                if mode:
                    mixed_before = performance.counters(target)
                control = read(control_dir / "boundary.json")
                # Schedule the short prompt first, so the 4088-token prefill shares
                # the initial chunk and reaches decode while the short request is live.
                with measure():
                    pair = simultaneous(
                        engine,
                        {"english": CASES["english"][1], "boundary": q.boundaries()},
                        {"english": expected["english"], "boundary": control},
                        arm + "-mixed",
                        limit_case="boundary",
                    )
                save(out / "mixed.json", pair)
                if mode:
                    q.check_pair(
                        pair["boundary"], read(root / (performance.control(mode) + "-1") / "boundary.json")
                    )
                    report["mixed"] = digest(pair["boundary"]["tokens"])
                    report["dispatch"]["mixed"] = [mixed_before, performance.counters(target)]
                    performance.dispatch(mode, *report["dispatch"]["mixed"])
                else:
                    long = pair["boundary"]
            save(out / "boundary.json", long)
            report["boundary"] = digest(long["tokens"])
            report["boundary_seconds"] = time.monotonic() - begin
    if mode and performance.VARIANTS[mode][0]:
        require(captures, "Missing graph capture")
        if not screen:
            # The 4K boundary can evict the single resident short graph.
            # Restore it outside the timer and verify the warmup output.
            stage("rewarm")
            reset()
            with measure():
                warm = nf.generate(engine, CASES["english"][1], arm + "-rewarm", sampling(nf.CAP))
            q.check_pair(warm, baseline["english"])
    stage("timing")
    if mode:
        before = performance.counters(target)
    if mode in performance.KERNELS:
        kernel_start = performance.kernel_counts(target)
    for case in performance.CASES if mode else q.TIMED:
        name = case.removeprefix("suffix-")
        report["trials"][case] = []
        for j in range(q.REPEATS):
            reset()
            count = len(captures)
            if mode:
                start_counts = performance.counters(target)
            if mode in performance.KERNELS:
                trial_start = performance.kernel_counts(target)
            with measure():
                result = trial(engine, name, f"{arm}-{case}-{j}", expected[name], suffix=case != name)
            require(len(captures) == count, "Graph capture during warm timing")
            if mode:
                result["dispatch"] = [start_counts, performance.counters(target)]
                performance.trial_dispatch(mode, case, result["length"], *result["dispatch"])
            if mode in performance.KERNELS:
                result["kernels"] = [trial_start, performance.kernel_counts(target)]
                performance.check_kernels(mode, result["kernels"])
            report["trials"][case].append(result)
            save(out / "trials.json", report["trials"])
    if mode:
        report["dispatch"]["timing"] = [before, performance.counters(target)]
        performance.dispatch(mode, *report["dispatch"]["timing"])
    if mode in performance.KERNELS:
        report["kernels"]["timing"] = [kernel_start, performance.kernel_counts(target)]
        performance.check_kernels(mode, report["kernels"]["timing"])
    if mode in performance.KERNELS and not screen:
        from vllm_cdna2.models.mistral5_nano import prefill_profile

        stage("profile")
        reset()
        with measure():
            profiled, spans = prefill_profile.measure(
                torch, target.model.ordered, lambda: nf_generate_boundary(engine, arm + "-profile")
            )
        q.check_pair(profiled, read(out / "boundary.json"))
        save(out / "profile.json", spans)
        report["prefill_ms"] = spans["inclusive_ms"]
    stage("complete")
    save(out / "result.json", report)


def nf_generate_boundary(engine, arm):
    prompt = q.boundaries()
    require(len(prompt) == 4088, "Expected 4088 input tokens")
    result = nf.generate(engine, prompt, arm + "-boundary", sampling(8, ignore_eos=True))
    require(result["finish"] == "length" and len(result["tokens"]) == 8, "Incomplete 4K request")
    q.check_pair(result, result)
    return result

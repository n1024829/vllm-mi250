"""Untimed, opt-in ordinary Mini pair. All continuations and alternatives stay private."""
import inspect
import time
from pathlib import Path

from cdna2 import serve
from cdna2.io import digest, read, save
from cdna2.mini_kv_dspark import layout
from cdna2.runtime import verified_site
from scripts.dspark_pair import require
from scripts.mini_study import LIMITS, RESERVE
from scripts.mini_study_driver import check_scores
from scripts.prefill_stage import wheel_payload, write_wheel


def binding_rows(layers):
    # Copied into a separate diagnostic site, executed after KV allocation.
    rows = []
    for layer in layers:
        kind = "local" if layer.attn.is_local else "full"
        for group, owners in ((kind, (layer.attn, *layer.attn.pass_caches)), ("conv", layer.conv_states)):
            for owner in owners:
                x = owner.kv_cache
                rows.append(dict(kind=group, shape=list(x.shape), dtype=str(x.dtype).removeprefix("torch."),
                                 strides=list(x.stride()), offset=x.storage_offset()))
    return rows


def check_bindings(rows, arm):
    from collections import Counter
    expected = layout(arm)
    require(Counter(r["kind"] for r in rows) == dict(full=8, local=40, conv=48), "Missing bound caches")
    for r in rows:
        dtype, shape = expected[r["kind"]]
        strides = r["strides"]
        require(r["dtype"] == dtype and tuple(r["shape"][1:]) == shape
                and all(type(v) is int and v > 0 for v in [*r["shape"], *strides])
                and type(r["offset"]) is int and r["offset"] >= 0
                and len(strides) == 4 and strides[-1] == 1
                and (dtype != "int8" or all(v % 4 == 0 for v in [*strides[:-1], r["offset"]])),
                "Wrong bound KV layout")
        # Allow padded and transposed pages, but require each advancing
        # dimension to clear all cells spanned by the faster dimensions.
        span = 1
        for stride, size in sorted(zip(strides, r["shape"], strict=True)):
            if size > 1:
                require(stride >= span, "Overlapping bound KV layout")
                span += stride * (size - 1)


def instrument(settings, dest):
    """Derive an isolated wheel. Do not modify or time either of the ordinary sites."""
    site = Path(settings["site"])
    require(settings["sampler"] == "ordinary" and verified_site(site) == settings["site_sha256"],
            "Changed ordinary site")
    path = "cdna2/mini.py"
    src = (site/path).read_text(encoding="utf8")
    anchor = '            from .runtime import site_hash'
    require(src.count(anchor) == 1, "Unexpected worker source")
    src = src.replace(anchor, '''            receipt = Path(directory) / "bindings.json"
            def observe(module, args):
                if not receipt.exists() and (receipt.parent / "inspect-bindings").is_file():
                    save(receipt, binding_rows(self.model.layers))
            self.model.layers[0].attn.register_forward_pre_hook(observe)
''' + anchor)
    src += "\n\n"+inspect.getsource(binding_rows)
    compile(src, path, "exec")
    files = wheel_payload(site.parent, {path:src.encode()})
    write_wheel(site.parent, dest, files, diagnostic_only=True)
    require(all((dest/"site"/name).read_bytes() == value for name, value in files.items()), "Probe site drift")
    return dict(settings, site=str(dest/"site"), site_sha256=verified_site(dest/"site"))


def collect(driver, known=None):
    """Called only after worker, runtime, actual bound caches and greedy replay checks."""
    scores, continuations = {}, {}
    for key, item in driver.inputs["fixed"].items():
        ids, n = item["ids"], item["start"]
        (values, top), = serve.teacher([ids], details=True)
        require(len(top) == len(values) == len(ids)-1, "Missing teacher alternatives")
        scores[key] = dict(start=n, prompt=digest(ids), scores=values, top=[v[0][0] for v in top],
                           alternatives=top, margins=[v[0][1]-v[1][1] for v in top])
        if known is not None and key == "conflict/first":
            row = known
        else:
            row, = serve.greedy_batch([ids[:n]], max_tokens=16)
        require(len(row["token_ids"]) == 16 and row["prompt_token_ids"] == ids[:n], "Bad continuation")
        continuations[key] = row
        save(driver.directory/"private.json", dict(scores=scores, generations=continuations))
    check_scores(scores, scores)
    return scores, continuations


def evaluate(inputs, pair):
    summary = dict(diagnostic_only=True, timing_eligible=False, arms={}, first_divergence={})
    ref, first = pair["bf16"]
    for arm in ("bf16", "int8"):
        scores, outputs = pair[arm]
        require(scores.keys() == outputs.keys() == inputs["fixed"].keys(), "Incomplete paired sweep")
        checks = [[p == t for p, t in zip(scores[key]["top"][item["start"]-1:],
                  item["ids"][item["start"]:], strict=True)] for key, item in inputs["fixed"].items()]
        correct = sum(sum(r) for r in checks)
        spans = sum(all(r) for r in checks)
        known = inputs["fixed"]["conflict/first"]
        hit = outputs["conflict/first"]["token_ids"][0] == known["ids"][known["start"]]
        gaps = [abs(p-q) for key, row in scores.items()
                for i, (p, q) in enumerate(zip(row["scores"], ref[key]["scores"], strict=True), 1)
                if i >= row["start"]]
        winners = sum(p != q for key, row in scores.items()
                      for i, (p, q) in enumerate(zip(row["top"], ref[key]["top"], strict=True), 1)
                      if i >= row["start"])
        passed = hit and spans >= 10 and correct >= 34 and winners == 0 and max(gaps) < .10
        summary["arms"][arm] = dict(known_answer=hit, spans=spans, correct=correct, changed=winners,
                                    max_answer_gap=max(gaps), over=sum(g >= .1 for g in gaps),
                                    passes_checks=passed and (arm == "bf16" or summary["arms"]["bf16"]["passes_checks"]))
    for key, row in first.items():
        other = pair["int8"][1][key]
        summary["first_divergence"][key] = next((i for i, (a,b) in enumerate(zip(
            row["token_ids"], other["token_ids"], strict=True)) if a != b), None)
    return summary


def diagnose(driver, out, end, clock=time.time):
    require(all(a+"/ordinary" in driver.plans["short"] for a in ("bf16", "int8")), "Dual release required")
    out.mkdir(parents=True)
    pair = {}
    save(out/"diagnostic.json", dict(diagnostic_only=True, timing_eligible=False, complete=False))
    for arm in ("bf16", "int8"):
        deadline = clock()+LIMITS["safety"]
        if deadline > end-RESERVE:
            raise TimeoutError("Insufficient diagnostic reserve")
        name = arm+"/ordinary"
        with driver.limit(deadline):
            driver.config, driver.long, driver.directory = name, False, out/arm
            driver.directory.mkdir()
            driver.settings = instrument(driver.plans["short"][name], out/(arm+"-probe"))
            try:
                driver.open()
                known = driver.admit(diagnostic=True)
                pair[arm] = collect(driver, known)
                if clock() >= deadline:
                    raise TimeoutError("Diagnostic expired")
            finally:
                driver.close()
    result = dict(evaluate(driver.inputs, pair), complete=True)
    save(out/"diagnostic.json", result)
    return result


def headroom_settings(settings, dest):
    """Derive a short-only BF16 site with 16 spare scheduler positions."""
    site = Path(settings["site"])
    require(settings["length"] == 4096 and settings["target"] == "bf16" and settings["sampler"] == "greedy"
            and verified_site(site) == settings["site_sha256"], "Wrong boundary control")
    argv = settings["argv"].copy()
    require(argv.count("--max-model-len") == 1, "Missing or duplicate context length")
    index = argv.index("--max-model-len") + 1
    require(argv[index:index+1] == ["4096"], "Expected a 4096-token control")
    argv[index] = "4112"
    path = "cdna2/mini_kv_dspark.py"
    source = (site/path).read_text(encoding="utf8")
    anchor = "length not in (4096, LONG)"
    require(source.count(anchor) == 1, "Unexpected context guard")
    source = source.replace(anchor, "length != 4112")
    compile(source, path, "exec")
    files = wheel_payload(site.parent, {path: source.encode()})
    write_wheel(site.parent, dest, files, diagnostic_only=True)
    require(all((dest/"site"/name).read_bytes() == value for name, value in files.items()), "Probe site drift")
    return dict(settings, length=4112, argv=argv, site=str(dest/"site"), site_sha256=verified_site(dest/"site"))


def boundary(driver, out, end, clock=time.time, *, headroom=False):
    """Short fixed-output diagnostic. Never submit these batches to Study."""
    from scripts import mini_dspark_bench as bench
    from scripts.mini_study_driver import replay_counts
    from scripts.mini_trace import inspect_phase
    deadline = clock()+LIMITS["screen"]
    if deadline > end-RESERVE:
        raise TimeoutError("Insufficient boundary reserve")
    out.mkdir(parents=True)
    window = 4112 if headroom else 4096
    status = dict(diagnostic_only=True, timing_eligible=False, complete=False, cases=[], window=window)
    path = out/"diagnostic.json"
    save(path, status)
    with driver.limit(deadline):
        original = driver.plans
        try:
            if headroom:
                settings = headroom_settings(original["short"]["bf16/greedy"], out/"derived")
                driver.plans = {"short": {"bf16/greedy": settings}}
            driver.start("bf16/greedy", False, out/"server")
            # Eight spare positions still clip a full asynchronous lookahead.
            # Compare against 16 spare positions, then keep the exact fit.
            for size in (3824, 3840):
                mark = driver.offset()
                item = dict(input_ids=driver.inputs["history"][:size], max_tokens=256)
                phase = f"measured-{driver.index}"
                try:
                    batch = bench.measure(driver.directory, driver.index, [item], 121700, boundary=True)
                    log = driver.graph_log(mark)
                    replay_counts(log, [batch])
                except ValueError:
                    try:
                        status["boundary"] = inspect_phase(driver.directory, phase, window)
                    except (ValueError, KeyError, OSError, TypeError, IndexError):
                        pass
                    save(path, status)
                    # Preserve the isolated target histogram even when the
                    # validator stops before the normal replay count check.
                    # Aggregate counts cannot prove any particular call.
                    from cdna2.io import atomic
                    atomic(driver.directory/(phase+"-target.private.log"), driver.graph_log(mark))
                    raise
                driver.index += 1
                status["cases"].append(dict(size=size, phase=phase))
                save(path, status)
            if clock() >= deadline:
                raise TimeoutError("Boundary expired")
        finally:
            driver.plans = original
            driver.close()
    status["complete"] = True
    save(path, status)
    return status

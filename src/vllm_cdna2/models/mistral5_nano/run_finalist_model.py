"""Model-level M2.26 C1 comparison on one MI210 and offline review.

CPU admission, report/source pinning and evidence review are offline. Device
work runs in fresh spawned processes with one ordered, eager target request,
graph replay off, speculation off and the launch geometry fixed per arm.
"""

import argparse
import hashlib
import json
import math
import multiprocessing
import os
import re
import statistics
import struct
import time
from pathlib import Path

from vllm_cdna2.io import digest, read, save, sha
from vllm_cdna2.models.mistral5_nano import finalist_model as fm
from vllm_cdna2.models.mistral5_nano import finalists, performance, run_4k
from vllm_cdna2.models.mistral5_nano import nano_full as nf
from vllm_cdna2.models.mistral5_nano import qualification as q
from vllm_cdna2.models.mistral5_nano import qualification_worker as worker
from vllm_cdna2.models.mistral5_nano.nano_full import require

# Canonical digest of the verified offline screen regenerated on main 632a74c.
# Private report runs/pr80/screen-pr83-632a74c.json; original M2.20/M2.23
# reports remain untouched.
MODEL_SCREEN = "a7c4ff723f03e2c86200e1482a849336931be2e8ee544bd67b0b8898bd1625c0"
MODEL_SCREEN_SOURCES = {
    "models/mistral5_nano/kernel_search.py",
    "models/mistral5_nano/ordered_mx.py",
    "models/mistral5_nano/ordered_attention.py",
    "models/mistral5_nano/candidate.py",
}
CASES = tuple(nf.CASES)
TIMED = q.TIMED
DECISIONS = q.DECISIONS
SHORT_CAP = nf.CAP
TRIALS = q.REPEATS
ATOL = nf.ATOL
PARITY_ARMS = ("parity-off", "parity-c1")
TIMING_ARMS = ("off-1", "c1-1", "c1-2", "off-2")
ARMS = PARITY_ARMS + TIMING_ARMS
ORDERS = (("off-1", "c1-1"), ("c1-2", "off-2"))
SELECTED = {"parity-c1", "c1-1", "c1-2"}
CLEARS = {"parity": 16, "timing": 8}
PARITY_STEPS = 5 * (SHORT_CAP - 1) + 2 * 5 * (DECISIONS - 1) + (SHORT_CAP - 1)
KERNELS = fm.KERNELS
EXPECTED_CALLS = {"gdp": 32, "score": 8, "mix": 8, "w1": 28, "w2": 28}
HEX = re.compile(r"[0-9a-f]{64}")
ARM_TIMEOUT = 2400
METRICS = ("decode_tps", "ttft", "p95_s", "elapsed", "batch_tps")


def selected_arm(arm):
    require(arm in ARMS, f"Unknown arm: {arm}")
    return arm in SELECTED


def arm_flags(selected):
    flags = {
        "VLLM_CDNA2_NANO_4K": "1",
        "VLLM_CDNA2_NANO_GRAPH_4K": "0",
        "VLLM_CDNA2_NANO_PREFILL_4K": "0",
        "VLLM_CDNA2_NANO_FINALIST": "c1" if selected else "off",
        "VLLM_CDNA2_NANO_PETIT_W1": "0",
        "VLLM_CDNA2_NANO_PETIT_W2": "0",
        "VLLM_CDNA2_NANO_EXPERT_TILE": "16",
        "VLLM_CDNA2_NANO_EXPERT_REUSE": "0",
    }
    for name in (*fm.FUSION_FLAGS, *fm.ARITHMETIC_FLAGS, *fm.EXPERIMENT_FLAGS, *fm.C4_FLAGS):
        flags[name] = "0"
    return flags


def arm_environment(source, selected):
    require(type(selected) is bool, "Expected boolean arm selection")
    env = {key: value for key, value in source.items() if not key.startswith("VLLM_CDNA2_")}
    env.update({key: value for key, value in run_4k.ENV.items() if key != "ROCR_VISIBLE_DEVICES"})
    env["ROCR_VISIBLE_DEVICES"] = source.get(
        "ROCR_VISIBLE_DEVICES", run_4k.ENV.get("ROCR_VISIBLE_DEVICES", "0")
    )
    env.update(arm_flags(selected))
    return env


def hex_digest(value):
    return isinstance(value, str) and HEX.fullmatch(value) is not None


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def compare_case(name, row, ref, *, cap=DECISIONS):
    """Compare one complete result against its extended reference case."""
    require(name in CASES and isinstance(row, dict) and isinstance(ref, dict), f"Missing case: {name}")
    ids = ref["tokens"]
    require(
        ids
        and len(ids) <= cap
        and all(type(i) is int and 0 <= i < 262144 for i in ids)
        and 2 not in ids[:-1]
        and (ids[-1] == 2 or len(ids) == cap)
        and row["tokens"] == ids
        and row["finish"] == ref["finish"] == ("stop" if ids[-1] == 2 else "length"),
        "Greedy mismatch: " + name,
    )
    require(len(row["scores"]) == len(ref["scores"]) == len(ids), "Missing log probabilities")
    gaps = [abs(x - y) for x, y in zip(row["scores"], ref["scores"], strict=True)]
    require(all(math.isfinite(x) and x <= ATOL for x in gaps), "Score mismatch: " + name)
    return max(gaps)


def model_schedule(report):
    require(isinstance(report, dict), "Missing model screen report")
    require(
        report.get("model") == "mistral5_nano"
        and report.get("target") == "gfx90a"
        and report.get("device_execution") is False
        and report.get("evidence") == "compile_and_interpret"
        and report.get("widths") == [512, 2048],
        "Expected a verified offline Nano model screen",
    )
    require(digest(report) == MODEL_SCREEN, "Expected the verified M2.26 model screen")
    sources = report.get("sources")
    require(
        isinstance(sources, dict) and MODEL_SCREEN_SOURCES <= set(sources), "Incomplete model screen sources"
    )
    root = Path(__file__).resolve().parents[2].resolve()
    for source, expected in sources.items():
        require(
            isinstance(source, str) and isinstance(expected, str) and hex_digest(expected),
            f"Invalid source receipt: {source}",
        )
        path = (root / source).resolve()
        require(path.is_relative_to(root) and path.is_file(), f"Invalid screened source: {source}")
        require(sha(path) == expected, f"Screened source changed: {source}")
    return finalists.design(report)


def admission(name, report):
    if name in fm.C4_PLANS:
        raise ValueError(
            f"Nano {name} finalist requires #69 four-request support; C4 admission is not enabled"
        )
    require(name in fm.PLANS, f"Unknown Nano finalist plan: {name}")
    design = model_schedule(report)
    rows, key = fm.PLANS[name]
    plan = fm.Plan(name, rows, key)
    require(key in design["plans"] and key in design["order"]["c1"], "C1 plan absent from model screen")
    screened = design["plans"][key]["settings"]
    for op in finalists.OPS:
        require(screened[op] == vars(plan.choice(op)), "Unscreened launch arguments")
    return plan


def validate_receipt(receipt, label="receipt"):
    require(isinstance(receipt, dict), f"Missing {label}")
    require(
        receipt.get("plan") == "c1"
        and receipt.get("rows") == 1
        and receipt.get("key") == fm.WIDE
        and receipt.get("expected") == EXPECTED_CALLS,
        f"Wrong finalist receipt identity: {label}",
    )
    require(type(receipt.get("steps")) is int and receipt["steps"] >= 0, f"Invalid steps: {label}")
    calls = receipt.get("calls")
    require(isinstance(calls, dict) and set(calls) == set(KERNELS), f"Missing calls: {label}")
    require(
        all(type(value) is int and value >= 0 for value in calls.values()),
        f"Invalid calls: {label}",
    )
    require(receipt.get("active") is False, f"Finalist dispatch left active: {label}")
    require(receipt.get("failed") is False, f"Finalist dispatch failed: {label}")
    return receipt


def check_request_dispatch(selected, before, after, length, label):
    require(type(length) is int and length >= 2, f"Invalid request length: {label}")
    if not selected:
        require(before is None and after is None, f"Off arm has finalist dispatch: {label}")
        return {"steps": 0, "label": label}
    before = validate_receipt(before, f"{label}/before")
    after = validate_receipt(after, f"{label}/after")
    delta = after["steps"] - before["steps"]
    require(delta == length - 1, f"Wrong finalist step delta {delta} for length {length}: {label}")
    require(after["calls"] == EXPECTED_CALLS, f"Wrong finalist calls after request: {label}")
    expected_before = dict.fromkeys(KERNELS, 0) if before["steps"] == 0 else EXPECTED_CALLS
    require(before["calls"] == expected_before, f"Wrong finalist calls before request: {label}")
    return {"steps": delta, "label": label}


class Evidence:
    """Non-observer route/attention/recurrent evidence for parity arms only."""

    def __init__(self, engine, target):
        import torch

        from vllm_cdna2.models.mistral5_nano import model as model_module

        self.torch = torch
        self.engine = engine
        self.target = target
        self.model_module = model_module
        self.route_hash = hashlib.sha256()
        self.attention_hash = hashlib.sha256()
        self.steps = 0
        self.used = {}
        self._routes = []
        self._attention = []
        self._prefill = False
        self._decode = False
        self.original_project = target.model.ordered.project
        self.original_attend = target.model.ordered.attend
        self.original_gdp = model_module.gdp
        target.model.ordered.project = self.project
        target.model.ordered.attend = self.attend
        model_module.gdp = self.gdp

    def restore(self):
        self.target.model.ordered.project = self.original_project
        self.target.model.ordered.attend = self.original_attend
        self.model_module.gdp = self.original_gdp

    def begin_request(self):
        self.used.clear()
        self._routes.clear()
        self._attention.clear()
        self._prefill = False
        self._decode = False

    def project(self, x, w, s, ids, out, mode, *, repeat=1, routing=None):
        if mode == "packed" and repeat == 10 and getattr(ids, "shape", None) == (1, 10):
            self._routes.append(ids[0].detach().clone())
        return self.original_project(x, w, s, ids, out, mode, repeat=repeat, routing=routing)

    def attend(self, pages, batch, q, kv, iq, key, weights):
        original_select = pages.select
        captured = {}

        def select(m, queries, coeff):
            ids = original_select(m, queries, coeff)
            captured["ids"] = ids.detach().clone()
            return ids

        pages.select = select
        try:
            result = self.original_attend(pages, batch, q, kv, iq, key, weights)
        finally:
            pages.select = original_select
        prefilling = getattr(batch, "is_prefilling", None)
        is_prefill = prefilling is not None and bool(prefilling.any().item())
        if prefilling is not None:
            if is_prefill:
                self._prefill = True
            else:
                self._decode = True
        if "ids" in captured and not is_prefill:
            self._attention.append(captured["ids"])
        return result

    def gdp(self, w, p, x, pool, meta):
        result = self.original_gdp(w, p, x, pool, meta)
        prefills = getattr(meta, "num_prefills", None)
        decodes = getattr(meta, "num_decodes", None)
        if prefills is not None and prefills != 0:
            self._prefill = True
        elif decodes is not None and decodes != 1:
            self._prefill = True
        elif prefills == 0 and decodes == 1:
            self._decode = True
        state = getattr(meta, "non_spec_state_indices_tensor", None)
        if isinstance(state, self.torch.Tensor) and state.numel() == 1:
            slot = int(state.item())
            if slot > 0:
                self.used.setdefault(p, set()).add(slot)
        return result

    def step(self, fn):
        self._routes.clear()
        self._attention.clear()
        self._prefill = False
        self._decode = False
        result = fn()
        # Eager async-scheduled prefill can split rows through serial packed
        # projections while attention skips prefilling capture. Observed
        # prefill metadata excludes the entire step from decode evidence.
        if self._prefill:
            return result
        if not self._routes and not self._attention:
            # Async queue-fill steps can execute no model code; an observed
            # decode step with no captured evidence is still incomplete.
            require(not self._decode, "Incomplete finalist evidence step")
            return result
        require(
            len(self._routes) == 28 and len(self._attention) == 8,
            "Incomplete finalist evidence step",
        )
        self.route_hash.update(b"step")
        for tensor in self._routes:
            cpu = tensor.detach().to("cpu", dtype=self.torch.int32).contiguous()
            require(cpu.shape == (10,), "Unexpected route evidence shape")
            values = [int(value) for value in cpu.tolist()]
            require(
                0 <= min(values) and max(values) < 512 and len(set(values)) == 10,
                "Route evidence drift",
            )
            self.route_hash.update(struct.pack(f"<{len(values)}i", *values))
        self.attention_hash.update(b"step")
        for tensor in self._attention:
            cpu = tensor.detach().to("cpu", dtype=self.torch.int32).contiguous()
            self.attention_hash.update(f"{tuple(cpu.shape)}:".encode())
            self.attention_hash.update(cpu.view(self.torch.uint8).numpy().tobytes())
        self.steps += 1
        return result

    def recurrent_digest(self):
        from vllm_cdna2.models.mistral5_nano.layout import layers

        expected = {f"layers.{i}." for i, kind, _ in layers() if kind == "M"}
        require(set(self.used) == expected, "Incomplete recurrent state evidence")
        result = hashlib.sha256()
        for prefix in sorted(self.used, key=lambda value: int(value.split(".")[1])):
            layer = int(prefix.split(".")[1])
            pool = self.target.cache_layers[str(layer)].pool()
            for slot in sorted(self.used[prefix]):
                for name, tensor in zip(("conv", "memory"), pool, strict=True):
                    cpu = tensor[slot].detach().to("cpu").contiguous()
                    result.update(f"{layer}:{slot}:{name}:{cpu.dtype}:{tuple(cpu.shape)}:".encode())
                    result.update(cpu.view(self.torch.uint8).numpy().tobytes())
        digest_value = result.hexdigest()
        self.used.clear()
        return digest_value


class EvidenceEngine:
    """Forward scheduler calls through the evidence hooks during parity only."""

    def __init__(self, engine, evidence):
        self.engine = engine
        self.evidence = evidence

    def add_request(self, *args, **kwargs):
        return self.engine.add_request(*args, **kwargs)

    def has_unfinished_requests(self):
        return self.engine.has_unfinished_requests()

    def step(self):
        return self.evidence.step(self.engine.step)


def dispatch_state(target):
    require(target.decode_graph is None, "Nano finalist requires graph replay off")
    ordered = getattr(target.model, "ordered", None)
    dispatch = getattr(ordered, "finalist", None) if ordered is not None else None
    if dispatch is None:
        return None
    require(isinstance(dispatch, fm.Dispatch), "Unexpected finalist dispatch object")
    return dispatch.receipt()


def reset_state(target, plan, selected):
    require(target.decode_graph is None, "Nano finalist requires graph replay off")
    ordered = target.model.ordered
    if selected:
        require(hasattr(ordered, "finalist"), "Missing finalist dispatch")
        fresh = fm.Dispatch(plan)
        ordered.finalist = fresh
        receipt = fresh.receipt()
        require(
            receipt
            == {
                "plan": "c1",
                "rows": 1,
                "key": fm.WIDE,
                "expected": EXPECTED_CALLS,
                "steps": 0,
                "calls": dict.fromkeys(KERNELS, 0),
                "active": False,
                "failed": False,
            },
            "Fresh finalist dispatch did not reset",
        )
        return fresh
    require(not hasattr(ordered, "finalist"), "Off arm has finalist dispatch")
    return None


def timed(engine, name, expected, tag, sync):
    params = worker.sampling(DECISIONS, scored=False)
    prompt = nf.CASES[name][1].copy()
    sync()
    start = time.perf_counter()
    engine.add_request(tag, {"prompt_token_ids": prompt}, params)
    tokens, times = [], []
    finish = None
    while engine.has_unfinished_requests():
        batch = engine.step()
        require(isinstance(batch, (list, tuple)), "Incomplete timed batch")
        if not batch:
            # Default async scheduling can return an empty batch while filling
            # the scheduler queue; only nonempty batches carry request output.
            continue
        require(len(batch) == 1 and batch[0].request_id == tag, "Incomplete timed batch")
        row = batch[0]
        outputs = getattr(row, "outputs", None)
        require(isinstance(outputs, (list, tuple)) and len(outputs) == 1, "Incomplete timed batch")
        (output,) = outputs
        require(list(row.prompt_token_ids) == prompt, "Changed timed prompt")
        current = list(output.token_ids)
        require(current[: len(tokens)] == tokens and len(current) >= len(tokens), "Changed timed prefix")
        now = time.perf_counter() - start
        for token in current[len(tokens) :]:
            tokens.append(int(token))
            times.append(now)
        if row.finished:
            require(finish is None, "Duplicate timed finish")
            finish = output.finish_reason
    sync()
    elapsed = time.perf_counter() - start
    require(finish is not None, "Missing timed finish")
    require(
        tokens == expected[name]["tokens"]
        and finish == expected[name]["finish"]
        and len(tokens) == DECISIONS,
        "Timed output drift",
    )
    require(
        len(times) == DECISIONS
        and all(math.isfinite(t) and t > 0 for t in times)
        and all(b >= a for a, b in zip(times, times[1:]))
        and times[-1] > times[0],
        "Invalid timed samples",
    )
    gaps = sorted(b - a for a, b in zip(times, times[1:]))
    return {
        "digest": digest(tokens),
        "length": len(tokens),
        "finish": finish,
        "ttft": times[0],
        "decode_tps": (len(times) - 1) / (times[-1] - times[0]),
        "p95_s": gaps[math.ceil(0.95 * len(gaps)) - 1],
        "elapsed": elapsed,
        "batch_tps": len(tokens) / elapsed,
    }


def run_engine(llm, plan, original, reference, *, trace, selected, sync):
    engine = llm.llm_engine
    (target,) = llm.apply_model(lambda m: m)
    ordered = getattr(getattr(target, "model", None), "ordered", None)
    dispatch = getattr(ordered, "finalist", None) if ordered is not None else None
    require(
        target.tp == 1
        and getattr(target, "candidate", False)
        and not getattr(target, "draft", False)
        and getattr(target.model, "observer", None) is None
        and target.decode_graph is None,
        "Wrong Nano target or graph mode",
    )
    require(
        selected == (dispatch is not None) and (not selected or dispatch.plan == plan),
        "Wrong Nano finalist plan",
    )
    reset_state(target, plan, selected)
    clears = []
    requests = []
    recurrent = []

    def reset():
        require(nf.clear_state(engine, target) == 72, "Incomplete cache reset")
        clears.append(72)

    def snap():
        return dispatch_state(target)

    def record(label, length, before, after):
        summary = check_request_dispatch(selected, before, after, length, label)
        requests.append({"label": label, "length": length, "before": before, "after": after})
        return summary

    report = {
        "name": plan.name if selected else "off",
        "selected": selected,
        "clears": clears,
    }
    if trace:
        evidence = Evidence(engine, target)
        view = EvidenceEngine(engine, evidence)
        try:
            short_rows = {}
            short_errors = {}
            for name in CASES:
                reset()
                before = snap()
                evidence.begin_request()
                row = nf.generate(
                    view,
                    nf.CASES[name][1].copy(),
                    f"short-{name}",
                    worker.sampling(SHORT_CAP),
                    cap=SHORT_CAP,
                )
                recurrent.append(evidence.recurrent_digest())
                after = snap()
                record(f"short-{name}", len(row["tokens"]), before, after)
                q.check_pair(row, original[name])
                error = max(abs(a - b) for a, b in zip(row["scores"], original[name]["scores"], strict=True))
                require(error <= ATOL, f"Short score bound: {name}")
                short_errors[name] = error
                short_rows[name] = row
            require(len({len(row["tokens"]) for row in short_rows.values()}) <= 1, "Short lengths")
            short_record = {
                "cap": SHORT_CAP,
                "errors": short_errors,
                "max_error": max(short_errors.values()),
                "signature": digest(
                    {name: [row["tokens"], row["scores"], row["finish"]] for name, row in short_rows.items()}
                ),
                "digests": {name: digest(row["tokens"]) for name, row in short_rows.items()},
                "finishes": {name: row["finish"] for name, row in short_rows.items()},
                "lengths": {name: len(row["tokens"]) for name, row in short_rows.items()},
            }
            long_passes = []
            for rep in (1, 2):
                rows = {}
                errors = {}
                prefix_errors = {}
                for name in CASES:
                    reset()
                    before = snap()
                    evidence.begin_request()
                    row = nf.generate(
                        view,
                        nf.CASES[name][1].copy(),
                        f"long-{rep}-{name}",
                        worker.sampling(DECISIONS),
                        cap=DECISIONS,
                    )
                    recurrent.append(evidence.recurrent_digest())
                    after = snap()
                    record(f"long-{rep}-{name}", len(row["tokens"]), before, after)
                    error = compare_case(name, row, reference[name], cap=DECISIONS)
                    q.check_pair(q.prefix(row), original[name])
                    prefix_error = max(
                        abs(a - b)
                        for a, b in zip(row["scores"][:SHORT_CAP], original[name]["scores"], strict=True)
                    )
                    require(error <= ATOL and prefix_error <= ATOL, f"Long score bound: {name}")
                    errors[name] = error
                    prefix_errors[name] = prefix_error
                    rows[name] = row
                signature = digest(
                    {name: [row["tokens"], row["scores"], row["finish"]] for name, row in rows.items()}
                )
                if rep == 2:
                    require(signature == long_passes[0]["signature"], "Non-repeatable long pass")
                long_passes.append(
                    {
                        "pass": rep,
                        "cap": DECISIONS,
                        "errors": errors,
                        "prefix_errors": prefix_errors,
                        "max_error": max(max(errors.values()), max(prefix_errors.values())),
                        "digest": signature,
                        "signature": signature,
                        "digests": {name: digest(row["tokens"]) for name, row in rows.items()},
                        "finishes": {name: row["finish"] for name, row in rows.items()},
                        "lengths": {name: len(row["tokens"]) for name, row in rows.items()},
                    }
                )
            reset()
            before = snap()
            evidence.begin_request()
            boundary = worker.nf_generate_boundary(view, "boundary")
            recurrent.append(evidence.recurrent_digest())
            after = snap()
            record("boundary", len(boundary["tokens"]), before, after)
            require(
                digest(boundary["tokens"]) == performance.BOUNDARY_OUTPUT
                and len(boundary["tokens"]) == SHORT_CAP
                and boundary["finish"] == "length",
                "4K boundary output drift",
            )
            boundary_record = {
                "digest": digest(boundary["tokens"]),
                "length": len(boundary["tokens"]),
                "finish": boundary["finish"],
            }
        finally:
            evidence.restore()
        report["parity"] = {
            "short": short_record,
            "long": long_passes,
            "boundary": boundary_record,
            "signature": long_passes[0]["signature"],
            "repeatable": True,
            "clear_count": len(clears),
            "max_error": max(short_record["max_error"], *(row["max_error"] for row in long_passes)),
        }
        report["evidence"] = {
            "routes": evidence.route_hash.hexdigest(),
            "attention": evidence.attention_hash.hexdigest(),
            "steps": evidence.steps,
            "recurrent": recurrent,
        }
        report["decisions"] = 2 * sum(len(reference[name]["tokens"]) for name in CASES)
    else:
        warm = {}
        timing = {}
        for name in TIMED:
            reset()
            before = snap()
            row = nf.generate(
                engine,
                nf.CASES[name][1].copy(),
                f"warm-{name}",
                worker.sampling(DECISIONS),
                cap=DECISIONS,
            )
            after = snap()
            record(f"warm-{name}", len(row["tokens"]), before, after)
            error = compare_case(name, row, reference[name], cap=DECISIONS)
            q.check_pair(q.prefix(row), original[name])
            require(error <= ATOL, f"Warm score bound: {name}")
            warm[name] = {
                "digest": digest(row["tokens"]),
                "length": len(row["tokens"]),
                "finish": row["finish"],
                "errors": {name: error},
                "max_error": error,
            }
            trials = []
            for index in range(TRIALS):
                reset()
                before = snap()
                result = timed(engine, name, reference, f"trial-{name}-{index}", sync)
                after = snap()
                record(f"trial-{name}-{index}", result["length"], before, after)
                trials.append(dict(trial=index, **result))
            timing[name] = trials
        report["warm"] = warm
        report["timing"] = timing
        report["clear_count"] = len(clears)
    report["dispatch"] = {
        "selected": selected,
        "requests": requests,
        "final": snap(),
        "clear_count": len(clears),
    }
    if trace:
        report["clear_count"] = len(clears)
    return report


def spawn_arm(arm, plan, model, kit, checksum, outdir, identity, timeout=ARM_TIMEOUT):
    trace = arm in PARITY_ARMS
    selected = selected_arm(arm)
    output = outdir / f"{arm}.json"
    context = multiprocessing.get_context("spawn")
    process = context.Process(
        target=child,
        args=(model, kit, checksum, output, identity, plan, arm, trace, selected),
    )
    process.start()
    process.join(timeout)
    if process.is_alive():
        process.kill()
        process.join()
        raise TimeoutError(arm)
    require(process.exitcode == 0 and output.is_file(), f"Incomplete arm {arm}")


def child(model, kit, checksum, path, identity, plan, arm, trace, selected):
    environment = arm_environment(os.environ, selected)
    os.environ.clear()
    os.environ.update(environment)
    require(os.getenv("TRITON_INTERPRET", "0") == "0", "Interpreter cannot qualify devices")
    for key, value in arm_flags(selected).items():
        require(os.getenv(key) == value, f"Wrong arm flag: {key}")
    require(os.getenv("VLLM_CDNA2_NANO_SINGLE") is None, "Finalist qualification forbids single-width layout")
    q.check_mount(model)
    run_4k.verify(kit, checksum)
    original, reference = q.worker_inputs(kit, model, identity)
    from importlib.metadata import version

    import torch
    from vllm import LLM
    from vllm.plugins import load_general_plugins

    compiler = worker.check_environment(torch)
    load_general_plugins()
    settings = q.settings(model, 0)
    torch.cuda.reset_peak_memory_stats()
    llm = LLM(**settings)
    report = run_engine(
        llm,
        plan,
        original,
        reference,
        trace=trace,
        selected=selected,
        sync=torch.cuda.synchronize,
    )
    tokenizer = llm.get_tokenizer()
    template = q.check_tokenizer(tokenizer)
    tokenizer_info = {
        "template": template,
        "vocab_size": tokenizer.vocab_size,
        "bos_token_id": tokenizer.bos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    manifest = read(Path(kit) / "manifest.json")
    wheel_name = manifest["wheel"]
    props = torch.cuda.get_device_properties(0)
    name = torch.cuda.get_device_name(0)
    hardware = {
        "device": name,
        "arch": props.gcnArchName,
        "count": torch.cuda.device_count(),
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "vllm": version("vllm"),
    }
    require(
        hardware["count"] == 1 and "MI210" in name and hardware["arch"].split(":")[0] == "gfx90a",
        "Expected one MI210 gfx90a device",
    )
    report.update(
        arm=arm,
        stage="complete",
        status="complete",
        manifest=checksum,
        identity=digest(identity),
        flags=arm_flags(selected),
        wheel={"name": wheel_name, "sha256": sha(Path(kit) / wheel_name)},
        checkpoint={
            "revision": identity.get("revision"),
            "plan": identity.get("plan"),
            "reference": identity.get("reference"),
            "prompts": identity.get("prompts"),
            "files": digest(identity["files"]),
        },
        tokenizer=digest(tokenizer_info),
        inputs=digest({name: ids for name, (_, ids) in nf.CASES.items()}),
        hardware=hardware,
        compiler=dict(compiler),
        peak_bytes=torch.cuda.max_memory_allocated(),
        free_bytes=torch.cuda.mem_get_info()[0],
    )
    save(path, report)


def campaign(plan, launch):
    """Run all arms in fixed AB/BA order and stop before later arms on failure."""
    reports = {}
    hardware = compiler = None
    for arm in ARMS:
        trace = arm in PARITY_ARMS
        selected = selected_arm(arm)
        row = launch(arm, trace, selected)
        validate_arm(row, arm)
        require(row["name"] == (plan.name if selected else "off"), f"Wrong arm name: {arm}")
        if hardware is None:
            hardware, compiler = row["hardware"], row["compiler"]
        require(row["hardware"] == hardware and row["compiler"] == compiler, f"Changed runtime: {arm}")
        reports[arm] = row
    validate_reports(reports)
    return reports


def run(name, report, model, kit, checksum, outdir, *, launch=None, timeout=ARM_TIMEOUT):
    plan = admission(name, report)
    out = Path(outdir)
    if out.exists() and any(out.iterdir()):
        raise ValueError("Evidence directory must be new")
    out.mkdir(parents=True, exist_ok=True)
    run_4k.verify(kit, checksum)
    manifest = read(Path(kit) / "manifest.json")
    wheel_name = manifest["wheel"]
    wheel = {"name": wheel_name, "sha256": sha(Path(kit) / wheel_name)}
    _, reference, identity = q.inputs(kit, model, verify=True)
    require(
        identity["reference"] == performance.REFERENCE_SHA256
        and all(len(row["tokens"]) == DECISIONS for row in reference.values()),
        "Need complete sealed 64-decision histories",
    )
    checkpoint = {
        "revision": identity.get("revision"),
        "plan": identity.get("plan"),
        "reference": identity.get("reference"),
        "prompts": identity.get("prompts"),
        "files": digest(identity["files"]),
    }
    summary = {
        "status": "running",
        "plan": vars(plan),
        "plan_name": plan.name,
        "screen": MODEL_SCREEN,
        "manifest": checksum,
        "identity": digest(identity),
        "wheel": wheel,
        "checkpoint": checkpoint,
        "arms": list(ARMS),
        "order": [],
        "attempted_order": [],
        "hardware": None,
        "compiler": None,
        "rollback": False,
    }
    save(out / "summary.json", summary)

    def launch_arm(arm, trace, selected):
        summary["attempted_order"].append(arm)
        summary["stage"] = arm
        save(out / "summary.json", summary)
        if launch is None:
            spawn_arm(arm, plan, model, kit, checksum, out, identity, timeout=timeout)
        else:
            launch(arm)
        path = out / f"{arm}.json"
        require(path.is_file(), f"Missing arm result: {arm}")
        row = read(path)
        summary["order"].append(arm)
        if summary["hardware"] is None:
            summary["hardware"] = row.get("hardware")
            summary["compiler"] = row.get("compiler")
        save(out / "summary.json", summary)
        return row

    try:
        reports = campaign(plan, launch_arm)
        for arm, row in reports.items():
            for key in ("manifest", "identity", "wheel", "checkpoint"):
                require(row[key] == summary[key], f"Mismatched {key}: {arm}")
        summary.update(status="complete", rollback=True)
        summary.pop("stage", None)
        save(out / "summary.json", summary)
    except BaseException as exc:
        summary.update(status="failed", failure=f"{type(exc).__name__}: {exc}")
        save(out / "summary.json", summary)
        raise
    return summary


def validate_errors(errors, label, names=CASES):
    require(isinstance(errors, dict) and set(errors) == set(names), f"Missing evidence cases: {label}")
    for name, value in errors.items():
        require(finite(value) and 0 <= value <= ATOL, f"Parity error outside bound: {label}/{name}")
    return max(errors.values())


def validate_outputs(record, cap, label):
    for key in ("digests", "finishes", "lengths"):
        require(
            isinstance(record.get(key), dict) and set(record[key]) == set(CASES), f"Missing {key}: {label}"
        )
    for name in CASES:
        require(hex_digest(record["digests"][name]), f"Invalid digest: {label}/{name}")
        require(record["finishes"][name] in ("length", "stop"), f"Invalid finish: {label}/{name}")
        require(record["lengths"][name] == cap, f"Wrong output length: {label}/{name}")


def validate_dispatch(row, arm):
    selected = selected_arm(arm)
    dispatch = row.get("dispatch")
    require(isinstance(dispatch, dict), f"Missing dispatch: {arm}")
    require(dispatch.get("selected") is selected, f"Wrong dispatch mode: {arm}")
    require(dispatch.get("clear_count") == row.get("clear_count"), f"Wrong dispatch clears: {arm}")
    records = dispatch.get("requests")
    require(isinstance(records, list), f"Missing dispatch requests: {arm}")
    if arm in PARITY_ARMS:
        expected_labels = [f"short-{name}" for name in CASES]
        expected_labels += [f"long-{rep}-{name}" for rep in (1, 2) for name in CASES]
        expected_labels += ["boundary"]
        expected_lengths = [SHORT_CAP] * len(CASES) + [DECISIONS] * (2 * len(CASES)) + [SHORT_CAP]
    else:
        expected_labels = []
        for name in TIMED:
            expected_labels.append(f"warm-{name}")
            expected_labels.extend(f"trial-{name}-{index}" for index in range(TRIALS))
        expected_lengths = [DECISIONS] * len(expected_labels)
    require([record.get("label") for record in records] == expected_labels, f"Wrong dispatch labels: {arm}")
    previous = None
    for index, (record, label, length) in enumerate(
        zip(records, expected_labels, expected_lengths, strict=True)
    ):
        require(isinstance(record, dict), f"Invalid dispatch record: {arm}")
        require(
            record.get("label") == label and record.get("length") == length, f"Bad request: {arm}/{label}"
        )
        before, after = record.get("before"), record.get("after")
        if selected:
            validate_receipt(before, f"{arm}/{label}/before")
            validate_receipt(after, f"{arm}/{label}/after")
            if index == 0:
                require(
                    before == {**after, "steps": 0, "calls": dict.fromkeys(KERNELS, 0)},
                    f"Wrong initial receipt: {arm}",
                )
            else:
                require(before == previous, f"Broken dispatch chain: {arm}/{label}")
        else:
            require(before is None and after is None, f"Off arm has dispatch: {arm}/{label}")
        check_request_dispatch(selected, before, after, length, f"{arm}/{label}")
        previous = after
    require(dispatch.get("final") == previous, f"Wrong final dispatch state: {arm}")


def validate_parity(row, arm):
    parity = row.get("parity")
    require(isinstance(parity, dict), f"Missing parity: {arm}")
    short = parity.get("short")
    require(isinstance(short, dict) and short.get("cap") == SHORT_CAP, f"Missing short parity: {arm}")
    short_errors = validate_errors(short.get("errors"), f"{arm}/short")
    require(short.get("max_error") == short_errors, f"Wrong short max error: {arm}")
    require(hex_digest(short.get("signature")), f"Missing short signature: {arm}")
    validate_outputs(short, SHORT_CAP, f"{arm}/short")
    passes = parity.get("long")
    require(isinstance(passes, list) and len(passes) == 2, f"Missing long passes: {arm}")
    for index, record in enumerate(passes, 1):
        label = f"{arm}/long-{index}"
        require(isinstance(record, dict) and record.get("pass") == index, f"Invalid long pass: {label}")
        require(record.get("cap") == DECISIONS, f"Wrong long cap: {label}")
        errors = validate_errors(record.get("errors"), label)
        prefix = validate_errors(record.get("prefix_errors"), label + "/prefix")
        require(record.get("max_error") == max(errors, prefix), f"Wrong max error: {label}")
        require(hex_digest(record.get("signature")), f"Missing signature: {label}")
        validate_outputs(record, DECISIONS, label)
    require(passes[0]["signature"] == passes[1]["signature"], f"Non-repeatable passes: {arm}")
    require(parity.get("repeatable") is True, f"Unrepeatable parity: {arm}")
    require(parity.get("signature") == passes[0]["signature"], f"Wrong parity signature: {arm}")
    for key in ("digests", "finishes", "lengths"):
        require(passes[0][key] == passes[1][key], f"Non-repeatable {key}: {arm}")
    require(parity.get("clear_count") == CLEARS["parity"], f"Wrong parity clears: {arm}")
    overall = max(short_errors, *(record["max_error"] for record in passes))
    require(parity.get("max_error") == overall, f"Wrong parity max error: {arm}")
    require(overall <= ATOL, f"Parity error outside bound: {arm}")
    boundary = parity.get("boundary")
    require(
        isinstance(boundary, dict)
        and boundary.get("digest") == performance.BOUNDARY_OUTPUT
        and boundary.get("length") == SHORT_CAP
        and boundary.get("finish") == "length",
        f"Wrong 4K boundary: {arm}",
    )
    evidence = row.get("evidence")
    require(isinstance(evidence, dict), f"Missing evidence: {arm}")
    require(
        hex_digest(evidence.get("routes")) and hex_digest(evidence.get("attention")),
        f"Bad evidence digests: {arm}",
    )
    require(evidence.get("steps") == PARITY_STEPS, f"Wrong evidence steps: {arm}")
    recurrent = evidence.get("recurrent")
    require(
        isinstance(recurrent, list) and len(recurrent) == 16 and all(hex_digest(x) for x in recurrent),
        f"Bad recurrent evidence: {arm}",
    )
    require(row.get("decisions") == 2 * len(CASES) * DECISIONS, f"Wrong decision count: {arm}")


def validate_timing(row, arm):
    warm = row.get("warm")
    require(isinstance(warm, dict) and set(warm) == set(TIMED), f"Missing warm parity: {arm}")
    for name in TIMED:
        record = warm[name]
        require(isinstance(record, dict), f"Invalid warm record: {arm}/{name}")
        error = validate_errors(record.get("errors"), f"{arm}/warm/{name}", (name,))
        require(record.get("max_error") == error, f"Wrong warm max error: {arm}/{name}")
        require(hex_digest(record.get("digest")), f"Missing warm digest: {arm}/{name}")
        require(
            record.get("length") == DECISIONS and record.get("finish") in ("length", "stop"),
            f"Bad warm output: {arm}/{name}",
        )
    timing = row.get("timing")
    require(isinstance(timing, dict) and set(timing) == set(TIMED), f"Missing timing: {arm}")
    for name in TIMED:
        trials = timing[name]
        require(isinstance(trials, list) and len(trials) == TRIALS, f"Missing timed trials: {arm}/{name}")
        for index, trial in enumerate(trials):
            label = f"{arm}/{name}/{index}"
            require(isinstance(trial, dict) and trial.get("trial") == index, f"Invalid trial: {label}")
            require(hex_digest(trial.get("digest")), f"Missing timing digest: {label}")
            require(trial.get("length") == DECISIONS, f"Wrong timed length: {label}")
            require(trial.get("finish") in ("length", "stop"), f"Wrong timed finish: {label}")
            for metric in METRICS:
                require(finite(trial.get(metric)) and trial[metric] > 0, f"Invalid timing: {label}/{metric}")
            require(trial["elapsed"] > trial["ttft"], f"Invalid elapsed time: {label}")
    require(row.get("clear_count") == CLEARS["timing"], f"Wrong timing clears: {arm}")


def validate_arm(row, arm):
    require(isinstance(row, dict), f"Invalid arm record: {arm}")
    selected = selected_arm(arm)
    require(row.get("arm") == arm, f"Wrong arm identity: {arm}")
    require(row.get("name") == ("c1" if selected else "off"), f"Wrong arm name: {arm}")
    require(row.get("selected") is selected, f"Wrong selection flag: {arm}")
    require(row.get("stage") == "complete" and row.get("status") == "complete", f"Incomplete arm: {arm}")
    require(row.get("flags") == arm_flags(selected), f"Wrong flags: {arm}")
    for key in ("manifest", "identity", "tokenizer", "inputs"):
        require(isinstance(row.get(key), str) and row[key], f"Missing {key}: {arm}")
    require(hex_digest(row["identity"]) and hex_digest(row["tokenizer"]), f"Invalid identities: {arm}")
    require(isinstance(row.get("peak_bytes"), int) and row["peak_bytes"] > 0, f"Invalid peak memory: {arm}")
    for key in ("wheel", "checkpoint", "hardware", "compiler"):
        require(isinstance(row.get(key), dict) and row[key], f"Missing {key}: {arm}")
    wheel = row["wheel"]
    require(
        isinstance(wheel.get("name"), str)
        and wheel["name"].endswith(".whl")
        and hex_digest(wheel.get("sha256")),
        f"Invalid wheel: {arm}",
    )
    checkpoint = row["checkpoint"]
    require(
        isinstance(checkpoint.get("revision"), str)
        and isinstance(checkpoint.get("plan"), str)
        and hex_digest(checkpoint.get("reference"))
        and hex_digest(checkpoint.get("prompts"))
        and hex_digest(checkpoint.get("files")),
        f"Invalid checkpoint identity: {arm}",
    )
    hardware = row["hardware"]
    require(
        isinstance(hardware.get("device"), str)
        and "MI210" in hardware["device"]
        and isinstance(hardware.get("arch"), str)
        and hardware["arch"].split(":")[0] == "gfx90a"
        and hardware.get("count") == 1,
        f"Expected one MI210 gfx90a device: {arm}",
    )
    compiler = row["compiler"]
    require(
        isinstance(compiler.get("triton"), str) and isinstance(compiler.get("triton_distribution"), str),
        f"Missing compiler identity: {arm}",
    )
    expected_clears = CLEARS["parity" if arm in PARITY_ARMS else "timing"]
    clears = row.get("clears")
    require(
        isinstance(clears, list)
        and len(clears) == expected_clears
        and all(type(value) is int and value == 72 for value in clears)
        and row.get("clear_count") == expected_clears,
        f"Wrong cache clears: {arm}",
    )
    if arm in PARITY_ARMS:
        validate_parity(row, arm)
        require("timing" not in row and "warm" not in row, f"Parity arm has timing: {arm}")
    else:
        validate_timing(row, arm)
        require("parity" not in row and "evidence" not in row, f"Timing arm has parity: {arm}")
    validate_dispatch(row, arm)


def validate_reports(reports):
    require(isinstance(reports, dict) and set(reports) == set(ARMS), "Missing or extra arms")
    for arm in ARMS:
        validate_arm(reports[arm], arm)
    rows = [reports[arm] for arm in ARMS]
    for key in ("manifest", "identity", "wheel", "checkpoint", "hardware", "compiler", "tokenizer", "inputs"):
        require(all(row[key] == rows[0][key] for row in rows), f"Mismatched {key}")
    off = reports["parity-off"]
    selected = reports["parity-c1"]
    require(selected["evidence"] == off["evidence"], "Parity route/state evidence drift")
    for key in ("digests", "finishes", "lengths"):
        require(
            selected["parity"]["short"][key] == off["parity"]["short"][key], f"Short cross-arm drift: {key}"
        )
        for index in range(2):
            require(
                selected["parity"]["long"][index][key] == off["parity"]["long"][index][key],
                f"Long cross-arm drift: {key}",
            )
    require(selected["parity"]["boundary"] == off["parity"]["boundary"], "Boundary cross-arm drift")
    reference = selected["parity"]["long"][0]
    for arm in TIMING_ARMS:
        row = reports[arm]
        for name in TIMED:
            for record in [
                {
                    "digest": row["warm"][name]["digest"],
                    "finish": row["warm"][name]["finish"],
                    "length": row["warm"][name]["length"],
                },
                *row["timing"][name],
            ]:
                require(
                    (record["digest"], record["finish"], record["length"])
                    == (
                        reference["digests"][name],
                        reference["finishes"][name],
                        reference["lengths"][name],
                    ),
                    f"Timed output drift: {arm}/{name}",
                )
        require(
            row["dispatch"]["selected"] is False if arm.startswith("off") else True, f"Arm mode drift: {arm}"
        )
    require(reports["off-2"]["dispatch"]["selected"] is False, "Missing rollback control")
    require(reports["off-2"]["dispatch"]["final"] is None, "Rollback control has dispatch")


def stats(values):
    require(
        len(values) == TRIALS and all(finite(value) and value > 0 for value in values),
        "Invalid trial values",
    )
    return {
        "median": statistics.median(values),
        "minimum": min(values),
        "maximum": max(values),
    }


def review(outdir):
    outdir = Path(outdir)
    require(outdir.is_dir(), "Missing evidence directory")
    summary = read(outdir / "summary.json")
    require(isinstance(summary, dict), "Missing summary")
    require(
        summary.get("status") == "complete"
        and summary.get("plan_name") == "c1"
        and summary.get("screen") == MODEL_SCREEN
        and summary.get("arms") == list(ARMS)
        and summary.get("order") == list(ARMS)
        and summary.get("rollback") is True,
        "Incomplete or changed campaign summary",
    )
    plan = summary.get("plan")
    require(
        isinstance(plan, dict)
        and plan.get("name") == "c1"
        and plan.get("rows") == 1
        and plan.get("key") == fm.WIDE,
        "Wrong summary plan",
    )
    by_arm = {}
    for path in sorted(outdir.glob("*.json")):
        try:
            row = read(path)
        except Exception as exc:
            raise ValueError(f"Malformed evidence file: {path.name}") from exc
        if not isinstance(row, dict) or "arm" not in row:
            continue
        arm = row["arm"]
        require(arm in ARMS, f"Unknown arm: {arm}")
        require(arm not in by_arm, f"Duplicate arm: {arm}")
        require(path.name == f"{arm}.json", f"Arm file mismatch: {path.name}")
        by_arm[arm] = row
    require(set(by_arm) == set(ARMS), "Missing arm evidence")
    validate_reports(by_arm)
    for key in ("manifest", "identity", "wheel", "checkpoint", "plan_name", "screen"):
        if key == "plan_name":
            require(
                all(
                    row["name"] == "c1" if selected_arm(arm) else row["name"] == "off"
                    for arm, row in by_arm.items()
                ),
                f"Mismatched {key}",
            )
            continue
        if key == "screen":
            continue
        require(all(row[key] == summary.get(key) for row in by_arm.values()), f"Mismatched summary {key}")
    for key in ("hardware", "compiler"):
        require(all(row[key] == summary.get(key) for row in by_arm.values()), f"Mismatched summary {key}")
    rows = [by_arm[arm] for arm in ARMS]
    arm_peak = {arm: by_arm[arm]["peak_bytes"] for arm in ARMS}
    orders = []
    warnings = []
    for label, pair in zip(("off-first", "c1-first"), ORDERS, strict=True):
        off_arm = next(arm for arm in pair if not selected_arm(arm))
        c1_arm = next(arm for arm in pair if selected_arm(arm))
        prompts = {}
        for name in TIMED:
            prompt_stats = {"off": {}, "c1": {}}
            for side, arm in (("off", off_arm), ("c1", c1_arm)):
                trials = by_arm[arm]["timing"][name]
                for metric in METRICS:
                    prompt_stats[side][metric] = stats([trial[metric] for trial in trials])
            delta, ratio, speedup = {}, {}, {}
            for metric in METRICS:
                off_median = prompt_stats["off"][metric]["median"]
                c1_median = prompt_stats["c1"][metric]["median"]
                delta[metric] = c1_median - off_median
                ratio[metric] = c1_median / off_median
                speedup[metric] = (
                    c1_median / off_median
                    if metric in ("decode_tps", "batch_tps")
                    else off_median / c1_median
                )
            prompts[name] = {
                "off": prompt_stats["off"],
                "c1": prompt_stats["c1"],
                "delta": delta,
                "ratio": ratio,
                "speedup": speedup,
            }
            if delta["ttft"] > 0:
                warnings.append(
                    {"order": label, "prompt": name, "metric": "ttft", "message": "TTFT regressed"}
                )
            if delta["p95_s"] > 0:
                warnings.append(
                    {
                        "order": label,
                        "prompt": name,
                        "metric": "p95_s",
                        "message": "p95 token interval regressed",
                    }
                )
            if delta["elapsed"] > 0:
                warnings.append(
                    {"order": label, "prompt": name, "metric": "elapsed", "message": "Elapsed time regressed"}
                )
        peak = {
            "off": arm_peak[off_arm],
            "c1": arm_peak[c1_arm],
            "delta": arm_peak[c1_arm] - arm_peak[off_arm],
            "ratio": arm_peak[c1_arm] / arm_peak[off_arm],
        }
        if peak["delta"] > 0:
            warnings.append(
                {"order": label, "prompt": None, "metric": "peak_bytes", "message": "Peak memory regressed"}
            )
        orders.append(
            {
                "label": label,
                "order": list(pair),
                "arms": {"off": off_arm, "c1": c1_arm},
                "prompts": prompts,
                "peak_bytes": peak,
            }
        )
    higher = all(
        order["prompts"][name]["c1"]["decode_tps"]["median"]
        > order["prompts"][name]["off"]["decode_tps"]["median"]
        for order in orders
        for name in TIMED
    )
    action = "accept" if higher else "retain-default"
    max_error = max(by_arm[arm]["parity"]["max_error"] for arm in PARITY_ARMS)
    summary_out = {
        "arms": list(ARMS),
        "manifest": rows[0]["manifest"],
        "identity": rows[0]["identity"],
        "wheel": rows[0]["wheel"],
        "checkpoint": rows[0]["checkpoint"],
        "hardware": rows[0]["hardware"],
        "compiler": rows[0]["compiler"],
        "arm_peak_bytes": arm_peak,
        "parity_max_error": max_error,
        "evidence": {arm: by_arm[arm]["evidence"] for arm in PARITY_ARMS},
        "clears_per_arm": {arm: by_arm[arm]["clear_count"] for arm in ARMS},
        "trials_per_prompt": TRIALS,
        "decode_tps_higher_all_orders_prompts": higher,
    }
    return {"action": action, "orders": orders, "warnings": warnings, "summary": summary_out}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=("c1", *fm.C4_PLANS))
    parser.add_argument("screen", type=Path)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("check")
    run_parser = sub.add_parser("run")
    run_parser.add_argument("model", type=Path)
    run_parser.add_argument("kit", type=Path)
    run_parser.add_argument("manifest")
    run_parser.add_argument("out", type=Path)
    review_parser = sub.add_parser("review")
    review_parser.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    report = None if args.name in fm.C4_PLANS else read(args.screen)
    plan = admission(args.name, report)
    print(plan, flush=True)
    if args.action == "check":
        return
    if args.action == "review":
        print(json.dumps(review(args.out), indent=2, sort_keys=True, allow_nan=False))
        return
    q.check_mount(args.model)
    summary = run(args.name, read(args.screen), args.model, args.kit, args.manifest, args.out)
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()

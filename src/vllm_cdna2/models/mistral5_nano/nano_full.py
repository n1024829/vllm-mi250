"""Single-MI210 Nano target and optional MTP validation. No network or rental operations."""
import argparse
from contextlib import ExitStack, nullcontext
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import time

from cdna2.io import digest, read, save, sha
from cdna2.runtime import rocm_build
from scripts.mi210.nano_transfer import check_plan, PLAN_SHA256, RESERVE
from scripts.mi210.nano_study import check_triton

# BOS followed by raw Tekken tokens. Do not apply a chat template.
CASES = {
    "english": ("The capital of France is", [1, 2599, 9056, 1398, 10188, 1460]),
    "french": ("La capitale de la France est", [1, 3969, 49938, 1291, 1440, 10188, 1739]),
    "code": ("def add(a, b):", [1, 2884, 2867, 6644, 1044, 1308, 4441]),
    "maths": ("2 + 2 =", [1, 1050, 1677, 1032, 1050, 1354]),
    "json": ('{"name":', [1, 3745, 2061, 1557]),
}
CAP = 8
ATOL = 0.10  # natural log probability of each committed token
LIMIT = (1800, 900, 900, 900)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def settings(model, depth):
    require(type(depth) is int and 0 <= depth <= 3, "Invalid draft depth")
    options = dict(model=str(model), config_format="hf", load_format="mistral",
                   tokenizer_mode="mistral", skip_tokenizer_init=True, trust_remote_code=False,
                   tensor_parallel_size=1, pipeline_parallel_size=1, enforce_eager=True,
                   distributed_executor_backend="uni", dtype="bfloat16", max_num_seqs=1,
                   max_model_len=4096, max_num_batched_tokens=512, enable_chunked_prefill=True,
                   enable_prefix_caching=False, gpu_memory_utilization=0.94,
                   disable_log_stats=False, seed=121818, generation_config="vllm")
    if depth:
        options["speculative_config"] = dict(method="cdna2_nano_mtp", num_speculative_tokens=depth)
    return options


def inventory(model, plan, *, verify):
    names = plan["files"]
    require({p.name for p in model.iterdir()} == {*names, "config.json"}, "Wrong model folder")
    stamps = {}
    for name, info in names.items():
        p = model/name
        st = p.stat()
        require(p.is_file() and not p.is_symlink() and st.st_size == info["size"], "Wrong shard size")
        if verify:
            require(sha(p) == info["sha256"], "Checkpoint digest mismatch")
        stamps[name] = [st.st_size, st.st_mtime_ns, st.st_ino]
    return stamps


def reference(model, plan):
    """Map the four verified local shards with no plugin or vLLM code in the scoring path."""
    import torch
    from safetensors import safe_open
    from cdna2 import mistral5_target as target, mistral5_vocab as vocab, mistral5
    from cdna2.mistral5_probe import sub

    torch.set_num_threads(min(os.cpu_count() or 1, 4))
    cfg = mistral5.fixture("nano")[0]["config"]
    index = read(model/"consolidated.safetensors.index.json")["weight_map"]
    core, experts = target.text_plan(index)

    class Bank:
        def get(self, *groups):
            return {k: files[index[k]].get_tensor(k) for group in groups for k in group}

        def selected(self, layer, ids):
            return sub(self.get(*(experts[layer, i] for i in sorted(set(ids)))), f"layers.{layer}.")

    with ExitStack() as stack, torch.inference_mode():
        require(len(set(index.values())) == 4 and set(index.values()) <= set(plan["files"]), "Bad index")
        files = {f: stack.enter_context(safe_open(str(model/f), framework="pt", device="cpu"))
                 for f in set(index.values())}
        bank = Bank()
        bank.core = core
        weights = bank.get(["tok_embeddings.weight", "output.weight"])
        require(len(core)+sum(map(len, experts.values()))+len(weights) == 58504, "Incomplete target")
        engine = target.TextTarget(cfg, weights, bank, 32)
        rows = {}
        for name, (_, prompt) in CASES.items():
            # Reset all sparse and recurrent state, keeping the immutable packed CPU weights.
            for layer in engine.layers:
                layer[4] = target.SparseHistory(32, cfg["dsa"]) if layer[1] == "*" else None
            for token in prompt:
                hidden = engine.step(token)
            tokens, scores = [], []
            for i in range(CAP):
                logits = vocab.logits(hidden, weights["output.weight"]).float().flatten()
                require(len(logits) == 262144 and torch.isfinite(logits).all(), "Invalid CPU logits")
                token = int(logits.argmax())
                tokens.append(token)
                scores.append(float(logits.log_softmax(0)[token]))
                if token == 2 or i+1 == CAP:
                    break
                hidden = engine.step(token)
            rows[name] = dict(tokens=tokens, scores=scores, finish="stop" if token == 2 else "length")
            print("CPU reference", name, len(tokens), flush=True)
        return rows


def compare(observed, expected):
    require(set(observed) == set(expected) == set(CASES), "Missing case")
    errors = {}
    for name, ref in expected.items():
        row = observed[name]
        ids = ref["tokens"]
        require(ids and len(ids) <= CAP and all(type(i) is int and 0 <= i < 262144 for i in ids)
                and 2 not in ids[:-1] and (ids[-1] == 2 or len(ids) == CAP)
                and row["tokens"] == ids and row["finish"] == ref["finish"]
                == ("stop" if ids[-1] == 2 else "length"), "Greedy mismatch: "+name)
        require(len(row["scores"]) == len(ref["scores"]) == len(ids), "Missing log probabilities")
        gaps = [abs(x-y) for x, y in zip(row["scores"], ref["scores"], strict=True)]
        require(all(math.isfinite(x) and x <= ATOL for x in gaps), "Score mismatch: "+name)
        errors[name] = max(gaps)
    return errors


def snapshot():
    import torch
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    return dict(free=free, total=total, peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved())


def observe_loads(banks, models):
    from cdna2_nano.integration import Nano
    from cdna2_nano.layout import schema, VISION
    original = Nano.load_weights
    records = {}

    def watched(self, weights):
        kind = "draft" if self.draft else "target"
        require(kind not in records, "Duplicate model")
        seen = set()
        def checked():
            for key, weight in weights:
                if not key.startswith(VISION) and key.startswith("mtp_") == self.draft:
                    require(key not in seen, "Duplicate weight")
                    seen.add(key)
                yield key, weight
        result = original(self, checked())
        require(seen == set(dict(schema(self.draft))) and len(seen) == (2081 if self.draft else 58504)
                and all(x.is_cuda for x in self.model.buffers()), "Missing or offloaded weights")
        records[kind] = dict(tensors=len(seen), memory=snapshot())
        banks[kind] = self.model
        models[kind] = self
        return result

    Nano.load_weights = watched
    return records, original


def layer_observer(records):
    """Bounded, opt-in diagnostic for one real, unpadded TP1 target request."""
    from hashlib import sha256
    import torch

    def fingerprint(tensor):
        return sha256(tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()

    def observe(prefix, kind, streams, routes, cache, meta):
        require(len(records) < 44*CAP and len(streams) <= 16, "Unexpected trace geometry")
        row = dict(layer=int(prefix.split(".")[1]), residual=[fingerprint(t) for t in streams],
                   routes=routes.tolist() if routes is not None else [])
        if kind == "M":
            slots = meta.non_spec_state_indices_tensor
            require(slots is not None and slots.numel() == 1, "Expected a single recurrent slot")
            slot = int(slots.item())
            require(0 < slot < len(cache[0]), "Invalid recurrent slot")
            row.update(conv=fingerprint(cache[0][slot, :3]), memory=fingerprint(cache[1][slot]))
        elif kind == "*":
            slots = meta.slots
            require(len(slots) == len(streams) and bool((slots >= 0).all()), "Invalid KV slots")
            row["kv"] = fingerprint(cache.kv[slots//cache.p, slots%cache.p])
        records.append(row)

    return observe


def generate(engine, prompt, request_id, params, *, profile_out=None):
    start = time.perf_counter()
    engine.add_request(request_id, {"prompt_token_ids": list(prompt)}, params)
    tokens, scores, times, candidates = [], [], [], []
    finish = None
    profiled = False
    while engine.has_unfinished_requests():
        measure = profile_out is not None and len(tokens) == 1 and not profiled
        if measure:
            from scripts.mi210.nano_profile import record_step
            profiled = True
        with record_step(profile_out) if measure else nullcontext():
            rows = engine.step()
        for row in rows:
            require(row.request_id == request_id and list(row.prompt_token_ids) == prompt, "Wrong request")
            out, = row.outputs
            require(list(out.token_ids[:len(tokens)]) == tokens, "Changed committed prefix")
            now = time.perf_counter()
            for i in range(len(tokens), len(out.token_ids)):
                token = int(out.token_ids[i])
                tokens.append(token)
                scores.append(float(out.logprobs[i][token].logprob))
                candidates.append(sorted(((int(k), float(v.logprob)) for k,v in out.logprobs[i].items()),
                                         key=lambda pair: (-pair[1], pair[0]))[:2])
                times.append(now-start)
            if row.finished:
                finish = out.finish_reason
    require(finish and tokens and len(tokens) <= CAP and (profile_out is None or profiled), "Incomplete request")
    return dict(tokens=tokens, scores=scores, top_two=candidates, finish=finish, ttft=times[0], elapsed=times[-1],
                decode_tps=(len(tokens)-1)/(times[-1]-times[0]) if times[-1] > times[0] else None)


def device(model, depth, expected, out, report):
    import torch
    controls = None
    if depth:
        from scripts.mi210.nano_rollback import controls as read_controls
        controls = read_controls(Path(report.pop("control")), report["control_sha256"], report, CASES)
    require(all(os.environ.get(k) == v for k,v in {
        "ROCR_VISIBLE_DEVICES":"0", "VLLM_ENABLE_V1_MULTIPROCESSING":"0", "HF_HUB_OFFLINE":"1",
        "VLLM_PLUGINS":"cdna2_nano", "CDNA2_NANO":"1"}.items())
        and torch.version.hip and torch.cuda.device_count() == 1
        and torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx90a"
        and version("vllm") == rocm_build(), "Wrong device or environment")
    from vllm import LLM, SamplingParams
    from vllm.plugins import load_general_plugins
    load_general_plugins()
    report.update(check_triton())
    torch.cuda.reset_peak_memory_stats()
    report["idle"] = snapshot()
    banks, models = {}, {}
    from cdna2_nano.integration import Nano
    report["loads"], original = observe_loads(banks, models)
    launch = settings(model, depth)
    report["settings"] = launch
    try:
        llm = LLM(**launch)
    finally:
        Nano.load_weights = original
    require(set(report["loads"]) == ({"target", "draft"} if depth else {"target"}), "Wrong model loads")
    report["after_cache"] = snapshot()
    # Set only after vLLM's large dummy memory probe and before the first prompt.
    bank = banks["target"]
    if report["serial_projections"]:
        require(hasattr(bank, "serial_projections"), "Stale Nano plugin")
        bank.serial_projections = True
        if report.get("precise_bf16"):
            require(hasattr(bank, "precise_bf16"), "Missing precision diagnostic")
            bank.precise_bf16 = True
            if report.get("precise_gdp"):
                require(hasattr(bank, "precise_gdp"), "Missing recurrent diagnostic")
                bank.precise_gdp = True
    params = SamplingParams(temperature=0., max_tokens=CAP, logprobs=2, detokenize=False, stop_token_ids=[2])
    if report.get("diagnostic_suite"):
        return suite(llm, models["target"], params, expected, out, report)
    passes(llm, bank, params, expected, out, report, controls=controls)


class NumericalMismatch(ValueError):
    """Only well-formed, complete predictions may take the diagnostic branch."""


def passes(llm, bank, params, expected, out, report, prefix="", controls=None):
    depth = report["depth"]
    if depth:
        from scripts.mi210 import nano_rollback
        require(controls and set(controls) == set(CASES), "Missing rollback controls")
        report["rollback"] = {}
    report["passes"] = []
    for repeat in range(2):
        batch = {}
        for name, (_, prompt) in CASES.items():
            records = []
            trace = report["trace"] and repeat == 0
            audit = depth and repeat == 0
            if trace:
                bank.observer = layer_observer(records)
            elif audit:
                bank.observer = nano_rollback.observer(records, layer_observer(records))
            try:
                batch[name] = generate(llm.llm_engine, prompt, f"{prefix}{repeat}-{name}", params.clone())
            finally:
                if trace or audit:
                    bank.observer = None
                    save(out/f"trace-{name}.json", records)
            batch[name]["memory"] = snapshot()
            save(out/f"{repeat}-{name}.json", batch[name])
            if audit:
                report.setdefault("traces", {})[name] = sha(out/f"trace-{name}.json")
                report["rollback"][name] = nano_rollback.verify(
                    controls[name], records, len(prompt), len(batch[name]["tokens"]), depth)
            if trace:
                from cdna2_nano.layout import layers
                require([r["layer"] for r in records] == [i for i,_,_ in layers()]*len(batch[name]["tokens"]),
                        "Incomplete target trace")
                report.setdefault("traces", {})[name] = sha(out/f"trace-{name}.json")
        report["passes"].append(dict(results=batch))
        if audit:
            require(any(w["resumed_after_rejection"] for rows in report["rollback"].values() for w in rows),
                    "No observed rollback followed by a committed token")
            report["target_rollback_checked"] = True
        compare(batch, batch)
        try:
            report["passes"][-1]["errors"] = compare(batch, expected)
            if repeat:
                compare(batch, report["passes"][0]["results"])
        except ValueError as exc:
            raise NumericalMismatch(str(exc)) from exc
    if depth:
        counters = {m.name: getattr(m, "values", getattr(m, "value", None))
                    for m in llm.get_metrics() if "spec_decode" in m.name}
        require(counters.get("vllm:spec_decode_num_drafts", 0) > 0, "No draft activity")
        report["draft_metrics"] = counters
        report["internal_rollback_qualified"] = False


def cache_is_zero(tensors):
    """Check every logical entry, including strided views, without a cache-sized temporary."""
    import torch
    # Limit each contiguous copy to 16 MiB (4M FP32 values or fewer).
    # Never flatten or clone the underlying shared storage.
    flags = []
    for tensor in tensors:
        require(tensor.dtype in (torch.uint8, torch.bfloat16, torch.float32)
                and tensor.ndim >= 1 and len(tensor) > 0, "Invalid cache tensor")
        per_block = tensor[0].numel()
        require(0 < per_block <= 2**22, "Oversized cache block")
        blocks = (2**22)//per_block
        for chunk in tensor.split(blocks, dim=0):
            # A fresh dense allocation also removes storage offsets and padding.
            flat = chunk.clone(memory_format=torch.contiguous_format)
            flags.append(flat.count_nonzero())
            del flat
    return not torch.stack(flags).any().item()


def clear_state(engine, target):
    import torch
    from cdna2_nano.layout import layers
    require(not engine.has_unfinished_requests() and not target.draft and target.tp == 1
            and target.model.observer is None, "Cannot reset an active or draft model")
    expected = {str(i): kind for i,kind,_ in layers() if kind != "-"}
    require(len(expected) == 40 and set(target.cache_layers) == set(expected), "Missing cache layers")
    tensors = []
    for index, kind in expected.items():
        pool = target.cache_layers[index].pool()
        if kind == "M":
            conv, memory = pool
            require(conv.shape[1:] == (3,16896) and memory.shape[1:] == (24,64,128)
                    and conv.dtype == torch.bfloat16 and memory.dtype == torch.float32,
                    "Invalid recurrent cache")
            tensors.extend(pool)
        else:
            require(not pool.draft and pool.cache.dtype == torch.uint8 and pool.cache.shape[-1] == 660,
                    "Invalid sparse cache")
            tensors.append(pool.cache)
    require(len(tensors) == 72 and all(t.is_cuda and len(t) for t in tensors), "Missing device cache")
    with torch.inference_mode():
        torch.cuda.synchronize()
        for t in tensors:
            t.zero_()
        require(cache_is_zero(tensors), "Dirty target cache")
    return len(tensors)


def suite(llm, target, params, expected, out, report):
    from unittest.mock import patch
    from scripts.mi210.nano_profile import head_probe
    engine, bank = llm.llm_engine, target.model
    require(report["trace"] and report["serial_projections"] and not report["depth"]
            and hasattr(bank, "precise_bf16") and not bank.precise_bf16, "Invalid suite")
    report["diagnostics"] = {}
    mismatch = None
    modes = ["serial", "precise"]
    if report.get("recurrent_probe"):
        require(hasattr(bank, "precise_gdp"), "Missing recurrent diagnostic")
        modes.append("recurrent")
    for name in modes:
        path = out/name
        path.mkdir()
        child = dict(report, precise_bf16=name != "serial", precise_gdp=name == "recurrent",
                     diagnostics=None, diagnostic_suite=False)
        bank.precise_bf16 = child["precise_bf16"]
        bank.precise_gdp = child["precise_gdp"]
        try:
            child["cleared_tensors"] = clear_state(engine, target)
            passes(llm, bank, params, expected, path, child, prefix=name+"-")
            child.update(status="complete")
            break
        except NumericalMismatch as exc:
            mismatch = mismatch or exc
            child.update(status="failed", error=str(exc))
        except Exception as exc:
            child.update(status="failed", error=type(exc).__name__)
            raise
        finally:
            bank.precise_bf16 = False
            bank.precise_gdp = False
            save(path/"summary.json", child)
            report["diagnostics"][name] = dict(status=child["status"], sha256=sha(path/"summary.json"))
    # Discard the traced state. Profile the serial target with no layer observer.
    inputs = []
    fn = target.compute_logits
    def capture(hidden_states):
        if len(inputs) < 2:
            inputs.append(hidden_states.detach().clone())
        return fn(hidden_states)
    report["profile_reset"] = clear_state(engine, target)
    prompt = CASES["english"][1]
    with patch.object(target, "compute_logits", capture) if report.get("head_graph") else nullcontext():
        warm = generate(engine, prompt, "warm", params.clone())
    report["measure_reset"] = clear_state(engine, target)
    measured = generate(engine, prompt, "measure", params.clone(), profile_out=out)
    save(out/"requests.private.json", dict(warm=warm, measured=measured))
    require(warm["tokens"] == measured["tokens"] and warm["scores"] == measured["scores"]
            and warm["finish"] == measured["finish"], "Profile changed the prediction")
    report["profile_sha256"] = sha(out/"profile.json")
    if report.get("head_graph"):
        require(not engine.has_unfinished_requests(), "Busy engine")
        report["head_probe"] = head_probe(fn, inputs)
    if mismatch:
        raise mismatch


def run(args):
    serial = getattr(args, "serial_projections", False)
    trace = getattr(args, "trace", False)
    precise = getattr(args, "precise_bf16", False)
    diagnostic = getattr(args, "diagnostic_suite", False)
    graph = getattr(args, "head_graph", False)
    recurrent = getattr(args, "recurrent_probe", False)
    precise_gdp = getattr(args, "precise_gdp", False)
    require(not recurrent or diagnostic, "Recurrent probe requires diagnostic suite")
    require(not precise_gdp or precise, "Precise GDP needs precise projections")
    require(not graph or diagnostic, "Head graph requires diagnostic suite")
    require(not diagnostic or (serial and trace and not precise), "Suite requires serial trace")
    require(not precise or (serial and trace), "Precision diagnostic requires a traced serial target")
    require((not trace or (args.mode == "device" and not args.depth))
            and (not serial or args.mode == "device"), "Invalid parity mode")
    require(args.depth in range(4) and math.isfinite(args.end)
            and args.end-time.time() > RESERVE+LIMIT[args.depth], "Insufficient Nano time")
    plan = check_plan(args.plan.read_bytes(), (args.model/"config.json").read_bytes())
    stamps = inventory(args.model, plan, verify=args.mode == "reference" or serial and not args.depth)
    identity = dict(plan=PLAN_SHA256, revision=plan["revision"], prompts=digest(CASES), files=stamps)
    args.out.mkdir(parents=True)
    report = dict(**identity, status="running", device_execution=args.mode == "device", depth=args.depth,
                  serial_projections=serial, trace=trace, precise_bf16=precise,
                  diagnostic_suite=diagnostic, head_graph=graph, precise_gdp=precise_gdp,
                  recurrent_probe=recurrent)
    try:
        if args.mode == "reference":
            require(not args.depth and not os.environ.get("ROCR_VISIBLE_DEVICES"), "CPU reference only")
            report["cases"] = reference(args.model, plan)
            compare(report["cases"], report["cases"])
        else:
            require(args.reference and args.sha256 and sha(args.reference) == args.sha256, "Changed CPU scores")
            ref = read(args.reference)
            require(all(ref[k] == v for k,v in identity.items()) and ref["status"] == "complete"
                    and ref["device_execution"] is False, "Invalid CPU reference")
            compare(ref["cases"], ref["cases"])
            report["reference_cases"] = digest(ref["cases"])
            if args.depth:
                report.update(control=str(getattr(args, "control", None) or ""),
                              control_sha256=getattr(args, "control_sha256", None))
                require(args.target and args.target_sha256 and sha(args.target) == args.target_sha256,
                        "Missing target receipt")
                target = read(args.target)
                require(target["status"] == "complete" and target["depth"] == 0 and target["device_execution"]
                        and target.get("serial_projections", False) == serial and not target.get("trace", False)
                        and not target.get("diagnostic_suite") and not target.get("precise_bf16")
                        and target["reference"] == args.sha256, "Target parity required")
            report["reference"] = args.sha256
            device(args.model, args.depth, ref["cases"], args.out, report)
        require(time.time() < args.end-RESERVE, "Expired session")
        report["status"] = "complete"
    except Exception as exc:
        report.update(status="failed", error=type(exc).__name__)
        raise
    finally:
        save(args.out/"summary.json", report)
    print(report["status"], sha(args.out/"summary.json"), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["reference", "device"])
    for arg in ("model", "plan", "out"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--end", type=float, required=True)
    cli.add_argument("--depth", type=int, default=0)
    cli.add_argument("--serial-projections", action="store_true", help="Match decode projection shapes on prefill")
    cli.add_argument("--trace", action="store_true", help="Target only, diagnostic timings, cannot admit drafts")
    cli.add_argument("--precise-bf16", action="store_true", help="Trace unscaled projections with FP64 accumulation")
    cli.add_argument("--diagnostic-suite", action="store_true", help="Shared target diagnostics and decode profile")
    cli.add_argument("--head-graph", action="store_true", help="Also measure isolated vocabulary graph replay")
    cli.add_argument("--recurrent-probe", action="store_true", help="Add GDP trace if both earlier checks differ")
    cli.add_argument("--precise-gdp", action="store_true", help="Standalone diagnostic with widened recurrence")
    for arg in ("reference", "target", "control"):
        cli.add_argument("--"+arg, type=Path)
    cli.add_argument("--sha256")
    cli.add_argument("--target-sha256")
    cli.add_argument("--control-sha256")
    run(cli.parse_args())

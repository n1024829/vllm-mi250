"""Private, untimed BF16 long diagnostic. The normal study never selects this window."""
import inspect
import math
from pathlib import Path
import re
import time

from cdna2 import mini_kv_dspark as joint, serve
from cdna2.io import digest, read, save
from cdna2.runtime import verified_site
from scripts.dspark_pair import require
from scripts.mini_study import BASE, LIMITS, RESERVE, SEEDS, validate_batches
from scripts.prefill_stage import wheel_payload, write_wheel

WINDOW = joint.LONG + 16


def save_outputs(directory, phase, result, seed):
    """Hash the entire committed response before graph classification can fail."""
    requests = [dict(prompt=digest(r["prompt_token_ids"]), output=digest(r["output_token_ids"]),
                     tokens=r["completion_tokens"], finish=r["finish"]) for r in result]
    save(directory/(phase+"-outputs.json"), dict(seed=seed, requests=requests))


def compare_short(control, candidate):
    """Compare complete streams even when the exact-fit graph validator rejected its last call."""
    results = {}
    for root, window in ((control, 4096), (candidate, 4112)):
        report = read(root/"diagnostic.json")
        require(report["window"] == window and report["diagnostic_only"] and not report["timing_eligible"]
                and (window == 4096 or report["complete"]), "Wrong boundary pair")
        pairs = []
        for phase in ("measured-1", "measured-2"):
            data = read(root/"server"/(phase+"-outputs.json"))
            row, = data["requests"]
            require(data["seed"] == 121700 and row["tokens"] == 256 and row["finish"] == "length"
                    and all(re.fullmatch("[0-9a-f]{64}", row[k]) for k in ("prompt","output")),
                    "Incomplete boundary output")
            pairs.append(row)
        results[window] = pairs
    matches = {}
    for size, a, b in zip((3824,3840), results[4096], results[4112], strict=True):
        require(a["prompt"] == b["prompt"], "Different boundary inputs")
        matches[size] = a["output"] == b["output"]
    return matches


def retain_draft_history(coordinator, draft_type):
    """Publish the known branch point on the diagnostic's local draft managers."""
    draft = [m for m in coordinator.single_type_managers if type(m) is draft_type]
    if not draft or any(m.block_size != 32 or m.cache_hit_alignment_tokens != 32
                        or m.retention_interval != 16384 or not m.enable_caching
                        or m.manager_config.params.sliding_window != 1024
                        or m.dcp_world_size != 1 for m in draft):
        raise ValueError("Unexpected local draft cache geometry")

    def wrap(original):
        def cache(request, num_tokens, retention_interval=None, *, replay_boundaries):
            # DSpark normally keeps only the producer's prompt tails. The
            # shorter sibling needs more earlier context. Use the manager's
            # own mask and keep all normal null-page and hash checks.
            if request.num_prompt_tokens == 262144 + 512:
                replay_boundaries = (*replay_boundaries, 262144)
            return original(request, num_tokens, retention_interval=retention_interval,
                            replay_boundaries=replay_boundaries)
        return cache

    for manager in draft:
        manager.cache_blocks = wrap(manager.cache_blocks)
    return len(draft)


def observe_cache(scheduler, directory, draft_type):
    """Inspect the original lookup before allocation can change page residency."""
    from cdna2.io import append, read
    lookup = scheduler._get_local_prefix_cache_hit
    history = 262144
    reference = None
    draft_groups = 0

    def observed(self, request, max_cache_hit_length=None):
        nonlocal reference, draft_groups
        result = lookup(self, request, max_cache_hit_length)
        if request.num_prompt_tokens not in (history+32, history+512):
            return result
        marker = read(directory/"draft-phase.json")
        phase = marker["phase"]
        if not re.fullmatch(r"measured-(?:[3-9]|1[01])", phase):
            return result
        coordinator = self.kv_cache_manager.coordinator
        pool = coordinator.block_pool
        unit = pool.hash_block_size
        hashes = request.block_hashes
        key = hashes[history//unit-1] if len(hashes)*unit >= history else None
        if phase == "measured-3":
            if not draft_groups:
                draft_groups = retain_draft_history(coordinator, draft_type)
            reference = key
        _, hit, shared, _ = result
        bound = request.get_max_cache_hit_length(max_cache_hit_length)
        record = dict(phase=phase, prompt=request.num_prompt_tokens, hit=hit, shared=shared,
                      bound=bound, hash_unit=unit, lookahead=pool.num_hash_lookahead_tokens,
                      same_key=None if reference is None else key == reference)
        record.update(draft_groups=draft_groups, owner_sha256=digest([marker["start_id"], request.request_id]))
        # Only probe a failed warm lookup. The pinned coordinator performs
        # read-only hash lookups here, without touching the LRU queue.
        expected = {"measured-3": 0, "measured-6": history+480}.get(phase, history)
        if hit != expected:
            _, lengths = coordinator.find_longest_cache_hit_per_group(hashes, bound, request.num_tokens)
            record["groups"] = [
                dict(window=getattr(config.params, "sliding_window", None), page=size,
                     hit=lengths[ids[0]], count=len(ids), draft=config.manager_cls is draft_type)
                for config, size, ids in coordinator.attention_groups
            ]
        append(directory/"cache-lookups.jsonl", record)
        return result

    scheduler._get_local_prefix_cache_hit = observed


def observe_target(runner):
    """Injected into the isolated worker. Bind a successful replay to its exact input batch."""
    prepare = runner.prepare_inputs
    manager = active = None

    def bind(graph):
        original = graph.run_fullgraph

        def replay(batch_desc):
            result = original(batch_desc)
            if active is not None:
                if active[1] is not batch_desc:
                    raise ValueError("Target descriptor changed")
                active[2]["replays"] += 1
            return result
        graph.run_fullgraph = replay

    def prepared(self, scheduler_output, batch_req_state, batch_desc, num_active_loras):
        nonlocal manager, active
        batch = prepare(self, scheduler_output, batch_req_state, batch_desc, num_active_loras)
        if active is not None:
            raise ValueError("Missing target return")
        if self.cudagraph_manager is not manager:
            manager = self.cudagraph_manager
            bind(manager)
        active = (batch, batch_desc, dict(mode=batch_desc.cg_mode.name,
                                         padded=int(batch_desc.num_tokens), replays=0))
        return batch

    def take(batch):
        nonlocal active
        if active is None or active[0] is not batch:
            raise ValueError("Unmatched target batch")
        receipt = active[2]
        active = None
        return receipt

    runner.prepare_inputs = prepared
    return take


def check_target(call, worker):
    target = worker.get("target")
    require(target and target["mode"] in ("FULL", "NONE", "PIECEWISE")
            and target["padded"] == call["padded"]
            and type(target["replays"]) is int
            and target["replays"] == int(target["mode"] == "FULL"), "Missing or invalid target receipt")
    if not call["has_prefill"]:
        require(target["mode"] == "FULL" and target["padded"] == call["width"],
                "Target fallback or padded decode")


def check_schedule(slot, window):
    left = slot["max_tokens"] - slot["output_tokens"]
    pending, steps = slot["placeholders"], slot["pending_steps"]
    require(0 <= pending <= 8 and steps == int(pending > 0) and left > steps
            and slot["computed"] == slot["prompt_tokens"] + slot["output_tokens"] + pending - 1
            and slot["width"] == 8 and slot["incoming"] == 7
            and window - slot["computed"] - 1 >= 8, "Invalid pending state or clipped decode")


def capacity_check(capacity, depth):
    # Shared 256K prefix, four private 32-token suffixes and 256 outputs
    # each. Budget an extra partial page per reader for the pending step.
    pages = max((WINDOW + 31)//32, 262144//32 + 4*((32+256+16+31)//32))
    require(depth == 2 and capacity >= pages*32, "Unexpected queue depth or insufficient KV pages")
    return pages


def check_step(directory, phase, issue, call, worker):
    try:
        check_target(call, worker)
        states = {s["owner_sha256"]: s for s in issue["slots"]}
        mixed = call["has_prefill"] and not all(call["is_prefilling"])
        if mixed:
            # The four HTTP requests can enter on different scheduler steps.
            # FULL_DECODE_ONLY has no target graph for 32-row admissions
            # alongside eight-row decode lanes. Never credit this as FULL.
            require(len(states) == len(worker["slots"]) and 2 <= len(states) <= 4
                    and call["decode_graph_eligible"] is False and call["requested_steps"] == 7
                    and call["width"] == call["padded"] == sum(s["width"] for s in states.values()) <= 168
                    and worker["target"]["mode"] == "NONE" and worker["execution"] == "decode-graph"
                    and worker["replays"] == 1 and worker["graph_reqs"] == len(states),
                    "Mixed prefill without verified admission geometry")
        for slot, prefill in zip(worker["slots"], call["is_prefilling"], strict=True):
            state = states[slot["owner_sha256"]]
            if mixed:
                require(state["admitted"] is prefill
                        and state["prompt_tokens"] in (32, 16416, 262176),
                        "Mixed prefill outside the four-reader workload")
                if prefill:
                    require(state["computed"] + 32 == state["prompt_tokens"] and state["width"] == 32
                            and state["incoming"] == state["output_tokens"] ==
                            state["pending_steps"] == state["placeholders"] == 0,
                            "Unexpected prefill lane")
            if not prefill:
                check_schedule(state, WINDOW)
    except (ValueError, KeyError, TypeError):
        save(directory/"first-failure.json", dict(phase=phase, sequence=issue["seq"],
             width=call["width"], padded=call["padded"], replays=worker.get("target", {}).get("replays")))
        raise


def settings_for(settings, dest):
    """Rebuild from the verified parent. Neither the parent nor its plan is modified."""
    site = Path(settings["site"])
    require(settings["length"] == joint.LONG and settings["target"] == "bf16"
            and settings["sampler"] == "greedy" and settings["history_tokens"] == 262144
            and settings["argv"] == serve.mini_dspark_command("greedy", joint.LONG)
            and verified_site(site) == settings["site_sha256"], "Wrong long parent")
    argv = settings["argv"].copy()
    argv[argv.index("--max-model-len")+1] = str(WINDOW)
    changes = {}
    for name, patches in {
        "mini_kv_dspark.py": [
            ("LONG = 262144 + 512 + 256", f"LONG = {WINDOW}"),
            ("length not in (4096, LONG)", "length != LONG"),
            ("sampler not in SAMPLERS", 'sampler != "greedy"')],
        "dspark_observe.py": [
            ("        _instrument_scheduler(Scheduler, directory, start)",
             "        from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager\n"
             "        observe_cache(Scheduler, directory, DFlashSlidingWindowManager)\n"
             "        _instrument_scheduler(Scheduler, directory, start)"),
            ("    propose = worker.propose",
             "    from vllm.v1.worker.gpu.model_runner import GPUModelRunner\n"
             "    take_target = observe_target(GPUModelRunner)\n    propose = worker.propose"),
            ("        drafts = batch.num_draft_tokens_per_req",
             '        row["target"] = take_target(batch)\n        drafts = batch.num_draft_tokens_per_req')],
    }.items():
        path = "cdna2/"+name
        source = (site/path).read_text(encoding="utf8")
        for old, new in patches:
            require(source.count(old) == 1, "Unexpected diagnostic source")
            source = source.replace(old, new)
        if name == "dspark_observe.py":
            for function in (observe_target, retain_draft_history, observe_cache):
                source += "\n\n"+inspect.getsource(function)
        compile(source, path, "exec")
        changes[path] = source.encode()
    files = wheel_payload(site.parent, changes)
    write_wheel(site.parent, dest, files, diagnostic_only=True)
    require(all((dest/"site"/name).read_bytes() == value for name, value in files.items()), "Long site drift")
    return dict(settings, length=WINDOW, argv=argv, site=str(dest/"site"), diagnostic_only=True,
                site_sha256=verified_site(dest/"site"))


def run(driver, out, end, clock=time.time, *, chunk_probe=False):
    """One start, one cold fill. Never produce a Study summary or admit component work."""
    deadline = clock()+LIMITS["long"]
    if not math.isfinite(end) or deadline > end-RESERVE:
        raise TimeoutError("Insufficient long reserve")
    out.mkdir(parents=True)
    path = out/"diagnostic.json"
    status = dict(diagnostic_only=True, timing_eligible=False, complete=False, window=WINDOW,
                  synthetic=driver.synthetic)
    save(path, status)
    original = driver.plans
    try:
        with driver.limit(deadline):
            try:
                settings = settings_for(original["long"][BASE], out/"derived")
                if chunk_probe:
                    from scripts.mi210.chunk_sites import long_site
                    settings = long_site(settings, out/"instrumented")
                driver.plans = {"long": {BASE: settings}}
                driver.start(BASE, True, out/"server")
                result = driver.run("long", SEEDS["long"], out)
                validate_batches("long", result["batches"])
                warm = result["warm_512"]
                req, = warm["requests"]
                require(warm["clients"] == 1 and warm["expected_hits"] == 262144
                        and req["tokens"] == 256 and req["finish"] == "length"
                        and 0 < result["peak_hbm_bytes"] <= 64*2**30, "Incomplete long result")
                if clock() >= deadline:
                    raise TimeoutError("Long diagnostic expired")
                save(out/"result.private.json", result)
                status.update(site=settings["site_sha256"], result_sha256=digest(result))
            finally:
                driver.plans = original
                driver.close()
    except Exception as exc:
        from scripts.mini_trace import inspect_phase
        phase = f"measured-{driver.index-1}" if driver.index else "startup"
        status.update(error=type(exc).__name__, phase=phase)
        try:
            status["boundary"] = inspect_phase(out/"server", phase, WINDOW)
        except (ValueError, KeyError, OSError, TypeError, IndexError, AttributeError):
            pass
        save(path, status)
        raise
    status["complete"] = True
    save(path, status)
    return status

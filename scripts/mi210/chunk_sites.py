"""Generate diagnostic-only wheels from the validated Mini load / headroom parents."""
import argparse
import inspect
from pathlib import Path
from zipfile import ZipFile

from cdna2.fusion import replace
from cdna2.io import read, save, digest
from cdna2.runtime import verified_site
from scripts import mini_load_sites as sites, mini_headroom, mini_dspark_bench as bench
from scripts.dspark_pair import require
from scripts.prefill_stage import wheel_payload, write_wheel

ARMS = {"control": (), "only512": (512,), "only256": (256,), "both": (256, 512)}
OBSERVER = "cdna2/dspark_observe.py"
MOE = "cdna2_inkling/moe.py"


def observe_chunks(runner, directory):
    """Copied into the experimental worker. No device reads on the timing path."""
    import os
    import time
    from cdna2.io import append, read
    from cdna2 import dspark_observe as obs
    prepare = runner.prepare_inputs
    active = None
    mode = os.environ["CDNA2_CHUNK_MODE"]
    trace_count = 0

    def prepared(self, *args, **kwargs):
        nonlocal active, trace_count
        batch = prepare(self, *args, **kwargs)
        if active is not None:
            raise ValueError("Missing previous chunk")
        if len(batch.req_ids) != 1:
            return batch
        pos = int(batch.num_computed_tokens_np[0])
        length = int(batch.prefill_len_np[0])
        if pos >= length:
            return batch
        width = int(batch.num_scheduled_tokens[0])
        phase = read(directory/"draft-phase.json")["phase"]
        if not phase.startswith("measured-"):
            return batch
        capture = ((mode == "profile" and int(phase.split("-")[1]) >= 8)
                   or (mode == "long" and phase == "measured-3" and pos in (0, 131072, 258048)))
        profiler = None
        if capture:
            import torch
            trace_count += 1
            if trace_count > (3 if mode == "long" else 32):
                raise ValueError("Capture limit exceeded")
            profiler = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                         torch.profiler.ProfilerActivity.CUDA])
            profiler.start()
        obs.chunk_calls = []
        active = batch, profiler, dict(phase=phase, pos=pos, length=length, width=width,
                                       start=time.perf_counter())
        return batch

    def finish(batch):
        nonlocal active
        if active is None:
            return
        original, profiler, record = active
        if batch is not original:
            raise ValueError("Wrong chunk owner")
        record.update(end=time.perf_counter(), calls=obs.chunk_calls, captured=profiler is not None)
        obs.chunk_calls = None
        if profiler is not None:
            profiler.stop()
            path = directory/f"chunk-{record['phase']}-{record['pos']}.json"
            if path.exists():
                raise ValueError("Duplicate trace")
            profiler.export_chrome_trace(str(path))
        append(directory/"chunks.jsonl", record)
        active = None

    runner.prepare_inputs = prepared
    return finish


def queue_clock(cls, directory):
    import time
    from cdna2.io import append, digest
    original = cls.add_request

    def add(self, request, *args, **kwargs):
        result = original(self, request, *args, **kwargs)
        received = time.perf_counter()
        if request.num_prompt_tokens == 262176:
            append(directory/"queue.jsonl", dict(prompt=digest(list(request.prompt_token_ids)), queued=received))
        return result

    cls.add_request = add


def instrument(source, long):
    source = replace(source, "    propose = worker.propose",
                     "    from vllm.v1.worker.gpu.model_runner import GPUModelRunner\n"
                     "    finish_chunk = observe_chunks(GPUModelRunner, directory)\n    propose = worker.propose")
    source = replace(source, "        drafts = batch.num_draft_tokens_per_req",
                     "        finish_chunk(batch)\n        drafts = batch.num_draft_tokens_per_req")
    if long:
        key = "        _instrument_scheduler(Scheduler, directory, start)"
        source = replace(source, key, "        queue_clock(Scheduler, directory)\n"+key)
        key = '                    slots[-1]["prompt_sha256"] = digest(list(req.prompt_token_ids))'
        source = replace(source, key, key+'''
                    if req.num_prompt_tokens == 262176:
                        _write(directory/"admit.jsonl", dict(prompt=slots[-1]["prompt_sha256"],
                                                             admitted=time.perf_counter()))''')
    return source+"\nchunk_calls = None\n"+inspect.getsource(observe_chunks)+"\n"+inspect.getsource(queue_clock)


def projections(op):
    # Record only successful host launches. Validate symbols independently on traced runs.
    op = replace(op, "    return out\n\n\nfrom cdna2 import verifier_dispatch",
                 '''    if _obs.chunk_calls is not None:
        _obs.chunk_calls.append([rows, repeat, nv, kernel.fn.__name__])
    return out


from cdna2 import dspark_observe as _obs
from cdna2 import verifier_dispatch''')
    if "def _paired_mm(" in op:
        op = replace(op, "        return out\n    kernel = _prefill_next", '''        if _obs.chunk_calls is not None:
            _obs.chunk_calls.append([rows, repeat, nv, "_paired_mm"])
        return out
    kernel = _prefill_next''')
        op = replace(op, "    return width\n", '''    if _obs.chunk_calls is not None:
        _obs.chunk_calls.append([rows, 0, False, "_pair_plan"])
    return width
''')
    return op


def build(parent, dest, arm):
    long = arm == "long"
    site = parent/"site"
    def load(key):
        return (site/key).read_text(encoding="utf8")
    changes = {} if long else sites.changes(site, "prefill")
    if not long:
        changes[MOE] = replace(changes[MOE], "x.shape[0] in (256, 512)", f"x.shape[0] in {ARMS[arm]!r}")
    changes[sites.OPS] = projections(changes.get(sites.OPS, load(sites.OPS)))
    changes[OBSERVER] = instrument(load(OBSERVER), long)
    for name, code in changes.items():
        compile(code, name, "exec")
    files = wheel_payload(parent, {k: v.encode() for k, v in changes.items()})
    write_wheel(parent, dest, files, chunk_probe=arm, diagnostic_only=True)
    with ZipFile(dest/read(dest/"build.json")["wheel"]) as z:
        require(sorted(files) == sorted(z.namelist()) and
                all(z.read(k) == v == (dest/"site"/k).read_bytes() for k, v in files.items()), "Changed site")
    return verified_site(dest/"site")


def long_site(settings, dest):
    require(settings["length"] == mini_headroom.WINDOW and settings["diagnostic_only"] and
            verified_site(Path(settings["site"])) == settings["site_sha256"], "Wrong long site")
    identity = build(Path(settings["site"]).parent, dest, "long")
    return dict(settings, site=str(dest/"site"), site_sha256=identity, chunk_probe=True,
                env=dict(settings["env"], CDNA2_CHUNK_MODE="long"))


def prepare(builds, out):
    parents = sites.prepare(builds)
    out.mkdir(parents=True)
    arms = {arm: build(builds/"bf16", out/arm, arm) for arm in ARMS}
    settings = bench.settings_for(builds, parents, "bf16", "greedy", 262912)
    padded = mini_headroom.settings_for(settings, out/"padded")
    long = long_site(padded, out/"long")
    plan = dict(execution_authorized=False, parent=parents["bf16"], sites=arms,
                long_site=long["site_sha256"], order=[list(ARMS), list(reversed(ARMS))])
    save(out/"plan.json", plan)
    return digest(plan)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("builds", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(prepare(args.builds, args.output))

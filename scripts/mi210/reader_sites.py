"""Isolated Mini shared-prefix decode builds. Never edit the installed attention path."""
import argparse
import inspect
from pathlib import Path
from zipfile import ZipFile

from cdna2.fusion import replace
from cdna2.io import digest, read, save
from cdna2.runtime import verified_site
from scripts import mini_dspark_bench as bench, mini_headroom, mini_load_sites as sites, mini_reader
from scripts.dspark_pair import require
from scripts.prefetch_variants import section
from scripts.prefill_stage import wheel_payload, write_wheel

ADJACENT = ("adjacent", "q8adjacent", "q8local")
ARMS = ("control", "empty", "adjacent", "q8", "wide", "mfma16", *mini_reader.KQ, "q8adjacent", "q8local")
ATTN = "cdna2_inkling/ops/attention.py"
OBS = "cdna2/dspark_observe.py"


def eligible(window, max_seqlen_q, num_tokens, num_reqs, tiles, group, head_dim):
    # Static graph geometry only. Never assume that different owners share pages.
    return (window == -1 and max_seqlen_q == 8 and num_reqs in (1, 2, 3, 4)
            and num_tokens == 8*num_reqs and tiles >= 4096 and group == 3 and head_dim == 128)


def query_tile(arm):
    return 8 if arm in ("q8", "q8adjacent", "q8local") or arm in mini_reader.KQ else 16


def attention(op, arm):
    require(arm in ARMS, "Unknown reader build")
    # Give the selected reader a distinct trace symbol even on the control.
    name = "_reader_"+arm
    kernel = section(op, "_rel_attention_kernel").replace("def _rel_attention_kernel(", "def "+name+"(")
    if arm in ("mfma16", "q8local") or arm in mini_reader.KQ:
        kernel = mini_reader.specialize(kernel, kq=arm in mini_reader.KQ, specialize_pages=arm == "q8local")
        op = mini_reader.matrix_launch(op, mini_reader.KQ.get(arm, 16))
    if arm in ADJACENT:
        # Neighbouring requests can hit the same cached pages. Always use
        # the owner's table, including for private tails and cache misses.
        kernel = replace(kernel, "    kv_head = tl.program_id(1)\n    req = tl.program_id(2)",
                         "    kv_head = tl.program_id(2)\n    req = tl.program_id(0)")
        kernel = replace(kernel, "            split = tl.program_id(0) % step\n"
                         "            q0 = tl.program_id(0) // step * BLOCK_Q",
                         "            split = tl.program_id(1)\n            q0 = 0")
    op = replace(op, "    split = out is None or lse is None",
                 "    reader = _rel_attention_kernel\n    split = out is None or lse is None")
    anchor = "        out = q.new_zeros((tiles * num_tokens, *q.shape[1:]), dtype=torch.float32)"
    code = """        selected = eligible(window, max_seqlen_q, num_tokens, num_reqs, tiles, group, head_dim)
        if selected:
            reader = """+name+"\n"
    if query_tile(arm) == 8:
        code += "            block_m, block_q = 32, 8\n"
    if arm == "empty":
        # LSE stays initialized to -inf. The combiner only loads positive-weight parts.
        require("(w > 0.0)[:, None]" in section(op, "_split_combine_kernel")
                and 'lse = q.new_full((num_heads, tiles * num_tokens), -float("inf")' in op,
                "Review partial masks")
        code += "        allocate = q.new_empty if selected else q.new_zeros\n"
        anchor_new = anchor.replace("q.new_zeros", "allocate")
    else:
        anchor_new = anchor
    op = replace(op, anchor, code+anchor_new)
    if arm in ADJACENT:
        grid = "        grid = (triton.cdiv(max_seqlen_q, block_q) * num_splits, num_kv_heads, num_reqs)"
        op = replace(op, grid, grid+"\n        if selected:\n            grid = (num_reqs, num_splits, num_kv_heads)")
    return replace(op, "    _rel_attention_kernel[grid](", "    reader[grid](")+"\n"+inspect.getsource(eligible)+"\n"+kernel


def observe_readers(runner, directory):
    """Profile the fifth pure verification after timing has ended, once at each width."""
    import torch
    from cdna2.io import read, save
    prepare = runner.prepare_inputs
    counts = {}
    active = None

    def prepared(self, *args, **kwargs):
        nonlocal active
        batch = prepare(self, *args, **kwargs)
        if active is not None:
            raise ValueError("Unfinished reader trace")
        n = len(batch.req_ids)
        if n not in (1, 4) or any(int(batch.prefill_len_np[i]) != 262176
                or int(batch.num_computed_tokens_np[i]) < 262176
                or int(batch.num_scheduled_tokens[i]) != 8 for i in range(n)):
            return batch
        phase = read(directory/"draft-phase.json")["phase"]
        if phase == {1: "measured-20", 4: "measured-21"}[n]:
            counts[n] = counts.get(n, 0)+1
            if counts[n] == 5:
                profiler = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                             torch.profiler.ProfilerActivity.CUDA])
                profiler.start()
                active = batch, profiler, phase
        return batch

    def finish(batch, row):
        nonlocal active
        if active is None:
            return
        original, profiler, phase = active
        if batch is not original or row["phase"] != phase:
            raise ValueError("Trace ownership changed")
        profiler.stop()
        path = directory/(phase+"-trace.json")
        if path.exists():
            raise ValueError("Repeated reader profile")
        profiler.export_chrome_trace(str(path))
        save(directory/(phase+"-trace-step.json"), dict(seq=row["seq"], phase=phase))
        active = None

    runner.prepare_inputs = prepared
    return finish


def queue_clock(cls, directory, start):
    import time
    from cdna2.io import append, digest
    original = cls.add_request

    def add(self, request, *args, **kwargs):
        result = original(self, request, *args, **kwargs)
        queued = time.perf_counter()
        if request.num_prompt_tokens == 262176:
            append(directory/"queue.jsonl", dict(owner=digest([start, request.request_id]), queued=queued))
        return result

    cls.add_request = add


def instrument(op):
    op = replace(op, 'r"measured-(?:[3-9]|1[01])"', 'r"measured-(?:[3-9]|1[0-9]|2[01])"')
    for anchor, code in [
        ("        _instrument_scheduler(Scheduler, directory, start)", "        queue_clock(Scheduler, directory, start)"),
        ("            new = {r.req_id for r in step.scheduled_new_reqs}", "            admitted_at = time.perf_counter()"),
        ('                    slots[-1]["prompt_sha256"] = digest(list(req.prompt_token_ids))',
         '''                    if req.num_prompt_tokens == 262176:
                        _write(directory/"admit.jsonl", dict(owner=slots[-1]["owner_sha256"], admitted=admitted_at))'''),
        ("    propose = worker.propose", "    finish_reader = observe_readers(GPUModelRunner, directory)"),
        ("        _write(directory / WORKER, row)", "        finish_reader(batch, row)")]:
        op = replace(op, anchor, code+"\n"+anchor)
    return op+"\n"+inspect.getsource(queue_clock)+"\n"+inspect.getsource(observe_readers)


def build(parent, dest, arm):
    site = parent/"site"
    changes = {key: fn((site/key).read_text(encoding="utf8"))
               for key, fn in [(ATTN, lambda op: attention(op, arm)), (OBS, instrument)]}
    if arm == "wide":
        op = sites.changes(site, arm)[sites.OPS]
        marker = section(op, "_packed_mm").replace("def _packed_mm(", "def _wide_mm(")
        changes[sites.OPS] = replace(op, "        if rows in (192, 256):",
                                     "        if rows in (192, 256):\n            kernel = _wide_mm")+"\n"+marker
    for path, code in changes.items():
        compile(code, path, "exec")
    files = wheel_payload(parent, {k: v.encode() for k, v in changes.items()})
    write_wheel(parent, dest, files, diagnostic_only=True, reader_arm=arm)
    with ZipFile(dest/read(dest/"build.json")["wheel"]) as wheel:
        require(sorted(files) == sorted(wheel.namelist()) and
                all(wheel.read(k) == v == (dest/"site"/k).read_bytes() for k, v in files.items()), "Reader wheel drift")
    return verified_site(dest/"site")


def prepare(builds, out):
    parents = sites.prepare(builds)
    out.mkdir(parents=True)
    cfg = bench.settings_for(builds, parents, "bf16", "greedy", 262912)
    padded = mini_headroom.settings_for(cfg, out/"padded")
    plan = dict(execution_authorized=False, parent=parents["bf16"], padded=padded["site_sha256"],
                sites={a: build(out/"padded", out/a, a) for a in ARMS})
    save(out/"plan.json", plan)
    return digest(plan)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("builds", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print(prepare(args.builds, args.out))

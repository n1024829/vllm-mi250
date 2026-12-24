"""Fresh-process graph qualification. Run inside a single allocated, offline gfx90a container."""

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

from scripts.nano_c4_graph import check_batch
from vllm_cdna2.io import digest, read, save, sha
from vllm_cdna2.models.mistral5_nano import fusion, http_4k, performance, run_4k
from vllm_cdna2.models.mistral5_nano import nano_full as nf
from vllm_cdna2.models.mistral5_nano import qualification as q
from vllm_cdna2.models.mistral5_nano import qualification_worker as worker
from vllm_cdna2.models.mistral5_nano.nano_full import CASES, require

NAMES = ("english", "code", "french", "maths")
STAGES = ("first", "reverse", "http-four", "restore", "http-two")


def reset(engine, target):
    require(nf.clear_state(engine, target) == 72, "Incomplete cache reset")


def fingerprint(graph):
    """Match all final live recurrent rows and the last written sparse locations against solo."""
    import torch

    buf = graph.inputs
    signatures = [hashlib.sha256() for _ in range(buf.rows)]
    require(len(buf.pools) == 40, "Missing live pools")
    for layer, pool in sorted(buf.pools.items()):
        meta = buf.inputs[buf.groups[layer]]
        sparse = hasattr(meta, "slots")
        slots = (meta.slots if sparse else meta).tolist()
        require(len(slots) == len(set(slots)) == buf.rows, "Aliased write slots")
        for h, slot in zip(signatures, slots, strict=True):
            if sparse:
                page, offset = divmod(slot, pool.p)
                require(0 <= page < len(pool.cache), "Invalid page")
                values = (pool.keys[page, offset], pool.scales[page, offset], pool.kv[page, offset])
            else:
                require(0 < slot < len(pool[0]), "Invalid recurrent row")
                values = (pool[0][slot], pool[1][slot])
            for value in values:
                h.update(value.reshape(-1).contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return sorted(h.hexdigest() for h in signatures)


def drain_refill(engine, expected, names):
    """Cancel live peers, let the survivor decode, then admit three distinct requests."""
    live = {}
    finished = set()

    def add(name, tag):
        rid = f"{tag}-{name}"
        live[rid] = name
        engine.add_request(
            rid, {"prompt_token_ids": CASES[name][1].copy()}, worker.sampling(len(expected[name]["tokens"]))
        )

    def step():
        seen = {}
        for row in engine.step():
            require(row.request_id in live, "Unexpected or cancelled output")
            name = live[row.request_id]
            (out,) = row.outputs
            tokens = list(out.token_ids)
            require(
                list(row.prompt_token_ids) == CASES[name][1]
                and tokens == expected[name]["tokens"][: len(tokens)],
                "Refill isolation",
            )
            seen[row.request_id] = len(tokens)
            if row.finished:
                scores = [float(out.logprobs[i][v].logprob) for i, v in enumerate(tokens)]
                q.check_pair(dict(tokens=tokens, scores=scores, finish=out.finish_reason), expected[name])
                finished.add(live.pop(row.request_id))
        return seen

    for name in names:
        add(name, "start")
    for _ in range(32):
        seen = step()
        if len(live) == len(seen) == 4 and min(seen.values()) >= 4:
            break
    else:
        raise ValueError("Missing four live requests")
    keep = "start-english"
    cancelled = [k for k in live if k != keep]
    engine.abort_request(cancelled)
    for k in cancelled:
        del live[k]
    last = seen[keep]
    for _ in range(4):
        now = step()
        require(now.get(keep, 0) > last and keep in live, "Drain failed")
        last = now[keep]
    for name in reversed(names):
        if name != "english":
            add(name, "refill")
    overlap = False
    for _ in range(256):
        if not engine.has_unfinished_requests():
            break
        now = step()
        overlap |= len(now) == 4 and min(now.values()) > 0
    require(
        overlap and not live and not engine.has_unfinished_requests() and finished == set(names),
        "Refill failed",
    )
    return dict(cancelled=len(cancelled), completed=sorted(finished), overlap=overlap)


def accounting(target, torch, *, packed=True):
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    logical = 0
    storages = {}
    geometry = set()
    sparse_pages = []
    views = 0
    for layer in target.cache_layers.values():
        pool = layer.pool()
        for t in (pool.cache,) if hasattr(pool, "cache") else pool:
            # vLLM overlays sparse and recurrent groups in the same BLHNC
            # allocation. Tensor pointers can differ by a layer offset.
            storage = t.untyped_storage()
            key = (storage.device, storage.data_ptr())
            size = storage.nbytes()
            require(t.numel() > 0 and size > 0 and key[1] != 0, "Empty Nano cache storage")
            require(storages.setdefault(key, size) == size, "Inconsistent Nano cache storage")
            if hasattr(pool, "cache"):
                sparse_pages.append((t.storage_offset() * t.element_size(), t[0].numel() * t.element_size()))
            geometry.add((len(t), t.stride(0) * t.element_size()))
            logical += t.numel() * t.element_size()
            views += 1
    require(len(target.cache_layers) == 40 and views == 72, "Incomplete Nano cache accounting")
    backing = sum(storages.values())
    layout = {}
    if packed:
        # All target BLHNC groups overlay the same block sequence. The
        # worker rounds the *whole* backing once for ROCm registration.
        require(len(storages) == len(geometry) == 1, "Unexpected Nano cache layout")
        blocks, stride = geometry.pop()
        require(
            stride > 0 and backing == (blocks * stride + 4095) // 4096 * 4096,
            "Unexpected Nano allocation tail",
        )
        page = stride // 8
        require(
            stride % 8 == 0 and sorted(sparse_pages) == [(i * page, page) for i in range(8)],
            "Unexpected Nano sparse packing",
        )
        layout = dict(
            cache_blocks=blocks, cache_block_bytes=stride, cache_tail_bytes=backing - blocks * stride
        )
    allocated = torch.cuda.memory_allocated()
    current_reserved = torch.cuda.memory_reserved()
    peak = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    require(
        0 < backing <= allocated <= peak <= reserved <= total
        and allocated <= current_reserved <= reserved
        and 0 < free <= total,
        "Invalid memory accounting",
    )
    return dict(
        cache_bytes=logical,
        cache_storage_bytes=backing,
        cache_allocations=len(storages),
        **layout,
        peak_bytes=peak,
        peak_reserved=reserved,
        free_bytes=free,
        total_bytes=total,
        allocator_slack=current_reserved - allocated,
        transient_high_water=peak - allocated,
    )


def solo(engine, prompt, tag, cap, *, synthetic=False):
    row = nf.generate(engine, prompt, tag, worker.sampling(cap, ignore_eos=synthetic), cap=cap)
    q.check_pair(row, row)
    if synthetic:
        require(len(row["tokens"]) == cap and row["finish"] == "length", "Boundary truncated")
    return row


def mixed_batches(engine, target, expected, prompts, refs, reverse):
    """Keep three long-lived requests through each chunked synthetic prefill."""
    checks = {}
    for name, prompt in prompts.items():
        reset(engine, target)
        batch = {k: CASES[k][1] for k in NAMES[:3]}
        batch[name] = prompt
        if reverse:
            batch = dict(reversed(list(batch.items())))
        graph = target.decode_graph
        before = graph.body_replays[4], graph.head_replays[4]
        seen = worker.simultaneous(
            engine, batch, {**expected, name: refs[name]}, "mixed-" + name, limit_case=name
        )
        require(graph.body_replays[4] > before[0] and graph.head_replays[4] > before[1], "No mixed C4 replay")
        checks[name] = {k: digest(row["tokens"]) for k, row in seen.items()}
    return checks


def validate_graph(llm, target, original, expected, reverse):
    engine, graph = llm.llm_engine, target.decode_graph
    require(graph is not None and graph.max_rows == 4 and target.prefill, "Wrong graph")
    short = []
    states = []
    for cold in (True, False):
        reset(engine, target)
        short.append(check_batch(engine, graph, original, cold=cold))
        states.append(fingerprint(graph))
    independent = []
    for name in NAMES:
        reset(engine, target)
        q.check_pair(solo(engine, CASES[name][1], "solo-" + name, 8), original[name])
        require(graph.inputs.rows == 1, "Missing isolated replay")
        independent.extend(fingerprint(graph))
    require(all(result == sorted(independent) for result in states), "Cross-request state or page drift")
    names = NAMES[::-1] if reverse else NAMES
    for name, ref in expected.items():
        reset(engine, target)
        q.check_pair(solo(engine, CASES[name][1], "long-" + name, len(ref["tokens"])), ref)
    reset(engine, target)
    observed = worker.simultaneous(engine, {n: CASES[n][1] for n in names}, expected, "extended")
    reset(engine, target)
    counts = graph.body_replays.copy()
    refill = drain_refill(engine, expected, names)
    require(all(graph.body_replays[i] > counts[i] for i in (1, 4)), "Missing drain or refill replay")
    # First decode advances to 126 or 2046. Subsequent tokens cross the capacity boundary.
    mixed = {}
    refs = {}
    widths = []
    for length in (125, 2045, 4088):
        reset(engine, target)
        prompt = q.boundaries()[:length]
        name = f"width-{length}"
        graph.invalidate()
        before = graph.body_captures
        row = solo(engine, prompt, name, 8, synthetic=True)
        require(graph.body_captures - before >= (2 if length < 4088 else 1), "Missing width recapture")
        widths.append(graph.inputs.limit)
        mixed[name] = prompt
        refs[name] = row
    require(widths == [2048, 4096, 4096], "Unexpected graph widths")
    boundary = refs["width-4088"]
    require(digest(boundary["tokens"]) == performance.BOUNDARY_OUTPUT, "Changed 4K output")
    mixed_checks = mixed_batches(engine, target, expected, mixed, refs, reverse)
    reset(engine, target)
    require(graph.evictions and graph.head_captures > 1, "Missing graph lifecycle")
    chat = worker.text_check(llm, original)
    return dict(
        chat=chat,
        boundary=boundary,
        states=states[0],
        short=short,
        refill=refill,
        extended={k: digest(v["tokens"]) for k, v in observed.items()},
        widths=widths,
        mixed=mixed_checks,
        replays=graph.body_replays,
        heads=graph.head_replays,
        captures=graph.body_captures,
        head_captures=graph.head_captures,
        evictions=graph.evictions,
    )


def open_engine(model, slots):
    import torch
    from vllm import LLM
    from vllm.plugins import load_general_plugins

    worker.check_environment(torch)
    load_general_plugins()
    settings = q.settings(model, 0)
    settings["max_num_seqs"] = slots
    llm = LLM(**settings)
    (target,) = llm.apply_model(lambda m: m)
    require(llm.llm_engine.vllm_config.scheduler_config.max_num_seqs == slots, "Wrong admission limit")
    return llm, target, torch


def restore(llm, target, original):
    engine = llm.llm_engine
    reset(engine, target)
    require(target.decode_graph.max_rows == 1, "C4 still enabled")
    q.check_pair(solo(engine, CASES["english"][1], "restore", 8), original["english"])
    require(
        target.decode_graph.body_replays[1] and target.decode_graph.head_replays[1], "Missing rollback replay"
    )
    return dict(
        rollback=True,
        chat=worker.text_check(llm, original),
        boundary=worker.nf_generate_boundary(engine, "restore"),
    )


def configure(slots, mode="combined"):
    os.environ.update({k: v for k, v in run_4k.ENV.items() if k != "ROCR_VISIBLE_DEVICES"})
    os.environ.update(
        performance.flags(mode), VLLM_CDNA2_NANO_C4=str(int(slots == 4)), VLLM_CDNA2_NANO_FUSION="off"
    )


def inputs(args):
    run_4k.verify(args.kit, args.manifest)
    q.check_mount(args.model)
    original, expected, identity = q.inputs(args.kit, args.model, verify=True)
    require(identity["reference"] == performance.REFERENCE_SHA256, "Wrong extended oracle")
    return original, expected, identity


def campaign_policy(value, slots):
    if value == "off" or slots == 2:
        return {}
    choices = fusion.parse_policy(value)
    require(set(choices) == {1, 4}, "Campaign requires both the C1 and C4 writers")
    os.environ.update(VLLM_CDNA2_NANO_FUSION=value, VLLM_CDNA2_NANO_GRAPH_WRITER="1")
    return choices


def writer_dispatch(target, choices):
    graph = target.decode_graph
    require(graph.writers == choices and not any(target.fusion_calls.values()), "Wrong graph writer")
    for n in choices:
        counts = graph.writer_counts[n]
        require(
            counts["warmup"] >= counts["capture"] >= 72
            and counts["replay"] == 72 * graph.body_replays[n] > 0,
            "Missing graph writer dispatch",
        )
    return graph.writer_counts


def stage(args):
    name = args.stage
    slots = 2 if name in ("restore", "http-two") else 4
    configure(slots)
    choices = campaign_policy(args.writers, slots)
    original, expected, identity = inputs(args)
    if name.startswith("http"):
        control = "reverse" if slots == 4 else "restore"
        http_4k.smoke(
            args.model,
            args.kit,
            args.out,
            identity,
            control=control,
            qualification_slots=slots,
            output_name=name,
        )
        return
    llm, target, torch = open_engine(args.model, slots)
    report = (
        restore(llm, target, original)
        if slots == 2
        else validate_graph(llm, target, original, expected, name == "reverse")
    )
    report.update(
        writers={n: w.name for n, w in choices.items()},
        writer_dispatch=writer_dispatch(target, choices),
        memory=accounting(target, torch),
        device=torch.cuda.get_device_name(0),
        manifest=args.manifest,
    )
    save(args.out / name / "boundary.json", report.pop("boundary"))
    save(args.out / name / "result.json", report)


def parser(stages):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("kit", type=Path)
    p.add_argument("manifest")
    p.add_argument("out", type=Path)
    p.add_argument("--stage", choices=stages, help=argparse.SUPPRESS)
    return p


def launch(module, args, name):
    path = args.out / name
    path.mkdir()
    subprocess.run(
        [
            sys.executable,
            "-m",
            module,
            str(args.model),
            str(args.kit),
            args.manifest,
            str(args.out),
            "--stage",
            name,
            *(["--writers", args.writers] if hasattr(args, "writers") else []),
        ],
        check=True,
        timeout=3600,
    )
    return read(path / "result.json")


def run(args):
    args.out.mkdir(parents=True)
    reports = {}
    for name in STAGES:
        reports[name] = launch("scripts.nano_c4_campaign", args, name)
        if name == "reverse":
            for field in ("states", "extended", "widths", "mixed"):
                require(reports["first"][field] == reports[name][field], "Restart drift")
        if name.startswith("http"):
            require(
                reports[name]["stage"] == "complete" and reports[name]["recovery"], "Missing HTTP recovery"
            )
    require(reports["restore"]["rollback"], "Missing rollback")
    save(
        args.out / "summary.json",
        dict(
            passed=True,
            rollback=True,
            manifest=args.manifest,
            wheel=sha(next(args.kit.glob("*.whl"))),
            stages=list(reports),
            writer_policy=getattr(args, "writers", "off"),
        ),
    )


if __name__ == "__main__":
    p = parser(STAGES)
    p.add_argument("--writers", default="off", help="Optional graph policy, e.g. c1=b64w1,c4=b128w2")
    args = p.parse_args()
    stage(args) if args.stage else run(args)

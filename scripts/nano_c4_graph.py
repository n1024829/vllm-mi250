"""Check four concurrent Nano completions against the sealed oracle without timing."""

import argparse
import json
import os
from pathlib import Path

from vllm_cdna2.io import sha
from vllm_cdna2.models.mistral5_nano import nano_full as nf
from vllm_cdna2.models.mistral5_nano import performance, run_4k
from vllm_cdna2.models.mistral5_nano import qualification as q
from vllm_cdna2.models.mistral5_nano import qualification_worker as worker


def check_batch(engine, graph, expected, *, cold):
    names = ("english", "code", "french", "maths")
    prompts = {k: nf.CASES[k][1] for k in (names if cold else reversed(names))}
    nf.require(all(len(expected[k]["tokens"]) == nf.CAP for k in names), "Need four full references")
    before = graph.body_replays.copy(), graph.head_replays.copy()
    observed = worker.simultaneous(engine, prompts, expected, "cold" if cold else "warm")
    # One prefill token, one real warmup on a fresh engine, then replay every step.
    count = nf.CAP - 1 - int(cold)
    for start, end in zip(before, (graph.body_replays, graph.head_replays), strict=True):
        delta = {n: end[n] - start[n] for n in range(1, 5)}
        nf.require(delta == {1: 0, 2: 0, 3: 0, 4: count}, f"Wrong C4 replay counts {delta}")
    error = max(
        abs(a - b)
        for name in prompts
        for a, b in zip(observed[name]["scores"], expected[name]["scores"], strict=True)
    )
    return dict(order=list(prompts), body_replays=count, head_replays=count, max_error=error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("kit", type=Path)
    parser.add_argument("manifest_sha256")
    args = parser.parse_args()
    # Preserve Slurm's device assignment. The stock standalone launcher pins device zero.
    os.environ.update({k: v for k, v in run_4k.ENV.items() if k != "ROCR_VISIBLE_DEVICES"})
    os.environ.update(performance.flags("combined"), VLLM_CDNA2_NANO_C4="1", VLLM_CDNA2_NANO_FUSION="off")
    run_4k.verify(args.kit, args.manifest_sha256)
    original, _, identity = q.inputs(args.kit, args.model, verify=True)
    nf.require(identity["reference"] == performance.REFERENCE_SHA256, "Wrong extended oracle")
    q.check_mount(args.model)

    import torch
    from vllm import LLM
    from vllm.plugins import load_general_plugins

    worker.check_environment(torch)
    load_general_plugins()
    settings = q.settings(args.model, 0)
    settings["max_num_seqs"] = 4
    llm = LLM(**settings)
    (target,) = llm.apply_model(lambda m: m)
    graph = target.decode_graph
    nf.require(graph is not None and graph.max_rows == 4 and target.prefill, "Expected combined C4")
    passes = []
    for cold in (True, False):
        nf.require(nf.clear_state(llm.llm_engine, target) == 72, "Incomplete cache reset")
        passes.append(check_batch(llm.llm_engine, graph, original, cold=cold))
    torch.cuda.synchronize()
    (wheel,) = args.kit.glob("*.whl")
    print(
        json.dumps(
            dict(
                manifest=args.manifest_sha256,
                wheel=sha(wheel),
                device=torch.cuda.get_device_name(0),
                passes=passes,
                peak_bytes=torch.cuda.max_memory_allocated(),
            )
        )
    )


if __name__ == "__main__":
    main()

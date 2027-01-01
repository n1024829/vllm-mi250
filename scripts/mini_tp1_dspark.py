"""Private 4K TP1 screen for the official greedy Mini DSpark and the direct reader."""

import argparse
import os
from pathlib import Path

from scripts import mini_q8_quality as quality
from scripts.mini_q8_quality import require
from scripts.mini_sampler import check_positions
from tests.helpers import dspark_pair
from tests.helpers import mini_live as live
from tests.helpers.mini_live_4k import work
from vllm_cdna2 import runtime, serve
from vllm_cdna2.io import append, digest, read, rows, save
from vllm_cdna2.models.inkling2 import dspark
from vllm_cdna2.models.inkling2_mini import dspark_observe as obs
from vllm_cdna2.models.inkling2_mini import parity_check
from vllm_cdna2.models.mistral5_nano import mini_4k

CASES = ("first", "second", "third", "reuse")


def stage(root, reader):
    quality.stage(root, reader, direct=True)
    file = root / "src/vllm_cdna2/models/inkling2_mini/mini.py"
    source = file.read_text()
    hook = "from scripts.mini_native import install as install_quality"
    require(source.count(hook) == 1, "Unexpected private hook")
    file.write_text(source.replace(hook, "from scripts.mini_tp1_dspark import install as install_quality"))


def install(model, config, root):
    if root.name != "candidate":
        return
    import torch

    from scripts.mini_native import launch, receipts
    from scripts.mini_reader_device import identity
    from vllm_cdna2.models.inkling2.backend import attention

    identity()
    spec = config.speculative_config
    require(
        config.parallel_config.tensor_parallel_size == 1
        and not config.model_config.enforce_eager
        and not config.cache_config.enable_prefix_caching
        and spec is not None
        and spec.method == "dspark"
        and spec.num_speculative_tokens == 7,
        "Unexpected draft",
    )
    record = receipts(root)
    original = attention.rel_decode_attention
    prefill = attention.gated_rel_attention
    # Graph replay increments the first counter once per full-attention
    # visit. The second accumulates any nonfinite or bitwise disagreement.
    counters = torch.zeros(2, dtype=torch.int64, device="cuda")
    captured = set()

    def decode(q, k, v, bias, gate, sinks, out, **kw):
        original(q, k, v, bias, gate, sinks, out, **kw)
        if kw["is_local"] or len(q) != 8 or len(kw["cache_seqlens"]) != 1:
            return
        if not torch.cuda.is_current_stream_capturing():
            return
        candidate = torch.empty_like(out)
        pair = launch(q, k, v, bias, gate, sinks, candidate, kw)
        captured.add(tuple(record(pair)))
        different = (out.view(torch.int16) != candidate.view(torch.int16)).any()
        counters[0].add_(1)
        counters[1].add_(different | (~torch.isfinite(candidate)).any())
        out.copy_(candidate)

    def prompt(*args, **kw):
        # The next prefill drains the previous graph work. No device-to-host
        # reads during capture or replay and no counters on the draft path.
        if (
            kw["window"] == -1
            and kw["num_actual_tokens"] in (128, len(quality.FENCE))
            and not torch.cuda.is_current_stream_capturing()
        ):
            marker = read(root / "draft-phase.json")
            phase = marker["phase"]
            if phase in (*CASES, "fence") and phase not in seen:
                seen.add(phase)
                visits, errors = counters.tolist()
                append(
                    root / "replays.jsonl",
                    dict(
                        phase=phase,
                        visits=visits,
                        errors=errors,
                        codes=sorted(captured),
                        peak=torch.cuda.max_memory_allocated(),
                    ),
                )
                require(errors == 0, "Target graph disagreement")
        prefill(*args, **kw)

    seen = set()
    attention.rel_decode_attention = decode
    attention.gated_rel_attention = prompt


def target(root, items=None):
    trial = dict(mini_4k.trial(live.MODEL), max_seqs=1, chunk_budget=512)
    with serve.serving(trial, root) as dispatch:
        require(
            dispatch["method"] == "none" and dispatch["workers"][0]["site_sha256"] == runtime.site_hash(),
            "Target worker",
        )
        trace = serve.decode_consistency(root, list(range(2, 130)))
        require(not parity_check.scores(trace), "Target teacher or stream drift")
        if items is None:
            texts = (
                "Calculate the next sum and explain each step. ",
                "Write a short report on the weather. ",
                "Generate a sorted list in Python. ",
            )
            items = [serve.prompt_tokens(text * 40)[:128] for text in texts]
            items.append(items[0])
        require(all(len(x) == 128 for x in items), "Prompt geometry")
        keys = []
        for phase, tokens in zip(CASES, items, strict=True):
            stream = serve.stream_request(tokens, 64, phase, timeout=420)
            require(stream["status"] == "pass", "Incomplete target response")
            keys.append(digest([stream["output_token_ids"], stream["finish_reason"]]))
        save(root / "targets.json", keys)
        require(keys[0] == keys[-1], "Target slot reuse")
    return items, keys


def validate_replay(events, counts):
    require([e["phase"] for e in events] == [*CASES, "fence"], "Incomplete graph boundaries")
    for before, after, count in zip(events[:-1], events[1:], counts, strict=True):
        require(
            before["errors"] == after["errors"] == 0
            and before["codes"]
            and before["codes"] == after["codes"],
            "Unverified graph or changed dispatch",
        )
        require(
            count > 0 and after["visits"] - before["visits"] == count * 8,
            "Missing full attention graph replay",
        )


def verify(root, identity, items, keys):
    proofs = []
    counts = []
    with live.server(root, identity, sampler="greedy") as start:
        for phase, tokens, key in zip(CASES, items, keys, strict=True):
            result, proof = live.cohort(
                root, start, phase, [dict(input_ids=tokens, max_tokens=64)], 7, sampled=False
            )
            check_positions(root, phase, 1)
            require(
                digest([result[0]["output_token_ids"], result[0]["finish"]]) == key,
                "DSpark changed target IDs or stop",
            )
            (history,) = work(root, proof).values()
            proofs.append(dict(signature=live.signature(proof), history=history))
            schedule = rows(root / obs.WORKER)
            counts.append(
                sum(
                    1
                    for row in schedule
                    if row["phase"] == phase and len(row["slots"]) == 1 and row["slots"][0]["incoming"] == 7
                )
            )
            save(root / "proofs.json", proofs)
        dspark_pair.mark(root, start, "fence")
        result = serve.stream_request(quality.FENCE, 1, "fence")
        require(result["status"] == "pass", "Missing final prefill")
        obs.wait_for_returns(root, "fence", native_size=1)
        if root.name == "candidate":
            validate_replay(rows(root / "replays.jsonl"), counts)
    require(proofs[0] == proofs[-1], "Slot reuse changed accepted history")
    rejected = sum(k < 7 for p in proofs for k in p["history"][:-1])
    require(rejected > 0, "No nonterminal rejection")
    return dict(proofs=proofs, steps=counts, nonterminal_rejections=rejected)


def run(root):
    require(os.environ["SLURM_JOB_PARTITION"] == "MI210", "MI210 only")
    root.mkdir()
    identity = mini_4k.check(live.MODEL)
    lock = dspark.verify_draft(live.MODEL)
    save(
        root / "identity.json",
        dict(
            build=runtime.build_identity(),
            checkpoint=identity,
            revision=dspark.REVISION,
            draft=lock["sha256"],
        ),
    )
    items, keys = target(root / "before")
    print("Target outputs verified", flush=True)
    baseline = verify(root / "native", identity, items, keys)
    print("Native DSpark verified", flush=True)
    candidate = verify(root / "candidate", identity, items, keys)
    require(candidate == baseline, "Verification history changed")
    print("Direct DSpark verified", flush=True)
    require(target(root / "restored", items)[1] == keys, "Target rollback drift")
    save(root / "summary.json", candidate)
    print("DSpark and target rollback complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage", "run"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.action == "stage":
        stage(args.root, args.root / "src/vllm_cdna2/models/inkling2_mini/q8_reader.py")
    else:
        run(args.root)

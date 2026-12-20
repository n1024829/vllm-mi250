"""Short, single-user Nano measurements on an already verified TP1 engine.

These functions use the same request loop and capture checks as the MI210
study. The caller owns model loading, the independent reference, the ordered
target context and the outer job timeout. Never run in a shared process.
"""

from contextlib import nullcontext
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch

from vllm_cdna2.io import digest, save
from vllm_cdna2.models.mistral5_nano import nano_full as nf
from vllm_cdna2.models.mistral5_nano.nano_full import CASES, clear_state, require


def measure(engine, target, params, tag, path, names=("english", "code"), cap=64):
    require(
        8 < cap <= 128 and target.model.observer is None and not target.draft,
        "Expected a clean target without tracing",
    )
    records = []
    for name in names:
        prompt = CASES[name][1]
        require(len(prompt) + cap <= 128, "Expected a short request")
        reference = None
        for trial in range(3):
            require(clear_state(engine, target) == 72, "Missing verified cache")
            request = f"{tag}-long-{name}-{trial}"
            sampling = params.clone()
            sampling.max_tokens = cap
            sampling.logprobs = None
            tokens, times, finish = [], [], None
            torch.cuda.synchronize()
            start = perf_counter()
            engine.add_request(request, {"prompt_token_ids": prompt.copy()}, sampling)
            while engine.has_unfinished_requests():
                for row in engine.step():
                    now = perf_counter()
                    require(
                        row.request_id == request and list(row.prompt_token_ids) == prompt,
                        "Unexpected request",
                    )
                    (out,) = row.outputs
                    ids = list(out.token_ids)
                    require(
                        ids[: len(tokens)] == tokens and len(ids) <= len(tokens) + 1,
                        "Unexpected token history",
                    )
                    if len(ids) > len(tokens):
                        times.append(now - start)
                        tokens = ids
                    if row.finished:
                        finish = out.finish_reason
            torch.cuda.synchronize()
            elapsed = perf_counter() - start
            require(
                0 < len(tokens) <= cap and all(0 <= i < 262144 for i in tokens) and 2 not in tokens[:-1],
                "Invalid completion",
            )
            require(
                (finish == "stop" and tokens[-1] == 2) or (finish == "length" and len(tokens) == cap),
                "Unexpected stop",
            )
            if reference is not None:
                require(reference == (tokens, finish), "Repeat drift")
            reference = tokens, finish
            rates = [(b - a) * 1000 for a, b in zip(times, times[1:])]
            record = dict(
                case=name,
                trial=trial,
                tokens=len(tokens),
                finish=finish,
                digest=digest(tokens),
                ttft=times[0],
                elapsed=elapsed,
                decode_tps=(len(tokens) - 1) / (times[-1] - times[0]) if rates else None,
                median_ms=median(rates) if rates else None,
                intervals_ms=rates,
            )
            records.append(record)
            save(path / "decode.json", dict(trials=records, cap=cap, diagnostic_only=True, logprobs=False))
            print(tag, name, trial, len(tokens), finish, record["decode_tps"], flush=True)
    return records


def compare_graph(engine, target, params, expected, out):
    from vllm_cdna2.models.mistral5_nano.ordered_graph import replay

    out.mkdir()
    results = {"diagnostic_only": True, "verified": False}
    ref = {}
    hidden = {}
    for tag in ["eager", "graph"]:
        results[tag] = {}
        ctx = nullcontext() if tag == "eager" else replay(target)
        with ctx as pair:
            for name, (_, prompt) in nf.CASES.items():
                require(nf.clear_state(engine, target) == 72, "Uncleared state")
                captures = []
                fn = target.compute_logits

                def capture(x):
                    captures.append(x.detach().clone())
                    return fn(x)

                with patch.object(target, "compute_logits", capture):
                    row = nf.generate(engine, prompt, tag + "-check-" + name, params.clone())
                require(len(captures) == len(row["tokens"]), "Head calls")
                values = torch.cat(captures).contiguous()
                if tag == "eager":
                    ref[name] = row
                    hidden[name] = values
                else:
                    row["hidden_mismatches"] = int(
                        (values.view(torch.int16) != hidden[name].view(torch.int16)).sum()
                    )
                results[tag][name] = row
                save(out / "comparison.json", results)
                if tag == "graph":
                    require(
                        row["hidden_mismatches"] == 0
                        and all(row[k] == ref[name][k] for k in ("tokens", "finish", "scores", "top_two")),
                        "Graph drift: " + name,
                    )
                print(tag, name, len(captures), flush=True)
            if tag == "graph":
                body, head = pair
                results["replays"] = [body.calls, head.calls]
                require(
                    body.calls == sum(len(r["tokens"]) - 1 for r in ref.values())
                    and head.calls == body.calls + 5,
                    "Missing graph replay",
                )
                nf.compare(ref, ref)
                try:
                    nf.compare(ref, expected)
                    results["matches_reference"] = True
                except ValueError as exc:
                    results["matches_reference"] = False
                    results["reference_failure"] = str(exc)
                results["verified"] = True
                save(out / "comparison.json", results)
                results["rates"] = []
                for trial in range(4):
                    require(nf.clear_state(engine, target) == 72, "Uncleared trial")
                    row = nf.generate(
                        engine, nf.CASES["english"][1], tag + "-trial-" + str(trial), params.clone()
                    )
                    require(
                        all(row[k] == ref["english"][k] for k in ("tokens", "finish", "scores", "top_two")),
                        "Graph trial drift",
                    )
                    results["rates"].append(row["decode_tps"])
                save(out / "comparison.json", results)
                print("graph rates", results["rates"], flush=True)
                measure(engine, target, params, "graph", out)
                results["final_replays"] = [body.calls, head.calls]
                save(out / "comparison.json", results)

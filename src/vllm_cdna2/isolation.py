"""Fixed HTTP request order and input geometry. Engine scheduling is a separate observation."""

import argparse
import math
from pathlib import Path

from vllm_cdna2.io import read, save

LENGTHS = (65, 511, 512, 513, 1023, 1024, 1025, 2047, 2048, 2049)
GEOMETRIES = (
    [(n, n) for n in LENGTHS] + [(65, n) for n in (512, 1024, 2048)] + [(n, 65) for n in (512, 1024, 2048)]
)


def seeds(encode):
    return (
        encode(" The patient heron waited by the river."),
        encode(" A copper train climbed a snowy mountain."),
    )


def inputs(alpha, beta, geometry):
    def fill(seed, length):
        if not seed or length < 2 or length > 4095:
            raise ValueError("Invalid isolation token seed or context")
        return (seed * math.ceil(length / len(seed)))[:length]

    left, right = geometry
    a, b = fill(alpha, left), fill(beta, left)
    c, d = fill(alpha, right), fill(beta, right)
    if a == b or c == d:
        raise ValueError("Isolation partners must differ")
    return {"A": [a], "B": [b], "AA": [a, c], "BB": [b, d], "AB": [a, d], "BA": [b, c]}


# Each tuple compares the same token sequence in the same logical slot.
PAIRS = (("AA", "AB", 0), ("AA", "BA", 1), ("BB", "BA", 0), ("BB", "AB", 1))
GREEDY_TOKENS = 16


def compare_continuations(case, expected, observed):
    if expected["prompt_token_ids"] != observed["prompt_token_ids"]:
        raise ValueError("Greedy comparison target changed")
    if not expected["token_ids"] or any(
        not math.isfinite(lp) for row in (expected, observed) for lp in row["logprobs"]
    ):
        raise ValueError("Missing or non-finite greedy evidence")
    position = None
    max_difference = 0.0
    for i, (a, b, lp_a, lp_b) in enumerate(
        zip(
            expected["token_ids"],
            observed["token_ids"],
            expected["logprobs"],
            observed["logprobs"],
            strict=True,
        ),
        1,
    ):
        if a != b:
            position = position or i
            break  # Subsequent scores now condition on different prefixes.
        delta = abs(lp_a - lp_b)
        max_difference = max(max_difference, delta)
        if delta >= 0.10 and position is None:
            position = i
    return {
        "stage": "greedy_isolation",
        "case": case,
        "position": position,
        "expected": expected,
        "observed": observed,
        "max_difference": max_difference,
        "tolerance": 0.10,
        "verdict": "failed" if position is not None else "pass",
    }


def greedy_checks(generate, target, partner, first_request=None):
    """Each generate call waits for the entire non-streaming completion."""
    if first_request is not None:
        generate([partner])
    (solo,) = generate([target])
    if first_request is not None:
        yield compare_continuations("A-first-vs-after-B", first_request, solo)
    for case, batch, slot in (("A-vs-AB", [target, partner], 0), ("A-vs-BA", [partner, target], 1)):
        yield compare_continuations(case, solo, generate(batch)[slot])


def measure(teacher, prompts, repetition, state):
    scores = {}
    for name, batch in prompts.items():
        scores[name] = teacher(batch)
        for ids, values in zip(batch, scores[name], strict=True):
            if len(values) != len(ids) - 1 or any(not math.isfinite(x) for x in values):
                raise ValueError(f"Incomplete teacher evidence for {name}")
    geometry = list(map(len, prompts["AB"]))
    for before, after, slot in (*PAIRS, ("A", "AA", 0), ("B", "BB", 0)):
        ref, actual = scores[before][slot], scores[after][slot]
        if prompts[before][slot] != prompts[after][slot]:
            raise ValueError("Changed target sequence")
        delta = [abs(a - b) for a, b in zip(ref, actual, strict=True)]
        first = next((i for i, d in enumerate(delta, 1) if d >= 0.10), None)
        same = len(before) == 2
        yield {
            "stage": "isolation" if same else "geometry",
            "case": f"{before}-{after}-slot{slot}",
            "geometry": geometry,
            "repetition": repetition,
            "state": state,
            "slot": slot,
            "reference_id": "same-runtime-teacher-forced",
            "position": first,
            "max_difference": max(delta),
            "tolerance": 0.10,
            "verdict": "failed" if first else "pass",
            **({"expected": ref, "observed": actual} if first else {}),
        }


def matrix(teacher, alpha, beta, directory, *, geometries=GEOMETRIES, repetitions=3, greedy_setup=None):
    history = []
    for rep in range(repetitions):
        for geometry in geometries:
            prompts = inputs(alpha, beta, geometry)
            history.append([rep, list(geometry)])
            state = "cold-engine" if len(history) == 1 and greedy_setup is None else "warm-engine"
            for row in measure(teacher, prompts, rep, state):
                if row["verdict"] == "failed":
                    witness = directory / "first-failure.json"
                    if not witness.exists():
                        save(
                            witness,
                            {
                                "schema_version": 2,
                                "alpha": alpha,
                                "beta": beta,
                                "greedy_setup": greedy_setup,
                                "history": history,
                                "prompts": prompts,
                                "failure": row,
                                "replay": "python3 -m vllm_cdna2.isolation first-failure.json",
                            },
                        )
                    yield row
                    return
                yield row


def replay(path, teacher, generate=None):
    witness = read(path)
    if witness.get("greedy_setup") is not None:
        if generate is None:
            from vllm_cdna2.serve import greedy_batch as generate
        for row in greedy_checks(generate, **witness["greedy_setup"]):
            if row["verdict"] == "failed":
                return row
            if (
                row["case"] == witness["failure"]["case"]
                and witness["failure"]["stage"] == "greedy_isolation"
            ):
                return None
    for i, (rep, shape) in enumerate(witness["history"]):
        prompts = inputs(witness["alpha"], witness["beta"], shape)
        if i == len(witness["history"]) - 1 and prompts != witness["prompts"]:
            raise ValueError("Replay history differs from the failing input")
        for row in measure(teacher, prompts, rep, "replay"):
            if row["verdict"] == "failed":
                return row
    return None


def in_process_teacher(engine, params, prompts):
    outputs = engine.generate([{"prompt_token_ids": ids} for ids in prompts], params, use_tqdm=False)
    result = []
    for ids, output in zip(prompts, outputs, strict=True):
        mappings = output.prompt_logprobs
        if (
            list(output.prompt_token_ids) != ids
            or not mappings
            or mappings[0] is not None
            or len(mappings) != len(ids)
        ):
            raise ValueError("Missing in-process target positions")
        result.append([entry[token].logprob for token, entry in zip(ids[1:], mappings[1:], strict=True)])
    return result


def offline_diagnostic(trial, output):
    """Separate eager process with no HTTP frontend. No timings are collected."""
    import os
    from functools import partial

    from vllm import LLM, SamplingParams

    from vllm_cdna2.io import append
    from vllm_cdna2.models.inkling2.precision import expert_formats
    from vllm_cdna2.runtime import check_version
    from vllm_cdna2.serve import worker_evidence

    os.environ["VLLM_CDNA2_EVIDENCE_DIR"] = str(output.resolve())
    engine = LLM(
        model="/model",
        tokenizer_mode="inkling",
        model_impl="vllm",
        dtype="bfloat16",
        enforce_eager=True,
        distributed_executor_backend="uni",
        enable_prefix_caching=False,
        enable_extensible_kv_cache=False,
        max_model_len=4096,
        max_num_batched_tokens=512,
        max_num_seqs=16,
        limit_mm_per_prompt={"image": 0},
        disable_custom_all_reduce=True,
    )
    formats = expert_formats(read("/model/hf_quant_config.json"), 24)
    save(
        output / "dispatch.json",
        {"workers": worker_evidence(trial, output, formats, check_version()), "process_mode": "in-process"},
    )
    tokenizer = engine.get_tokenizer()
    teacher = partial(
        in_process_teacher, engine, SamplingParams(temperature=0, seed=7, max_tokens=1, prompt_logprobs=8)
    )
    alpha, beta = seeds(lambda text: tokenizer.encode(text, add_special_tokens=False))
    for row in matrix(
        teacher, alpha, beta, output, geometries=[(65, 65)] if trial.get("screen") else GEOMETRIES
    ):
        append(output / "accuracy.jsonl", row)
        if row["verdict"] != "pass":
            return {"verdict": "failed", "isolation_failed": row["stage"] == "isolation"}
    return {"verdict": "diagnostic", "coverage": "in-process logical isolation only"}


if __name__ == "__main__":
    from vllm_cdna2.serve import teacher

    parser = argparse.ArgumentParser(description="Replay against an already running fresh loopback engine")
    parser.add_argument("failure", type=Path)
    failure = replay(parser.parse_args().failure, teacher)
    print(failure or "Divergence did not recur")
    raise SystemExit(int(failure is not None))

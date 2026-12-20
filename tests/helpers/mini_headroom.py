from tests.helpers.dspark_pair import require
from vllm_cdna2.io import digest, save
from vllm_cdna2.models.inkling2_mini import mini_kv_dspark as joint

WINDOW = joint.LONG + 16


def save_outputs(directory, phase, result, seed):
    """Hash the entire committed response before graph classification can fail."""
    requests = [
        dict(
            prompt=digest(r["prompt_token_ids"]),
            output=digest(r["output_token_ids"]),
            tokens=r["completion_tokens"],
            finish=r["finish"],
        )
        for r in result
    ]
    save(directory / (phase + "-outputs.json"), dict(seed=seed, requests=requests))


def check_target(call, worker):
    target = worker.get("target")
    require(
        target
        and target["mode"] in ("FULL", "NONE", "PIECEWISE")
        and target["padded"] == call["padded"]
        and type(target["replays"]) is int
        and target["replays"] == int(target["mode"] == "FULL"),
        "Missing or invalid target receipt",
    )
    if not call["has_prefill"]:
        require(
            target["mode"] == "FULL" and target["padded"] == call["width"], "Target fallback or padded decode"
        )


def check_schedule(slot, window):
    left = slot["max_tokens"] - slot["output_tokens"]
    pending, steps = slot["placeholders"], slot["pending_steps"]
    require(
        0 <= pending <= 8
        and steps == int(pending > 0)
        and left > steps
        and slot["computed"] == slot["prompt_tokens"] + slot["output_tokens"] + pending - 1
        and slot["width"] == 8
        and slot["incoming"] == 7
        and window - slot["computed"] - 1 >= 8,
        "Invalid pending state or clipped decode",
    )


def check_step(directory, phase, issue, call, worker):
    try:
        check_target(call, worker)
        states = {s["owner_sha256"]: s for s in issue["slots"]}
        mixed = call["has_prefill"] and not all(call["is_prefilling"])
        if mixed:
            # The four HTTP requests can enter on different scheduler steps.
            # FULL_DECODE_ONLY has no target graph for 32-row admissions
            # alongside eight-row decode lanes. Never credit this as FULL.
            require(
                len(states) == len(worker["slots"])
                and 2 <= len(states) <= 4
                and call["decode_graph_eligible"] is False
                and call["requested_steps"] == 7
                and call["width"] == call["padded"] == sum(s["width"] for s in states.values()) <= 168
                and worker["target"]["mode"] == "NONE"
                and worker["execution"] == "decode-graph"
                and worker["replays"] == 1
                and worker["graph_reqs"] == len(states),
                "Mixed prefill without verified admission geometry",
            )
        for slot, prefill in zip(worker["slots"], call["is_prefilling"], strict=True):
            state = states[slot["owner_sha256"]]
            if mixed:
                require(
                    state["admitted"] is prefill and state["prompt_tokens"] in (32, 16416, 262176),
                    "Mixed prefill outside the four-reader workload",
                )
                if prefill:
                    require(
                        state["computed"] + 32 == state["prompt_tokens"]
                        and state["width"] == 32
                        and state["incoming"]
                        == state["output_tokens"]
                        == state["pending_steps"]
                        == state["placeholders"]
                        == 0,
                        "Unexpected prefill lane",
                    )
            if not prefill:
                check_schedule(state, WINDOW)
    except (ValueError, KeyError, TypeError):
        save(
            directory / "first-failure.json",
            dict(
                phase=phase,
                sequence=issue["seq"],
                width=call["width"],
                padded=call["padded"],
                replays=worker.get("target", {}).get("replays"),
            ),
        )
        raise

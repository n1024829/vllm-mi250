"""Fixed Mini applications and per-request work accounting for the two 4K studies."""

from tests.helpers.dspark_pair import require
from vllm_cdna2.catalog import DATA
from vllm_cdna2.io import digest, read, rows
from vllm_cdna2.models.inkling2_mini import dspark_observe as obs

# dspark_workloads.render(..., held_out=True) with the original tokenizer and locked vLLM.
RENDERED = "21369893aa602862d89115e559178623db46f30e15b7887dca2c796e88ac9fa1"


def applications(path):
    records = read(path)
    require(digest(records) == RENDERED, "Expected all twelve locked Mini applications")
    return [records[r["name"]] for r in read(DATA / "dspark-workloads.json")]


def groups(items, clients):
    require(clients in (1, 2, 4) and len(items) % clients == 0, "Incomplete cohort")
    return [items[i : i + clients] for i in range(0, len(items), clients)]


def histories(events):
    """Keep the verification order within each owner independent of HTTP arrival order."""
    names = {}
    result = {}
    for event in events:
        for slot in event["slots"]:
            owner = slot["owner_sha256"]
            if not event["returned"]:
                if slot["admitted"]:
                    require(owner not in names, "Duplicate admission")
                    names[owner] = slot["prompt_sha256"]
                    result[names[owner]] = []
                continue
            if slot["retired"] or not slot["verified"]:
                continue
            require(
                slot["proposed"] == slot["verified"] == 7 and 1 <= slot["sampled"] <= 8,
                "Clipped verification",
            )
            result[names[owner]].append(slot["sampled"] - 1)
    require(
        result and len(names) == len(result) and all(result.values()), "No complete per-owner verification"
    )
    return result


def work(directory, proof):
    events = [r for r in rows(directory / obs.SCHEDULE) if r["phase"] == proof["phase"]]
    counts = histories(events)
    require(set(counts) == {r["prompt"] for r in proof["requests"]}, "Wrong verification owners")
    return counts

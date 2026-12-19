"""Offline, isolated 4K greedy Mini wheels. No changes to installed or serving profiles."""
import argparse
import json
from pathlib import Path

from scripts import mini_load_sites as load
from scripts.dspark_pair import require

SCHEDULE = [(1, 2, 7), (3, 4, 4)]
POLICIES = {"bf16": None, "trim4": [(1, 4, 4)], "batch": SCHEDULE}
DRAFT_ROWS = (8, 16, 24, 32)
DISPATCH = "cdna2/verifier_dispatch.py"


def widths(arm):
    if arm == "bf16":
        return DRAFT_ROWS
    require(arm in POLICIES, "Unknown batch experiment")
    # After a shrink even one survivor may still have the preceding four guesses.
    return (5, 10, 15, 20) + ((8, 16) if arm == "batch" else ())


def table(arm):
    return dict(expert={f"{n}/nvfp4": "packed_both" for n in widths(arm)}, linear={})


def settings(builds, sites, arm):
    cfg = load.settings(builds, sites, "bf16")
    cfg.update(arm=arm, site=(builds/arm/"site").as_posix(), site_sha256=sites[arm],
               sampling=dict(cfg["sampling"], temperature=0.), grouped=False)
    if policy := POLICIES[arm]:
        cfg["batch_policy"] = [list(row) for row in policy]
        argv = cfg["argv"]
        index = argv.index("--speculative-config")+1
        spec = json.loads(argv[index])
        spec["num_speculative_tokens_per_batch_size"] = policy
        argv[index] = json.dumps(spec)
        # In 0.35 split decode grids cap the draft at the largest target (20).
        # Use the shared token grid to reserve all four eight-row draft graphs.
        argv[argv.index("--compilation-config")+1] = json.dumps(dict(
            mode=0, cudagraph_mode="FULL_DECODE_ONLY",
            cudagraph_capture_sizes=sorted(set(widths(arm)) | set(DRAFT_ROWS))))
    return cfg


def changes(site, arm):
    policy = POLICIES[arm]
    require(policy, "Expected a scheduled child wheel")
    def source(key):
        return (site/key).read_text(encoding="utf8")
    replace = load.replace
    joint = replace(source(load.JOINT), "WIDTHS = (8, 16, 24, 32)", f"WIDTHS = {widths(arm)!r}")
    joint = replace(joint, "or mini_width.schedule(spec) is not None",
                    f'or direct(spec) or sampler != "greedy" or mini_width.schedule(spec) != {policy!r}')
    joint = replace(joint, "with fixed width", f"with {arm} schedule")
    joint = replace(joint, "length not in (4096, LONG)", "length != 4096")
    # The sets of 5*n and 8*n never collide for n<=4. Still require the actual
    # per-request metadata of every layer, including on the first shrinking step.
    dispatch = replace(source(DISPATCH), "    found = False",
                       "    query = 5 if tokens in (5, 10, 15, 20) else 8\n    found = False")
    dispatch = replace(dispatch, '"max_query_len", None) != 8', '"max_query_len", None) != query')
    dispatch = dispatch.replace("tokens // 8", "tokens // query")
    op = replace(source(load.OPS), repr(json.loads(json.dumps(table("bf16"), sort_keys=True))),
                 repr(table(arm)))
    return {load.JOINT: joint, DISPATCH: dispatch, load.OPS: op}


def prepare(builds, *, create=False):
    return load.packed_sites(builds, ("trim4", "batch"), changes, table, create=create)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("builds", type=Path)
    cli.add_argument("--create", action="store_true")
    args = cli.parse_args()
    print(prepare(args.builds, create=args.create))

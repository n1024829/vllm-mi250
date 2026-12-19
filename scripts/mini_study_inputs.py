"""Prepare private Mini study inputs on the desktop. No server or network access."""
import argparse
from pathlib import Path
import runpy

from cdna2 import dspark, serve
from cdna2.io import digest, read, save, sha
from cdna2.models import ROOT, checkpoint_check
from cdna2.runtime import source_dir
from scripts.dspark_pair import CASES_SHA, INPUT_SHA, require
from scripts.mi210.long_cache import NEEDLES, build_encoded

CHECKS = "3afc9efc6cb0b945d9f2e6a500dc104a1ded04c422db94a8b327e403c6613648"


def prepare(native, checks, checkpoint, draft, upstream):
    from scripts.mini_pinned import Frontend
    from tokenizers import Tokenizer

    require(__debug__ and sha(native) == INPUT_SHA and digest(read(native)) == CASES_SHA
            and sha(checks) == CHECKS, "Changed native or fixed-prefix inputs")
    require(not checkpoint_check(checkpoint, hash_weights=True), "Mini checkpoint mismatch")
    dspark.verify_draft(draft)
    tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    fixed = {name: dict(ids=ids, start=start) for name, ids, start, *_ in
             runpy.run_path(str(checks))["tokens"](tokenizer)}
    require(len(fixed) == 15 and sum(len(x["ids"])-1 for x in fixed.values()) == 230
            and sum(len(x["ids"])-x["start"] for x in fixed.values()) == 39, "Unexpected score set")
    frontend = Frontend(upstream, checkpoint)
    enc = frontend._inkling_tokenizer
    history, needles = build_encoded(enc, frontend.v.render_inkling2_messages, serve.MINI_256K)
    # Distinct first IDs prevent accidental reuse beyond the shared boundary.
    turns = []
    used = {v[0] for v in needles.values()}
    for letter in "BDEFGHIKLMNOPQRS":
        prefix = enc.encode_text(letter + ". ")
        require(prefix[0] not in used, "Colliding timed suffix")
        used.add(prefix[0])
        size = 512 if not turns else 32
        branch = list(needles.values())[len(turns) % len(NEEDLES)]
        turns.append(prefix + branch[-(size-len(prefix)):])
    return dict(cases=read(native), fixed=fixed, history=history, needles=needles, turns=turns)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--native", type=Path, default=ROOT/"runs/mi210-native-20261214/inputs.private.json")
    cli.add_argument("--checks", type=Path, default=ROOT/"runs/kv-cpu-pilot/checks.py")
    args = cli.parse_args()
    require(not args.output.exists() and args.output.name == "inputs.private.json", "Fresh private path required")
    data = prepare(args.native, args.checks, ROOT/"staging/mini-fcd43a4", ROOT/"staging/dspark-mini-mtp",
                   source_dir(ROOT / "staging"))
    save(args.output, data)
    print(digest(data))

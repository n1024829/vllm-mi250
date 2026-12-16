"""Separate higher-cap development cases and redacted completion checks."""
import argparse
import json
from pathlib import Path
import re

from cdna2.io import digest, read, save, sha
from cdna2.mini_frames import CALL, END, EOS, TEXT
from cdna2.models import ROOT
from scripts.dspark_pair import frame, require
from scripts.mi210.native import inputs


NAMES = ("discount", "edit", "lake", "sql")


def prepare(path):
    baseline = inputs(path, ROOT/"configs/dspark-workloads.json")
    cases = {}
    for name in NAMES:
        case = baseline[name]
        require(not case["held_out"] and not case["tool"], "Not a no-tool development case")
        cases[name] = dict(case, max_tokens=case["max_tokens"]*2)
    return dict(diagnostic=True, execution_authorized=False, source=sha(path),
                original_caps={k:baseline[k]["max_tokens"] for k in cases}, cases=cases, binding=digest(cases))


def score(name, visible, finish, eos, raw_calls, parsed_calls, *, expected_json=None, reviewed=None):
    """Report distinct outcomes. Free-text answers require blinded content review."""
    require(name in NAMES and finish in ("length", "stop", "tool_calls") and type(eos) is bool
            and all(type(n) is int and n >= 0 for n in (raw_calls, parsed_calls))
            and (reviewed is None or type(reviewed) is bool), "Invalid completion")
    answer = visible.strip()
    valid = exact = None
    if expected_json is not None:
        try:
            obj = json.loads(answer)
            valid, exact = True, digest(obj) == digest(expected_json)
        except ValueError:
            valid = exact = False
    symbol = "£" in answer if name == "discount" else None
    # These narrow matches are useful review hints, never a semantic judge.
    hint = None
    if name == "discount":
        hint = bool(re.fullmatch(r"£?\s*30(?:\.00)?[.!]?", answer))
    if name == "sql":
        hint = bool(re.fullmatch(r"SELECT\s+COUNT\s*\(\s*\*\s*\)\s+FROM\s+orders\s*;?", answer, re.I))
    return dict(visible=bool(answer), content=reviewed if answer else False, exact_hint=hint,
                natural=finish=="stop" and eos, symbol=symbol, valid_json=valid, exact_json=exact,
                no_calls=raw_calls==parsed_calls==0, capped=finish=="length")


def archived(native, target, tokenizer):
    from safetensors.torch import load_file
    from tokenizers import Tokenizer
    decoder = Tokenizer.from_file(str(tokenizer))
    source = read(target/"trajectories.json")
    require(source["config"]["inputs_sha256"] == sha(native), "Mismatched inputs")
    records = {}
    for name in NAMES:
        case = read(native)[name]
        path = target/(name+".safetensors")
        info = source["cases"][name]
        require(sha(path) == info["features_sha256"], "Changed trajectory")
        ids = load_file(path)["ids"].tolist()
        finish = info["finish"]
        frame(case, ids, finish)
        # Decode text blocks only. No reasoning, tools or response text leave this function.
        text, inside = [], False
        for token in ids:
            if token == TEXT:
                inside = True
            elif token in (CALL, END, EOS):
                inside = False
            elif inside:
                text.append(token)
        records[name] = score(name, decoder.decode(text), finish, ids[-1]==EOS, ids.count(CALL), 0)
    return dict(original_cpu_caps=records, tokenizer=sha(tokenizer), source=sha(target/"trajectories.json"),
                parser="native frame only")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("native", "target", "tokenizer", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    save(args.output/"larger.private.json", prepare(args.native))
    save(args.output/"original.json", archived(args.native, args.target, args.tokenizer))

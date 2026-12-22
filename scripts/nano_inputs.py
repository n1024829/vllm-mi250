"""Check the frozen Nano 4K fixtures on CPU, optionally creating a missing config."""

import argparse
import json
from pathlib import Path

from vllm_cdna2.io import read, sha
from vllm_cdna2.models.mistral5_nano import layout, qualification, reference_4k
from vllm_cdna2.models.mistral5_nano.nano_full import require
from vllm_cdna2.models.mistral5_nano.nano_transfer import check_plan

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "tests/fixtures/nano-4k"
ARCHIVE = ROOT / "docs/research/2026-12-19-mi210-records/nano.json"
EXTENDED = "da55a41563f9adb768714798f1aee46f91d88668985743f827cc311f51055317"


def check(inputs=INPUTS):
    # The sealed plan hashes indented JSON with CRLF and no trailing newline.
    config = json.dumps(layout.hf_config(), indent=2).replace("\n", "\r\n").encode()
    plan = check_plan((inputs / "nano-plan.json").read_bytes(), config)
    baseline = reference_4k.original(inputs / "original.json", plan)
    extended = inputs / "reference.json"
    require(sha(extended) == EXTENDED, "Changed extended reference")
    expected = qualification.check_reference(baseline, read(extended), plan)
    matches = qualification.archive_comparison(read(ARCHIVE), expected)
    require(all(matches.values()), "Archived token digest mismatch")
    return config


def ensure_config(model, config):
    path = model / "config.json"
    try:
        with path.open("xb") as handle:
            handle.write(config)
    except FileExistsError:
        require(not path.is_symlink() and path.is_file() and path.read_bytes() == config, "Wrong config")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="Create or check config.json in this staged directory")
    args = parser.parse_args()
    config = check()
    if args.model is not None:
        ensure_config(args.model, config)
    print("Nano fixtures verified. Use run_4k prepare to verify the checkpoint and wheel.")


if __name__ == "__main__":
    main()

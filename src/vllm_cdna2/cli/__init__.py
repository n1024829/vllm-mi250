"""Standard-library entry point. Device imports belong to workers."""

import argparse
import json
import os
import sys
from pathlib import Path

from vllm_cdna2.catalog import checkpoint_check
from vllm_cdna2.runtime import profile, runtime


def main(argv=None):
    parser = argparse.ArgumentParser(prog="vllm-cdna2")
    sub = parser.add_subparsers(dest="command", required=True)
    doctor = sub.add_parser("doctor", help="Inspect runtime pins and optionally check weights")
    doctor.add_argument("--checkpoint", type=Path)
    doctor.add_argument("--verify-sha", action="store_true")
    for name, desc in (
        ("serve", "Forward arguments to vllm serve"),
        ("bench", "Run or compare benchmarks"),
        ("compat", "Check pinned upstream APIs"),
        ("report", "Compare benchmark directories"),
    ):
        sub.add_parser(name, help=desc, add_help=False)
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in ("bench", "compat", "report", "serve"):
        cmd, *rest = args
        if cmd == "serve":
            env = os.environ.copy()
            env.setdefault("VLLM_CDNA2_ENABLE", "1")
            os.execvpe("vllm", ["vllm", "serve", *rest], env)
        if cmd == "compat":
            from . import compat

            return compat.main(rest)
        from . import bench

        return bench.main(["compare", *rest] if cmd == "report" else rest)
    opts = parser.parse_args(args)
    if opts.verify_sha and opts.checkpoint is None:
        doctor.error("--verify-sha requires --checkpoint")
    errors = checkpoint_check(opts.checkpoint, hash_weights=opts.verify_sha) if opts.checkpoint else []
    print(
        json.dumps(dict(runtime=runtime(), profile=profile()._asdict(), checkpoint_errors=errors), indent=2)
    )
    return int(bool(errors))

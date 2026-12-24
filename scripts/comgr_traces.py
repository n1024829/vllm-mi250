"""Summarize glibc loader observations without emitting paths, PIDs or log lines."""

import argparse
import json
import re
from pathlib import Path

INIT = re.compile(rb"[ \t]*([1-9][0-9]{0,9}):[ \t]+calling init:[ \t]+(/[^\x00\r\n]+)")
LIBRARY = re.compile(rb"libamd_comgr\.so(?:\.[0-9]+)*")


def summarize(stream):
    """One trace per call. Retain only the first path and a conflict bit per PID."""
    first = {}
    multiple = set()
    for line in iter(lambda: stream.readline(8193), b""):
        if len(line) > 8192:
            raise ValueError("Oversized trace record")
        if b"calling init:" not in line or b"libamd_comgr.so" not in line:
            continue
        match = INIT.fullmatch(line.rstrip(b" \t\r\n"))
        if not match or not LIBRARY.fullmatch(match[2].rsplit(b"/", 1)[-1]):
            raise ValueError("Ambiguous compiler initialization")
        pid, path = match.groups()
        if first.setdefault(pid, path) != path:
            multiple.add(pid)
        if len(first) > 256:
            raise ValueError("Too many compiler processes")
    return {
        "single_path_processes": len(first) - len(multiple),
        "multiple_path_processes": len(multiple),
        "verified": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    try:
        with args.trace.open("rb") as stream:
            result = summarize(stream)
    except (OSError, ValueError):
        parser.exit(2, "Cannot interpret private trace\n")
    print(json.dumps(result))
    if not (result["single_path_processes"] or result["multiple_path_processes"]):
        parser.exit(1, "No compiler initialization observed\n")


if __name__ == "__main__":
    main()

#!/usr/bin/env bash
# Shared by the stock and opt-in legacy staging scripts.
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
lock_value() {
  python3 - "$root/cdna2/data/runtime.lock.json" "$1" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as stream:
    value = json.load(stream)[sys.argv[2]]
print(*value, sep="\n") if isinstance(value, list) else print(value)
PY
}

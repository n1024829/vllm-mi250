"""Offline source, ABI and checkpoint checks. Never import downloaded PR code."""
import argparse
import ast
import json
from pathlib import Path
from urllib.request import urlopen

from cdna2 import mistral5 as m5
from cdna2.compat import check_release
from cdna2.io import read
from cdna2.models import git_blob_id
from cdna2_nano.layout import VISION, schema, hf_config

HERE = Path(__file__).parent


def sources(folder, fetch=False):
    cases = []
    count = 0
    for number, pin in read(HERE/"upstream.lock.json").items():
        for path, entry in pin["files"].items():
            dst = folder/number/path
            if fetch and not dst.exists():
                url = f"https://raw.githubusercontent.com/{pin['repository']}/{pin['revision']}/{path}"
                with urlopen(url, timeout=40) as f:
                    body = f.read(2 << 20)
                if git_blob_id(body) != entry["blob"]:
                    raise ValueError(f"Unverified download {path}")
                dst.parent.mkdir(parents=True, exist_ok=True)
                with dst.open("xb") as f:
                    f.write(body)
            raw = dst.read_bytes()
            if git_blob_id(raw) != entry["blob"]:
                raise ValueError(f"Source drift {path}")
            count += 1
            if "cases" in entry:
                found = [n.name for n in ast.parse(raw).body
                         if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")]
                if found != entry["cases"]:
                    raise ValueError(f"Test inventory drift {path}")
                cases.extend(found)
    return dict(blobs=count, upstream_test_functions=len(cases))


def headers(root):
    model, lock = m5.fixture("nano")
    m5.stage(root, lock, False)
    m5.audit(root, model, lock)
    raw = {k: v for name in lock["shards"] for k, v in
           json.loads((root/(name+".header")).read_bytes()[8:]).items() if k != "__metadata__"}
    stats = {}
    for draft in (False, True):
        specs = dict(schema(draft))
        for name, (dtype, shape, _) in specs.items():
            t = raw.pop(name)
            if t["dtype"] != dtype or tuple(t["shape"]) != shape:
                raise ValueError(f"Incompatible {name}: {t}")
        stats["mtp" if draft else "target"] = len(specs)
    if not all(k.startswith(VISION) for k in raw):
        raise ValueError("Unexpected unused weights")
    return dict(stats, vision_excluded=len(raw))


def abi(root):
    check_release(root)
    imports = set()
    for py in (HERE/"cdna2_nano").glob("*.py"):
        for n in ast.walk(ast.parse(py.read_bytes())):
            if isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] == "vllm":
                path = root.joinpath(*n.module.split("."))
                path = path/"__init__.py" if path.is_dir() else path.with_suffix(".py")
                text = path.read_text(encoding="utf-8")
                for a in n.names:
                    if a.name not in text:
                        raise ValueError(f"Missing {a.name} from {path}")
                    imports.add((n.module, a.name))
    return dict(stock_symbols=len(imports))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=Path("staging/nano-port"))
    cli.add_argument("--stock", type=Path, default=Path("staging/vllm-0.35.0"))
    cli.add_argument("--weights", type=Path, default=Path("staging/mistral5/nano"))
    cli.add_argument("--fetch-source", action="store_true")
    cli.add_argument("--config", type=Path, help="Write an isolated HF config to a fresh path")
    args = cli.parse_args()
    print(sources(args.source, args.fetch_source))
    print(headers(args.weights))
    print(abi(args.stock))
    if args.config:
        with args.config.open("x", encoding="utf-8") as f:
            json.dump(hf_config(), f, indent=2)

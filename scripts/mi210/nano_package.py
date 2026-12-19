"""Build the offline, host-only download kit. No credentials, VM operations or network."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile, ZipInfo

from cdna2 import mistral5, mistral5_store
from cdna2.io import sha
from nano.cdna2_nano.layout import hf_config
from scripts.mi210 import nano_transfer as worker


def payload():
    model, lock = mistral5.fixture("nano")
    assets = {**lock["assets"], **lock["shards"]}
    assets["tekken.json"] = dict(size=mistral5_store.TOKEN_BYTES, sha256=mistral5_store.TEKKEN)
    files = {name: dict(size=data["size"], sha256=data["sha256"]) for name, data in assets.items()}
    # Match the exact config bytes in the rehearsed Nano page probe.
    config = json.dumps(hf_config(), indent=2).replace("\n", "\r\n").encode()
    plan = dict(model=model["id"], revision=model["revision"], files=files,
                config_sha256=sha256(config).hexdigest(), execution_authorized=False,
                payload_bytes=sum(t["size"] for t in files.values()), **worker.policy())
    return {"nano-plan.json": (json.dumps(plan, indent=2, sort_keys=True)+"\n").encode(),
            "config.json": config, "nano_transfer.py": Path(worker.__file__).read_bytes()}


def _archive(out, filename, members):
    out.mkdir(parents=True, exist_ok=False)
    path = out/filename
    with ZipFile(path, "x") as archive:
        for name, body in members.items():
            entry = ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, body)
    with ZipFile(path) as archive:
        if {k: archive.read(k) for k in archive.namelist()} != members:
            raise ValueError("Changed Nano archive")
    (out/"SHA256SUMS").write_bytes(f"{sha(path)}  {path.name}\n".encode())
    return sha(path)


def freeze(out):
    members = payload()
    worker.check_plan(members["nano-plan.json"], members["config.json"])
    return _archive(out, "nano-transfer.zip", members)


def freeze_launcher(out):
    """Controller only. Use with the separately verified stage 8 site."""
    modules = ("component_study", "component_tiny", "nano_full", "nano_study", "nano_transfer",
               "nano_profile", "nano_rollback")
    members = {}
    for name in modules:
        key = f"scripts/mi210/{name}.py"
        body = Path(__file__).with_name(name+".py").read_bytes()
        compile(body, key, "exec")
        members[key] = body
    return _archive(out, "nano-launcher.zip", members)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--freeze", type=Path, help="Write the small host kit into a new directory")
    action.add_argument("--launcher", type=Path, help="Write the offline engine controller into a new directory")
    args = parser.parse_args()
    if args.freeze:
        print(freeze(args.freeze))
    elif args.launcher:
        print(freeze_launcher(args.launcher))
    else:
        print(payload()["nano-plan.json"].decode(), end="")

"""Stage only the pinned Small and Ergo draft pairs for offline diagnostics."""

import argparse
import os
import time
import urllib.request
from pathlib import Path

from vllm_cdna2.catalog import DATA, git_blob_id
from vllm_cdna2.io import read, sha
from vllm_cdna2.models.ergo import ergo_dspark
from vllm_cdna2.models.inkling2.dspark import SMALL, WEIGHT, check_header, profile, shapes


def spec(name):
    if name == "ergo":
        return read(DATA / "ergo-dspark.lock.json")
    if name != "small":
        raise ValueError("Unknown draft")
    small = read(DATA / "small.lock.json")["small"]
    if small["revision"] != "885d78bfca61a7e9a498e33cfa7ad35850533b8c":
        raise ValueError("Review Small draft pin")
    return dict(
        id=SMALL,
        revision=small["revision"],
        files={
            "config.json": small["files"]["config.json"],
            WEIGHT: dict(
                size=3423429800, sha256="3b265640ec84ba66e928a2844c4c022c94be731336b0f63755a20a247bfd2a36"
            ),
        },
    )


def check(path, meta):
    if not path.is_file() or path.stat().st_size != meta["size"]:
        raise ValueError(f"Wrong size for {path}")
    if "git_blob" in meta and git_blob_id(path.read_bytes()) != meta["git_blob"]:
        raise ValueError(f"Wrong config for {path}")
    if "sha256" in meta and sha(path) != meta["sha256"]:
        raise ValueError(f"Wrong SHA-256 for {path}")


def verify(name, root):
    pin = spec(name)
    for key, meta in pin["files"].items():
        check(root / key, meta)
    if name == "small":
        check_header(root / WEIGHT, shapes(profile(SMALL)))
    else:
        check_header(root / "model.safetensors", ergo_dspark.shapes(pin["config"]))
    return {k: pin[k] for k in ("id", "revision", "files")}


def retrieve(url, dest, size):
    for attempt in range(6):
        start = dest.stat().st_size if dest.exists() else 0
        if start == size:
            return
        if start > size:
            raise ValueError("Oversized partial file")
        headers = {"Range": f"bytes={start}-"} if start else {}
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=90) as res:
                if res.status == 206:
                    if res.headers.get("Content-Range") != f"bytes {start}-{size - 1}/{size}":
                        raise ValueError("Incorrect byte range")
                elif res.status != 200 or start:
                    raise ValueError("Expected a complete or precisely resumed response")
                if int(res.headers.get("Content-Length", size - start)) != size - start:
                    raise ValueError("Incorrect response length")
                with dest.open("ab" if start else "xb") as out:
                    while start < size:
                        chunk = res.read(min(4 << 20, size - start))
                        if not chunk:
                            raise OSError("Truncated transfer")
                        out.write(chunk)
                        start += len(chunk)
                    if res.read(1):
                        raise ValueError("Oversized response")
            return
        except OSError as exc:
            if attempt == 5:
                raise
            print(f"{dest.name} retrying after {type(exc).__name__} at {start}", flush=True)
            time.sleep(2**attempt)


def stage(name, root):
    pin = spec(name)
    root.mkdir(parents=True, exist_ok=True)
    for key, meta in pin["files"].items():
        path = root / key
        if path.exists():
            check(path, meta)
            continue
        partial = root / (key + ".part")
        url = f"https://huggingface.co/{pin['id']}/resolve/{pin['revision']}/{key}"
        retrieve(url, partial, meta["size"])
        check(partial, meta)
        os.rename(partial, path)
        print(f"Verified {key} ({meta['size']} bytes)", flush=True)
    return verify(name, root)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", choices=("small", "ergo"))
    cli.add_argument("directory", type=Path)
    cli.add_argument("--download", action="store_true")
    args = cli.parse_args()
    print((stage if args.download else verify)(args.name, args.directory))

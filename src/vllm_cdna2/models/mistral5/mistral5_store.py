"""Resumable pinned HTTP ranges for the two Mistral 5 drafts. Offline by default."""

import argparse
import hashlib
import json
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from vllm_cdna2.catalog import DATA
from vllm_cdna2.io import digest, read, save, sha
from vllm_cdna2.models.mistral5 import mistral5 as m5

TEKKEN = "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c"
TOKEN_BYTES = 33528416
CHUNK = 16 << 20
VOCAB = ("tok_embeddings.weight", "output.weight")


def inventory(root, name):
    model, lock = m5.fixture(name, draft=True)
    m5.stage(root, lock, True)
    m5.audit(root, model, lock)
    entries = {}
    for file, meta in lock["shards"].items():
        headers = json.loads((root / (file + ".header")).read_bytes()[8:])
        headers.pop("__metadata__", None)
        for key, t in headers.items():
            a, b = t["data_offsets"]
            entries[key] = dict(
                file=file, offset=meta["header_bytes"] + a, length=b - a, shape=t["shape"], dtype=t["dtype"]
            )
    return model, lock, entries


def draft_plan(entries):
    """Join exactly adjacent ranges without fetching gaps or unrelated tensors."""
    plan, spans = {}, []
    for key, t in sorted(entries.items(), key=lambda p: (p[1]["file"], p[1]["offset"])):
        if key not in VOCAB and not key.startswith("mtp_"):
            continue
        if (
            not spans
            or spans[-1]["file"] != t["file"]
            or spans[-1]["offset"] + spans[-1]["length"] != t["offset"]
        ):
            spans.append(dict(file=t["file"], offset=t["offset"], length=0))
        seg = spans[-1]
        plan[key] = dict(
            segment=len(spans) - 1,
            start=seg["length"],
            length=t["length"],
            dtype=t["dtype"],
            shape=t["shape"],
        )
        seg["length"] += t["length"]
    return plan, spans


def download(url, start, length, total):
    if not 0 <= start < start + length <= total or length > CHUNK:
        raise ValueError("Invalid checkpoint range")
    end = start + length - 1
    req = urllib.request.Request(
        url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
    )
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                if (
                    r.status != 206
                    or r.headers.get("Content-Range") != f"bytes {start}-{end}/{total}"
                    or r.headers.get("Content-Encoding", "identity") != "identity"
                ):
                    raise ValueError(f"Bad range response {r.status}: {r.headers.get('Content-Range')}")
                data = r.read(length + 1)
                if len(data) == length:
                    return data
                raise OSError("Incomplete checkpoint range")
        except OSError as exc:
            if attempt == 4:
                raise
            print("retry", start, str(exc)[:100], flush=True)
            time.sleep(2**attempt)


def segment_path(folder, i):
    return folder / f"segment-{i:02}.bin"


def tasks(plan, spans, existing):
    """Yield destination offsets with optional sources in the checked prefix set."""
    for i, span in enumerate(spans):
        cursor = 0
        kept = sorted(
            (p["start"], k, existing[k]["length"])
            for k, p in plan.items()
            if p["segment"] == i and k in existing
        )
        for start, key, size in kept + [(span["length"], None, 0)]:
            if start < cursor or (key and not 0 < size <= plan[key]["length"]):
                raise ValueError("Overlapping or oversized prefix")
            for pos in range(cursor, start, CHUNK):
                yield i, pos, min(start - pos, CHUNK), None
            for pos in range(start, start + size, CHUNK):
                yield i, pos, min(start + size - pos, CHUNK), key
            cursor = start + size


def check(folder, name, plan, spans, revision, tokenizer):
    manifest = read(folder / "manifest.json")
    if (
        manifest != read(DATA / f"mistral5-{name}-full.lock.json")
        or manifest["layout"] != digest([name, revision, plan, spans])
        or sha(tokenizer) != TEKKEN
        or len(manifest["sha256"]) != len(spans)
    ):
        raise ValueError("Draft manifest mismatch")
    for i, span in enumerate(spans):
        file = segment_path(folder, i)
        if file.stat().st_size != span["length"] or sha(file) != manifest["sha256"][i]:
            raise ValueError(f"Changed draft segment {i}")
    return manifest


def stage(root, name, *, fetch=False, workers=6):
    model, lock, entries = inventory(root, name)
    plan, spans = draft_plan(entries)
    folder, tokenizer = root / "full-draft", root.parent / "tekken.json"
    revision = lock["revision"]
    if (folder / "manifest.json").exists():
        return model, plan, check(folder, name, plan, spans, revision, tokenizer)
    jobs = list(tasks(plan, spans, lock["ranges"]))
    expected = sum(n for _, _, n, k in jobs if k is None)
    if not fetch:
        raise FileNotFoundError(f"Offline. Draft needs {expected} weight bytes before resume")
    folder.mkdir(parents=True, exist_ok=True)
    base = f"https://huggingface.co/{lock['id']}/resolve/{revision}/"
    if not tokenizer.exists():
        with urllib.request.urlopen(base + "tekken.json", timeout=90) as resp:
            raw = resp.read(TOKEN_BYTES + 1)
        if len(raw) != TOKEN_BYTES or hashlib.sha256(raw).hexdigest() != TEKKEN:
            raise ValueError("Tokenizer mismatch")
        with tokenizer.open("xb") as handle:
            handle.write(raw)
    if sha(tokenizer) != TEKKEN:
        raise ValueError("Unexpected tokenizer")
    layout = digest([name, revision, plan, spans])
    for i, span in enumerate(spans):
        file = segment_path(folder, i)
        if not file.exists():
            with file.open("xb") as f:
                f.truncate(span["length"])
        if file.stat().st_size != span["length"]:
            raise ValueError("Incorrect segment extent")
    print(name, "weight bytes", expected, "chunks including local", len(jobs), flush=True)
    journal = folder / "ranges.jsonl"
    done = {}
    if journal.exists():
        for line in journal.read_text().splitlines():
            ident, i, pos, count, checksum = json.loads(line)
            if ident != layout:
                raise ValueError("Cannot resume changed layout")
            done[i, pos, count] = checksum
    mutex = threading.Lock()
    started = time.monotonic()
    count = transferred = 0

    def one(job):
        nonlocal count, transferred
        i, pos, n, key = job
        file = segment_path(folder, i)
        span = spans[i]
        cached = done.get((i, pos, n))
        if cached:
            with file.open("rb") as handle:
                handle.seek(pos)
                if hashlib.sha256(handle.read(n)).hexdigest() != cached:
                    raise ValueError(f"Corrupt resume range {i}, {pos}")
            return
        if key:
            with (root / "draft" / (key + ".bin")).open("rb") as handle:
                handle.seek(pos - plan[key]["start"])
                data = handle.read(n)
        else:
            data = download(
                base + span["file"], span["offset"] + pos, n, lock["shards"][span["file"]]["size"]
            )
        if len(data) != n:
            raise ValueError("Truncated range")
        checksum = hashlib.sha256(data).hexdigest()
        with file.open("r+b") as handle:
            handle.seek(pos)
            handle.write(data)
        with mutex:
            with journal.open("a") as log:
                log.write(json.dumps([layout, i, pos, n, checksum]) + "\n")
            count += 1
            transferred += 0 if key else n
            if count % 16 == 0:
                print(
                    name,
                    count,
                    "new chunks",
                    transferred >> 20,
                    "MiB",
                    round(time.monotonic() - started),
                    "s",
                    flush=True,
                )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, jobs))
    manifest = dict(
        model=lock["id"],
        revision=revision,
        layout=layout,
        tensors=len(plan),
        size=sum(s["length"] for s in spans),
        reused=sum(t["length"] for t in lock["ranges"].values()),
        sha256=[sha(segment_path(folder, i)) for i in range(len(spans))],
    )
    if manifest != read(DATA / f"mistral5-{name}-full.lock.json"):
        raise ValueError("Downloaded draft differs from the pinned segment hashes")
    save(folder / "manifest.json", manifest)
    return model, plan, manifest


def load(root, name):
    import torch

    model, plan, manifest = stage(root, name)
    types = {"U8": torch.uint8, "BF16": torch.bfloat16, "F32": torch.float32}
    files = {}
    tensors = {}
    for key, t in plan.items():
        i = t["segment"]
        if i not in files:
            path = segment_path(root / "full-draft", i)
            files[i] = torch.from_file(str(path), size=path.stat().st_size, dtype=torch.uint8)
        start = t["start"]
        item = files[i][start : start + t["length"]]
        if start % m5.SIZES[t["dtype"]]:
            item = item.clone()
        tensors[key] = item.view(types[t["dtype"]]).view(t["shape"])
    return model["config"], tensors, manifest


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", choices=("nano", "flash"))
    cli.add_argument("--fetch", action="store_true")
    cli.add_argument("--workers", type=int, default=6, choices=range(1, 13))
    args = cli.parse_args()
    _, _, result = stage(
        Path("staging/mistral5") / args.name, args.name, fetch=args.fetch, workers=args.workers
    )
    print(result)

"""Resume large Flash core ranges, then use the ordinary verified target reader."""

import hashlib
from concurrent.futures import ThreadPoolExecutor

from vllm_cdna2.io import read, save, sha
from vllm_cdna2.models.mistral5 import mistral5_store as store


def _stage(root, lock, spec):
    file, offset, length, _ = spec
    info = dict(file=file, offset=offset, length=length)
    path = root / f"{file[:18]}-{offset}-{length}.bin"
    manifest = path.with_suffix(".json")
    if manifest.exists():
        return
    partial = path.with_suffix(".resume")
    journal = path.with_suffix(".chunks.json")
    url = f"https://huggingface.co/{lock['id']}/resolve/{lock['revision']}/{file}"
    record = dict(**info, revision=lock["revision"], chunk=store.CHUNK)
    if journal.exists():
        restored = read(journal)
        hashes = restored.pop("hashes")
        if restored != record or len(hashes) > (length + store.CHUNK - 1) // store.CHUNK:
            raise ValueError("Different target chunk layout")
        if not partial.exists() and path.exists():
            # Interrupted between data rename and publishing the verified sidecar.
            path.replace(partial)
    else:
        hashes = []
    if not partial.exists() and hashes:
        raise ValueError("Missing interrupted range")
    with partial.open("r+b" if partial.exists() else "xb") as out:
        for i, start in enumerate(range(0, length, store.CHUNK)):
            n = min(store.CHUNK, length - start)
            if i < len(hashes):
                if hashlib.sha256(out.read(n)).hexdigest() != hashes[i]:
                    raise ValueError("Corrupt target resume chunk")
                continue
            data = store.download(url, offset + start, n, lock["shards"][file]["size"])
            if len(data) != n:
                raise ValueError("Short target chunk")
            out.write(data)
            out.flush()
            hashes.append(hashlib.sha256(data).hexdigest())
            save(journal, dict(**record, hashes=hashes))
        out.truncate(length)
    partial.replace(path)
    save(manifest, dict(**info, sha256=sha(path)))


def stage_core(bank):
    """Reserve complete missing ranges conservatively, even when partly downloaded."""
    from vllm_cdna2.models.mistral5 import mistral5_target as target

    specs = target.ranges({k: v for k, v in bank.core.items() if k not in bank.local})
    missing = [s for s in specs if not (bank.root / f"{s[0][:18]}-{s[1]}-{s[2]}.json").exists()]
    need = sum(s[2] for s in missing)
    if not missing:
        return
    if bank.fetched + need > bank.cap:
        raise ValueError(f"Supply a target byte budget covering {need} missing core bytes")
    bank.fetched += need
    bank.root.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda s: _stage(bank.root, bank.lock, s), missing))

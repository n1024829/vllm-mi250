import hashlib
import json
import os
import tempfile
import time
from pathlib import Path


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def sha(path):
    with Path(path).open("rb") as handle:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(handle, "sha256").hexdigest()
        checksum = hashlib.sha256()
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            checksum.update(chunk)
        return checksum.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def retry_sharing_violation(operation, *args):
    """An open status reader can briefly deny rename/delete on Windows."""
    for attempt in range(6):
        try:
            return operation(*args)
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32) or attempt == 5:
                raise
            time.sleep(0.01 * (attempt + 1))


def atomic(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".partial-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        retry_sharing_violation(os.replace, tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def save(path, value):
    atomic(path, json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def save_rows(path, values):
    atomic(path, "".join(canonical(value) + "\n" for value in values))


def append(path, value):
    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write(canonical(value) + "\n")
        handle.flush()
        os.fsync(handle.fileno())

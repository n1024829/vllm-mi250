"""Load a complete Flash TP8 rank into stable, graph-addressable storage."""

import hashlib
import json
import mmap
import os
from dataclasses import dataclass
from multiprocessing import reduction
from pathlib import Path
from typing import BinaryIO

import torch

from vllm_cdna2.models.mistral5 import mistral5 as model
from vllm_cdna2.models.mistral5 import mistral5_store as store

RANKS = 8
DTYPES = {"U8": torch.uint8, "BF16": torch.bfloat16, "F32": torch.float32}


def axis(key, shape):
    """Split intermediate dimensions, preserving all expert IDs and MXFP4 groups."""
    if key in store.VOCAB:
        dim = 0
    elif any(s in "." + key for s in (".experts.", ".shared_experts.", ".ffn.ffn.")):
        if ".w1." in key:
            dim = 0
        elif ".w2." in key:
            dim = 1
        else:
            raise ValueError(f"Unknown Flash projection {key}")
    else:
        return None
    if len(shape) != 2 or min(shape) <= 0 or shape[dim] % RANKS:
        raise ValueError(f"Uneven TP8 split for {key}")
    if ".experts." in "." + key and key.endswith(".weight") and shape[1] % (16 * (RANKS if dim else 1)):
        raise ValueError(f"Split inside a packed MXFP4 group for {key}")
    return dim


def select(key, tensor, rank):
    """Select a view before any device copy. W2 may have a non-contiguous source."""
    if type(rank) is not int or rank not in range(RANKS):
        raise ValueError("Expected a TP8 rank")
    dim = axis(key, tensor.shape)
    if dim is None:
        return tensor
    width = tensor.size(dim) // RANKS
    return tensor.narrow(dim, rank * width, width)


def identity(stat):
    # Windows stat and fstat can disagree on creation time. Only POSIX ctime tracks changes.
    change = stat.st_ctime_ns if os.name == "posix" else None
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, change


@dataclass
class VerifiedShard:
    """Pin the authenticated inode for the lifetime of the read-only session."""

    handle: BinaryIO
    stamp: tuple
    digest: str

    def check(self, path):
        if identity(os.fstat(self.handle.fileno())) != self.stamp or identity(path.stat()) != self.stamp:
            raise ValueError(f"Changed Flash shard {path.name}")

    def __reduce__(self):
        # Linux TP8 workers share the verified file. On Windows, reauthenticate the copy.
        if os.name == "nt":
            return verify_file, (Path(self.handle.name), {"size": self.stamp[2], "sha256": self.digest})
        return restore_shard, (reduction.DupFd(self.handle.fileno()), self.stamp, self.digest)


def restore_shard(descriptor, stamp, digest):
    return VerifiedShard(os.fdopen(descriptor.detach(), "rb"), stamp, digest)


def verify_file(path, meta):
    handle = path.open("rb")
    try:
        stat = os.fstat(handle.fileno())
        if (
            stat.st_size != meta["size"]
            or hashlib.file_digest(handle, "sha256").hexdigest() != meta["sha256"]
        ):
            raise ValueError(f"Changed Flash shard {path.name}")
        shard = VerifiedShard(handle, identity(stat), meta["sha256"])
        shard.check(path)
        return shard
    except BaseException:
        handle.close()
        raise


def inventory(root):
    """Use the audited publisher headers. No sample weights or network access required."""
    config, lock = model.fixture("flash")
    model.stage(root, lock, False)
    stats = model.audit(root, config, lock)
    split = stats["routed_bytes"] + stats["vocabulary_and_ffn_bytes"]
    expected = stats["tensor_bytes"] - split + split // RANKS
    files = {}
    for name, meta in lock["shards"].items():
        header = (root / (name + ".header")).read_bytes()
        if hashlib.sha256(header).hexdigest() != meta["header_sha256"]:
            raise ValueError(f"Header mismatch in {name}")
        entries = json.loads(header[8:])
        entries.pop("__metadata__", None)
        files[name] = (meta, entries)
    return files, stats["tensors"], expected


def mapped(path, meta, entries, stamp):
    stamp.check(path)
    # Tensor views retain the private mapping, even after the generator finishes.
    mapping = mmap.mmap(stamp.handle.fileno(), meta["size"], access=mmap.ACCESS_COPY)
    data = torch.frombuffer(mapping, dtype=torch.uint8)
    for key, entry in sorted(entries.items(), key=lambda item: item[1]["data_offsets"][0]):
        start, end = entry["data_offsets"]
        offset = meta["header_bytes"]
        raw = data[offset + start : offset + end]
        dtype = DTYPES[entry["dtype"]]
        if raw.storage_offset() % dtype.itemsize:
            raw = raw.clone()
        yield key, raw.view(dtype).view(entry["shape"])
    stamp.check(path)


def stream(tensors, rank, device, *, verify=False, experts=512):
    """Copy directly into final banks by global expert ID. No partial bank escapes."""
    result = {}
    seen = set()
    filled = {}
    for key, tensor in tensors:
        if key in seen:
            raise ValueError(f"Duplicate Flash tensor {key}")
        seen.add(key)
        local = select(key, tensor, rank)
        if ".experts." in key:
            prefix, tail = key.split(".experts.")
            index, suffix = tail.split(".", 1)
            expert = int(index)
            if str(expert) != index or expert not in range(experts) or local.dtype != torch.uint8:
                raise ValueError(f"Invalid Flash expert {key}")
            if suffix.endswith("weight_scale") and (local == 255).any():
                raise ValueError(f"Reserved Flash scale {key}")
            bank = f"{prefix}.experts.{suffix}"
            if bank not in result:
                result[bank] = torch.empty((experts, *local.shape), device=device, dtype=local.dtype)
            dest = result[bank][expert]
            if dest.shape != local.shape:
                raise ValueError(f"Inconsistent Flash bank {bank}")
            filled[bank] = filled.get(bank, 0) + 1
        else:
            dest = torch.empty(local.shape, device=device, dtype=local.dtype)
            result[key] = dest
        dest.copy_(local.contiguous())
        if verify and not torch.equal(dest.cpu().view(torch.uint8), local.contiguous().view(torch.uint8)):
            raise ValueError(f"Byte mismatch in {key}")
    if any(n != experts for n in filled.values()):
        raise ValueError("Incomplete expert bank")
    return result, len(seen)


class Checkpoint:
    """Keep shards read-only throughout the session. In-place writes are unsupported."""

    def __init__(self, root: Path):
        self.root = root
        self.files, self.count, self.expected = inventory(root)
        self.stamps = {}
        try:
            for name, (meta, _) in self.files.items():
                self.stamps[name] = verify_file(root / name, meta)
        except BaseException:
            self.close()
            raise

    def close(self):
        for shard in self.stamps.values():
            shard.handle.close()

    def tensors(self):
        for name, (meta, entries) in self.files.items():
            yield from mapped(self.root / name, meta, entries, self.stamps[name])

    def load(self, rank, device, *, verify=False):
        weights, count = stream(self.tensors(), rank, device, verify=verify)
        if count != self.count or sum(t.nbytes for t in weights.values()) != self.expected:
            raise ValueError("Incomplete Flash rank")
        return weights

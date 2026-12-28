"""Opt-in per-key KV payload integrity for the project Mooncake connector.

The stock vLLM Mooncake Store connector transfers raw KV bytes with no
content checksum. With ``kv_connector_extra_config.verify_checksum=true`` the
project wrapper records a SHA-256 sidecar object for every KV key it writes and
verifies the loaded bytes before they are accepted. Missing, truncated or
modified payloads fail closed as a load error instead of being served.

The sidecar key is a fixed-length digest of the KV key, so existing contract
keys are unchanged and separate namespaces remain isolated. This module has
no import-time Torch/vLLM dependency; Torch is imported only when a payload is
hashed or cleared.
"""

from __future__ import annotations

import hashlib
import logging

logger = logging.getLogger(__name__)

SIDECAR_PREFIX = "cdna2.integrity.v1.sha256."
DIGEST_LEN = 64


class IntegrityError(RuntimeError):
    """Payload or memory-region integrity failure."""


def sidecar_key(key: str) -> str:
    """Return the fixed-length Store key holding the SHA-256 of ``key``."""
    if not isinstance(key, str) or not key:
        raise IntegrityError("KV key must be a non-empty string")
    return SIDECAR_PREFIX + hashlib.sha256(key.encode("utf-8")).hexdigest()


def collect_tensor_regions(kv_caches):
    """Collect unique backing-storage regions from registered KV tensors."""
    regions = []
    seen = set()

    def add(tensor) -> None:
        if not hasattr(tensor, "untyped_storage"):
            return
        try:
            storage = tensor.untyped_storage()
            base = int(storage.data_ptr())
            nbytes = int(storage.nbytes())
            device = tensor.device
        except Exception:
            return
        if nbytes <= 0 or base <= 0:
            return
        marker = (base, nbytes, str(device))
        if marker in seen:
            return
        seen.add(marker)
        regions.append((base, nbytes, storage, device))

    for value in kv_caches.values():
        if hasattr(value, "untyped_storage"):
            add(value)
            continue
        try:
            items = list(value)
        except TypeError:
            continue
        for item in items:
            add(item)
    return tuple(regions)


def _find_region(regions, addr: int, size: int):
    if not isinstance(addr, int) or not isinstance(size, int) or addr < 0 or size < 0:
        raise IntegrityError("Invalid memory range")
    for base, nbytes, storage, device in regions:
        if base <= addr and addr + size <= base + nbytes:
            return base, storage, device
    raise IntegrityError(f"Memory range {addr:#x}+{size} is not in registered KV caches")


def _buffer_view(regions, addr: int, size: int):
    import torch

    base, storage, device = _find_region(regions, addr, size)
    view = torch.empty(0, dtype=torch.uint8, device=device)
    view.set_(storage, addr - base, (size,))
    return view


def checksum_memory(regions, addrs, sizes) -> str:
    """Hash the ordered memory segments for one KV key."""
    if len(addrs) != len(sizes):
        raise IntegrityError("Address/size segment count mismatch")
    digest = hashlib.sha256()
    for addr, size in zip(addrs, sizes, strict=True):
        if addr == 0 or size < 0:
            raise IntegrityError("Invalid memory segment")
        if size == 0:
            continue
        view = _buffer_view(regions, int(addr), int(size))
        try:
            data = view.detach().to("cpu").contiguous()
            digest.update(data.numpy().tobytes())
        finally:
            del view, data
    return digest.hexdigest()


def zero_memory(regions, addrs, sizes) -> None:
    """Zero the ordered memory segments for one KV key (failed load)."""
    if len(addrs) != len(sizes):
        raise IntegrityError("Address/size segment count mismatch")
    for addr, size in zip(addrs, sizes, strict=True):
        if addr == 0 or size <= 0:
            continue
        view = _buffer_view(regions, int(addr), int(size))
        try:
            view.zero_()
        finally:
            del view


class VerifiedStoreService:
    """Wrap put/get on a stock MooncakeStoreService with payload checksums."""

    def __init__(self, service):
        self._service = service
        # Capture the bound stock methods before the caller replaces the
        # service attributes with this wrapper's methods.
        self._orig_put = service.put
        self._orig_get = service.get
        self._store = service.store
        self._regions: tuple = ()

    @property
    def regions(self):
        return self._regions

    def set_regions(self, regions) -> None:
        self._regions = tuple(regions)

    def _get_sidecar(self, key: str):
        try:
            raw = self._store.get(sidecar_key(key))
        except Exception as exc:
            logger.warning("Integrity sidecar read failed for key %s: %s", key, exc)
            return None
        if isinstance(raw, (bytes, bytearray)) and len(raw) == DIGEST_LEN:
            try:
                text = bytes(raw).decode("ascii")
            except UnicodeDecodeError:
                return None
            if all(ch in "0123456789abcdef" for ch in text):
                return text
        return None

    def _remove_quiet(self, key: str) -> None:
        try:
            self._store.remove(key, force=True)
        except Exception:
            pass

    def _put_sidecar(self, key: str, digest: str) -> bool:
        target = sidecar_key(key)
        self._remove_quiet(target)
        try:
            return int(self._store.put(target, digest.encode("ascii"))) == 0
        except Exception as exc:
            logger.warning("Integrity sidecar write failed for key %s: %s", key, exc)
            return False

    def put(self, keys, addrs, sizes, replicate_config):
        results = list(self._orig_put(keys, addrs, sizes, replicate_config))
        for index, key in enumerate(keys):
            if index >= len(results) or not isinstance(results[index], int) or results[index] < 0:
                continue
            try:
                digest = checksum_memory(self._regions, addrs[index], sizes[index])
            except Exception as exc:
                logger.warning("Integrity checksum failed before store put for key %s: %s", key, exc)
                results[index] = -1
                continue
            if not self._put_sidecar(key, digest):
                results[index] = -1
        return results

    def get(self, keys, addrs, sizes):
        statuses = [-1] * len(keys)
        digests = {}
        valid_indices = []
        for index, key in enumerate(keys):
            digest = self._get_sidecar(key)
            if digest is None:
                continue
            digests[index] = digest
            valid_indices.append(index)
        if not valid_indices:
            return statuses
        sub_results = list(
            self._orig_get(
                [keys[i] for i in valid_indices],
                [addrs[i] for i in valid_indices],
                [sizes[i] for i in valid_indices],
            )
        )
        for position, index in enumerate(valid_indices):
            value = sub_results[position] if position < len(sub_results) else -1
            if not isinstance(value, int) or value < 0:
                statuses[index] = -1
                continue
            try:
                actual = checksum_memory(self._regions, addrs[index], sizes[index])
            except Exception as exc:
                logger.warning("Integrity checksum failed after store get for key %s: %s", keys[index], exc)
                statuses[index] = -1
                continue
            if actual != digests[index]:
                logger.warning("Integrity mismatch for key %s; rejecting loaded payload", keys[index])
                try:
                    zero_memory(self._regions, addrs[index], sizes[index])
                except Exception:
                    pass
                self._remove_quiet(sidecar_key(keys[index]))
                self._remove_quiet(keys[index])
                statuses[index] = -1
            else:
                statuses[index] = value
        return statuses

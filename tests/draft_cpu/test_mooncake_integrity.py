"""CPU tests for the opt-in Mooncake payload checksum wrapper."""

import ctypes
import hashlib

import pytest
import torch

from vllm_cdna2.mooncake import integrity


class FakeStore:
    def __init__(self):
        self.data = {}

    def put(self, key, value):
        if key not in self.data:
            self.data[key] = bytes(value)
        return 0

    def get(self, key):
        return self.data.get(key, b"")

    def remove(self, key, force=False):
        if key in self.data:
            del self.data[key]
            return 0
        return -704


class FakeService:
    def __init__(self, store):
        self.store = store
        self.get_calls = 0

    def put(self, keys, addrs, sizes, replicate_config):
        results = []
        for key, key_addrs, key_sizes in zip(keys, addrs, sizes, strict=True):
            chunks = []
            for addr, size in zip(key_addrs, key_sizes, strict=True):
                chunks.append(ctypes.string_at(addr, size))
            self.store.data[key] = b"".join(chunks)
            results.append(0)
        return results

    def get(self, keys, addrs, sizes):
        self.get_calls += 1
        results = []
        for key, key_addrs, key_sizes in zip(keys, addrs, sizes, strict=True):
            payload = self.store.data.get(key)
            if payload is None:
                results.append(-1)
                continue
            offset = 0
            for addr, size in zip(key_addrs, key_sizes, strict=True):
                chunk = payload[offset : offset + size]
                if len(chunk) != size:
                    results.append(-1)
                    break
                ctypes.memmove(addr, chunk, size)
                offset += size
            else:
                results.append(len(payload))
        return results


def test_sidecar_key_is_fixed_length_and_namespaced():
    key = "cdna2.nano.v1.fp.ns@models@tp_rank:0@group:0@hash"
    sidecar = integrity.sidecar_key(key)
    assert sidecar.startswith(integrity.SIDECAR_PREFIX)
    assert len(sidecar) == len(integrity.SIDECAR_PREFIX) + 64
    assert sidecar == integrity.sidecar_key(key)
    assert sidecar != integrity.sidecar_key(key + "-other")
    with pytest.raises(integrity.IntegrityError):
        integrity.sidecar_key("")


def test_checksum_and_zero_use_registered_tensor_regions():
    cache = torch.arange(4096, dtype=torch.uint8)
    regions = integrity.collect_tensor_regions({"layer": cache, "list_layer": [cache]})
    assert len(regions) == 1
    addr = cache.data_ptr() + 128
    expected = hashlib.sha256(bytes(cache[128:640].tolist())).hexdigest()
    assert integrity.checksum_memory(regions, [addr], [512]) == expected
    # Two segments in one key hash in order.
    expected_two = hashlib.sha256(bytes(cache[0:64].tolist()) + bytes(cache[512:576].tolist())).hexdigest()
    assert (
        integrity.checksum_memory(
            regions,
            [cache.data_ptr(), cache.data_ptr() + 512],
            [64, 64],
        )
        == expected_two
    )
    integrity.zero_memory(regions, [addr], [512])
    assert int(cache[128:640].abs().sum()) == 0
    with pytest.raises(integrity.IntegrityError):
        integrity.checksum_memory(regions, [cache.data_ptr() + 4000], [512])


def test_verified_store_service_roundtrip_detects_corruption_and_missing_sidecar():
    store = FakeStore()
    service = FakeService(store)
    wrapper = integrity.VerifiedStoreService(service)
    # Mirror the connector hook: replace the service methods with the wrapper.
    service.put = wrapper.put
    service.get = wrapper.get
    source = torch.arange(1024, dtype=torch.uint8)
    destination = torch.zeros(1024, dtype=torch.uint8)
    wrapper.set_regions(integrity.collect_tensor_regions({"layer": source}))
    # Destination uses its own storage; register it too for load verification.
    wrapper.set_regions(integrity.collect_tensor_regions({"source": source, "destination": destination}))
    key = "cdna2.nano.v1.fp.ns@models@tp_rank:0@group:0@hash"
    assert wrapper.put([key], [[source.data_ptr()]], [[1024]], None) == [0]
    assert key in store.data and integrity.sidecar_key(key) in store.data

    assert wrapper.get([key], [[destination.data_ptr()]], [[1024]]) == [1024]
    assert torch.equal(destination, source)

    # Same-size corruption of the payload must fail closed and be cleared.
    store.data[key] = bytes([0xEE]) * 1024
    destination.fill_(7)
    assert wrapper.get([key], [[destination.data_ptr()]], [[1024]]) == [-1]
    assert int(destination.abs().sum()) == 0
    assert key not in store.data and integrity.sidecar_key(key) not in store.data

    # Repair through a fresh put and verify again.
    assert wrapper.put([key], [[source.data_ptr()]], [[1024]], None) == [0]
    destination.zero_()
    assert wrapper.get([key], [[destination.data_ptr()]], [[1024]]) == [1024]
    assert torch.equal(destination, source)

    # Missing sidecar fails closed without trusting the payload.
    store.data.pop(integrity.sidecar_key(key))
    calls = service.get_calls
    assert wrapper.get([key], [[destination.data_ptr()]], [[1024]]) == [-1]
    assert service.get_calls == calls

    # Wrong-size payload is rejected by the underlying store as before.
    store.data[key] = bytes([1]) * 128
    assert wrapper.put([key], [[source.data_ptr()]], [[1024]], None) == [0]
    store.data[key] = bytes([1]) * 128
    assert wrapper.get([key], [[destination.data_ptr()]], [[1024]]) == [-1]

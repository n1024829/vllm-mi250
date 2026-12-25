"""Resume a reduced GDP layer followed by one packed sparse layer."""

import torch

from tests.helpers.mistral5_gdp import reduced_gdp
from tests.helpers.nano_prefix import Namespace, Prefixes, Snapshot
from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5_nano.sparse import Batch, Paged


def packed(tensor):
    return tensor.contiguous().view(torch.uint8).numpy().tobytes()


def restore(snapshot):
    # Clone the state at the fork. Keep immutable completed pages shared
    # until assembling each reader's contiguous CPU test pool.
    data = bytearray(snapshot.states[0])
    conv = torch.frombuffer(data, dtype=cpu.BF, count=3 * 88).view(3, 88)
    memory = torch.frombuffer(data, dtype=torch.float32, offset=3 * 88 * 2).view(2, 4, 8)
    return cpu.GDPState(conv, memory)


def run(tokens, table, config, weights, snapshot=None):
    storage = torch.full((3, 16, 660), 211, dtype=torch.uint8)
    start = 0
    state = None
    if snapshot is not None:
        storage[1].copy_(torch.frombuffer(bytearray(snapshot.pages[0]), dtype=torch.uint8).view(16, 660))
        state = restore(snapshot)
        start = 16
    x = table[list(tokens[start:])]
    hidden, states = cpu.gdp(x, weights, config, state)
    cache = Paged(storage, False)
    n = len(hidden)
    batch = Batch(
        torch.tensor([[1, 2]], dtype=torch.int32),
        torch.arange(16 + start, 16 + start + n),
        torch.zeros(n, dtype=torch.int32),
        torch.arange(start + 1, start + n + 1, dtype=torch.int32),
        start + n,
    )
    attention, _ = cache.forward(
        batch,
        hidden.repeat(1, 512).view(n, 16, 256),
        hidden.repeat(1, 64),
        hidden.repeat(1, 64).view(n, 4, 128),
        hidden.repeat(1, 16),
        hidden[:, :4],
    )
    return hidden, states[-1], storage, attention


def test_cold_and_shared_prefix_continuation_are_bit_exact():
    rng = torch.Generator().manual_seed(70)
    cfg, weights = reduced_gdp(rng)
    table = torch.randn(64, 8, generator=rng).bfloat16()
    scope = Namespace("one", "build")
    prefix = tuple(range(16))
    _, state, storage, _ = run(prefix, table, cfg, weights)
    snapshot = Snapshot((packed(storage[1]),), (packed(state.conv) + packed(state.memory),))
    store = Prefixes(snapshot.nbytes, block=16, sparse_layers=1, recurrent_layers=1, state_bytes=784)
    assert store.publish(scope, prefix, snapshot)
    state.conv.zero_()
    state.memory.zero_()
    storage.fill_(0)

    readers = []
    for suffix in ((17,), (41, 42, 20), (63, 1, 2, 3)):
        prompt = prefix + suffix
        boundary, hit = store.resume(scope, prompt)
        assert boundary == 16 and hit is snapshot
        readers.append((prompt, hit))
    store.invalidate(scope)
    assert store.used == 0
    cancelled = restore(readers.pop()[1])
    cancelled.conv.fill_(float("nan"))
    cancelled.memory.fill_(float("nan"))
    for prompt, hit in readers:
        fresh, final, expected, y = run(prompt, table, cfg, weights)
        resumed, current, actual, result = run(prompt, table, cfg, weights, hit)
        assert torch.equal(fresh[16:], resumed)
        assert torch.equal(final.conv, current.conv) and torch.equal(final.memory, current.memory)
        assert torch.equal(expected, actual) and torch.equal(y[16:], result)


def test_four_turns_evict_and_refill_with_unrelated_histories():
    rng = torch.Generator().manual_seed(74)
    cfg, weights = reduced_gdp(rng)
    table = torch.randn(64, 8, generator=rng).bfloat16()
    sessions = [Namespace(str(i), "build") for i in range(4)]
    prefixes = [tuple(range(16)), tuple(range(16)), tuple(range(1, 17)), tuple(range(16, 32))]

    def snapshot(tokens):
        _, state, storage, _ = run(tokens, table, cfg, weights)
        return Snapshot((packed(storage[1]),), (packed(state.conv) + packed(state.memory),))

    store = Prefixes(4 * (16 * 660 + 784), block=16, sparse_layers=1, recurrent_layers=1, state_bytes=784)
    held = []
    for i, (scope, prefix) in enumerate(zip(sessions, prefixes, strict=True)):
        prompt = prefix + tuple(range(40, 41 + i))
        assert store.resume(scope, prompt) == (0, None)
        assert store.publish(scope, prefix, snapshot(prefix))
        for miss in (prefix, prefix[:-1] + (63, 40)):
            assert store.resume(scope, miss) == (0, None)
        end, hit = store.resume(scope, prompt)
        assert end == 16
        held.append((prompt, hit))

    # Evict the oldest indexed checkpoint, then cancel a different reader.
    replacement = tuple(range(32, 48))
    assert store.publish(sessions[1], replacement, snapshot(replacement))
    assert store.resume(sessions[0], held[0][0]) == (0, None)
    abandoned = restore(held[1][1])
    abandoned.memory.fill_(float("nan"))
    abandoned.conv.zero_()
    prompt = replacement + (55, 56)
    end, hit = store.resume(sessions[1], prompt)
    assert end == 16
    held[1] = prompt, hit
    for prompt, hit in reversed(held):
        cold, state, pages, scores = run(prompt, table, cfg, weights)
        warm, resumed, actual, suffix = run(prompt, table, cfg, weights, hit)
        assert torch.equal(cold[16:], warm) and torch.equal(scores[16:], suffix)
        assert torch.equal(state.memory, resumed.memory) and torch.equal(state.conv, resumed.conv)
        assert torch.equal(pages, actual)

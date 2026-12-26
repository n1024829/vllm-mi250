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
    pages = (len(tokens) + 15) // 16
    storage = torch.full((pages + 1, 16, 660), 211, dtype=torch.uint8)
    start = 0
    state = None
    if snapshot is not None:
        for index, page in enumerate(snapshot.pages, start=1):
            storage[index].copy_(torch.frombuffer(bytearray(page), dtype=torch.uint8).view(16, 660))
        state = restore(snapshot)
        start = 16 * len(snapshot.pages)
    x = table[list(tokens[start:])]
    hidden, states = cpu.gdp(x, weights, config, state)
    cache = Paged(storage, False)
    n = len(hidden)
    batch = Batch(
        torch.arange(1, pages + 1, dtype=torch.int32)[None, :],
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


def test_two_page_turn_reuses_only_complete_matching_pages():
    rng = torch.Generator().manual_seed(741)
    cfg, weights = reduced_gdp(rng)
    table = torch.randn(64, 8, generator=rng).bfloat16()
    scope = Namespace("multi", "build")
    prefix = tuple(range(32))
    store = Prefixes(3 * 16 * 660 + 2 * 784, block=16, sparse_layers=1, recurrent_layers=1, state_bytes=784)
    for end in (16, 32):
        _, state, storage, _ = run(prefix[:end], table, cfg, weights)
        snapshot = Snapshot(
            tuple(packed(page) for page in storage[1:]),
            (packed(state.conv) + packed(state.memory),),
        )
        assert store.publish(scope, prefix[:end], snapshot)
    assert store.used == store.budget

    # An exact hit must still regenerate the final token's logits. A changed
    # second page must restore both sparse and recurrent state at row 16.
    for prompt, expected in (
        (prefix, 16),
        (prefix + (42, 43), 32),
        (prefix[:25] + (63,) + prefix[26:] + (42, 43), 16),
    ):
        end, hit = store.resume(scope, prompt)
        assert end == expected
        cold, state, pages, attention = run(prompt, table, cfg, weights)
        warm, resumed, actual, suffix = run(prompt, table, cfg, weights, hit)
        assert torch.equal(cold[end:], warm) and torch.equal(attention[end:], suffix)
        assert torch.equal(state.conv, resumed.conv) and torch.equal(state.memory, resumed.memory)
        assert torch.equal(pages, actual)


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


def test_divergent_turns_survive_generation_retirement():
    rng = torch.Generator().manual_seed(7403)
    cfg, weights = reduced_gdp(rng)
    table = torch.randn(64, 8, generator=rng).bfloat16()
    common = tuple(range(16))
    branches = (common + tuple(range(16, 32)), common + tuple(range(32, 48)))
    old, peer, new = Namespace("a", "v1"), Namespace("b", "v1"), Namespace("a", "v2")
    store = Prefixes(200000, block=16, sparse_layers=1, recurrent_layers=1, state_bytes=784)

    def publish(scope, prompt, source=None):
        _, state, pages, _ = run(prompt, table, cfg, weights, source)
        snap = Snapshot(
            tuple(packed(page) for page in pages[1:]),
            (packed(state.conv) + packed(state.memory),),
        )
        assert store.publish(scope, prompt, snap)
        return snap

    base = publish(old, common)
    publish(peer, common)
    for branch in branches:
        end, hit = store.resume(old, branch)
        assert end == 16 and hit == base
        publish(old, branch, hit)

    held = []
    for branch in branches:
        prompt = branch + (55, 56, 57)
        end, hit = store.resume(old, prompt)
        assert end == 32
        held.append((prompt, hit))
        assert store.resume(peer, prompt) == (16, base)
        assert store.resume(new, prompt) == (0, None)

    store.invalidate(old)
    assert store.used == base.nbytes
    publish(new, common)
    for prompt, hit in reversed(held):
        assert store.resume(old, prompt) == (0, None)
        assert store.resume(new, prompt) == store.resume(peer, prompt) == (16, base)
        cold, state, pages, scores = run(prompt, table, cfg, weights)
        warm, resumed, actual, suffix = run(prompt, table, cfg, weights, hit)
        assert torch.equal(cold[32:], warm) and torch.equal(scores[32:], suffix)
        assert torch.equal(state.conv, resumed.conv) and torch.equal(state.memory, resumed.memory)
        assert torch.equal(pages, actual)

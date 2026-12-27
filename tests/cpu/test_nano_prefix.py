from types import SimpleNamespace

import pytest

from tests.helpers.nano_prefix import Namespace, Prefixes, Snapshot

A = Namespace("tenant-a", "target-v1")
B = Namespace("tenant-b", "target-v1")
TOKENS = tuple(range(32))
PAGE = bytes(16 * 660)
ONE = Snapshot((PAGE,), (bytes(8),))
TWO = Snapshot((PAGE, PAGE), (bytes(8),))


def pool(size=ONE.nbytes + TWO.nbytes):
    return Prefixes(size, block=16, sparse_layers=1, recurrent_layers=1, state_bytes=8)


def test_exact_boundary_partial_match_and_regenerate_logits():
    store = pool()
    assert store.publish(A, TOKENS[:16], ONE)
    assert store.publish(A, TOKENS, TWO)
    assert store.resume(A, TOKENS + (1,)) == (32, TWO)
    assert store.resume(A, TOKENS) == (16, ONE)
    assert store.resume(A, TOKENS[:31] + (2, 3)) == (16, ONE)
    assert store.resume(A, TOKENS[:16]) == (0, None)
    assert store.resume(A, (1,) + TOKENS) == (0, None)
    assert store.resume(B, TOKENS + (1,)) == (0, None)
    assert store.resume(Namespace("tenant-a", "target-v2"), TOKENS + (1,)) == (0, None)
    assert store.used == store.budget


def test_eviction_cancellation_and_conflicting_replacement():
    store = pool(2 * ONE.nbytes)
    prefix = TOKENS[:16]
    for ns in (A, B):
        assert store.publish(ns, prefix, ONE)
    _, reader = store.resume(A, TOKENS)
    assert store.publish(A, TOKENS[16:], ONE)
    assert store.resume(B, TOKENS) == (0, None)
    assert store.publish(A, prefix, ONE) and store.used == store.budget
    with pytest.raises(ValueError, match="Conflicting"):
        store.publish(A, prefix, Snapshot((PAGE,), (b"x" * 8,)))
    assert store.used == 0 and store.resume(A, TOKENS) == (0, None)
    assert reader is ONE  # old readers keep immutable data until released
    assert not pool(ONE.nbytes - 1).publish(A, prefix, ONE)


@pytest.mark.parametrize(
    "corrupt",
    [
        Snapshot((), ONE.states),
        Snapshot(ONE.pages, ()),
        Snapshot(ONE.pages, (bytearray(8),)),
        Snapshot((PAGE[:-1],), ONE.states),
        Snapshot(ONE.pages, (bytes(7),)),
    ],
)
def test_missing_or_mutable_components(corrupt):
    store = pool()
    with pytest.raises(ValueError):
        store.publish(A, TOKENS[:16], corrupt)
    assert store.used == 0


def test_no_implicit_namespace_or_partial_publication():
    with pytest.raises(ValueError):
        Namespace("", "build")
    store = pool()
    for scope, tokens in [(None, TOKENS), (A, TOKENS[:15]), (A, (True,) * 16), (A, (-1,) * 16)]:
        with pytest.raises(ValueError):
            store.publish(scope, tokens, ONE)
    assert store.used == 0


def test_reject_mutable_envelope_even_with_immutable_payloads():
    store = pool()
    forged = SimpleNamespace(pages=TWO.pages, states=TWO.states, nbytes=0)
    with pytest.raises(ValueError, match="mutable"):
        store.publish(A, TOKENS, forged)
    assert store.used == 0 and store.resume(A, TOKENS + (7,)) == (0, None)


@pytest.mark.parametrize("already_present", [False, True])
def test_late_completion_cannot_resurrect_retired_generation(already_present):
    store = pool()
    prefix = TOKENS[:16]
    if already_present:
        assert store.publish(A, prefix, ONE)
    store.invalidate(A)
    current = Namespace(A.tenant, "target-v2")
    assert store.publish(current, prefix, ONE)
    with pytest.raises(ValueError, match="Retired"):
        store.publish(Namespace(A.tenant, A.build), TOKENS, TWO)
    assert store.used == ONE.nbytes
    assert store.resume(A, TOKENS + (1,)) == (0, None)
    assert store.resume(current, TOKENS) == (16, ONE)

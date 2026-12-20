import pytest

from vllm_cdna2.catalog import DATA
from vllm_cdna2.io import read
from vllm_cdna2.models.mistral5 import mistral5_store as store


@pytest.mark.parametrize(
    "name,total,reuse,tensors,segments",
    [
        ("nano", 5099696128, 249142784, 2083, 8),
        ("flash", 12427241984, 787836928, 2074, 5),
    ],
)
def test_complete_draft_locks(name, total, reuse, tensors, segments):
    model, lock = store.m5.fixture(name, draft=True)
    full = read(DATA / f"mistral5-{name}-full.lock.json")
    assert full["model"] == model["id"] and full["revision"] == model["revision"]
    assert full["tensors"] == tensors and full["size"] == total
    assert full["reused"] == reuse == sum(t["length"] for t in lock["ranges"].values())
    assert len(full["sha256"]) == segments
    assert all(len(bytes.fromhex(h)) == 32 for h in full["sha256"] + [full["layout"]])


def test_range_plan_never_fetches_prefix_twice_or_includes_gaps(monkeypatch):
    monkeypatch.setattr(store, "CHUNK", 3)

    def entry(offset, file="a"):
        return dict(offset=offset, length=8, dtype="U8", shape=[8], file=file)

    entries = {
        "mtp_k": entry(0),
        "output.weight": entry(8),
        "ignored": entry(16),
        "tok_embeddings.weight": entry(24),
        "mtp_x": entry(0, "b"),
    }
    plan, spans = store.draft_plan(entries)
    assert [(s["file"], s["offset"], s["length"]) for s in spans] == [("a", 0, 16), ("a", 24, 8), ("b", 0, 8)]
    existing = {"output.weight": dict(length=5), "mtp_k": dict(length=8)}
    jobs = list(store.tasks(plan, spans, existing))
    assert sum(n for _, _, n, k in jobs if k is None) == 19
    assert [(i, j) for i, p, n, _ in jobs for j in range(p, p + n)] == [
        (i, j) for i, s in enumerate(spans) for j in range(s["length"])
    ]
    with pytest.raises(ValueError):
        list(store.tasks(plan, spans, {"mtp_k": dict(length=9)}))


def test_invalid_or_ignored_range_is_rejected(monkeypatch):
    class Response:
        status = 200
        headers = {}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self, count):
            pytest.fail("Should reject a whole-shard response before reading")

    monkeypatch.setattr(store.urllib.request, "urlopen", lambda *args, **kw: Response())
    with pytest.raises(ValueError, match="Bad range"):
        store.download("https://example.invalid/t", 10, 5, 100)
    with pytest.raises(ValueError, match="Invalid checkpoint"):
        store.download("https://example.invalid/t", 99, 5, 100)

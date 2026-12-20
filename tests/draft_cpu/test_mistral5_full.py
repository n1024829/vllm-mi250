import itertools

import pytest
import torch

from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5 import mistral5_draft as draft
from vllm_cdna2.models.mistral5 import mistral5_fast as fast
from vllm_cdna2.models.mistral5 import mistral5_spec as spec
from vllm_cdna2.models.mistral5 import mistral5_target as target
from vllm_cdna2.models.mistral5 import mistral5_vocab as vocab
from vllm_cdna2.models.mistral5.mistral5 import fixture
from vllm_cdna2.models.mistral5.mistral5_context import SparseHistory


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_tiled_logits_and_cross_rank_ties(tp):
    gen = torch.Generator().manual_seed(3)
    weight = torch.randint(-8, 9, (128, 32), generator=gen).to(cpu.BF)
    h = torch.randint(-8, 9, (1, 32), generator=gen).to(cpu.BF)
    weight[[3, 15, 16, 80, 127]] = h * 16
    ref = h.float() @ weight.float().T
    assert torch.equal(vocab.logits(h, weight, tp=tp, tile=11), ref)
    assert vocab.greedy(h, weight, tp=tp, tile=11) == 3
    for k in (1, 5, 10, 65):
        values, ids = vocab.distributed_topk(ref[0], k, tp)
        assert torch.equal(ids, ref[0].argsort(stable=True, descending=True)[:k])
        assert torch.equal(values, ref[0, ids])
    weight[-1, 0] = torch.nan
    with pytest.raises(ValueError, match="Non-finite"):
        vocab.greedy(h, weight, tp=tp)


@pytest.mark.parametrize("width", [1, 2, 3])
def test_verify_every_acceptance_and_later_coincidental_matches(width):
    for matched in itertools.product((True, False), repeat=width):
        n = next((i for i, hit in enumerate(matched) if not hit), width)
        proposed = [i if hit else 99 for i, hit in enumerate(matched)]
        result = spec.verify(proposed, list(range(width + 1)))
        assert result.accepted == n and result.emitted == tuple(range(n + 1))
        assert result.bonus == (n == width)
    with pytest.raises(ValueError):
        spec.verify([1] * width, [1] * width)


def test_sampled_residual_correction_and_bonus():
    gen = torch.Generator().manual_seed(55)
    q = torch.eye(4)[:3]
    p = torch.eye(4)
    for n in range(4):
        expected = p.clone()
        expected[n] = p[3]
        result = spec.sample_verify([0, 1, 2], expected, q, gen)
        assert result == spec.Decision(n, (*range(n), 3), n == 3)
    with pytest.raises(ValueError, match="Impossible"):
        spec.sample_verify([1, 0, 2], p, q, gen)
    with pytest.raises(ValueError):
        spec.sample_verify([0], p[:2], q[:1] * 2, gen)


def test_sampling_restores_target_distribution():
    gen = torch.Generator().manual_seed(11)
    p = torch.tensor([[0.55, 0.15, 0.3], [0.2, 0.5, 0.3]])
    q = torch.tensor([[0.05, 0.75, 0.2]])
    draws = torch.multinomial(q[0], 4000, replacement=True, generator=gen)
    output = [spec.sample_verify([t], p, q, gen).emitted[0] for t in draws.tolist()]
    torch.testing.assert_close(torch.tensor(output).bincount() / len(output), p[0], rtol=0, atol=0.026)


def test_depth_and_round_summary():
    r = spec.summarize([(1, 0), (2, 1), (3, 3)])
    assert r["by_position"] == [2 / 3, 1 / 2, 1.0] and r["rate"] == 4 / 6 and r["full"] == 1 / 3
    assert spec.depth_choice([0, 0, 0], [1] * 4, [0.1] * 3)[0] == 0
    assert spec.depth_choice([1, 1, 1], [1] * 4, [0.1] * 3)[0] == 3
    assert spec.depth_choice([1, 0, 0], [1] * 4, [0.1] * 3)[0] == 1
    with pytest.raises(ValueError):
        spec.summarize([(1, 2)])


def test_greedy_replay_rebuilds_only_committed_cache(monkeypatch):
    cfg = {"dim": 12, "mtp": {"dsa": {"topk": 32}}}
    w = {"output.weight": torch.eye(12)}
    tokens = list(range(11))
    h = torch.eye(12)[1:11]
    committed = []

    def prepare(token, hidden, cache, w, cfg):
        assert token == int(hidden.argmax())
        assert (cache or []) == list(range(1, token))
        committed.append(token)
        return [list(range(1, token + 1))]

    def step(state, w, cfg, pool, *, head):
        token, hidden, cache = state
        choice = 11 if token == 3 else min(11, token + 1)
        next_id = head(torch.eye(12)[choice : choice + 1], w["output.weight"])
        return None, (next_id, hidden, (cache or []) + [-1])

    monkeypatch.setattr(draft, "prepare", prepare)
    monkeypatch.setattr(draft, "optimized_step", step)
    result = spec.replay(tokens, h, 2, w, cfg)
    assert result["events"][0]["accepted"] == 1
    assert result["events"][1]["bonus"]
    assert result["emitted"] == tokens[2:]
    assert committed == list(range(1, 8))
    committed.clear()
    short = spec.replay(tokens, h, 2, w, cfg, margin=2.0)
    assert all(len(event["proposed"]) == 1 for event in short["events"])
    singleton = spec.replay(tokens[:4], h[:3], 2, w, cfg)
    assert singleton["summary"] is None and singleton["emitted"] == [2, 3]
    with pytest.raises(ValueError, match="mismatch"):
        spec.replay(tokens, h.flip(0), 2, w, cfg)


@pytest.mark.parametrize("name,physical,count", [("nano", 44, 28), ("flash", 56, 36)])
def test_target_layer_ownership_and_retained_router(name, physical, count):
    model, _ = fixture(name)
    layers = list(target.layer_plan(model["config"]))
    assert len(layers) == physical and sum(moe for _, _, moe in layers) == count
    assert layers[5] == (5, "*", True)
    t = {"gate.weight": torch.ones(512, 32, dtype=cpu.BF)}
    assert fast.prepare(t)["gate.weight"] is t["gate.weight"]


def test_target_range_shapes_offsets_and_strict_budget(tmp_path):
    parts = {
        "a": dict(file="a", offset=1, length=8),
        "b": dict(file="a", offset=9, length=4),
        "c": dict(file="a", offset=14, length=3),
        "d": dict(file="b", offset=17, length=1),
    }
    blocks = target.ranges(parts)
    assert [b[:3] for b in blocks] == [["a", 1, 12], ["a", 14, 3], ["b", 17, 1]]
    bank = object.__new__(target.TargetBank)
    bank.root, bank.local, bank.fetched, bank.cap = tmp_path, {}, 0, 0
    with pytest.raises(FileNotFoundError):
        bank.get(parts)
    bank.cap = 15
    with pytest.raises(ValueError, match="cap"):
        bank.get(parts)
    assert bank.fetched == 0 and not list(tmp_path.iterdir())


def test_sparse_cache_rollback_does_not_reuse_rejected_values():
    cache = SparseHistory(3, {"fp8_kv_cache": False})
    cache.end = 3
    cache.kv.fill_(1.0)
    cache.kv[2].fill_(3.0)
    cache.rollback(2)
    q = torch.zeros(2, 256)
    assert (cache.gather(q, torch.arange(2), len(cache)) == 1).all()
    with pytest.raises(ValueError):
        cache.gather(q, torch.arange(3), len(cache))
    with pytest.raises(ValueError):
        cache.rollback(3)


def test_target_bank_download_once_and_reject_mutation(monkeypatch, tmp_path):
    from vllm_cdna2.models.mistral5 import mistral5_store

    parts = {
        "a": dict(file="shard", offset=1, length=4, dtype="U8", shape=[4]),
        "b": dict(file="shard", offset=5, length=4, dtype="U8", shape=[4]),
    }
    bank = object.__new__(target.TargetBank)
    bank.root, bank.local, bank.fetched, bank.cap = tmp_path, {}, 0, 8
    bank.lock = dict(id="test", revision="test", shards={"shard": dict(size=9)})
    bank.verified = {}
    calls = []

    def download(url, start, length, total):
        calls.append((start, length, total))
        return bytes(range(start, start + length))

    monkeypatch.setattr(mistral5_store, "download", download)
    assert bank.get(parts)["b"].tolist() == [5, 6, 7, 8]
    assert bank.fetched == 8
    bank.cap, bank.fetched, bank.verified = 0, 0, {}
    assert bank.get(parts)["a"].tolist() == [1, 2, 3, 4]
    assert calls == [(1, 8, 9)]
    bank.verified.clear()
    next(tmp_path.glob("*.bin")).write_bytes(bytes(8))
    with pytest.raises(ValueError, match="Invalid target cache"):
        bank.get(parts)


def test_sequential_cpu_target_generates_and_resets():
    # Tiny dense text stack exercises tied-in vocabulary projection, residual
    # writes and final readout independently of the staged mixer tests.
    cfg = dict(
        dim=32,
        n_layers=1,
        hybrid_layer_pattern="-",
        norm_eps=1e-5,
        residual={"wide_residual": {"retention": {"max_forget": 0.1}}},
        squared_relu_tanh_clamp_scale=16.0,
    )
    eye = torch.eye(32, dtype=cpu.BF)
    w = {"tok_embeddings.weight": eye, "output.weight": eye}

    class Bank:
        core = {
            "norm.weight": torch.ones(32),
            "wide_residual_readout.read_logit": torch.zeros(3),
            "layers.0.ffn.ffn.w1.weight": eye,
            "layers.0.ffn.ffn.w2.weight": eye,
            "layers.0.ffn_norm.weight": torch.ones(32),
            "layers.0.ffn_connection.reader.read_logit": torch.zeros(3),
            "layers.0.ffn_connection.writer.write_logit": torch.zeros(3),
            "layers.0.ffn_connection.writer.discount.retention_logit": torch.zeros(3),
        }

        def get(self, group):
            return group

    for token in (5, 11):
        model = target.TextTarget(cfg, w, Bank(), 5)
        sequence, states = target.generate(model, [1, token], 3)
        assert sequence == [1, token, token, token, token]
        assert states.argmax(-1).tolist() == sequence[:-1]

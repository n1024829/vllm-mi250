from types import SimpleNamespace

import pytest
import torch

from vllm_cdna2.io import read, save, sha
from vllm_cdna2.models.mistral5_flash import history as h


class Tiny:
    def __init__(self, bank, cfg, embedding, wait=0):
        self.embedding = embedding
        self.next_position = 0

    def step(self, token, position):
        assert position == self.next_position
        self.next_position += 1
        return self.embedding[token : token + 1], str(position)


def fake_flash(monkeypatch):
    weights = torch.eye(8, dtype=torch.bfloat16)
    cfg = dict(dim=8, dsa=dict(fp8_kv_cache=True, topk=2048), mtp=dict(dsa=dict(topk=2048)))
    manifest = dict(model="flash", revision="fixture")

    def load(root, name):
        return cfg, {"output.weight": weights, "tok_embeddings.weight": weights}, manifest

    bank = SimpleNamespace(lock=dict(id="flash", revision="fixture"), verified={})
    enc = SimpleNamespace(n_vocab=8, encode_ordinary=lambda prompt: [3, 5])
    monkeypatch.setattr(h.store, "load", load)
    monkeypatch.setattr(h.vocab, "tokenizer", lambda p: enc)
    monkeypatch.setattr(h.target, "TargetBank", lambda *args: bank)
    monkeypatch.setattr(h, "Flash", Tiny)
    return bank


def test_trajectory_and_offline_replay(monkeypatch, tmp_path):
    fake_flash(monkeypatch)
    out = tmp_path / "out"
    result, hidden = h.run(tmp_path, out)
    assert result["tokens"] == [1, 3, 5, 5, 5, 5]
    assert not result["acceptance_measured"]
    assert [row["position"] for row in result["rows"]] == list(range(5))
    assert [row["next_position"] for row in result["rows"] if "token" in row] == [3, 4, 5]
    assert hidden.shape == (5, 8)
    expected = sha(out / "manifest.json")
    replay, restored = h.run(tmp_path, out, expected=expected)
    assert replay == result and torch.equal(restored, hidden)
    with pytest.raises(FileExistsError):
        h.run(tmp_path, out)
    with pytest.raises(ValueError, match="offline mode"):
        h.run(tmp_path, out, budget=1, expected=expected)


@pytest.mark.parametrize("mutation", ["position", "token", "logprob", "hidden", "weights", "digest"])
def test_reject_changed_fixture(monkeypatch, tmp_path, mutation):
    bank = fake_flash(monkeypatch)
    out = tmp_path / "out"
    h.run(tmp_path, out)
    path = out / "manifest.json"
    original = sha(path)
    report = read(path)
    if mutation == "hidden":
        (out / "history.safetensors").write_bytes(b"truncated")
    elif mutation == "weights":
        bank.lock["revision"] = "different"
    elif mutation == "digest":
        original = "0" * 64
    else:
        report["rows"][-1][mutation] += 1
        save(path, report)
        original = sha(path)
    with pytest.raises(ValueError):
        h.run(tmp_path, out, expected=original)


def test_reject_score_and_winner_drift(monkeypatch):
    head = torch.eye(4, dtype=torch.bfloat16)
    hidden = head[:1]
    assert h.decision(hidden, head)["token"] == 0
    for score in (0.01, 2.0, float("nan")):
        logits = hidden.float()
        logits[0, 2] = score
        monkeypatch.setattr(h.vocab, "logits", lambda *args: logits)
        with pytest.raises(ValueError, match="score"):
            h.decision(hidden, head)


def test_minimum_history_and_upper_bound():
    weights = torch.eye(4, dtype=torch.bfloat16)
    model = Tiny(None, None, weights)
    with pytest.raises(ValueError, match="limit"):
        h.generate(model, [1], h.MAX_POSITIONS + 1, weights)
    with pytest.raises(ValueError, match="EOS"):
        h.generate(model, [1, 2], 3, weights)


def test_offline_budget_and_cached_prefix(tmp_path):
    bank = SimpleNamespace(
        core={"a": dict(file="f", offset=1, length=10)}, local={}, fetched=0, cap=9, root=tmp_path
    )
    with pytest.raises(ValueError, match="10 missing"):
        h.Core(bank)
    assert not list(tmp_path.iterdir()) and bank.fetched == 0
    bank.local = {"a": torch.ones(1)}
    assert h.Core(bank).get("a") is bank.local["a"]


def test_real_layer_dispatch_and_control_failure(monkeypatch, tmp_path):
    dtype = torch.bfloat16
    cfg = dict(
        hybrid_layer_pattern="-",
        n_layers=1,
        norm_eps=1e-5,
        squared_relu_tanh_clamp_scale=16.0,
        residual=dict(wide_residual=dict(retention=dict(max_forget=0.5))),
    )
    embedding = torch.eye(32, dtype=dtype)
    tensors = {
        "norm.weight": torch.ones(32, dtype=dtype),
        "wide_residual_readout.read_logit": torch.zeros(3, dtype=dtype),
        "layers.0.ffn_connection.reader.read_logit": torch.zeros(3, dtype=dtype),
        "layers.0.ffn_connection.writer.write_logit": torch.zeros(3, dtype=dtype),
        "layers.0.ffn_connection.writer.discount.retention_logit": torch.zeros(3, dtype=dtype),
        "layers.0.ffn_norm.weight": torch.ones(32, dtype=dtype),
        "layers.0.ffn.ffn.w1.weight": embedding.repeat(9, 1),
        "layers.0.ffn.ffn.w2.weight": embedding.repeat(1, 9),
    }
    bank = SimpleNamespace(core=tensors, local=tensors, root=tmp_path)
    model = h.Flash(bank, cfg, embedding)
    with pytest.raises(ValueError, match="position"):
        model.step(4, 1)
    hidden, _ = model.step(4, 0)
    assert hidden.argmax().item() == 4

    def corrupt(raw):
        return {**raw, "ffn.ffn.w2.weight": torch.zeros_like(raw["ffn.ffn.w2.weight"])}

    monkeypatch.setattr(h.fast, "prepare", corrupt)
    with pytest.raises(ValueError, match="position 1, layer 0"):
        model.step(4, 1)


def test_wait_for_external_stager_requires_receipt(tmp_path, monkeypatch):
    file = "consolidated-00003-of-00013.safetensors"
    bank = SimpleNamespace(
        core={"a": dict(file=file, offset=1, length=10)},
        local={},
        root=tmp_path,
        _block=lambda spec: {"a": 123},
    )
    model = h.Core(bank, wait=1)
    model.deadline = 0
    with pytest.raises(FileNotFoundError, match="verified core"):
        model.get("a")
    model.deadline = float("inf")
    monkeypatch.setattr(h.time, "sleep", lambda n: save(tmp_path / f"{file[:18]}-1-10.json", {}))
    assert model.get("a") == 123


def test_resume_prefix_with_sparse_and_recurrent_state(tmp_path):
    from vllm_cdna2.models.mistral5_flash.journal import Journal

    file = tmp_path / "consolidated-00003-1-3.bin"
    file.write_bytes(b"abc")
    save(
        file.with_suffix(".json"),
        dict(file="consolidated-00003-of-00013.safetensors", offset=1, length=3, sha256=sha(file)),
    )

    def model():
        return SimpleNamespace(
            bank=SimpleNamespace(verified={}, root=tmp_path),
            cfg={"hybrid_layer_pattern": "M*"},
            states={0: (None, None), 1: (h.SparseHistory(4, {"fp8_kv_cache": True}), [])},
            position=0,
        )

    journal = Journal(tmp_path / "progress", ["tiny", 4])
    original = model()
    assert journal.restore(original, [1]) == ([1], [], [])
    original.bank.verified[file] = sha(file)
    original.states[0] = tuple(h.cpu.GDPState(torch.full((4,), i), torch.ones(3)) for i in (0, 1))
    sparse, control = original.states[1]
    sparse.index[0].fill_(7)
    sparse.kv[0].fill_(8)
    sparse.end = 1
    control.append(sparse.kv[:1].clone())
    hidden = torch.ones(1, 4, dtype=torch.bfloat16)
    row = dict(input_id=1, position=0, hidden=h.fingerprint(hidden), next_position=1, token=4)
    journal.save(original, [1, 4], [hidden], [row])
    resumed = model()
    tokens, words, rows = journal.restore(resumed, [1])
    assert tokens == [1, 4] and rows == [row] and torch.equal(words[0], hidden)
    assert resumed.position == 1 and resumed.bank.verified == original.bank.verified
    assert resumed.states[0][1].conv.tolist() == [1] * 4
    sparse, control = resumed.states[1]
    assert sparse.end == 1 and sparse.index[0].eq(7).all() and sparse.kv[0].eq(8).all()
    assert torch.equal(sparse.kv[:1], control[0])
    with pytest.raises(ValueError, match="settings"):
        Journal(tmp_path / "progress", ["other"]).restore(model(), [1])
    file.write_bytes(b"bad")
    with pytest.raises(ValueError, match="range"):
        journal.restore(model(), [1])
    journal.pointer.with_name("state-1.safetensors").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="continuation"):
        journal.restore(model(), [1])


def test_normalization_versions_keep_the_same_greedy_token():
    hidden = torch.ones(1, 1, dtype=torch.bfloat16)
    head = torch.tensor([[1], [0], [0]], dtype=torch.bfloat16)
    row = h.decision(hidden, head)
    old = h.decision(hidden, head, schema=1)
    assert row["token"] == old["token"] == 0
    assert row["logprob"] == row["reference"]
    assert old["logprob"] == float(head[:, 0].float().log_softmax(0)[0])


def test_legacy_and_unknown_history_versions(monkeypatch, tmp_path):
    fake_flash(monkeypatch)
    out = tmp_path / "history"
    report, _ = h.run(tmp_path, out)
    assert report["schema"] == 2
    path = out / "manifest.json"
    report["schema"] = 1
    for row in report["rows"]:
        if "token" in row:
            head = torch.eye(8, dtype=torch.bfloat16)
            row.update(h.decision(head[5:6], head, schema=1))
    save(path, report)
    assert h.run(tmp_path, out, expected=sha(path))[0] == report
    for invalid in (3, True):
        save(path, dict(report, schema=invalid))
        with pytest.raises(ValueError, match="schema"):
            h.run(tmp_path, out, expected=sha(path))

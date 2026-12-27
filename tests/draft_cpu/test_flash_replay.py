"""Reduced Flash MTP. Exercise both projection paths without any staged tensors."""

import pytest
import torch
from safetensors.torch import save_file

from vllm_cdna2.io import digest, save, sha
from vllm_cdna2.models.mistral5 import mistral5 as fixtures
from vllm_cdna2.models.mistral5_flash import replay


def tiny():
    cfg = fixtures.fixture("flash")[0]["config"]
    cfg.update(vocab_size=32, dim=32, n_heads=1)
    cfg["moe"].update(num_experts=2, num_experts_per_tok=1, expert_latent_dim=32, expert_hidden_dim=32)
    cfg["mtp"]["dsa"]["n_heads"] = 1
    gen = torch.Generator().manual_seed(41)

    def matrix(n, k=32):
        return (torch.randn(n, k, generator=gen) * 0.01).bfloat16()

    eye = torch.eye(32, dtype=torch.bfloat16)
    w = {k: eye for k in replay.store.VOCAB}
    w["mtp_linear.weight"] = torch.cat([eye, eye], 1)
    for k in ("mtp_norm", "mtp_norm_e", "mtp_norm_h"):
        w[k + ".weight"] = torch.ones(32).bfloat16()
    t = {
        "attention_norm.weight": torch.ones(32),
        "ffn_norm.weight": torch.ones(32),
        "attention.wq.weight": matrix(256),
        "attention.wk.weight": matrix(256),
        "attention.wv.weight": matrix(256),
        "attention.wo.weight": matrix(32, 256),
        "attention.indexer.q_input_norm.weight": torch.ones(32),
        "attention.indexer.q_input_norm.bias": torch.zeros(32),
        "attention.indexer.k_norm.weight": torch.ones(128),
        "attention.indexer.k_norm.bias": torch.zeros(128),
        "attention.indexer.wq_b.weight": matrix(128),
        "attention.indexer.wk.weight": matrix(128),
        "attention.indexer.weights_proj.weight": matrix(1),
        "shared_experts.w1.weight": matrix(32),
        "shared_experts.w2.weight": matrix(32),
        "gate.weight": matrix(2),
        "router_biases": torch.zeros(2),
        "routed_expert_down_proj.weight": matrix(32),
        "routed_expert_up_proj.weight": matrix(32),
        "routed_expert_norm.weight": torch.ones(32),
    }
    for e in range(2):
        for i in (1, 2):
            name = f"experts.{e}.w{i}."
            t[name + "weight"] = torch.randint(256, (32, 16), generator=gen, dtype=torch.uint8)
            t[name + "weight_scale"] = torch.full((32, 1), 121, dtype=torch.uint8)
    w.update({"mtp_layers.0." + k: v for k, v in t.items()})
    return cfg, w


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_mutable_sparse_matches_prepared_after_every_rejection(depth):
    cfg, w = tiny()
    for hits in range(depth + 1):
        # The draft strongly prefers repeating the current input. Force the next teacher change.
        tokens = [1, 4] + [9] * (hits + 1) + [31] * (depth + 2) + [8, 19, 14]
        hidden = w["output.weight"][tokens[1:]]
        data = replay.audit(tokens, hidden, 2, cfg, w, depth)
        assert data["rounds"][0] == (depth, hits)
        assert data["committed"] == len(hidden)
        assert sum(1 + n for _, n in data["rounds"]) + data["target_only_tail"] + 1 == len(tokens) - 2


@pytest.mark.parametrize("damage", ["index", "teacher"])
def test_changed_committed_index_fails(monkeypatch, damage):
    cfg, w = tiny()
    tokens = [1, 8, 9, 9, 14]
    original = replay.SparseHistory.rollback

    def corrupt(self, prefix):
        original(self, prefix)
        if damage == "index":
            self.index[0, 0] ^= 1
        else:
            self.kv[prefix - 1, 0] += 1

    monkeypatch.setattr(replay.SparseHistory, "rollback", corrupt)
    with pytest.raises(ValueError, match="Stale"):
        replay.audit(tokens, w["output.weight"][tokens[1:]], 2, cfg, w, 1)


def test_first_teacher_pair_survives_each_rollback(monkeypatch):
    cfg, w = tiny()
    tokens = [1, 5, 9, 11, 12, 13, 14, 15]
    original = replay.SparseHistory.rollback
    retained = []

    def observe(self, prefix):
        retained.append(prefix)
        original(self, prefix)

    monkeypatch.setattr(replay.SparseHistory, "rollback", observe)
    result = replay.audit(tokens, w["output.weight"][tokens[1:]], 2, cfg, w, 3)
    assert retained == list(range(2, len(tokens) - 2))
    assert all(hits == 0 for _, hits in result["rounds"])


def trace_for(weights):
    tokens = [1, 4, 6, 8, 31]
    hidden = weights["output.weight"][tokens[1:]]
    score = float(hidden[1].float().log_softmax(0)[6])
    rows = []
    for i, h in enumerate(hidden.split(1)):
        row = dict(position=i, input_id=tokens[i], hidden=replay.fingerprint(h))
        if i:
            row.update(
                next_position=i + 1, token=tokens[i + 1], logprob=score, reference=score, max_error=0.0
            )
        rows.append(row)
    manifest = dict(model="synthetic", revision="reduced")
    trace = dict(
        schema=1,
        acceptance_measured=False,
        draft=digest(manifest),
        target_lock=digest({}),
        tokenizer=replay.store.TEKKEN,
        prompt_ids=tokens[:2],
        tokens=tokens,
        count=3,
        rows=rows,
        **manifest,
    )
    return trace, hidden, manifest


@pytest.mark.parametrize(
    "change",
    ["prompt", "position", "id", "row", "score", "vocab", "revision", "lock", "dtype", "nonfinite", "bound"],
)
def test_trace_checks(change):
    cfg, w = tiny()
    trace, h, manifest = trace_for(w)
    replay.validate(trace, h, cfg, w, manifest, {})
    match change:
        case "prompt":
            trace["prompt_ids"][1] += 1
        case "position":
            trace["rows"][2]["next_position"] -= 1
        case "id":
            trace["tokens"][-1] = 32
        case "row":
            h[1, 0] = float("inf")
        case "score":
            trace["rows"][-1]["reference"] += 0.00011
        case "vocab":
            w["output.weight"] = w["output.weight"].roll(1, 0)
        case "revision":
            trace["revision"] = "other"
        case "lock":
            trace["target_lock"] = "stale"
        case "dtype":
            h = h.float()
        case "nonfinite":
            h[0, 1] = torch.nan
        case "bound":
            trace["rows"][-1]["reference"] += 0.00005
    with pytest.raises(ValueError):
        replay.validate(trace, h, cfg, w, manifest, {})


def test_both_private_digests_are_required(tmp_path, monkeypatch):
    report = tmp_path / "manifest.json"
    tensor = tmp_path / "history.safetensors"
    save_file({"hidden": torch.eye(3).bfloat16()}, str(tensor))
    save(report, dict(hidden_sha256=sha(tensor)))
    monkeypatch.setattr(replay, "MANIFEST", sha(report))
    with pytest.raises(ValueError, match="Changed"):
        replay.load_history(tmp_path)
    monkeypatch.setattr(replay, "HISTORY", sha(tensor))
    assert replay.load_history(tmp_path)[1].shape == (3, 3)
    save(report, {})
    with pytest.raises(ValueError, match="Changed"):
        replay.load_history(tmp_path)


def test_feedback_checks_each_full_vocabulary_step():
    from vllm_cdna2.models.mistral5_flash import mi210

    cfg, w = tiny()
    # Keep the fixed synthetic seed token addressable.
    for key in replay.store.VOCAB:
        w[key] = w[key].repeat(17, 1)
    cfg["vocab_size"] = len(w["output.weight"])
    steps = mi210._feedback(cfg, w, w, 3)
    assert [s["cache_rows"] for s in steps] == [1, 2, 3]
    assert all(s["logits"]["max_abs"] == 0 for s in steps)
    with pytest.raises(ValueError, match="token mismatch"):
        mi210._feedback(cfg, w, {**w, "output.weight": w["output.weight"].roll(1, 0)}, 3)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 1.2])
def test_feedback_rejects_bad_scores(value):
    from vllm_cdna2.models.mistral5_flash import mi210

    with pytest.raises(ValueError, match="logits mismatch"):
        mi210._error("logits", torch.tensor([value]), torch.ones(1))


def test_reduced_target_cannot_substitute_a_missing_expert():
    from vllm_cdna2.models.mistral5_flash import history

    cfg, w = tiny()
    cfg["moe"]["router_bias_space"] = "logit"
    # The full gate picks expert 1. Only 0 is staged. Reject before projecting.
    layer = {
        "shortcut_moe_reader.read_logit": torch.zeros(3),
        "shortcut_moe_pre_norm.weight": torch.ones(32),
        "gate.weight": torch.zeros(2, 32),
        "router_biases": torch.tensor([0.0, 1.0]),
    }
    local = {k.removeprefix("mtp_layers.0."): v for k, v in w.items() if ".experts.0." in k}
    with pytest.raises(ValueError, match="Changed expert order"):
        history._control(torch.ones(1, 3, 32).bfloat16(), layer, cfg, "*", True, [], ([0], local))


def test_custom_prompt_requires_offline_reproduction(monkeypatch, tmp_path):
    from vllm_cdna2.models.mistral5_flash import history

    with pytest.raises(ValueError, match="offline manifest"):
        replay.run(tmp_path, tmp_path, prompt="def ", count=6)

    def verify(root, folder, *, prompt, count, expected):
        assert (root, folder, prompt, count, expected) == (tmp_path, tmp_path, "def ", 6, "pinned")
        raise ValueError("checked request")

    monkeypatch.setattr(history, "run", verify)
    with pytest.raises(ValueError, match="checked request"):
        replay.run(tmp_path, tmp_path, prompt="def ", count=6, verify="pinned")


def test_proposals_after_rejection_are_ineligible():
    cfg, w = tiny()
    tokens = [1, 5, 9, 11, 12, 13, 14, 15]
    result = replay.audit(tokens, w["output.weight"][tokens[1:]], 2, cfg, w, 3)
    assert result["summary"]["attempts"] == [4, 3, 2]
    assert result["summary"]["accepted"] == 0
    assert result["eligible"] == [4, 0, 0]

"""Local preflight tests. No reviewer, authentication or calibration is simulated."""

import copy
import json

import pytest

from cdna2 import oracle
from cdna2.io import read, save, save_rows, sha
from cdna2.models import ROOT
from scripts import cpu_reference as ref

EXAMPLE = ROOT / "configs/oracle.example.json"


def test_example_and_redaction(tmp_path, capsys):
    assert ref.main(["--metadata", str(EXAMPLE), "--producer", str(tmp_path / "private-name")]) == 1
    output = capsys.readouterr().out
    assert "private-name" not in output and "historical-a" not in output and "token_ids" not in output
    result = json.loads(output)
    assert not result["qualified"] and not result["independence_verified"]
    checks = result["checks"]
    assert checks["recipe"] == checks["inputs"] == checks["head_eos_vocab"] == "ok"
    assert checks["producer"] == "invalid" and checks["producer_sha256"] == "blocked"
    assert checks["calibration"] == checks["scores"] == checks["teacher_rows"] == checks["greedy_rows"] == "missing"
    assert checks["review_declaration"] != "ok"


def diagnostic(tmp_path):
    data = read(EXAMPLE)
    data.update(implementation="synthetic", diagnostic=True)
    data["cases"] = data["cases"][:3]
    data["cases"][-1]["token_ids"] = data["cases"][-1]["token_ids"][:2]
    for case in data["cases"]:
        case["greedy_token_ids"] = [0, ref.EOS]
    paths = {k: tmp_path / k for k in ("producer", "calibration", "metadata")}
    for key in ("producer", "calibration"):
        paths[key].write_bytes(key.encode())
    data["source_sha256"] = sha(paths["producer"])
    data["review"].update(producer_sha256=data["source_sha256"], calibration_sha256=sha(paths["calibration"]),
                          greedy_sha256=oracle.greedy_hash(data["cases"]))
    save(paths["metadata"], data)
    return paths, data


def test_full_width_teacher_and_greedy_are_separate(tmp_path):
    paths, data = diagnostic(tmp_path)
    scores = copy.deepcopy(data)
    width = oracle.vocab_size()
    values = [0] * width
    teacher, greedy = tmp_path / "teacher", tmp_path / "greedy"
    with teacher.open("w") as t, greedy.open("w") as g:
        for case in scores["cases"]:
            ids = case["token_ids"]
            case.update(target_logprobs=[], top=[])
            for pos, token in enumerate(ids[1:], 1):
                t.write(json.dumps(dict(id=case["id"], position=pos, prefix=ids[:pos], logits=values)) + "\n")
                score, top = oracle.score_logits(values, token)
                case["target_logprobs"].append(score)
                case["top"].append(top)
            for pos, token in enumerate(case["greedy_token_ids"], 1):
                prefix = ids + case["greedy_token_ids"][:pos-1]
                g.write(json.dumps(dict(id=case["id"], position=pos, prefix=prefix, logits=values)) + "\n")
                values[ref.EOS] = int(token != ref.EOS)
    scores["logits_sha256"] = sha(teacher)
    paths.update(scores=tmp_path / "scores", logits=teacher)
    save(paths["scores"], scores)
    pins = dict(scores_sha256=sha(paths["scores"]), metadata_sha256=sha(paths["metadata"]))
    partial = ref.preflight(**paths, **pins)["checks"]
    assert partial["teacher_rows"] == partial["reconstructed_scores"] == partial["logits_sha256"] == "ok"
    assert partial["greedy_ids_sha256"] == "ok" and partial["greedy_rows"] == "missing"
    result = ref.preflight(**paths, **pins, greedy_logits=greedy, greedy_logits_sha256=sha(greedy))
    assert result["status"] == "blocked"
    assert {k for k, v in result["checks"].items() if v != "ok"} == {
        "origin", "score_structure", "review_declaration"}
    # Change scores without changing row bytes, then change bytes without changing scores.
    scores["cases"][0]["target_logprobs"][0] -= 0.001
    save(paths["scores"], scores)
    changed = ref.preflight(**paths, **pins)["checks"]
    assert changed["scores_sha256"] == changed["reconstructed_scores"] == "mismatch"
    teacher.write_bytes(b" " + teacher.read_bytes())
    changed = ref.preflight(**paths, **pins, greedy_logits=greedy, greedy_logits_sha256="0"*64)["checks"]
    assert changed["teacher_rows"] == changed["greedy_rows"] == "ok"
    assert changed["logits_sha256"] == changed["greedy_logits_sha256"] == "mismatch"


def test_changed_source_calibration_metadata_and_greedy(tmp_path):
    paths, data = diagnostic(tmp_path)
    expected = sha(paths["metadata"])
    for k in ("producer", "calibration"):
        paths[k].write_bytes(b"changed")
    data["cases"][-1]["greedy_token_ids"] = [0]
    save(paths["metadata"], data)
    checks = ref.preflight(**paths, metadata_sha256=expected)["checks"]
    for name in ("producer_sha256", "calibration_sha256", "metadata_sha256", "greedy_ids_sha256"):
        assert checks[name] == "mismatch"


@pytest.mark.parametrize("field,value,check", [
    ("head", "bf16", "head_eos_vocab"), ("eos", 0, "head_eos_vocab"), ("vocab", 200064, "head_eos_vocab"),
    ("schema_version", True, "recipe"), ("loop_passes", 1, "recipe"), ("activation", "bf16", "recipe"),
    ("tokenizer_sha256", "0"*64, "recipe"), ("revision", "other", "recipe"),
])
def test_recipe(tmp_path, field, value, check):
    paths, data = diagnostic(tmp_path)
    (data["review"] if field in data["review"] else data)[field] = value
    save(paths["metadata"], data)
    assert ref.preflight(**paths)["checks"][check] == "mismatch"


@pytest.mark.parametrize("change", ["case", "prompt", "original", "held", "padded", "eos", "self-labelled"])
def test_coverage_and_eos_even_with_new_digest(tmp_path, change):
    paths, data = diagnostic(tmp_path)
    a, b, held = data["cases"]
    key = "inputs"
    if change == "case":
        held["id"] = a["id"]
    elif change == "prompt":
        held["token_ids"] = b["token_ids"]
    elif change == "original":
        a["token_ids"][0] += 1
    elif change == "held":
        data["cases"].pop()
    elif change == "padded":
        held["token_ids"][-1] = oracle.vocab_size()
    elif change == "eos":
        key = "greedy_ids_sha256"
        held["greedy_token_ids"] = [ref.EOS, 0]
    else:
        key = "origin"
        data.update(independent=True, implementation="local diagnostic")
    data["review"]["greedy_sha256"] = oracle.greedy_hash(data["cases"])
    save(paths["metadata"], data)
    assert ref.preflight(**paths)["checks"][key] != "ok"


def test_diagnostic_name_even_if_flags_removed(tmp_path):
    paths, data = diagnostic(tmp_path)
    data.update(independent=True, implementation="local diagnostic", diagnostic=False)
    save(paths["metadata"], data)
    assert ref.preflight(**paths)["checks"]["origin"] == "mismatch"


@pytest.mark.parametrize("change", ["missing", "extra", "order", "id", "prefix", "bool", "width", "nan",
                                   "inf", "overflow", "type", "duplicate_key", "oversize", "diagnostic"])
def test_malformed_row(tmp_path, monkeypatch, change):
    monkeypatch.setattr(oracle, "vocab_size", lambda: 3)
    path = tmp_path / "rows"
    case = dict(id="a", token_ids=[1, 2, 0])
    rows = [dict(id="a", prefix=case["token_ids"][:i], position=i, logits=[0, 1, 2]) for i in (1, 2)]
    if change == "missing":
        rows.pop()
    elif change == "extra":
        rows.append(rows[-1])
    elif change == "order":
        rows.reverse()
    elif change in ("nan", "inf"):
        rows[0]["logits"][0] = float(change)
    elif change == "id":
        rows[0]["id"] = "b"
    elif change == "prefix":
        rows[0]["prefix"] = [True]
    elif change == "bool":
        rows[0]["position"] = True
    elif change == "width":
        rows[0]["logits"].pop()
    elif change == "type":
        rows[0]["logits"][0] = False
    elif change == "oversize":
        monkeypatch.setattr(ref, "MAX_BYTES", 32)
    elif change == "diagnostic":
        rows[0]["diagnostic"] = True
    raw = "\n".join(map(json.dumps, rows))
    if change == "duplicate_key":
        raw = raw.replace('"id":', '"id":"b","id":')
    if change == "overflow":
        raw = raw.replace("[0, 1, 2]", "[1e999, 1, 2]")
    path.write_text(raw)
    with pytest.raises(ValueError):
        ref._replay(path, [case], greedy=False)


def test_greedy_uses_complete_prefix_and_exact_winner(tmp_path, monkeypatch):
    monkeypatch.setattr(oracle, "vocab_size", lambda: 3)
    path = tmp_path / "trace"
    case = dict(id="a", token_ids=[0, 1], greedy_token_ids=[2, 0])
    rows = [dict(id="a", position=1, prefix=[0, 1], logits=[0, 1, 2]),
            dict(id="a", position=2, prefix=[0, 1, 2], logits=[2, 2, 0])]
    save_rows(path, rows)
    assert ref._replay(path, [case], greedy=True) == (sha(path), [])
    for change in (dict(prefix=[0, 1]), dict(logits=[1, 2, 0]), dict(logits=[True, 0, 0])):
        save_rows(path, [rows[0], dict(rows[1], **change)])
        with pytest.raises(ValueError):
            ref._replay(path, [case], greedy=True)

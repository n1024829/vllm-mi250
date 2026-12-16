"""CPU-only bound target and cache accounting checks for the long-context diagnostic."""

import copy
import json

import pytest

from cdna2 import mini_chat, oracle, serve
from cdna2.io import digest, save
from cdna2.mini_frames import EOS
from scripts import cpu_context as ctx
from scripts.mi210 import long_cache


def fixture():
    return dict(history=[12] * ctx.HISTORY, branches={
        label: dict(suffix=[i] * ctx.SUFFIX, targets=[i, 11, EOS])
        for i, label in enumerate(long_cache.NEEDLES, 1)})


@pytest.fixture(scope="module")
def manifest():
    return ctx.plan(fixture(), 2048, "a"*64, "b"*64)


@pytest.fixture
def evidence(manifest):
    captures = []
    for name, build in manifest["builds"].items():
        turns = []
        for entry in manifest["turns"]:
            case = manifest["cases"][entry["case"]]
            rows = [dict(row, logprob=-(i+1)/10) for i, row in enumerate(case["rows"])]
            turns.append(dict(step=entry["step"], phase=entry["phase"], case=entry["case"],
                              reset_success=True if entry["reset_required"] else None,
                              cached_tokens=entry["expected_hits"], input_sha256=case["input_sha256"],
                              input_tokens=case["input_tokens"], rows=rows))
        captures.append(dict(site=name, build_sha256=build, start_sha256=digest(name), turns=turns,
                             effective=copy.deepcopy(manifest["effective"]), score=manifest["score"].copy(),
                             cache=dict(block_size=16, effective_attention_block_size=64, enable_prefix_caching=True,
                                        prefix_cache_retention_interval=ctx.INTERVAL,
                                        kv_cache_size_tokens=long_cache.CONTEXT)))
    return dict(manifest_sha256=digest(manifest), captures=captures)


def test_profile_and_limits(manifest, monkeypatch):
    def no_engine(*args, **kwargs):
        pytest.fail("engine operation attempted")

    monkeypatch.setattr(serve, "call", no_engine)
    monkeypatch.setattr(serve, "serving", no_engine)
    trial, limits = mini_chat.profile()
    assert limits == dict(max_model_len=262144+8192, retention=16384)
    assert trial["kv_cache_dtype"] == "bfloat16"
    assert manifest["effective"]["max_model_len"] == 262144+512+256
    assert manifest["score"]["prompt_logprob_start"] == 262655
    assert not manifest["score"]["skip_reading_prefix_cache"]
    assert not manifest["execution_authorized"] and "argv" not in manifest
    assert [t["expected_hits"] for t in manifest["turns"]] == [0, 262144, 262144, 262592, 0, 262144, 0]
    assert [t["step"] for t in manifest["turns"] if t["reset_required"]] == [0, 4, 6]
    assert ctx.plan(fixture(), 4096, "a"*64, "b"*64)["effective"]["chunk_budget"] == 4096
    for bad in (512, 16384, 1025, True):
        with pytest.raises(ValueError):
            ctx.plan(fixture(), bad, "a"*64, "b"*64)


@pytest.mark.parametrize("profiles", [("bf16-32", "bf16-32"), ("bf16-32", "int8-64"),
                                      ("bf16-64", "bf16-32"), ("bf16-64", "bf16-64")])
def test_per_site_cache_layout(profiles, evidence):
    pair = ctx.plan(fixture(), 2048, "a"*64, "b"*64, profiles=profiles)
    evidence["manifest_sha256"] = digest(pair)
    for site, profile, cap in zip(ctx.SITES, profiles, evidence["captures"], strict=True):
        arm = pair["sites"][site]
        align = int(profile.split("-")[1])
        cap["effective"] = arm["effective"].copy()
        cap["cache"].update(cache_hit_alignment_tokens=align, block_size=32,
                            effective_attention_block_size=align, int8_full_attention=profile == "int8-64")
        expected = [0, 262144, 262144, 262624 if align == 32 else 262592, 0, 262144, 0]
        assert [t["expected_hits"] for t in arm["turns"]] == expected
        cap["turns"][3]["cached_tokens"] = expected[3]
    assert ctx.compare(pair, evidence)["status"] == "scores_equal"
    for cap in evidence["captures"]:
        for key, value in (("cache_hit_alignment_tokens", 128), ("block_size", 64),
                           ("effective_attention_block_size", 96-cap["effective"]["alignment"]),
                           ("int8_full_attention", not cap["cache"]["int8_full_attention"])):
            original = cap["cache"][key]
            cap["cache"][key] = value
            with pytest.raises(ValueError):
                ctx.compare(pair, evidence)
            cap["cache"][key] = original
        cap["turns"][3]["cached_tokens"] = 262656
        with pytest.raises(ValueError, match="hit count"):
            ctx.compare(pair, evidence)
        cap["turns"][3]["cached_tokens"] = 262656-cap["effective"]["alignment"]


@pytest.mark.parametrize("bad", [("int8-64", "bf16-32"), ("bf16-64", "int8-64"),
                                 ("bf16-32", "unknown"), ("bf16-32",)])
def test_invalid_profile_pair(bad):
    with pytest.raises(ValueError):
        ctx.plan(fixture(), 2048, "a"*64, "b"*64, profiles=bad)


@pytest.mark.parametrize("fault", ["duplicate", "length", "overlap", "vocab", "build", "eos", "targets"])
def test_preflight(fault):
    data = fixture()
    arm = data["branches"]["amber"]
    if fault == "duplicate":
        data["branches"].pop("jade")
    elif fault == "length":
        data["history"].pop()
    elif fault == "overlap":
        arm["suffix"][0] = data["branches"]["cobalt"]["suffix"][0]
    elif fault == "vocab":
        arm["targets"][0] = oracle.vocab_size()
    elif fault == "eos":
        arm["targets"][0] = EOS
    elif fault == "targets":
        arm["targets"] = [1] * 256
    with pytest.raises(ValueError):
        ctx.plan(data, 2048, "a"*64, ("a" if fault == "build" else "b")*64)


def test_full_prompt_and_each_prefix(manifest):
    data = fixture()
    case = data["branches"]["cobalt"]
    prompt = data["history"] + case["suffix"]
    tokens = case["targets"]
    expected = manifest["cases"]["cobalt"]
    assert expected["input_sha256"] == digest(prompt+tokens)
    for i, row in enumerate(expected["rows"]):
        assert row == dict(position=len(prompt)+i, prefix_sha256=digest(prompt+tokens[:i]),
                           target_sha256=digest(tokens[i]))
    scores = [[-.1], [-.2], [-.3]]
    got = ctx.capture_rows(prompt+tokens, len(prompt)-1, [[t] for t in tokens], scores)
    assert got == [dict(row, logprob=val[0]) for row, val in zip(expected["rows"], scores)]
    assert "token_ids" not in json.dumps(got)
    for shift, targets, matrix in ((0, tokens, scores), (-1, tokens[::-1], scores),
                                   (-1, tokens, scores[:-1]), (-1, tokens, [[1, 2]]*3)):
        with pytest.raises(ValueError):
            ctx.capture_rows(prompt+tokens, len(prompt)+shift, [[t] for t in targets], matrix)


def test_order_of_comparisons(manifest, evidence):
    result = ctx.compare(manifest, evidence)
    assert result["status"] == "scores_equal" and not result["qualified"] and result["first_difference"] is None
    assert len(result["within_build"]) == 8 and len(result["across_build"]) == 7
    # A cross-build discrepancy at an earlier position cannot obscure the within-build one.
    parity = evidence["captures"][1]
    for turn in parity["turns"]:
        turn["rows"][0]["logprob"] -= .01
    parity["turns"][2]["rows"][1]["logprob"] -= .25
    outcome = ctx.compare(manifest, evidence)
    row = outcome["first_difference"]
    assert row["case"] == "jade" and row["first_position"] == 262657 and row["left"] == "parity/cold"
    assert row["max_abs_logprob_difference"] == .25
    assert outcome["across_build"][0]["first_position"] == 262656


@pytest.mark.parametrize("fault", ["prefix", "shift", "target", "input", "hit", "reset", "not_reset", "missing",
                                   "unused", "nan", "inf", "positive", "bool", "budget", "retention", "capacity",
                                   "profile", "alignment", "score", "logits", "same_start", "wrong_build", "order", "capture"])
def test_refuse_mismatch(manifest, evidence, fault):
    cap = evidence["captures"][0]
    turn = cap["turns"][1]
    row = turn["rows"][1]
    if fault == "prefix":
        row["prefix_sha256"] = turn["rows"][0]["prefix_sha256"]
    elif fault == "shift":
        row["position"] -= 1
    elif fault == "target":
        row["target_sha256"] = turn["rows"][2]["target_sha256"]
    elif fault == "input":
        turn["input_sha256"] = digest("changed")
    elif fault == "hit":
        turn["cached_tokens"] -= 64
    elif fault == "reset":
        cap["turns"][4]["reset_success"] = False
    elif fault == "not_reset":
        cap["turns"][4]["cached_tokens"] = ctx.HISTORY
    elif fault == "missing":
        del row["logprob"]
    elif fault == "unused":
        turn["rows"].pop()
    elif fault in ("nan", "inf", "positive", "bool"):
        row["logprob"] = dict(nan=float("nan"), inf=float("-inf"), positive=.1, bool=False)[fault]
    elif fault == "budget":
        cap["effective"]["chunk_budget"] = 4096
    elif fault == "retention":
        cap["cache"]["prefix_cache_retention_interval"] = 0
    elif fault == "capacity":
        cap["cache"]["kv_cache_size_tokens"] = ctx.HISTORY
    elif fault == "profile":
        cap["effective"]["max_model_len"] = serve.MINI_CHAT_LEN
    elif fault == "alignment":
        cap["cache"]["effective_attention_block_size"] = 32
    elif fault == "score":
        cap["score"]["skip_reading_prefix_cache"] = True
    elif fault == "logits":
        cap["score"]["logprobs_mode"] = "raw_logits"
    elif fault == "same_start":
        cap["start_sha256"] = evidence["captures"][1]["start_sha256"]
    elif fault == "wrong_build":
        cap["build_sha256"] = "d"*64
    elif fault == "order":
        cap["turns"].reverse()
    elif fault == "capture":
        evidence["captures"].pop()
    with pytest.raises(ValueError) as exc:
        ctx.compare(manifest, evidence)
    if fault in ("prefix", "target", "missing", "shift"):
        assert "measured step 1 position 262657" in str(exc.value)


def test_redacted_comparison_cli(tmp_path, capsys, evidence):
    inputs, scores = tmp_path / "input", tmp_path / "evidence"
    save(inputs, fixture())
    args = ["compare", "--inputs", str(inputs), "--budget", "2048", "--evidence", str(scores),
            "--measured", "a"*64, "--parity", "b"*64]
    save(scores, evidence)
    assert ctx.main(args) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "scores_equal"
    evidence["captures"][0]["turns"][1]["rows"][0]["prefix_sha256"] = digest("private")
    save(scores, evidence)
    assert ctx.main(args) == 1
    response = capsys.readouterr().out
    assert digest("private") not in response and "private" not in response
    assert json.loads(response)["reason"] == "measured step 1 position 262656 wrong prefix_sha256"


def test_same_answers_do_not_prove_identical_paths():
    def old(parity):
        def request(label, hits):
            return dict(prompt_tokens=ctx.FIRST, prompt_sha256=digest(label), generated_sha256=digest([parity, label]),
                        passed=True, expected_hits=hits, cached_tokens=hits)
        timings = [dict(request(i, ctx.HISTORY if i else 0), repetition=i, generated=256,
                        phase="startup" if not i else "warmup" if i < 4 else "measured") for i in range(14)]
        checks = [dict(request(label, 262592 if i == 3 else ctx.HISTORY), case=label, generated=8,
                       eos=True, raw_finish="stop", malformed=False)
                  for i, label in enumerate((*long_cache.NEEDLES, "amber"))]
        checks[-1].update(token_match=True, max_difference=0.)
        return dict(diagnostic=True, admitted=True, parity=parity, length=long_cache.CONTEXT, retention=16384,
                    alignment=64, graph_replay_verified=True, full_graph_counts={"1": 100}, build_sha256=digest(parity),
                    timings=timings, checks=checks)

    data = dict(time256=old(False), parity256=old(True))
    summary = ctx.historical(data)
    assert summary["correct_lookups_per_build"] == 4 and summary["different_outputs"] == 18
    assert summary["fixed_target_scores"] is None and summary["first_different_token"] is None
    data["parity256"]["checks"][0]["generated_sha256"] = digest("changed")
    with pytest.raises(ValueError, match="same-build"):
        ctx.historical(data)

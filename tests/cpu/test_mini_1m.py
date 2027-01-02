"""The 1M request protocol runs without weights, worker admission or a GPU."""

import io
import json
import os
import subprocess
import sys
import urllib.error
from functools import lru_cache
from pathlib import Path

import pytest

from scripts import mini_1m as runner
from vllm_cdna2.io import read, rows, save, save_rows
from vllm_cdna2.models.inkling2_mini import mini_kv_dspark, mini_long, mini_profiles

PORT = 24000
DIGESTS = [
    "4579b049ab122edca55740f38cbdd2b331e38e531e70fc72ddeb9c7fc0f1dc31",
    "ac8df3339eab8cdecd6934ac42879cb32e9d4e3f14ab015f2a52610d95077b50",
    "9b4a30b5d5338eaaa7efe655f28f67d0f2af4d6da1b9983db9135d8f075c482a",
]


@pytest.mark.parametrize("tp,slots,block,hit", [(2, 1, 32, 1047776), (4, 2, 64, 1047744)])
@pytest.mark.parametrize("sampler", ["greedy", "probabilistic"])
def test_profile(tp, slots, block, hit, sampler):
    protocol = runner.plan(tp, sampler, PORT)
    config = protocol["config"]
    assert config["env"][mini_profiles.PROFILE_ENV] == "1m-shared"
    assert config["max_model_len"] == 1048576
    assert [config[key] for key in ("input_tokens", "suffix_tokens", "reply_tokens", "in_flight_tokens")] == [
        1047776,
        512,
        256,
        32,
    ]
    assert config["decode_cudagraph_capture_request_sizes"] == list(range(1, slots + 1))
    assert config["slots"] == slots
    assert config["speculative"]["draft_sample_method"] == sampler
    assert config["scheduler_cls"] == mini_profiles.SHARED_SCHEDULER
    assert config["retention_interval"] == 16384
    capacity = protocol["capacity"]
    assert capacity["layout"]["full"]["block_tokens"] == block
    assert capacity["total_bytes"] == 51 * 1024 * 2 * 1048576 + slots * 48 * 65536
    assert capacity["fits_budget"] is capacity["device_claim"] is False
    requests = protocol["requests"]
    assert [item["recipe"]["prompt_sha256"] for item in requests] == DIGESTS
    assert [item["recipe"]["length"] for item in requests] == [1048288, 1047808, 1048576]
    assert [item["expected_cached_tokens"] for item in requests] == [0, hit, None]
    assert requests[1]["draft_replay_boundary"] == 1047776
    assert requests[2]["cap"] == 1
    assert protocol["cold_limit_s"] == 720


def test_offline_only(monkeypatch):
    for tp in (1, 3, 8, True):
        with pytest.raises(ValueError):
            runner.plan(tp, "greedy", PORT)
    with pytest.raises(ValueError):
        mini_kv_dspark.layout("bf16", 4)
    monkeypatch.setenv(mini_profiles.PROFILE_ENV, "1m-shared")
    with pytest.raises(ValueError):
        mini_profiles.selected_profile()
    mini_long.validate_request_geometry(
        "1m-shared", input_tokens=1047776, suffix_tokens=512, reply_tokens=256
    )
    with pytest.raises(ValueError, match="position-extension qualification"):
        mini_long.validate_request_geometry("1m-shared", prompt_tokens=1048576, reply_tokens=1)


def rejection(code, message):
    return urllib.error.HTTPError(
        "http://localhost",
        code,
        "rejected",
        {},
        io.BytesIO(json.dumps({"error": {"message": message}}).encode()),
    )


def test_length_rejection():
    assert runner.length_rejection(rejection(400, "Maximum context length exceeded"))
    assert not runner.length_rejection(rejection(400, "invalid sampler"))
    assert not runner.length_rejection(rejection(429, "input too long"))


@pytest.fixture(scope="module")
def summaries():
    # Keep the actual million-token digests, including the reader marker.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(mini_long, "recipe_digest", lru_cache(maxsize=4)(mini_long.recipe_digest))
        yield


def records(tp, sampler, ttft=720, *, full_reply=False):
    result = []
    for i, entry in enumerate(runner.plan_entries(tp, full_reply=full_reply)):
        negative = i == 2
        start = i * 1000
        first = start + (ttft if i == 0 else 0)
        row = mini_long.request_summary(
            entry["recipe"],
            cap=entry["cap"],
            start=start,
            first=first,
            last=first + (0 if negative else 1),
            end=first + 2,
            output_tokens=0 if negative else entry["cap"],
            finish_reason=None if negative else "length",
            status="rejected" if negative else "complete",
        )
        row.update({k: v for k, v in entry.items() if k != "recipe"})
        row.update(
            cached_tokens=entry["expected_cached_tokens"],
            http_status=400 if negative else 200,
            temperature=0 if sampler == "greedy" else 1.0,
            seed=7,
            ignore_eos=True,
            stream=True,
            error="context-length-exceeded" if negative else None,
        )
        result.append(row)
    return result


@pytest.mark.usefixtures("summaries")
@pytest.mark.parametrize("tp,sampler", [(2, "greedy"), (4, "probabilistic")])
def test_run_review_and_manifest(monkeypatch, tmp_path, tp, sampler):
    root = tmp_path / "attempt"
    replies = iter(records(tp, sampler))
    monkeypatch.setattr(runner, "_long_completion_request", lambda *a, **kw: next(replies))
    result = runner.run(root, tp, sampler, PORT)
    assert result == runner.review(root, tp, sampler, PORT)
    assert result["cold_ttft_s"] == 720 and result["device_claim"] is False
    with pytest.raises(ValueError):
        runner.completion_summary(records(tp, sampler, 720.01), tp, sampler)
    with pytest.raises(FileExistsError):
        runner.run(root, tp, sampler, PORT)
    with pytest.raises(ValueError):
        runner.review(root, tp, sampler, PORT + 1)
    extra = root / "unexpected"
    extra.touch()
    with pytest.raises(ValueError):
        runner.review(root, tp, sampler, PORT)
    extra.unlink()
    path = root / "requests.jsonl"
    original = rows(path)
    for i, change in (
        (0, dict(cached_tokens=1)),
        (1, dict(cached_tokens=0)),
        (2, dict(http_status=401)),
        (2, dict(status="complete")),
        (1, dict(prompt_sha256=DIGESTS[0])),
        (0, dict(nested={"token_ids": [1]})),
    ):
        bad = original.copy()
        bad[i] = dict(bad[i], **change)
        save_rows(path, bad)
        save(root / "manifest.json", runner.manifest(root))
        with pytest.raises(ValueError, match="evidence"):
            runner.review(root, tp, sampler, PORT)
    save_rows(path, original)
    with pytest.raises(ValueError, match="manifest"):
        runner.review(root, tp, sampler, PORT)
    save(root / "manifest.json", runner.manifest(root))
    summary = root / "summary.json"
    save(summary, dict(read(summary), device_claim=True))
    save(root / "manifest.json", runner.manifest(root))
    with pytest.raises(ValueError, match="summary"):
        runner.review(root, tp, sampler, PORT)


def test_wrapper():
    script = Path(__file__).resolve().parents[2] / "scripts/mini-1m.sh"
    subprocess.run(["bash", "-n", str(script)], check=True)
    env = dict(os.environ, PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])
    command = ["bash", str(script), "plan", "--sampler", "greedy", "--tp", "2", "--port", str(PORT)]
    output = subprocess.run(command, env=env, capture_output=True, check=True)
    assert json.loads(output.stdout) == runner.plan(2, "greedy", PORT)
    bad = subprocess.run(
        ["bash", str(script), "plan", "--sampler", "greedy", "--tp", "8", "--port", str(PORT)],
        capture_output=True,
        env=env,
    )
    assert bad.returncode == 2 and b"invalid choice" in bad.stderr


def test_extract_cached_tokens_and_request_parser(monkeypatch):
    assert runner.extract_cached_tokens(None) is None
    assert runner.extract_cached_tokens({"prompt_tokens_details": {"cached_tokens": 5}}) == 5
    assert runner.extract_cached_tokens({"cached_tokens": 7}) == 7
    assert runner.extract_cached_tokens({"prompt_tokens_details": {"cached_tokens": True}}) is None
    recipe = mini_long.PromptRecipe(seed=5, length=8)
    tokens = mini_long.recipe_tokens(recipe)

    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def __iter__(self):
            yield (
                b'data: {"choices":[{"index":0,"prompt_token_ids":'
                + json.dumps(tokens).encode()
                + b',"token_ids":[10]}]}\n'
            )
            yield b'data: {"choices":[{"index":0,"token_ids":[11],"finish_reason":"length"}]}\n'
            yield (
                b'data: {"usage":{"prompt_tokens":8,"completion_tokens":2,'
                b'"prompt_tokens_details":{"cached_tokens":3}}}\n'
            )
            yield b"data: [DONE]\n"

    monkeypatch.setattr(runner.urllib.request, "urlopen", lambda *args, **kwargs: Response())
    row = runner._long_completion_request(
        "http://localhost:1",
        recipe,
        2,
        timeout=5,
        sampler="greedy",
        case="cold-producer",
        role="producer",
        phase="measured-0",
        expected_cached_tokens=0,
        draft_replay_boundary=None,
    )
    assert row["status"] == "complete"
    assert row["completion_tokens"] == 2
    assert row["cached_tokens"] == 3
    assert row["http_status"] == 200
    assert "prompt" not in row and "output" not in row
    assert "token_ids" not in json.dumps(row)


def test_request_parser_negative_rejected_and_accepted(monkeypatch):
    recipe = mini_long.PromptRecipe(seed=5, length=8)
    url = "http://localhost:1"

    def reject(*args, **kwargs):
        raise urllib.error.HTTPError(
            url,
            400,
            "Bad Request",
            {},
            io.BytesIO(b'{"error":{"message":"input too long"}}'),
        )

    monkeypatch.setattr(runner.urllib.request, "urlopen", reject)
    row = runner._long_completion_request(
        url,
        recipe,
        1,
        timeout=5,
        sampler="probabilistic",
        case="over-limit-negative",
        role="negative",
        phase="measured-1",
        expected_cached_tokens=None,
        draft_replay_boundary=None,
        expect_rejection=True,
    )
    assert row["status"] == "rejected"
    assert row["http_status"] == 400
    assert row["completion_tokens"] == 0
    assert row["error"] == runner.LIMIT_ERROR
    assert "token_ids" not in json.dumps(row)

    class Accepted:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(runner.urllib.request, "urlopen", lambda *args, **kwargs: Accepted())
    row = runner._long_completion_request(
        url,
        recipe,
        1,
        timeout=5,
        sampler="greedy",
        case="over-limit-negative",
        role="negative",
        phase="measured-1",
        expected_cached_tokens=None,
        draft_replay_boundary=None,
        expect_rejection=True,
    )
    assert row["status"] == "failed"
    assert row["http_status"] == 200
    assert "accepted" in row["error"]


def test_failed_attempt_has_no_manifest(tmp_path, monkeypatch):
    root = tmp_path / "failed"
    monkeypatch.setattr(runner, "_long_completion_request", lambda *a, **kw: {"status": "failed"})
    with pytest.raises(ValueError, match="cold-producer"):
        runner.run(root, 2, "greedy", PORT)
    assert rows(root / "requests.jsonl") == [{"status": "failed"}]
    assert not (root / "manifest.json").exists()
    with pytest.raises(ValueError, match="incomplete"):
        runner.review(root, 2, "greedy", PORT)


def test_wrong_server_contract():
    protocol = runner.plan(4, "greedy", PORT)
    args = protocol["server"]
    args["command"][args["command"].index("--max-num-seqs") + 1] = "1"
    with pytest.raises(ValueError):
        mini_long.validate_serve_contract(**args)


@pytest.mark.usefixtures("summaries")
@pytest.mark.parametrize("tp,hit", [(2, 1047776), (4, 1047744)])
@pytest.mark.parametrize("sampler", ["greedy", "probabilistic"])
def test_full_reply_branch_and_recovery(tp, hit, sampler, tmp_path, monkeypatch):
    plan = runner.plan(tp, sampler, PORT, full_reply=True)
    assert plan["scope"] == "full-reply-requests-only"
    cold, warm, negative, branch = plan["requests"]
    assert [r["cap"] for r in plan["requests"]] == [256, 256, 1, 256]
    assert [r["recipe"]["prompt_sha256"] for r in (cold, warm, negative)] == DIGESTS
    assert cold["recipe"]["length"] + cold["cap"] + 32 == 1048576
    assert warm["recipe"]["markers"] == [[1047776, 0]]
    assert branch["recipe"]["markers"] == [[1047776, 1]]
    assert branch["recipe"]["prompt_sha256"] not in DIGESTS
    assert warm["expected_cached_tokens"] == branch["expected_cached_tokens"] == hit
    assert branch["draft_replay_boundary"] == 1047776
    root = tmp_path / "fresh"
    rows = records(tp, sampler, full_reply=True)
    calls = []

    def capture(url, **kwargs):
        calls.append((kwargs["cap"], kwargs["expect_rejection"]))
        return rows[len(calls) - 1]

    monkeypatch.setattr(runner, "_long_completion_request", capture)
    result = runner.run(root, tp, sampler, PORT, full_reply=True)
    assert result == runner.review(root, tp, sampler, PORT, full_reply=True)
    assert result["scope"] == plan["scope"] and not result["device_claim"]
    assert calls == [(256, False), (256, False), (1, True), (256, False)]
    with pytest.raises(ValueError):
        runner.review(root, tp, sampler, PORT)
    with pytest.raises(ValueError):
        runner.completion_summary(rows[:-1], tp, sampler, full_reply=True)
    for index, key, value in [
        (0, "completion_tokens", 32),
        (1, "finish_reason", "stop"),
        (2, "http_status", 200),
        (3, "cached_tokens", 0),
        (3, "prompt_sha256", warm["recipe"]["prompt_sha256"]),
    ]:
        changed = rows.copy()
        changed[index] = rows[index] | {key: value}
        with pytest.raises(ValueError):
            runner.completion_summary(changed, tp, sampler, full_reply=True)

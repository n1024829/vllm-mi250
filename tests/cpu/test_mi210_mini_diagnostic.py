"""The five-arm handoff uses no device, socket or weights in this rehearsal."""

import os
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from scripts import mi210_mini_diagnostic as diagnostic
from vllm_cdna2.io import read
from vllm_cdna2.models.inkling2_mini import components


@pytest.fixture
def session(monkeypatch, tmp_path):
    path = tmp_path / "isolated"
    for key in tuple(os.environ):
        if key.startswith("VLLM_CDNA2_") or key in ("TRITON_INTERPRET", "VLLM_BATCH_INVARIANT"):
            monkeypatch.delenv(key)
    for key, value in {"VLLM_CDNA2_ENABLE": "0", "HF_HUB_OFFLINE": "1", "MINI_SESSION_ID": path.name}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(diagnostic, "time", SimpleNamespace(time=lambda: 100, monotonic=lambda: 0))
    fake = SimpleNamespace(cuda=SimpleNamespace(get_device_name=lambda i: "AMD Instinct MI210"))
    monkeypatch.setattr(components, "gpu", lambda: (fake, [0]))
    monkeypatch.setattr(diagnostic.runtime, "check_version", diagnostic.runtime.rocm_build)
    monkeypatch.setattr(diagnostic.mini_4k, "check", lambda p: "locked")
    monkeypatch.setattr(diagnostic.catalog, "checkpoint_identity", lambda p: "locked")
    return path


def decoded(positions):
    prompt = list(range(2, 130))
    tokens = list(range(16))
    checks = []
    for i, token in enumerate(tokens, 1):
        gap = 0.125 if i in positions else 0.0
        checks.append(
            dict(
                position=i,
                token=token,
                decode_logprob=-1.0,
                teacher_top=token,
                teacher_logprob=-1.0 + gap,
                difference=gap,
            )
        )
    return dict(
        stream=dict(status="pass", output_token_ids=tokens, prompt_token_ids=prompt),
        generated=dict(token_ids=tokens, logprobs=[-1.0] * 16, prompt_token_ids=prompt),
        checks=checks,
        stream_match=True,
    )


@pytest.mark.parametrize("drift", (False, True))
def test_fresh_workers_preserve_both_orders_and_restore_default(monkeypatch, session, drift):
    calls = []
    monkeypatch.setenv(diagnostic.PROFILE, "default")

    @contextmanager
    def serving(trial, path):
        profile = os.environ[diagnostic.PROFILE]
        calls.append((profile, trial["unsplit"]))
        assert trial["layer_diagnostic"] and not trial["prefix_cache"]
        assert trial["tp"] == 1 and trial["mode"] == "eager"
        assert trial["mini_expert_warps"] == (2 if profile == "default" else 4)
        assert trial["mini_fusion"] is None
        yield dict(
            workers=[
                dict(
                    rank=0,
                    site_sha256=trial["build_sha256"],
                    mini_fusion=None,
                    fusion_enabled=False,
                    device_name="AMD Instinct MI210",
                )
            ]
        )

    def decode(path, prompt):
        assert (path / "compare.ready").exists() and prompt == list(range(2, 130))
        profile, unsplit = calls[-1]
        return decoded(([6] if unsplit else [2, 6]) if profile == "untuned" and drift else [])

    monkeypatch.setattr(diagnostic.serve, "serving", serving)
    monkeypatch.setattr(diagnostic.serve, "decode_consistency", decode)
    monkeypatch.setattr(diagnostic.layer_probe, "summarise", lambda data: dict.fromkeys(("2", "5", "6")))
    monkeypatch.setattr(diagnostic, "verify_partials", lambda *args: ({}, {}))
    monkeypatch.setattr(diagnostic, "replay", lambda p: p.name)
    assert diagnostic.run(session.parent, session, 3400) == 0
    report = read(session / "result.json")
    assert report["stage"] == ("rejected" if drift else "complete")
    assert report["fixed"] == "1-untuned"
    assert [r["bad"] for r in report["arms"]] == ([[], [2, 6], [6], [2, 6], []] if drift else [[]] * 5)
    assert calls == [
        ("default", False),
        ("untuned", False),
        ("untuned", True),
        ("untuned", False),
        ("default", False),
    ]
    assert os.environ[diagnostic.PROFILE] == "default"


def test_refuse_mixed_flags_and_oversized_windows(session, monkeypatch):
    with pytest.raises(ValueError, match="work window"):
        diagnostic.run(session.parent, session, 3701)
    monkeypatch.setenv("VLLM_CDNA2_PROFILE", "untuned")
    with pytest.raises(ValueError, match="isolated"):
        diagnostic.run(session.parent, session, 3000)
    assert not session.exists()


def test_yield_before_next_arm(monkeypatch, session):
    clock = iter((100, 100, 100, 301))
    monkeypatch.setattr(diagnostic.time, "time", lambda: next(clock))
    monkeypatch.setattr(diagnostic, "trace", lambda *a: {"bad": [], "checks": "ok"})
    assert diagnostic.run(session.parent, session, 900) == 75
    receipt = read(session / "result.json")
    assert receipt["stage"] == "overrun" and receipt["next_arm"] == "1-untuned"
    assert len(receipt["arms"]) == 1


def test_default_drift_fails_closed(session, monkeypatch):
    monkeypatch.setattr(diagnostic, "trace", lambda *args: {"bad": [2]})
    with pytest.raises(ValueError, match="Control drift"):
        diagnostic.run(session.parent, session, 3000)
    assert not (session / "result.json").exists()


def test_geometry_arm_requires_proof_and_keeps_both_orders(session, monkeypatch):
    from vllm_cdna2.models.inkling2_mini import probe_detail

    monkeypatch.delattr(probe_detail, "verify_teacher_tile", raising=False)
    with pytest.raises(ValueError, match="R1.1 wheel"):
        diagnostic.run(session.parent, session, 3400, teacher_tile=True)
    monkeypatch.setattr(probe_detail, "verify_teacher_tile", lambda rows: None, raising=False)
    calls = []

    def trace(model, path, profile, unsplit, tile):
        calls.append((profile, unsplit, tile))
        return dict(bad=[6] if unsplit and not tile else [], tokens="same", checks=profile)

    monkeypatch.setattr(diagnostic, "trace", trace)
    monkeypatch.setattr(diagnostic, "replay", lambda path: {})
    diagnostic.run(session.parent, session, 3400, teacher_tile=True)
    assert [(p, u) for p, u, t in calls] == [*diagnostic.ARMS[:3], ("untuned", True), *diagnostic.ARMS[3:]]
    assert [t for p, u, t in calls] == [False, False, False, True, False, False]
    assert read(session / "result.json")["stage"] == "rejected"

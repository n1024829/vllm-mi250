"""The short scan must compare identical streams at a fixed effective context length."""
import json

import pytest

from cdna2 import serve
from cdna2.io import digest
from scripts.mi210 import prefill_scan as scan


def sample(budget, upper=False):
    trial, length = scan.profile(budget, upper)
    cmd = serve.serve_command(trial, max_model_len=length)
    assert cmd[cmd.index("--max-num-batched-tokens") + 1] == str(budget)
    assert cmd[cmd.index("--max-model-len") + 1] == str(length)
    assert json.loads(cmd[cmd.index("--compilation-config") + 1])["cudagraph_capture_sizes"] == [1]
    assert "--no-enable-prefix-caching" in cmd
    checks = [dict(phase="warmup" if i < 0 else "measured", block=i, prompt_tokens=n, token_events=32,
                   prompt_sha256=digest(n), generated=32, generated_sha256=digest(n + 1),
                   elapsed=11, tpot_s=.02, ttft_s=9 if i < 0 else 2 + i) for i, n in scan.schedule(upper)]
    return dict(diagnostic=True, build_sha256="a"*64, chunk_budget=budget, length=length, checks=checks,
                prefix_cache=False, request_sha256=digest(cmd), graph_replay_verified=True, full_graph_counts={"1": 32})


def test_two_separate_sweeps():
    for upper, budgets in [(False, scan.BUDGETS), (True, scan.UPPER)]:
        data = [sample(b, upper) for b in budgets]
        results = scan.compare(data, upper)
        assert len(results) == 2 * len(budgets)
        assert all(x["ttft_s"] == 3 and x["decode_tps"] == 50 and x["token_match"] for x in results)
        data[-1]["checks"][0]["generated_sha256"] = digest("changed warmup")
        assert sum(not x["token_match"] for x in scan.compare(data, upper)) == 1
        with pytest.raises(ValueError):
            scan.compare(data[1:], upper)


def test_scan_rejects_mixed_evidence():
    first = sample(512)
    for bad in (dict(build_sha256="b"*64), dict(length=16512), dict(graph_replay_verified=False),
                dict(prefix_cache=True), dict(checks=first["checks"][:-1]), dict(request_sha256="bad")):
        with pytest.raises(ValueError):
            scan.compare([first, dict(sample(2048), **bad)])
    other = sample(8192)
    other["checks"][-1]["prompt_sha256"] = digest("wrong")
    with pytest.raises(ValueError):
        scan.compare([first, other])


def test_scan_rejects_unrelated_profiles():
    trial, length = scan.profile(512, False)
    for change in (dict(max_seqs=2), dict(prefix_cache=True), dict(mode="eager"),
                   dict(chunk_budget=16384), dict(chunk_budget=384), dict(chunk_budget=True)):
        with pytest.raises(ValueError):
            serve.serve_command(dict(trial, **change), max_model_len=length)
    with pytest.raises(ValueError):
        serve.serve_command(trial, max_model_len=length, retention=64)
    with pytest.raises(ValueError):
        scan.profile(16384, False)

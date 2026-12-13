"""Short graph evidence must reproduce the two distinct serial workloads."""
import pytest

from cdna2 import serve
from cdna2.io import rows, save, save_rows
from scripts.mi210 import short_pair


@pytest.fixture
def serial(tmp_path):
    trial = dict(runtime="plugin", mode="decode-graph", full_matrix=True, prefix_cache=False,
                 build_sha256="a" * 64)
    save(tmp_path / "config.json", trial)
    for i in (0, 1):
        root = tmp_path / f"engine-{i}"
        root.mkdir()
        save(root / "server-command.json", serve.serve_command(trial))
        save(root / "dispatch.json", dict(engine=i, start_id=str(i), full_graph_counts={"1": 635},
                                          graph_replay_verified=True, build_sha256=trial["build_sha256"],
                                          mode_requested=trial["mode"], prefix_cache=False))
        save_rows(root / "accuracy.jsonl", [dict(stage="application", verdict="failed")])
        for filename, blocks in (("warmups", range(-3, 0)), ("requests", range(5))):
            requests = []
            for b in blocks:
                start = (b + 3) * 6
                requests.append(dict(prompt_token_ids=[i] * 1024, output_token_ids=[27] * 128,
                                     engine=i, concurrency=1, block=b, prompt_id=f"1024-{b}-0",
                                     input_tokens=1024, output_tokens=128, first_event_tokens=1, token_events=128,
                                     ttft_s=1, tpot_s=4 / 127, error=None, start=start, first=start + 1,
                                     last=start + 5, end=start + 5.5, status="pass", done=True, finish_reason="length"))
            save_rows(root / f"{filename}.jsonl", requests)
    save(tmp_path / "engine-0/receipt.json", short_pair.receipt(tmp_path, 0))
    return tmp_path


def test_serial_receipt(serial):
    r = short_pair.receipt(serial, 1)
    assert r["diagnostic"] and r["failures"] == r["count"] == 1
    assert [v["phase"] for v in r["checks"]] == ["warmup"] * 3 + ["measured"] * 5
    assert all(v["elapsed"] == 5.5 and "output_token_ids" not in v for v in r["checks"])


@pytest.mark.parametrize("fault", ["overlap", "missing", "same_prompt", "same_start", "prefix", "replay"])
def test_bad_short_evidence(serial, fault):
    from cdna2.io import read

    path = serial / "engine-1"
    d = read(path / "dispatch.json")
    if fault == "same_start":
        d["start_id"] = "0"
    elif fault == "prefix":
        d["prefix_cache"] = True
    elif fault == "replay":
        d["full_graph_counts"]["1"] = 634
    save(path / "dispatch.json", d)
    for file in (path / "warmups.jsonl", path / "requests.jsonl"):
        data = rows(file)
        if fault == "same_prompt":
            for v in data:
                v["prompt_token_ids"] = [0] * 1024
        elif fault == "missing":
            data.pop()
        elif fault == "overlap":
            data[0]["end"] = data[1]["first"]
        save_rows(file, data)
    with pytest.raises(ValueError):
        short_pair.receipt(serial, 1)

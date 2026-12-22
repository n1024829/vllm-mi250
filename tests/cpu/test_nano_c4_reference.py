"""Unfused reference timing must follow successful graph and eager parity."""

from types import SimpleNamespace as NS

import pytest

from scripts import nano_c4_reference as r
from vllm_cdna2.io import read, save, sha


def evidence(tmp_path):
    (tmp_path / "model.whl").write_bytes(b"wheel")
    path = tmp_path / "graph.json"
    save(
        path,
        dict(
            passed=True,
            writer_policy="off",
            rollback=True,
            manifest="sealed",
            wheel=sha(tmp_path / "model.whl"),
            stages=list(r.c.STAGES),
        ),
    )
    return NS(out=tmp_path / "results", kit=tmp_path, manifest="sealed", graph_summary=path)


@pytest.mark.parametrize(
    "failure", [None, "boundary", "signatures", "device", "rollback", "manifest", "stats", "wheel"]
)
def test_orders(monkeypatch, tmp_path, failure):
    args = evidence(tmp_path)
    visits = []

    def launch(module, args, arm):
        visits.append(arm)
        rows = [
            dict(
                aggregate_tps=i,
                seconds=i,
                users={n: dict(ttft=i, elapsed=i, decode_tps=i) for n in r.c.NAMES},
            )
            for i in (1, 4, 2)
        ]
        result = dict(
            stage=arm,
            manifest="sealed",
            device="device",
            boundary="ids",
            signatures="tokens",
            refill="matched",
            memory={},
            trials=rows,
            statistics=r.summarize(rows),
            rollback=failure != "rollback",
        )
        if arm == "graph" and failure in ("signatures", "boundary", "device", "manifest"):
            result[failure] = "wrong"
        if failure == "stats":
            result["statistics"] = {}
        return result

    monkeypatch.setattr(r.c, "launch", launch)
    if failure:
        if failure == "wheel":
            (tmp_path / "model.whl").write_bytes(b"changed")
        with pytest.raises(ValueError):
            r.run(args)
        if failure in ("boundary", "signatures", "manifest", "device", "wheel"):
            assert len(visits) <= 2
        assert not (args.out / "summary.json").exists()
    else:
        r.run(args)
        assert tuple(visits) == r.STAGES
        summary = read(args.out / "summary.json")
        assert summary["orders"] == [["serial", "concurrent"], ["concurrent", "serial"]]
        assert summary["results"]["serial-1"]["statistics"]["aggregate_tps"] == dict(
            median=2, minimum=1, maximum=4
        )


@pytest.mark.parametrize("fault", [None, "scores", "sequential", "drift"])
def test_timing(monkeypatch, fault):
    monkeypatch.setattr(r.worker, "sampling", lambda n, scored: n)
    names = r.c.NAMES
    expected = {n: dict(tokens=[i, 9], finish="length") for i, n in enumerate(names)}
    requests = {}

    def add(rid, prompt, params):
        requests[rid] = (prompt["prompt_token_ids"], 0)

    def step():
        out = []
        for rid, (prompt, count) in list(requests.items()):
            finished = count == 1
            tokens = expected[rid.split("-")[1]]["tokens"][: count + 1]
            if fault == "drift":
                tokens[0] += 1
            result = NS(token_ids=tokens, finish_reason="stop" if fault == "scores" else "length")
            out.append(NS(request_id=rid, prompt_token_ids=prompt, outputs=[result], finished=finished))
            if finished:
                del requests[rid]
            else:
                requests[rid] = (prompt, count + 1)
            if fault == "sequential":
                break
        return out

    engine = NS(add_request=add, step=step, has_unfinished_requests=lambda: bool(requests))

    def sample():
        return r.sample(engine, expected, names, "test", clock=iter(range(12)).__next__)

    if fault:
        with pytest.raises(ValueError):
            sample()
    else:
        assert sample()["english"] == dict(ttft=1, elapsed=2, decode_tps=1)


@pytest.mark.parametrize("rows", [[1, 2], [0, 1, 2], [1, 2, float("nan")]])
def test_bad_stats(rows):
    with pytest.raises(ValueError):
        r.stats(rows)


def test_fused_summary_cannot_gate_unfused_reference(tmp_path):
    args = evidence(tmp_path)
    row = read(args.graph_summary)
    row["writer_policy"] = "c1=b64w1,c4=b128w2"
    with pytest.raises(ValueError, match="graph campaign"):
        r.gate(row, args.manifest, row["wheel"])

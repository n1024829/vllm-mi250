"""Mini trimmed draft startup and live calls have different incoming geometry."""
import json

import pytest

from cdna2 import serve
from cdna2.io import append, digest, save
from cdna2.mini_width import width
from scripts import dspark_native_proof as proof


@pytest.mark.parametrize("name", [None, "seven", "trim4", "direct4"])
def test_two_request_draft_fits_target_capture_limit(name, tmp_path):
    size = width(name)
    trial = dict(runtime="plugin", method="dspark", mode="decode-graph",
                 mtp=str(tmp_path / "mtp"), num_speculative_tokens=size.draft)
    if name is not None:
        trial["width_arm"] = name
    cmd = serve.serve_command(trial)
    cfg = json.loads(cmd[cmd.index("--compilation-config")+1])
    requests = cfg["decode_cudagraph_capture_request_sizes"]
    assert cfg["cudagraph_mode"] == "FULL_DECODE_ONLY"
    assert cfg["prefill_cudagraph_capture_token_sizes"] == []
    assert requests[:2] == [1, 2]
    # vLLM 0.35 clips draft capture shapes to the largest target token count.
    assert max(requests)*(size.verify + 1) >= 2*(size.draft + 1)
    assert requests == ([1, 2, 4] if name == "trim4" else [1, 2])
    eager = serve.serve_command(dict(trial, mode="eager"))
    assert "--compilation-config" not in eager


def record(path, seq, phase, incoming, rows, requested, *, graph=False):
    n = len(rows)
    execution = "decode-graph" if graph else "eager"
    call = dict(phase=phase, seq=seq, execution=execution, start_id="test", num_reqs=n,
                speculator=proof.fixed.SPECULATOR, query_width=8, width=sum(rows),
                padded=sum(rows), scheduled=rows, draft_tokens=sum(incoming),
                has_prefill=False, is_prefilling=[False]*n, decode_graph_eligible=True)
    slots = [dict(owner_sha256=digest(i), slot=i, width=size, incoming=count,
                  computed=65, prompt_tokens=65)
             for i, (size, count) in enumerate(zip(rows, incoming, strict=True))]
    worker = dict(start_sha256=digest("test"), phase=phase, seq=seq, execution=execution, slots=slots,
                  requested_steps=requested, replays=int(graph), graph_reqs=n if graph else 0,
                  generations=int(not graph), storage=[] if graph else [[0, sum(rows)]])
    append(path / proof.fixed.CALLS, call)
    append(path / proof.fixed.WORKER, worker)


def verify(path):
    save(path / proof.fixed.LIFETIME, dict(speculator=proof.fixed.SPECULATOR, modes=[], width=8))
    return proof._workers(path, "test", "decode-graph", {"recovery": 2}, width("trim4"))


@pytest.mark.parametrize("startup", [([7]*16, [8]*16), ([7, 0], [8, 1]), ([7], [8])])
def test_trim_startup_uses_draft_rows_but_never_earns_live_credit(tmp_path, startup):
    record(tmp_path, 0, "startup", *startup, 7)
    record(tmp_path, 1, "recovery", [4, 4], [5, 5], 4, graph=True)
    live, = verify(tmp_path)
    assert live[2] == "batched" and live[0]["seq"] == 1


@pytest.mark.parametrize("count,size,requested", [(5, 6, 7), (6, 7, 7), (7, 5, 7), (7, 8, 4), (8, 9, 7)])
def test_trim_rejects_wrong_startup_shape(tmp_path, count, size, requested):
    record(tmp_path, 0, "startup", [count], [size], requested)
    record(tmp_path, 1, "recovery", [4, 4], [5, 5], 4, graph=True)
    with pytest.raises(ValueError, match="invalid worker slot"):
        verify(tmp_path)


@pytest.mark.parametrize("count,graph,reason", [(7, True, "invalid worker slot"), (4, False, "fallback")])
def test_trim_keeps_live_width_and_draft_replay_strict(tmp_path, count, graph, reason):
    record(tmp_path, 0, "recovery", [count]*2, [count+1]*2, 4, graph=graph)
    with pytest.raises(ValueError, match=reason):
        verify(tmp_path)

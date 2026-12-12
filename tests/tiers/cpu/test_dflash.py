import json
from contextlib import contextmanager

import pytest

from cdna2 import dflash, serve, spec_bench
from cdna2.io import read, save, sha


def config():
    return dict(target_layer_ids=[5, 23, 41, 48], mask_token_id=200056, block_size=8,
                conv_group_size=16, conv_kernel_size=2, selector_top_k=16, selector_rank=256,
                selector_softcap_mode="after_correction", final_logit_softcapping=30.0)


@pytest.mark.parametrize("change", [
    dict(target_layer_ids=ids) for ids in ([-1], [5, 23, 41, 49], [6, 24, 42, 49], [5., 23, 41, 48],
                                          [5, 5, 23, 48], [23, 5, 41, 48], [True], None)
] + [dict(selector_softcap_mode="before_correction"), dict(block_size=7),
     dict(mask_token_id=200058), dict(final_logit_softcapping=float("nan"))])
def test_bad_draft(change):
    dflash.validate_config(config())
    with pytest.raises(ValueError):
        dflash.validate_config(dict(config(), **change))


def test_draft_lock(tmp_path, monkeypatch):
    root = tmp_path / "draft"
    root.mkdir()
    save(root / "config.json", dict(dflash_config=config()))
    weights = root / "model.safetensors"
    weights.write_bytes(b"sample")
    files = {p.name: dict(bytes=p.stat().st_size, sha256=sha(p)) for p in root.iterdir()}
    lock = read(dflash.DATA / "dflash2.lock.json")
    save(tmp_path / "dflash2.lock.json", dict(lock, files=files))
    monkeypatch.setattr(dflash, "DATA", tmp_path)
    assert dflash.verify_draft(root)["files"] == files
    weights.write_bytes(b"tamper")
    with pytest.raises(ValueError, match="verification"):
        dflash.verify_draft(root)
    weights.write_bytes(b"sample")
    (root / "mask_embedding.pt").touch()
    with pytest.raises(ValueError, match="only"):
        dflash.verify_draft(root)


def test_speculative_flag_is_opt_in(tmp_path):
    trial = dict(runtime="plugin")
    base = serve.serve_command(trial)
    assert "--speculative-config" not in base
    trial["draft"] = str(tmp_path)
    cmd = serve.serve_command(trial)
    assert cmd[:-2] == base and cmd[-2] == "--speculative-config"
    assert json.loads(cmd[-1]) == dict(method="cdna2_dflash2", model=str(tmp_path), num_speculative_tokens=7)
    graph = serve.serve_command(dict(trial, mode="decode-graph"))
    sizes = json.loads(graph[graph.index("--compilation-config") + 1])
    assert sizes["decode_cudagraph_capture_request_sizes"] == [1, 2]
    assert sizes["prefill_cudagraph_capture_token_sizes"] == []
    for bad in (dict(runtime="legacy"), dict(prefix_cache=True), dict(tp=2), dict(draft="remote/model"),
                dict(mode="graph")):
        with pytest.raises(ValueError):
            serve.serve_command(dict(trial, **bad))


def scrape(n):
    lines = [f'vllm:request_{p}_time_seconds_{s}{{engine="0",model_name="mini"}} {n}.0'
             for p in ("prefill", "decode") for s in ("count", "sum")]
    lines += [f'vllm:spec_decode_num_{key}_total{{engine="0"}} {n * size}' for key, size in
              (("drafts", 32), ("draft_tokens", 224), ("verified_tokens", 224), ("accepted_tokens", 96))]
    return "\n".join(lines)


def test_spec_metrics():
    old, new = [spec_bench.metrics(scrape(i), True) for i in (3, 8)]
    assert spec_bench.delta(old, new, 5, True)["accepted"] == 480
    for bad in (dict(steps=0), dict(accepted=2000), dict(verified=0), dict(decode_count=9)):
        with pytest.raises(ValueError):
            spec_bench.delta(old, dict(new, **bad), 5, True)
    for invalid in ("", scrape(1) + "\n" + scrape(2), scrape(1).replace("224", "NaN")):
        with pytest.raises(ValueError):
            spec_bench.metrics(invalid, True)


@pytest.mark.parametrize("diverge,mode", [(False, "eager"), (True, "eager"), (False, "decode-graph")])
def test_spec_benchmark(tmp_path, monkeypatch, diverge, mode):
    order = []

    @contextmanager
    def fake_server(trial, out, engine):
        order.append(("draft" in trial, engine))
        (out / "logs").mkdir()
        log = out / "logs/server.log"
        log.touch()
        if "draft" in trial:
            save(out / "draft.json", dict(speculator="MiniDFlashSpeculator", model="DFlash2Qwen3ForCausalLM",
                 capture=[6, 24, 42, 49], vocab=200058, post_softcap=30, embedding_norm="Inkling2RMSNorm", steps=7))
        yield
        if mode == "decode-graph":
            width = 8 if "draft" in trial else 1
            log.write_text(f"| {width} | {width} | 0 | FULL | 254 |", encoding="utf-8")

    def stream(ids, length, case):
        spec = order[-1][0]
        dt = .1 if spec else .2
        return dict(status="pass", done=True, finish_reason="length", prompt_token_ids=ids,
                    input_tokens=1024, output_tokens=length, output_token_ids=[42] * 127 + [int(spec and diverge)],
                    token_events=40 if spec else 128, start=0, first=1, last=1 + 127 * dt,
                    end=28, ttft_s=1, tpot_s=dt, error=None, first_event_tokens=1)

    monkeypatch.setattr(serve, "serving", fake_server)
    monkeypatch.setattr(serve, "prompt_tokens", lambda text: [1])
    monkeypatch.setattr(serve, "stream_request", stream)
    monkeypatch.setattr(spec_bench, "scrape", lambda out, name, spec:
                        spec_bench.metrics(scrape(3 if name == "before" else 5), spec))
    monkeypatch.setattr(spec_bench, "verify_draft", lambda *a: {})
    monkeypatch.setattr(spec_bench, "checkpoint_check", lambda *a, **k: [])
    monkeypatch.setattr(spec_bench.bench, "build_identity", lambda: {})
    root = tmp_path / "results"
    if diverge:
        with pytest.raises(ValueError, match="diverged"):
            spec_bench.run(root, tmp_path, tmp_path, 2, mode)
    else:
        spec_bench.run(root, tmp_path, tmp_path, 2, mode)
    assert order == [(False, 0), (True, 0), (True, 1), (False, 1)]
    report = read(root / "result.json")
    assert report["accepted_per_step"] == 3 and report["acceptance"] == pytest.approx(3/7)
    assert report["greedy_parity"] is not diverge
    assert report["paired_decode_speedup"] == (None if diverge else 2)

"""Rehearse Mini comparison gates with synthetic streams. No server or accelerator."""

import argparse
import os
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from vllm_cdna2 import serve
from vllm_cdna2.io import read, save, sha
from vllm_cdna2.models.inkling2 import dspark
from vllm_cdna2.models.inkling2_mini import spec_bench as bench
from vllm_cdna2.models.inkling2_mini.draft_evidence import DraftExecution
from vllm_cdna2.runtime import runtime


def prom(n, spec):
    lines = [
        f'vllm:request_{p}_time_seconds_{s}{{engine="0"}} {n}.0'
        for p in ("prefill", "decode")
        for s in ("count", "sum")
    ]
    if spec:
        lines += [
            f'vllm:spec_decode_num_{key}_total{{engine="0"}} {n * size}'
            for key, size in (
                ("drafts", 32),
                ("draft_tokens", 224),
                ("verified_tokens", 224),
                ("accepted_tokens", 96),
            )
        ]
        lines += [
            f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{position="{i}"}} {n * v}'
            for i, v in enumerate((32, 24, 16, 12, 8, 4, 0))
        ]
    return "\n".join(lines)


class SyntheticWorker:
    def _generate_draft(self):
        pass

    def _prepare_graph_replay(self):
        pass

    def propose(self, batch, *, execution, **kwargs):
        if execution == "decode-graph":
            self._prepare_graph_replay()
        elif execution == "eager":
            self._generate_draft()


class MiniDSparkSpeculator(DraftExecution, SyntheticWorker):
    num_query_per_req = 8


def fake(root, mode, *, method="all", fault=None, blocks=5, smoke=False):
    order = []
    worker = None

    def proposals(phase, count=1, n=1):
        if worker is None:
            return
        sizes = [8] * n
        batch = SimpleNamespace(
            num_reqs=n,
            num_tokens=8 * n,
            num_tokens_after_padding=8 * n,
            num_draft_tokens=7 * n,
            num_scheduled_tokens=sizes,
            is_prefilling_np=[False] * n,
            has_prefill=False,
            decode_graph_eligible=True,
        )
        for i in range(count):
            execution = "eager" if phase == "startup" else mode
            if fault == phase + "-fallback" and i == 0:
                execution = "eager"
            if fault == "execution" and phase == "measured":
                execution = None
            worker.propose(batch, execution=execution)

    @contextmanager
    def server(trial, out, engine):
        nonlocal worker
        arm = trial["method"]
        order.append((arm, engine))
        (out / "logs").mkdir()
        log = out / "logs/server.log"
        log.touch()
        save(out / "server-command.json", serve.serve_command(trial))
        if arm != "none":
            record = (
                dspark.expected_dispatch()
                if arm == "dspark"
                else dict(
                    speculator="MiniDFlashSpeculator",
                    model="DFlash2Qwen3ForCausalLM",
                    capture=[6, 24, 42, 49],
                    vocab=200058,
                    post_softcap=30,
                    embedding_norm="Inkling2RMSNorm",
                    steps=7,
                )
            )
            if fault == "dispatch":
                record["model"] = "WrongModel"
            save(out / "draft.json", record)
            if arm != "dspark":
                save(
                    out / "draft-execution.json",
                    dict(
                        speculator=record["speculator"], width=8, modes=[] if fault == "execution" else [mode]
                    ),
                )
        with patch.dict(os.environ, VLLM_CDNA2_EVIDENCE_DIR=str(out)):
            worker = MiniDSparkSpeculator() if arm == "dspark" else None
            proposals("startup", 2)
            receipt = dict(
                rank=0,
                rocr="0",
                method=arm,
                vllm=runtime()["vllm"] + "+synthetic",
                device_name="synthetic MI210",
                formats=["nvfp4"] * 20 + ["mxfp8"] * 4,
                visits=[1] * 6 + [3] * 12 + [1] * 6,
                loop_passes=3,
                model="vllm_cdna2.models.inkling2_mini.mini",
                experts="vllm_cdna2.models.inkling2.backend.moe",
                activation="nvfp4/mxfp8",
                kv="bfloat16",
            )
            save(out / "worker-0.json", receipt)
            yield dict(
                method=arm,
                engine=engine,
                prefix_cache=False,
                mode_requested=mode,
                device_name=receipt["device_name"],
                workers=[receipt],
            )
        if mode == "decode-graph" and fault != "graph":
            width = 1 if arm == "none" else 8
            count = blocks * (127 if arm == "none" else 32)
            if fault == "short-target" and arm == "dspark":
                count -= 1
            log.write_text(f"| {width} | {width} | 0 | FULL | {count} |", encoding="utf-8")

    def stream(ids, length, case):
        proposals("warmup" if "--" in case else "measured", 31 if fault == "short-draft" else 33)
        spec = order[-1][0] != "none"
        dt = 0.1 if spec else 0.2
        bad = spec and ((fault == "mismatch" and case == "0-0") or (fault == "warmup" and case == "0--3"))
        bad |= fault == "both-drift" and case == "1-1"
        return dict(
            status="pass",
            done=True,
            finish_reason="length",
            prompt_token_ids=ids,
            input_tokens=1024,
            output_tokens=length,
            output_token_ids=[42] * 127 + [int(bad)],
            token_events=40 if spec else 128,
            start=0,
            first=1,
            last=1 + 127 * dt,
            end=28,
            ttft_s=1,
            tpot_s=dt,
            error=None,
            first_event_tokens=1,
        )

    def greedy(prompts, max_tokens=16):
        proposals("recovery" if len(prompts) == 1 else "batched", n=len(prompts))
        return [
            dict(
                prompt_token_ids=p,
                token_ids=[99 if fault == "cache" and max_tokens == 9 else 42] * max_tokens,
                logprobs=[-0.1] * max_tokens,
            )
            for p in prompts
        ]

    def scrape(out, name, spec):
        text = prom(3 if name == "before" else 3 + (1 if smoke else blocks), spec)
        (out / f"{name}.prom").write_text(text, encoding="utf-8")
        data = bench.metrics(text, spec)
        if spec and fault == "position":
            del data["pos6"]
        if spec and fault == "zero":
            for key in ["accepted", *(f"pos{i}" for i in range(7))]:
                data[key] = 0
        return data

    identity = dict(build_sha256="synthetic", mini_expert_warps=2)
    sample = dict(hbm_devices=[] if fault == "memory" else [dict(bus="fake", used_bytes=9999)])
    with (
        patch.multiple(
            serve,
            serving=server,
            stream_request=stream,
            prompt_tokens=lambda s: [1 if fault == "same-prompt" else sum(map(ord, s))],
            greedy_batch=greedy,
        ),
        patch("urllib.request.urlopen", side_effect=AssertionError("No network during rehearsal")),
        patch.object(bench, "drain_graph_stats"),
        patch.multiple(bench, scrape=scrape, verify_draft=lambda *a: {}, checkpoint_check=lambda *a, **k: []),
        patch.object(bench.bench, "build_identity", return_value=identity),
        patch.object(dspark, "verify_draft", return_value={}),
        patch.object(bench.telemetry, "snapshot", return_value=sample),
    ):
        bench.run(
            root,
            Path("/model"),
            Path("/draft").resolve() if method in ("all", "dflash2") else None,
            blocks,
            mode,
            method=method,
            mtp=Path("/mtp").resolve() if method in ("all", "dspark") else None,
            smoke=smoke,
        )
    return order


def rehearse(root, *, method="all"):
    root.mkdir(parents=True)
    fake(root / "smoke", "eager", method="dspark", smoke=True)
    starts = fake(root / "eager", "eager", method=method)
    eager_sha = sha(root / "eager/result.json")
    graph_starts = fake(root / "graph", "decode-graph", method=method)
    assert starts == graph_starts
    if method == "dspark":
        assert starts == [("none", 0), ("dspark", 0), ("dspark", 1), ("none", 1)]
        assert (
            eager_sha == sha(root / "eager/result.json") == read(root / "graph/result.json")["eager_sha256"]
        )
        for mode in ("eager", "graph"):
            result = read(root / mode / "result.json")
            assert result["plan"]["methods"] == ["none", "dspark"] and result["gates_passed"]
            assert result["plan"]["warmups"] == 3 and result["plan"]["blocks"] == 5
            assert (
                result["dspark"]["counters"]["accepted"] > 0
                and len(result["dspark"]["acceptance_by_position"]) == 7
            )
    try:
        fake(root / "mismatch", "eager", method=method, fault="mismatch")
    except ValueError as exc:
        assert "diverged" in str(exc)
    else:
        raise AssertionError("Deliberate mismatch passed")
    result = read(root / "mismatch/result.json")
    assert not result["gates_passed"] and result["first_divergences"][0]["position"] == 127
    assert all("paired_decode_speedup" not in result[k] for k in result["plan"]["methods"])
    save(
        root / "simulation.json",
        dict(
            synthetic=True,
            hardware_evidence=False,
            starts=starts,
            mismatch_blocked=True,
            graph_gate_exercised=True,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--method", choices=("dspark", "all"), default="all")
    args = parser.parse_args()
    rehearse(args.output, method=args.method)

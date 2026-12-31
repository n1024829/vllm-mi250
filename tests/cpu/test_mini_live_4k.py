import json

import pytest

from tests.helpers import mini_dspark_bench as bench
from tests.helpers import mini_live as live
from tests.helpers.mini_live_4k import histories
from vllm_cdna2.io import read


@pytest.mark.parametrize("sampler", ["greedy", "probabilistic"])
def test_bundled_mini(sampler):
    argv = live.command(sampler)
    spec = json.loads(argv[argv.index("--speculative-config") + 1])
    assert argv[2] == spec["model"] == "/model"
    assert spec["draft_sample_method"] == sampler and spec["num_speculative_tokens"] == 7
    assert "--no-enable-prefix-caching" in argv and "--cudagraph-metrics" in argv


def test_proposal_history_stays_with_owner():
    events = [
        dict(
            returned=False, slots=[dict(owner_sha256=i, admitted=True, prompt_sha256=f"p{i}") for i in (0, 1)]
        ),
        dict(
            returned=True,
            slots=[
                dict(owner_sha256=i, retired=False, verified=7, proposed=7, sampled=i + 1) for i in (1, 0)
            ],
        ),
    ]
    assert histories(events) == {"p0": [0], "p1": [1]}
    events[1]["slots"][0]["verified"] = 6
    with pytest.raises(ValueError, match="Clipped"):
        histories(events)


def test_tp2_isolation_strips_mini_profile_and_tp1_overrides():
    env = {key: "1" for key in live.TP1_ONLY_ENV}
    env["VLLM_CDNA2_MINI_PROFILE"] = "256k-chat"
    env["UNRELATED"] = "keep"
    assert live.strip_overrides(env, 2) == {"UNRELATED": "keep"}
    kept = {"VLLM_CDNA2_MINI_PROFILE": "256k-chat", "UNRELATED": "keep"}
    assert live.strip_overrides(kept, 1) == {
        "VLLM_CDNA2_MINI_PROFILE": "256k-chat",
        "UNRELATED": "keep",
    }


def test_tp2_allocation_validation_requires_mi210_two_unique_gpus():
    env = {
        "SLURM_JOB_ID": "12345",
        "SLURM_JOB_PARTITION": "MI210",
        "SLURM_JOB_NUM_NODES": "1",
        "SLURM_NNODES": "1",
        "SLURM_GPUS_ON_NODE": "2",
        "SLURM_JOB_GPUS": "0,1",
        "ROCR_VISIBLE_DEVICES": "0,1",
    }
    record = live.validate_tp2_allocation(env)
    assert record["partition"] == "MI210" and record["gpu_ids"] == [0, 1]
    derived = dict(env)
    derived.pop("ROCR_VISIBLE_DEVICES")
    assert live.validate_tp2_allocation(derived)["gpu_ids"] == [0, 1]
    for change in (
        {"SLURM_JOB_PARTITION": "MI250"},
        {"SLURM_JOB_NUM_NODES": "2"},
        {"SLURM_GPUS_ON_NODE": "4"},
        {"SLURM_JOB_GPUS": "0,0"},
        {"SLURM_JOB_GPUS": "0"},
        {"SLURM_STEP_GPUS": "0"},
        {"ROCR_VISIBLE_DEVICES": "0"},
        {"SLURM_MEM_PER_NODE": "1"},
    ):
        bad = dict(env, **change)
        with pytest.raises(ValueError):
            live.validate_tp2_allocation(bad)
    missing = dict(env)
    missing.pop("SLURM_JOB_NUM_NODES")
    missing.pop("SLURM_NNODES")
    with pytest.raises(ValueError):
        live.validate_tp2_allocation(missing)


def test_tp2_command_and_long_profile_rejection():
    for sampler in ("greedy", "probabilistic"):
        argv = live.command(sampler, tp=2)
        spec = json.loads(argv[argv.index("--speculative-config") + 1])
        assert argv[argv.index("--tensor-parallel-size") + 1] == "2"
        assert spec["draft_sample_method"] == sampler and spec["num_speculative_tokens"] == 7
        assert spec["kv_cache_dtype"] == "bfloat16"
        with pytest.raises(ValueError):
            live.command("probabilistic", "mini-shared-256k", tp=2)
    with pytest.raises(ValueError):
        live.command("greedy", tp=4)


def test_bench_check_tp2_validates_per_rank_receipts(tmp_path):
    from vllm_cdna2.io import digest, save
    from vllm_cdna2.models.inkling2 import dspark
    from vllm_cdna2.models.inkling2_mini import mini_kv_dspark as joint
    from vllm_cdna2.runtime import runtime

    directory = tmp_path / "evidence"
    cfg = dict(target="bf16", sampler="probabilistic", site_sha256="site")
    save(directory / "mini-dspark.json", cfg)
    formats = ["nvfp4"] * 20 + ["mxfp8"] * 4
    visits = [1] * 6 + [3] * 12 + [1] * 6
    for rank in range(2):
        save(
            directory / f"worker-{rank}.json",
            dict(
                site_sha256="site",
                model="vllm_cdna2.models.inkling2_mini.mini",
                experts="vllm_cdna2.models.inkling2.backend.moe",
                rank=rank,
                visits=visits,
                loop_passes=3,
                method="dspark",
                formats=formats,
                activation="nvfp4/mxfp8",
                mini_fusion=None,
                fusion_enabled=False,
                kv="bfloat16",
                vllm=runtime()["vllm"],
            ),
        )
        rank_dir = directory / f"rank-{rank}"
        save(rank_dir / "draft.json", dspark.expected_dispatch())
        save(
            rank_dir / "joint.json",
            dict(
                target="bf16",
                sampler="probabilistic",
                rejection="standard",
                layout=json.loads(json.dumps(joint.layout("bf16", 2))),
                bound=dict(full=8, local=40, conv=48, draft=3),
                logits_shape=[4, 7, 200058],
                rank=rank,
                tp=2,
                status="verified",
            ),
        )
    save(
        directory / "verifier-dispatch.json",
        dict(
            table=digest(joint.TABLE),
            keys=sorted("expert/" + key for key in joint.TABLE["expert"]),
        ),
    )
    bench.check(directory, cfg, formats, tp=2)
    save(
        directory / "rank-1" / "joint.json",
        dict(read(directory / "rank-1" / "joint.json"), sampler="greedy"),
    )
    with pytest.raises(ValueError, match="KV or sampler"):
        bench.check(directory, cfg, formats, tp=2)
    save(directory / "draft.json", dspark.expected_dispatch())
    with pytest.raises(ValueError, match="Mixed TP1"):
        bench.check(directory, cfg, formats, tp=2)


def test_telemetry_map_ranks_unmapped_and_missing():
    from vllm_cdna2 import telemetry

    samples = [
        {
            "hbm_devices": [
                {"bus": "0000:03:00.0", "used_bytes": 123},
                {"bus": "0000:05:00.0", "used_bytes": 999},
            ]
        }
    ]
    mapped = telemetry.map_ranks(samples, {"0": "0000:03:00.0", "1": "0000:04:00.0"})
    assert mapped["available"] is True
    assert mapped["ranks"]["0"]["sampled_peak_bytes"] == 123
    assert mapped["missing"] == [1]
    assert mapped["unmapped_buses"] == ["0000:05:00.0"]

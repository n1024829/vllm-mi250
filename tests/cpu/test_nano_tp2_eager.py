from types import SimpleNamespace

import pytest

from scripts.nano_tp2_eager import check_ranks, replay, settings
from vllm_cdna2.models.mistral5_nano.nano_full import CASES

ENV = dict(
    SLURM_JOB_ID="23",
    SLURM_JOB_PARTITION="MI210",
    SLURM_JOB_NUM_NODES="1",
    SLURM_GPUS_ON_NODE="2",
    SLURM_JOB_GPUS="0,1",
    ROCR_VISIBLE_DEVICES="0,1",
    VLLM_CDNA2_ENABLE="1",
    VLLM_CDNA2_NANO="1",
    VLLM_PLUGINS="vllm_cdna2",
    HF_HUB_OFFLINE="1",
    VLLM_WORKER_MULTIPROC_METHOD="spawn",
)


def test_only_eager_tp2():
    opts = settings(ENV)
    assert opts["tensor_parallel_size"] == 2 and opts["distributed_executor_backend"] == "mp"
    assert opts["enforce_eager"] and opts["max_num_seqs"] == 1 and not opts["enable_prefix_caching"]
    assert "speculative_config" not in opts
    for key in (*ENV, "VLLM_CDNA2_NANO_4K", "VLLM_CDNA2_NANO_GRAPH_4K", "HIP_VISIBLE_DEVICES"):
        with pytest.raises(RuntimeError):
            settings(ENV | {key: ""})


def test_two_matching_banks():
    check_ranks([(1, 3), (0, 3)])
    for records in ([(0, 3)], [(1, 3), (1, 3)], [(0, 0), (1, 0)], [(0, 3), (1, 2)]):
        with pytest.raises(ValueError):
            check_ranks(records)


@pytest.mark.parametrize("fault", [None, "score", "token", "stop"])
def test_reverse_replay_stops_at_first_drift(fault):
    calls = []
    baseline = {name: dict(tokens=[2], scores=[-0.5], finish="stop") for name in CASES}

    def generate(requests, params, use_tqdm):
        ids = requests[0]["prompt_token_ids"]
        calls.append(ids)
        fail = fault if len(calls) == 6 else None
        token = 3 if fail == "token" else 2
        out = SimpleNamespace(
            token_ids=[token],
            finish_reason="length" if fail == "stop" else "stop",
            logprobs=[{token: SimpleNamespace(logprob=-0.61 if fail == "score" else -0.5)}],
        )
        return [SimpleNamespace(finished=True, prompt_token_ids=ids, outputs=[out])]

    llm = SimpleNamespace(generate=generate)
    if fault:
        with pytest.raises(ValueError, match="mismatch"):
            replay(llm, None, baseline)
        assert len(calls) == 6
    else:
        assert replay(llm, None, baseline) == [0, 0]
        expected = [ids for _, ids in CASES.values()]
        assert calls == expected + expected[::-1]

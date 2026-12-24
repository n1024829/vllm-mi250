from types import SimpleNamespace

import pytest

from scripts.nano_tp2_parity import allocation, check_device

ENV = dict(
    SLURM_JOB_ID="123",
    SLURM_JOB_PARTITION="MI210",
    SLURM_JOB_NUM_NODES="1",
    SLURM_GPUS_ON_NODE="2",
    SLURM_JOB_GPUS="0,1",
    ROCR_VISIBLE_DEVICES="0,1",
    WORLD_SIZE="2",
    LOCAL_WORLD_SIZE="2",
    LOCAL_RANK="1",
    RANK="1",
)


def test_rank_contract():
    assert allocation(ENV) == 1
    assert allocation(ENV | dict(RANK="0", LOCAL_RANK="0")) == 0
    for key in ENV:
        with pytest.raises(RuntimeError):
            allocation(ENV | {key: ""})
    for key in ("SLURM_STEP_GPUS", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "LOCAL_RANK"):
        with pytest.raises(RuntimeError):
            allocation(ENV | {key: "0"})


def test_require_both_dies_and_headroom():
    selected = []
    props = [SimpleNamespace(name="AMD Instinct MI210", gcnArchName="gfx90a:x") for _ in range(2)]
    cuda = SimpleNamespace(
        device_count=lambda: 2,
        get_device_properties=props.__getitem__,
        set_device=selected.append,
        mem_get_info=lambda rank: (rank * 4 * 2**30, 64 * 2**30),
        set_per_process_memory_fraction=lambda fraction, rank: selected.append((fraction, rank)),
    )
    runtime = SimpleNamespace(cuda=cuda, version=SimpleNamespace(hip="test"))
    check_device(runtime, 1)
    assert selected == [1, (1 / 32, 1)]
    with pytest.raises(RuntimeError, match="memory"):
        check_device(runtime, 0)
    props[0].name = "MI250"
    with pytest.raises(RuntimeError, match="MI210"):
        check_device(runtime, 1)

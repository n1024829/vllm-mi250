from types import SimpleNamespace

import pytest

from scripts.nano_kv_scratch import check_allocation, check_device

ENV = dict(
    SLURM_JOB_ID="12",
    SLURM_JOB_PARTITION="MI210",
    SLURM_JOB_NUM_NODES="1",
    SLURM_GPUS_ON_NODE="1",
    SLURM_JOB_GPUS="0",
    ROCR_VISIBLE_DEVICES="0",
)


def test_reject_missing_or_ambiguous_allocation():
    check_allocation(ENV, "MI210")
    for key in ENV:
        with pytest.raises(RuntimeError):
            check_allocation({k: v for k, v in ENV.items() if k != key}, "MI210")
    for key in ("SLURM_JOB_GPUS", "SLURM_STEP_GPUS", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        with pytest.raises(RuntimeError):
            check_allocation(ENV | {key: "1"}, "MI210")
    with pytest.raises(RuntimeError):
        check_allocation(ENV, "MI250")


def test_check_actual_die_and_limit_before_fixtures():
    limits = []
    props = SimpleNamespace(name="AMD Instinct MI210", gcnArchName="gfx90a:sramecc+")
    cuda = SimpleNamespace(
        device_count=lambda: 1,
        get_device_properties=lambda _: props,
        mem_get_info=lambda _: (4 * 2**30, 64 * 2**30),
        set_per_process_memory_fraction=lambda fraction, device: limits.append((fraction, device)),
    )
    runtime = SimpleNamespace(cuda=cuda, version=SimpleNamespace(hip="test"))
    check_device(runtime, "MI210")
    with pytest.raises(RuntimeError):
        check_device(runtime, "MI250")
    props.name = "AMD Instinct MI250X"
    check_device(runtime, "MI250")
    with pytest.raises(RuntimeError):
        check_device(runtime, "MI210")
    cuda.mem_get_info = lambda _: (1, 64 * 2**30)
    with pytest.raises(RuntimeError):
        check_device(runtime, "MI250")
    cuda.device_count = lambda: 2
    with pytest.raises(RuntimeError, match="single"):
        check_device(runtime, "MI250")
    assert limits == [(0.03125, 0)]

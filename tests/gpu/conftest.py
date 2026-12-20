import pytest


@pytest.fixture
def dist_init(tmp_path):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )

    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(1, 0, (tmp_path / "rendezvous").as_uri(), 0, backend="nccl")
        try:
            initialize_model_parallel(1, 1)
            yield
        finally:
            cleanup_dist_env_and_memory()

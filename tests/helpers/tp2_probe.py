# SPDX-License-Identifier: Apache-2.0
"""Named RPC for the isolated two-rank smoke test."""


class TP2Probe:
    def cdna2_tp2_sum(self):
        import torch
        from vllm.distributed.communication_op import tensor_model_parallel_all_reduce
        from vllm.distributed.parallel_state import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )

        rank = get_tensor_model_parallel_rank()
        value = torch.tensor([rank + 1.0], device="cuda")
        total = tensor_model_parallel_all_reduce(value).item()
        return rank, get_tensor_model_parallel_world_size(), torch.cuda.current_device(), total

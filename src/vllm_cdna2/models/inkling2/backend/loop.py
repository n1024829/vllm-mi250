# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Looped Inkling2 checkpoints (`loop_config`) on AMD.

The core layers `[core_start, core_end)` run `num_passes` times. Every pass
restarts from the prelude state and keeps separate KV and conv-state caches.
After the first pass, gated low-rank controllers blend messages from the
previous pass into each core sublayer input.
"""

from collections.abc import Sequence

import torch
from torch import nn
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.models.inkling2.configs import Inkling2ModelConfig
from vllm.models.inkling2.processing import Inkling2DummyInputsBuilder, Inkling2MultiModalProcessor
from vllm.multimodal import MULTIMODAL_REGISTRY

from vllm_cdna2.models.inkling2.backend.model import (
    Inkling2DecoderLayer,
    Inkling2ForConditionalGeneration,
    Inkling2Model,
)
from vllm_cdna2.models.inkling2.backend.ops.attn_res import attn_res
from vllm_cdna2.models.inkling2.backend.ops.loop import blend_rms_norm, grouped_linear, pair_rms_norm
from vllm_cdna2.models.inkling2.quant import Inkling2QuantConfig
from vllm_cdna2.models.inkling2_mini.processing import MiniProcessingInfo

LOOP_STREAMS = ("attn", "k", "v", "mlp")


class Inkling2MessageController(nn.Module):
    """Blend a loop message into a core sublayer input."""

    def __init__(self, down: torch.Tensor, gain: torch.Tensor, forget: torch.Tensor) -> None:
        super().__init__()
        self.down_weight = nn.Parameter(down, requires_grad=False)
        self.gain_weight = nn.Parameter(gain, requires_grad=False)
        self.forget_weight = nn.Parameter(forget, requires_grad=False)

    def forward(self, dest: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        """fp32 `(T, D)` `dest` and `message` -> fp32 `(T, D)`."""
        pair = torch.stack((dest, message), dim=1)
        pair = pair * torch.rsqrt(pair.square().mean(-1, keepdim=True) + 1e-6)
        normalized = pair.to(torch.bfloat16).flatten(1)
        hidden = grouped_linear(normalized[None], self.down_weight[None], torch.bfloat16)[0]
        gain = grouped_linear(hidden[None], self.gain_weight[None])[0]
        forget = grouped_linear(hidden[None], self.forget_weight[None])[0]
        return (1.0 - torch.tanh(forget)) * dest + torch.tanh(gain) * message


class Inkling2LoopDecoderLayer(Inkling2DecoderLayer):
    """A loop core layer with per-pass caches and stream message controllers."""

    def __init__(
        self,
        config: Inkling2ModelConfig,
        layer_id: int,
        quant_config: Inkling2QuantConfig | None,
        prefix: str,
    ) -> None:
        super().__init__(config, layer_id, quant_config, prefix, num_passes=config.num_loop_passes)
        assert config.loop_config is not None
        rank, width = config.loop_config["gate_rank"], config.hidden_size
        streams = len(LOOP_STREAMS)
        self.register_buffer(
            "controller_down",
            torch.empty(streams, rank, 2 * width, dtype=torch.bfloat16),
            persistent=False,
        )
        self.register_buffer(
            "controller_gain_forget",
            torch.empty(streams, 2 * width, rank, dtype=torch.bfloat16),
            persistent=False,
        )
        self.controllers = nn.ModuleDict(
            {
                stream: Inkling2MessageController(
                    self.controller_down[i],
                    self.controller_gain_forget[i, :width],
                    self.controller_gain_forget[i, width:],
                )
                for i, stream in enumerate(LOOP_STREAMS)
            }
        )

    def process_weights_after_loading(self) -> None:
        for i, controller in enumerate(self.controllers.values()):
            down, gain_forget = self.controller_down, self.controller_gain_forget
            assert controller.down_weight.data_ptr() == down[i].data_ptr()
            assert controller.gain_weight.data_ptr() == gain_forget[i].data_ptr()

    def blend(
        self,
        streams: slice,
        dest: torch.Tensor,
        message: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_eps: float,
    ) -> torch.Tensor:
        """Blend fp32 `(S, T, D)` streams and apply each stream's RMSNorm."""
        pair = pair_rms_norm(dest, message)
        down = self.controller_down[streams]
        up = self.controller_gain_forget[streams]
        hidden = grouped_linear(pair, down, torch.bfloat16)
        gain_forget = grouped_linear(hidden, up, torch.float32)
        return blend_rms_norm(dest, message, gain_forget, norm_weight, norm_eps)


class Inkling2LoopModel(Inkling2Model):
    def __init__(
        self,
        config: Inkling2ModelConfig,
        quant_config: Inkling2QuantConfig | None,
        prefix: str,
    ) -> None:
        config.check_loop_options()
        super().__init__(config, quant_config, prefix)
        self.loop_core = config.loop_core_layers
        self.hidden_size = config.hidden_size
        shape = (2 * len(self.loop_core), config.hidden_size)
        self.middle_cycle_cross_pass_queries = nn.Parameter(
            torch.zeros(shape, dtype=torch.float32), requires_grad=False
        )
        self.middle_cycle_cross_pass_kv_queries = nn.Parameter(
            torch.zeros(shape, dtype=torch.float32), requires_grad=False
        )
        self.register_buffer(
            "message_queries",
            torch.zeros(
                len(self.loop_core),
                len(LOOP_STREAMS),
                config.hidden_size,
                dtype=torch.float32,
            ),
            persistent=False,
        )

    def process_weights_after_loading(self) -> None:
        queries = self.middle_cycle_cross_pass_queries.view(-1, 2, self.hidden_size)
        kv_queries = self.middle_cycle_cross_pass_kv_queries.view(-1, 2, self.hidden_size)
        stacked = torch.stack((queries[:, 0], kv_queries[:, 0], kv_queries[:, 1], queries[:, 1]), 1)
        self.message_queries.copy_(stacked * self.hidden_size**-0.5)

    def _make_layer(
        self,
        config: Inkling2ModelConfig,
        layer_id: int,
        quant_config: Inkling2QuantConfig | None,
        prefix: str,
    ) -> Inkling2DecoderLayer:
        if layer_id in config.loop_core_layers:
            return Inkling2LoopDecoderLayer(config, layer_id, quant_config, prefix)
        return super()._make_layer(config, layer_id, quant_config, prefix)

    def _max_loop_blocks(self) -> int:
        num_blocks = max_blocks = 0
        core = self.loop_core
        for i in [*range(core.start), *core, *range(core.stop, len(self.layers))]:
            num_blocks += i % self.block_size == 0
            max_blocks = max(max_blocks, num_blocks)
        return max_blocks

    def _run_layer(
        self,
        i: int,
        pass_idx: int,
        stack: torch.Tensor,
        num_blocks: int,
        inputs: torch.Tensor | Sequence[torch.Tensor] | None,
        bank: torch.Tensor | None,
        next_query: torch.Tensor,
        next_norm: nn.Module | None,
        positions: torch.Tensor,
        tau: torch.Tensor | None,
    ) -> tuple[int, torch.Tensor]:
        layer = self.layers[i]
        partial = stack[num_blocks]
        owner = layer.conv_states[pass_idx]
        messages = None
        if bank is not None:
            assert isinstance(layer, Inkling2LoopDecoderLayer) and inputs is not None
            assert bank.shape[0] == 2
            messages = attn_res(
                bank[:1],
                bank[1],
                None,
                self.message_queries[i - self.loop_core.start],
                None,
                0.0,
                True,
            )
            dests, norm_weight = inputs, layer.attn_norm.weight
            if layer.is_local:
                dests = dests.expand(3, -1, -1)
                norm_weight = norm_weight.expand(3, -1)
            attn_inputs = layer.blend(slice(0, 3), dests, messages[:3], norm_weight, layer.attn_norm.eps)
        elif inputs is None:
            assert num_blocks == 0
            attn_inputs = [layer.attn_norm(partial, j) for j in range(layer.num_attn_inputs)]
        else:
            attn_inputs = inputs
        attn_partial = layer.attention(positions, attn_inputs, tau, pass_idx=pass_idx)
        attn_out = layer.attn_sconv(
            tensor_model_parallel_all_reduce(attn_partial),
            positions,
            owner=owner,
        )

        first = i % self.block_size == 0
        mlp_query = self.attn_res.mlp_queries[i]
        if messages is None:
            norm = layer.mlp_norm
            if first:
                mlp_in = attn_res(
                    stack[: num_blocks + 1],
                    attn_out,
                    None,
                    mlp_query,
                    norm.weight,
                    norm.eps,
                    self.normalize_values,
                )
            else:
                mlp_in = attn_res(
                    stack[:num_blocks],
                    partial,
                    attn_out,
                    mlp_query,
                    norm.weight,
                    norm.eps,
                    self.normalize_values,
                )
        else:
            assert isinstance(layer, Inkling2LoopDecoderLayer)
            if first:
                mixed = attn_res(
                    stack[: num_blocks + 1],
                    attn_out,
                    None,
                    mlp_query,
                    None,
                    0.0,
                    self.normalize_values,
                )
            else:
                mixed = attn_res(
                    stack[:num_blocks],
                    partial,
                    attn_out,
                    mlp_query,
                    None,
                    0.0,
                    self.normalize_values,
                )
            mlp_in = layer.blend(
                slice(3, 4),
                mixed,
                messages[3:],
                layer.mlp_norm.weight,
                layer.mlp_norm.eps,
            )

        residual = None if first else partial
        if residual is None:
            num_blocks += 1
        layer.mlp_sconv(
            layer.mlp(mlp_in[0], pass_idx=pass_idx),
            positions,
            addend=attn_out,
            residual=residual,
            out=stack[num_blocks],
            owner=owner,
        )
        outputs = attn_res(
            stack[:num_blocks],
            stack[num_blocks],
            None,
            next_query,
            None if next_norm is None else next_norm.weight,
            0.0 if next_norm is None else next_norm.eps,
            self.normalize_values,
        )
        return num_blocks, outputs

    def forward(
        self, positions: torch.Tensor, inputs_embeds: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        num_tokens, hidden = inputs_embeds.shape
        core = self.loop_core
        num_passes = self.config.num_loop_passes
        stack = inputs_embeds.new_empty((self._max_loop_blocks() + 1, num_tokens, hidden))
        stack[0].copy_(inputs_embeds)
        tau = None
        if self.config.log_scaling_n_floor is not None:
            from vllm_cdna2.kernels.common.attention import compute_log_scaling_tau

            tau = compute_log_scaling_tau(
                positions,
                self.config.log_scaling_n_floor,
                self.config.log_scaling_alpha,
            )
        visits = [(i, 0) for i in range(core.start)]
        visits += [(i, p) for p in range(num_passes) for i in core]
        visits += [(i, 0) for i in range(core.stop, len(self.layers))]
        aux_hidden_states = []
        num_blocks = 0
        inputs = bank = prelude_blocks = prelude_partial = prelude_dests = None
        for visit, (i, pass_idx) in enumerate(visits):
            looped = pass_idx > 0
            if i == core.start and not looped:
                prelude_blocks = num_blocks
                prelude_partial = stack[num_blocks].clone()
            elif i == core.start:
                assert prelude_blocks is not None and prelude_partial is not None
                bank = stack[prelude_blocks + 1 : num_blocks + 1].clone()
                num_blocks = prelude_blocks
                stack[num_blocks].copy_(prelude_partial)
                if prelude_dests is None:
                    prelude_dests = attn_res(
                        stack[:num_blocks],
                        prelude_partial,
                        None,
                        self.attn_res.attn_queries[i - 1],
                        None,
                        0.0,
                        True,
                    )
                inputs = prelude_dests
            if visit in self.aux_hidden_state_layers:
                aux_hidden_states.append(stack[num_blocks].clone())
            if visit + 1 == len(visits):
                next_query, next_norm = self.attn_res.output_query, self.norm
            else:
                next_i, next_pass = visits[visit + 1]
                next_query = self.attn_res.attn_queries[next_i - 1]
                next_norm = None if next_pass else self.layers[next_i].attn_norm
            num_blocks, inputs = self._run_layer(
                i,
                pass_idx,
                stack,
                num_blocks,
                inputs,
                bank if looped else None,
                next_query,
                next_norm,
                positions,
                tau,
            )
        assert inputs is not None
        out = inputs[0]
        if self.aux_hidden_state_layers:
            return out, [*aux_hidden_states, out]
        return out


@MULTIMODAL_REGISTRY.register_processor(
    Inkling2MultiModalProcessor,
    info=MiniProcessingInfo,
    dummy_inputs=Inkling2DummyInputsBuilder,
)
class Inkling2LoopForConditionalGeneration(Inkling2ForConditionalGeneration):
    """The `inkling2_loop` checkpoints' architecture name."""


__all__ = ["Inkling2LoopForConditionalGeneration"]

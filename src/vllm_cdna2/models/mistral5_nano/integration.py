# SPDX-License-Identifier: Apache-2.0
"""Experimental stock-vLLM 0.35.0 bindings. Only imported by the Nano plugin."""

import os
from math import lcm

import torch
from torch import nn
from torch.nn import functional as F
from transformers import PretrainedConfig
from vllm.distributed.communication_op import tensor_model_parallel_all_reduce
from vllm.distributed.parallel_state import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.mamba_utils import MambaStateCopyFuncCalculator, is_conv_state_dim_first
from vllm.model_executor.models.interfaces import HasInnerState, IsHybrid
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionImplBase,
    AttentionMetadataBuilder,
    MultipleOf,
)
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.gpu.spec_decode.mtp.config import MTPSpeculatorConfig

from vllm_cdna2.models.mistral5_nano import fusion, model
from vllm_cdna2.models.mistral5_nano.layout import hf_config, layers, petit_tiles
from vllm_cdna2.models.mistral5_nano.sparse import Batch, Paged, page_bytes
from vllm_cdna2.models.mistral5_nano.weights import Bank


class NanoConfig(PretrainedConfig):
    model_type = "cdna2_nano"


def draft_config(cfg):
    # vLLM's HF parser calls the override on a dummy type before AutoConfig.
    if cfg.model_type == "dummy_" + NanoConfig.model_type:
        return cfg
    if cfg.model_type != NanoConfig.model_type:
        raise ValueError("Expected Nano sidecar config")
    return NanoConfig(**hf_config(True))


class NanoSpeculatorConfig(MTPSpeculatorConfig):
    @classmethod
    def draft_hf_overrides(cls, spec):
        return draft_config

    @classmethod
    def adapt_draft_model_config(cls, spec):
        if spec.num_speculative_tokens not in (1, 2, 3) or spec.draft_lm_head_quantization is not None:
            raise ValueError("Use one to three proposals with the shared target head")


class Builder(AttentionMetadataBuilder):
    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        batch = Batch.from_common(common_attn_metadata)
        # A final one-token prefill chunk can also look like a GDN decode.
        batch.is_prefilling = getattr(common_attn_metadata, "is_prefilling", None)
        return batch


class Backend(AttentionBackend):
    @classmethod
    def supported_kv_cache_layouts(cls):
        return (KVCacheLayout.BLHNC,)

    @staticmethod
    def get_name():
        return "VLLM_CDNA2_NANO"

    @staticmethod
    def get_impl_cls():
        return AttentionImplBase

    @staticmethod
    def get_builder_cls():
        return Builder

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None):
        return [MultipleOf(16)]


class SparseLayer(nn.Module, AttentionLayerBase):
    supports_dcp = False
    num_heads = 16

    def __init__(self, draft):
        super().__init__()
        self.is_draft_layer = draft
        self.kv_cache = None

    def get_attn_backend(self):
        return Backend

    def get_kv_cache_config(self, vllm_config):
        spec = AttentionSpec(
            block_size=vllm_config.cache_config.block_size,
            num_kv_heads=1,
            head_size=256,
            dtype=torch.uint8,
            max_tp_shards=1,
            state_content_bytes=page_bytes(self.is_draft_layer),
        )
        return FullAttentionManager.layer_config(spec)

    def pool(self):
        return Paged(self.kv_cache, self.is_draft_layer)


def shapes(depth):
    conv = (3 + depth, 16896)
    return (conv[::-1] if is_conv_state_dim_first() else conv), (24, 64, 128)


class RecurrentLayer(nn.Module, MambaBase):
    mamba_type = MambaAttentionBackendEnum.GDN_ATTN
    is_kv_cache_tp_replicated = True

    def __init__(self, depth):
        super().__init__()
        self.depth = depth

    def get_state_shape(self):
        return shapes(self.depth)

    def get_state_dtype(self):
        return torch.bfloat16, torch.float32

    def pool(self):
        conv, memory = self.kv_cache
        return (conv.transpose(1, 2) if is_conv_state_dim_first() else conv), memory


class Vocabulary(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.register_buffer("weight", weight)

    def forward(self, ids):
        return F.embedding(ids, self.weight)


class Nano(nn.Module):
    draft = False

    def __init__(self, *, vllm_config, prefix=""):
        super().__init__()
        cfg = vllm_config
        parallel = cfg.parallel_config
        if (
            not cfg.model_config.enforce_eager
            or cfg.cache_config.enable_prefix_caching
            or cfg.cache_config.use_replayssm
            or cfg.model_config.dtype != torch.bfloat16
            or parallel.pipeline_parallel_size != 1
            or parallel.decode_context_parallel_size != 1
            or parallel.prefill_context_parallel_size != 1
            or parallel.enable_expert_parallel
            or cfg.num_speculative_tokens not in (0, 1, 2, 3)
        ):
            raise ValueError("Nano requires eager BF16 TP1/2, no prefix cache, ReplaySSM, PP, CP or EP")
        self.tp = get_tensor_model_parallel_world_size()
        if self.tp not in (1, 2):
            raise ValueError("Nano requires TP1 or TP2")
        device = torch.device(cfg.device_config.device)
        if (
            device.type != "cuda"
            or not torch.version.hip
            or torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] != "gfx90a"
        ):
            raise RuntimeError("Nano runtime requires ROCm gfx90a")
        flag = os.getenv("VLLM_CDNA2_NANO_4K", "0")
        if flag not in ("0", "1"):
            raise ValueError("Expected VLLM_CDNA2_NANO_4K=0 or 1")
        self.candidate = flag == "1" and not self.draft
        graph = os.getenv("VLLM_CDNA2_NANO_GRAPH_4K", "0")
        if graph not in ("0", "1"):
            raise ValueError("Expected VLLM_CDNA2_NANO_GRAPH_4K=0 or 1")
        self.fusion_policy = fusion.parse_policy(os.getenv("VLLM_CDNA2_NANO_FUSION", "off"))
        self.fusion_calls = {rows: 0 for rows in self.fusion_policy}
        c4 = os.getenv("VLLM_CDNA2_NANO_C4", "0")
        if c4 not in ("0", "1"):
            raise ValueError("Expected VLLM_CDNA2_NANO_C4=0 or 1")
        if self.fusion_policy or c4 == "1":
            if not self.candidate or cfg.num_speculative_tokens:
                raise ValueError("Nano fusion and C4 require an ordered 4K target without speculation")
            if (c4 == "1" and cfg.scheduler_config.max_num_seqs != 4) or (
                4 in self.fusion_policy and c4 != "1"
            ):
                raise ValueError("C4 requires the separate Nano C4 opt-in and four request slots")
        # Never combine the two independent opt-ins by accident.
        graph_writer = os.getenv("VLLM_CDNA2_NANO_GRAPH_WRITER", "0")
        if graph_writer != ("1" if graph == "1" and self.fusion_policy else "0"):
            raise ValueError("Set VLLM_CDNA2_NANO_GRAPH_WRITER=1 exactly for graph replay with fusion")
        reference = os.getenv("VLLM_CDNA2_NANO_C4_REFERENCE", "0")
        eager_control = c4 == "1" and graph == "0" and not self.fusion_policy
        if reference != ("1" if eager_control else "0"):
            raise ValueError("Set Nano C4_REFERENCE=1 exactly for the unfused four-slot eager reference")
        if self.candidate and (
            self.tp != 1
            or cfg.model_config.max_model_len > 4096
            or cfg.num_speculative_tokens > 1
            or cfg.scheduler_config.max_num_batched_tokens > 512
            or cfg.scheduler_config.max_num_seqs > (4 if c4 == "1" else 2)
        ):
            raise ValueError(
                "Nano 4K requires TP1, <=512 rows, approved slot count and at most one draft token"
            )
        self.decode_graph = None
        if self.fusion_policy:
            self.fusion_index = next(i for i, kind, _ in layers() if kind == "*")

        from vllm_cdna2.models.mistral5_nano.candidate import prefill_enabled

        self.prefill = prefill_enabled()
        if self.prefill and (not self.candidate or cfg.num_speculative_tokens):
            raise ValueError("Nano prefill requires a 4K target without speculation")
        from vllm_cdna2.models.mistral5_nano.finalist_model import FLAG, select

        self.finalist_plan = select(
            os.getenv(FLAG, "off"),
            c4=c4 == "1",
            graph=graph == "1",
            prefill=self.prefill,
            fusion=os.getenv("VLLM_CDNA2_NANO_FUSION", "off"),
        )
        if graph == "1":
            if not self.candidate or cfg.num_speculative_tokens:
                raise ValueError("Nano graph replay requires VLLM_CDNA2_NANO_4K=1 and target only")
            from vllm_cdna2.models.mistral5_nano.decode_graph import DecodeGraph

            self.decode_graph = DecodeGraph(c4=c4 == "1", writers=self.fusion_policy)
        tiles = petit_tiles(candidate=self.candidate, draft=self.draft)
        if self.candidate:
            from vllm_cdna2.models.mistral5_nano.candidate import expert_layout

            expert_layout(tiles)
        if (self.fusion_policy or c4 == "1") and any(tiles):
            raise ValueError("Nano writer and C4 qualification require row-major experts")
        if self.finalist_plan is not None and any(tiles):
            raise ValueError("Nano finalist qualification requires row-major experts")
        self.model = Bank(device, get_tensor_model_parallel_rank(), self.tp, self.draft, tiles)
        self.model.embed_tokens = None
        self.lm_head = None
        self.cache_layers = nn.ModuleDict()
        self.names = {}
        context = cfg.compilation_config.static_forward_context
        for i, kind, _ in [(0, "*", True)] if self.draft else layers():
            if kind == "-":
                continue
            name = f"{prefix + '.' if prefix else ''}model.layers.{72 if self.draft else i}.attention"
            if name in context:
                raise ValueError(f"Duplicate Nano cache layer {name}")
            layer = RecurrentLayer(cfg.num_speculative_tokens) if kind == "M" else SparseLayer(self.draft)
            self.cache_layers[str(i)] = context[name] = layer
            self.names[i] = name

    def load_weights(self, weights):
        self.model.load(weights)
        if not self.draft:
            self.model.embed_tokens = Vocabulary(self.model["tok_embeddings.weight"])
            self.lm_head = Vocabulary(self.model["output.weight"])
            if self.candidate:
                from vllm_cdna2.models.mistral5_nano.candidate import Ordered

                if self.finalist_plan is None:
                    self.model.ordered = Ordered(self.model, prefill=self.prefill)
                else:
                    from vllm_cdna2.models.mistral5_nano.finalist_model import ordered

                    self.model.ordered = ordered(self.model, self.finalist_plan)
                self.model.serial_projections = True
        # Bank.stream checked every required key. We own buffers, not parameters.
        return set()

    def is_unused_checkpoint_weight(self, name):
        from vllm_cdna2.models.mistral5_nano.layout import VISION

        return name.startswith(VISION) or name.startswith("mtp_") != self.draft

    def embed_input_ids(self, input_ids):
        return self.model.embed_tokens(input_ids)

    def compute_logits(self, hidden_states):
        if self.decode_graph is not None:
            return self.decode_graph.logits(self, hidden_states)
        return self._eager_logits(hidden_states)

    def _eager_logits(self, hidden_states):
        if self.candidate and len(hidden_states) > 1:
            return torch.cat([self._logits(row) for row in hidden_states.split(1)])
        return self._logits(hidden_states)

    def _logits(self, hidden_states):
        x = hidden_states.float()
        return torch.cat([F.linear(x, tile.float()) for tile in self.lm_head.weight.split(4096)], -1)

    def lookup(self, index):
        meta = get_forward_context().attn_metadata
        if meta is None:
            return None, None
        name = self.names[index]
        return self.cache_layers[str(index)].pool(), meta[name]

    def reduce(self, partial):
        return tensor_model_parallel_all_reduce(partial) if self.tp == 2 else partial


class CDNA2NanoForCausalLM(Nano, HasInnerState, IsHybrid):
    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config):
        return torch.bfloat16, torch.float32

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config):
        return shapes(vllm_config.num_speculative_tokens)

    @classmethod
    def get_mamba_state_copy_func(cls):
        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()

    @classmethod
    def get_packed_hybrid_block_size(cls, vllm_config, attn_page_size_1_token, mamba_page_size, alignment):
        # 32 recurrent layers grouped eight to a row. Index + K/V share a page.
        row = 8 * page_bytes(False) + (page_bytes(True) if vllm_config.num_speculative_tokens else 0)
        size = max(vllm_config.cache_config.block_size, (8 * mamba_page_size + row - 1) // row)
        unit = lcm(alignment, 64)
        return ((size + unit - 1) // unit) * unit

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        x = self.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
        if self.decode_graph is not None:
            return self.decode_graph(self, x)
        rows = len(x)
        if (
            rows in self.fusion_policy
            and self.model.observer is None
            and not torch.cuda.is_current_stream_capturing()
        ):
            # Sparse layers share the scheduler's request layout. Check once
            # before any layer updates its cache, never from a graph replay.
            _, batch = self.lookup(self.fusion_index)
            choice = fusion.select(self.fusion_policy, rows, batch)
            if choice is not None:
                from vllm_cdna2.models.mistral5_nano.ordered_writer import launch

                def write(streams, update, gains):
                    out = launch(streams, update, gains, writer=choice)
                    self.fusion_calls[rows] += 1
                    return out

                return model.target(self.model, x, self.lookup, self.reduce, writer=write)
        return model.target(self.model, x, self.lookup, self.reduce)


class CDNA2NanoMTP(Nano):
    draft = True
    has_own_embed_tokens = False
    has_own_lm_head = False
    speculator_config_class = NanoSpeculatorConfig

    def forward(self, input_ids, positions, hidden_states, inputs_embeds=None):
        x = self.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
        pages, meta = self.lookup(0)
        return model.draft_step(self.model, x, hidden_states, pages, meta, self.reduce)[0]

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

from vllm_cdna2 import mooncake
from vllm_cdna2.models.mistral5_nano import model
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
        if spec.num_speculative_tokens not in (1, 2) or spec.draft_lm_head_quantization is not None:
            raise ValueError("Use one or two proposals with the shared target head")


class Builder(AttentionMetadataBuilder):
    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        batch = Batch.from_common(common_attn_metadata)
        # A final one-token prefill chunk can also look like a GDN decode.
        batch.is_prefilling = common_attn_metadata.is_prefilling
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
        mooncake_offload = mooncake.opt_in()
        if (
            not cfg.model_config.enforce_eager
            or (cfg.cache_config.enable_prefix_caching and not mooncake_offload)
            or (getattr(cfg, "kv_transfer_config", None) is not None and not mooncake_offload)
            or cfg.cache_config.use_replayssm
            or cfg.model_config.dtype != torch.bfloat16
            or parallel.pipeline_parallel_size != 1
            or parallel.decode_context_parallel_size != 1
            or parallel.prefill_context_parallel_size != 1
            or parallel.enable_expert_parallel
        ):
            raise ValueError("Nano requires eager BF16 TP1/2, no prefix cache, ReplaySSM, PP, CP or EP")
        if mooncake_offload:
            # Hybrid block/mamba sizes are aligned after model construction.
            mooncake.validate_nano_model_config(cfg, draft=self.draft, require_resolved_layout=False)
        self.tp = get_tensor_model_parallel_world_size()
        if self.tp not in (1, 2):
            raise ValueError("Nano requires TP1 or TP2")
        if self.tp == 2 and cfg.num_speculative_tokens not in (0, 1):
            raise ValueError("Nano TP2 supports at most one MTP proposal")
        if cfg.num_speculative_tokens not in (0, 1, 2):
            raise ValueError("Unsupported Nano MTP depth")
        device = torch.device(cfg.device_config.device)
        if (
            device.type != "cuda"
            or not torch.version.hip
            or torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] != "gfx90a"
        ):
            raise RuntimeError("Nano runtime requires ROCm gfx90a")
        from vllm_cdna2.models.mistral5_nano import vocab_head

        self.vocab_head_mode = vocab_head.options()
        if self.vocab_head_mode != vocab_head.OFF and (self.tp != 1 or cfg.num_speculative_tokens):
            raise ValueError("Nano cached vocabulary head requires TP1 without speculation")
        flag = os.getenv("VLLM_CDNA2_NANO_4K", "0")
        if flag not in ("0", "1"):
            raise ValueError("Expected VLLM_CDNA2_NANO_4K=0 or 1")
        self.candidate = flag == "1" and not self.draft
        from vllm_cdna2.models.mistral5_nano.candidate import context_limit

        self.context_limit = context_limit(cfg, candidate=self.candidate)
        four = os.getenv("VLLM_CDNA2_NANO_C4_EAGER", "0")
        replay_four = os.getenv("VLLM_CDNA2_NANO_C4_GRAPH", "0")
        if replay_four not in ("0", "1") or (replay_four == "1" and four != "1"):
            raise ValueError("Nano C4 graph requires four-slot admission")
        if four not in ("0", "1") or (
            four == "1"
            and (
                not self.candidate
                or cfg.num_speculative_tokens
                or cfg.scheduler_config.max_num_seqs != 4
                or os.getenv("VLLM_CDNA2_NANO_GRAPH_4K", "0") != replay_four
                or os.getenv("VLLM_CDNA2_NANO_PREFILL_4K", "0") != "0"
            )
        ):
            raise ValueError("Nano C4 isolation requires four eager ordered target slots")
        ordered = os.getenv("VLLM_CDNA2_NANO_TP2_ORDERED", "0")
        if ordered not in ("0", "1") or (
            ordered == "1"
            and (
                self.tp != 2
                or flag != "0"
                or cfg.model_config.max_model_len > 256
                or cfg.scheduler_config.max_num_batched_tokens > 64
                or cfg.scheduler_config.max_num_seqs != 1
            )
        ):
            raise ValueError("Ordered Nano TP2 requires one short request and the standard layout")
        self.ordered_tp2 = ordered == "1" and not self.draft
        # The 4K qualification profile remains limited to one proposal.
        # Deeper ordered verification is a separate, explicitly matched experiment.
        deep = os.getenv("VLLM_CDNA2_NANO_MTP_DEPTH")
        if deep is not None and (flag != "1" or deep != "2" or cfg.num_speculative_tokens != 2):
            raise ValueError("Expected matching ordered Nano MTP depth 2")
        if self.candidate and (
            self.tp != 1
            or cfg.model_config.max_model_len > self.context_limit
            or (cfg.num_speculative_tokens > 1 and deep is None)
            or cfg.scheduler_config.max_num_batched_tokens > 512
            or cfg.scheduler_config.max_num_seqs > (4 if four == "1" else 2)
        ):
            raise ValueError(
                "Nano 4K requires TP1, <=512 rows, valid slot count and explicit opt-in above depth one"
            )
        self.decode_graph = None
        self.zero_graph = None
        self.active_graph = None
        from vllm_cdna2.models.mistral5_nano.candidate import prefill_enabled

        self.prefill = prefill_enabled()
        if self.prefill and (not self.candidate or cfg.num_speculative_tokens):
            raise ValueError("Nano prefill requires a 4K target without speculation")
        graph = os.getenv("VLLM_CDNA2_NANO_GRAPH_4K", "0")
        if graph not in ("0", "1"):
            raise ValueError("Expected VLLM_CDNA2_NANO_GRAPH_4K=0 or 1")
        medium = os.getenv("VLLM_CDNA2_NANO_GRAPH_512", "0")
        if medium not in ("0", "1") or (medium == "1" and graph != "1"):
            raise ValueError("Nano graph 512 requires target-only graph replay")
        reads = os.getenv("VLLM_CDNA2_NANO_BATCH_READS", "0")
        verify_graph = os.getenv("VLLM_CDNA2_NANO_MTP_GRAPH", "0")
        if reads not in ("0", "1") or (reads == "1" and graph != "1"):
            raise ValueError("Nano graph metadata batching requires target-only graph replay")
        if graph == "1":
            if not self.candidate or cfg.num_speculative_tokens:
                raise ValueError("Nano graph replay requires VLLM_CDNA2_NANO_4K=1 and target only")
            from vllm_cdna2.models.mistral5_nano.decode_graph import DecodeGraph

            self.decode_graph = DecodeGraph(
                medium=medium == "1", batch_reads=reads == "1", four=replay_four == "1"
            )
        if verify_graph not in ("0", "1") or (
            verify_graph == "1" and (flag != "1" or graph != "0" or cfg.num_speculative_tokens not in (1, 2))
        ):
            raise ValueError("Nano MTP graph requires ordered depth one or two")
        if os.getenv("VLLM_CDNA2_NANO_MTP_CACHE_METADATA", "0") != "0":
            raise ValueError("Nano MTP metadata caching was retired")
        if os.getenv("VLLM_CDNA2_NANO_MTP_GROUP_SLOTS", "0") != "0":
            raise ValueError("Pre-replay slot grouping was retired")
        if os.getenv("VLLM_CDNA2_NANO_MTP_CAPTURE_SLOTS", "0") != "0":
            raise ValueError("Capture-stream slot grouping was retired")
        if os.getenv("VLLM_CDNA2_NANO_MTP_PAGE_OFFSETS", "0") != "0":
            raise ValueError("Cached Nano page offsets were retired")
        zero = os.getenv("VLLM_CDNA2_NANO_MTP_ZERO_GRAPH", "0")
        if zero not in ("0", "1") or (
            zero == "1" and (verify_graph != "1" or cfg.num_speculative_tokens != 1)
        ):
            raise ValueError("Nano K=0 replay requires a depth-one verification graph")
        if verify_graph == "1" and self.candidate:
            from vllm_cdna2.models.mistral5_nano.decode_graph import DecodeGraph

            if zero == "1":
                self.zero_graph = DecodeGraph(zero=True)
            self.decode_graph = DecodeGraph(verify=cfg.num_speculative_tokens)

        from vllm_cdna2.models.mistral5_nano.candidate import (
            check_four_prefill,
            experiment_layout,
            experiment_options,
            expert_layout,
            fusion_layout,
            fusion_options,
            mxfp4_layout,
            mxfp4_options,
            prefill_kernel,
        )

        fusion = fusion_options()
        experiments = experiment_options()
        tiles = petit_tiles(candidate=self.candidate, draft=self.draft)
        stream = mxfp4_options()
        if stream and not self.candidate:
            raise ValueError("Nano MXFP4 stream requires the ordered 4K target")
        tile, reuse, single = 16, False, None
        if self.candidate:
            tile, reuse, single = expert_layout(tiles)
            fusion_layout(fusion, tiles, single, tile, reuse)
            mxfp4_layout(tiles, single, tile, reuse, fusion=fusion)
            experiment_layout(experiments, tiles, single, tile, reuse, fusion)
            if any(experiments) and any(fusion):
                if not self.prefill or cfg.scheduler_config.max_num_seqs > 2:
                    raise ValueError("Combined Nano router requires the ordered 4K prefill profile")
                if self.vocab_head_mode == vocab_head.CACHED_FP32 and (
                    cfg.model_config.max_model_len != 4096
                    or cfg.scheduler_config.max_num_batched_tokens != 512
                    or cfg.scheduler_config.max_num_seqs != 2
                ):
                    raise ValueError(
                        "Combined Nano router with cached head requires max_model_len=4096, "
                        "max_num_batched_tokens=512 and max_num_seqs=2"
                    )
        elif any(experiments):
            raise ValueError("Nano experiments require the ordered 4K target")
        selected_prefill = prefill_kernel(self.prefill, tiles, single, tile, reuse)
        short = os.getenv("VLLM_CDNA2_NANO_SHORT_GRAPH", "0")
        if short != "0":
            from vllm_cdna2.models.mistral5_nano.short_graph import configure

            self.short_graph = configure(
                short, self, cfg, experiments=experiments, fusion=fusion, prefill_kernel=selected_prefill
            )
        finalist = os.getenv("VLLM_CDNA2_NANO_FINALIST", "off")
        if finalist != "off":
            from vllm_cdna2.models.mistral5_nano import finalist_model

            self.finalist_plan = finalist_model.select(
                finalist,
                candidate=self.candidate,
                draft=self.draft,
                tp=self.tp,
                spec=cfg.num_speculative_tokens,
                graph=graph,
                prefill=self.prefill,
                tiles=tiles,
                single=single,
                tile=tile,
                reuse=reuse,
                fusion=fusion,
            )
        if replay_four == "1" and selected_prefill != "off":
            check_four_prefill(cfg)
        self.model = Bank(device, get_tensor_model_parallel_rank(), self.tp, self.draft, tiles)
        self.model.prefill_kernel = selected_prefill
        rows = os.getenv("VLLM_CDNA2_NANO_TP2_ROW_W2", "0")
        if rows not in ("0", "1") or (rows == "1" and ordered != "1"):
            raise ValueError("Row-sharded W2 requires ordered Nano TP2")
        self.model.row_w2 = rows == "1" and self.ordered_tp2
        batch = os.getenv("VLLM_CDNA2_NANO_MTP_BATCH_GDP", "0")
        if batch not in ("0", "1") or (batch == "1" and (flag != "1" or not cfg.num_speculative_tokens)):
            raise ValueError("Batched Nano GDP requires ordered speculative decoding")
        panels = os.getenv("VLLM_CDNA2_NANO_MTP_PANELS", "0")
        if panels not in ("0", "1"):
            raise ValueError("Expected VLLM_CDNA2_NANO_MTP_PANELS=0 or 1")
        residual = os.getenv("VLLM_CDNA2_NANO_MTP_RESIDUAL", "0")
        if residual not in ("0", "1") or (residual == "1" and panels != "1"):
            raise ValueError("VLLM_CDNA2_NANO_MTP_RESIDUAL requires two-row MTP panels")
        if panels == "1" and not self.draft:
            from vllm_cdna2.models.mistral5_nano import arithmetic
            from vllm_cdna2.models.mistral5_nano.mtp_panels import VerificationPanels

            if (
                verify_graph != "1"
                or batch != "1"
                or zero != "0"
                or cfg.num_speculative_tokens != 1
                or cfg.model_config.max_model_len != 4096
                or cfg.scheduler_config.max_num_batched_tokens != 512
                or cfg.scheduler_config.max_num_seqs != 2
                or cfg.cache_config.enable_prefix_caching
                or getattr(cfg, "kv_transfer_config", None) is not None
                or self.vocab_head_mode != vocab_head.OFF
                or os.getenv("VLLM_CDNA2_NANO_INDEX", "scalar") != "scalar"
                or os.getenv("VLLM_CDNA2_NANO_MTP_SHARED_GDP", "0") != "0"
                or any(fusion)
                or any(experiments)
                or stream
                or arithmetic.selected()
                or any(tiles)
                or single is not None
                or tile != 16
                or reuse
                or finalist != "off"
            ):
                raise ValueError("Nano MTP panels require the ordered depth-one 4K verification profile")
            self.decode_graph.mtp_panels = VerificationPanels(residual=residual == "1")
        paired = os.getenv("VLLM_CDNA2_NANO_TP2_BATCH_VERIFY", "0")
        if paired not in ("0", "1") or (
            paired == "1" and (rows != "1" or ordered != "1" or cfg.num_speculative_tokens != 1)
        ):
            raise ValueError("Batched TP2 verification requires ordered row W2 at depth one")
        self.model.batch_mtp_gdp = (batch == "1" and self.candidate) or (paired == "1" and self.ordered_tp2)
        if os.getenv("VLLM_CDNA2_NANO_MTP_DIRECT", "0") != "0":
            raise ValueError("Direct snapshots were retired after qualification")
        self.model.mtp_batched_windows = 0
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
            from vllm_cdna2.models.mistral5_nano import vocab_head

            self.model.embed_tokens = Vocabulary(self.model["tok_embeddings.weight"])
            self.lm_head = Vocabulary(self.model["output.weight"])
            if self.vocab_head_mode == vocab_head.CACHED_FP32:
                vocab_head.prepare(self.lm_head, self.vocab_head_mode)
            if self.candidate or self.ordered_tp2:
                from vllm_cdna2.models.mistral5_nano.candidate import Ordered

                plan = getattr(self, "finalist_plan", None)
                if self.ordered_tp2:
                    self.model.ordered = Ordered(self.model, prefill=False, sharded=True)
                elif plan is None:
                    self.model.ordered = Ordered(self.model, prefill=self.prefill)
                    self.model.ordered.context_limit = self.context_limit
                else:
                    from vllm_cdna2.models.mistral5_nano import finalist_model

                    self.model.ordered = finalist_model.ordered(self.model, plan, prefill=self.prefill)
                if hasattr(self, "short_graph"):
                    self.model.ordered.short_graph = self.short_graph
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
            if getattr(self, "active_graph", None) is not None:
                graph, self.active_graph = self.active_graph, None
                return graph.logits(self, hidden_states)
            return self.decode_graph.logits(self, hidden_states)
        return self._eager_logits(hidden_states)

    def _eager_logits(self, hidden_states):
        from vllm_cdna2.models.mistral5_nano import vocab_head

        if (
            (self.candidate or self.ordered_tp2)
            and len(hidden_states) > 1
            and self.vocab_head_mode == vocab_head.OFF
        ):
            return torch.cat([self._logits(row) for row in hidden_states.split(1)])
        return self._logits(hidden_states)

    def _logits(self, hidden_states):
        from vllm_cdna2.models.mistral5_nano import vocab_head

        if self.vocab_head_mode == vocab_head.OFF:
            x = hidden_states.float()
            return torch.cat([F.linear(x, tile.float()) for tile in self.lm_head.weight.split(4096)], -1)
        if self.vocab_head_mode != vocab_head.CACHED_FP32:
            raise ValueError(f"Unsupported Nano vocabulary head mode: {self.vocab_head_mode!r}")
        return vocab_head.logits(hidden_states, self.lm_head, self.vocab_head_mode)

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
            if getattr(self, "zero_graph", None) is not None:
                self.active_graph = self.zero_graph if len(x) == 1 else self.decode_graph
                return self.active_graph(self, x)
            return self.decode_graph(self, x)
        ordered = getattr(self.model, "ordered", None)
        dispatch = getattr(ordered, "finalist", None) if ordered is not None else None
        if dispatch is not None:
            return dispatch.run(self, x, lambda: model.target(self.model, x, self.lookup, self.reduce))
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

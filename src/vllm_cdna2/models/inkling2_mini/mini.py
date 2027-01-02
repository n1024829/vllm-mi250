"""Worker-side evidence for the looped, text-only gfx90a model."""

import os
from pathlib import Path

from vllm.distributed import get_tensor_model_parallel_rank

from vllm_cdna2.io import append, save
from vllm_cdna2.models.inkling2.backend.loop import Inkling2LoopForConditionalGeneration as LoopModel
from vllm_cdna2.models.inkling2.backend.moe import Cdna2MoE
from vllm_cdna2.models.inkling2.cache import inspect_pass_caches, validate_loop_config
from vllm_cdna2.models.inkling2.precision import constructed_formats
from vllm_cdna2.models.inkling2.quant import Inkling2QuantConfig
from vllm_cdna2.runtime import check_version


def enable_draft_fusion(config, variant, requested, single_rank):
    """Opt in only for a diagnostic Mini DSpark target on the matching site."""
    if requested is None:
        return False
    spec = config.speculative_config
    if (
        requested not in ("A", "B")
        or requested != variant
        or not single_rank
        or spec is None
        or spec.method != "dspark"
        or spec.custom_method
        or config.cache_config.enable_prefix_caching
        or config.parallel_config.tensor_parallel_size != 1
        or config.parallel_config.pipeline_parallel_size != 1
    ):
        raise ValueError("Expected the requested Mini fusion variant with cache-off TP1 DSpark")
    from vllm_cdna2.models.inkling2.dspark import validate_spec
    from vllm_cdna2.models.inkling2_mini.dspark_config import get_eagle3_aux_layers_from_config

    validate_spec(spec, get_eagle3_aux_layers_from_config(spec))
    return True


class Inkling2LoopForConditionalGeneration(LoopModel):
    # An MTP file is never a target shard, even in a bundled publisher snapshot.
    allow_patterns_overrides = ["model-00001-of-00001.safetensors"]

    def __init__(self, *, vllm_config, prefix=""):
        quant = vllm_config.quant_config
        if not isinstance(quant, Inkling2QuantConfig):
            raise ValueError("CDNA 2 Mini requires the plugin quantisation method")
        validate_loop_config(vllm_config.model_config.hf_config.text_config)
        from vllm_cdna2.models.inkling2_mini import mini_kv_dspark as joint

        joint.validate_offload(vllm_config)
        direct = joint.direct(vllm_config.speculative_config)
        if direct or joint.ARM is not None:
            joint.validate_target(vllm_config)
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if self.visual is not None:
            from vllm_cdna2.models.inkling2_mini.processing import two_image_profile

            if two_image_profile(vllm_config.model_config):
                if vllm_config.compilation_config.cudagraph_mm_encoder:
                    raise ValueError("Mini two-image projections require eager vision encoding")
                self.visual.per_image_linears = True
        if not all(isinstance(layer.mlp, Cdna2MoE) for layer in self.model.layers):
            raise RuntimeError("Unexpected expert implementation for CDNA 2 Mini")
        formats = constructed_formats(self.model.layers, quant.formats)
        dtype = str(vllm_config.model_config.dtype).removeprefix("torch.")
        if dtype != "bfloat16" or vllm_config.cache_config.cache_dtype not in ("auto", dtype):
            raise ValueError("Expected BF16 model and KV cache")
        visits = inspect_pass_caches(self.model.layers, self.text_config)
        from vllm_cdna2.models.inkling2.backend.ops import cdna2 as ops

        fusion = getattr(ops, "MINI_FUSION", None)
        requested = os.environ.get("VLLM_CDNA2_DSPARK_FUSION")
        if fusion or requested is not None:
            single_rank = all(layer.mlp.experts.ep_size == 1 for layer in self.model.layers)
            combined = enable_draft_fusion(vllm_config, fusion, requested, single_rank)
            enabled = single_rank and (vllm_config.speculative_config is None or combined)
            table = None
            if enabled and fusion in ("A", "activation"):
                table = ops.fusion.activation_table(self.model.layers[0].mlp.gate.weight.device)
            for layer in self.model.layers:
                layer.mlp._mini_fusion = enabled
                layer.mlp._mini_table = table
        directory = os.environ.get("VLLM_CDNA2_EVIDENCE_DIR")
        if directory:
            import torch

            rank = get_tensor_model_parallel_rank()
            spec = vllm_config.speculative_config
            launches = getattr(ops, "verifier_launches", None)
            if (Path(directory) / "verifier-enable.json").is_file():
                if (
                    launches is None
                    or spec is None
                    or spec.method != "dspark"
                    or (vllm_config.cache_config.enable_prefix_caching and joint.ARM is None)
                    or vllm_config.parallel_config.tensor_parallel_size != 1
                    or any(layer.mlp.experts.ep_size != 1 for layer in self.model.layers)
                ):
                    raise ValueError("Verifier launch plan requires an opt-in TP1 DSpark target")
                from vllm_cdna2.models.inkling2.dspark import validate_spec
                from vllm_cdna2.models.inkling2_mini.dspark_config import get_eagle3_aux_layers_from_config

                validate = validate_spec if joint.ARM is None else joint.validate_draft
                validate(spec, get_eagle3_aux_layers_from_config(spec))
                launches.enable(Path(directory))
                self._verifier_launches = launches
            elif joint.ARM is not None:
                raise ValueError("Missing packed DSpark launch plan")
            selected = "none" if spec is None else (spec.custom_method or spec.method)
            if selected == "cdna2_dflash2":
                selected = "dflash2"
            if os.environ.get("VLLM_CDNA2_SLOT_DIAGNOSTIC") == "1":
                install_slot_probe(self.model.layers, Path(directory) / f"rank-{rank}" / "slots.jsonl")
            if os.environ.get("VLLM_CDNA2_CHUNK_DIAGNOSTIC") == "1":
                from vllm_cdna2.models.inkling2_mini.chunk_probe import install as install_chunks

                install_chunks(self.model, Path(directory))
            if os.environ.get("VLLM_CDNA2_LAYER_DIAGNOSTIC") == "1":
                from vllm_cdna2.models.inkling2_mini.layer_probe import install

                install(
                    self.model.layers,
                    Path(directory),
                    unsplit=os.environ.get("VLLM_CDNA2_UNSPLIT_DIAGNOSTIC") == "1",
                )
            from vllm_cdna2.runtime import site_hash

            selection = {
                "mini_fusion": fusion,
                "site_sha256": site_hash(Path(ops.__file__).resolve().parents[2]),
                "fusion_enabled": bool(fusion and all(m.mlp._mini_fusion for m in self.model.layers)),
            }
            if requested is not None:
                selection["dspark_fusion"] = requested
            save(
                Path(directory) / f"worker-{rank}.json",
                {
                    **selection,
                    "vllm": check_version(),
                    "rank": rank,
                    "nccl_p2p_disable": os.getenv("NCCL_P2P_DISABLE"),
                    "device_name": torch.cuda.get_device_name(),
                    "rocr": os.getenv("ROCR_VISIBLE_DEVICES"),
                    "model": type(self).__module__,
                    "experts": Cdna2MoE.__module__,
                    "formats": formats,
                    "visits": visits,
                    "activation": "/".join(dict.fromkeys(formats)),
                    "kv": dtype,
                    "loop_passes": self.text_config.num_loop_passes,
                    "method": selected,
                },
            )


def install_slot_probe(layers, path):
    """Opt-in eager diagnostic. Synchronizing metadata reads are excluded from timed runs."""
    from vllm.forward_context import get_forward_context

    path.parent.mkdir(exist_ok=True)
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    steps = {}
    req_ids = []
    original = GPUModelRunner.prepare_inputs

    def prepare(*args, **kwargs):
        batch = original(*args, **kwargs)
        req_ids[:] = batch.req_ids
        return batch

    GPUModelRunner.prepare_inputs = prepare

    def observe(module, args, kwargs):
        metadata = get_forward_context().attn_metadata
        p = kwargs.get("pass_idx", 0)
        owner = module if p == 0 else module.pass_caches[p - 1]
        conv = module.conv_states[p]
        if not isinstance(metadata, dict) or owner.prefix not in metadata or conv.prefix not in metadata:
            return
        step = steps.get(owner.prefix, 0)
        if step >= 96:
            return
        steps[owner.prefix] = step + 1
        attn_md, conv_md = metadata[owner.prefix], metadata[conv.prefix]
        positions = args[0] if args else kwargs["positions"]
        append(
            path,
            {
                "requests": req_ids,
                "layer": owner.prefix,
                "pass": p,
                "step": step,
                "positions": positions.tolist(),
                "query_start_loc": attn_md.query_start_loc.tolist(),
                "seq_lens": attn_md.seq_lens.tolist(),
                "slots": attn_md.slot_mapping.tolist(),
                "conv_slots": conv_md.slot_mapping.tolist(),
                "seq_idx": conv_md.seq_idx.tolist(),
                "query_start": conv_md.query_start.tolist(),
            },
        )

    for i in (0, 6, 17, 20):
        layers[i].attn.register_forward_pre_hook(observe, with_kwargs=True)

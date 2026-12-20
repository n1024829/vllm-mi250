"""Lazy config for vLLM 0.35's custom speculative method registry."""

from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2SpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import get_eagle3_aux_layers_from_config

from vllm_cdna2.models.inkling2_mini.dflash import CAPTURE, TOKENS, validate_config, verify_draft


class MiniDFlashConfig(DFlash2SpeculatorConfig):
    speculator_class = "vllm_cdna2.models.inkling2_mini.dflash_worker.MiniDFlashSpeculator"

    @classmethod
    def configure(cls, spec):
        target = spec.target_model_config
        if (
            target.hf_config.model_type != "inkling2_loop"
            or spec.target_parallel_config.tensor_parallel_size != 1
            or spec.target_parallel_config.pipeline_parallel_size != 1
            or spec.num_speculative_tokens != TOKENS
            or spec.prefill_context_kv_only
        ):
            raise ValueError("Expected Mini TP1 with seven DFlash2 proposals")
        verify_draft(spec.model)
        super().configure(spec)
        hf = spec.draft_model_config.hf_config
        validate_config(hf.dflash_config)
        if hf.is_causal is not False or get_eagle3_aux_layers_from_config(spec) != CAPTURE:
            raise ValueError("Unexpected vLLM DFlash2 attention or capture order")

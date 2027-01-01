"""Declared on the AMD model. Stock DSpark resolves this subclass after from_target."""

from vllm.models.inkling2.speculator_config import Inkling2DSparkSpeculatorConfig
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.worker.gpu.sample.logits_processor import LogitsProcessor
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import get_eagle3_aux_layers_from_config

from vllm_cdna2.models.inkling2.dspark import runtime_draft, validate_spec
from vllm_cdna2.models.inkling2_mini import mini_kv_dspark as joint


class MiniSamplingPolicy(LogitsProcessor):
    """Validate the sampled target at admission. Leave all logits to vLLM."""

    validate_params = staticmethod(joint.validate_sampling)

    def add_request(self, req_idx, sampling_params):
        return False

    def apply(self, logits, ctx):
        return logits


class MiniImageGreedyPolicy(MiniSamplingPolicy):
    """Keep the one-image greedy profile on an unmodified greedy target."""

    @staticmethod
    def validate_params(params):
        joint.validate_sampling(params, greedy=True)


class MiniDSparkConfig(Inkling2DSparkSpeculatorConfig):
    speculator_class = "vllm_cdna2.models.inkling2_mini.dspark_worker.MiniDSparkSpeculator"

    @classmethod
    def apply_options(cls, spec):
        super().apply_options(spec)
        import os

        from vllm_cdna2.models.inkling2_mini.mini_width import ENV, configure

        capture = get_eagle3_aux_layers_from_config(spec)
        direct = joint.direct(spec)
        if direct or (joint.ARM is None and ENV not in os.environ):
            joint.configure_draft(spec, AttentionBackendEnum.TRITON_ATTN)
        if direct or joint.ARM is not None:
            joint.validate_draft(spec, capture)
        elif ENV in os.environ:
            configure(spec, os.environ[ENV], capture)
        else:
            validate_spec(spec, capture)
        runtime_draft(spec.model)
        if direct:
            joint.configure_admission(spec)

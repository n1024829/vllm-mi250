"""Declared on the AMD model. Stock DSpark resolves this subclass after from_target."""

from vllm.models.inkling2.speculator_config import Inkling2DSparkSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import get_eagle3_aux_layers_from_config

from .dspark import runtime_draft, validate_spec


class MiniDSparkConfig(Inkling2DSparkSpeculatorConfig):
    speculator_class = "cdna2.dspark_worker.MiniDSparkSpeculator"

    @classmethod
    def apply_options(cls, spec):
        super().apply_options(spec)
        import os
        from .mini_width import ENV, configure
        capture = get_eagle3_aux_layers_from_config(spec)
        if ENV in os.environ:
            configure(spec, os.environ[ENV], capture)
        else:
            validate_spec(spec, capture)
        runtime_draft(spec.model)

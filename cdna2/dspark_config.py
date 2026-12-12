"""Declared on the AMD model. Stock DSpark resolves this subclass after from_target."""

from vllm.models.inkling2.speculator_config import Inkling2DSparkSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import get_eagle3_aux_layers_from_config

from .dspark import validate_spec, verify_draft


class MiniDSparkConfig(Inkling2DSparkSpeculatorConfig):
    speculator_class = "cdna2.dspark_worker.MiniDSparkSpeculator"

    @classmethod
    def apply_options(cls, spec):
        super().apply_options(spec)
        validate_spec(spec, get_eagle3_aux_layers_from_config(spec))
        verify_draft(spec.model)

"""Opt-in, experimental Nano model for the pinned vLLM release."""

import os
from functools import cache


@cache
def _install():
    from vllm_cdna2.runtime import check_version

    check_version()
    from transformers import AutoConfig
    from vllm import ModelRegistry
    from vllm.v1.worker.gpu.spec_decode.speculator_config import register_speculative_method

    from vllm_cdna2.models.mistral5_nano.integration import NanoConfig
    from vllm_cdna2.models.mistral5_nano.layout import DRAFT, TARGET

    AutoConfig.register("cdna2_nano", NanoConfig)
    for name in (TARGET, DRAFT):
        ModelRegistry.register_model(name, "vllm_cdna2.models.mistral5_nano.integration:" + name)
    register_speculative_method(
        "cdna2_nano_mtp", "vllm_cdna2.models.mistral5_nano.integration.NanoSpeculatorConfig"
    )


def register():
    if os.environ.get("VLLM_CDNA2_NANO") == "1":
        _install()

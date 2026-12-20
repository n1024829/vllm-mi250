"""Opt-in, separately distributed Nano model for the pinned vLLM release."""
import os
from functools import cache


@cache
def _install():
    from cdna2.runtime import check_version
    check_version()
    from vllm import ModelRegistry
    from vllm.v1.worker.gpu.spec_decode.speculator_config import register_speculative_method
    from transformers import AutoConfig
    from .integration import NanoConfig
    from .layout import TARGET, DRAFT
    AutoConfig.register("cdna2_nano", NanoConfig)
    for name in (TARGET, DRAFT):
        ModelRegistry.register_model(name, "cdna2_nano.integration:"+name)
    register_speculative_method("cdna2_nano_mtp", "cdna2_nano.integration.NanoSpeculatorConfig")


def register():
    if os.environ.get("CDNA2_NANO") == "1":
        _install()

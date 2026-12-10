"""Capability checks shared by CLI workers and the opt-in vLLM entry point."""
import os
from functools import cache
from types import SimpleNamespace

from .runtime import check_version

ARCHITECTURES = {
    "Inkling2LoopForConditionalGeneration": "cdna2.mini",
    "Inkling2ForConditionalGeneration": "cdna2_inkling.model",
}
METHOD = "cdna2_inkling2"


def capability(torch):
    if not getattr(torch.version, "hip", None) or not torch.cuda.is_available():
        return []
    devices = []
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        arch = getattr(props, "gcnArchName", "").split(":")[0]
        devices.append({"index": index, "arch": arch, "name": props.name,
                        "bytes": props.total_memory, "supported": arch == "gfx90a"})
    return devices


def register():
    # General plugins are auto-discovered even outside our campaign.
    if os.environ.get("CDNA2_INKLING") == "1":
        _register()


@cache
def _register():
    check_version()
    from vllm import ModelRegistry
    from vllm.platforms import current_platform
    if not current_platform.is_rocm():
        raise RuntimeError("CDNA2_INKLING requires ROCm")
    from vllm.platforms.rocm import on_gfx90a
    if not on_gfx90a():
        raise RuntimeError("CDNA2_INKLING requires gfx90a")
    from vllm.model_executor.layers.quantization import register_quantization_config
    from .quant import Inkling2QuantConfig

    register_quantization_config(METHOD)(Inkling2QuantConfig)
    for arch, module in ARCHITECTURES.items():
        ModelRegistry.register_model(arch, f"{module}:{arch}")


def probe():
    """Exercise vLLM's installed entry point and lazy resolution in a fresh process."""
    from vllm import ModelRegistry
    from vllm.plugins import load_general_plugins
    from vllm.model_executor.layers.quantization import get_quantization_config
    from vllm.platforms import current_platform
    from .quant import Inkling2QuantConfig

    load_general_plugins()
    if get_quantization_config(METHOD) is not Inkling2QuantConfig:
        raise RuntimeError("CDNA 2 quantisation plugin was not selected")
    current_platform.verify_quantization(METHOD)
    resolved = {}
    for arch, module in ARCHITECTURES.items():
        cls, _ = ModelRegistry.resolve_model_cls(arch, SimpleNamespace(model_impl="vllm"))
        if cls.__module__ != module or cls.__name__ != arch:
            raise RuntimeError(f"Unexpected model class for {arch}: {cls}")
        resolved[arch] = cls.__module__
    return {"vllm": check_version(), "models": resolved, "quantization": METHOD}

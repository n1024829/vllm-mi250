"""Capability checks shared by CLI workers and the opt-in vLLM entry point."""

import os
from functools import cache as cached
from types import SimpleNamespace

from vllm_cdna2.runtime import check_version

TARGETS = {
    "Inkling2LoopForConditionalGeneration": "vllm_cdna2.models.inkling2_mini.mini",
    "Inkling2ForConditionalGeneration": "vllm_cdna2.models.inkling2.backend.model",
}
ARCHITECTURES = {**TARGETS, "Inkling2DSparkModel": "vllm_cdna2.models.inkling2.backend.dspark"}
METHOD = "cdna2_inkling2"


def capability(torch):
    if not getattr(torch.version, "hip", None) or not torch.cuda.is_available():
        return []
    devices = []
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        arch = getattr(props, "gcnArchName", "").split(":")[0]
        devices.append(
            {
                "index": index,
                "arch": arch,
                "name": props.name,
                "bytes": props.total_memory,
                "supported": arch == "gfx90a",
            }
        )
    return devices


def register():
    # Auto-discovery must be inert unless explicitly enabled.
    if os.environ.get("VLLM_CDNA2_ENABLE") == "1":
        from vllm_cdna2.runtime import profile

        profile()
        _register()


@cached
def _register():
    check_version()
    if directory := os.getenv("VLLM_CDNA2_EVIDENCE_DIR"):
        from vllm_cdna2.models.inkling2_mini.dspark_observe import observe_scheduler

        observe_scheduler(directory)
    if os.getenv("VLLM_CDNA2_TRAFFIC") == "1":
        from vllm_cdna2.models.inkling2_mini.traffic import instrument

        instrument()
    from vllm import ModelRegistry
    from vllm.platforms import current_platform

    if not current_platform.is_rocm():
        raise RuntimeError("VLLM_CDNA2_ENABLE requires ROCm")
    from vllm.platforms.rocm import on_gfx90a

    if not on_gfx90a():
        raise RuntimeError("VLLM_CDNA2_ENABLE requires gfx90a")
    from vllm.model_executor.layers.quantization import register_quantization_config
    from vllm.v1.worker.gpu.spec_decode.speculator_config import register_speculative_method

    from vllm_cdna2.models.inkling2.quant import Inkling2QuantConfig
    from vllm_cdna2.models.inkling2_mini.dflash import METHOD as DFLASH_METHOD

    register_speculative_method(
        DFLASH_METHOD, "vllm_cdna2.models.inkling2_mini.dflash_config.MiniDFlashConfig"
    )
    register_quantization_config(METHOD)(Inkling2QuantConfig)
    from vllm_cdna2 import mooncake
    from vllm_cdna2.models.mistral5_nano import register as register_nano

    mooncake.register_connector()
    mooncake.register_pd_connectors()
    register_nano()
    for arch, module in ARCHITECTURES.items():
        ModelRegistry.register_model(arch, f"{module}:{arch}")


def parse_profiles():
    """Use the installed Python frontend, without binding a socket or loading weights."""
    from pathlib import Path

    from vllm.entrypoints.common.cli_args import make_arg_parser, validate_parsed_serve_args
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    from vllm_cdna2.serve import serve_command
    from vllm_cdna2.speculation import spec_args

    checked = []
    draft = str(Path("/draft").resolve())
    profiles = [
        ("eager", False, "none"),
        ("eager", True, "none"),
        ("graph", False, "none"),
        ("decode-graph", False, "none"),
    ]
    profiles += [(mode, False, name) for name in ("dspark", "dflash2") for mode in ("eager", "decode-graph")]
    for mode, cache, name in profiles:
        trial = {"runtime": "plugin", "mode": mode, "prefix_cache": cache, "method": name}
        if name == "dflash2":
            trial["draft"] = draft
        elif name == "dspark":
            trial["mtp"] = str(Path("/mtp").resolve())
        args = serve_command(trial)
        try:
            parsed = make_arg_parser(FlexibleArgumentParser()).parse_args(args[2:])
            validate_parsed_serve_args(parsed)
        except SystemExit as exc:
            raise RuntimeError(f"vLLM rejected {mode} serving arguments") from exc
        if (
            parsed.model_tag != "/model"
            or parsed.tensor_parallel_size != 1
            or parsed.speculative_config != spec_args(trial)
            or parsed.enable_prefix_caching != cache
            or bool(parsed.enforce_eager) != (mode == "eager")
        ):
            raise RuntimeError(f"Unexpected parsed {mode} serving configuration")
        checked.append({"mode": mode, "prefix_cache": cache, "method": name, "dflash2": name == "dflash2"})
    return checked


def probe():
    """Exercise vLLM's installed entry point and lazy resolution in a fresh process."""
    from vllm import ModelRegistry
    from vllm.model_executor.layers.quantization import get_quantization_config
    from vllm.platforms import current_platform
    from vllm.plugins import load_general_plugins

    from vllm_cdna2.models.inkling2.quant import Inkling2QuantConfig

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
    return {
        "vllm": check_version(),
        "models": resolved,
        "quantization": METHOD,
        "parsed_profiles": parse_profiles(),
    }


if __name__ == "__main__":
    import json

    print(json.dumps(probe(), indent=2))

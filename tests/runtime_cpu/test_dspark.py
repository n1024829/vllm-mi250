"""Real vLLM CPU checks in the pinned no-device image."""

from types import SimpleNamespace as NS

from vllm.config import SpeculativeConfig
from vllm.config.load import LoadConfig
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.models.inkling2.configs import Inkling2LoopMMConfig
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import get_eagle3_aux_layers_from_config
from vllm.v1.worker.gpu.spec_decode.speculator_config import get_speculator_config_class

from vllm_cdna2.catalog import MINI, models
from vllm_cdna2.io import save
from vllm_cdna2.models.inkling2.quant import Inkling2QuantConfig
from vllm_cdna2.models.inkling2_mini.dspark_config import MiniDSparkConfig


def test_configuration_and_resolution():
    target = Inkling2LoopMMConfig(**models()[MINI]["config"])
    hf = SpeculativeConfig.hf_config_override(target)
    assert hf.architectures == ["Inkling2DSparkModel"]
    assert not getattr(hf, "quantization_config", None)
    assert Inkling2QuantConfig.override_quantization_method({}, None, hf) is None
    assert Inkling2QuantConfig.override_quantization_method({}, None, target) == "cdna2_inkling2"
    spec = NS(
        custom_method=None,
        method="dspark",
        num_speculative_tokens=7,
        draft_model_config=NS(
            hf_config=hf,
            speculator_config_class="vllm_cdna2.models.inkling2_mini.dspark_config.MiniDSparkConfig",
        ),
    )
    cls = get_speculator_config_class(spec)
    assert cls is MiniDSparkConfig and cls(spec).num_query_tokens == 8
    assert get_eagle3_aux_layers_from_config(spec) == (5, 23, 41, 48)


def test_target_index_and_draft_override(tmp_path):
    loader = DefaultModelLoader(LoadConfig(load_format="safetensors"))
    for name in ("mtp.safetensors", "model.safetensors"):
        (tmp_path / name).touch()
    save(tmp_path / "model.safetensors.index.json", dict(weight_map={"x": "model.safetensors"}))
    for patterns, expected in [(None, "model.safetensors"), (["mtp.safetensors"], "mtp.safetensors")]:
        _, paths, safe, _ = loader._prepare_weights(str(tmp_path), None, None, False, patterns)
        assert safe and paths == [str(tmp_path / expected)]

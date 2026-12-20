"""vLLM quantisation extension. Imported only when the plugin is explicitly enabled."""

from pathlib import Path

from vllm.model_executor.layers.quantization import QuantizationConfig

from vllm_cdna2.io import read
from vllm_cdna2.models.inkling2.precision import expert_formats
from vllm_cdna2.plugin import METHOD, TARGETS


class Inkling2QuantConfig(QuantizationConfig):
    """Use the public custom-method hook so ROCm recognises our method name."""

    @classmethod
    def get_name(cls):
        return METHOD

    @classmethod
    def get_min_capability(cls):
        return 90

    @staticmethod
    def get_config_filenames():
        return ["hf_quant_config.json"]

    @staticmethod
    def get_supported_act_dtypes():
        import torch

        return [torch.bfloat16]

    def get_quant_method(self, layer, prefix):
        # Cdna2MoE alone owns packed weights. Dense layers use stock methods.
        return None

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant, hf_config=None):
        if not set(getattr(hf_config, "architectures", None) or ()).intersection(TARGETS):
            return None
        if user_quant not in (None, METHOD):
            raise ValueError(f"Expected {METHOD}, got {user_quant}")
        return METHOD

    @classmethod
    def from_config(cls, config):
        # The embedded ModelOpt tag does not identify mixed expert layers.
        # vLLM supplies the local checkpoint directory in maybe_update_config.
        return cls()

    def maybe_update_config(self, model_name, hf_config=None, revision=None):
        text = hf_config.text_config
        sidecar = read(Path(model_name) / "hf_quant_config.json")
        self.formats = expert_formats(sidecar, text.num_hidden_layers)

    def expert_format(self, layer_id):
        return self.formats[layer_id]

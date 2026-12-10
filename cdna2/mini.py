"""Worker-side evidence for the looped, text-only gfx90a model."""
import os
from pathlib import Path

from cdna2_inkling.loop import Inkling2LoopForConditionalGeneration as LoopModel
from cdna2_inkling.moe import Cdna2MoE
from vllm.distributed import get_tensor_model_parallel_rank

from .io import save
from .quant import Inkling2QuantConfig
from .runtime import check_version


class Inkling2LoopForConditionalGeneration(LoopModel):
    def __init__(self, *, vllm_config, prefix=""):
        quant = vllm_config.quant_config
        if not isinstance(quant, Inkling2QuantConfig):
            raise ValueError("CDNA 2 Mini requires the plugin quantisation method")
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if not all(isinstance(layer.mlp, Cdna2MoE) for layer in self.model.layers):
            raise RuntimeError("Unexpected expert implementation for CDNA 2 Mini")
        directory = os.environ.get("CDNA2_EVIDENCE_DIR")
        if directory:
            rank = get_tensor_model_parallel_rank()
            save(Path(directory) / f"worker-{rank}.json",
                 {"vllm": check_version(), "rank": rank, "model": type(self).__module__,
                  "experts": Cdna2MoE.__module__, "formats": quant.formats,
                  "loop_passes": self.text_config.num_loop_passes})

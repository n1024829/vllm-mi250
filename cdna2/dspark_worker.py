"""Stock Inkling scheduling, KV management, Markov sampling and verification."""

import os
from pathlib import Path

from vllm.models.inkling2.speculator import Inkling2DSparkSpeculator

from .draft_evidence import DraftExecution
from .dspark import bindings, verify_draft
from .dspark_observe import observe_worker
from .io import save


class MiniDSparkSpeculator(DraftExecution, Inkling2DSparkSpeculator):
    def load_draft_model(self, target_model, target_attn_layer_names):
        verify_draft(self.draft_model_config.model)
        draft = super().load_draft_model(target_model, target_attn_layer_names)
        record = bindings(target_model.get_language_model(), draft, self)
        directory = os.environ.get("CDNA2_EVIDENCE_DIR")
        if directory:
            save(Path(directory) / "draft.json", record)
            observe_worker(self, directory)
        return draft

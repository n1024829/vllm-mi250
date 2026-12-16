"""Stock Inkling scheduling, KV management, Markov sampling and verification."""

import os
from pathlib import Path

from vllm.models.inkling2.speculator import Inkling2DSparkSpeculator

from .draft_evidence import DraftExecution
from .dspark import bindings, runtime_draft
from .dspark_observe import observe_worker
from .io import save


class MiniDSparkSpeculator(DraftExecution, Inkling2DSparkSpeculator):
    def load_draft_model(self, target_model, target_attn_layer_names):
        lock = runtime_draft(self.draft_model_config.model)
        draft = super().load_draft_model(target_model, target_attn_layer_names)
        record = bindings(target_model.get_language_model(), draft, self)
        if "verified_width" in record:
            self._observed_target_width = record["verified_width"] + 1
        directory = os.environ.get("CDNA2_EVIDENCE_DIR")
        if directory:
            save(Path(directory) / "draft.json", record)
            if "CDNA2_DSPARK_VARIANT" in os.environ:
                save(Path(directory) / "draft-checkpoint.json", lock)
            self._verifier_launches = getattr(target_model.get_language_model(), "_verifier_launches", None)
            if (Path(directory) / "capture-routes.json").is_file():
                from .verifier_routes import RouteRecorder
                self._route_recorder = RouteRecorder(target_model.get_language_model().model.layers,
                                                     Path(directory))
            observe_worker(self, directory)
        return draft

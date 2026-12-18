"""Stock Inkling scheduling, KV management, Markov sampling and verification."""

import os
from pathlib import Path

from vllm.models.inkling2.speculator import Inkling2DSparkSpeculator

from .draft_evidence import DraftExecution
from .dspark import bindings, runtime_draft, snapshot_loaders
from .dspark_observe import observe_worker
from .io import save
from . import mini_kv_dspark as joint


class MiniDSparkSpeculator(DraftExecution, Inkling2DSparkSpeculator):
    def load_model(self, target_model):
        super().load_model(target_model)
        if joint.ARM is not None:
            # vLLM creates the logits buffer after load_draft_model returns.
            self._joint_sampler = joint.sampler_record(self)
            self._joint_layers = target_model.get_language_model().model.layers

    def propose(self, *args, **kwargs):
        result = super().propose(*args, **kwargs)
        if (joint.ARM is not None and not kwargs.get("dummy_run") and not kwargs.get("is_profile")
                and hasattr(self, "_joint_layers")):
            joint.record_caches(self, self._joint_layers)
            del self._joint_layers
        return result

    def load_draft_model(self, target_model, target_attn_layer_names):
        lock = runtime_draft(self.draft_model_config.model)
        draft = super().load_draft_model(target_model, target_attn_layer_names)
        record = bindings(target_model.get_language_model(), draft, self)
        if "verified_width" in record:
            self._observed_target_width = record["verified_width"] + 1
        directory = os.environ.get("CDNA2_EVIDENCE_DIR")
        if directory:
            if os.environ.get("CDNA2_MINI_SNAPSHOT") == "1":
                loaders = snapshot_loaders(target_model.get_language_model(), draft,
                                           self.speculative_config, self.draft_model_config.model)
                save(Path(directory) / "snapshot.json", dict(loaders=loaders, lock=lock))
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

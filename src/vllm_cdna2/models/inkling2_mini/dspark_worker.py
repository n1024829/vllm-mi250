"""Stock Inkling scheduling, KV management, Markov sampling and verification."""

import os
from pathlib import Path

from vllm.logger import init_logger
from vllm.models.inkling2.speculator import Inkling2DSparkSpeculator

from vllm_cdna2.io import save
from vllm_cdna2.models.inkling2.dspark import bindings, check_loaders, runtime_draft, snapshot_loaders
from vllm_cdna2.models.inkling2_mini import mini_kv_dspark as joint
from vllm_cdna2.models.inkling2_mini.draft_evidence import DraftExecution, worker_evidence
from vllm_cdna2.models.inkling2_mini.dspark_observe import observe_worker

logger = init_logger(__name__)


class MiniDSparkSpeculator(DraftExecution, Inkling2DSparkSpeculator):
    def load_model(self, target_model):
        super().load_model(target_model)
        self._direct = joint.direct(self.speculative_config)
        if self._direct or joint.ARM is not None:
            # vLLM creates the logits buffer after load_draft_model returns.
            self._joint_sampler = joint.sampler_record(self)
            self._joint_layers = target_model.get_language_model().model.layers
            self._joint_tp = joint._tp(self.speculative_config)
            if self._direct:
                logger.info(
                    "Mini DSpark loaded with %s drafting, standard rejection, "
                    "seven proposals, BF16 KV, logits shape %s, packed verifier %s",
                    self._joint_sampler["sampler"],
                    self._joint_sampler["logits_shape"],
                    joint.ARM == "bf16",
                )

    def _direct_cache_receipt(self, counts):
        directory = os.environ.get("VLLM_CDNA2_EVIDENCE_DIR")
        if not directory:
            return
        root = Path(directory)
        if getattr(self, "_evidence_root", None) == root:
            output, rank, tp = self._evidence_directory, self._evidence_rank, self._evidence_tp
        else:
            output, rank, tp = worker_evidence(self, root)
        record = dict(self._joint_sampler, bound=counts, layout=joint.layout("bf16", tp))
        if tp > 1:
            record.update(rank=rank, tp=tp, status="verified")
        save(output / "joint.json", record)

    def propose(self, *args, **kwargs):
        first = (
            hasattr(self, "_joint_layers") and not kwargs.get("dummy_run") and not kwargs.get("is_profile")
        )
        counts = None
        if first and self._direct:
            # Caches are bound after load_model. Validate before using them for a request.
            counts = joint.check_caches(self._joint_layers, self.model, "bf16", self._joint_tp)
        result = super().propose(*args, **kwargs)
        if first:
            if self._direct:
                self._direct_cache_receipt(counts)
                logger.info(
                    "Mini DSpark verified BF16 cache bindings, first live proposal used %s", self._execution
                )
            else:
                joint.record_caches(self, self._joint_layers, self._joint_tp)
            del self._joint_layers
        return result

    def load_draft_model(self, target_model, target_attn_layer_names):
        lock = runtime_draft(self.draft_model_config.model)
        draft = super().load_draft_model(target_model, target_attn_layer_names)
        if joint.direct(self.speculative_config):
            check_loaders(target_model.get_language_model(), draft)
        record = bindings(target_model.get_language_model(), draft, self)
        if "verified_width" in record:
            self._observed_target_width = record["verified_width"] + 1
        directory = os.environ.get("VLLM_CDNA2_EVIDENCE_DIR")
        if directory:
            root = Path(directory)
            output, rank, tp = worker_evidence(self, root)
            self._evidence_root = root
            self._evidence_directory = output
            self._evidence_rank = rank
            self._evidence_tp = tp
            if os.environ.get("VLLM_CDNA2_MINI_SNAPSHOT") == "1":
                loaders = snapshot_loaders(
                    target_model.get_language_model(),
                    draft,
                    self.speculative_config,
                    self.draft_model_config.model,
                )
                save(output / "snapshot.json", dict(loaders=loaders, lock=lock))
            save(output / "draft.json", record)
            if "VLLM_CDNA2_DSPARK_VARIANT" in os.environ:
                save(output / "draft-checkpoint.json", lock)
            self._verifier_launches = getattr(target_model.get_language_model(), "_verifier_launches", None)
            if (root / "capture-routes.json").is_file():
                from vllm_cdna2.models.inkling2_mini.verifier_routes import RouteRecorder

                self._route_recorder = RouteRecorder(
                    target_model.get_language_model().model.layers, root, output=output
                )
            observe_worker(self, root, output=output)
        return draft

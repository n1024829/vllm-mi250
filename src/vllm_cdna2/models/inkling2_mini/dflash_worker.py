"""Opt-in DFlash2 adapter for the pinned Mini checkpoint on gfx90a."""

import os
from pathlib import Path

from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator

from vllm_cdna2.io import save
from vllm_cdna2.models.inkling2_mini.dflash import CAP, VOCAB, bind_draft, cap_edges
from vllm_cdna2.models.inkling2_mini.draft_evidence import DraftExecution


class MiniDFlashSpeculator(DraftExecution, DFlash2Speculator):
    def load_draft_model(self, target_model, target_attn_layer_names):
        draft = super().load_draft_model(target_model, target_attn_layer_names)
        bind_draft(target_model, draft)
        directory = os.environ.get("VLLM_CDNA2_EVIDENCE_DIR")
        if directory:
            save(
                Path(directory) / "draft.json",
                {
                    "speculator": type(self).__name__,
                    "model": type(draft).__name__,
                    "capture": list(target_model.model.aux_hidden_state_layers),
                    "vocab": VOCAB,
                    "post_softcap": CAP,
                    "embedding_norm": type(draft.model.embed_tokens[1]).__name__,
                    "steps": self.num_speculative_steps,
                },
            )
        return draft

    def _score_candidates(self, candidate_ids, unary_logits, hidden_states):
        return cap_edges(super()._score_candidates(candidate_ids, unary_logits, hidden_states))

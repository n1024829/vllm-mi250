"""Record successful stock draft calls, separately from target FULL metrics."""

import os
from pathlib import Path

from .io import save


class DraftExecution:
    _observed = None

    def _prepare_graph_replay(self, *args, **kwargs):
        result = super()._prepare_graph_replay(*args, **kwargs)
        self._execution = "decode-graph"
        return result

    def _generate_draft(self, *args, **kwargs):
        result = super()._generate_draft(*args, **kwargs)
        self._execution = "eager"
        return result

    def propose(self, *args, **kwargs):
        # During FULL replay the Python _generate_draft callback only ran at
        # capture. _prepare_graph_replay precedes run_fullgraph in stock 0.35.
        self._execution = None
        result = super().propose(*args, **kwargs)
        directory = os.environ.get("CDNA2_EVIDENCE_DIR")
        if (
            self._execution
            and directory
            and not kwargs.get("dummy_run", False)
            and not kwargs.get("is_profile", False)
        ):
            batch = args[0] if args else kwargs["input_batch"]
            # Prefill can run eagerly. Only record serial verification blocks.
            if batch.num_reqs == 1 and batch.num_tokens == self.num_query_per_req:
                if self._observed is None:
                    self._observed = set()
                if self._execution not in self._observed:
                    self._observed.add(self._execution)
                    save(
                        Path(directory) / "draft-execution.json",
                        dict(
                            speculator=type(self).__name__,
                            modes=sorted(self._observed),
                            width=self.num_query_per_req,
                        ),
                    )
        return result

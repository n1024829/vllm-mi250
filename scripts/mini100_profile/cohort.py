"""Isolated TP1 profile scheduler for the four-request Mini diagnostic."""
import os
from pathlib import Path

from cdna2.io import digest, read
from vllm.v1.core.sched.async_scheduler import AsyncScheduler


class ProfileScheduler(AsyncScheduler):
    """Admit one complete fixed cohort together, in input order.

    Never block the engine input queue. The existing HTTP and stage deadlines
    bound an incomplete cohort. No request is scheduled on a partial arrival.
    """
    def add_request(self, request):
        root = Path(os.environ["CDNA2_EVIDENCE_DIR"])
        path = root/"profile-cohort.json"
        if not path.exists():
            return super().add_request(request)
        if not hasattr(self, "_cohort"):
            self._cohort = read(path)
            self._arrivals = {}
        expected = self._cohort["prompts"]
        key = digest(list(request.prompt_token_ids))
        if (len(expected) != 4 or len(set(expected)) != 4
                or read(root/"draft-phase.json") != self._cohort["marker"]
                or key not in expected or key in self._arrivals
                or request.max_tokens != 64 or request.num_prompt_tokens != 64
                or request.resumable or self.requests):
            raise ValueError("Unexpected C4 profile request")
        self._arrivals[key] = request
        if len(self._arrivals) == 4:
            for prompt in expected:
                super().add_request(self._arrivals[prompt])
            # A second cohort on this server would contaminate the profile.
            self._arrivals = dict.fromkeys(expected)

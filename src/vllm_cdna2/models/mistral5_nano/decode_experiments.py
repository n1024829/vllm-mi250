"""Bounded graph-body guard for the opt-in Nano router experiment.

Only created when the router experiment flag is enabled. The public #56
FusionDispatch schema is kept separate so existing receipts and review gates
are unchanged.
"""

from collections import Counter

EXPECTED = {"router": 28}


class ExperimentDispatch:
    """Exact-count dispatch for the fused router inside one graph body."""

    KERNELS = ("router",)

    def __init__(self, *, router=False):
        if not router:
            raise ValueError("Nano router experiment requires its feature enabled")
        self._router = True
        self._active = False
        self._failed = False
        self._calls = Counter()
        self._warmups = self._captures = self._replays = 0

    def expected(self):
        return {name: EXPECTED[name] for name in self.KERNELS}

    @property
    def enabled(self):
        return {"router": self._router}

    @property
    def router(self):
        return self._router

    @property
    def active(self):
        return self._active

    @property
    def failed(self):
        return self._failed

    @property
    def calls(self):
        return {name: self._calls.get(name, 0) for name in self.KERNELS}

    @property
    def warmups(self):
        return self._warmups

    @property
    def captures(self):
        return self._captures

    @property
    def replays(self):
        return self._replays

    def note(self, kernel):
        if not self._active:
            raise RuntimeError("Experiment kernel called outside its graph body")
        if kernel not in self.KERNELS:
            raise ValueError(f"Unknown Nano experiment kernel: {kernel}")
        if not self._router:
            raise ValueError(f"Unexpected Nano experiment kernel: {kernel}")
        self._calls[kernel] += 1

    def note_replays(self, count):
        if self._failed:
            raise RuntimeError("Nano experiment dispatch failed, restart the engine")
        if type(count) is not int or count < 0:
            raise ValueError("Invalid Nano experiment replay count")
        self._replays += count

    def forward(self, fn, *, capture):
        if self._failed:
            raise RuntimeError("Nano experiment dispatch failed, restart the engine")
        if self._active:
            raise ValueError("Nested Nano experiment dispatch")
        self._active = True
        self._calls.clear()
        try:
            result = fn()
            actual = {name: self._calls.get(name, 0) for name in self.KERNELS}
            expected = self.expected()
            if actual != expected or any(name not in self.KERNELS for name in self._calls):
                raise ValueError(f"Incomplete Nano experiment dispatch: {actual} != {expected}")
            if capture:
                self._captures += 1
            else:
                self._warmups += 1
            return result
        except BaseException:
            self._failed = True
            raise
        finally:
            self._active = False

    def bind(self, forward):
        import torch

        def selected(buf):
            return self.forward(
                lambda: forward(buf),
                capture=torch.cuda.is_current_stream_capturing(),
            )

        return selected

    def receipt(self):
        return dict(
            router=self._router,
            expected=self.expected(),
            warmups=self._warmups,
            captures=self._captures,
            replays=self._replays,
            calls=self.calls,
            active=self._active,
            failed=self._failed,
        )

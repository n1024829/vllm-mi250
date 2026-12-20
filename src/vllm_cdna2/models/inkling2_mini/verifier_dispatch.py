"""Dispatch only inside the target's full TP1 DSpark decode graph."""

from contextlib import contextmanager
from contextvars import ContextVar

from vllm_cdna2.io import digest, read, save

_active = ContextVar("mini_verifier", default=0)


def eligible(ctx, tokens, widths=(8, 16)):
    if (
        tokens not in widths
        or getattr(getattr(ctx, "cudagraph_runtime_mode", None), "name", None) != "FULL"
        or getattr(ctx, "ubatch_slices", None) is not None
        or getattr(ctx, "dp_metadata", None) is not None
    ):
        return False
    metadata = getattr(ctx, "attn_metadata", None)
    if not isinstance(metadata, dict):
        return False
    found = False
    for md in metadata.values():
        # Explicit prefill metadata takes precedence over matching tensor shapes.
        # Never inspect device scalars during graph capture.
        if getattr(md, "is_prefill", False) is True:
            return False
        for field in ("num_prefills", "num_prefill_tokens"):
            value = getattr(md, field, None)
            if value is not None and (type(value) is not int or value != 0):
                return False
        if not hasattr(md, "max_query_len") and not hasattr(md, "query_start_loc"):
            continue
        if (
            getattr(md, "max_query_len", None) != 8
            or getattr(md, "num_actual_tokens", None) != tokens
            or getattr(getattr(md, "query_start_loc", None), "shape", None) != (tokens // 8 + 1,)
            or getattr(getattr(md, "seq_lens", None), "shape", None) != (tokens // 8,)
        ):
            return False
        found = True
    return found


class Dispatch:
    widths = (8, 16)

    def __init__(self, table):
        self.table = table
        self.directory = None
        self.serving = False
        self.seen = set()
        self.saved = set()

    def enable(self, directory):
        if read(directory / "verifier-enable.json") != {"table": digest(self.table)}:
            raise ValueError("Mismatched verifier launch plan")
        self.directory = directory

    def enable_serving(self, table, widths):
        if self.table != table or self.widths != widths or self.directory is not None:
            raise ValueError("Unexpected packed Mini DSpark launch plan")
        self.serving = True

    @contextmanager
    def target(self, tokens):
        from vllm.forward_context import get_forward_context, is_forward_context_available

        enabled = (
            (self.serving or self.directory is not None)
            and tokens in self.widths
            and is_forward_context_available()
            and eligible(get_forward_context(), tokens, self.widths)
        )
        reset = _active.set(tokens if enabled else 0)
        try:
            yield
        finally:
            _active.reset(reset)

    def linear(self, tokens, streams, n, k, default):
        if tokens == _active.get():
            key = f"{tokens}/{streams}/{n}/{k}"
            if key in self.table["linear"]:
                self.seen.add("linear/" + key)
                return tuple(self.table["linear"][key])
        return default

    def expert(self, tokens, nv):
        if tokens == _active.get():
            key = f"{tokens}/" + ("nvfp4" if nv else "mxfp8")
            if key in self.table["expert"]:
                self.seen.add("expert/" + key)
                return self.table["expert"][key]
        return "control"

    def flush(self):
        # Called from the proposal observer, outside capture and replay.
        if self.directory is not None and self.seen != self.saved:
            save(
                self.directory / "verifier-dispatch.json",
                dict(table=digest(self.table), keys=sorted(self.seen)),
            )
            self.saved = self.seen.copy()


def align(ids):
    import torch

    from vllm_cdna2.models.inkling2_mini.verifier_ops import _verify_plan

    r = ids.numel()
    if r not in (64, 128) or ids.shape[1] != 8 or not ids.is_contiguous():
        raise ValueError("Unsupported Mini routing shape")
    plan = tuple(ids.new_empty(size, dtype=torch.int32) for size in (16 * r, r, 1))
    _verify_plan[(r,)](ids.int(), *plan, R=r, num_warps=1, num_stages=1, enable_fp_fusion=False)
    return plan

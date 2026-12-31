"""One cleared short request in an isolated Nano worker. Never install on a server."""

from contextlib import contextmanager
from unittest.mock import patch


def _launch(logits, bias):
    from vllm_cdna2.models.mistral5_nano.ordered_router_fused import launch

    return launch(logits, bias)


@contextmanager
def prompt(target, engine, rows):
    """Reuse the graph router on each ordinary split row without changing the graph."""
    from vllm_cdna2.models.mistral5_nano import model, ordered_router
    from vllm_cdna2.models.mistral5_nano.layout import layers

    bank = target.model
    graph = target.decode_graph
    config = engine.vllm_config
    experiment = getattr(getattr(bank, "ordered", None), "experiments", None)
    if (
        type(rows) is not int
        or rows not in (6, 7)
        or target.tp != 1
        or target.context_limit != 4096
        or not target.prefill
        or graph is None
        or graph.four
        or graph.failed
        or bank.tp != 1
        or not bank.serial_projections
        or getattr(bank, "batch_mtp_gdp", False)
        or getattr(experiment, "router", None) is not True
        or getattr(experiment, "active", None) is not False
        or config.num_speculative_tokens
        or config.cache_config.enable_prefix_caching
        or config.scheduler_config.max_num_seqs != 2
        or config.scheduler_config.max_num_batched_tokens != 512
        or engine.has_unfinished_requests()
    ):
        raise ValueError("Expected one cleared short Nano request on the ordered 4K router graph")

    prefixes = [f"layers.{i}." for i, _, moe in layers() if moe]
    original = model.routed
    completed = 0

    def routed(w, prefix, x, reduce):
        nonlocal completed
        # The model recursively calls routed on each single row. Leave that
        # split, logit projection, expert execution and graph path intact.
        if w is not bank or len(x) == 1 or experiment.active:
            return original(w, prefix, x, reduce)
        if x.shape != (rows, 3072) or completed >= len(prefixes) or prefix != prefixes[completed]:
            raise ValueError("Unexpected cold Nano routing order or shape")
        count = 0

        def select(logits, bias, *, vector_exp):
            nonlocal count
            if vector_exp is not True or count >= rows:
                raise ValueError("Unexpected ordered router call")
            result = _launch(logits, bias)
            count += 1
            return result

        with patch.object(ordered_router, "ordered_route", select):
            result = original(w, prefix, x, reduce)
        if count != rows:
            raise RuntimeError("Incomplete cold Nano router dispatch")
        completed += 1
        return result

    with patch.object(model, "routed", routed):
        yield
    if completed != len(prefixes) or graph is not target.decode_graph or graph.failed:
        raise RuntimeError("Incomplete Nano prompt or changed graph")

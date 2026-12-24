"""Resolve the active reader at call time, including for previously imported functions."""

from vllm_cdna2.runtime import profile

__all__ = ["attention"]


def _reader():
    if profile().tuned:
        from . import parity

        return parity
    from . import untuned

    return untuned


def __getattr__(name):
    if name == "attention":
        # Probes need the actual module to instrument its private launch functions.
        return _reader()
    raise AttributeError(name)


def rel_attention(*args, **kwargs):
    return _reader().rel_attention(*args, **kwargs)


def rel_decode_attention(*args, **kwargs):
    return _reader().rel_decode_attention(*args, **kwargs)


def plan_decode_attention(*args, **kwargs):
    return _reader().plan_decode_attention(*args, **kwargs)


def plan_target_decode_attention(*args, **kwargs):
    return _reader().plan_target_decode_attention(*args, **kwargs)


def gated_rel_attention(*args, **kwargs):
    return _reader().gated_rel_attention(*args, **kwargs)


def gate_sink(*args, **kwargs):
    return _reader().gate_sink(*args, **kwargs)


def block_decode_attention(*args, **kwargs):
    return _reader().block_decode_attention(*args, **kwargs)


def compute_log_scaling_tau(*args, **kwargs):
    return _reader().compute_log_scaling_tau(*args, **kwargs)

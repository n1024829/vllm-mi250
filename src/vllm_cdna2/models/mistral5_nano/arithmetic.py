"""Opt-in, mutually exclusive Nano MXFP4 expert arithmetic selectors."""

import os

FLAGS = {
    "fp16": "VLLM_CDNA2_NANO_MXFP4_FP16",
    "int8": "VLLM_CDNA2_NANO_MXFP4_INT8",
}


def selected():
    """Return ``"fp16"``, ``"int8"`` or ``None``.

    Each flag accepts exactly ``"0"`` or ``"1"``. Absent flags are disabled.
    Both flags enabled is rejected; the original ordered path stays default.
    """
    active = []
    for mode, name in FLAGS.items():
        value = os.getenv(name, "0")
        if value not in ("0", "1"):
            raise ValueError(f"Expected {name}=0 or 1")
        if value == "1":
            active.append(mode)
    if len(active) > 1:
        names = " and ".join(FLAGS[mode] for mode in active)
        raise ValueError(f"{names} are exclusive")
    return active[0] if active else None


def wrap_projector(base, *, dispatch=None):
    """Return the selected expert projector or the original object unchanged."""
    mode = selected()
    if mode is None:
        return base
    if mode == "fp16":
        from vllm_cdna2.models.mistral5_nano.mxfp4_fp16 import projector

        return projector(base=base, dispatch=dispatch)
    raise ValueError(f"{FLAGS[mode]} is not implemented on this branch")

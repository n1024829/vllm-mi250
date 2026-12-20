"""Opt-in short-context Nano arithmetic for a private, single-process TP1 study.

Enter after loading the complete target and setting serial_projections. The
patches are process-wide while active. Do not use in a shared serving process.
"""

from contextlib import contextmanager


@contextmanager
def ordered_target(bank, *, cpu_router=False):
    """Apply the December MI210 study to one target bank. No draft support."""
    if bank.tp != 1 or bank.draft or not bank.serial_projections or bank.observer is not None:
        raise ValueError("Expected one untraced serial TP1 target")
    from vllm_cdna2.models.mistral5_nano.ordered_attention import attention
    from vllm_cdna2.models.mistral5_nano.ordered_experiment import Tables, experiment
    from vllm_cdna2.models.mistral5_nano.ordered_mx import ordered_mx
    from vllm_cdna2.models.mistral5_nano.ordered_router import router

    tables = Tables(bank.values)
    if len(tables.writer) != 72 or len(tables.decay) != 32:
        raise ValueError("Expected all Nano writer and decay tables")
    tables.divide_readout = True
    mode = "cpu_control" if cpu_router else "vector"
    with (
        experiment(bank, tables),
        ordered_mx(experts=True, panels=True, four=True),
        router(mode, panels=True),
        attention("sequential"),
    ):
        yield

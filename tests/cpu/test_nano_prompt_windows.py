from types import SimpleNamespace

import pytest

from scripts.nano_prompt_windows import cold_slot, prompt, widths


def vector(*values):
    return SimpleNamespace(tolist=lambda: list(values))


def metadata(**update):
    fields = dict(
        num_prefills=1,
        num_prefill_tokens=6,
        num_actual_tokens=6,
        num_decodes=0,
        num_spec_decodes=0,
        num_accepted_tokens=None,
        spec_state_indices_tensor=None,
        non_spec_token_indx=None,
        non_spec_state_indices_tensor=vector(1),
        non_spec_query_start_loc=vector(0, 6),
        has_initial_state=vector(False),
    )
    return SimpleNamespace(**(fields | update))


def test_balanced_windows():
    assert widths(6) == (3, 3) and widths(7) == (4, 3)
    for n in range(5, 17):
        plan = widths(n)
        assert len(plan) == (n + 3) // 4 and sum(plan) == n
        assert min(plan) >= 2 and max(plan) <= 4 and max(plan) - min(plan) <= 1
        meta = metadata(num_actual_tokens=n, num_prefill_tokens=n, non_spec_query_start_loc=vector(0, n))
        assert cold_slot(meta, n, 2) == 1
    assert all(not widths(n) for n in (False, 6.0, -1, 0, 1, 2, 3, 4, 17, 512))


@pytest.mark.parametrize(
    "change",
    [
        dict(num_prefills=2),
        dict(num_actual_tokens=5),
        dict(num_prefill_tokens=5),
        dict(num_decodes=1),
        dict(num_spec_decodes=1),
        dict(num_accepted_tokens=vector(1)),
        dict(spec_state_indices_tensor=vector(2)),
        dict(non_spec_token_indx=vector(1, 0, 2, 3, 4, 5)),
        dict(non_spec_query_start_loc=vector(0, 6, 6)),
        dict(non_spec_query_start_loc=vector(0, 5)),
        dict(non_spec_query_start_loc=None),
        dict(non_spec_state_indices_tensor=None),
        dict(non_spec_state_indices_tensor=vector(0)),
        dict(non_spec_state_indices_tensor=vector(-1)),
        dict(non_spec_state_indices_tensor=vector(2)),
        dict(non_spec_state_indices_tensor=vector(1, 1)),
        dict(has_initial_state=None),
        dict(has_initial_state=vector(True)),
        dict(has_initial_state=vector(False, False)),
    ],
)
def test_preserve_other_dispatch(change):
    assert cold_slot(metadata(**change), 6, 2) is None


def test_decode_and_mtp_never_enter():
    for bank, size in [
        (None, 1),
        (None, 4),
        (None, 17),
        (SimpleNamespace(tp=2), 6),
        (SimpleNamespace(tp=1, serial_projections=False), 6),
        (SimpleNamespace(tp=1, serial_projections=True, ordered=True, batch_mtp_gdp=True), 6),
    ]:
        args = bank, "layer.", range(size), None, metadata()
        assert prompt(*args, fallback=lambda *a: a) == args

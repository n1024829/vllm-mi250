"""Isolated target-only GDP prompt experiment. Install only in a single-request worker."""


def widths(n):
    """Minimize the number of ordered windows without leaving a one-row tail."""
    if type(n) is not int or not 5 <= n <= 16:
        return ()
    count = (n + 3) // 4
    size, extra = divmod(n, count)
    return (size + 1,) * extra + (size,) * (count - extra)


def cold_slot(meta, size, count):
    if (
        not widths(size)
        or meta is None
        or meta.num_prefills != 1
        or meta.num_prefill_tokens != size
        or meta.num_actual_tokens != size
        or meta.num_decodes
        or meta.num_spec_decodes
        or meta.num_accepted_tokens is not None
        or meta.spec_state_indices_tensor is not None
        or meta.non_spec_token_indx is not None
        or meta.non_spec_state_indices_tensor is None
        or meta.non_spec_query_start_loc is None
        or meta.has_initial_state is None
        or meta.non_spec_query_start_loc.tolist() != [0, size]
        or meta.has_initial_state.tolist() != [False]
    ):
        return None
    ids = meta.non_spec_state_indices_tensor.tolist()
    if len(ids) != 1 or type(ids[0]) is not int or not 0 < ids[0] < count:
        return None
    return ids[0]


def prompt(w, p, x, pool, meta, *, fallback, observe=None):
    """Batch independent projections only. Commit the last history and state of one slot."""
    if (
        not widths(len(x))
        or meta is None
        or w.tp != 1
        or not w.serial_projections
        or not getattr(w, "ordered", None)
        or getattr(w, "batch_mtp_gdp", False)
        or not x.is_cuda
    ):
        return fallback(w, p, x, pool, meta)

    import torch

    if torch.cuda.is_current_stream_capturing():
        return fallback(w, p, x, pool, meta)
    conv, memory = pool
    slot = cold_slot(meta, len(x), min(len(conv), len(memory)))
    if slot is None:
        return fallback(w, p, x, pool, meta)

    return _run(w, p, x, conv, memory, slot, observe)


def _run(w, p, x, conv, memory, slot, observe):
    import torch

    from vllm_cdna2.models.mistral5_nano.ordered_experiment import Tables

    history = conv[slot].zero_()[:3]
    state = memory[slot].zero_()
    outputs = []
    for rows in x.split(widths(len(x))):
        # verify=True selects the existing per-matrix batching and preserves
        # every snapshot. No speculative scheduler or draft model is involved.
        y, past, states = Tables.window(w.ordered, w, p + "attention.", rows, history, state, verify=True)
        if observe is not None:
            observe(w, p, rows, history, state, y, past, states)
        history, state = past[-3:], states[-1]
        outputs.append(y)
    conv[slot, :3].copy_(history)
    memory[slot].copy_(state)
    return torch.cat(outputs)

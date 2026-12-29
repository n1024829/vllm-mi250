"""One ordered window for the isolated cold-prompt experiment in #217.

Install run only behind the single-request admission checks from #213.
The caller supplies the one non-speculative, uninitialised slot.
"""

INPUTS = ("wq", "wk", "wv", "w_beta", "w_decay", "wo_gate")


def run(w, p, x, conv, memory, slot, observe):
    import torch

    if not (
        5 <= len(x) <= 16
        and x.shape == (len(x), 3072)
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and w.tp == 1
        and w.serial_projections
        and not getattr(w, "batch_mtp_gdp", False)
        and type(slot) is int
        and 0 < slot < min(len(conv), len(memory))
        and not torch.cuda.is_current_stream_capturing()
    ):
        raise ValueError("Expected one short cold TP1 prompt")

    from scripts import nano_short_gdp
    from vllm_cdna2.models.mistral5_nano import ordered_device, ordered_mv

    a = p + "attention."
    weights = [w[a + name + ".weight"] for name in INPUTS]
    parts = nano_short_gdp.project(x.contiguous(), weights)
    history, state = conv[slot].zero_()[:3], memory[slot].zero_()
    z, past, end, snapshots = _advance(
        w, a, parts, history, state, ordered_device.recurrent, record=observe is not None
    )
    y = ordered_mv.project(z, w[a + "wo.weight"])
    if observe is not None:
        observe(w, p, x, history, state, y, past, snapshots)
    conv[slot, :3].copy_(past[-3:])
    memory[slot].copy_(end)
    return y


def _advance(w, a, parts, history, state, recurrent, *, record):
    """Batch independent inputs and the readout. Preserve every FP32 recurrence step."""
    import torch

    from vllm_cdna2.models.mistral5_nano.ordered_experiment import _index

    tables = w.ordered
    raw, beta, decay, gate = parts
    kernel = torch.cat([w[a + key + "_conv1d.weight"] for key in "qkv"])
    mixed, past = tables._mix(history, raw, kernel)
    q, k, v = mixed.split((3072, 9216, 4608), -1)
    betas = tables.beta[_index(beta), tables.beta_column].view(-1, 24, 3)
    factors = tables.decay[a][_index(decay), tables.head]
    outputs, snapshots = [], []
    for i in range(len(raw)):
        result, state = recurrent(
            state,
            q[i].view(24, 128),
            k[i].view(24, 3, 128),
            v[i].view(24, 3, 64),
            betas[i],
            factors[i],
            divide=tables.divide_readout,
        )
        outputs.append(result)
        if record:
            snapshots.append(state)
    z = tables._readout(outputs, gate, w[a + "o_norm.weight"].view(24, 64))
    return z.view(len(raw), 1536), past, state, torch.stack(snapshots) if record else None

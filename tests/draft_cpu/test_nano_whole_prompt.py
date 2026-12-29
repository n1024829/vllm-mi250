"""Check the prompt recurrence and table indexing independently of device arithmetic."""

from types import SimpleNamespace

import pytest
import torch

from scripts.nano_whole_prompt import _advance, run


class Bank(dict):
    pass


@pytest.mark.parametrize("length", [5, 6, 7, 16])
def test_whole_window(length):
    a = "attention."
    w = Bank()
    for i, key in enumerate("qkv"):
        w[a + key + "_conv1d.weight"] = torch.tensor([i])
    w[a + "o_norm.weight"] = torch.ones(1536)
    # Strided views of the grouped BF16 projection. A different marker for
    # every token and section catches swapped keys and incorrect strides.
    joined = torch.empty(length, 18528, dtype=torch.bfloat16)
    parts = joined.split((16896, 72, 24, 1536), dim=1)
    rows = torch.arange(1, length + 1)
    for i, section in enumerate(joined.split((3072, 9216, 4608, 72, 24, 1536), dim=1)):
        section.copy_((rows + i * 16)[:, None])
    history = torch.zeros(3, 16896, dtype=joined.dtype)
    events = []

    class Lookup:
        def __getitem__(self, indices):
            values, columns = indices
            return values.to(torch.int16).view(torch.bfloat16).float() + columns

    def mix(past, x, kernel):
        assert past is history and kernel.tolist() == [0, 1, 2]
        events.append("mix")
        return x, torch.cat([past[1:], x])

    def step(state, q, k, v, beta, decay, *, divide):
        i = len(events)
        assert divide and state.item() == i * (i - 1) // 2
        for j, t in enumerate((q, k, v)):
            assert (t == i + 16 * j).all()
        assert torch.equal(beta.flatten(), torch.arange(72) + i + 48)
        assert torch.equal(decay, torch.arange(24) + i + 64)
        events.append(i)
        return q[:, :64].float(), state + i

    def readout(outputs, gate, weight):
        assert weight.shape == (24, 64) and len(outputs) == length
        assert torch.equal(gate[:, 0], rows + 80)
        events.append("readout")
        return torch.stack(outputs) + gate.view(length, 24, 64)

    w.ordered = SimpleNamespace(
        _mix=mix,
        _readout=readout,
        beta=Lookup(),
        beta_column=torch.arange(72),
        decay={a: Lookup()},
        head=torch.arange(24),
        divide_readout=True,
    )
    for record in (True, False):
        events.clear()
        out, past, last, snapshots = _advance(w, a, parts, history, torch.zeros(1), step, record=record)
        assert events == ["mix", *range(1, length + 1), "readout"]
        assert (out == (rows * 2 + 80)[:, None]).all()
        assert torch.equal(past[-3:], parts[0][-3:])
        assert last.item() == rows.sum()
        if record:
            assert torch.equal(snapshots.flatten(), rows.cumsum(0))
        else:
            assert snapshots is None


def test_reject_cpu_before_any_device_import():
    with pytest.raises(ValueError, match="short cold"):
        run(None, "", torch.empty(6, 3072, dtype=torch.bfloat16), None, None, 1, None)

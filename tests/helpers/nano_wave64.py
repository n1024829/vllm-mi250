"""Exercise both ordered kernels and the real GDP slot commits on CPU."""

from functools import wraps
from types import SimpleNamespace
from unittest.mock import patch

import torch
import triton.language as tl

from vllm_cdna2.models.mistral5_nano import model, ordered_device, ordered_fp32

torch.manual_seed(29)


def vectors(*shape):
    # Exactly 64 signed units per row. Normalization gives exact multiples of
    # 1/8 so the interpreter's split multiply/add agrees with fused dot products.
    x = torch.randint(0, 2, (*shape, 128)) * 2 - 1
    x[..., ::2] = 0
    return x[..., torch.randperm(128)].bfloat16()


def check_words(actual, expected):
    assert actual.dtype == expected.dtype
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


def window(w, a, x, conv, state):
    # Supply projected rows directly. Leave cache reset, selection and commit to GDP.
    check_words(state, reference[slot])
    before = state.clone()
    with patch.object(torch.Tensor, "is_cuda", True):
        y, final = ordered_device.recurrent(state, *args, divide=True, wave64=True)
    check_words(state, before)
    check_words(final, expected)
    return y[None], conv, final[None]


@wraps(tl.tensor.to)
def capture_cast(tensor, dtype, *args, **kwargs):
    # The pinned interpreter truncates BF16. Observe the FP32 input to its
    # actual store conversion as well, so we can independently check RNE.
    if dtype == tl.bfloat16:
        reads.append(torch.from_numpy(tensor.handle.data.copy()))
    return original_cast(tensor, dtype, *args, **kwargs)


bank = SimpleNamespace(ordered=SimpleNamespace(window=window))
memory = torch.randn(3, 24, 64, 128)
history = torch.randn(3, 3, 1)
reference = memory.clone()
original_cast = tl.tensor.to
for index, (slot, reset) in enumerate(((1, False), (1, False), (2, True), (1, True), (2, False))):
    meta = SimpleNamespace(
        spec_state_indices_tensor=None,
        non_spec_state_indices_tensor=torch.tensor([slot]),
        non_spec_query_start_loc=torch.tensor([0, 1]),
        non_spec_token_indx=None,
        has_initial_state=torch.tensor([not reset]),
    )
    if reset:
        reference[slot].zero_()
    q, k = vectors(24), vectors(24, 3)
    q[0].zero_()
    k[1, 1].zero_()
    v = torch.randn(24, 3, 64).bfloat16()
    beta, log_decay = torch.rand(24, 3), -torch.rand(24)
    args = q, k, v, beta, log_decay.exp()
    rounded, expected = ordered_fp32.recurrent(reference[slot], q, k, v, beta, log_decay)
    reads = []
    with patch.object(tl.tensor, "to", capture_cast):
        out = model.gdp(bank, "", torch.empty_like(rounded)[None], (history, memory), meta)[0]
    raw = torch.stack(reads)
    check_words(raw.bfloat16(), rounded)
    check_words(out.float(), (raw.view(torch.int32) & -65536).view(torch.float32))
    snapshots = [] if index == 0 else None
    with patch.object(torch.Tensor, "is_cuda", True):
        control, previous = ordered_device.recurrent(
            reference[slot], *args, divide=True, wave64=index == 0, snapshots=snapshots
        )
    if snapshots is not None:
        assert len(snapshots) == 4
    check_words(previous, expected)
    check_words(control, out)
    reference[slot].copy_(expected)
    check_words(memory, reference)

"""Numerical controls for the single-row GDP reduction diagnostic."""

import pytest
import torch

from scripts import nano_decode_gemv as study


@pytest.mark.parametrize("parallel", [False, True])
def test_decode_gemv_exact_integer_products_and_invalid_inputs(parallel):
    g = torch.Generator().manual_seed(111)
    x = torch.randint(-4, 5, (1, 3072), generator=g).bfloat16()
    w = torch.randint(-4, 5, (9, 3072), generator=g).bfloat16()
    y = study.reduce_cpu(x, w, parallel=parallel)
    assert y.dtype == torch.float32 and torch.equal(y, x.float() @ w.float().T)
    for a, b in ((x.repeat(2, 1), w), (x, w[:, :-1]), (x, w.float()), (x, w[:0]), (x.float(), w)):
        with pytest.raises(ValueError, match="one CPU BF16"):
            study.reduce_cpu(a, b, parallel=parallel)
    w[0, 0] = torch.inf
    with pytest.raises(ValueError, match="Non-finite"):
        study.reduce_cpu(x, w, parallel=parallel)


def test_decode_gemv_cancellation_distinguishes_the_trees():
    x = torch.ones(1, 3072, dtype=torch.bfloat16)
    w = torch.zeros(3, 3072, dtype=torch.bfloat16)
    # The eight-lane control loses the unit at column 8 before cancellation.
    w[0, [0, 8, 2]] = torch.tensor([2**25, 1, -(2**25)], dtype=x.dtype)
    # Different lane assignment reverses which tree loses the unit.
    w[1, [0, 1, 4]] = torch.tensor([2**25, 1, -(2**25)], dtype=x.dtype)
    w[2, 0], w[2, -1] = 1, 2**-8
    ordered = study.reduce_cpu(x, w, parallel=False)
    parallel = study.reduce_cpu(x, w, parallel=True)
    assert ordered.tolist() == [[0, 1, 1 + 2**-8]]
    assert parallel.tolist() == [[1, 0, 1 + 2**-8]]
    assert ordered.bfloat16()[0, 2] == parallel.bfloat16()[0, 2] == 1

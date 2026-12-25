"""Run the production tiled vocabulary kernel on CPU with independent checks."""

import torch
import triton

from vllm_cdna2.models.mistral5_nano import vocab_head
from vllm_cdna2.models.mistral5_nano import vocab_head_kernel as kernel


def launch(weight, hidden, *, rows, block_m):
    x = hidden.float().contiguous()
    vocab, width = weight.shape
    out = torch.full((rows, vocab), float("nan"), dtype=torch.float32)
    kernel._project[(triton.cdiv(vocab, kernel.BLOCK_N), 1)](
        weight,
        x,
        out,
        vocab,
        width,
        rows,
        BN=kernel.BLOCK_N,
        BK=kernel.BLOCK_K,
        BM=block_m,
        **kernel.OPTIONS,
    )
    return out


def run():
    assert kernel.BLOCK_K == 8 and kernel.BLOCK_M == 4
    for seed, (rows, vocab, width) in enumerate(
        [(1, 1, 1), (1, 7, 1), (2, 8, 8), (3, 17, 21), (4, 33, 17), (5, 9, 9), (7, 19, 23)], start=31
    ):
        torch.manual_seed(seed)
        weight = torch.randn(vocab, width).bfloat16()
        hidden = torch.randn(rows, width).bfloat16()
        saved_weight, saved_hidden = weight.clone(), hidden.clone()
        reference = vocab_head.tiled_reference(hidden, weight)
        first = vocab_head.tiled_reference(hidden, weight)
        assert torch.equal(reference.view(torch.int32), first.view(torch.int32))
        for start in range(0, rows, kernel.BLOCK_M):
            count = min(kernel.BLOCK_M, rows - start)
            block_m = 1 if count == 1 else 2 if count == 2 else kernel.BLOCK_M
            out = launch(weight, hidden[start : start + count], rows=count, block_m=block_m)
            assert torch.equal(out.view(torch.int32), reference[start : start + count].view(torch.int32))
        assert torch.equal(weight, saved_weight) and torch.equal(hidden, saved_hidden)

    # Exercise the row mask directly: rows two and three must not be written.
    torch.manual_seed(41)
    weight = torch.randn(13, 11).bfloat16()
    hidden = torch.randn(2, 11).bfloat16()
    reference = vocab_head.tiled_reference(hidden, weight)
    out = torch.full((4, 13), float("nan"), dtype=torch.float32)
    kernel._project[(2, 1)](
        weight,
        hidden.float().contiguous(),
        out,
        13,
        11,
        2,
        BN=8,
        BK=8,
        BM=4,
        **kernel.OPTIONS,
    )
    assert torch.equal(out[:2].view(torch.int32), reference.view(torch.int32))
    assert out[2:].isnan().all()


if __name__ == "__main__":
    run()
    print("ok")

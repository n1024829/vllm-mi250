"""Check both actual Triton kernels against their CPU reduction trees."""

import torch

from scripts.nano_decode_gemv import reduce_cpu
from vllm_cdna2.models.mistral5_nano.decode_gemv import parallel_mv
from vllm_cdna2.models.mistral5_nano.ordered_mv import ordered_mv

g = torch.Generator().manual_seed(111)
x = torch.randn((1, 3072), generator=g).bfloat16()
w = torch.randn((8, 3072), generator=g).bfloat16()
options = dict(num_warps=1, num_stages=1, enable_fp_fusion=False)
for parallel in (False, True):
    result = torch.full((1, len(w)), torch.nan)
    args = x.view(torch.uint16), w.view(torch.uint16), result
    if parallel:
        parallel_mv[(len(w),)](*args, **options)
    else:
        ordered_mv[(1, 1)](*args, len(w), 3072, **options)
    expected = reduce_cpu(x, w, parallel=parallel)
    assert torch.equal(result.view(torch.int32), expected.view(torch.int32))

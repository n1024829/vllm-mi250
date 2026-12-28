"""Poison replay for the independent, optional Mini suffix clear."""

import os
import subprocess
import sys


def test_complement_of_reader_writes():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import torch
from scripts.mini_reader_clear import clear

torch.set_num_threads(1)
for heads in (12,24):
    # Cross a 32-program step, then replay on shorter lanes and refill.
    parts=torch.empty((35,4,heads,128))
    for cu,seq in [([0,2,4],[2019,66]),([0,1,1],[64,0]),([0,0,0],[0,0]),([0,0,4],[0,130])]:
        parts.fill_(torch.nan)
        clear(parts,torch.tensor(cu,dtype=torch.int32),torch.tensor(seq,dtype=torch.int32))
        live=torch.zeros(parts.shape[:2],dtype=torch.bool)
        for start,end,size in zip(cu[:-1],cu[1:],seq,strict=True):
            for token in range(start,end):
                keys=size-(end-1-token)
                live[:(keys+63)//64,token]=True
        assert torch.isnan(parts[live]).all()
        assert not parts[~live].view(torch.int32).any()
""",
        ],
        check=True,
        env={
            **os.environ,
            "TRITON_INTERPRET": "1",
            "ROCR_VISIBLE_DEVICES": "",
            "HIP_VISIBLE_DEVICES": "",
            "CUDA_VISIBLE_DEVICES": "",
        },
    )

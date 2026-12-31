"""The fixed-tree interpreter checks the real default and opt-in Mini entry points."""

import os
import subprocess
import sys


def test_rank_reader():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import torch
from scripts.mini_reader_interpret import fixed_math
from scripts.mini_reader_rank import Rank
from vllm_cdna2.models.inkling2_mini import q8_reader

torch.set_num_threads(1)
torch.manual_seed(348)
def bf(*shape):
    return torch.randn(*shape).to(torch.bfloat16)
def ids(x):
    return torch.tensor(x,dtype=torch.int32)
q, bias, gate, sink = bf(3,12,128),bf(131,12,1280),bf(3,1536),bf(3,12)
kv=bf(6,4,32,256)
run=Rank({},(q,bias,gate,sink,kv,ids([[1,0,3,-1],[1,0,4,-1]]),ids([0,2,3]),ids([66,65])),2)
with fixed_math():
    for item in (3,5,3):
        run.table[0,2]=item
        q8_reader.decode(*run.args,**run.meta)
        ref=run.y.clone()
        run.y.fill_(torch.nan)
        q8_reader.decode(*run.args,**run.meta,q8=True)
        assert torch.equal(ref.view(torch.int16),run.y.view(torch.int16))
        run.y.fill_(torch.nan)
        q8_reader.decode(*run.args,**run.meta)
        assert torch.equal(ref.view(torch.int16),run.y.view(torch.int16))
        if item==5:
            assert not torch.equal(ref[:2],base[:2]) and torch.equal(ref[2:],base[2:])
        else:
            base=ref
    for changes in (dict(is_local=True),dict(max_query_len=9),dict(num_splits=0)):
        try:
            q8_reader.decode(*run.args,**{**run.meta,**changes},q8=True)
        except ValueError:
            continue
        raise AssertionError("Unexpected fallback")
    try:
        q8_reader.decode(q,run.v,run.k,*run.args[3:],**run.meta,q8=True)
    except ValueError as exc:
        assert "strides" in str(exc)
    else:
        raise AssertionError("Swapped K and V")
    k,v = bf(6,8,32,256)[:,:4].transpose(1,2).split(128,dim=-1)
    try:
        q8_reader.decode(q,k,v,*run.args[3:],**run.meta,q8=True)
    except ValueError as exc:
        assert "strides" in str(exc)
    else:
        raise AssertionError("Accepted a TP1 view")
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

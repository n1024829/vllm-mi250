"""One real Nano decode row, replayed layer by layer with warmed CPU weights."""
import argparse
from collections import Counter
from contextlib import ExitStack
from functools import lru_cache, wraps
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from safetensors import safe_open
import torch

from cdna2 import mistral5_cpu as cpu, mistral5_target as target, mistral5_vocab as vocab
from cdna2.io import read, save, sha
from cdna2_nano import layout, model, weights
from parity import ExpertRows, pools, prepared
from scripts.mi210.nano_full import CASES, compare, inventory, require
from scripts.mi210.nano_transfer import check_plan


@torch.inference_mode()
def run(args):
    require(not args.out.exists() and not torch.cuda.is_available(), "Fresh path and CPU required")
    torch.set_num_threads(1)
    root = args.model
    manifest = check_plan(args.plan.read_bytes(),(root/"config.json").read_bytes())
    inventory(root,manifest,verify=True)
    index = read(root/"consolidated.safetensors.index.json")["weight_map"]
    core,experts = target.text_plan(index)
    require(sha(args.reference) == args.sha256, "Wrong CPU scores")
    ref = read(args.reference)["cases"]
    compare(ref,ref)
    sequence = CASES["json"][1] + ref["json"]["tokens"][:3]
    counts,elapsed = Counter(),Counter()

    def wrap(fn, key):
        @wraps(fn)
        def call(*a,**kw):
            start = perf_counter()
            result = fn(*a,**kw)
            elapsed[key] += perf_counter()-start
            counts[key] += 1
            return result
        return call

    with ExitStack() as stack:
        files = {name:stack.enter_context(safe_open(str(root/name),framework="pt",device="cpu",backend="pread"))
                 for name in set(index.values())}

        @lru_cache(maxsize=4096)
        def fetch(k):
            return files[index[k]].get_tensor(k)

        streams = fetch("tok_embeddings.weight")[sequence][:,None,:].repeat(1,3,1)
        for i,kind,moe in layout.layers():
            fetch.cache_clear()
            p = f"layers.{i}."
            bank = weights.Bank("cpu",0,1,False)
            bank.serial_projections = True
            bank.values = prepared({k:fetch(k) for k in core if k.startswith(p)})
            if moe:
                for k in experts[i,0]:
                    key,_ = weights.unpack_key(k)
                    bank.values[key] = ExpertRows(fetch,key)
            cache,parts = None,[]
            def execute():
                return model.block(bank,p,kind,moe,row,cache,meta,lambda t:t)
            for j,row in enumerate(streams.split(1)):
                cache,meta = pools(kind,j,j+1,cache)
                if j+1 == len(sequence):
                    backup = [t.clone() for t in cache] if kind=="M" else None
                    warm = execute()
                    if backup:
                        for t,before in zip(cache,backup,strict=True):
                            t.copy_(before)
                    # Sparse write overwrites the same last slot with the same row.
                    with ExitStack() as scopes:
                        for key in ("gdp","attention","ffn","routed"):
                            scopes.enter_context(patch.object(model,key,wrap(getattr(model,key),key)))
                        y = wrap(execute,"blocks")()
                    require(torch.equal(warm,y),"Warm repeat changed")
                else:
                    y = execute()
                parts.append(y)
            streams = torch.cat(parts)
            print(i,round(elapsed["blocks"],3),flush=True)
        fetch.cache_clear()
        h = cpu.wide_read(streams[-1:],fetch("wide_residual_readout.read_logit"),fetch("norm.weight"),1e-5)
        matrix = fetch("output.weight")
        warm = vocab.logits(h,matrix)
        scores = wrap(vocab.logits,"head")(h,matrix)
        require(torch.equal(warm,scores),"Changed head scores")
    elapsed["other_blocks"] = elapsed["blocks"]-sum(elapsed[k] for k in ("gdp","attention","ffn","routed"))
    save(args.out,dict(cpu_only=True,device_execution=False,torch=torch.__version__,threads=1,source=sha(__file__),
         input_case="json",decision=4,teacher_forced=True,serial=True,seconds=dict(elapsed),calls=dict(counts),
         total=elapsed["blocks"]+elapsed["head"],top=scores[0].topk(2).indices.tolist()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("model","plan","reference","out"):
        cli.add_argument(key,type=Path)
    cli.add_argument("--sha256",required=True)
    run(cli.parse_args())

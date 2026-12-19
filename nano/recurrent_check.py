"""Isolate layer-zero GDP at each public prompt row, without downloading weights."""
import argparse
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from safetensors import safe_open
import torch
import torch.nn.functional as F

from cdna2 import mistral5_cpu as cpu, mistral5_target as target
from cdna2.io import read, save, sha
from cdna2.mistral5_probe import fingerprint
from cdna2_nano import weights, model, stable
from parity import pools, prepared
from scripts.mi210.nano_full import require, CASES
from scripts.mi210.nano_transfer import check_plan


@torch.inference_mode()
def run(args):
    require(not torch.cuda.is_available() and not args.out.exists(), "Fresh CPU check required")
    torch.set_num_threads(1)
    root = args.model
    manifest = check_plan(args.plan.read_bytes(), (root/"config.json").read_bytes())
    path = root/"consolidated.safetensors.index.json"
    require(sha(path) == manifest["files"][path.name]["sha256"], "Changed index")
    index = read(path)["weight_map"]
    core, _ = target.text_plan(index)
    original = cpu.gdp_step
    bank = weights.Bank("cpu", 0, 1, False)
    bank.serial_projections = bank.precise_bf16 = True
    prefix = "layers.0."
    a = prefix+"attention."
    results = {}
    with ExitStack() as stack:
        files = {}
        def fetch(k):
            name = index[k]
            if name not in files:
                require((root/name).stat().st_size == manifest["files"][name]["size"], "Wrong shard")
                files[name] = stack.enter_context(safe_open(str(root/name), framework="pt", device="cpu",
                                                            backend="pread"))
            return files[name]
        bank.values = prepared({k:fetch(k).get_tensor(k) for k in core if k.startswith(prefix)})
        key = "tok_embeddings.weight"
        embedding = fetch(key).get_tensor(key)
        for case,(_, prompt) in CASES.items():
            rows = []
            for mode in ("precise","recurrent_only"):
                cache = None
                for i,token in enumerate(prompt):
                    if mode == "precise":
                        rows.append({})
                    data = rows[i][mode] = {}
                    def observe(state, q, k, v, beta, log_decay):
                        y, memory = original(state,q,k,v,beta,log_decay)
                        for key,t in dict(q=q,k=k,v=v,beta=beta,decay=log_decay, factor=log_decay.exp(),
                                          norm_q=F.normalize(q.float(),dim=-1),
                                          norm_k=F.normalize(k.float(),dim=-1), memory=memory,out=y).items():
                            data[key] = fingerprint(t)
                        return y,memory

                    def replace(state,q,k,v,beta,log_decay):
                        # Same projections, convolution and post-processing as precise.
                        # Only the recurrent arithmetic sees the raw sigmoid/decay inputs.
                        y,memory = stable.recurrent(state,q,k,v,raw["w_beta"].view(24,3),
                                                   raw["w_decay"][0],bank[a+"decay.A_log"],bank[a+"decay.dt_bias"])
                        data.update(memory=fingerprint(memory),out=fingerprint(y))
                        return y,memory

                    raw = {}
                    linear = bank.linear
                    def intercept(x,name,*args,**kwargs):
                        t = linear(x,name,*args,**kwargs)
                        if name in (a+"w_beta",a+"w_decay"):
                            raw[name[len(a):]] = t
                            data[name[len(a):]] = fingerprint(t)
                        return t
                    streams = embedding[token:token+1].view(1,1,-1).repeat(1,3,1)
                    cache,meta = pools("M",i,i+1,cache)
                    with patch.object(cpu,"gdp_step",observe if mode=="precise" else replace), \
                            patch.object(bank,"linear",intercept):
                        result = model.block(bank,prefix,"M",False,streams,cache,meta,lambda x:x)
                    data["residual"] = fingerprint(result)
            results[case] = rows
    save(args.out,dict(cases=results,torch=torch.__version__,source=sha(__file__),cpu_only=True))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("model","plan","out"):
        cli.add_argument(key,type=Path)
    run(cli.parse_args())

"""Controlled layer-zero substitutions for the pinned Nano CPU replay.

Check both endpoints against saved fingerprints. Substitutions are diagnostic
and never replace model outputs or reference scores.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
import math
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open

from cdna2 import mistral5_cpu as cpu, mistral5_target as target
from cdna2.io import digest, read, save, sha
from cdna2.mistral5_probe import fingerprint
from cdna2_nano import model, weights, stable
from parity import prepared, pools
from scripts.mi210.nano_full import CASES, PLAN_SHA256, compare, require
from scripts.mi210.nano_transfer import check_plan


def histories(path):
    return {name:[h for step in row["trace"] for h in step["residual"]]
            for name,row in read(path/"layer-00.json").items()}


def replay(values, embeddings, mode):
    bank = weights.Bank("cpu", 0, 1, False)
    bank.values = values
    bank.serial_projections = True
    bank.precise_bf16 = mode in ("projection","both") or mode.startswith("wide")
    bank.precise_gdp = mode in ("recurrence","both")
    bank.stable_cpu = mode.startswith("wide")
    records = []
    linear = bank.linear

    def record(x, key, *args, **kwargs):
        y = linear(x,key,*args,**kwargs)
        records[-1][key.split(".")[-1]] = (x,y)
        return y

    bank.linear = record
    original_silu = torch.nn.functional.silu
    original_rms = stable.rms if bank.stable_cpu else cpu.rms
    other_rms = cpu.rms if bank.stable_cpu else stable.rms

    def rms(x, weight, *args, **kwargs):
        if x.ndim == 3 and x.shape[-2:] == (24,64) and mode.endswith("_rms"):
            return other_rms(x,weight,*args,**kwargs)
        return original_rms(x,weight,*args,**kwargs)

    def silu(x):
        if ((mode=="wide_gate" and x.ndim == 3) or
                (mode=="wide_conv" and x.ndim == 2)):
            return original_silu(x.float()).double()
        return original_silu(x)
    cache = None
    for i, row in enumerate(embeddings):
        cache, meta = pools("M",i,i+1,cache)
        records.append({})
        streams = row.view(1,1,-1).repeat(1,3,1)
        with patch.object(stable if bank.stable_cpu else cpu,"rms",rms), \
                patch.object(torch.nn.functional,"silu",silu):
            y = model.block(bank,"layers.0.","M",False,streams,cache,meta,lambda x:x)
        records[-1]["residual"] = y[0]
        records[-1]["memory"] = fingerprint(cache[1][1])
    return records


def compare_row(left, right, values):
    keys = ("wq","wk","wv","w_beta","w_decay","wo_gate","wo")
    changes = {}
    examples = []
    for key in keys:
        a,b = left[key]
        c,d = right[key]
        where = torch.where(b.flatten()!=d.flatten())[0]
        if not torch.equal(a,c):
            changes[key+"_input"] = int((a!=c).sum())
        elif len(where) and key in ("wq","wk","wv","wo","wo_gate"):
            row = int(where[0])
            w = values["layers.0.attention."+key+".weight"]
            w = w if isinstance(w,torch.Tensor) else w.weight
            products = w[row].float()*a[0].float()
            total = math.fsum(products.tolist())
            examples.append(dict(key=key,row=row,native=float(b[0,row]),wide=float(d[0,row]),
                                 sum=total,midpoint=(float(b[0,row])+float(d[0,row]))*.5))
        if len(where):
            changes[key] = len(where)
    a,b = left["wo"][0].flatten(),right["wo"][0].flatten()
    idx = torch.where(a!=b)[0][:3]
    return dict(changed=changes,examples=examples, wo_inputs=[
                    dict(channel=int(i),native=float(a[i]),wide=float(b[i])) for i in idx],
                memory_changed=left["memory"]!=right["memory"],
                residual_words=int((left["residual"]!=right["residual"]).sum()))


@torch.inference_mode()
def run(args):
    require(not torch.cuda.is_available() and not args.out.exists(), "Expected a fresh CPU probe")
    torch.set_num_threads(1)
    root = args.model
    plan = check_plan(args.plan.read_bytes(), (root/"config.json").read_bytes())
    path = root/"consolidated.safetensors.index.json"
    require(sha(path)==plan["files"][path.name]["sha256"] and sha(args.reference)==args.sha256,
            "Changed inputs")
    index = read(path)["weight_map"]
    receipt = read(args.reference)
    require(receipt["prompts"]==digest(CASES) and receipt["plan"]==PLAN_SHA256
            and receipt["revision"]==plan["revision"] and not receipt["device_execution"], "Wrong reference")
    frozen = receipt["cases"]
    compare(frozen,frozen)
    native, wide = map(histories,(args.native,args.wide))
    core,_ = target.text_plan(index)
    results = {}
    with ExitStack() as stack:
        files = {}
        def get(k):
            file = index[k]
            if file not in files:
                require((root/file).stat().st_size == plan["files"][file]["size"],"Changed shard size")
                files[file] = stack.enter_context(safe_open(str(root/file),framework="pt",device="cpu"))
            return files[file].get_tensor(k)
        values = prepared({k:get(k) for k in core if k.startswith("layers.0.")})
        emb = get("tok_embeddings.weight")
        for case in ("json","maths"):
            ids = CASES[case][1]+frozen[case]["tokens"][:-1]
            records = {}
            for mode in ("native","projection","recurrence","both","wide","native_rms",
                         "wide_rms","wide_gate","wide_conv"):
                records[mode] = replay(values,emb[ids],mode)
            for label,control in (("native",native),("wide",wide)):
                require([fingerprint(x["residual"]) for x in records[label]]==control[case],
                        "Unreproduced endpoint "+label+" "+case)
            rows = []
            for i,control in enumerate(records["native"]):
                row = compare_row(control,records["wide"][i],values)
                row["residual_words_by_mode"] = {k:int((v[i]["residual"]!=control["residual"]).sum())
                                                 for k,v in records.items()}
                row["versus_wide"] = {k:int((v[i]["residual"]!=records["wide"][i]["residual"]).sum())
                                      for k,v in records.items()}
                rows.append(row)
            counts = Counter(k for row in rows for k in row["changed"])
            print(case,len(rows),counts,flush=True)
            results[case] = rows
    save(args.out,dict(cpu_only=True,source=sha(__file__),torch=torch.__version__,reference=args.sha256,
                       native=sha(args.native/"layer-00.json"),wide=sha(args.wide/"layer-00.json"),cases=results))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("model","plan","reference","native","wide","out"):
        cli.add_argument(arg,type=Path)
    cli.add_argument("--sha256",required=True)
    run(cli.parse_args())

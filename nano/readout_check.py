"""Hold Nano target hidden rows fixed. Compare tiled serving and widened CPU scores."""
import argparse
from pathlib import Path

from safetensors.torch import load_file
import torch

from cdna2 import mistral5_store as store, mistral5_vocab as vocab
from cdna2.io import read, save, sha
from scripts.mi210.nano_full import CASES, require, compare


@torch.inference_mode()
def run(args):
    require(not torch.cuda.is_available() and not args.out.exists(), "CPU and a fresh output required")
    torch.set_num_threads(2)
    summary = read(args.source/"summary.json")
    ref = read(args.reference)["cases"]
    compare(ref,ref)
    require(summary["stable_cpu"] and summary["cpu_only"] and summary["teacher_forced"]
            and summary["reference_sha256"] == sha(args.reference) == args.sha256
            and sha(args.source/"hidden.safetensors") == summary["hidden_sha256"], "Different histories")
    rows = load_file(str(args.source/"hidden.safetensors"))
    _,tensors,_ = store.load(args.root,"nano")
    results = {}
    for case,(_,prompt) in CASES.items():
        checked = []
        for h,wide,token,score in zip(rows[case][len(prompt)-1:],summary["cases"][case],
                                      ref[case]["tokens"],ref[case]["scores"],strict=True):
            logp = vocab.logits(h[None],tensors["output.weight"])[0].float().log_softmax(0)
            values,ids = logp.topk(2)
            checked.append(dict(ids=ids.tolist(),scores=values.tolist(),same_top_two=ids.tolist()==wide["ids"],
                                delta=float(logp[wide["ids"][0]])-wide["scores"][0],
                                expected_id=token,expected_score_delta=float(logp[token])-score))
        results[case] = checked
    save(args.out,dict(cpu_only=True,teacher_forced=True,torch=torch.__version__,source=sha(__file__),
                       target=sha(args.source/"summary.json"),cases=results))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source","reference","out"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--root",type=Path,default=Path("staging/mistral5/nano"))
    cli.add_argument("--sha256",required=True)
    run(cli.parse_args())

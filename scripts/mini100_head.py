"""CPU replay of the staged Markov-head cache using the original seven proposals."""
import argparse
import ast
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from cdna2 import dspark, dspark_cpu, dspark_emulate
from cdna2.io import read, save, sha
from cdna2.models import MINI, checkpoint_check, models
from scripts.dspark_candidates import backbone, projected_context
from scripts.mini100_sites import DRAFT, prepare
from scripts.prefetch_forward import MappedCheckpoint


def cached_methods(source, head):
    # Keep the stock CPU emulator's source lock. Only execute the two methods
    # and the three new attachment statements from a separately verified site.
    classes = {n.name: n for n in ast.parse(source.read_bytes()).body if isinstance(n, ast.ClassDef)}
    attach, = [n for n in classes["Inkling2DSparkModel"].body if getattr(n, "name", "") == "attach_target"]
    start, = [i for i, n in enumerate(attach.body) if ast.unparse(n).startswith("cut =")]
    methods = [n for n in classes["Inkling2MarkovHead"].body if getattr(n, "name", "") in ("context", "step")]
    tree = ast.Module(attach.body[start:start+3] + methods, type_ignores=[])
    before = set(head.state_dict())
    env = dict(torch=torch, head=head, markov_gate=dspark_emulate.gate)
    exec(compile(tree, str(source), "exec"), env)
    assert set(head.state_dict()) == before
    for val, ref in ((head._context_fp32, head.rnn_proj.weight[:, 512:].T.float()),
                     (head._step_fp32, head.rnn_proj.weight[:, :512].T.float())):
        assert val.dtype == torch.float32 and val.stride() == ref.stride() and torch.equal(val, ref)
    return env["context"], env["step"]


@torch.inference_mode()
def run(args):
    args.out.mkdir(parents=True)
    torch.set_num_threads(4)
    sites = prepare(args.builds)
    lock = dspark.verify_draft(args.draft)
    assert not checkpoint_check(args.checkpoint, hash_weights=True)
    meta = args.target/"trajectories.json"
    assert sha(meta) == "79c90e7ed65a951776a75562b5cb34946e25a4f1bd172973e7b1f262ec88ca70"
    shard, = [f["name"] for f in models()[MINI]["files"] if f["name"].startswith("model-")]
    f = MappedCheckpoint(args.checkpoint / shard, None)
    head = f.get_tensor("model.llm.unembed.weight")
    embedding = f.get_tensor("model.llm.embed.weight")
    scale = f.get_tensor("model.llm.embed_norm.weight")
    def embed(indices):
        return dspark_emulate.rms(embedding[indices], scale, 1e-6)
    embed.weight = embedding
    embed.embed_norm = lambda x: dspark_emulate.rms(x, scale, 1e-6)
    engine, weights = dspark_cpu.load_draft(args.draft, args.builds/"bf16/site", embed, head)
    del weights
    model = engine.draft
    recurrent = model.model.markov_head
    context, step = cached_methods(args.builds/"combined/site"/DRAFT, recurrent)
    report = dict(cpu_only=True, sites=sites, torch=torch.__version__, draft=lock["sha256"],
                  cached_bytes=sum(v.numel()*v.element_size() for v in
                                   (recurrent._context_fp32, recurrent._step_fp32)),
                  bytes_converted_per_round=4*(recurrent._context_fp32.numel()+7*recurrent._step_fp32.numel()),
                  anchors=0, proposals=0, cases={}, target_sha256=sha(meta))
    samples = {}
    for name, row in sorted(read(meta)["cases"].items()):
        path = args.target / (name+".safetensors")
        assert sha(path) == row["features_sha256"]
        data = load_file(path)
        taps, ids = data["features"], data["ids"]
        cache = projected_context(engine, taps)
        offset = 0
        while offset < len(ids)-1:
            size = min(len(ids)-1-offset, next((i for i in range(1,5) if i not in samples), 4))
            offsets = torch.arange(size)+offset+row["input_length"]
            prev = ids[offset:offset+size].long()
            hidden, baseline = backbone(engine, cache, taps, offsets, prev)
            ctx = context(recurrent, hidden, model.compute_f_rnn(taps[offsets-1].flatten(1)))
            assert torch.equal(ctx, baseline)
            logits = model.compute_base_logits(hidden).view(size, 7, -1)
            state = hidden.new_zeros(size, model.config.markov_rank)
            for j in range(7):
                expected, bias = recurrent.step(state, prev, baseline[j])
                state, actual = step(recurrent, state, prev, ctx[j])
                assert torch.equal(expected, state) and torch.equal(bias, actual)
                prev = model.markov_argmax(logits[:, j], bias)
                capped = dspark_emulate.cap(logits[:, j], actual, model.config.final_logit_softcapping)
                assert torch.equal(capped[:, :model.valid_vocab].argmax(-1), prev)
                if size not in samples:
                    samples[size] = capped.view(torch.int16).numpy().view(np.uint16).copy()
                report["proposals"] += size
            offset += size
            report["anchors"] += size
        report["cases"][name] = offset
        print(name, offset, flush=True)
    assert report["anchors"] == 874 and report["proposals"] == 6118 and len(samples) == 4
    fixture = args.out/"scores.npz"
    np.savez(fixture, **{f"c{i}": x for i, x in samples.items()})
    report["fixture"] = sha(fixture)
    save(args.out/"summary.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("builds", "checkpoint", "draft", "target", "out"):
        parser.add_argument(key, type=Path)
    run(parser.parse_args())

"""Paged Nano target and draft comparison with real projections and synthetic prefixes."""
import argparse
from pathlib import Path

import numpy as np
import torch

from cdna2 import mistral5, mistral5_cpu as cpu, mistral5_fast as fast, mistral5_store as store
from cdna2.io import save, sha
from cdna2.mistral5_probe import sub, load, fingerprint, compare
from cdna2.mistral5_context import index_inputs
from cdna2_nano import sparse


def check(t, dsa, draft, lengths, directory):
    seed = torch.Generator().manual_seed(802)

    def sample(*shape):
        return torch.randn(*shape, generator=seed).to(cpu.BF)

    x = sample(1, 3072)
    q = cpu.linear(x, t, "wq").view(1, 16, 256)
    kv = torch.cat([cpu.linear(x, t, key) for key in ("wk", "wv")], -1)
    idx = sub(t, "indexer.")
    iq, weights, row = index_inputs(x, idx, dsa)
    key = torch.nn.functional.layer_norm(cpu.linear(x, idx, "wk").float(), (128,),
                                         idx["k_norm.weight"].float(), idx["k_norm.bias"].float(),
                                         dsa["norm_eps"]).to(cpu.BF)
    p = 1280
    pages = (max(lengths)+p-1)//p
    table = torch.randperm(pages, generator=seed).int()[None]+1
    cache = sparse.Paged(torch.zeros(pages+1, p, sparse.page_bytes(draft), dtype=torch.uint8), draft)
    index = torch.empty(max(lengths), 132, dtype=torch.uint8)
    history = torch.empty(max(lengths), 512 if draft else 528, dtype=cpu.BF if draft else torch.uint8)

    def batch(start, end):
        pos = torch.arange(start, end)
        slots = table[0, pos//p]*p+pos%p
        return sparse.Batch(table, slots, torch.zeros(end-start, dtype=torch.int32), pos.int()+1, end)

    results = []
    written = 0
    for end in lengths:
        for i in range(written, end-1, 4096):
            stop = min(i+4096, end-1)
            k, v = sample(stop-i, 128), sample(stop-i, 512)
            cache.write(batch(i, stop), k, v)
            index[i:stop] = cpu.fp8_rows(k)
            history[i:stop] = v if draft else cpu.fp8_rows(v)
        index[end-1] = row[0]
        history[end-1] = (kv if draft else cpu.fp8_rows(kv))[0]
        written = end
        m = batch(end-1, end)
        args = m, q, kv, iq[None], key, weights[None]
        out, actual = cache.forward(*args)
        if end > 2048:
            ids = fast.sparse_indices(iq, weights, index, 2048, end)
        else:
            ids = torch.arange(end)
        compare(actual[0, :len(ids)].long(), ids)
        chosen = history[ids]
        k, v = (chosen.float() if draft else cpu.unpack_rows(chosen)).chunk(2, -1)
        ref = (q[0].float() @ k.T/16).softmax(-1) @ v
        compare(out[0], ref.to(cpu.BF))
        cache.write(m, -key, -kv)
        compare(cache.forward(*args), (out, actual))
        if end == 2054:
            # Compact interpreter case: preserve logical IDs, remap exactly
            # two pages, and include a reference decided outside Triton.
            def words(x):
                return x.view(torch.uint16).numpy()
            scores = cache._cpu_scores(m, iq[None], weights[None], 0, 2056)
            np.savez(directory/("draft.npz" if draft else "target.npz"),
                     cache=cache.cache[table[0, :2].long()].numpy(), iq=words(iq), weights=words(weights),
                     scores=scores.numpy(), q=words(q), ids=actual.numpy(), expected=words(out),
                     key=words(key), kv=words(kv))
        results.append(dict(length=end, selected=len(ids), positions=fingerprint(ids),
                            output=fingerprint(out), maximum_error=float((ref-out.float()[0]).abs().max())))
        print("draft" if draft else "target", end, "passed", flush=True)
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--million", action="store_true")
    args = cli.parse_args()
    args.directory.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    with torch.inference_mode():
        lengths = [2048, 2054, 8192, 32768, 131072, 262144]
        if args.million:
            lengths.append(1048576)
        root = Path("staging/mistral5/nano")
        nano, lock = mistral5.fixture("nano")
        cfg = nano["config"]
        target = fast.prepare(sub(load(root, lock), "layers.5.attention."))
        trunk = check(target, cfg["dsa"], False, lengths, args.directory)
        _, w, manifest = store.load(root, "nano")
        draft = fast.prepare(sub(w, "mtp_layers.0.attention."))
        mtp = check(draft, cfg["mtp"]["dsa"], True, lengths, args.directory)
        save(args.directory/"contexts.json", dict(synthetic_prefix=True, device_execution=False,
             target=trunk, draft=mtp, revision=manifest["revision"], script=sha(__file__),
             sparse=sha(sparse.__file__)))

"""Exercise the adapter on local, authenticated Nano fixtures. No downloads."""
import argparse
import gc
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import torch

from cdna2 import mistral5 as m5, mistral5_cpu as cpu, mistral5_draft as draft
from cdna2 import mistral5_fast as fast, mistral5_store as store, mistral5_vocab as vocab
from cdna2.io import save, sha
from cdna2.mistral5_probe import load, sub, fingerprint, compare
from cdna2_nano import model, weights, sparse, layout


def batch(i):
    return sparse.Batch(torch.tensor([[1]], dtype=torch.int32), torch.tensor([16+i]),
                        torch.tensor([0], dtype=torch.int32), torch.tensor([1+i], dtype=torch.int32), 1+i)


def targets(root, cfg, lock):
    samples = load(root, lock)
    streams = torch.randn(1, 3, 3072, generator=torch.Generator().manual_seed(512)).to(cpu.BF)
    report = {}
    for layer, kind, expected in (
            (0, "M", "fdb0dd6c49c7f5b231c891544ff61d5de263a6edc1a28423af89b38b3968bff0"),
            (5, "*", "4ac949015d5552381becb0f41f028d76e24ada823aaab0cc978b5213abf35ebe")):
        p = f"layers.{layer}."
        w = weights.Bank("cpu", 0, 1, False)
        specs = {k: v for k, v in layout.schema() if k.startswith(p) and
                 (".experts." not in k or int(k.split(".")[3]) in lock["experts"])}
        w.values = weights.stream(((k, samples[k]) for k in specs), specs, "cpu")
        if layer == 0:
            cache = torch.zeros(2, 3, 16896, dtype=cpu.BF), torch.zeros(2, 24, 64, 128)
            meta = SimpleNamespace(non_spec_state_indices_tensor=torch.tensor([1]),
                                   non_spec_query_start_loc=torch.tensor([0, 1]), non_spec_token_indx=None,
                                   spec_state_indices_tensor=None, has_initial_state=torch.tensor([False]))
            x = torch.randn(4, 3072, generator=torch.Generator().manual_seed(14)).to(cpu.BF)
            ref, states = cpu.gdp(x, sub(samples, p+"attention."), cfg)
            y, hist, snap = model.gdp_window(w, p+"attention.", x, cache[0][0], cache[1][0])
            compare(ref, y)
            for i in range(4):
                compare(states[i].conv, hist[i:i+3])
                compare(states[i].memory, snap[i])
        else:
            # Only the locked ten expert rows were downloaded for layer 5.
            partial = w.partial

            def checked(x, ids, gains, prefix):
                if set(ids[0].tolist()) != set(lock["experts"]):
                    raise ValueError("Target routed to an unstaged expert")
                return partial(x, ids, gains, prefix)

            w.partial = checked
            cache = sparse.Paged(torch.zeros(2, 16, 660, dtype=torch.uint8), False)
            meta = batch(0)
        result = model.block(w, p, kind, layer == 5, streams, cache, meta, lambda a: a)
        if fingerprint(result) != expected:
            raise ValueError(f"Nano target block {layer} mismatch")
        report[str(layer)] = expected
    return report


def drafts(root, tp):
    cfg, tensors, manifest = store.load(root, "nano")
    ready = fast.prepare(tensors)
    banks = []
    for rank in range(tp):
        bank = weights.Bank("cpu", rank, tp, True)
        bank.load(reversed(list(tensors.items())))
        banks.append(bank)
    print("loaded", tp, "ranks", flush=True)
    w = banks[0]
    if tp == 2:
        # Simulate the FP32 collective on the same routed inputs, without
        # replacing either rank's packed expert projection.
        original = w.partial

        def combined(*args):
            return original(*args)+banks[1].partial(*args)

        w.partial = combined
    output = []
    for seed in (512, 1460):
        _, hidden, cache = draft.inputs(cfg)
        state = (seed, hidden, cache)
        token = seed
        pages = sparse.Paged(torch.zeros(2, 16, 1156, dtype=torch.uint8), True)
        for i in range(3):
            step = draft.prepare(*state, ready, cfg)
            shortcut, gains, ids = step[3:]
            args = shortcut, gains, ids, sub(ready, "mtp_layers.0."), cfg
            worker = Future()
            worker.set_result(fast.routed(*args))
            state = draft.finish(step, ready, cfg, worker=worker, head=lambda *_: None)
            ref = vocab.logits(state[1], tensors["output.weight"])[0]
            state = (int(ref.argmax()), state[1], state[2])
            hidden, actual = model.draft_step(w, tensors["tok_embeddings.weight"][token:token+1],
                                              hidden, pages, batch(i), lambda a: a)
            scores = vocab.logits(hidden, tensors["output.weight"])[0]
            token = int(scores.argmax())
            compare(actual, ids)
            compare(hidden, state[1])
            compare(pages.kv[1, :i+1].view(cpu.BF), state[2])
            compare(scores, ref)
            error = float((scores-ref).norm()/ref.norm())
            if not torch.isfinite(scores).all():
                raise ValueError("Non-finite logits")
            record = dict(seed=seed, step=i+1, token=token, reference=state[0],
                          same_experts=len(set(ids[0].tolist()) & set(actual[0].tolist())),
                          relative_l2=error, scores=len(scores))
            output.append(record)
            print(record, flush=True)
    return dict(manifest=manifest, steps=output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--root", type=Path, default=Path("staging/mistral5/nano"))
    parser.add_argument("--tp", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    if not __debug__ or args.path.exists():
        parser.error("Require a new output path and assertions")
    torch.set_num_threads(2)
    with torch.inference_mode():
        fixture, lock = m5.fixture("nano")
        controls = targets(args.root, fixture["config"], lock)
        print("target controls", controls, flush=True)
        gc.collect()
        result = drafts(args.root, args.tp)
    save(args.path, dict(tp=args.tp, target_tp1=controls, draft=result, device_execution=False,
                         synthetic_hidden=True, acceptance_measured=False, torch=torch.__version__,
                         sources={p.name: sha(p) for p in [Path(__file__), *Path(model.__file__).parent.glob("*.py")]}))

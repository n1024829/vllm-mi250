"""Depth-one Nano diagnostics. Real draft weights and synthetic hidden inputs on CPU."""

import argparse
from pathlib import Path

from vllm_cdna2.models.mistral5_nano import mtp_replay
from vllm_cdna2.models.mistral5_nano.nano_full import CASES, require


def draft(root, kit):
    """Compare overwritten BF16 draft pages with a clean contiguous committed history."""
    from concurrent.futures import ThreadPoolExecutor

    import torch

    from vllm_cdna2.models.mistral5 import mistral5_draft, mistral5_fast, mistral5_store
    from vllm_cdna2.models.mistral5_nano import model, sparse
    from vllm_cdna2.models.mistral5_nano.weights import Bank

    require(not torch.cuda.is_available(), "Run the draft comparison on CPU")
    revision, cases = mtp_replay.locked(kit)
    tokens = [token for name in CASES for token in cases[name]["tokens"]]
    require(len(tokens) == 320, "Unexpected synthetic history")
    cfg, tensors, manifest = mistral5_store.load(root, "nano")
    require(manifest["revision"] == revision, "Draft revision mismatch")
    torch.set_num_threads(2)
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=1) as pool:
        bank = Bank("cpu", 0, 1, True)
        bank.load(tensors.items())
        ready = mistral5_fast.prepare(tensors)
        pages = sparse.Paged(torch.full((6, 64, 1156), 255, dtype=torch.uint8), True)
        table = torch.tensor([[5, 2, 4, 1, 3]], dtype=torch.int32)
        states = torch.randn(len(tokens), 3072, generator=torch.Generator().manual_seed(220)).bfloat16()
        hist = None
        misses = 0

        def step(t, h, batch):
            e = ready["tok_embeddings.weight"][t : t + 1]
            return model.draft_step(bank, e, h, pages, batch, lambda x: x)

        for j, token in enumerate(tokens):
            block, offset = int(table[0, j // 64]), j % 64
            batch = sparse.Batch(
                table,
                torch.tensor([64 * block + offset]),
                torch.tensor([0], dtype=torch.int32),
                torch.tensor([j + 1], dtype=torch.int32),
                j + 1,
            )
            h = states[j : j + 1]

            if j % 64 in (0, 1, 62, 63) and j:
                step(token ^ 1, h, batch)
                stale = pages.kv[block, offset].clone()
                misses += 1
            else:
                stale = None
            actual, ids = step(token, h, batch)
            control, (_, expected, hist) = mistral5_draft.optimized_step(
                (token, h, hist), ready, cfg, pool, head=lambda *_: None
            )
            live = pages.kv[table[0].long()].reshape(-1, 512 * 2)[: j + 1].view(torch.bfloat16)
            require(
                torch.equal(actual, expected)
                and torch.equal(ids, control[-1])
                and torch.equal(live, hist)
                and torch.isfinite(actual).all(),
                f"Draft mismatch at {j}",
            )
            if stale is not None:
                require(not torch.equal(stale, pages.kv[block, offset]), "Ineffective overwrite")
            if (j + 1) % 64 == 0:
                print("Matched draft pairs", j + 1, "forced overwrites", misses, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("kit", type=Path)
    args = parser.parse_args()
    draft(args.root, args.kit)


if __name__ == "__main__":
    main()

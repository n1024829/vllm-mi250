"""Make the private Nano MI210 fixture from verified desktop weights. CPU only."""
import argparse
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from cdna2.io import atomic, read, save, sha
from cdna2.models import DATA, ROOT


def prepare(root, dest):
    import numpy as np
    import torch

    from cdna2 import mistral5_cpu as cpu, mistral5_draft as draft, mistral5_fast as fast
    from cdna2 import mistral5_store as store, mistral5_vocab as vocab
    from cdna2.mistral5_probe import sub

    if dest.exists():
        raise FileExistsError(dest)
    torch.set_num_threads(2)
    cfg, w, manifest = store.load(root, "nano")
    with torch.inference_mode():
        # One real expert selection, plus the three states that feed the full head.
        state = draft.inputs(cfg)
        token, hidden, _ = state
        embedding = cpu.rms(w["tok_embeddings.weight"][token:token+1], w["mtp_norm_e.weight"], cfg["norm_eps"])
        h = cpu.rms(hidden, w["mtp_norm_h.weight"], cfg["norm_eps"])
        x = torch.cat((embedding, h), -1)
        mx = fast.MXLinear.pack(w["mtp_linear.weight"], w["mtp_linear.qscale_weight"])
        if mx.variant != "trunc_signed":
            raise ValueError("Unexpected MXFP8 scale or code")
        tensors = dict(mx=x, raw=mx.raw, scales=mx.codes, quantized=cpu.mx_input(x),
                       projection=cpu.linear(x, w, "mtp_linear"), table=fast.activation_table(routed=True))
        step = draft.prepare(*state, w, cfg)
        shortcut, gains, ids = step[3:]
        t = sub(w, "mtp_layers.0.")
        a = cpu.linear(shortcut, t, "routed_expert_down_proj")
        up, down = [cpu.bank(t, ids[0].tolist(), i) for i in (1, 2)]
        slots = cpu.expert_slots(a, ids, ids[0].tolist(), up, down, 16.)
        mixed = (slots.float()*gains[..., None]).sum(1).to(cpu.BF)
        tensors.update(a=a, up=up[0], us=up[1], down=down[0], ds=down[1], gains=gains, mixed=mixed, slots=slots)

        states, scores, tokens = [], [], []
        for _ in range(3):
            state = draft.finish(draft.prepare(*state, w, cfg), w, cfg, head=lambda *_: None)
            row = vocab.logits(state[1], w["output.weight"])[0]
            token = int(row.argmax())
            state = (token, *state[1:])
            states.append(state[1])
            scores.append(row[token])
            tokens.append(token)
        if tokens != [1321, 3365, 1321]:
            raise ValueError("Unexpected Nano full-head winners")
        tensors.update(hidden=torch.cat(states), scores=torch.stack(scores))

        # GDP is a target component. Exercise the real head geometry with controlled inputs.
        gen = torch.Generator().manual_seed(512)
        q, k, v = [torch.randn(shape, generator=gen).to(cpu.BF) for shape in
                   ((4, 24, 128), (4, 24, 3, 128), (4, 24, 3, 64))]
        beta = torch.rand(4, 24, 3, generator=gen)
        decay = -torch.rand(4, 24, generator=gen)
        initial = torch.randn(24, 64, 128, generator=gen)
        memory, memories, ys = initial, [], []
        for i in range(4):
            y, memory = cpu.gdp_step(memory, q[i], k[i], v[i], beta[i], decay[i])
            memories.append(memory)
            ys.append(y)
        tensors.update(q=q, k=k, v=v, beta=beta, decay=decay, initial=initial,
                       snapshots=torch.stack(memories), outputs=torch.stack(ys))

        dest.mkdir(parents=True)
        arrays = {key: (a.view(torch.uint16) if a.dtype == cpu.BF else a).numpy() for key, a in tensors.items()}
        np.savez(dest/"vectors.npz", **arrays)
        head = root/"full-draft/segment-06.bin"
        if head.stat().st_size != 262144*3072*2:
            raise ValueError("Expected a standalone output matrix")
        save(dest/"inputs.json", dict(model=manifest["model"], revision=manifest["revision"],
                                      head=manifest["sha256"][6], vectors=sha(dest/"vectors.npz"),
                                      input_bytes=head.stat().st_size+(dest/"vectors.npz").stat().st_size))
        print("inputs", sha(dest/"inputs.json"), "bytes", read(dest/"inputs.json")["input_bytes"])


def freeze(dest):
    """Deterministic source-only companion. Keep private arrays and all weights outside."""
    names = """__init__ backend components expert_fixture expert_gpu io layouts models numerics
    packed packed_ops packed_probe plan plugin precision reference runtime sample_checks samples stage
    packed_cpu mistral5 mistral5_cpu mistral5_ops mistral5_launch mistral5_vocab_ops""".split()
    files = [ROOT/"cdna2"/(name+".py") for name in names]
    files += [DATA/"runtime.lock.json", DATA/"mistral5-nano-full.lock.json"]
    files += [ROOT/"scripts/mi210"/(name+".py") for name in ("component_study", "component_tiny", "nano_study")]
    dest.mkdir(parents=True)
    with ZipFile(dest/"nano.zip", "x") as archive:
        for file in sorted(files):
            entry = ZipInfo(file.relative_to(ROOT).as_posix())
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, file.read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=9)
    checksum = sha(dest/"nano.zip")
    atomic(dest/"nano.zip.sha256", checksum+"  nano.zip\n")
    print("archive", checksum)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("prepare", "freeze"))
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.mode == "prepare":
        prepare(ROOT/"staging/mistral5/nano", args.output)
    else:
        freeze(args.output)

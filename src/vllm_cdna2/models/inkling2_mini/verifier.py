"""Offline and component-only experiments for Mini's TP1 DSpark verifier."""
import ast
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from random import Random

from .io import digest, read
from .models import DATA, MINI, models
from .numerics import visits


PATTERNS = ("spread", "pair", "reuse", "skew", "uniform")
SEED = 20261215
PLANNED = ("plan", "thin", "thin64")


def expert_arms(nv):
    return ("control", "plan", "thin") + (("thin64", "packed_w13", "packed_w2") if nv else ())


def routes(tokens, pattern, seed=SEED):
    if tokens not in (8, 16) or pattern not in PATTERNS:
        raise ValueError("Expected a full verifier shape and known routing pattern")
    rng = Random(seed)
    bank = rng.sample(range(128), 128)
    rows = []
    for i in range(tokens):
        if pattern == "uniform":
            row = rng.sample(bank, 8)
        elif pattern == "skew":
            row = bank[:3] + rng.sample(bank[3:], 5)
        else:
            start = 8 * {"spread": i, "pair": i // 2, "reuse": 0}[pattern]
            row = bank[start:start + 8]
        rng.shuffle(row)
        rows.append(row)
    return rows


def histogram(ids):
    """Count live assignments only. Filter graph padding before calling this."""
    if not 1 <= len(ids) <= 16:
        raise ValueError("Invalid number of live rows")
    by_expert = Counter()
    for row in ids:
        if len(row) != 8 or any(type(e) is not int or not 0 <= e < 128 for e in row) or len(set(row)) != 8:
            raise ValueError("Invalid top-eight route")
        by_expert.update(row)
    hist = Counter(by_expert.values())
    return dict(tokens=len(ids), active=len(by_expert), slots=8 * len(ids),
                padded_rows=16 * len(by_expert) - 8 * len(ids),
                experts_by_rows=[hist[i] for i in range(1, 17)])


@contextmanager
def capture_routes(layers, buffer, *, both=False):
    """Keep the diagnostic buffer alive with its graphs.

    Install before capture. Clear to -1 before each observed replay and collect
    outside the graph, before another target call can overwrite these slots.
    """
    config = models()[MINI]["config"]["text_config"]
    schedule = visits(config)
    if len(layers) != config["num_hidden_layers"] or tuple(buffer.shape) not in (
            (len(schedule), 8, 8), (len(schedule), 16, 8)):
        raise ValueError("Expected Mini layers and a fixed-width visit buffer")
    width = buffer.shape[1]
    hooks, formats = [], []
    for index, (layer, step) in enumerate(schedule):
        moe = layers[layer].mlp
        hook = moe.routing_captures[step]
        if hook.layer_id != index or hook.capture_fn is not None or moe.experts.ep_size != 1:
            raise ValueError("Expected unused TP1 Mini routing captures in visit order")
        hooks.append(hook)
        formats.append("nvfp4" if hasattr(moe.experts, "w13_weight_amax") else "mxfp8")

    def observe(ids, index):
        # Shapes are static during capture. No device scalar reads here.
        if both and width == 16 and tuple(ids.shape) == (8, 8):
            buffer[index, :8].copy_(ids)
        elif tuple(ids.shape) == (width, 8):
            buffer[index].copy_(ids)

    def collect(live):
        n = len(live)
        if (n != width and not (both and width == 16 and n == 8)
                or any(type(item) is not bool for item in live) or not any(live)):
            raise ValueError("Expected a nonempty scheduler mask for this replay")
        result = []
        for index, ((layer, step), rows) in enumerate(zip(schedule, buffer.tolist(), strict=True)):
            actual = [row for row, keep in zip(rows[:n], live, strict=True) if keep]
            result.append(dict(visit=index, layer=layer, loop_pass=step, format=formats[index],
                               width=n, **histogram(actual)))
        return result

    try:
        for index, hook in enumerate(hooks):
            hook.capture_fn = lambda ids, i=index: observe(ids, i)
        yield collect
    finally:
        for hook in hooks:
            hook.capture_fn = None


def audit(ids, slots, owners, padded):
    """Prove unique writes, exact slot order, safe padding and sparse ownership."""
    stats = histogram(ids)
    flat = [item for row in ids for item in row]
    r = len(flat)
    if r not in (64, 128) or len(slots) != 16 * r or padded != 16 * r or len(owners) != r:
        raise ValueError("Unexpected plan size")
    for b, expert in enumerate(flat):
        if b != flat.index(expert):
            if owners[b] != -1:
                raise ValueError("Duplicate owner")
            continue
        expected = [i for i, e in enumerate(flat) if e == expert]
        tile = slots[16*b:16*b+16]
        if owners[b] != expert or tile != expected + [r] * (16 - len(expected)):
            raise ValueError("Wrong leader, slot order or sentinel")
    return stats


def projection_sources(control):
    """Only change activation reads or weight decoding in separate copies."""
    if digest(control) != read(DATA / "backend.lock.json")["measured"]["ops/cdna2.py"]:
        raise ValueError("Expected the locked Mini LUT projection")
    start = control.index("@triton.jit\ndef _grouped_mm(")
    body = control[start:control.index("\ndef project(", start)]
    line = "        a = tl.load(A + src[:, None] * K + col[None, :], r[:, None] < R, other=0)"
    # The planner puts live slots at the front of every active tile.
    # Broadcast just the two live activation vectors. Keep the 16-row MFMA.
    thin = body.replace("def _grouped_mm(", "def _thin_mm(").replace(
        "    src = r // REPEAT", """    src = r // REPEAT
    head = Sorted + block * BM
    first = tl.load(head).to(tl.int64) // REPEAT
    second = tl.load(head + 1).to(tl.int64)
    other = tl.where(second < R, second // REPEAT, first)
    narrow = tl.load(head + 2) == R""").replace(line, """        if narrow:
            a0 = tl.load(A + first * K + col)
            a1 = tl.load(A + other * K + col)
            rows = tl.arange(0, BM)
            a = tl.where(rows[:, None] == 0, a0[None, :], a1[None, :])
            a = tl.where(r[:, None] < R, a, tl.full((), 0, a.dtype))
        else:
    """ + line)
    # The earlier packed16 prototype expands both nibbles together. Restore
    # both exact power-of-two biases before the existing FP16 dot.
    lo = body.index("                pair = tl.join(raw & 15, raw >> 4)")
    hi = body.index("            else:\n                exponent =", lo)
    packed = (body[:lo] + """                repl = raw.to(tl.uint32) * 0x1001
                hb = ((repl & 0x00070007) << 9) | ((repl & 0x00080008) << 12)
                pair = tl.join(hb.to(tl.uint16), (hb >> 16).to(tl.uint16))
                q0 = tl.reshape(pair, (BN, BK)).to(tl.float16, bitcast=True)
                u = s.to(tl.int32)
                sb = tl.where((u & 127) == 127, 0x7e00, (u & 127) << 7) | ((u & 128) << 8)
                s0 = sb.to(tl.uint16).to(tl.float16, bitcast=True)
                q = q0 * tl.full((), 16384.0, tl.float16)
                scale = s0 * tl.full((), 256.0, tl.float16)
                w = tl.reshape(tl.reshape(q, (BN, BK // 16, 16)) * scale[:, :, None], (BN, BK))
""" + body[hi:]).replace("def _grouped_mm(", "def _packed_mm(")
    return control[:start] + body + thin + packed


def kernels(site, dest):
    """Load only hash-checked JIT definitions, without importing vLLM on a CPU."""
    import triton
    import triton.language as tl

    if triton.__version__ != "3.9.0":
        raise ValueError("Expected Triton 3.9.0")
    ops = site / "cdna2_inkling/ops"
    names = ["cdna2.py", "linear.py", "loop.py"]
    locks = read(DATA / "backend.lock.json")["measured"]
    files = [Path(__file__).with_name("verifier_ops.py")]
    for name in names:
        path = ops / name
        source = path.read_text(encoding="utf8")
        if digest(source) != locks["ops/" + name]:
            raise ValueError(f"Wrong control for {name}")
        if name == "cdna2.py":
            path = dest / "verifier_projections.py"
            path.write_text(projection_sources(source), encoding="utf8")
        files.append(path)
    ns = dict(__name__="mini_verifier", triton=triton, tl=tl)
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf8"))
        tree.body = [f for f in tree.body if isinstance(f, ast.FunctionDef)
                     and any(ast.unparse(d) == "triton.jit" for d in f.decorator_list)]
        exec(compile(tree, str(path.resolve()), "exec"), ns)
    return ns

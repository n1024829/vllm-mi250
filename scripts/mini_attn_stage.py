# SPDX-License-Identifier: Apache-2.0
"""Build isolated Mini attention wheels alongside a locked mini-parity control.

Flat query tiles and gfx90a projection tuning adapted from vllm-project/vllm
PR 71396, fa0ceafc48214565eaa104add9bc73254f79f9d1 (Apache-2.0).
"""
import argparse
from hashlib import sha256
import inspect
from pathlib import Path
from zipfile import ZipFile

from cdna2 import backend
from cdna2.fusion import replace
from cdna2.io import read
from cdna2.runtime import verified_site
from scripts import mini_reader
from scripts.prefetch_variants import section
from scripts.prefill_stage import wheel_payload, write_wheel

ARMS = ("flat", "projection", "combined", "mfma16", "kq")
ATTN = "ops/attention.py"
CONV = "ops/sconv.py"


def _flat_capacity(tokens, requests, longest, block_q, group, dim):
    """Static bound on sum(ceil(length / block_q)), including graph padding."""
    if not (1 < requests <= 256 and block_q == 16 and group == 3 and dim == 128):
        return 0
    bound = (tokens + requests * (block_q - 1)) // block_q
    dense = requests * ((longest + block_q - 1) // block_q)
    return bound if 0 < bound < dense else 0


def _projection_tile(tokens, q_heads, kv_heads, dim, d_rel, extent):
    # The shifted table has 1280 columns, so a 512-column tile would
    # overrun the last chunk. Preserve the clipping and sheared stores.
    rows = tokens * q_heads
    if (q_heads, kv_heads, dim, d_rel, extent) != (24, 8, 128, 16, 1024) or rows < 8192:
        return 0
    return 128 if rows < 32768 else 256


PREFIX = """
# Adapted from vllm-project/vllm#71396 (fa0ceafc), Apache-2.0.
@triton.jit
def _query_tile_prefix(Cu, Units, batch, BLOCK_Q: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.arange(0, BLOCK)
    start = tl.load(Cu + idx, idx < batch, other=0)
    end = tl.load(Cu + idx + 1, idx < batch, other=0)
    units = tl.cumsum((end - start + BLOCK_Q - 1) // BLOCK_Q, 0)
    tl.store(Units + idx + 1, units, idx < batch)
    tl.store(Units, 0)
"""

LOOKUP = """    # Each physical split of a query tile belongs to the same request.
    unit = tl.program_id(0) // num_splits
    if unit >= tl.load(Units + batch):
        return
    req = unit * 0
    stop = req + batch
    for _ in tl.static_range(SEARCH):
        mid = (req + stop) // 2
        take = tl.load(Units + mid) <= unit
        req = tl.where(take, mid, req)
        stop = tl.where(take, stop, mid)
    tile = unit - tl.load(Units + req)"""

DISPATCH = """        capacity = _flat_capacity(num_tokens, num_reqs, max_seqlen_q, block_q, group, head_dim)
        if capacity:
            units = cu_seqlens_q.new_empty((num_reqs + 1,))
            _query_tile_prefix[(1,)](
                cu_seqlens_q, units, num_reqs, BLOCK_Q=block_q,
                BLOCK=triton.next_power_of_2(num_reqs), num_warps=1,
            )
            reader = _flat_rel_attention_kernel
            extra = (units, num_reqs, (num_reqs - 1).bit_length())
            grid = (capacity * num_splits, num_kv_heads, 1)"""


def flat_reader(source, arm="flat"):
    # Keep the partial layout, split distribution and ordered combine.
    kernel = section(source, "_rel_attention_kernel")
    dense = ""
    dispatch = DISPATCH
    select = ""
    if arm in ("mfma16", "kq"):
        kernel = mini_reader.specialize(kernel, kq=arm == "kq")
        dense = replace(kernel, "def _rel_attention_kernel(", f"def _{arm}_rel_attention_kernel(")
        source = mini_reader.matrix_launch(source, "16 if block_q == 4 else 32" if arm == "kq" else 16)
        select = f"""        if group == 3 and head_dim == 128 and block_q == 16:
            reader = _{arm}_rel_attention_kernel
"""
        if arm == "kq":
            # Shorten only single-tile launches. The grid and split count
            # remain identical, including on padded graph replays.
            select += "            block_q = 4 if max_seqlen_q <= 4 else 8 if max_seqlen_q <= 8 else 16\n"
    kernel = replace(kernel, "def _rel_attention_kernel(", "def _flat_rel_attention_kernel(")
    kernel = replace(kernel, "    GROUP: tl.constexpr,", """    Units,
    batch,
    SEARCH: tl.constexpr,
    GROUP: tl.constexpr,""")
    kernel = replace(kernel, "    req = tl.program_id(2)", LOOKUP)
    kernel = replace(kernel, "q0 = tl.program_id(0) // step * BLOCK_Q", "q0 = tile * BLOCK_Q")
    anchor = "    split = out is None or lse is None"
    source = replace(source, anchor, "    reader, extra = _rel_attention_kernel, ()\n" + anchor)
    grid = "        grid = (triton.cdiv(max_seqlen_q, block_q) * num_splits, num_kv_heads, num_reqs)"
    source = replace(source, grid, select + grid + "\n" + dispatch)
    source = replace(source, "    _rel_attention_kernel[grid](", "    reader[grid](")
    source = replace(source, "        GROUP=group,", "        *extra,\n        GROUP=group,")
    return source + "\n" + inspect.getsource(_flat_capacity) + PREFIX + "\n" + dense + kernel


def projection(source):
    source = replace(source, "    block_e = min(extent, 256)", """    # vllm-project/vllm#71396, adapted to Mini's fused prologue.
    tile = _projection_tile(num_tokens, num_q_heads, num_heads, head_dim, d_rel, extent)
    block_e = tile or min(extent, 256)""")
    anchor = "        QR_TOKENS=triton.cdiv(block_t, num_heads),"
    source = replace(source, anchor, anchor + """
        **({"matrix_instr_nonkdim": 16} if tile else {}),""")
    return source + "\n" + inspect.getsource(_projection_tile)


def changes(sources, arm):
    if arm not in ARMS:
        raise ValueError("Unknown Mini attention arm")
    backend.check_sources(sources, "mini-parity")
    result = {}
    if arm in ("flat", "combined", "mfma16", "kq"):
        result[ATTN] = flat_reader(sources[ATTN], arm)
    if arm in ("projection", "combined"):
        result[CONV] = projection(sources[CONV])
    for key, code in result.items():
        compile(code, key, "exec")
    return {"cdna2_inkling/" + key: code.encode() for key, code in result.items()}


def prepare(root, *, create=False):
    base = root / "control"
    control = read(base / "build.json")
    sites = {"control": verified_site(base / "site")}
    if control.get("diagnostic") != "mini-parity":
        raise ValueError("Expected a mini-parity control")
    sources = backend.read_tree(base / "site/cdna2_inkling")
    for arm in ARMS:
        dest = root / arm
        files = wheel_payload(base, changes(sources, arm))
        meta = dict(attention_arm=arm, parent=sites["control"], diagnostic_only=True,
                    attention_sha256=sha256(files["cdna2_inkling/" + ATTN]).hexdigest())
        if create:
            write_wheel(base, dest, files, **meta)
        sites[arm] = verified_site(dest / "site")
        build = read(dest / "build.json")
        if build != dict(control, **meta, site_hash=sites[arm], wheel_sha256=build["wheel_sha256"]):
            raise ValueError("Unexpected attention build record")
        with ZipFile(dest / build["wheel"]) as wheel:
            if sorted(wheel.namelist()) != sorted(files) or any(
                    wheel.read(k) != data or (dest / "site" / k).read_bytes() != data
                    for k, data in files.items()):
                raise ValueError("Unexpected attention wheel payload")
    return sites


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    print(prepare(args.root, create=not args.verify))

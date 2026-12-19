"""Build an isolated two/four-reader Mini BF16 wheel from a packed parent."""
import argparse
from pathlib import Path
from zipfile import ZipFile

from cdna2.fusion import replace
from cdna2.io import read, sha
from cdna2.runtime import verified_site
from scripts import mini_reader
from scripts.mi210.reader_sites import ATTN
from scripts.prefetch_variants import section
from scripts.prefill_stage import wheel_payload, write_wheel


def attention(source):
    # Preserve the stock program for unsupported shapes. The private path
    # within a group starts at the first unconsumed tile of this split.
    private = mini_reader.specialize(section(source, "_rel_attention_kernel"), specialize_pages=True)
    private = replace(private, "def _rel_attention_kernel(", "def _prefix_private(")
    private = replace(private, "    BLOCK_N: tl.constexpr,", "    BLOCK_N: tl.constexpr,\n    req, first_tile,")
    private = replace(private, "    req = tl.program_id(2)\n", "")
    private = replace(private, "    n_first = lo // BLOCK_N + split", "    n_first = first_tile")
    kernel = section(Path(__file__).with_name("mini_prefix_kernel.py").read_text(encoding="utf8"),
                     "_reader_prefix")
    grid = "        grid = (triton.cdiv(max_seqlen_q, block_q) * num_splits, num_kv_heads, num_reqs)"
    source = replace(source, "    split = out is None or lse is None",
                     "    reader = _rel_attention_kernel\n    split = out is None or lse is None")
    source = replace(source, grid, grid + """
        if (window == -1 and max_seqlen_q == 8 and num_reqs in (2, 4)
                and num_tokens == 8 * num_reqs and tiles >= 4096 and page == 32
                and group == 3 and head_dim == 128
                and q.dtype == key_cache.dtype == value_cache.dtype == bias.dtype == torch.bfloat16):
            reader = _reader_prefix
            block_q = 8
            block_m = 32 * num_reqs
            grid = (num_splits, num_kv_heads, 1)""")
    source = replace(source, "    _rel_attention_kernel[grid](", "    reader[grid](")
    anchor = "        num_warps=4 if block_m <= 64 else 8,"
    source = replace(source, anchor, """        num_warps=8 if reader is _reader_prefix or block_m > 64 else 4,
        **(dict(READERS=num_reqs, matrix_instr_nonkdim=16) if reader is _reader_prefix else {}),""")
    return source + "\n" + private + "\n" + kernel


def build(parent, dest):
    manifest = read(parent/"build.json")
    if (manifest.get("mini_dspark", {}).get("target") != "bf16"
            or verified_site(parent/"site") != manifest["site_hash"]
            or sha(parent/manifest["wheel"]) != manifest["wheel_sha256"]):
        raise ValueError("Expected an intact packed Mini BF16 parent")
    code = attention((parent/"site"/ATTN).read_text(encoding="utf8"))
    compile(code, ATTN, "exec")
    files = wheel_payload(parent, {ATTN: code.encode()})
    write_wheel(parent, dest, files, diagnostic_only=True, reader_arm="prefix")
    with ZipFile(dest/manifest["wheel"]) as wheel:
        if sorted(files) != sorted(wheel.namelist()) or any(
                wheel.read(k) != v or (dest/"site"/k).read_bytes() != v for k, v in files.items()):
            raise ValueError("Prefix reader wheel differs from its staged source")
    return verified_site(dest/"site")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("parent", type=Path)
    cli.add_argument("dest", type=Path)
    args = cli.parse_args()
    print(build(args.parent, args.dest))

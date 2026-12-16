"""Stage only the two Mini convolution files. Requires this checkout's controller."""
import argparse
from pathlib import Path
from zipfile import ZipFile

from cdna2 import backend
from cdna2.fusion import replace
from cdna2.io import read, sha
from cdna2.models import ROOT
from cdna2.runtime import verified_site
from scripts.prefill_stage import wheel_payload, write_wheel


def changes(source):
    owner = source["sconv.py"]
    init = "        super().__init__(hidden_size=hidden_size * tp_size, **kwargs)"
    owner = replace(owner, init, init + """

    def get_kv_cache_config(self, vllm_config):
        from cdna2.conv_tail import layer_config
        return layer_config(vllm_config, super().get_kv_cache_config(vllm_config))
""")
    # In stock vLLM physical block 0 is null. Negative slots are padding.
    # Suppress only writes. Real rows in null pages still compute all taps.
    kernel = replace(source["ops/sconv.py"], "tl.store(dst, cur, mask=tc_mask & valid[:, None])",
                     "tl.store(dst, cur, mask=tc_mask & (slot >= N)[:, None])")
    files = {"cdna2_inkling/sconv.py": owner, "cdna2_inkling/ops/sconv.py": kernel}
    for name, data in files.items():
        compile(data, name, "exec")
    return {key: value.encode() for key, value in files.items()}


def prepare(builds, *, create=False):
    control, dest = builds / "control", builds / "tail"
    base = verified_site(control / "site")
    manifest = read(control / "build.json")
    if manifest.get("diagnostic") != "mini-parity" or manifest.get("mini_fusion"):
        raise ValueError("Expected unfused Mini parity")
    source = backend.check_sources(backend.read_tree(control / "site/cdna2_inkling"), "mini-parity")
    files = wheel_payload(control, changes(source))
    meta = dict(control=base, manager=sha(ROOT / "cdna2/conv_tail.py"), validator=sha(ROOT / "cdna2/mini_kv.py"))
    if create:
        write_wheel(control, dest, files, conv_tail=meta)
    identity = verified_site(dest / "site")
    candidate = read(dest / "build.json")
    if candidate != dict(manifest, conv_tail=meta, site_hash=identity, wheel_sha256=candidate["wheel_sha256"]):
        raise ValueError("Changed tail build or manager")
    actual = {p.relative_to(dest / "site").as_posix() for p in (dest / "site").rglob("*")
              if p.is_file() and "__pycache__" not in p.parts}
    with ZipFile(dest / candidate["wheel"]) as wheel:
        if (actual != files.keys() or sorted(wheel.namelist()) != sorted(files)
                or any(wheel.read(k) != v or (dest / "site" / k).read_bytes() != v for k, v in files.items())):
            raise ValueError("Tail wheel and payload differ")
    return dict(control=base, tail=identity)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("builds", type=Path)
    cli.add_argument("--create", action="store_true")
    args = cli.parse_args()
    print(prepare(args.builds, create=args.create))

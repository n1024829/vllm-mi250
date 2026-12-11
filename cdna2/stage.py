"""Build the opt-in plugin without checking out, patching or compiling vLLM."""
import argparse
import ast
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from importlib import metadata
from pathlib import Path

from .io import save, sha
from .models import ROOT
from .runtime import runtime, site_hash

AMD = "vllm/models/inkling2/amd"


def inputs(directory, offline):
    lock = runtime()
    directory.mkdir(parents=True, exist_ok=True)
    project = lock["inkling_gitlab"].removesuffix(".git")
    base = f"{project}/-/raw/{lock['backend_revision']}/{lock['inkling_tree']}/patches/series"
    for name, expected in sorted(lock["backend_sources"].items()):
        path = directory / name
        if not path.exists() and not offline:
            with urllib.request.urlopen(f"{base}/{name}", timeout=45) as response:
                data = response.read(2 << 20)
            path.write_bytes(data)
        if not path.is_file() or sha(path) != expected:
            raise ValueError(f"Missing or incorrect SHA-256 for {path}")
        yield path.resolve()


def adapt_attention(source):
    # Replace only the two obsolete cache descriptors in the isolated backend.
    # Keep the original Triton source and line structure everywhere else.
    lines = source.splitlines(keepends=True)
    edits = {}
    owners = set()
    for node in ast.parse(source).body:
        if isinstance(node, ast.ImportFrom) and node.module == "vllm.v1.kv_cache_interface":
            edits[node.lineno] = (node.end_lineno, "from cdna2.cache import get_kv_cache_config\n")
        if isinstance(node, ast.ClassDef):
            for method in node.body:
                if isinstance(method, ast.FunctionDef) and method.name == "get_kv_cache_spec":
                    owners.add(node.name)
                    edits[method.lineno] = (method.end_lineno, "    get_kv_cache_config = get_kv_cache_config\n")
    if owners != {"Inkling2AttentionPassCache", "Inkling2Attention"} or len(edits) != 3:
        raise ValueError("AMD attention changed. Review the cache adapter before updating the lock.")
    for start, (end, replacement) in sorted(edits.items(), reverse=True):
        lines[start - 1:end] = [replacement]
    return "".join(lines)


def assemble(sources, destination):
    with tempfile.TemporaryDirectory() as tmp:
        # These files are distributed as diffs. Reconstruct only new AMD files
        # in an empty scratch repository. Never operate on an upstream checkout.
        subprocess.run(["git", "init", "-q"], cwd=tmp, check=True, timeout=15)
        for path in sources:
            subprocess.run(["git", "-c", "core.autocrlf=false", "apply", f"--include={AMD}/*", str(path)],
                           cwd=tmp, check=True, timeout=30)
        base = Path(tmp) / AMD
        for file in sorted(base.rglob("*.py")):
            if file.name in {"dspark.py", "quant_config.py"}:
                continue
            source = file.read_text(encoding="utf-8")
            source = source.replace("from ..configs import ", "from vllm.models.inkling2.configs import ")
            source = source.replace("from ..processing import ", "from vllm.models.inkling2.processing import ")
            source = source.replace("from .quant_config import ", "from cdna2.quant import ")
            source = source.replace("from vllm.models.inkling2.amd.ops.norm import ", "from .norm import ")
            if file == base / "attention.py":
                source = adapt_attention(source)
            if file == base / "model.py":
                # vLLM now pads cumulative sequence buffers by default.
                source = source.replace(
                    "        from vllm.model_executor.models.qwen2_5_vl import (\n"
                    "            _pad_cumulative_seqlens_buffer,\n        )\n\n", ""
                ).replace('            padding_logics={"cu_seqlens": _pad_cumulative_seqlens_buffer},\n', "")
            target = destination / file.relative_to(base)
            target.parent.mkdir(parents=True, exist_ok=True)
            compile(source, str(target), "exec")
            target.write_text(source, encoding="utf-8", newline="\n")
        for required in ("loop.py", "model.py", "attention.py", "ops/cdna2.py"):
            if not (destination / required).is_file():
                raise ValueError(f"Missing backend file {required}")


def inspect_site(site):
    expected = {"__init__", "attention", "loop", "model", "moe", "sconv", "vision"}
    expected.update("ops/" + name for name in (
        "__init__", "activation", "attention", "attn_res", "cdna2", "linear", "loop", "moe",
        "mxfp8", "norm", "sconv", "triton_bmm", "vision"))
    backend = site / "cdna2_inkling"
    actual = {p.relative_to(backend).as_posix() for p in backend.rglob("*") if p.is_file()}
    if actual != {name + ".py" for name in expected}:
        raise ValueError("Unexpected AMD backend contents")
    for child in site.iterdir():
        if child.name not in ("cdna2", "cdna2_inkling") and not child.name.endswith(".dist-info"):
            raise ValueError(f"Unexpected wheel package {child.name}")
    plugins = [(ep.name, ep.value) for dist in metadata.distributions(path=[str(site)])
               for ep in dist.entry_points if ep.group == "vllm.general_plugins"]
    if plugins != [("cdna2", "cdna2.plugin:register")]:
        raise ValueError("Invalid plugin discovery metadata")
    return sorted(actual)


def build(directory, source_dir, offline=False):
    directory.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        project = Path(tmp) / "project"
        project.mkdir()
        shutil.copy2(ROOT / "pyproject.toml", project)
        shutil.copytree(ROOT / "cdna2", project / "cdna2",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        assemble(inputs(source_dir, offline), project / "cdna2_inkling")
        if shutil.which("uv"):
            command = ["uv", "build", "--quiet", "--wheel", "--out-dir", tmp]
            if offline:
                command.append("--offline")
        else:
            command = [sys.executable, "-m", "pip", "wheel", "--no-deps", "-w", tmp, "."]
            if offline:
                command += ["--no-index", "--no-build-isolation"]
        subprocess.run(command, cwd=project, check=True, timeout=180,
                       env=dict(os.environ, SOURCE_DATE_EPOCH="315532800"))
        wheel, = Path(tmp).glob("*.whl")
        site = Path(tmp) / "site"
        with zipfile.ZipFile(wheel) as archive:
            archive.extractall(site)
        backend_files = inspect_site(site)
        fingerprint = site_hash(site)
        # Never overwrite a plugin that may be in use by a running campaign.
        target = directory / "site"
        if target.exists():
            if site_hash(target) != fingerprint:
                raise ValueError("Plugin site differs. Stage the new build in a fresh --output directory.")
        else:
            site.rename(target)
        shutil.copy2(wheel, directory / wheel.name)
        save(directory / "build.json", {"runtime": runtime(), "site_hash": fingerprint,
                                        "backend_files": backend_files,
                                        "wheel": wheel.name, "wheel_sha256": sha(wheel)})
        return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("staging/plugin"))
    parser.add_argument("--sources", type=Path, default=Path("staging/adapter-input"))
    parser.add_argument("--offline", action="store_true", help="Use only cached sources and build tools")
    args = parser.parse_args()
    print(build(args.output.resolve(), args.sources.resolve(), args.offline))


if __name__ == "__main__":
    main()

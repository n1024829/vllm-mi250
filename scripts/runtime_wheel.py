"""Run the pinned CPU tier only after matching the selected installation to the source and wheel."""

import argparse
import hashlib
import os
import sys
from importlib.util import find_spec
from pathlib import Path
from zipfile import ZipFile

PACKAGE = "vllm_cdna2"


def inventory(root):
    files = {}
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError("Unexpected package symlink")
        if path.is_file():
            files[path.relative_to(root).as_posix()] = path
    if "__init__.py" not in files or "data/runtime.lock.json" not in files:
        raise ValueError("Incomplete package")
    return files


def verify(source, installed, wheel, expected):
    """Compare trusted, read-only inputs. A digest alone cannot detect import shadowing."""
    if installed.resolve() == source.resolve():
        raise ValueError("Source tree selected instead of installed wheel")
    with wheel.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError("Wrong wheel digest")
        original = inventory(source)
        selected = inventory(installed)
        with ZipFile(stream) as archive:
            prefix = PACKAGE + "/"
            members = [
                name.removeprefix(prefix)
                for name in archive.namelist()
                if name.startswith(prefix) and not name.endswith("/")
            ]
            if (
                len(members) != len(set(members))
                or set(members) != original.keys()
                or original.keys() != selected.keys()
            ):
                raise ValueError("Package file sets differ or wheel contains duplicates")
            for name in members:
                data = archive.read(prefix + name)
                if data != original[name].read_bytes() or data != selected[name].read_bytes():
                    raise ValueError("Package bytes differ")
    return len(members)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("sha256")
    args = parser.parse_args()
    if os.getenv("VLLM_TARGET_DEVICE") != "cpu" or os.getenv("VLLM_CDNA2_ENABLE") != "0":
        parser.error("Require CPU settings at interpreter startup")
    if os.getenv("PYTEST_ADDOPTS") or os.getenv("PYTEST_PLUGINS"):
        parser.error("Unexpected pytest overrides")
    if PACKAGE in sys.modules:
        parser.error("Package loaded before validation")
    sys.path.insert(0, str(Path.cwd()))
    spec = find_spec(PACKAGE)
    if not spec or not spec.origin or Path(spec.origin).name != "__init__.py":
        parser.error("Missing installed package")
    installed = Path(spec.origin).parent
    count = verify(Path("src") / PACKAGE, installed, args.wheel, args.sha256)

    import vllm_cdna2
    from vllm_cdna2.runtime import check_version

    if Path(vllm_cdna2.__file__).resolve() != (installed / "__init__.py").resolve():
        parser.error("Package selection changed")
    check_version()

    import pytest

    status = pytest.main(["-p", "no:cacheprovider", "--tier", "runtime_cpu", "tests/runtime_cpu"])
    if status:
        raise SystemExit(status)
    print(f"runtime_cpu passed: {count} package files, wheel sha256 {args.sha256}")


if __name__ == "__main__":
    main()

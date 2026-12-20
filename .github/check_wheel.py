"""Enforce the root notices and CPU-only base install on release artifacts."""

import tarfile
from email.parser import BytesParser
from pathlib import Path
from zipfile import ZipFile

(wheel,) = Path("dist").glob("vllm_cdna2-*.whl")
(sdist,) = Path("dist").glob("vllm_cdna2-*.tar.gz")
with ZipFile(wheel) as package, tarfile.open(sdist) as source:
    (metadata,) = (n for n in package.namelist() if n.endswith(".dist-info/METADATA"))
    info = BytesParser().parsebytes(package.read(metadata))
    assert info["License-Expression"] == "Apache-2.0"
    assert all("extra ==" in requirement for requirement in info.get_all("Requires-Dist", []))
    for name in ("LICENSE", "NOTICE", "THIRD_PARTY.md"):
        assert name in info.get_all("License-File")
        expected = Path(name).read_bytes().replace(b"\r\n", b"\n")
        assert (
            package.read(metadata.removesuffix("METADATA") + "licenses/" + name).replace(b"\r\n", b"\n")
            == expected
        )
        assert (
            source.extractfile(sdist.name.removesuffix(".tar.gz") + "/" + name).read().replace(b"\r\n", b"\n")
            == expected
        )
    for path in Path("src/vllm_cdna2").rglob("*"):
        if path.suffix in (".py", ".json", ".txt"):
            assert path.relative_to("src").as_posix() in package.namelist(), path

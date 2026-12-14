"""Read the maintained plugin sources and verify the selected profile."""
from .io import digest, read
from .models import DATA, ROOT

STOCK = ROOT / "plugin/cdna2_inkling"
MINI_PARITY = ROOT / "plugin/profiles/mini_parity"


def check_sources(sources, profile):
    locks = read(DATA / "backend.lock.json")
    expected = locks[profile]
    if profile == "mini-parity":
        expected = {**locks["measured"], **expected}
    found = {name: digest(source) for name, source in sources.items()}
    drift = sorted(k for k in expected.keys() | found.keys() if expected.get(k) != found.get(k))
    if drift:
        raise ValueError(f"Review {profile} backend source drift in {drift}")
    return sources


def read_tree(root):
    sources = {}
    for path in sorted(root.rglob("*.py")):
        if path.is_symlink():
            raise ValueError(f"Unexpected backend symlink: {path}")
        sources[path.relative_to(root).as_posix()] = path.read_text(encoding="utf-8")
    return sources


def stock_sources():
    return check_sources(read_tree(STOCK), "stock")


def select_mini_parity(sources):
    """Keep the measured profile intact and select only the parity attention module."""
    check_sources(sources, "measured")
    parity = read_tree(MINI_PARITY)
    if set(parity) != {"ops/attention.py"}:
        raise ValueError("Expected only the Mini parity attention module")
    return check_sources({**sources, **parity}, "mini-parity")


def stock_module(root, name):
    """Check one unchanged module in a tuned plugin."""
    path = root / name
    if path.is_symlink():
        raise ValueError(f"Unexpected backend symlink: {path}")
    source = path.read_text(encoding="utf-8")
    if digest(source) != read(DATA / "backend.lock.json")["stock"][name]:
        raise ValueError(f"Review stock backend source drift in {name}")
    return source

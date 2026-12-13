"""No optional dependencies. Exercise the staged Python dispatch with launch spies."""
import ast
import math
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from cdna2 import fusion, stage
from cdna2.io import read
from cdna2.models import ROOT


@pytest.fixture(scope="module")
def parity(tmp_path_factory):
    backend = tmp_path_factory.mktemp("base")
    stage.assemble(backend, 2, "lut-32x128+lut-32x64",
                   read(ROOT / "scripts/mini-mi210-linear.json"), 3)
    stage.apply_mini_parity(backend)
    return stage.check_tree(backend, "mini-parity")


def test_only_locked_sources(parity, tmp_path):
    for variant in fusion.VARIANTS:
        sources = fusion.adapt(parity, variant)
        assert set(sources) == {"moe.py", "ops/cdna2.py"}
        stage.check_router(parity["model.py"], sources["moe.py"])
        for name, text in sources.items():
            compile(text, name, "exec")
        for func in ("_quantize_rows", "_grouped_mm", "_rn_div"):
            def body(text):
                return next(ast.dump(n) for n in ast.parse(text).body if getattr(n, "name", None) == func)
            assert body(sources[fusion.OPS]) == body(parity[fusion.OPS])
        assert ("def _mini_prepare" in sources[fusion.OPS]) == (variant == "A")
        assert ("fusion.combine(" in sources["moe.py"]) == (variant == "B")
    assert "fusion" not in parity[fusion.OPS].replace("enable_fp_fusion", "")
    with pytest.raises(ValueError):
        fusion.adapt(parity, "A+B")
    with pytest.raises(ValueError):
        stage.build(tmp_path, mini_fusion="A")
    with pytest.raises(ValueError):
        fusion.install(tmp_path, "A")


class Tensor:
    device = "cuda:0"
    is_cuda = True

    def __init__(self, shape, dtype="bfloat16", contiguous=True):
        self.shape, self.dtype, self.dense = shape, dtype, contiguous
        self.padded = False

    def is_contiguous(self):
        return self.dense

    def numel(self):
        return math.prod(self.shape)

    def new_empty(self, shape, dtype=None):
        return Tensor((shape,) if isinstance(shape, int) else shape, dtype or self.dtype)

    new_zeros = new_empty

    def view(self, *shape):
        return self if isinstance(shape[0], str) else Tensor(shape, self.dtype)

    def __getitem__(self, key):
        return Tensor((self.shape[0], len(range(self.shape[1])[key[1]])), self.dtype)

    def masked_fill_(self, mask, value):
        assert value == 0
        self.padded = True

    def sum(self, dim, dtype):
        assert dim == 1 and dtype == "float32"
        return Tensor((self.shape[0], self.shape[2]), dtype)

    def to(self, dtype):
        return Tensor(self.shape, dtype)

    def bfloat16(self):
        return self.to("bfloat16")

    def float(self):
        return self.to("float32")

    def gather(self, dim, ids):
        return Tensor(ids.shape, self.dtype)

    def noop(self, *a):
        return self

    contiguous = sigmoid = tanh = int = reshape = softmax = __truediv__ = __mul__ = __rmul__ = __add__ = noop


def layout(nv):
    exp = NS(ep_size=1, ep_rank=0, num_experts=128, intermediate_size=1152, gate_cap=4, up_cap=25)
    for name, k in (("w13", 2304), ("w2", 1152)):
        setattr(exp, name + "_weight", Tensor((128, 2304, k // (2 if nv else 1)), "uint8" if nv else "float8"))
        setattr(exp, name + "_weight_scale", Tensor((128, 2304, k // (16 if nv else 32)),
                                                     "float8" if nv else "uint8"))
        if nv:
            setattr(exp, name + "_weight_amax", Tensor((128,), "float32"))
            setattr(exp, name + "_weight_outer_scale_denominator", Tensor((1,), "float32"))
    return exp


def dispatch(sources, helpers, nv, enabled=True, fallback=None):
    calls = []

    class Launch:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            def call(*args, **kwargs):
                calls.append(self.name)
                assert kwargs["enable_fp_fusion"] is False
                if self.name == "_grouped_mm":
                    assert args[0].dtype == ("float16" if nv else "bfloat16")
                    assert args[3].shape == (args[0].shape[0],)
                    assert kwargs["num_warps"] == 2 and kwargs["LOADER"] == 2
                    assert args[13] == (8 if len([n for n in calls if n == self.name]) == 1 else 1)
            return call

    torch = NS(**{k: k for k in ("uint8", "bfloat16", "float32", "float16", "int32")}, Tensor=Tensor,
               float8_e4m3fn="float8", empty_like=lambda t, dtype=None: Tensor(t.shape, dtype or t.dtype),
               argsort=lambda x, **k: x, nn=NS(functional=NS(logsigmoid=lambda x: x)))
    ns = dict(torch=torch, triton=NS(next_power_of_2=lambda x: 2**(x-1).bit_length()),
              envs=NS(VLLM_MOE_SKIP_PADDING=True), is_forward_context_available=lambda: True,
              get_forward_context=lambda: NS(is_padding=Tensor((2,))),
              linear_k_groups=lambda x, w: Tensor((2, 128), "float32"),
              moe_align_block_size=lambda *a, **kw: (None, Tensor((128,)), None),
              tensor_model_parallel_all_reduce=lambda x: x)
    for text in (helpers, sources[fusion.OPS]):
        tree = ast.parse(text)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.decorator_list:
                ns[node.name] = Launch(node.name)
        tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and not n.decorator_list]
        exec(compile(tree, "<staged>", "exec"), ns)
    ns["cdna2"] = NS(**ns, fusion=NS(**ns))
    cls = next(c for c in ast.parse(sources["moe.py"]).body if getattr(c, "name", "") == "Cdna2MoE")
    forward = next(f for f in cls.body if getattr(f, "name", "") == "forward")
    exec(compile(ast.Module([forward], []), "<staged>", "exec"), ns)
    layer = NS(gate=NS(topk=8, weight=Tensor((128, 2304)), bias=None, route_scale=8),
               routing_captures=[NS(capture_fn=None)], experts=layout(nv), expert_map=None, _mini_fusion=enabled, _mini_table=Tensor((2, 65536), "float32"))
    if fallback:
        fallback(layer.experts)
    result = ns["forward"](layer, Tensor((2, 2304)))
    assert result.padded and result.shape == (2, 2304) and result.dtype == "bfloat16"
    return calls


def check_dispatch(sources, helpers, nv, variant):
    q, mm = "_quantize_rows", "_grouped_mm"
    control = [q, mm, q, mm]
    expected = {"control": control, "A": [q, mm, "_mini_prepare", mm],
                "activation": [q, mm, "_mini_activate", q, mm], "B": control + ["_mini_sum8"]}
    assert dispatch(sources, helpers, nv) == expected[variant]
    assert dispatch(sources, helpers, nv, enabled=False) == control
    for bad in (lambda e: setattr(e, "ep_size", 2), lambda e: setattr(e, "gate_cap", 0),
                lambda e: setattr(e, "intermediate_size", 1024), lambda e: setattr(e.w2_weight, "dtype", "other"),
                lambda e: setattr(e.w2_weight_scale, "dense", False)):
        assert dispatch(sources, helpers, nv, fallback=bad) == control


@pytest.mark.parametrize("nv", [True, False])
@pytest.mark.parametrize("variant", ["control", *fusion.VARIANTS])
def test_dispatch(parity, nv, variant):
    sources = parity if variant == "control" else fusion.adapt(parity, variant)
    helpers = (ROOT / "cdna2/fusion_ops.py").read_text()
    check_dispatch(sources, helpers, nv, variant)
    if variant == "A":
        with pytest.raises(AssertionError):
            check_dispatch(parity, helpers, nv, variant)


def test_64bit_offsets(parity):
    sources = fusion.adapt(parity, "A")
    helpers = (ROOT / "cdna2/fusion_ops.py").read_text()
    for text, func in ((helpers, "_mini_sum8"), (helpers, "_mini_activate"),
                       (sources[fusion.OPS], "_mini_prepare")):
        body = next(n for n in ast.parse(text).body if getattr(n, "name", "") == func)
        assert ast.unparse(body.body[0].value) == "tl.program_id(0).to(tl.int64)"
    token = 2**31 // (8 * 2304) + 1
    assert token * 8 * 2304 > 2**31


@pytest.mark.parametrize("opts", [
    ["--profile", "mini-parity", "--mini-fusion", "A", "--mini-fusion", "B"],
    ["--profile", "measured", "--mini-fusion", "B"],
    ["--mini-fusion", "A"],
])
def test_invalid_combination(monkeypatch, opts, tmp_path):
    import sys
    monkeypatch.setattr(sys, "argv", ["stage", "--output", str(tmp_path), *opts])
    with pytest.raises(SystemExit) as exc:
        stage.main()
    assert exc.value.code == 2 and not list(tmp_path.iterdir())


def test_package_and_rollback(tmp_path, parity):
    # Explicit extra rehearsal on extracted wheels, no toolchain required
    # for the basic tier.
    import os
    import shutil
    from cdna2.io import save
    assert "MINI_FUSION" not in parity[fusion.OPS]
    if "MINI_FUSION_BUILDS" in os.environ:
        builds = Path(os.environ["MINI_FUSION_BUILDS"])
        for arm in ("control", *fusion.VARIANTS, "control"):
            site = builds / arm / "site"
            fusion.verify(site, arm, builds / "control/site")
            sources = {k: (site / "cdna2_inkling" / k).read_text() for k in fusion.CHANGES}
            for nv in (False, True):
                check_dispatch(sources, (site / "cdna2/fusion_ops.py").read_text(), nv, arm)
        with pytest.raises(ValueError):
            fusion.verify(builds / "A/site", "B", builds / "control/site")
        stale = tmp_path / "stale"
        shutil.copytree(builds / "A", stale)
        with pytest.raises(ValueError, match="fresh"):
            stage.build(stale, True, mini_parity=True, mini_fusion="A")
        build = read(stale / "build.json")
        build["mini_decode_waves"] = 4
        save(stale / "build.json", build)
        with pytest.raises(ValueError, match="profile"):
            fusion.verify(stale / "site", "A", builds / "control/site")
        (stale / "site/cdna2_inkling/moe.py").write_text("# stale")
        with pytest.raises(ValueError, match="manifest"):
            fusion.verify(stale / "site", "A", builds / "control/site")


@pytest.mark.parametrize("arm", ["A", "B"])
def test_no_launch_rehearsal(tmp_path, arm, monkeypatch):
    from cdna2 import serve
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from fusion_dry import rehearse
    monkeypatch.setattr(serve, "serving", lambda *a, **kw: pytest.fail("live serving in CPU rehearsal"))
    report = rehearse(tmp_path / arm, arm, ["1"*64, "2"*64])
    assert report["synthetic"] and not report["qualified"]
    assert len(report["rejected"]) >= 32
    assert "operand differs across sites" in report["rejected"]["changed operand"]
    assert "stale replay" in report["rejected"]["stale graph"]
    assert "HBM coverage" in report["rejected"]["HBM cut short"]
    assert report["simulated_result"]["pairs"] == 10
    assert report["simulated_result"]["identical_warmups"] == 6


def test_changed_gate_invalidates_both_sites(tmp_path, monkeypatch):
    from cdna2.io import save
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from fusion_bench import binding, check_binding

    reference, path = tmp_path / "scores", tmp_path / "binding.json"
    reference.write_bytes(b"synthetic")
    identities = ["1"*64, "2"*64]
    expected = binding("A", identities, reference)
    save(path, expected)
    check_binding(path, expected)
    with pytest.raises(ValueError, match="pair"):
        check_binding(path, binding("B", identities, reference))
    with pytest.raises(ValueError, match="sites"):
        check_binding(path, binding("A", identities[::-1], reference))
    reference.write_bytes(b"replacement")
    with pytest.raises(ValueError, match="reference"):
        check_binding(path, binding("A", identities, reference))
    for key in ("tests/tiers/model/api_requests.json", "tests/tiers/model/test_serving.py",
                "scripts/fusion-hardware.sh", "scripts/fusion_bench.py"):
        other = read(path)
        other["sources"][key] = "0"*64
        with pytest.raises(ValueError, match=key):
            check_binding(path, other)

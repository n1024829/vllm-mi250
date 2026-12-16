"""Isolated Mini target wheel. Speculate on cache contents only, never on the actual router."""

from zipfile import ZipFile

from cdna2 import fusion, stage
from cdna2.io import read, sha
from cdna2.runtime import verified_site
from scripts import prefill_stage
from scripts.dspark_pair import require

# Core visits 6..17, 18..29, 30..41. Each layer has its own previous-pass buffer.
TABLE = {"predictive": {f"w13-{v}": 2 for v in range(18, 42)}}
KERNEL = """
@triton.jit
def _touch_w13(Previous, W, S, Scratch, PICKS: tl.constexpr):
    # Touch only the first K=128 fragment, including scales. One program per
    # 32 output rows. Skip duplicate predictions across the verifier group.
    p = tl.program_id(0)
    block = tl.program_id(1)
    e = tl.load(Previous + p)
    earlier = tl.arange(0, PICKS)
    seen = tl.load(Previous + earlier)
    duplicates = tl.sum(((seen == e) & (earlier < p)).to(tl.int32), axis=0)
    if (e < 0) | (e >= 128) | (duplicates > 0):
        return
    rows = e * 2304 + block * 32 + tl.arange(0, 32)
    w = tl.load(W + rows[:, None] * 1152 + tl.arange(0, 64)[None, :])
    s = tl.load(S + rows[:, None] * 144 + tl.arange(0, 8)[None, :])
    # Keep reads observable without touching model data or returning predictions to the host.
    check = tl.sum(w.to(tl.int32), axis=1) + tl.sum(s.to(tl.int32), axis=1)
    tl.store(Scratch + p * 72 + block, tl.sum(check, axis=0))
"""

DISPATCH = """
from cdna2.verifier_dispatch import Dispatch, _active


class _Predictive(Dispatch):
    def before_gate(self, moe, tokens, pass_idx):
        if not moe._predict_enabled or tokens != _active.get() or tokens not in (8, 16):
            return False
        if pass_idx in (1, 2):
            exp = moe.experts
            _touch_w13[(tokens*2, 72)](
                moe._prior, exp.w13_weight, exp.w13_weight_scale.view(torch.uint8), moe._touch,
                PICKS=tokens*2, num_warps=2, num_stages=1)
            self.seen.add("predictive/w13-" + str(moe.routing_captures[pass_idx].layer_id))
        return pass_idx in (0, 1)


verifier_launches = _Predictive(TABLE_VALUE)
"""

INIT = """
        self._predict_enabled = (nvfp4 and len(visit_ids) == 3 and experts.ep_size == 1 and
                                 tuple(experts.w13_weight.shape) == (128, 2304, 1152) and
                                 tuple(experts.w13_weight_scale.shape) == (128, 2304, 144))
        if self._predict_enabled:
            self.register_buffer("_prior", torch.full((16, 2), -1, dtype=torch.int32), persistent=False)
            self.register_buffer("_touch", torch.empty((32, 72), dtype=torch.int32), persistent=False)
"""


def adapt(control):
    replace = fusion.replace
    loop = control["loop.py"]
    anchor = "        num_tokens, hidden = inputs_embeds.shape"
    loop = replace(
        loop,
        anchor,
        """        from .ops.cdna2 import verifier_launches
        with verifier_launches.target(inputs_embeds.shape[0]):
            return self._predict_forward(positions, inputs_embeds)

    def _predict_forward(self, positions, inputs_embeds):
"""
        + anchor,
    )
    moe = control["moe.py"]
    init = "        ids = torch.arange(config.n_routed_experts, dtype=torch.int32)"
    moe = replace(moe, init, INIT + init)
    anchor = "        gate, exp = self.gate, self.experts"
    moe = replace(
        moe,
        anchor,
        anchor
        + """
        remember = cdna2.verifier_launches.before_gate(self, x.shape[0], pass_idx)""",
    )
    anchor = "        )[:, : gate.topk].contiguous()"
    moe = replace(
        moe,
        anchor,
        anchor
        + """
        if remember:
            self._prior[:x.shape[0]].copy_(ids[:, :2])""",
    )
    stage.check_router(control["model.py"], moe)
    changed = {
        "ops/cdna2.py": control["ops/cdna2.py"]
        + "\n"
        + KERNEL
        + DISPATCH.replace("TABLE_VALUE", repr(TABLE)),
        "loop.py": loop,
        "moe.py": moe,
    }
    for key, src in changed.items():
        compile(src, key, "exec")
    return changed


def build(parent, dest):
    original = verified_site(parent / "site")
    control = stage.check_tree(parent / "site/cdna2_inkling", "mini-parity")
    changes = {"cdna2_inkling/" + k: v.encode() for k, v in adapt(control).items()}
    payload = prefill_stage.wheel_payload(parent, changes)
    if not dest.exists():
        prefill_stage.write_wheel(parent, dest, payload, predictive=dict(parent=original, table=TABLE))
    identity = verified_site(dest / "site")
    meta = read(dest / "build.json")
    require(
        meta["predictive"] == dict(parent=original, table=TABLE) and identity != original,
        "Wrong prediction parent",
    )
    wheel = dest / meta["wheel"]
    require(sha(wheel) == meta["wheel_sha256"], "Prediction wheel changed")
    with ZipFile(wheel) as archive:
        require(
            sorted(archive.namelist()) == sorted(payload)
            and all(archive.read(k) == (dest / "site" / k).read_bytes() == v for k, v in payload.items()),
            "Unexpected prediction wheel content",
        )
    return identity

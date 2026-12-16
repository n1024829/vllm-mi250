"""Bound prompt scores from a local callback and rehearse with a synthetic BF16 cache."""
import argparse
from pathlib import Path

from cdna2.io import digest, save
from scripts import cpu_context as ctx


def turn(inputs, case):
    branch = inputs["branches"][case]
    return inputs["history"] + branch["suffix"] + branch["targets"]


def collect(manifest, inputs, site, engine):
    """Adapter for a private single-sequence collector, with no server entry point.

    The callback returns observed IDs, hit count and at most 255 target rows.
    Never request a full-prefix logit matrix or accept a score for another token.
    """
    arm = manifest["sites"][site]
    capture = dict(engine.metadata(), site=site, turns=[])
    for step in arm["turns"]:
        case = step["case"]
        ids = turn(inputs, case)
        count = len(ids) - ctx.FIRST
        ctx.need(0 < count < 256 and digest(ids) == manifest["cases"][case]["input_sha256"],
                 "unbound score request")
        reset = engine.reset() if step["reset_required"] else None
        ctx.need(reset is (True if step["reset_required"] else None), "cache reset failed")
        raw = engine.score(ids.copy(), dict(manifest["score"]), count)
        ctx.need(raw["ids"] == ids and len(raw["scores"]) == len(raw["targets"]) == count,
                 "wrong prefix or score count")
        rows = ctx.capture_rows(raw["ids"], raw["start"], raw["targets"], raw["scores"])
        capture["turns"].append(dict(case=case, phase=step["phase"], step=step["step"],
            reset_success=reset, cached_tokens=raw["hits"], input_tokens=len(raw["ids"]),
            input_sha256=digest(raw["ids"]), rows=rows))
    ctx.validate_site(manifest, site, capture)
    return capture


class Synthetic:
    def __init__(self, manifest, site):
        self.manifest, self.site = manifest, site
        self.profile = manifest["sites"][site]["effective"]
        self.align = self.profile["alignment"]
        self.reset()

    def metadata(self):
        return dict(synthetic=True, build_sha256=self.manifest["builds"][self.site],
                    start_sha256=digest(["simulation", self.site]), effective=self.profile.copy(),
                    score=self.manifest["score"].copy(), cache=dict(enable_prefix_caching=True,
                    prefix_cache_retention_interval=ctx.INTERVAL, block_size=32,
                    effective_attention_block_size=self.align, cache_hit_alignment_tokens=self.align,
                    kv_cache_size_tokens=ctx.long_cache.CONTEXT))

    def reset(self):
        self.prefixes = set()
        return True

    def score(self, ids, settings, limit):
        history, full = digest(ids[:ctx.HISTORY]), digest(ids[:ctx.FIRST])
        hits = 0
        if history in self.prefixes:
            hits = (ctx.FIRST-1)//self.align*self.align if full in self.prefixes else ctx.HISTORY
        self.prefixes.update((history, full))
        targets = ids[ctx.FIRST:]
        ctx.need(len(targets) == limit, "unbounded scores")
        return dict(ids=ids.copy(), hits=hits, start=settings["prompt_logprob_start"],
                    targets=[[t] for t in targets], scores=[[-(i+1)/8] for i in range(limit)])


def rehearse():
    inputs = dict(history=[42]*ctx.HISTORY, branches={
        k:dict(suffix=[i]*ctx.SUFFIX, targets=[1, 2, 3]) for i,k in enumerate(ctx.long_cache.NEEDLES, 1)})
    manifest = ctx.plan(inputs, 4096, "a"*64, "b"*64, profiles=("bf16-32","bf16-64"))
    evidence = dict(synthetic=True, execution_authorized=False, manifest_sha256=digest(manifest), captures=[])
    for site in ctx.SITES:
        sim = Synthetic(manifest, site)
        ids = turn(inputs, "amber")[:ctx.FIRST+1]
        cold, warm = [sim.score(ids, manifest["score"], 1) for _ in range(2)]
        assert cold["hits"] == 0 and warm["hits"] == (ctx.FIRST-1)//sim.align*sim.align
        assert ctx.capture_rows(ids, cold["start"], cold["targets"], cold["scores"]) == ctx.capture_rows(
            ids, warm["start"], warm["targets"], warm["scores"])
        sim.prefixes.remove(digest(ids[:ctx.FIRST]))
        assert sim.score(ids, manifest["score"], 1)["hits"] == ctx.HISTORY
        capture = collect(manifest, inputs, site, sim)
        evidence["captures"].append(capture)
    return manifest, evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    ctx.need(not args.output.exists(), "choose a new output")
    m, e = rehearse()
    clean = ctx.compare(m, e)
    e["captures"][1]["turns"][3]["rows"][1]["logprob"] -= .125
    save(args.output, dict(synthetic=True, execution_authorized=False, manifest=m, clean=clean,
                           injected=ctx.compare(m,e)))

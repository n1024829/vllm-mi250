"""One supervised benchmark step at a time. No provisioning or queue integration."""
import argparse
import math
import os
from pathlib import Path
import signal
import time

from cdna2 import dspark
from cdna2.io import digest, read, save, sha
from cdna2.models import checkpoint_check
from cdna2.precision import expert_formats
from cdna2.runtime import check_version
from scripts import mini_dspark_bench as bench, mini_load as load, mini_wave64_bench as micro
from scripts.dspark_pair import require
from scripts.mini_load_device import LoadDevice, deadline
from scripts.mini_study import INPUTS, RESERVE
from scripts.mini_wave64_sites import ARMS, marks

MICRO_LIMIT = 15 * 60


class RouterDevice(LoadDevice):
    def check_dispatch(self, out, cfg, *, final=False):
        # Reuse the packed verifier evidence channel, including the baseline's
        # original projection table. The extra marks refer only to router capture.
        bench.check(out, cfg, self.formats, prefill_keys=marks(cfg["router"]))


def load_micro(path, manifest):
    result = read(path/"micro.json")
    require(not (path/"failure.json").exists() and sha(path/"micro.json") == read(path/"receipt.json")["micro"],
            "Unverified timing run")
    micro.audit(result, manifest)
    return result


def supervised(out, *, end, manifest, arm, order=None, inputs=None, timing=None):
    from scripts.mini_wave64_package import verify
    require(os.name == "posix" and os.environ.get("ROCR_VISIBLE_DEVICES") == "0"
            and not out.exists() and math.isfinite(end), "Wrong device environment, deadline or destination")
    now = time.time()
    if arm == "micro":
        require(order is None and inputs is None and timing is None and end-now >= RESERVE+MICRO_LIMIT,
                "Microbenchmark requires its own invocation and time budget")
        cutoff = now+MICRO_LIMIT
    else:
        require(arm in ARMS and order in (0, 1) and inputs and timing, "Expected a matched serving launch")
        cutoff = deadline(end, now)
    plan = verify(manifest)
    check_version()
    import triton
    micro.check_compiler(triton)
    require(time.time() < cutoff, "Expired preflight")
    try:
        if arm == "micro":
            out.mkdir(parents=True)
            os.environ.update(TRITON_CACHE_DIR=str(out.resolve()/"triton"), VLLM_PLUGINS="",
                              HF_HUB_OFFLINE="1", VLLM_NO_USAGE_STATS="1")
            # This process owns no server. Expire even if a device call stalls.
            signal.setitimer(signal.ITIMER_REAL, max(.001, cutoff-time.time()))
            try:
                result = micro.bench(manifest, Path(plan["servers"]["bf16"]["site"]))
                save(out/"micro.json", result)
                save(out/"receipt.json", dict(micro=sha(out/"micro.json")))
                return result
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
        load_micro(timing, manifest)
        data = read(inputs)
        require(digest(data) == INPUTS and not checkpoint_check(Path("/model"), hash_weights=True)
                and dspark.verify_draft(Path("/mtp")) == plan["draft"], "Wrong serving inputs")
        cfg = plan["servers"][arm]
        driver = RouterDevice(data, {})
        driver.formats = expert_formats(read(Path("/model/hf_quant_config.json")), 24)
        jobs = load.matrix("bf16", order)
        require(time.time() < cutoff, "Expired input verification")
        with driver.limit(cutoff):
            result = driver.launch(cfg, out, jobs, False, False)
            result.update(manifest=manifest, arm=arm, order=order, synthetic=False,
                          micro=sha(timing/"micro.json"), marks=marks(arm))
            save(out/"summary.json", result)
            save(out/"receipt.json", dict(summary=sha(out/"summary.json"), pairs=sha(out/"pairs.private.json")))
            return result
    except BaseException as error:
        if out.is_dir():
            save(out/"failure.json", dict(status="failed", arm=arm, error=type(error).__name__))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("micro", *ARMS))
    parser.add_argument("out", type=Path)
    parser.add_argument("--end", required=True, type=int, help="Supervisor UTC epoch deadline")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--order", type=int, choices=(0, 1))
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--timing", type=Path)
    print(supervised(**vars(parser.parse_args()))["status"])

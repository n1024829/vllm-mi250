"""Offline study rehearsal. All streams, timing, cache hits and worker evidence are synthetic."""
import argparse
from collections import Counter
from contextlib import nullcontext
import json
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

from cdna2 import dspark, dspark_observe as obs, mini_kv_dspark as joint
from cdna2.io import canonical, digest, read, save
from cdna2.mini_frames import END, EOS, MODEL, TEXT
from cdna2.runtime import runtime
from scripts import mini_dspark_bench as bench
from scripts.dspark_pair import require
from scripts.mini_dspark_bench import batch as stream_batch
from scripts.mini_study import Study
from scripts.mini_study_cases import exercise
from scripts.mini_study_driver import Protocol, recovery
from scripts.mini_study_package import verified_plan


def fake_recovery(out, long, fail=False):
    def greedy(prompts, *, max_tokens=16):
        return [dict(prompt_token_ids=ids, token_ids=[3 if fail and max_tokens == 9 else 2]*max_tokens,
                     logprobs=[-.25]*max_tokens) for ids in prompts]
    with patch("cdna2.serve.greedy_batch", greedy), patch("cdna2.serve.prompt_tokens", lambda text: [ord(c) for c in text]):
        recovery(out, long)


class Synthetic(Protocol):
    synthetic = True
    fault = None
    active = False

    def limit(self, deadline):
        return nullcontext()

    def close(self):
        self.active = False

    def open(self):
        require(not self.active, "Leaked simulated server")
        self.active = True
        self.capacity = 300000 if self.long else 4096
        self.sequence = 0
        self.counts = Counter()
        self.graphs = []
        self.cache = {}
        save(self.directory/"synthetic.json", dict(device_execution=False, synthetic=True))

    def admit(self):
        out, cfg = self.directory, self.settings
        arm, sampler = cfg["target"], cfg["sampler"]
        formats = ["nvfp4"]*20+["mxfp8"]*4
        worker = dict(site_sha256=cfg["site_sha256"], model="cdna2.mini", experts="cdna2_inkling.moe",
            rank=0, visits=[1]*6+[3]*12+[1]*6, loop_passes=3, formats=formats,
            activation="nvfp4/mxfp8", mini_fusion=None, fusion_enabled=False, kv="bfloat16",
            method="none" if sampler == "ordinary" else "dspark", vllm=runtime()["vllm"])
        if arm == "int8":
            worker.update(kv="int8_full_bf16_sliding", kv_scale="fp32_per_token_head")
        save(out/"worker-0.json", worker)
        if sampler == "ordinary":
            bench.check_worker(worker, "control" if arm == "bf16" else arm, cfg["site_sha256"], formats)
            return
        fake_recovery(out, self.long, self.fault == "recovery")
        save(out/"draft.json", dspark.expected_dispatch())
        save(out/"joint.json", dict(target=arm, sampler=sampler, rejection="standard", layout=joint.layout(arm),
             bound=dict(full=8, local=40, conv=48, draft=3),
             logits_shape=[4, 7, 200058] if sampler == "probabilistic" else None))
        keys = sorted("expert/"+k for k in joint.TABLE["expert"])
        save(out/"verifier-dispatch.json", dict(table=digest(joint.TABLE), keys=keys))
        bench.check(out, cfg, formats)

    def scores(self):
        return {k: dict(start=item["start"], top=item["ids"][1:], prompt=digest(item["ids"]),
                        scores=[-.1]*(len(item["ids"])-1)) for k, item in self.inputs["fixed"].items()}

    def hits(self, ids):
        """One shared boundary and exact repeats. No reuse across different server starts."""
        if not self.long or len(ids) < 16384:
            return 0
        size = 262144 if len(ids) >= 262144 else 16384
        key, suffix = digest(ids[:size]), digest(ids[size:])
        previous = self.cache.setdefault(key, set())
        align = 32 if self.settings["target"] == "bf16" else 64
        result = (len(ids)-1)//align*align if suffix in previous else size if previous else 0
        previous.add(suffix)
        return result

    def retrieve(self):
        if self.settings.get("diagnostic_only"):
            records = []
            start = read(self.directory/obs.MARKER)["start_id"]
            for label in ("amber", "cobalt", "jade", "amber"):
                ids = self.inputs["history"]+self.inputs["needles"][label]
                hits = self.hits(ids)
                phase = f"measured-{self.index}"
                self.index += 1
                bench.dspark_pair.mark(self.directory, start, phase)
                row = dict(prompt_token_ids=ids, prompt_tokens=len(ids), completion_tokens=6,
                           output_token_ids=[1]*6, finish="stop", start=1., first=3., last=4., end=4.1)
                self.observe([row], {digest(ids): hits})
                bench.verify_streams(self.directory, start, phase, [dict(input_ids=ids)], [row], 7,
                                     hits=hits, headroom=True)
                records.append(dict(label=label, hits=hits, scores=[-.1]*6, tokens=6, ttft=2.,
                                    output=digest(row["output_token_ids"]), passed=self.fault != "retrieval"))
            return records
        return [dict(label=label, scores=[-.1]*6, tokens=6, passed=self.fault != "retrieval",
                     hits=self.hits(self.inputs["history"]+self.inputs["needles"][label]),
                     output=digest(["synthetic", label]), ttft=2.)
                for label in ("amber", "cobalt", "jade", "amber")]

    def offset(self):
        return len(self.graphs)

    def graph_log(self, offset):
        return "\n".join(f"| {w} | {w} | 0 | FULL | {n} |"
                         for w, n in Counter(self.graphs[offset:]).items()
                         if not (self.fault == "target" and w == 24))

    def peak(self):
        return 10 * 2**30

    def snapshot(self, name):
        return {k: self.counts[k] for k in ["steps","accepted","proposed","verified","prefill_count",
                "decode_count","prefill_sum","decode_sum",*(f"pos{i}" for i in range(7))]}

    def measure(self, items, seed, *, hits=None, probe=False):
        with patch.object(bench, "batch", self.batch):
            return super().measure(items, seed, hits=hits, probe=probe)

    def batch(self, items, seed, *, hits, probe, boundary=False):
        sync = Barrier(len(items), timeout=10)
        actual = {digest(item["input_ids"]): self.hits(item["input_ids"]) for item in items}
        def reply(req, timeout):
            body = json.loads(req.data)
            ids = body["prompt"]
            cached = actual[digest(ids)]
            require(body["seed"] == seed and all(body[k] == v for k,v in bench.SAMPLING.items()),
                    "Unexpected sampling arguments")
            if self.fault == "miss" and cached == 262144:
                cached -= 16384
            fixed = body["ignore_eos"]
            tokens = [MODEL, TEXT]+[9]*(body["max_tokens"]-4 if fixed else 13)+[END, EOS]
            def event(**kwargs):
                return b"data: "+canonical(kwargs).encode()+b"\n"
            def stream():
                yield event(choices=[dict(index=0, prompt_token_ids=ids, token_ids=tokens[:1])])
                sync.wait()
                yield event(choices=[dict(index=0, token_ids=tokens[1:], finish_reason="length" if fixed else "stop")])
                yield event(usage=dict(completion_tokens=len(tokens), prompt_tokens=len(ids),
                                       prompt_tokens_details=dict(cached_tokens=cached)))
                yield b"data: [DONE]\n"
            return nullcontext(stream())
        with patch("urllib.request.urlopen", reply):
            result = stream_batch(items, seed, hits=hits, probe=probe, boundary=boundary)
        # Never rank host timing noise. These fixture values deliberately
        # favour BF16 on short prompts and mixed KV on the long history.
        speed = 1.12 if self.config.endswith("probabilistic") else 1.
        if self.config.startswith("int8"):
            speed *= 1.15 if self.long else .98
        for r in result:
            r.update(start=1., first=1.1, last=1.+2./speed, end=1.+2.01/speed)
        self.observe(result, actual)
        return result

    def observe(self, result, actual):
        marker = read(self.directory/"draft-phase.json")
        start = marker["start_id"]
        streams = {name: [] for name in (obs.SCHEDULE, obs.WORKER, "draft-calls.jsonl")}
        # The same immutable 256K prompt can occupy dozens of verification steps.
        keys = [digest(r["prompt_token_ids"]) for r in result]
        pending = [len(r["prompt_token_ids"])-actual[k] for r, k in zip(result, keys, strict=True)]
        offsets = [0]*len(result)
        live = list(range(len(result)))
        for kind in ("prefill", "decode"):
            self.counts[kind+"_count"] += len(result)
            self.counts[kind+"_sum"] += 2.
        while live:
            prefill = any(pending)
            widths = [min(pending[i], 4096) if prefill else 8 for i in live]
            common = dict(start_sha256=digest(start), phase=marker["phase"], seq=self.sequence)
            self.sequence += 1
            slots, returned = [], []
            for i, width in zip(live, widths, strict=True):
                r = result[i]
                key = keys[i]
                owner = digest([marker, i, key])
                before = offsets[i]
                admitted = pending[i] == len(r["prompt_token_ids"])-actual[key]
                slot = dict(slot=i, owner_sha256=owner, width=width, incoming=0 if prefill else 7,
                            computed=len(r["prompt_token_ids"])-pending[i]+max(0, before-1), admitted=admitted,
                            prompt_tokens=r["prompt_tokens"], output_tokens=before, placeholders=0,
                            pending_steps=0, max_tokens=r["completion_tokens"])
                if admitted:
                    slot["prompt_sha256"] = key
                slots.append(slot)
                if prefill:
                    pending[i] -= width
                    offsets[i] += int(pending[i] == 0)
                else:
                    emitted = min(8-i, r["completion_tokens"]-before)
                    offsets[i] += emitted
                    self.counts.update(steps=1, proposed=7, verified=7, accepted=emitted-1)
                    self.counts.update(f"pos{p}" for p in range(emitted-1))
                returned.append(dict(owner_sha256=owner, retired=False, output_tokens=offsets[i],
                       sampled=offsets[i]-before,
                       emitted_sha256=digest(r["output_token_ids"][before:offsets[i]]),
                       finish=r["finish"] if offsets[i] == r["completion_tokens"] else None))
            n = len(slots)
            if self.fault == "rows" and self.long and n == 4 and prefill and len(result[0]["prompt_token_ids"]) > 16384:
                slots[0]["width"] = widths[0] = 80
            k = 0 if prefill and any(pending) else 7
            streams[obs.SCHEDULE].extend([dict(common, returned=False, slots=slots, preempted=self.fault=="preempt",
                                               configured_steps=7, skip_drafts=k == 0),
                                           dict(common, returned=True, slots=returned)])
            mode = "eager" if prefill else "decode-graph"
            if not k:
                mode = None
            if not prefill:
                self.graphs.append(8*n)
            streams[obs.WORKER].append(dict(common, execution=mode, requested_steps=k, slots=slots,
                storage=[] if k else [[0, sum(widths)]], generations=int(mode == "eager"),
                replays=int(not prefill and self.fault != "draft"), graph_reqs=n if not prefill else 0))
            if self.settings.get("diagnostic_only"):
                streams[obs.WORKER][-1]["target"] = dict(mode="NONE" if prefill else "FULL",
                    padded=sum(widths), replays=int(not prefill and self.fault != "receipt"))
            streams["draft-calls.jsonl"].append(dict(marker, seq=common["seq"], execution=mode,
                speculator="MiniDSparkSpeculator", query_width=8, requested_steps=k, num_reqs=n,
                scheduled=widths, width=sum(widths), padded=sum(widths), is_prefilling=[prefill]*n,
                has_prefill=prefill, draft_tokens=0 if prefill else 7*n, decode_graph_eligible=not prefill))
            live = [i for i in live if offsets[i] < result[i]["completion_tokens"]]
        for name, events in streams.items():
            with (self.directory/name).open("a", encoding="utf8") as stream:
                stream.writelines(canonical(e)+"\n" for e in events)


def faults(inputs, plans, out):
    expected = dict(target="Missing target FULL", draft="Draft fallback", rows="Multi-reader row limit",
                    miss="Invalid long turn", preempt="Wrong admissions", recovery="Long recovery",
                    retrieval="Long retrieval")
    results = {}
    for fault, message in expected.items():
        path = out/fault
        path.mkdir(parents=True)
        driver = Synthetic(inputs, plans)
        driver.fault = fault
        try:
            driver.start("bf16/greedy", True, path/"server")
            driver.shared(path)
        except ValueError as exc:
            require(message in str(exc), f"Unexpected failure for {fault}: {exc}")
            results[fault] = str(exc)
            save(path/"failure.json", dict(injected=fault, reason=str(exc), synthetic=True))
        else:
            raise AssertionError(f"Accepted injected {fault}")
        finally:
            driver.close()
    return results


def rehearse(inputs, plan, out):
    driver = Synthetic(inputs, plan["servers"])
    with (patch("socket.socket", side_effect=AssertionError("No network in rehearsal")),
          patch("subprocess.Popen", side_effect=AssertionError("No process in rehearsal"))):
        study = Study(driver, out, mixed=plan["mixed"], end=60000, clock=lambda: 0)
        study.data["plan_sha256"] = digest(plan)
        report = study.run()
        require(not driver.active and report["short_requests"] == (96 if plan["mixed"] else 80)
                and report["short"]["config"] == "bf16/probabilistic"
                and report["long"]["winner"] == ("int8" if plan["mixed"] else "bf16"),
                "Unexpected rehearsal path")
        branches = exercise(out/"branches", mixed=plan["mixed"])
        failures = faults(inputs, plan["servers"], out/"faults")
    receipt = dict(synthetic=True, device_execution=False, starts=report["starts"],
                   short_requests=report["short_requests"], status=report["status"],
                   branches=len(branches), rejected_faults=sorted(failures), plan_sha256=digest(plan))
    save(out/"rehearsal.json", receipt)
    return receipt


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest")
    cli.add_argument("inputs", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    print(canonical(rehearse(read(args.inputs), verified_plan(args.manifest), args.out)))

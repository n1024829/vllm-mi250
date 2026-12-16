"""Offline serial counterfactuals. No command, input text or provider access."""
from hashlib import sha256
import json

EXPERT = ("expert-dspark-c1", "expert-dspark-c2")
PREDICT = ("predict-dspark-c1", "predict-dspark-c2")
CONFIRM = ("confirm-five-c1", "confirm-five-c2")
EXTRA = "expert-sensitivity"
LOOP = "loop-down"
STARTUP = "startup-audit"
RECHECK = "weight-recheck"
PREFILL = ("prefetch-512", "prefetch-256")
LOOP_MINUTES = {"quick": 2, "planning": 5, "slower": 8}
MARGIN = 90
FINAL = 600  # final download, receipt verification and cleanup within reserve
ORIGINAL = {
    "next": "601a8fcc17e37703e55f3dc20e1d1307579c2a3b92e4df8a9306bace5f8e8a52",
    "focused": "902e644c0b6153287ead4342afaa843dcd735fed754002dd105953909353dcc9",
    "standard-next": "2722e757fdb3c6f27c0c240022da23ef60e25f64ad74f5d0c5b6108af6ad5444",
    "standard-focused": "150d044cae1cb2429775f0e6b094e64f57fffb56fbb1a5a37e0c0d5ca243ad2a",
    "schedule": "11e2355353c1f4e5c07f5bb8d6dc0e522b9e13713d9e5e15f04b4092a557e52f",
}
GROUPED = {
    "next": "f93496602c7da9978b85304b0f6ef753302a100b400fb9739826f69f3a28cc13",
    "focused": "eac8e46d04511b601b9d3ff5e25ee6a6ee52145579845a939214d0271a0e810e",
    "standard-next": "8c540a5aaf7536d66446b68f781359f3933dc5ed0b273012f4ed129bb3e3b791",
    "standard-focused": "a6132c09c11a25dbe5c3dc99887dae076504a79b142cf40c8f5dc22fc28d758c",
    "schedule": "c5d0d7e9882d6c1a89ef7847dabe0fb9d0206f9836fd06d7546ccd39b85b21f8",
}


def read(path, expected=None):
    data = path.read_bytes()
    if expected and sha256(data).hexdigest() != expected:
        raise ValueError("Changed control " + path.name)
    return json.loads(data)


def estimates(history, scenario, *, standard=False):
    a = history["scenarios"][scenario]["assumptions_minutes"]
    costs = {k: round(v * a["scale"]) for k, v in history["historical_seconds"].items()}
    costs["reasoning-zero"] = history["reasoning_zero_assumed_minutes"] * 60
    if not standard:
        for key, minutes in a["savings"].items():
            costs[key] -= minutes * 60
    for key in ("decode-packed16", "decode-exact16", "expert-verifier", "prefetch-512", "prefetch-256"):
        costs[key] = 60 * a["component"]
    for n in (1, 2):
        costs[f"expert-routes-c{n}"] = costs[f"mini-routes-c{n}"]
        costs[f"expert-dspark-c{n}"] = costs[f"predict-dspark-c{n}"] = a["prediction"] * 60
        costs[f"confirm-five-c{n}"] = {"quick": 40, "planning": 45, "slower": 55}[scenario] * 60
    costs[EXTRA] = {"quick": 12, "planning": 25, "slower": 35}[scenario] * 60
    costs[LOOP] = LOOP_MINUTES[scenario] * 60
    costs[STARTUP] = {"quick": 3, "planning": 5, "slower": 10}[scenario]
    costs[RECHECK] = {"quick": 60, "planning": 120, "slower": 240}[scenario]
    return a, costs


def replay(jobs, costs, decide, setup, cutoff, *, failure=None, empty=False, guard=False):
    """Use the supervisor's disposition. Admission margin is a guard, never a sleep."""
    states = {}
    now = elapsed = setup
    minimum = 0
    jobs_by_name = {j["name"]: j for j in jobs}
    pair = PREFILL if STARTUP in jobs_by_name else PREDICT
    for job in jobs:
        key, limit = job["name"], job["seconds"]
        assert key not in states and set(job["needs"]) <= states.keys()
        estimate = 30 if empty and key in EXPERT else costs[key]
        assert 0 < estimate <= limit
        action = decide(job, states, now, cutoff, MARGIN)
        required = limit + MARGIN
        if key == CONFIRM[0] or (guard and key == pair[0]):
            second = CONFIRM[1] if key == CONFIRM[0] else pair[1]
            required += jobs_by_name[second]["seconds"] + MARGIN
            if key == CONFIRM[0] and action == "ready" and now + required >= cutoff:
                action = "refused"
        minimum = max(minimum, elapsed + required + 1)
        elapsed += estimate
        start = now
        if action == "ready":
            assert now + limit + MARGIN < cutoff
            action = failure[1] if failure and key == failure[0] else "pass"
            now += limit if action == "timeout" else estimate
        states[key] = dict(state=action, start_s=start, end_s=now, estimated_s=estimate,
                           timeout_s=limit, fresh_window_s=minimum)
    passed = {k for k, v in states.items() if v["state"] == "pass"}

    def reached(keys):
        return states[keys[-1]]["end_s"] if passed.issuperset(keys) else None

    return dict(states=states, end_s=now, total_s=now + FINAL, margin_s=cutoff-now, minimum_work_s=minimum,
                controller_s=reached([LOOP]),
                admitted=sum(s["state"] in ("pass", "failed", "timeout") for s in states.values()),
                admission_s=reached([j["name"] for j in jobs[:19] if j["name"] != "reasoning-zero"]),
                decision_s=reached(EXPERT), expert_pairs=[72 if k in passed and not empty else 0 for k in EXPERT],
                predictor_pairs=[72 if k in passed else 0 for k in PREDICT],
                confirmation_pairs=[120 if k in passed else 0 for k in CONFIRM],
                omitted={k: v["state"] for k, v in states.items() if k not in passed})


def forecast(out, evidence, disposition, pair_admission, session, reserve, window):
    prior = read(evidence / "mi210-routine-1216/schedule.json",
                 "b4e0d168bd864ca040f0321f15a1297914cadcfd59807f3ce42d8f30931cb27f")
    controls = {k: read(evidence / f"mi210-decode-1216/{k}.json", v) for k, v in ORIGINAL.items()}
    grouped = {k: read(evidence / f"cpu16/final/{k}.json", v) for k, v in GROUPED.items()}
    plans = {k: read(out / f"{k}.json") for k in ORIGINAL if k != "schedule"}
    plans["seven"] = read(out / "seven.json")
    seven = plans["seven"]["jobs"]
    seven_cutoff = min(window, plans["seven"]["session_seconds"]) - reserve
    seven_decide = pair_admission(disposition, {j["name"]: j for j in seven})
    jobs = plans["next"]["jobs"]
    names = {j["name"]: j for j in jobs}
    guarded = pair_admission(disposition, names)
    assert list(names)[22:24] == list(EXPERT) and list(names)[26] == LOOP and list(names)[33] == EXTRA
    cutoff = min(window, session) - reserve
    if min(cutoff, seven_cutoff) <= 0 or reserve < FINAL:
        raise ValueError("Insufficient work or shutdown window")
    result = dict(execution_authorized=False, hardware_evidence=False, synthetic=True,
                  plans={k: v["native_plan"] for k, v in plans.items()}, work_seconds=cutoff,
                  admission_margin_s=MARGIN, final_export_cleanup_s=FINAL, reserve_s=reserve,
                  control_hashes=ORIGINAL, grouped_hashes=GROUPED, seven_work_seconds=seven_cutoff, scenarios={})
    confirmations = [dict(name=k, seconds=3600, needs=names[e]["needs"]) for k, e in zip(CONFIRM, EXPERT)]
    confirmations[1]["needs"] = [*confirmations[1]["needs"], CONFIRM[0]]
    for scenario in prior["scenarios"]:
        a, costs = estimates(prior, scenario)
        setup = 60*a["setup"]
        _, standard = estimates(prior, scenario, standard=True)

        def run(order, *, pair=False, times=costs, **kw):
            return replay(order, times, guarded if pair else disposition, setup, cutoff, guard=pair, **kw)

        def bounded(limit=seven_cutoff, **kw):
            return replay(seven, costs, seven_decide, setup, limit, guard=True, **kw)

        old = controls["next"]["jobs"]
        original = replay(old, costs, disposition, setup, session-reserve)
        reference = controls["schedule"]["scenarios"][scenario]
        assert original["end_s"] == reference["end_s"]
        for key, row in reference["states"].items():
            assert all(original["states"][key][k] == row[k] for k in ("state", "estimated_s", "end_s"))
        previous = grouped["next"]["jobs"]
        previous_run = replay(previous, costs, guarded, setup, session-reserve, guard=True)
        reference = grouped["schedule"]["scenarios"][scenario]["comparisons"]["primary"]
        assert previous_run["states"] == reference["states"]
        early = jobs[:24] + jobs[27:31] + jobs[24:27] + jobs[31:]
        cases = dict(baseline=run(old), reorder_only=run(previous[:-1]), grouped=run(previous, pair=True),
                     seven=bounded(), seven_no_kernel=bounded(empty=True),
                     seven_prefill_fail=bounded(failure=(PREFILL[0], "failed")),
                     seven_verifier_timeout=bounded(failure=("expert-verifier", "timeout")),
                     seven_graph_fail=bounded(failure=("graph", "failed")),
                     sensitivity_last=run(jobs[:33] + jobs[34:] + [jobs[33]], pair=True),
                     primary=run(jobs, pair=True),
                     focused=run(plans["focused"]["jobs"]), predictive_early=run(early),
                     predictive_guarded=run(early, pair=True),
                     confirm_now=run(jobs[:27] + confirmations + jobs[27:], pair=True),
                     confirm_later=run(jobs[:22] + confirmations),
                     full_eager=run(plans["standard-next"]["jobs"], pair=True, times=standard),
                     focused_full_eager=run(plans["standard-focused"]["jobs"], times=standard),
                     no_kernel=run(jobs, pair=True, empty=True),
                     focused_no_kernel=run(plans["focused"]["jobs"], empty=True))
        # Check the actual admission cliff, including the last job's unslept margin.
        focused = plans["focused"]["jobs"]
        minimum = cases["focused"]["minimum_work_s"]
        assert not replay(focused, costs, disposition, setup, minimum)["omitted"]
        assert replay(focused, costs, disposition, setup, minimum-1)["omitted"]
        budget = dict(minimum_focused_s=minimum + reserve,
                      minimum_seven_all_s=cases["seven"]["minimum_work_s"] + reserve,
                      minimum_full_s=cases["primary"]["minimum_work_s"] + reserve)
        minimum_seven = cases["seven"]["minimum_work_s"]
        assert not bounded(minimum_seven)["omitted"] and bounded(minimum_seven-1)["omitted"]
        for key in ("seven", "seven_no_kernel"):
            s = cases[key]["states"]
            assert (s[PREFILL[0]]["state"], s[PREFILL[1]]["state"]) in (
                ("pass", "pass"), ("refused", "blocked"), ("blocked", "blocked"))
            assert cases[key]["total_s"] <= seven_cutoff + FINAL or setup > seven_cutoff
        assert cases["seven"]["controller_s"] == replay(
            focused, costs, disposition, setup, seven_cutoff)["controller_s"]
        if seven_cutoff == 20700:
            assert cases["seven"]["admitted"] == (29 if scenario == "slower" else 35)
            assert cases["seven"]["expert_pairs"] == [72, 72] and cases["seven_no_kernel"]["expert_pairs"] == [0, 0]
            assert cases["seven_prefill_fail"]["states"][PREFILL[1]]["state"] == "blocked"
            assert cases["seven_verifier_timeout"]["expert_pairs"] == [0, 0]
            assert cases["seven_graph_fail"]["admitted"] == 19
            assert cases["seven"]["states"][RECHECK]["state"] == "pass"
        print(scenario, "seven", cases["seven"]["total_s"], cases["seven"]["omitted"], flush=True)
        for hours in (6, 7):
            check = replay(focused, costs, disposition, setup, hours*3600-reserve)
            budget[f"focused_{hours}h"] = dict(admitted=check["admitted"], omitted=check["omitted"],
                                               controller_s=check["controller_s"])
        for failed, state in (("reasoning-zero", "failed"), ("decode-packed16", "failed"),
                              ("expert-routes-c1", "failed"), ("expert-verifier", "timeout"),
                              (LOOP, "timeout"), ("prefetch-512", "failed"), ("graph", "failed")):
            cases[failed + "-" + state] = run(jobs, pair=True, failure=(failed, state))
        # Same boot, new build. A new setup and every dependency are charged again.
        # Allow ten minutes to close the failed attempt before any fresh admission.
        failed_at = cases["expert-verifier-timeout"]["states"][LOOP]["end_s"]
        retry = cases["focused"]["states"][EXPERT[-1]]["fresh_window_s"]
        retry_case = dict(boundary_s=failed_at, retry_needs_s=retry+FINAL,
                          fits=failed_at+FINAL+retry <= cutoff, remaining_s=cutoff-failed_at)
        # A failed last gate leaves more time. Re-enter through all controls,
        # even when only a graph repair and its diagnostic are affordable.
        gate_end = cases["graph-failed"]["end_s"]
        graph_retry = cases["focused"]["states"]["graph"]["fresh_window_s"] + FINAL
        graph_case = dict(boundary_s=gate_end, retry_needs_s=graph_retry, remaining_s=cutoff-gate_end,
                          fits=gate_end + graph_retry <= cutoff)
        result["scenarios"][scenario] = dict(assumptions_minutes=dict(a, controller=LOOP_MINUTES[scenario]),
                                             budget=budget, comparisons=cases, repair=retry_case,
                                             graph_repair=graph_case)
        if cutoff == session-reserve:
            assert cases["baseline"]["end_s"] == cases["reorder_only"]["end_s"]
            assert cases["baseline"]["decision_s"] - cases["primary"]["decision_s"] == 120*a["component"]
            assert cases["grouped"]["decision_s"] == cases["primary"]["decision_s"]
            assert cases["focused"]["controller_s"] == cases["primary"]["controller_s"] == (
                cases["grouped"]["states"]["decode-exact16"]["end_s"] + costs[LOOP])
            assert cases[LOOP + "-timeout"]["expert_pairs"] == [72, 72]
            assert cases["expert-routes-c1-failed"]["expert_pairs"] == [0, 0]
            assert cases["decode-packed16-failed"]["expert_pairs"] == [72, 72]
            assert cases["confirm_now"]["confirmation_pairs"] in ([0, 0], [120, 120])
            assert cases["primary"]["predictor_pairs"] in ([0, 0], [72, 72])
        print(scenario, cases["primary"]["decision_s"], cases["primary"]["total_s"],
              cases["primary"]["omitted"], flush=True)
    (out / "schedule.json").write_text(json.dumps(result, indent=2) + "\n")

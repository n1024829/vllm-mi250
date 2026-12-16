"""Offline serial counterfactuals. No command, input text or provider access."""
from hashlib import sha256
import json

EXPERT = ("expert-dspark-c1", "expert-dspark-c2")
PREDICT = ("predict-dspark-c1", "predict-dspark-c2")
CONFIRM = ("confirm-five-c1", "confirm-five-c2")
EXTRA = "expert-sensitivity"
MARGIN = 90
FINAL = 600  # final download, receipt verification and cleanup within reserve
ORIGINAL = {
    "next": "601a8fcc17e37703e55f3dc20e1d1307579c2a3b92e4df8a9306bace5f8e8a52",
    "focused": "902e644c0b6153287ead4342afaa843dcd735fed754002dd105953909353dcc9",
    "standard-next": "2722e757fdb3c6f27c0c240022da23ef60e25f64ad74f5d0c5b6108af6ad5444",
    "standard-focused": "150d044cae1cb2429775f0e6b094e64f57fffb56fbb1a5a37e0c0d5ca243ad2a",
    "schedule": "11e2355353c1f4e5c07f5bb8d6dc0e522b9e13713d9e5e15f04b4092a557e52f",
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
    return a, costs


def replay(jobs, costs, decide, setup, cutoff, *, failure=None, empty=False, guard=False):
    """Use the supervisor's disposition. Admission margin is a guard, never a sleep."""
    states = {}
    now = elapsed = setup
    minimum = 0
    jobs_by_name = {j["name"]: j for j in jobs}
    for job in jobs:
        key, limit = job["name"], job["seconds"]
        assert key not in states and set(job["needs"]) <= states.keys()
        estimate = 30 if empty and key in EXPERT else costs[key]
        assert 0 < estimate <= limit
        action = decide(job, states, now, cutoff, MARGIN)
        required = limit + MARGIN
        if key == CONFIRM[0] or (guard and key == PREDICT[0]):
            second = CONFIRM[1] if key == CONFIRM[0] else PREDICT[1]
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

    return dict(states=states, end_s=now, total_s=now + FINAL, margin_s=cutoff-now,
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
    plans = {k: read(out / f"{k}.json") for k in ORIGINAL if k != "schedule"}
    jobs = plans["next"]["jobs"]
    names = {j["name"]: j for j in jobs}
    guarded = pair_admission(disposition, names)
    assert list(names)[22:24] == list(EXPERT) and list(names)[-1] == EXTRA
    cutoff = min(window, session) - reserve
    if cutoff <= 0 or reserve < FINAL:
        raise ValueError("Insufficient work or shutdown window")
    result = dict(execution_authorized=False, hardware_evidence=False, synthetic=True,
                  plans={k: v["native_plan"] for k, v in plans.items()}, work_seconds=cutoff,
                  admission_margin_s=MARGIN, final_export_cleanup_s=FINAL, reserve_s=reserve,
                  control_hashes=ORIGINAL, scenarios={})
    confirmations = [dict(name=k, seconds=3600, needs=names[e]["needs"]) for k, e in zip(CONFIRM, EXPERT)]
    confirmations[1]["needs"] = [*confirmations[1]["needs"], CONFIRM[0]]
    for scenario in prior["scenarios"]:
        a, costs = estimates(prior, scenario)
        setup = 60*a["setup"]
        _, standard = estimates(prior, scenario, standard=True)

        def run(order, *, pair=False, times=costs, **kw):
            return replay(order, times, guarded if pair else disposition, setup, cutoff, guard=pair, **kw)

        old = controls["next"]["jobs"]
        original = replay(old, costs, disposition, setup, session-reserve)
        reference = controls["schedule"]["scenarios"][scenario]
        assert original["end_s"] == reference["end_s"]
        for key, row in reference["states"].items():
            assert all(original["states"][key][k] == row[k] for k in ("state", "estimated_s", "end_s"))
        early = jobs[:24] + jobs[26:30] + jobs[24:26] + jobs[30:]
        cases = dict(baseline=run(old), reorder_only=run(jobs[:-1]), primary=run(jobs, pair=True),
                     focused=run(plans["focused"]["jobs"]), predictive_early=run(early),
                     predictive_guarded=run(early, pair=True),
                     confirm_now=run(jobs[:26] + confirmations + jobs[26:], pair=True),
                     confirm_later=run(jobs[:22] + confirmations),
                     full_eager=run(plans["standard-next"]["jobs"], pair=True, times=standard),
                     focused_full_eager=run(plans["standard-focused"]["jobs"], times=standard),
                     no_kernel=run(jobs, pair=True, empty=True))
        for failed, state in (("reasoning-zero", "failed"), ("decode-packed16", "failed"),
                              ("expert-routes-c1", "failed"), ("expert-verifier", "timeout"),
                              ("prefetch-512", "failed"), ("graph", "failed")):
            cases[failed + "-" + state] = run(jobs, pair=True, failure=(failed, state))
        # Same boot, new build. A new setup and every dependency are charged again.
        # Allow ten minutes to close the failed attempt before any fresh admission.
        failed_at = cases["expert-verifier-timeout"]["states"]["decode-exact16"]["end_s"]
        retry = cases["focused"]["states"][EXPERT[-1]]["fresh_window_s"]
        retry_case = dict(boundary_s=failed_at, retry_needs_s=retry+FINAL,
                          fits=failed_at+FINAL+retry <= cutoff, remaining_s=cutoff-failed_at)
        # A failed last gate leaves more time. Re-enter through all controls,
        # even when only a graph repair and its diagnostic are affordable.
        gate_end = cases["graph-failed"]["end_s"]
        graph_retry = cases["focused"]["states"]["graph"]["fresh_window_s"] + FINAL
        graph_case = dict(boundary_s=gate_end, retry_needs_s=graph_retry, remaining_s=cutoff-gate_end,
                          fits=gate_end + graph_retry <= cutoff)
        result["scenarios"][scenario] = dict(assumptions_minutes=a, comparisons=cases,
                                               repair=retry_case, graph_repair=graph_case)
        if cutoff == session-reserve:
            assert cases["baseline"]["end_s"] == cases["reorder_only"]["end_s"]
            assert cases["baseline"]["decision_s"] - cases["primary"]["decision_s"] == 120*a["component"]
            assert cases["expert-routes-c1-failed"]["expert_pairs"] == [0, 0]
            assert cases["decode-packed16-failed"]["expert_pairs"] == [72, 72]
            assert cases["confirm_now"]["confirmation_pairs"] in ([0, 0], [120, 120])
            assert cases["primary"]["predictor_pairs"] in ([0, 0], [72, 72])
        print(scenario, cases["primary"]["decision_s"], cases["primary"]["total_s"],
              cases["primary"]["omitted"], flush=True)
    (out / "schedule.json").write_text(json.dumps(result, indent=2) + "\n")

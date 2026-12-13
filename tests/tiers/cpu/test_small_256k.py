"""Offline checks for the two-replica Small diagnostic."""
import json
import struct
from types import SimpleNamespace

import pytest

from cdna2 import small_bench as bench, small_cache as cache, small_service as service, small_weights as weights
from cdna2.io import digest, save, sha
from cdna2.layouts import check_shard, SMALL


def test_pins_and_shard_gate(tmp_path):
    files = weights.lock()["files"]
    assert sum(files[k]["size"] for k in weights.SHARDS) == 390056654720
    assert all(len(files[k]["header_sha256"]) == len(files[k]["sha256"]) == 64 for k in weights.SHARDS)
    assert "mtp.safetensors" not in files
    assert weights.lock("tiny")["files"]["model.safetensors"]["size"] == 162239128
    assert weights.placement("model.llm.layers.1.mlp.experts.w13_weight") == "sharded"
    assert weights.placement("model.llm.layers.1.mlp.gate.weight") == "replicated"
    with pytest.raises(ValueError):
        weights.placement("model.llm.changed")
    path = tmp_path/"x.hdr"
    header = {"x": dict(dtype="BF16", shape=[2], data_offsets=[0,4])}
    data = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(data))+data)
    meta = dict(size=path.stat().st_size, sha256=sha(path))
    weights.verify_file(path, meta)
    assert check_shard(path, {"x"}, header_only_size=meta["size"]+4) == header
    with pytest.raises(ValueError):
        check_shard(path, {"x"})
    with pytest.raises(ValueError):
        check_shard(path, {"x"}, header_only_size=meta["size"]+3)
    path.write_bytes(b"x"*meta["size"])
    with pytest.raises(ValueError, match="Digest"):
        weights.verify_file(path, meta)
    with pytest.raises(ValueError):
        weights.verify(tmp_path)


def capacity():
    return dict(limit=270336, tokens=512, sequences=4, free=7484, blocks=7485,
                groups=[dict(kind=kind+"Manager", block=n, layers=8, bytes_per_block=1 << 20)
                        for kind, n in ([("FullAttention", 256)] + [("SlidingWindow", 256)]*5
                                        + [("SlidingWindow", 4)]*6)])


@pytest.mark.parametrize("chunk,asynchronous,required", [
    (256, False, 1482), (256, True, 1871), (512, False, 1871), (512, True, 2649)])
def test_cache_reuse_and_admission(chunk, asynchronous, required):
    args = (4, chunk, asynchronous)
    row = cache.replay(*args, prompt=1777, output=11)
    assert row["finished"] == [1788]*4 and row["recycled"] and row["mixed_steps"]
    assert row["required"] == 4*required >= row["peak_blocks"]
    assert not cache.replay(*args, usable=4*required-1)["admitted"]


def test_live_evidence(tmp_path):
    profile = service.plan(service.example(), 8, 512, False, False)
    with pytest.raises(ValueError, match="real inventory"):
        service.launch(SimpleNamespace(replica=0), profile)
    save(tmp_path/"profile.json", dict(profile, synthetic=False, role=0,
         checkpoint=dict(payload_authenticated=True, model=SMALL)))
    save(tmp_path/"capacity.json", capacity())
    for rank in range(8):
        save(tmp_path/f"reserved-{rank}.json", dict(rank=rank, device="AMD Instinct MI250", reserved=1, free=0))
    assert service.assess(tmp_path)["spare"] == 0
    for field, value in (("free", 7483), ("sequences", 3), ("groups", capacity()["groups"][:-1])):
        save(tmp_path/"capacity.json", dict(capacity(), **{field:value}))
        with pytest.raises(ValueError):
            service.assess(tmp_path)
    save(tmp_path/"capacity.json", capacity())
    save(tmp_path/"reserved-7.json", dict(rank=7, device="MI210", reserved=1, free=0))
    with pytest.raises(ValueError):
        service.assess(tmp_path)


def test_plan_and_topology():
    inventory = service.example()
    a, b = service.groups(inventory)
    assert a["devices"] == [0,8,1,9,2,10,3,11] and not set(a["devices"]) & set(b["devices"])
    for users in (4, 6, 8):
        profile = service.plan(inventory, users, 512, False, False)
        assert profile["usable_blocks_per_die"] == users//2 * 1871
        assert service.proxy(users).count(f"maxconn {users//2}") == 2
        for group in profile["replicas"]:
            cmd = group["command"]
            assert cmd[cmd.index("--max-model-len")+1] == "270336"
            assert cmd[cmd.index("--max-num-seqs")+1] == str(users//2)
    host, = inventory["hosts"]
    cards = host["packages"]
    inventory["hosts"] = [dict(host, packages=cards[:4]), dict(host, host="other", packages=cards[4:])]
    assert service.groups(inventory)[1]["host"] == "other"
    inventory["hosts"][1]["packages"].append(inventory["hosts"][0]["packages"].pop())
    with pytest.raises(ValueError, match="one host"):
        service.groups(inventory)


@pytest.mark.parametrize("key,value", [("rocr", 0), ("bdf", "0000:01:00.0"), ("product", "MI210")])
def test_reject_wrong_device(key, value):
    inv = service.example()
    inv["hosts"][0]["packages"][-1]["devices"][-1][key] = value
    with pytest.raises(ValueError):
        service.groups(inv)


@pytest.mark.parametrize("pressure", [True, False])
def test_response_validation(pressure):
    case = dict(user=1, prompt_tokens=3, token_sha256=digest([1,2,3]), answer="123456789")
    request = dict(max_tokens=8)
    if pressure:
        request["min_tokens"] = 8
    stream = list(bench.mock(case, request, [1,2,3]))
    assert bench.parse(stream, case, request, [])["output"] == (8 if pressure else 3)
    for broken in (stream[:-1], stream[1:], stream[:2]+stream[3:],
                   bench.mock(case, request, [1,2,4]),
                   [line.replace(b'"completion_tokens": ', b'"completion_tokens": 1') for line in stream]):
        with pytest.raises(ValueError):
            bench.parse(broken, case, request, [])
    if not pressure:
        foreign = [line.replace(b"123456789", b"987654321") for line in stream]
        with pytest.raises(ValueError):
            bench.parse(foreign, case, request, ["987654321"])


def test_scheduling_evidence():
    rows = [dict(prompt_sha256=key, input=3, output=2) for key in ("A", "B")]
    steps = [dict(new={"a":"A", "b":"B"}, tokens=dict(a=3,b=3), starts=dict(a=0,b=0),
                  preempted=[], evictions=0, free=3),
             dict(new={}, tokens=dict(a=1,b=1), starts=dict(a=3,b=3), preempted=[], evictions=0, free=2)]
    assert bench.schedule(rows, steps)["all_scheduled_together"]
    serial = [dict(steps[0], new={key:key.upper()}, tokens={key:4}, starts={key:0}) for key in "ab"]
    assert not bench.schedule(rows, serial)["all_scheduled_together"]
    for bad in (steps[:-1], steps*2, [steps[0], dict(steps[1], preempted=["a"])],
                [steps[0], dict(steps[1], starts=dict(a=2,b=3))]):
        with pytest.raises(ValueError):
            bench.schedule(rows, bad)


def test_client_routes_and_slices_logs(tmp_path, monkeypatch):
    """Exercise the live branch entirely in memory, including stale log exclusion."""
    logs = [tmp_path/str(replica) for replica in range(2)]
    jobs = []
    for user in range(1, 5):
        case = dict(user=user, prompt_tokens=3, token_sha256=digest([user]*3), answer=str(100000000+user))
        jobs.append((case, dict(max_tokens=8, user=user), []))
    for path in logs:
        save(path/"profile.json", dict(users=4, async_scheduling=False, prefix_cache=False))
        (path/"schedule.jsonl").write_bytes(b"old log contents\n")
    monkeypatch.setattr(bench, "prepare", lambda *args: jobs)
    monkeypatch.setattr(bench, "assess", lambda path: dict(replica=int(path.name)))

    class FakeConnection:
        status = 200

        def __init__(self, host, port, timeout):
            self.replica = bench.PORTS.index(port)
            assert host == "127.0.0.1"

        def request(self, method, url, body, headers):
            index = json.loads(body)["user"]-1
            assert method == "POST" and url == "/v1/chat/completions" and index % 2 == self.replica
            case, request, _ = jobs[index]
            self.stream = bench.mock(case, request, [index+1]*3)
            if index < 2:
                new = {str(i): jobs[i][0]["token_sha256"] for i in (index,index+2)}
                step = dict(new=new, tokens=dict.fromkeys(new,5), starts=dict.fromkeys(new,0),
                            free=3, evictions=0, preempted=[])
                with (logs[index]/"schedule.jsonl").open("ab") as f:
                    f.write(json.dumps(step).encode()+b"\n")

        def getresponse(self):
            return self

        def __enter__(self):
            return self

        def __iter__(self):
            return iter(self.stream)

        def __exit__(self, *args):
            pass

        def close(self):
            pass

    monkeypatch.setattr(bench, "HTTPConnection", FakeConnection)
    report = bench.run(tmp_path, 4, 4096, live=logs)
    assert [r["replica"] for r in report["rows"]] == [0,1,0,1]
    assert all(r["all_scheduled_together"] for r in report["scheduler"])
    assert not report["qualified"]

from types import SimpleNamespace as NS

import pytest

from cdna2.io import digest, read
from scripts.mini_study import LIMITS, RESERVE


class DraftCache:
    block_size = cache_hit_alignment_tokens = 32
    retention_interval = 16384
    enable_caching = True
    dcp_world_size = 1
    manager_config = NS(params=NS(sliding_window=1024))

    def cache_blocks(self, request, num_tokens, retention_interval=None, *, replay_boundaries):
        return num_tokens, retention_interval, replay_boundaries


def test_only_draft_producer_retains_shared_boundary():
    from scripts.mini_headroom import retain_draft_history
    class Other(DraftCache):
        pass
    draft, other = DraftCache(), Other()
    state = NS(single_type_managers=[draft, other])
    assert retain_draft_history(state, DraftCache) == 1
    for manager, suffix in [(draft, 512), (other, 512), (draft, 32), (DraftCache(), 512)]:
        size = 262144 + suffix
        original = (size-1, size)
        result = manager.cache_blocks(NS(num_prompt_tokens=size), 4096, 16384, replay_boundaries=original)
        extra = (262144,) if manager is draft and suffix == 512 else ()
        assert result == (4096, 16384, original + extra)
    for bad in ([], [other], [DraftCache()]):
        if bad:
            bad[0].block_size = 64
        with pytest.raises(ValueError):
            retain_draft_history(NS(single_type_managers=bad), DraftCache)


def test_long_cache_miss_preserves_lookup_and_redacts_keys(tmp_path):
    from cdna2.io import rows, save
    from scripts.mini_headroom import observe_cache
    h = 262144
    key = b"private"
    hashes = [key] * (h//8 + 4)
    request = NS(request_id="owner", num_prompt_tokens=h+32, num_tokens=h+32, block_hashes=hashes,
                 get_max_cache_hit_length=lambda limit: h+31 if limit is None else limit)
    groups = [(NS(manager_cls=DraftCache if w == 1024 else object, params=NS(sliding_window=w)), size, [i])
              for i, (w, size) in enumerate(((None, 32), (1024, 32), (4, 8)))]
    probes = []
    def inspect(keys, cap, length):
        probes.append((cap, length))
        return (), (h, h-16384, h)
    state = NS(attention_groups=groups, single_type_managers=[DraftCache()], find_longest_cache_hit_per_group=inspect,
               block_pool=NS(hash_block_size=8, num_hash_lookahead_tokens=0))
    result = (object(), h, 0, False)
    class Scheduler:
        kv_cache_manager = NS(coordinator=state)
        def _get_local_prefix_cache_hit(self, req, max_cache_hit_length=None):
            assert req is request
            return result
    observe_cache(Scheduler, tmp_path, DraftCache)
    worker = Scheduler()
    log = tmp_path/"cache-lookups.jsonl"
    request.num_prompt_tokens = 16416
    assert worker._get_local_prefix_cache_hit(request) is result and not log.exists()
    request.num_prompt_tokens = request.num_tokens = h+512
    result = (object(), 0, 0, False)
    save(tmp_path/"draft-phase.json", dict(phase="measured-3", start_id="start"))
    assert worker._get_local_prefix_cache_hit(request) is result
    result = (object(), h, 0, False)
    save(tmp_path/"draft-phase.json", dict(phase="measured-7", start_id="start"))
    assert worker._get_local_prefix_cache_hit(request) is result
    assert not probes
    request.num_prompt_tokens = request.num_tokens = h+32
    result = (object(), h-16384, h, False)
    save(tmp_path/"draft-phase.json", dict(phase="measured-8", start_id="start"))
    assert worker._get_local_prefix_cache_hit(request, h+24) is result
    assert probes == [(h+24, h+32)]
    cold, first, miss = rows(log)
    assert cold["hit"] == 0 and "groups" not in cold
    assert first["hit"] == h and "groups" not in first
    assert miss == dict(phase="measured-8", hit=h-16384, prompt=h+32, bound=h+24,
                        hash_unit=8, lookahead=0, same_key=True, shared=h,
                        draft_groups=1, owner_sha256=digest(["start","owner"]),
                        groups=[dict(window=w, page=size, hit=hit, count=1, draft=w == 1024)
                                for w, size, hit in ((None, 32, h), (1024, 32, h-16384), (4, 8, h))])
    hashes[h//8-1] = b"different"
    worker._get_local_prefix_cache_hit(request)
    assert rows(log)[-1]["same_key"] is False
    assert b"private" not in log.read_bytes() and b"different" not in log.read_bytes()


def test_committed_digest_ignores_chunks_and_checks_tail(tmp_path):
    from scripts.mini_headroom import save_outputs
    from scripts.dspark_device import parse
    from cdna2.io import canonical
    ids = list(range(256))
    def capture(tokens, split, phase):
        def event(**kw):
            return b"data: "+canonical(kw).encode()
        stream = [event(choices=[dict(index=0, prompt_token_ids=[130], token_ids=tokens[:split])]),
                  event(choices=[dict(index=0, token_ids=tokens[split:], finish_reason="length")]),
                  event(usage=dict(prompt_tokens=1, completion_tokens=256)), b"data: [DONE]"]
        save_outputs(tmp_path, phase, [parse(stream, 0)], 121700)
        return read(tmp_path/(phase+"-outputs.json"))["requests"][0]
    base = capture(ids, 249, "measured-1")
    assert base == capture(ids, 253, "measured-2")
    assert base == dict(prompt=digest([130]), output=digest(ids), tokens=256, finish="length")
    for i in range(249, 256):
        changed = ids.copy()
        changed[i] += 1
        assert capture(changed, 249, f"measured-{i}") != base


def test_replay_binds_actual_batch_and_success():
    from scripts.mini_headroom import observe_target
    class Runner:
        def prepare_inputs(self, sched, state, batch_desc, loras):
            return NS(req_ids=["a"], num_scheduled_tokens=[8])
    manager = NS(run_fullgraph=lambda desc: 42)
    runner = Runner()
    runner.cudagraph_manager = manager
    desc = NS(num_tokens=8, cg_mode=NS(name="FULL"))
    take = observe_target(Runner)
    batch = runner.prepare_inputs(None, None, desc, 0)
    assert manager.run_fullgraph(desc) == 42
    assert take(batch) == dict(mode="FULL", padded=8, replays=1)
    with pytest.raises(ValueError):
        take(batch)
    batch = runner.prepare_inputs(None, None, desc, 0)
    assert take(batch)["replays"] == 0
    batch = runner.prepare_inputs(None, None, desc, 0)
    with pytest.raises(ValueError):
        take(NS())


@pytest.mark.parametrize("bad", [{},dict(mode="NONE"),dict(padded=16),dict(replays=0),dict(replays=2)])
def test_missing_or_wrong_target_fails(bad):
    from scripts.mini_headroom import check_target
    row = dict(mode="FULL", padded=8, replays=1)
    call = dict(width=8, padded=8, has_prefill=False)
    check_target(call, dict(target=row))
    with pytest.raises(ValueError):
        check_target(call, dict(target={**row, **bad}) if bad else {})


def test_long_refuses_short_window(tmp_path):
    from scripts.mini_headroom import run
    with pytest.raises(TimeoutError):
        run(None, tmp_path/"late", LIMITS["long"]+RESERVE-1, clock=lambda:0)
    assert not (tmp_path/"late").exists()


def test_headroom_geometry():
    from scripts.mini_headroom import capacity_check
    assert capacity_check(263424, 2) == 8232
    for capacity, depth in [(262912,2), (262928,2), (262944,2), (263424,3)]:
        with pytest.raises(ValueError):
            capacity_check(capacity, depth)


def test_original_and_extended_windows():
    from scripts.mini_headroom import check_schedule
    for length in (4096,262912):
        slot = dict(prompt_tokens=length-256, computed=length-3, output_tokens=246,
                    placeholders=8, pending_steps=1, width=8, incoming=7, max_tokens=256)
        with pytest.raises(ValueError):
            check_schedule(slot, length)
        check_schedule(slot, length+16)
        for bad in (dict(width=2), dict(pending_steps=2), dict(placeholders=9), dict(computed=length)):
            with pytest.raises(ValueError):
                check_schedule(dict(slot, **bad), length+16)


def test_target_ignores_failed_replay():
    from scripts.mini_headroom import observe_target
    class Runner:
        def prepare_inputs(self, *args):
            return object()
    def fail(descriptor):
        raise RuntimeError("Injected graph failure")
    manager = NS(run_fullgraph=fail)
    runner = Runner()
    runner.cudagraph_manager = manager
    take = observe_target(Runner)
    desc = NS(num_tokens=8, cg_mode=NS(name="FULL"))
    batch = runner.prepare_inputs(None, None, desc, 0)
    with pytest.raises(RuntimeError):
        manager.run_fullgraph(desc)
    assert take(batch)["replays"] == 0


def test_archive_refuses_link_and_changed_bytes(tmp_path):
    from zipfile import ZipFile, ZipInfo
    from cdna2.io import sha
    from scripts.mini_study_package import extract_archive
    package = tmp_path/"mini-study.zip"
    with ZipFile(package, "x") as z:
        member = ZipInfo("link.py")
        member.external_attr = 0o120777 << 16
        z.writestr(member, "target")
    checksum = sha(package)
    (tmp_path/"mini-study.zip.sha256").write_text(checksum+"  mini-study.zip")
    (tmp_path/"manifest.sha256").write_text("0"*64)
    with pytest.raises(ValueError, match="Unsafe ZIP"):
        extract_archive(tmp_path, tmp_path/"link", checksum)
    with package.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="Wrong archive"):
        extract_archive(tmp_path, tmp_path/"changed", checksum)


def test_check_step_rejects_mixed_and_saves_only_scalars(tmp_path):
    from scripts.mini_headroom import check_step
    slot = dict(owner_sha256="private")
    call = dict(has_prefill=True, is_prefilling=[False,True], padded=40, width=40)
    worker = dict(target=dict(mode="NONE", replays=0, padded=40), slots=[slot,slot])
    with pytest.raises(ValueError, match="Mixed prefill"):
        check_step(tmp_path,"measured-1",dict(seq=3, slots=[slot]),call,worker)
    assert read(tmp_path/"first-failure.json") == dict(phase="measured-1",sequence=3,
                                                       width=40,padded=40,replays=0)


def test_staggered_admission_is_not_a_decode_replay(tmp_path):
    from scripts.mini_headroom import check_step
    from copy import deepcopy
    decode = dict(owner_sha256="a", admitted=False, prompt_tokens=32, computed=32, output_tokens=0,
                  placeholders=1, pending_steps=1, width=8, incoming=7, max_tokens=256)
    new = [dict(decode, owner_sha256=k, admitted=True, computed=0, pending_steps=0,
                placeholders=0, width=32, incoming=0) for k in "bcd"]
    slots = [decode, *new]
    call = dict(has_prefill=True, is_prefilling=[False,True,True,True], padded=104, width=104,
                decode_graph_eligible=False, requested_steps=7)
    worker = dict(target=dict(mode="NONE", replays=0, padded=104), slots=slots,
                  replays=1, execution="decode-graph", graph_reqs=4)
    issue = dict(seq=31, slots=slots)
    check_step(tmp_path, "measured-0", issue, call, worker)
    for prefix in (16384, 262144):
        for s in new:
            s.update(computed=prefix, prompt_tokens=prefix+32)
        decode.update(computed=prefix+32, prompt_tokens=prefix+32)
        check_step(tmp_path, "measured-11", issue, call, worker)
    for edit in (lambda i,c,w: i["slots"][1].update(admitted=False),
                 lambda i,c,w: i["slots"][1].update(computed=0),
                 lambda i,c,w: i["slots"][1].update(incoming=1),
                 lambda i,c,w: i["slots"][0].update(width=2),
                 lambda i,c,w: c.update(decode_graph_eligible=True),
                 lambda i,c,w: w.update(replays=0),
                 lambda i,c,w: w["target"].update(mode="FULL", replays=1)):
        args = deepcopy((issue,call,worker))
        edit(*args)
        with pytest.raises(ValueError):
            check_step(tmp_path, "measured-11", *args)

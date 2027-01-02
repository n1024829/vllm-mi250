"""Use the pinned scheduler and hybrid manager without allocating GPU pages."""

from types import SimpleNamespace as NS

import pytest
import torch

from vllm_cdna2.models.mistral5_nano import integration as api
from vllm_cdna2.models.mistral5_nano import prefix_reuse as reuse
from vllm_cdna2.models.mistral5_nano.prefix_reuse import BLOCK, Session


def config(monkeypatch, slots=1):
    monkeypatch.setenv(reuse.FLAG, "1")
    monkeypatch.setenv("VLLM_CDNA2_NANO_4K", "1")
    monkeypatch.setenv("VLLM_CDNA2_NANO_C4_EAGER", str(int(slots == 4)))
    monkeypatch.setattr(api, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(api, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(api, "Bank", lambda *args: NS())
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: NS(gcnArchName="gfx90a"))
    args = reuse.settings("nano", slots, reuse=True)
    return NS(
        model_config=NS(enforce_eager=True, dtype=torch.bfloat16, max_model_len=4096),
        parallel_config=NS(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            enable_expert_parallel=False,
        ),
        num_speculative_tokens=0,
        num_hash_lookahead_tokens=0,
        cache_config=NS(
            **args,
            use_replayssm=False,
            prefix_match_unit=None,
            enable_mamba_shared_prefix_checkpoint=False,
            block_size=16,
            mamba_block_size=None,
            mamba_page_size_padded=None,
        ),
        scheduler_config=NS(**args, long_prefill_token_threshold=0),
        compilation_config=NS(static_forward_context={}),
        device_config=NS(device="cuda"),
    )


@pytest.mark.parametrize(
    "name,value",
    [
        ("cache_config.enable_prefix_caching", False),
        ("cache_config.prefix_match_unit", 64),
        ("cache_config.use_replayssm", True),
        ("cache_config.prefix_caching_hash_algo", "xxhash"),
        ("cache_config.prefix_cache_retention_interval", 0),
        ("scheduler_config.async_scheduling", True),
        ("scheduler_config.disable_hybrid_kv_cache_manager", True),
        ("scheduler_config.max_num_seqs", 2),
        ("scheduler_config.enable_chunked_prefill", False),
        ("scheduler_config.max_num_batched_tokens", 256),
        ("model_config.max_model_len", 8192),
        ("parallel_config.tensor_parallel_size", 2),
        ("num_speculative_tokens", 1),
        ("num_hash_lookahead_tokens", 1),
        ("kv_transfer_config", object()),
        (reuse.FLAG, "0"),
        (reuse.FLAG, "true"),
        ("VLLM_CDNA2_NANO_LONG_CONTEXT", "8192"),
        ("VLLM_CDNA2_NANO_GRAPH_4K", "1"),
        ("VLLM_CDNA2_NANO_4K", "0"),
        ("VLLM_CDNA2_NANO_C4_EAGER", "1"),
        ("VLLM_CDNA2_MOONCAKE", "1"),
    ],
)
def test_exclude_other_profiles(monkeypatch, name, value):
    cfg = config(monkeypatch)
    if name.startswith("VLLM_"):
        monkeypatch.setenv(name, value)
    else:
        obj, _, field = name.rpartition(".")
        setattr(getattr(cfg, obj) if obj else cfg, field, value)
    with pytest.raises(ValueError, match="prefix|PREFIX"):
        api.CDNA2NanoForCausalLM(vllm_config=cfg)
    assert not cfg.compilation_config.static_forward_context


def hybrid(monkeypatch, slots):
    from vllm.utils.hashing import get_hash_fn_by_name
    from vllm.v1.core import kv_cache_utils as utils
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup

    cfg = config(monkeypatch, slots)
    target = api.CDNA2NanoForCausalLM(vllm_config=cfg)
    assert target.local_prefix and target.candidate and target.decode_graph is None
    cache = cfg.cache_config
    cache.block_size = target.get_packed_hybrid_block_size(cfg, 660, 887808, 16)
    assert cache.block_size == BLOCK
    layers = cfg.compilation_config.static_forward_context
    sparse = next(layer for layer in layers.values() if isinstance(layer, api.SparseLayer))
    with pytest.raises(ValueError, match="matching"):
        sparse.get_kv_cache_config(cfg)
    cache.mamba_block_size = BLOCK
    groups = []
    for kind in (api.SparseLayer, api.RecurrentLayer):
        entries = [
            (name, layer.get_kv_cache_config(cfg))
            for name, layer in layers.items()
            if isinstance(layer, kind)
        ]
        for i in range(0, len(entries), 8):
            groups.append(KVCacheGroup.from_layers(dict(entries[i : i + 8])))
    assert [g.page_size_bytes for g in groups] == [7434240] + [7102464] * 4
    spec = KVCacheConfig(
        num_blocks=80,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
        prefix_cache_retention_interval=cache.prefix_cache_retention_interval,
    )
    manager = KVCacheManager(spec, 4096, BLOCK, BLOCK)
    fn = get_hash_fn_by_name("sha256")
    for attr in ("NONE_HASH", "_NONE_HASH_SEED"):
        monkeypatch.setattr(utils, attr, getattr(utils, attr, None), raising=False)
    utils.init_none_hash(fn)
    return cfg, manager, utils.get_request_block_hasher(BLOCK, fn)


def request(hasher, session, ids, rid):
    from vllm import SamplingParams
    from vllm.v1.request import Request

    prompt = session.prompt(ids)
    return Request(
        rid,
        prompt["prompt_token_ids"],
        SamplingParams(max_tokens=8),
        None,
        cache_salt=prompt["cache_salt"],
        block_hasher=hasher,
    )


def populate(cfg, manager, req):
    from vllm.v1.core.sched.scheduler import Scheduler

    scheduler = NS(
        cache_config=cfg.cache_config,
        scheduler_config=cfg.scheduler_config,
        max_num_scheduled_tokens=512,
        block_size=BLOCK,
        hash_block_size=BLOCK,
        num_hash_lookahead_tokens=0,
        mamba_partial_cache_hit=False,
        mamba_has_prefill_checkpoint_blocks=False,
        mamba_shared_prefix_checkpoint=False,
    )
    assert manager.get_computed_blocks(req)[1] == 0
    sizes = []
    while req.num_computed_tokens < req.num_tokens:
        manager.new_step_starts()
        size = Scheduler._mamba_block_aligned_split(
            scheduler, req, min(512, req.num_tokens - req.num_computed_tokens)
        )
        assert size > 0 and manager.allocate_slots(req, size) is not None
        req.num_computed_tokens += size
        sizes.append(size)
    manager.free(req)
    manager.new_step_starts()
    assert sizes == [512, 512, 384] * 2 + [3]


def test_two_boundaries_and_last_token(monkeypatch):
    cfg, manager, hasher = hybrid(monkeypatch, 1)
    session = Session()
    ids = list(range(2 * BLOCK + 3))
    populate(cfg, manager, request(hasher, session, ids, "seed"))
    for tokens, expected in [
        (ids, 2 * BLOCK),
        (ids + [33], 2 * BLOCK),
        (ids[:-3], BLOCK),
        (ids[:BLOCK], 0),
        (ids[: BLOCK + 1], BLOCK),
        (ids[: BLOCK + 7] + [33] + ids[BLOCK + 8 :], BLOCK),
        ([77] + ids[1:], 0),
        (ids[:-1] + [77], 2 * BLOCK),
    ]:
        assert manager.get_computed_blocks(request(hasher, session, tokens, "probe"))[1] == expected
    assert manager.get_computed_blocks(request(hasher, Session(), ids, "retired"))[1] == 0
    # Evict just one recurrent group. Sparse hits alone cannot resume.
    blocks, hit, _ = manager.get_computed_blocks(request(hasher, session, ids, "probe"))
    assert hit == 2 * BLOCK
    manager.evict_blocks({blocks.get_block_ids()[-1][-1]})
    assert manager.get_computed_blocks(request(hasher, session, ids, "evicted"))[1] == BLOCK
    assert manager.reset_prefix_cache()
    populate(cfg, manager, request(hasher, session, ids, "refill"))


def test_four_live_private_tails(monkeypatch):
    from vllm.v1.attention.backends.utils import mamba_get_block_table_tensor

    cfg, manager, hasher = hybrid(monkeypatch, 4)
    ids = list(range(2 * BLOCK + 3))
    sessions = [Session() for _ in range(4)]
    for i, session in enumerate(sessions):
        populate(cfg, manager, request(hasher, session, ids, f"seed-{i}"))
    live = []
    owners = set()
    for i, session in enumerate(sessions):
        req = request(hasher, session, ids + [i], f"fork-{i}")
        blocks, hit, _ = manager.get_computed_blocks(req)
        assert hit == 2 * BLOCK
        assert manager.allocate_slots(req, 4, hit, blocks) is not None
        table = manager.get_block_ids(req.request_id)
        owned = {b for group in table for b in group if b}
        assert owned.isdisjoint(owners)
        owners.update(owned)
        assert len({g[-1] for g in table}) == 5
        for group, row in zip(manager.kv_cache_config.kv_cache_groups[1:], table[1:], strict=True):
            state = mamba_get_block_table_tensor(
                torch.tensor([row]), torch.tensor([hit + 4]), group.distinct_specs[0], True, 0
            )
            assert state.item() == row[-1] and row[-1] != row[-2] and min(row[-2:]) > 0
        live.append(req)
    manager.free(live.pop(0))
    manager.new_step_starts()
    refill = request(hasher, sessions[0], ids + [99], "after-cancel")
    blocks, hit, _ = manager.get_computed_blocks(refill)
    assert hit == 2 * BLOCK and manager.allocate_slots(refill, 4, hit, blocks) is not None
    for req in [refill, *reversed(live)]:
        manager.free(req)
    assert manager.reset_prefix_cache()


def test_pressure_forces_cold_refill(monkeypatch):
    cfg, manager, hasher = hybrid(monkeypatch, 1)
    ids = list(range(2 * BLOCK + 3))
    session = Session()
    populate(cfg, manager, request(hasher, session, ids, "seed"))
    assert manager.get_computed_blocks(request(hasher, session, ids, "hit"))[1] == 2 * BLOCK
    for i in range(12):
        populate(cfg, manager, request(hasher, Session(), ids, f"churn-{i}"))
    populate(cfg, manager, request(hasher, session, ids, "cold"))
    assert manager.get_computed_blocks(request(hasher, session, ids, "warm"))[1] == 2 * BLOCK


class Stream:
    def __init__(self, cfg):
        self.vllm_config = cfg
        self.live = {}
        self.cancelled = []
        self.hit = BLOCK
        self.score = -1.0

    def add_request(self, rid, prompt, params):
        assert prompt["cache_salt"] and params.max_tokens == 2
        self.live[rid] = (prompt["prompt_token_ids"], 1)

    def has_unfinished_requests(self):
        return bool(self.live)

    def abort_request(self, rids):
        self.cancelled.extend(rids)
        for rid in rids:
            self.live.pop(rid, None)

    def step(self):
        rows = []
        for rid, (ids, n) in list(self.live.items()):
            out = NS(
                token_ids=[11] * n,
                logprobs=[{11: NS(logprob=self.score)}] * n,
                finish_reason="length" if n == 2 else None,
            )
            rows.append(
                NS(
                    request_id=rid,
                    prompt_token_ids=ids,
                    num_cached_tokens=self.hit,
                    finished=n == 2,
                    outputs=[out],
                )
            )
            if n == 2:
                del self.live[rid]
            else:
                self.live[rid] = (ids, n + 1)
        return rows


def test_scored_turns_and_bad_receipts(monkeypatch):
    engine = Stream(config(monkeypatch, 4))
    ref = dict(tokens=[11, 11], scores=[-1.0, -1.0], finish="length")
    turns = {str(i): (Session(), [1] * BLOCK + [i], BLOCK, ref) for i in range(4)}
    result = reuse.run_turns(engine, turns, cancel="2")
    assert result["2"]["cancelled"] and engine.cancelled == ["2"]
    assert all(result[i]["tokens"] == [11, 11] for i in ("0", "1", "3"))
    with pytest.raises(ValueError, match="control"):
        reuse.run_turns(engine, {**turns, "1": turns["0"]})
    engine.hit = 0
    with pytest.raises(ValueError, match="hit"):
        reuse.run_turns(engine, turns)
    assert not engine.live
    engine.hit = BLOCK
    engine.score = float("nan")
    with pytest.raises(ValueError, match="scores"):
        reuse.run_turns(engine, turns)
    cold = Session()
    engine.hit = 0
    engine.score = -1.0
    engine.vllm_config.cache_config.enable_prefix_caching = False
    assert reuse.run_turns(engine, {"off": (cold, [1] * BLOCK + [2], 0, ref)})["off"]["reused"] == 0


@pytest.mark.parametrize("bad_score", [float("nan"), -1.11])
def test_bad_live_score_cannot_be_hidden_by_a_correct_final_row(monkeypatch, bad_score):
    class Transient(Stream):
        def step(self):
            rows = super().step()
            if not rows[0].finished:
                rows[0].outputs[0].logprobs[0][11].logprob = bad_score
            return rows

    engine = Transient(config(monkeypatch, 4))
    ref = dict(tokens=[11, 11], scores=[-1.0, -1.0], finish="length")
    turns = {str(i): (Session(), [1] * BLOCK + [i], BLOCK, ref) for i in range(4)}
    with pytest.raises(ValueError, match="scores"):
        reuse.run_turns(engine, turns)
    assert set(engine.cancelled) == turns.keys() and not engine.live

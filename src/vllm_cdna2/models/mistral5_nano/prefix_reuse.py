"""Private, engine-local full-page reuse for the ordered Nano target."""

import os
import secrets

FLAG = "VLLM_CDNA2_NANO_PREFIX_4K"
BLOCK = 1408


def settings(model, slots, *, reuse):
    """Build matching eager engine arguments for separate fresh workers."""
    from .qualification import settings as baseline

    if type(slots) is not int or slots not in (1, 4) or type(reuse) is not bool:
        raise ValueError("Expected one or four Nano sessions and explicit reuse")
    args = baseline(model, 0)
    args.update(max_num_seqs=slots, async_scheduling=False)
    if reuse:
        # Keep both complete checkpoints, including the earlier one at a fork.
        args.update(
            enable_prefix_caching=True,
            prefix_cache_retention_interval=None,
            prefix_caching_hash_algo="sha256",
            disable_hybrid_kv_cache_manager=False,
        )
    return args


def enabled(cfg, *, draft, mooncake):
    flag = os.getenv(FLAG, "0")
    if flag == "0":
        return False

    from . import arithmetic

    cache = cfg.cache_config
    scheduler = cfg.scheduler_config
    slots = scheduler.max_num_seqs
    if (
        flag != "1"
        or draft
        or mooncake
        or os.getenv("VLLM_CDNA2_NANO_4K") != "1"
        or os.getenv("VLLM_CDNA2_NANO_LONG_CONTEXT") is not None
        or os.getenv("VLLM_CDNA2_NANO_C4_EAGER", "0") != ("1" if slots == 4 else "0")
        or os.getenv("VLLM_CDNA2_NANO_FINALIST", "off") != "off"
        or os.getenv("VLLM_CDNA2_NANO_INDEX", "scalar") != "scalar"
        or os.getenv("VLLM_CDNA2_NANO_VOCAB_HEAD", "off") != "off"
        or any(
            os.getenv("VLLM_CDNA2_NANO_" + name, "0") != "0"
            for name in ("GRAPH_4K", "PREFILL_4K", "MXFP4_STREAM", "SHORT_GRAPH")
        )
        or arithmetic.selected()
        or cfg.model_config.max_model_len != 4096
        or cfg.num_speculative_tokens != 0
        or cfg.num_hash_lookahead_tokens != 0
        or cfg.parallel_config.tensor_parallel_size != 1
        or slots not in (1, 4)
        or scheduler.max_num_batched_tokens != 512
        or scheduler.enable_chunked_prefill is not True
        or scheduler.async_scheduling is not False
        or scheduler.disable_hybrid_kv_cache_manager is not False
        or cache.enable_prefix_caching is not True
        or cache.prefix_caching_hash_algo != "sha256"
        or cache.prefix_match_unit not in (None, BLOCK)
        or cache.prefix_cache_retention_interval is not None
        or cache.enable_mamba_shared_prefix_checkpoint
    ):
        raise ValueError(f"{FLAG} requires isolated eager Nano 4K full-page caching")
    return True


def check_layout(cache):
    # The platform resolves the packed block *after* model construction.
    if (
        cache.block_size != BLOCK
        or cache.mamba_block_size != BLOCK
        or cache.prefix_match_unit not in (None, BLOCK)
        or not cache.enable_prefix_caching
    ):
        raise ValueError("Nano prefix reuse requires matching 1408-token sparse and recurrent pages")


class Session:
    """One trusted conversation generation. Discard on retirement or reset."""

    def __init__(self):
        self._salt = secrets.token_hex(32)

    def prompt(self, ids):
        from vllm.inputs.engine import tokens_input

        tokens = list(ids)
        if not 0 < len(tokens) < 4096 or any(type(t) is not int or not 0 <= t < 262144 for t in tokens):
            raise ValueError("Invalid Nano turn")
        return tokens_input(tokens, cache_salt=self._salt)


def run_turns(engine, turns, *, cancel=None):
    """Check a scored greedy burst against cold controls, including actual hits.

    Map unique request IDs to (session, prompt IDs, expected hit, cold row).
    Pass a fresh session for full recomputation. Never persist salts.
    """
    from .nano_full import require
    from .qualification import check_pair
    from .qualification_worker import sampling

    cfg = engine.vllm_config
    require(
        len(turns) in (1, 4)
        and len(turns) <= cfg.scheduler_config.max_num_seqs
        and not engine.has_unfinished_requests()
        and (cancel is None or cancel in turns),
        "Expected an idle Nano engine and one or four turns",
    )
    pending = {}
    salts = set()
    for rid, (session, ids, hit, ref) in turns.items():
        prompt = session.prompt(ids)
        n = len(prompt["prompt_token_ids"])
        cap = len(ref["tokens"])
        require(
            type(rid) is str
            and rid
            and prompt["cache_salt"]
            and prompt["cache_salt"] not in salts
            and type(hit) is int
            and 0 <= hit < n
            and hit % BLOCK == 0
            and (not hit or cfg.cache_config.enable_prefix_caching)
            and 0 < cap <= 4096 - n
            and (rid != cancel or cap > 1)
            and ref["finish"] in ("stop", "length"),
            "Invalid Nano turn control",
        )
        check_pair(ref, ref)
        salts.add(prompt["cache_salt"])
        pending[rid] = (prompt, sampling(cap))
    results = {}
    overlap = False
    try:
        for rid, (prompt, params) in pending.items():
            engine.add_request(rid, prompt, params)
        while engine.has_unfinished_requests():
            rows = engine.step()
            overlap |= {row.request_id for row in rows if row.outputs[0].token_ids} == turns.keys()
            for row in rows:
                rid = row.request_id
                require(rid in pending, "Unexpected Nano continuation")
                prompt, _ = pending[rid]
                _, _, hit, ref = turns[rid]
                (out,) = row.outputs
                tokens = list(out.token_ids)
                require(
                    list(row.prompt_token_ids) == prompt["prompt_token_ids"]
                    and row.num_cached_tokens == hit
                    and tokens == ref["tokens"][: len(tokens)],
                    "Wrong Nano prefix, hit or decision",
                )
                if not row.finished and not tokens:
                    continue
                scores = [float(d[t].logprob) for d, t in zip(out.logprobs, tokens, strict=True)]
                cancelled = rid == cancel
                result = dict(
                    tokens=tokens, scores=scores, finish=out.finish_reason, reused=hit, cancelled=cancelled
                )
                if not row.finished:
                    # Check cumulative scores before the next engine step can replace them.
                    prefix = dict(
                        tokens=ref["tokens"][: len(tokens)], scores=ref["scores"][: len(tokens)], finish=None
                    )
                    check_pair(result, prefix)
                    if not cancelled:
                        continue
                    engine.abort_request([rid])
                else:
                    require(not cancelled, "Missing live Nano cancellation")
                    check_pair(result, ref)
                results[rid] = result
                del pending[rid]
        require(overlap and not pending, "Missing joint Nano progress")
        return results
    finally:
        if pending and engine.has_unfinished_requests():
            engine.abort_request(list(pending))

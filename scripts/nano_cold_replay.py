"""Isolated Nano study. Feed a complete cold prompt to an already captured body."""

from vllm_cdna2.models.mistral5_nano.layout import layers


def _slot(meta, count, n):
    if (
        meta.num_prefills != 1
        or meta.num_prefill_tokens != n
        or meta.num_actual_tokens != n
        or meta.num_decodes
        or meta.num_spec_decodes
        or meta.spec_state_indices_tensor is not None
        or meta.num_accepted_tokens is not None
        or meta.non_spec_token_indx is not None
        or meta.non_spec_state_indices_tensor is None
        or meta.has_initial_state is None
        or meta.has_initial_state.tolist() != [False]
        or meta.non_spec_query_start_loc is None
        or meta.non_spec_query_start_loc.tolist() != [0, n]
    ):
        raise ValueError("Expected one cold recurrent slot")
    ids = meta.non_spec_state_indices_tensor.tolist()
    if len(ids) != 1 or type(ids[0]) is not int or not 0 < ids[0] < count:
        raise ValueError("Invalid recurrent slot")
    return ids[0]


def _page(meta, pool, dst, n):
    if (
        meta.is_prefilling is None
        or meta.is_prefilling.tolist() != [True]
        or meta.table.shape != dst.table.shape
        or len(meta.table) != 1
        or not n <= meta.maximum <= dst.maximum == 128
        or pool.p < 128
        or meta.ends.tolist() != list(range(1, n + 1))
        or meta.requests.tolist() != [0] * n
    ):
        raise ValueError("Expected one complete cold sparse prefix")
    block = meta.table[0, 0].item()
    if type(block) is not int or not 0 < block < len(pool.cache):
        raise ValueError("Invalid physical page")
    start = block * pool.p
    if meta.slots.tolist() != list(range(start, start + n)):
        raise ValueError("Wrong physical slots")
    for src, out in zip(
        (meta.table, meta.slots, meta.requests, meta.ends),
        (dst.table, dst.slots, dst.requests, dst.ends),
        strict=True,
    ):
        if src.device != out.device or src.dtype != out.dtype:
            raise ValueError("Incompatible sparse inputs")


def _prepare(buffers, lookup, n):
    """Validate all live bindings before writing even the first layer."""
    from vllm_cdna2.models.mistral5_nano.ordered_graph import address

    if n not in (6, 7) or buffers.limit != 128 or buffers.rows != 1 or buffers.zero:
        raise ValueError("Expected short single-row capture")
    groups, slots, recurrent, sparse = {}, {}, [], []
    for i, kind, _ in layers():
        if kind == "-":
            continue
        pool, meta = lookup(i)
        group = groups.setdefault((kind, id(meta)), i)
        if meta is None or group != buffers.groups[i]:
            raise ValueError("Changed metadata grouping")
        dst = buffers.inputs[group]
        if kind == "M":
            if tuple(map(address, pool)) != buffers.cache[i]:
                raise ValueError("Changed recurrent cache")
            conv, state = pool
            if len(conv) != len(state) or conv.shape[1] != 3:
                raise ValueError("Wrong target-only cache")
            if i == group:
                slots[group] = _slot(meta, len(conv), n)
            if slots[group] >= len(conv):
                raise ValueError("Incompatible recurrent capacity")
            recurrent.append((conv, state, slots[group], dst if i == group else None))
        else:
            if (
                pool.draft
                or (address(pool.cache), pool.index_mode) != buffers.cache[i]
                or pool.p != buffers.pools[i].p
                or len(pool.cache) != len(buffers.pools[group].cache)
            ):
                raise ValueError("Changed sparse cache")
            if i == group:
                _page(meta, pool, dst, n)
                sparse.append((meta, dst))
    if len(recurrent) != 32 or not sparse:
        raise ValueError("Missing Nano cache layers")
    return recurrent, sparse


def _run(graph, ordered, x, plan, observe):
    import torch

    def refuse_capture(_):
        raise RuntimeError("Cold replay cannot capture a new graph")

    # A partial submission may have mutated recurrent or sparse state.
    # Leave failed set on any exception, even a failed output copy.
    graph.failed = True
    recurrent, sparse = plan
    for conv, state, slot, dst in recurrent:
        conv[slot].zero_()
        state[slot].zero_()
        if dst is not None:
            dst.fill_(slot)
    for meta, dst in sparse:
        dst.table.copy_(meta.table)
        dst.requests.zero_()
    outputs = []
    for j, row in enumerate(x.split(1)):
        for meta, dst in sparse:
            dst.slots.copy_(meta.slots[j : j + 1])
            dst.ends.copy_(meta.ends[j : j + 1])
        before = graph.body.calls
        output = graph.body.run(refuse_capture, row)
        if graph.body.calls != before + 1:
            raise RuntimeError("Missing body replay")
        # Match the ordinary single-row path's completion boundary. Without
        # a sampler, the next row would immediately reuse the graph inputs.
        # Include the wait in the timed path, even without an observer.
        graph.owner.synchronize()
        graph.replay_count += 1
        ordered.fusion.note_replays(1)
        ordered.experiments.note_replays(1)
        outputs.append(output)
        if observe is not None:
            observe(j, output)
    result = torch.cat(outputs)
    # Leave the single prompt logits call on the ordinary eager path.
    graph.failed = False
    return result


def prompt(target, engine, x, *, observe=None):
    """Called only by the diagnostic worker in place of its first eager body."""
    import torch

    from vllm_cdna2.models.mistral5_nano.ordered_graph import address

    bank = target.model
    graph = target.decode_graph
    config = engine.vllm_config
    if (
        graph is None
        or graph.failed
        or graph.pending_head
        or graph.rows != 1
        or graph.four
        or graph.zero
        or graph.body is None
        or graph.body.graph is None
        or graph.head is None
        or graph.head.graph is None
        or graph.inputs is None
        or graph.identity != (bank, bank.ordered, address(target.lm_head.weight))
        or not target.candidate
        or not target.prefill
        or target.draft
        or target.context_limit != 4096
        or target.tp != 1
        or bank.tp != 1
        or bank.observer is not None
        or not bank.serial_projections
        or not getattr(bank.ordered, "fusion", None)
        or not getattr(bank.ordered, "experiments", None)
        or config.num_speculative_tokens
        or config.cache_config.enable_prefix_caching
        or config.scheduler_config.max_num_batched_tokens != 512
        or config.scheduler_config.max_num_seqs != 2
        or x.shape != (len(x), 3072)
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or graph.owner != torch.cuda.current_stream(x.device)
        or torch.cuda.is_current_stream_capturing()
    ):
        raise ValueError("Expected the captured ordered TP1 Nano graph")
    plan = _prepare(graph.inputs, target.lookup, len(x))
    return _run(graph, bank.ordered, x, plan, observe)

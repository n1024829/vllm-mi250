# SPDX-License-Identifier: Apache-2.0
"""Opt-in short target graph for the ordered Nano 4K profile."""

from collections import Counter

from vllm_cdna2.models.mistral5_nano.layout import layers, schema

FLAG = "VLLM_CDNA2_NANO_SHORT_GRAPH"
# Signed (output width, input width) products in one complete TP1 decode.
PANEL_SITES = {(4096, 3072): 36, (3072, 4096): 36, (12288, 3072): 4, (3072, 12288): 4}
NARROW_SITES = {(256, 3072): 16, (512, 3072): 8}
NARROW_KEYS = (".attention.wk.weight", ".attention.wv.weight", ".attention.indexer.wq_b.weight")


def _panel_plan(narrow=False):
    sites = PANEL_SITES | NARROW_SITES if narrow else PANEL_SITES
    plan = tuple(
        (key.removesuffix(".weight"), shape)
        for key, (_, shape, _) in schema()
        if shape in PANEL_SITES or (narrow and shape in NARROW_SITES and key.endswith(NARROW_KEYS))
    )
    if Counter(shape for _, shape in plan) != sites or len({name for name, _ in plan}) != len(plan):
        raise RuntimeError("Unexpected Nano panel inventory")
    return plan


def configure(value, target, cfg, *, experiments, fusion, prefill_kernel):
    """Apply after the normal router, fusion and vocabulary checks."""
    from vllm_cdna2.models.mistral5_nano.vocab_head import CACHED_FP32, PACKED_BF16

    graph = target.decode_graph
    if (
        value not in ("1", "panels", "residual", "stream", "fold", "gdp32", "narrow")
        or not target.candidate
        or target.draft
        or target.tp != 1
        or not target.prefill
        or target.context_limit != 4096
        or (
            target.vocab_head_mode != CACHED_FP32
            and not (value == "narrow" and target.vocab_head_mode == PACKED_BF16)
        )
        or graph is None
        or graph.zero
        or graph.four
        or graph.rows != 1
        or graph.medium
        or graph.batch_reads
        or prefill_kernel != "off"
        or fusion != (True, True)
        or experiments != (True,)
        or cfg.num_speculative_tokens
        or cfg.cache_config.enable_prefix_caching
        or getattr(cfg, "kv_transfer_config", None) is not None
        or cfg.scheduler_config.max_num_seqs != 2
        or cfg.scheduler_config.max_num_batched_tokens != 512
        or cfg.model_config.max_model_len != 4096
    ):
        raise ValueError(f"{FLAG} requires the fused, cached Nano 4K TP1 target graph")
    return ShortGraph(
        parallel=value != "1",
        residual=value in ("residual", "stream", "fold", "gdp32", "narrow"),
        stream=value in ("stream", "fold", "gdp32", "narrow"),
        fold=value in ("fold", "gdp32", "narrow"),
        gdp32=value in ("gdp32", "narrow"),
        narrow=value == "narrow",
    )


class ShortGraph:
    """Instance-local dispatch. Only enter during width-128 warm-up and capture."""

    def __init__(
        self, *, parallel=False, residual=False, stream=False, fold=False, gdp32=False, narrow=False
    ):
        if narrow and not gdp32:
            raise ValueError("Narrow Nano panels require GDP prefetch")
        self.narrow = narrow
        if gdp32 and not fold:
            raise ValueError("Nano GDP prefetch requires the folded router")
        self.gdp32 = gdp32
        if fold and not stream:
            raise ValueError("Nano router fold requires expert streaming")
        self.fold = fold
        if stream and not residual:
            raise ValueError("Nano expert streaming requires residual fusion")
        self.experts = tuple(f"layers.{i}." for i, _, moe in layers() if moe) if stream else ()
        self.expert_calls = self.router_calls = 0
        self.stream_dispatch = Counter()
        self._stream = None
        if residual and not parallel:
            raise ValueError("Nano residual fusion requires parallel panels")
        self.residual = residual
        self.residual_counts = None
        self.panel_plan = _panel_plan(narrow) if parallel else ()
        self.panel_calls = self.panel_launch_pairs = 0
        self.windows = tuple(f"layers.{i}.attention." for i, kind, _ in layers() if kind == "M")
        self.active = False
        self.calls = self.softmax_calls = self.prefetch_calls = 0
        self.warmups = self.captures = self.replays = 0
        self.prompts = self.prompt_rows = 0

    def forward(self, fn, *, capture):
        if self.active:
            raise RuntimeError("Nested Nano short graph")
        self.active = True
        self.expert_calls = self.router_calls = 0
        self.stream_dispatch.clear()
        self.residual_counts = None
        self.panel_calls = 0
        self.calls = self.softmax_calls = self.prefetch_calls = 0
        try:
            result = fn()
            if (
                self.calls != len(self.windows)
                or self.prefetch_calls != (len(self.windows) if self.gdp32 else 0)
                or self.softmax_calls != 8
                or self.panel_calls != len(self.panel_plan)
                or (self.residual and self.residual_counts != (72, 101, 72))
                or (self.fold and self.router_calls != 28)
                or (self.experts and (self.expert_calls != 28 or self.stream_dispatch != {"stream": 56}))
            ):
                raise RuntimeError("Incomplete Nano short graph dispatch")
            if capture:
                self.captures += 1
            else:
                self.warmups += 1
            return result
        finally:
            self.active = False

    def bind(self, fn):
        import torch

        def run(x):
            return self.forward(lambda: fn(x), capture=torch.cuda.is_current_stream_capturing())

        return run

    def projector(self, name, weight, original):
        """Keep activation and MX preparation in the normal dense launcher."""
        if not self.active or not self.panel_plan:
            return original
        shape = tuple(weight.shape)
        if shape not in PANEL_SITES and not (
            self.narrow and shape in NARROW_SITES and (name + ".weight").endswith(NARROW_KEYS)
        ):
            return original
        if self.panel_calls >= len(self.panel_plan) or self.panel_plan[self.panel_calls] != (
            name,
            shape,
        ):
            raise RuntimeError("Unexpected Nano panel order")
        return self._panel

    def _panel(self, x, weight, scales, ids, out, mode):
        if not self.active or not self.panel_plan or ids is not scales or out.dtype != x.dtype:
            raise RuntimeError("Unexpected Nano panel projection")
        if self.narrow and tuple(weight.shape) in NARROW_SITES:
            from vllm_cdna2.models.mistral5_nano.parallel_panels import launch_narrow as launch
        else:
            from vllm_cdna2.models.mistral5_nano.parallel_panels import launch

        parts, fold = launch(x, weight, scales, out, mode=mode)
        if parts.n_spills or fold.n_spills:
            raise RuntimeError("Parallel Nano projection spilled")
        self.panel_calls += 1
        self.panel_launch_pairs += 1

    def route(self, bank, prefix, shortcut):
        """Skip standalone logits only for the next eligible routed block."""
        experiment = bank.ordered.experiments
        if (
            not self.active
            or not self.fold
            or bank.ordered.short_graph is not self
            or bank.tp != 1
            or not experiment.active
            or not experiment.router
            or self.router_calls != self.expert_calls
            or self.router_calls >= len(self.experts)
            or prefix != self.experts[self.router_calls]
        ):
            raise RuntimeError("Unexpected Nano router fold")
        from vllm_cdna2.models.mistral5_nano.ordered_router_fold import launch

        gains, ids = launch(shortcut, bank[prefix + "gate.weight"], bank[prefix + "router_biases"])
        experiment.note("router")
        self.router_calls += 1
        return gains, ids

    def expert_projector(self, prefix, x, ids, gains, routing):
        """Use the ordered single-row stream only inside this graph body."""
        if (
            not self.active
            or (self.fold and self.router_calls != self.expert_calls + 1)
            or self.expert_calls >= len(self.experts)
            or self.experts[self.expert_calls] != prefix
            or self.stream_dispatch["stream"] != 2 * self.expert_calls
            or x.shape != (1, 768)
            or ids.shape != (1, 10)
            or gains.shape != ids.shape
            or routing is not None
        ):
            raise RuntimeError("Unexpected Nano expert stream dispatch")
        if self._stream is None:
            from vllm_cdna2.models.mistral5_nano.ordered_mx import projector

            self._stream = projector(
                experts=True, four=True, stream=True, expert_dispatch=self.stream_dispatch
            )
        self.expert_calls += 1
        return self._stream

    def probabilities(self, score, live):
        if not self.active or self.softmax_calls >= 8:
            raise RuntimeError("Unexpected Nano short graph softmax")
        from vllm_cdna2.models.mistral5_nano.short_softmax import probabilities

        result = probabilities(score, live)
        self.softmax_calls += 1
        return result

    def project(self, bank, prefix, x):
        if (
            not self.active
            or self.calls >= len(self.windows)
            or prefix != self.windows[self.calls]
            or x.shape != (1, 3072)
        ):
            raise RuntimeError("Unexpected grouped Nano projection")
        from vllm_cdna2.models.mistral5_nano.short_gdp import ROWS, launch

        names = ("wq", "wk", "wv", "w_beta", "w_decay", "wo_gate")
        weights = [bank[prefix + name + ".weight"] for name in names]
        if self.gdp32:
            from vllm_cdna2.models.mistral5_nano import short_gdp_prefetch

            output, kernel = short_gdp_prefetch.launch(x, weights, 32)
            self.prefetch_calls += 1
        else:
            output, kernel = launch(x, weights)
        if kernel.n_spills:
            raise RuntimeError("Grouped Nano projection spilled")
        self.calls += 1
        return output.bfloat16().split((sum(ROWS[:3]), *ROWS[3:]), dim=-1)

    def prompt(self, graph, target, x):
        """Return None only while the normal eager path can still run safely."""
        import torch

        from vllm_cdna2.models.mistral5_nano.ordered_graph import address

        bank = target.model
        if (
            not 2 <= len(x) <= 16
            or x.shape != (len(x), 3072)
            or not x.is_cuda
            or x.dtype != torch.bfloat16
            or bank.observer is not None
            or getattr(bank.ordered, "short_graph", None) is not self
            or graph.rows != 1
            or graph.four
            or graph.zero
            or graph.pending_head
            or not self.captures
            or graph.body is None
            or graph.body.graph is None
            or graph.head is None
            or graph.head.graph is None
            or graph.inputs is None
            or graph.identity != (bank, bank.ordered, address(target.lm_head.weight))
            or graph.owner != torch.cuda.current_stream(x.device)
            or torch.cuda.is_current_stream_capturing()
        ):
            return None
        try:
            plan = _prepare(graph.inputs, target.lookup, len(x))
        except ValueError:
            return None
        # All mutations, including writes to input buffers, follow validation.
        result = _run(graph, bank.ordered, x, plan)
        self.prompts += 1
        self.prompt_rows += len(x)
        self.replays += len(x)
        return result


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

    if not 2 <= n <= 16 or buffers.limit != 128 or buffers.rows != 1 or buffers.zero:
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
                or pool.index_mode != "scalar"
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


def _run(graph, ordered, x, plan):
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
        # Include this wait in first-token latency.
        graph.owner.synchronize()
        graph.replay_count += 1
        ordered.fusion.note_replays(1)
        ordered.experiments.note_replays(1)
        outputs.append(output)
    result = torch.cat(outputs)
    # Leave the single prompt logits call on the ordinary eager path.
    graph.failed = False
    return result

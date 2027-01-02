"""Per-target ordered arithmetic. No global model or kernel replacements."""

import os
from collections import Counter

import torch

from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5_nano.ordered_experiment import Tables
from vllm_cdna2.models.mistral5_nano.sparse import TOP


def context_limit(cfg, *, candidate):
    value = os.getenv("VLLM_CDNA2_NANO_LONG_CONTEXT")
    if value is None:
        return 4096
    if (
        value not in ("8192", "16384", "32768", "65536", "131072", "262144")
        or not candidate
        or os.getenv("VLLM_CDNA2_NANO_FINALIST", "off") != "off"
        or cfg.model_config.max_model_len != int(value)
        or cfg.num_speculative_tokens
        or cfg.scheduler_config.max_num_seqs != 1
        or cfg.scheduler_config.max_num_batched_tokens not in (256, 512)
        or cfg.cache_config.enable_prefix_caching
        or getattr(cfg, "kv_transfer_config", None) is not None
        or os.getenv("VLLM_CDNA2_MOONCAKE", "0") != "0"
        or os.getenv("VLLM_CDNA2_NANO_GRAPH_4K", "0") != "0"
        or os.getenv("VLLM_CDNA2_NANO_PREFILL_4K", "0") != "0"
    ):
        raise ValueError("Nano long context requires an exact single-request eager target profile")
    return int(value)


def prefill_enabled():
    flag = os.getenv("VLLM_CDNA2_NANO_PREFILL_4K", "0")
    if flag not in ("0", "1"):
        raise ValueError("Expected VLLM_CDNA2_NANO_PREFILL_4K=0 or 1")
    if flag == "1" and os.getenv("VLLM_CDNA2_NANO_4K") != "1":
        raise ValueError("Nano prefill requires VLLM_CDNA2_NANO_4K=1")
    return flag == "1"


def locations(pages, batch, selection, start, count, *, packed=False):
    """Read only this request's logical rows, never unused block-table entries."""
    end = start + len(selection)
    req = batch.requests[start:end].long()
    lengths = batch.ends[start:end]
    chosen = selection[:, :count]
    # A long peer must not change the order for a shorter request.
    if packed or batch.maximum > TOP:
        positions = torch.arange(count, device=chosen.device, dtype=chosen.dtype)
    if batch.maximum > TOP:
        causal = torch.where(positions < lengths[:, None], positions, -1)
        chosen = torch.where((lengths <= TOP)[:, None], causal, chosen)
    live = chosen >= 0
    pad = (req == -1) & (lengths == 0)
    ok = ((req >= 0) & (lengths > 0)) | pad
    if packed:
        # Prefill skips whole suffix tiles. A hole followed by a live key
        # would silently drop that key even if the count were correct.
        complete = (lengths.clamp_max(TOP) <= count) & (live == (positions < lengths[:, None])).all(1)
    else:
        complete = live.sum(1) == lengths.clamp_max(TOP)
    ok &= complete & (chosen < lengths[:, None]).all(1)
    torch._assert_async(ok.all(), "Missing causal rows")
    pos = chosen.clamp_min(0).long()
    blocks = batch.table[req.clamp_min(0)[:, None], pos // pages.p].long()
    blocks.masked_fill_(pad[:, None], 0)
    return blocks, pos % pages.p, pad, live


def gather(pages, batch, selection, start, count):
    blocks, offsets, pad, live = locations(pages, batch, selection, start, count)
    rows = pages.kv[blocks, offsets].contiguous()
    # One zero value gives padding a defined softmax even with stale null-page data.
    rows.masked_fill_(pad[:, None, None], 0)
    live[:, 0] |= pad
    return rows, live


FUSION_FLAGS = ("VLLM_CDNA2_NANO_CONV_SILU", "VLLM_CDNA2_NANO_GATED_RMS")
FUSION_LAYERS = 32


def fusion_enabled(name):
    if name not in FUSION_FLAGS:
        raise ValueError(f"Unknown Nano fusion flag: {name}")
    flag = os.getenv(name, "0")
    if flag not in ("0", "1"):
        raise ValueError(f"Expected {name}=0 or 1")
    if flag == "1":
        if os.getenv("VLLM_CDNA2_NANO_4K") != "1":
            raise ValueError(f"{name} requires VLLM_CDNA2_NANO_4K=1")
        if os.getenv("VLLM_CDNA2_NANO_GRAPH_4K") != "1":
            raise ValueError(f"{name} requires VLLM_CDNA2_NANO_GRAPH_4K=1")
    return flag == "1"


def fusion_options():
    return tuple(fusion_enabled(name) for name in FUSION_FLAGS)


def fusion_layout(options, tiles, single, tile, reuse):
    if any(options) and (any(tiles) or single is not None or tile != 16 or reuse):
        raise ValueError("Nano fusion requires default Petit, single and expert layout")


EXPERIMENT_FLAGS = ("VLLM_CDNA2_NANO_FUSED_ROUTER",)


def experiment_enabled(name):
    if name not in EXPERIMENT_FLAGS:
        raise ValueError(f"Unknown Nano experiment flag: {name}")
    flag = os.getenv(name, "0")
    if flag not in ("0", "1"):
        raise ValueError(f"Expected {name}=0 or 1")
    if flag == "1":
        if os.getenv("VLLM_CDNA2_NANO_4K") != "1":
            raise ValueError(f"{name} requires VLLM_CDNA2_NANO_4K=1")
        if os.getenv("VLLM_CDNA2_NANO_GRAPH_4K") != "1":
            raise ValueError(f"{name} requires VLLM_CDNA2_NANO_GRAPH_4K=1")
    return flag == "1"


def experiment_options():
    return tuple(experiment_enabled(name) for name in EXPERIMENT_FLAGS)


def experiment_layout(options, tiles, single, tile, reuse, fusion=(False, False)):
    if len(options) != len(EXPERIMENT_FLAGS):
        raise ValueError("Incomplete Nano experiment options")
    if any(options):
        if any(fusion):
            # Only the complete convolution/RMS baseline is under comparison.
            # Both guards bind the same single-row graph body independently.
            if options != (True,) or fusion != (True, True):
                raise ValueError("Nano router requires fusion disabled or both conv and RMS")
            from vllm_cdna2.models.mistral5_nano import arithmetic, vocab_head

            if (
                arithmetic.selected()
                or os.getenv("VLLM_CDNA2_NANO_INDEX", "scalar") != "scalar"
                or os.getenv("VLLM_CDNA2_NANO_GRAPH_512", "0") != "0"
                or os.getenv("VLLM_CDNA2_NANO_BATCH_READS", "0") != "0"
                or os.getenv(vocab_head.FLAG, vocab_head.OFF) not in (vocab_head.OFF, vocab_head.CACHED_FP32)
                or os.getenv("VLLM_CDNA2_NANO_FINALIST", "off") != "off"
                or os.getenv("VLLM_CDNA2_MOONCAKE", "0") != "0"
            ):
                raise ValueError("Combined Nano router requires the standard ordered graph")
        if mxfp4_options():
            raise ValueError("Nano experiments conflict with Nano MXFP4 stream")
        if sum(bool(value) for value in options) != 1:
            raise ValueError("Nano experiments are independent; enable one at a time")
        if any(tiles) or single is not None or tile != 16 or reuse:
            raise ValueError("Nano experiments require default Petit, single and expert layout")


class FusionDispatch:
    """Bounded fusion dispatch, active only while one graph body executes."""

    KERNELS = ("conv", "rms")

    def __init__(self, *, conv, rms):
        if not (conv or rms):
            raise ValueError("Nano fusion requires at least one enabled kernel")
        self._conv = bool(conv)
        self._rms = bool(rms)
        self._active = False
        self._failed = False
        self._calls = Counter()
        self._warmups = self._captures = self._replays = 0

    @property
    def conv(self):
        return self._conv

    @property
    def rms(self):
        return self._rms

    @property
    def active(self):
        return self._active

    @property
    def failed(self):
        return self._failed

    @property
    def calls(self):
        return {name: self._calls.get(name, 0) for name in self.KERNELS}

    @property
    def warmups(self):
        return self._warmups

    @property
    def captures(self):
        return self._captures

    @property
    def replays(self):
        return self._replays

    def expected(self):
        return {name: FUSION_LAYERS if enabled else 0 for name, enabled in self.enabled.items()}

    @property
    def enabled(self):
        return {"conv": self._conv, "rms": self._rms}

    def note(self, kernel):
        if not self._active:
            raise RuntimeError("Fusion kernel called outside its graph body")
        if not self.enabled.get(kernel):
            raise ValueError(f"Unexpected fused kernel: {kernel}")
        self._calls[kernel] += 1

    def note_replays(self, count):
        if self._failed:
            raise RuntimeError("Nano fusion dispatch failed, restart the engine")
        if type(count) is not int or count < 0:
            raise ValueError("Invalid Nano fusion replay count")
        self._replays += count

    def forward(self, fn, *, capture):
        if self._failed:
            raise RuntimeError("Nano fusion dispatch failed, restart the engine")
        if self._active:
            raise ValueError("Nested Nano fusion dispatch")
        self._active = True
        self._calls.clear()
        try:
            result = fn()
            actual = {name: self._calls.get(name, 0) for name in self.KERNELS}
            expected = self.expected()
            if actual != expected or any(name not in self.KERNELS for name in self._calls):
                raise ValueError(f"Incomplete Nano fusion dispatch: {actual} != {expected}")
            if capture:
                self._captures += 1
            else:
                self._warmups += 1
            return result
        except BaseException:
            self._failed = True
            raise
        finally:
            self._active = False

    def bind(self, forward):
        import torch

        def selected(buf):
            return self.forward(
                lambda: forward(buf),
                capture=torch.cuda.is_current_stream_capturing(),
            )

        return selected

    def receipt(self):
        return dict(
            conv=self._conv,
            rms=self._rms,
            expected=self.expected(),
            warmups=self._warmups,
            captures=self._captures,
            replays=self._replays,
            calls=self.calls,
            active=self._active,
            failed=self._failed,
        )

    def reset(self):
        """Return an idle, healthy dispatch to its fresh pre-run receipt."""
        if self._active:
            raise RuntimeError("Cannot reset active Nano fusion dispatch")
        if self._failed:
            raise RuntimeError("Cannot reset failed Nano fusion dispatch")
        if any(
            type(value) is not int or value < 0 for value in (self._warmups, self._captures, self._replays)
        ):
            raise ValueError("Invalid Nano fusion counters")
        if self._captures > self._warmups:
            raise ValueError("Inconsistent Nano fusion warmup/capture counts")
        if any(name not in self.KERNELS for name in self._calls):
            raise ValueError("Unexpected Nano fusion call")
        calls = self.calls
        if self._warmups == 0:
            if self._replays != 0 or calls != {"conv": 0, "rms": 0}:
                raise ValueError("Inconsistent Nano fusion receipt")
        else:
            if calls != self.expected():
                raise ValueError("Incomplete Nano fusion calls")
            if self._captures == 0 and self._replays != 0:
                raise ValueError("Inconsistent Nano fusion receipt replays")
        self._calls.clear()
        self._warmups = self._captures = self._replays = 0
        return self


def expert_options():
    tile = os.getenv("VLLM_CDNA2_NANO_EXPERT_TILE", "16")
    reuse = os.getenv("VLLM_CDNA2_NANO_EXPERT_REUSE", "0")
    if tile not in ("8", "16", "32") or reuse not in ("0", "1"):
        raise ValueError("Expected expert tile 8/16/32 and reuse 0/1")
    return int(tile), reuse == "1"


def expert_layout(tiles):
    """Validate M2.12 switches against frozen Petit/single layout before weight loads."""
    from vllm_cdna2.models.mistral5_nano.layout import single_widths

    tile, reuse = expert_options()
    single = single_widths(tiles)
    if tile != 16 and (any(tiles) or single is not None):
        raise ValueError("Expert tile width conflicts with Petit tiles")
    return tile, reuse, single


MXFP4_STREAM = "VLLM_CDNA2_NANO_MXFP4_STREAM"


def mxfp4_options():
    """Read the M2.49 stream switch without importing kernels."""
    stream = os.getenv(MXFP4_STREAM, "0")
    if stream not in ("0", "1"):
        raise ValueError(f"Expected {MXFP4_STREAM}=0 or 1")
    return stream == "1"


def mxfp4_layout(tiles, single, tile, reuse, *, fusion=None):
    """Fail closed on unsupported M2.49 combinations before weight loads."""
    stream = mxfp4_options()
    if not stream:
        return False
    if tiles != (0, 0) or single is not None:
        raise ValueError("Nano MXFP4 stream requires default Petit and single layout")
    if tile != 16 or reuse:
        raise ValueError("Nano MXFP4 stream requires default expert layout")
    from vllm_cdna2.models.mistral5_nano import arithmetic

    mode = arithmetic.selected()
    if mode is not None:
        raise ValueError(f"Nano MXFP4 stream conflicts with {arithmetic.FLAGS[mode]}")
    if fusion is None:
        fusion = fusion_options()
    if any(fusion):
        raise ValueError("Nano MXFP4 stream conflicts with Nano fusion switches")
    if any(experiment_options()):
        raise ValueError("Nano MXFP4 stream conflicts with Nano experiment switches")
    return stream


PREFILL_KERNEL = "VLLM_CDNA2_NANO_PREFILL_KERNEL"
C4_RECURRENT = "wide16_expert128_recurrent"
WIDE_EXPERT_KERNELS = ("wide16_expert128", "wide16_expert128_qkv", C4_RECURRENT)
MV_TILES = {
    "mv2": 2,
    "mv4": 4,
    "mv8": 8,
    "mv16": 16,
    "wide16": 16,
    "wide16_expert128": 16,
    "wide16_expert128_qkv": 16,
    C4_RECURRENT: 16,
}


def check_four_prefill(cfg):
    """The measured four-slot profile uses full 512-token chunks."""
    if (
        cfg.model_config.max_model_len != 4096
        or cfg.scheduler_config.max_num_batched_tokens != 512
        or getattr(cfg.scheduler_config, "enable_chunked_prefill", False) is not True
    ):
        raise ValueError(f"{PREFILL_KERNEL} requires four-slot 4K chunked prefill at 512 tokens")


def prefill_kernel(prefill, tiles, single, tile, reuse):
    """Use the verified ordered kernels only in the matching target profile."""
    name = os.getenv(PREFILL_KERNEL)
    if name == "off":
        return name
    if name is None:
        if (
            not prefill
            or os.getenv("VLLM_CDNA2_NANO_4K") != "1"
            or os.getenv("VLLM_CDNA2_NANO_GRAPH_4K") != "1"
        ):
            return "off"
    elif name not in (*MV_TILES, "panel2", "expert128"):
        raise ValueError(f"Unknown {PREFILL_KERNEL}: {name!r}")
    if name == "wide16_expert128_qkv" and (
        os.getenv("VLLM_CDNA2_NANO_4K") != "1"
        or os.getenv("VLLM_CDNA2_NANO_GRAPH_4K") != "1"
        or os.getenv("VLLM_CDNA2_NANO_C4_EAGER", "0") != "0"
        or os.getenv("VLLM_CDNA2_NANO_C4_GRAPH", "0") != "0"
        or os.getenv("VLLM_CDNA2_NANO_LONG_CONTEXT", "0") != "0"
    ):
        raise ValueError(
            "Ordered Nano QKV prefill requires the single-request 4K graph with C4 and long context off"
        )
    # The four-slot graph keeps sparse prefill off. Only the explicit
    # recurrent variant may chunk GDP windows within individual requests.
    if name == C4_RECURRENT and prefill:
        raise ValueError(f"{PREFILL_KERNEL}={name} requires the four-slot graph")
    if not prefill and not (
        name in ("wide16_expert128", C4_RECURRENT)
        and os.getenv("VLLM_CDNA2_NANO_C4_EAGER") == "1"
        and os.getenv("VLLM_CDNA2_NANO_C4_GRAPH") == "1"
        and os.getenv("VLLM_CDNA2_NANO_4K") == "1"
        and os.getenv("VLLM_CDNA2_NANO_GRAPH_4K") == "1"
        and os.getenv("VLLM_CDNA2_NANO_PREFILL_4K", "0") == "0"
    ):
        raise ValueError(f"{PREFILL_KERNEL} requires ordered 4K prefill or the four-slot graph")
    if any(tiles) or single is not None or tile != 16 or reuse:
        if name is None:
            return "off"
        raise ValueError(f"{PREFILL_KERNEL} requires the default expert layout")
    from vllm_cdna2.models.mistral5_nano import arithmetic

    if (
        os.getenv("VLLM_CDNA2_NANO_INDEX", "scalar") != "scalar"
        or os.getenv("VLLM_CDNA2_NANO_VOCAB_HEAD", "off") != "off"
        or os.getenv("VLLM_CDNA2_NANO_GRAPH_512", "0") != "0"
        or os.getenv("VLLM_CDNA2_NANO_BATCH_READS", "0") != "0"
        or os.getenv("VLLM_CDNA2_MOONCAKE", "0") != "0"
        or arithmetic.selected()
        or mxfp4_options()
        or any(experiment_options())
        or any(fusion_options())
        or os.getenv("VLLM_CDNA2_NANO_FINALIST", "off") != "off"
    ):
        if name is None:
            return "off"
        raise ValueError(f"{PREFILL_KERNEL} requires an isolated ordered baseline")
    return name if name is not None else "wide16_expert128"


def prefill_conv_enabled(cfg, kernel):
    """The isolated QKV profile already requires the TP1 target graph without MTP."""
    flag = "VLLM_CDNA2_NANO_PREFILL_CONV"
    value = os.getenv(flag, "0")
    if value not in ("0", "1"):
        raise ValueError(f"Expected {flag}=0 or 1")
    if value == "1" and (
        kernel != "wide16_expert128_qkv"
        or cfg.model_config.max_model_len != 4096
        or cfg.scheduler_config.max_num_batched_tokens != 512
        or cfg.scheduler_config.max_num_seqs != 1
        or getattr(cfg.scheduler_config, "enable_chunked_prefill", False) is not True
    ):
        raise ValueError(f"{flag} requires single-request 4K QKV prefill with 512-token chunks")
    return value == "1"


class Ordered(Tables):
    prefill_conv = False
    context_limit = 4096
    wide_read = Tables.read
    wide_write = Tables.write

    def __init__(self, bank, *, prefill, sharded=False):
        self.prefill = prefill
        self.prefill_count = 0
        from vllm_cdna2.models.mistral5_nano.ordered_device import rms
        from vllm_cdna2.models.mistral5_nano.ordered_mx import projector

        if sharded and (prefill or any(bank.tiles)):
            raise ValueError("Ordered TP2 cannot use fused prefill or Petit tiles")
        if (
            bank.draft
            or bank.tp != (2 if sharded else 1)
            or torch.backends.cpu.get_cpu_capability() != "AVX2"
        ):
            raise ValueError("Expected AVX2 and matching target topology")
        tile, self.expert_reuse, single = expert_layout(bank.tiles)
        self.prefill_kernel = prefill_kernel(prefill, bank.tiles, single, tile, self.expert_reuse)
        if self.prefill_kernel != getattr(bank, "prefill_kernel", self.prefill_kernel):
            raise ValueError(f"{PREFILL_KERNEL} changed during weight loading")
        self.mv_tile = MV_TILES.get(self.prefill_kernel, 1)
        fuse_conv, fuse_rms = fusion_options()
        fusion_layout((fuse_conv, fuse_rms), bank.tiles, single, tile, self.expert_reuse)
        stream = mxfp4_layout(bank.tiles, single, tile, self.expert_reuse, fusion=(fuse_conv, fuse_rms))
        if stream:
            self.expert_stream = True
        experiment = experiment_options()
        experiment_layout(experiment, bank.tiles, single, tile, self.expert_reuse, (fuse_conv, fuse_rms))
        super().__init__(bank.values, convolution="vector", reference_tail=True)
        if len(self.writer) != 72 or len(self.decay) != 32:
            raise ValueError("Incomplete ordered target")
        self.divide_readout = True
        if fuse_conv or fuse_rms:
            self.fusion = FusionDispatch(conv=fuse_conv, rms=fuse_rms)
        if any(experiment):
            from vllm_cdna2.models.mistral5_nano.decode_experiments import ExperimentDispatch

            (router,) = experiment
            self.experiments = ExperimentDispatch(router=router)
        self.rms = rms
        self.petit_dispatch = Counter()
        self.expert_dispatch = Counter()
        self.project = projector(
            experts=True,
            panels=True,
            four=True,
            max_rows=512,
            tiles=bank.tiles,
            single=single,
            dispatch=self.petit_dispatch if any(bank.tiles) else None,
            expert_tile=tile,
            reuse=self.expert_reuse,
            expert_dispatch=self.expert_dispatch,
            stream=stream,
            prefill_panel=self.prefill_kernel == "panel2",
            prefill_stream=self.prefill_kernel in ("expert128", *WIDE_EXPERT_KERNELS),
        )
        self.lut = torch.arange(256, dtype=torch.uint8, device="cpu").view(cpu.FP8).float().to(bank.device)

    def expert_routes(self, ids):
        # Sort once for both projections. Decode and verification never sort,
        # allocate grouping scratch or inspect route values on the host.
        # The returned int32 owners are sorted and int64 slots form a
        # permutation of 0..len-1 by construction from torch.sort.
        if self.expert_reuse and 16 < len(ids) <= 512:
            routes = torch.sort(ids.flatten(), stable=True)
            self.expert_dispatch["sort"] += 1
            return routes
        return None

    def _mix(self, conv, raw, kernel, *, release=False):
        # Only the uncaptured recurrent_chunk call releases its projected rows.
        if not self.prefill_conv or not release or len(raw) <= 16:
            return super()._mix(conv, raw, kernel, release=release)
        if len(conv) != 3 or len(raw) > 512 or self.convolution != "vector":
            raise ValueError("Invalid ordered Nano prefill convolution")
        from vllm_cdna2.models.mistral5_nano.ordered_fusion import conv_silu

        history = torch.cat((conv, raw))
        return conv_silu(history, kernel), history[1:]

    def window(self, w, a, x, conv, state):
        if (
            16 < len(x) <= 512
            and (self.prefill or self.prefill_kernel == C4_RECURRENT)
            and not torch.cuda.is_current_stream_capturing()
        ):
            from vllm_cdna2.models.mistral5_nano.prefill import recurrent_chunk

            result = super().window(w, a, x, conv, state, prefill=recurrent_chunk)
            self.prefill_count += 1
            return result
        if len(x) == 1 or 16 < len(x) <= 512:
            return super().window(w, a, x, conv, state)
        if not 1 < len(x) <= 4:
            raise ValueError("Invalid speculation width")
        if getattr(w, "batch_mtp_gdp", False):
            result = super().window(w, a, x, conv, state, verify=True)
            w.mtp_batched_windows += 1
            return result
        # Keep every accepted-prefix snapshot, even when only one row commits.
        outputs, history, states = [], [conv[1:]], []
        for row in x.split(1):
            out, conv, snapshot = super().window(w, a, row, conv, state)
            outputs.append(out)
            history.append(conv[-1:])
            states.append(snapshot)
            state = snapshot[0]
        return torch.cat(outputs), torch.cat(history), torch.cat(states)

    def attend(self, pages, batch, q, kv, iq, key, weights):
        from vllm_cdna2.models.mistral5_nano.ordered_attention import attend_rows

        if (
            pages.draft
            or not 0 < batch.maximum <= self.context_limit
            or q.shape != (len(batch.slots), 16, 256)
        ):
            raise ValueError(f"Expected TP1 target queries within {self.context_limit} positions")
        pages.write(batch, key, kv)
        ids = pages.select(batch, iq, weights)
        count = min(TOP, 1 << (max(16, batch.maximum) - 1).bit_length())
        if (
            16 < len(ids) <= 512
            and count >= 64
            and self.prefill
            and not torch.cuda.is_current_stream_capturing()
        ):
            from vllm_cdna2.models.mistral5_nano.prefill_attention import attention_chunk

            result = attention_chunk(pages, batch, q, ids, count, self.lut)
            self.prefill_count += 1
            return result
        outputs = []
        short = getattr(self, "short_graph", None)
        options = {"short": short} if short is not None and short.active else {}
        # Bound the expanded FP32 KV scratch even during long chunked prefills.
        for i in range(0, len(ids), 8):
            rows, live = gather(pages, batch, ids[i : i + 8], i, count)
            outputs.append(attend_rows(q[i : i + 8], rows, live, self.lut, mode="ordered", **options))
        return torch.cat(outputs)

"""Per-target ordered TP1 candidate. No global model or kernel replacements."""

import os
from collections import Counter

import torch

from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5_nano.ordered_experiment import Tables
from vllm_cdna2.models.mistral5_nano.sparse import TOP


def enabled(name):
    flag = os.getenv(name, "0")
    if flag not in ("0", "1"):
        raise ValueError(f"Expected {name}=0 or 1")
    if flag == "1" and os.getenv("VLLM_CDNA2_NANO_4K") != "1":
        raise ValueError(f"{name} requires VLLM_CDNA2_NANO_4K=1")
    return flag == "1"


def prefill_enabled():
    return enabled("VLLM_CDNA2_NANO_PREFILL_4K")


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


class Ordered(Tables):
    wide_read = Tables.read
    wide_write = Tables.write
    wave64_decode = fuse_softmax = False
    wave64_count = softmax_count = 0

    def __init__(self, bank, *, prefill):
        self.prefill = prefill
        self.prefill_count = 0
        from vllm_cdna2.models.mistral5_nano.ordered_device import rms
        from vllm_cdna2.models.mistral5_nano.ordered_mx import projector

        if bank.draft or bank.tp != 1 or torch.backends.cpu.get_cpu_capability() != "AVX2":
            raise ValueError("Expected AVX2 and one TP1 target")
        tile, self.expert_reuse, single = expert_layout(bank.tiles)
        super().__init__(bank.values, convolution="vector", reference_tail=True)
        if len(self.writer) != 72 or len(self.decay) != 32:
            raise ValueError("Incomplete ordered target")
        self.divide_readout = True
        # Bind once per target. Warmup, capture and replay must agree even
        # if another target is later constructed with different options.
        self.fuse_conv = enabled("VLLM_CDNA2_NANO_CONV_SILU")
        self.fuse_rms = enabled("VLLM_CDNA2_NANO_GATED_RMS")
        self.wave64_decode = enabled("VLLM_CDNA2_NANO_WAVE64_DECODE")
        self.fuse_softmax = enabled("VLLM_CDNA2_NANO_ORDERED_SOFTMAX")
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

    def window(self, w, a, x, conv, state):
        if len(x) == 1 and self.wave64_decode:
            result = super().window(w, a, x, conv, state, wave64=True)
            self.wave64_count += 1
            return result
        if 16 < len(x) <= 512 and self.prefill and not torch.cuda.is_current_stream_capturing():
            from vllm_cdna2.models.mistral5_nano.prefill import recurrent_chunk

            result = super().window(w, a, x, conv, state, prefill=recurrent_chunk)
            self.prefill_count += 1
            return result
        if len(x) == 1 or 16 < len(x) <= 512:
            return super().window(w, a, x, conv, state)
        if not 1 < len(x) <= 4:
            raise ValueError("Invalid speculation width")
        # Keep every accepted-prefix snapshot, even when only one row commits.
        outputs, history, states = [], [conv[1:]], []
        for row in x.split(1):
            out, conv, snapshot = super().window(w, a, row, conv, state)
            outputs.append(out)
            history.append(conv[-1:])
            states.append(snapshot)
            state = snapshot[0]
        return torch.cat(outputs), torch.cat(history), torch.cat(states)

    def _softmax(self, score, live):
        if not (
            torch.version.hip is not None
            and score.is_cuda
            and score.device == live.device
            and score.dtype == torch.float32
            and live.dtype == torch.bool
            and score.ndim == 3
            and score.size(1) == 16
            and 0 < len(score) <= 64
            and score.size(-1) in (16, 32, 64, 128, 256, 512, 1024, 2048)
            and live.shape == (len(score), score.size(-1))
            and score.is_contiguous()
            and live.is_contiguous()
        ):
            raise ValueError("Expected packed ROCm attention rows")
        from vllm_cdna2.models.mistral5_nano.ordered_softmax import _fused_softmax

        result = _fused_softmax(score, live)
        self.softmax_count += 1
        return result

    def attend(self, pages, batch, q, kv, iq, key, weights):
        from vllm_cdna2.models.mistral5_nano.ordered_attention import attend_rows

        if pages.draft or not 0 < batch.maximum <= 4096 or q.shape != (len(batch.slots), 16, 256):
            raise ValueError("Expected TP1 target queries within 4096 positions")
        pages.write(batch, key, kv)
        ids = pages.select(batch, iq, weights)
        count = min(TOP, 1 << (max(16, batch.maximum) - 1).bit_length())
        options = {"softmax": self._softmax} if self.fuse_softmax else {}
        if (
            16 < len(ids) <= 512
            and count >= 64
            and self.prefill
            and not torch.cuda.is_current_stream_capturing()
        ):
            from vllm_cdna2.models.mistral5_nano.prefill_attention import attention_chunk

            result = attention_chunk(pages, batch, q, ids, count, self.lut, **options)
            self.prefill_count += 1
            return result
        outputs = []
        # Bound the expanded FP32 KV scratch even during long chunked prefills.
        for i in range(0, len(ids), 8):
            rows, live = gather(pages, batch, ids[i : i + 8], i, count)
            outputs.append(attend_rows(q[i : i + 8], rows, live, self.lut, mode="ordered", **options))
        return torch.cat(outputs)

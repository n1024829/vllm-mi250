"""Shared Nano sparse path. CPU reference and device launches use the same pages."""

import os
from dataclasses import dataclass

import torch

from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu

TOP = 2048
TILE = 4096


@dataclass
class Batch:
    table: torch.Tensor
    slots: torch.Tensor
    requests: torch.Tensor
    ends: torch.Tensor
    maximum: int

    @classmethod
    def from_common(cls, meta):
        # Unlike CPU upper bounds, seq_lens includes the actual accepted suffix.
        n = meta.num_actual_tokens
        offsets = meta.query_start_loc[: meta.num_reqs + 1]
        token = torch.arange(n, dtype=torch.int32, device=offsets.device)
        req = torch.bucketize(token, offsets[1:].contiguous(), right=True, out_int32=True)
        valid = req < meta.num_reqs
        safe = req.clamp_max(meta.num_reqs - 1)
        ends = meta.seq_lens[safe] - offsets[safe + 1] + token + 1
        slots = meta.slot_mapping[:n].to(torch.int64).contiguous()
        live = valid & (slots >= 0)
        return cls(
            meta.block_table_tensor[: meta.num_reqs].int(),
            slots.masked_fill(~live, -1),
            req.masked_fill(~live, -1),
            ends.masked_fill(~live, 0).int(),
            meta.max_seq_len,
        )


def merge(scores, ids, keep=TOP):
    # Previously retained rows precede later tiles. Stable sorting gives the
    # earliest chronological position at a tie, including the 2048th winner.
    order = scores.argsort(dim=-1, descending=True, stable=True)[:, :keep]
    best = scores.gather(1, order)
    return best, ids.gather(1, order).masked_fill(~best.isfinite(), -1)


def page_bytes(draft):
    return 1156 if draft else 660


class Paged:
    def __init__(self, cache, draft):
        if cache.ndim == 4 and cache.shape[1] == 1:
            cache = cache[:, 0]
        if (
            cache.dtype != torch.uint8
            or cache.ndim != 3
            or cache.shape[2] != page_bytes(draft)
            or cache.shape[1] % 16
            or cache.shape[1] < 16
            or cache.stride(1) != cache.size(2)
            or cache.stride(2) != 1
            or cache.stride(0) % 4
            or cache.storage_offset() % 4
            or cache.stride(0) < cache.size(1) * cache.size(2)
        ):
            raise ValueError("Expected aligned, contiguous Nano pages")
        self.cache = cache
        self.p = cache.shape[1]
        self.draft = draft
        self.index_mode = os.environ.get("VLLM_CDNA2_NANO_INDEX", "scalar")
        if self.index_mode not in ("scalar", "mfma", "tiled"):
            raise ValueError("Expected VLLM_CDNA2_NANO_INDEX=scalar, mfma or tiled")
        raw = cache.flatten(1)
        self.keys = raw[:, : 128 * self.p].view(len(raw), self.p, 128)
        self.scales = raw[:, 128 * self.p : 132 * self.p].view(torch.float32)
        self.kv = raw[:, 132 * self.p :].view(len(raw), self.p, -1)

    def check(self, m):
        n = len(m.slots)
        if (
            m.slots.shape != (n,)
            or m.requests.shape != (n,)
            or m.ends.shape != (n,)
            or m.table.ndim != 2
            or m.table.stride(1) != 1
            or not 0 < m.maximum <= min(1048576, self.p * m.table.size(1))
            or any(
                t.device != self.cache.device or t.dtype != dt
                for t, dt in (
                    (m.table, torch.int32),
                    (m.slots, torch.int64),
                    (m.requests, torch.int32),
                    (m.ends, torch.int32),
                )
            )
            or any(not t.is_contiguous() for t in (m.slots, m.requests, m.ends))
        ):
            raise ValueError("Invalid Nano page metadata")
        if not n or not len(m.table):
            raise ValueError("Empty Nano batch")
        live = m.slots >= 0
        req = m.requests.long().clamp(0, len(m.table) - 1)
        pos = (m.ends.long() - 1).clamp(0, m.maximum - 1)
        valid = (
            (m.requests == req)
            & (m.ends > 0)
            & (m.ends <= m.maximum)
            & (m.table[req, pos // self.p].long() * self.p + pos % self.p == m.slots)
        )
        pad = (m.requests == -1) & (m.slots == -1) & (m.ends == 0)
        bounds = torch.zeros(len(m.table), dtype=torch.int32, device=m.table.device)
        bounds.scatter_reduce_(0, req, m.ends, reduce="amax")
        used = torch.arange(m.table.size(1), device=m.table.device) * self.p < bounds[:, None]
        pages = ~used | ((m.table >= 0) & (m.table < len(self.cache)))
        ok = torch.where(live, valid, pad).all() & pages.all()
        if self.cache.is_cuda:
            # vLLM owns allocation and unique write slots. Check the live
            # portion only. Unused block-table entries can contain garbage.
            torch._assert_async(ok, "Bad Nano page or slot")
        elif not ok or m.slots[live].unique().numel() != int(live.sum()):
            raise ValueError("Bad causal bound, physical page or slot")

    def write(self, m, key, kv):
        self.check(m)
        n = len(m.slots)
        if (
            key.shape != (n, 128)
            or kv.shape != (n, 512)
            or any(t.dtype != cpu.BF or t.device != self.cache.device for t in (key, kv))
        ):
            raise ValueError("Bad index or KV shape")
        if self.cache.is_cuda:
            from vllm_cdna2.models.mistral5.mistral5_launch import OPTIONS
            from vllm_cdna2.models.mistral5_nano.ops import store_rows

            store_rows[(n,)](
                self.cache,
                m.slots,
                key.contiguous(),
                kv.contiguous(),
                self.cache.stride(0),
                P=self.p,
                DRAFT=self.draft,
                **OPTIONS,
            )
            return
        idx = cpu.fp8_rows(key)
        values = kv.contiguous().view(torch.uint8) if self.draft else cpu.fp8_rows(kv)
        live = m.slots >= 0
        block, row = m.slots[live] // self.p, m.slots[live] % self.p
        self.keys[block, row] = idx[live, :128]
        self.scales[block, row] = idx[live, 128:].contiguous().view(torch.float32).flatten()
        self.kv[block, row] = values[live]

    def _cpu_scores(self, m, q, weights, start, width):
        out = torch.full((len(q), width), -torch.inf)
        quant, scale = cpu.fp8_groups(q, 128, 1e-10)
        for i, (r, end) in enumerate(zip(m.requests.tolist(), m.ends.tolist())):
            if end <= start:
                continue
            pos = torch.arange(start, min(start + width, end))
            b, j = m.table[r, pos // self.p], pos % self.p
            k = self.keys[b, j].view(cpu.FP8).float() * self.scales[b, j, None]
            logits = (quant[i].float() @ k.T).relu()
            out[i, : len(pos)] = (weights[i].float() * scale[i].flatten()) @ logits / (512**0.5)
        return out

    def select(self, m, q, weights):
        device = q.device
        n = len(m.slots)
        result = torch.full((n, TOP), -1, dtype=torch.int32, device=device)
        if m.maximum <= TOP:
            pos = torch.arange(TOP, device=device, dtype=torch.int32)
            return torch.where(pos < m.ends[:, None], pos, result)
        tiled = self.cache.is_cuda and self.index_mode == "tiled" and not self.draft
        if tiled:
            from vllm_cdna2.models.mistral5_nano.ops import sparse_topk

        for i in range(0, n, 16):
            sl = slice(i, i + 16)
            part = Batch(m.table, m.slots[sl], m.requests[sl], m.ends[sl], m.maximum)
            if self.cache.is_cuda:
                from vllm_cdna2.models.mistral5_nano.ops import launch_index

                queries, coeff = q[sl].contiguous(), weights[sl].contiguous()
            best, ids = None, None
            previous = None
            for start in range(0, m.maximum, TILE):
                width = min(TILE, (m.maximum - start + 7) // 8 * 8)
                if self.cache.is_cuda:
                    out = torch.empty((len(part.slots), width), dtype=torch.float32, device=device)
                    launch_index(
                        self.cache,
                        queries,
                        coeff,
                        m.table,
                        part.requests,
                        part.ends,
                        out,
                        start,
                        self.p,
                        self.index_mode == "mfma",
                    )
                else:
                    out = self._cpu_scores(part, q[sl], weights[sl], start, width)
                if tiled:
                    final = start + width >= m.maximum
                    output = result[sl] if final else torch.empty_like(result[sl], dtype=torch.int64)
                    sparse_topk[(len(out),)](
                        out, part.ends, previous, output, start, width, FINAL=final, num_warps=8
                    )
                    previous = output
                    continue
                pos = torch.arange(start, start + width, device=device, dtype=torch.int32).expand(
                    len(out), -1
                )
                if best is not None:
                    out, pos = torch.cat((best, out), 1), torch.cat((ids, pos), 1)
                best, ids = merge(out, pos)
            if not tiled:
                result[sl] = ids
        if tiled:
            torch._assert_async((result[:, 0] != -2).all(), "Invalid Nano sparse score or mask")
        return result

    def forward(self, m, q, kv, iq, key, weights, *, stable_cpu=False):
        if stable_cpu and (q.is_cuda or m.maximum > TOP):
            raise ValueError("Stable replay requires CPU and a full short history")
        n = len(m.slots)
        if (
            q.shape != (n, 16, 256)
            or iq.shape != (n, 4, 128)
            or weights.shape != (n, 4)
            or any(t.device != self.cache.device or t.dtype != cpu.BF for t in (q, iq, weights))
        ):
            raise ValueError("Invalid sparse query")
        self.write(m, key, kv)
        ids = self.select(m, iq, weights)
        y = torch.zeros(q.shape, device=q.device, dtype=cpu.BF)
        if self.cache.is_cuda:
            from vllm_cdna2.models.mistral5.mistral5_launch import OPTIONS
            from vllm_cdna2.models.mistral5_nano.ops import attend

            attend[(n, 16)](
                self.cache,
                q.contiguous(),
                m.table,
                m.requests,
                m.ends,
                ids,
                y,
                self.cache.stride(0),
                m.table.stride(0),
                P=self.p,
                DRAFT=self.draft,
                TOP=TOP,
                B=8,
                **OPTIONS,
            )
        else:
            for i, r in enumerate(m.requests.tolist()):
                pos = ids[i][ids[i] >= 0].long()
                if len(pos):
                    rows = self.kv[m.table[r, pos // self.p], pos % self.p]
                    values = rows.view(cpu.BF).float() if self.draft else cpu.unpack_rows(rows)
                    k, v = values.chunk(2, -1)
                    if stable_cpu:
                        y[i] = ((q[i].double() @ k.double().T / 16).softmax(-1) @ v.double()).float()
                    else:
                        y[i] = (q[i].float() @ k.T / 16).softmax(-1) @ v
        return y, ids

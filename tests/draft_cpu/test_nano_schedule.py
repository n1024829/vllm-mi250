"""Drive the real GDP scheduler adapter and paged KV writes with a reduced state."""

from itertools import accumulate
from types import SimpleNamespace as NS

import pytest
import torch

from scripts.nano_schedule import Request, schedule
from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5_nano import model, sparse


@pytest.mark.parametrize("budget", [12, 68])
def test_cpu_cache_reuse(monkeypatch, budget):
    # Non-commutative integer recurrence makes stale state and ordering visible.
    widths = set()

    def window(bank, prefix, x, conv, state):
        widths.add(len(x))
        snapshots = []
        for value in x:
            state = (state * 3 + value + conv[0]) % 1009
            conv = torch.cat((conv[1:], value[None]))
            snapshots.append(state)
        return torch.stack(snapshots), conv, torch.stack(snapshots)

    monkeypatch.setattr(model, "gdp_window", window)
    conv = torch.full((5, 3, 1), -1)
    memory = torch.full((5, 1), -1)
    pages = sparse.Paged(torch.full((1025, 16, 660), 211, dtype=torch.uint8), False)
    work = [Request(17, 5), Request(3, 10, cancel=2), Request(19, 4), Request(1, 9), Request(2, 6, 2)]
    values = [torch.arange(r.prompt + r.output)[:, None] + i * 30 + 1 for i, r in enumerate(work)]
    expected = []
    for tokens in values:
        state = 0
        states = []
        for i, token in enumerate(tokens):
            state = (state * 3 + int(token.item()) + (int(tokens[i - 3].item()) if i >= 3 else 0)) % 1009
            states.append(state)
        expected.append(states)

    def ints(data):
        return torch.tensor(data, dtype=torch.int32)

    bank = NS(ordered=True, serial_projections=True)
    for step in schedule(work, block=16, budget=budget, adaptive=True):
        rows = step.rows
        starts = ints(list(accumulate([r.end - r.start for r in rows], initial=0)))
        meta = NS(
            non_spec_state_indices_tensor=ints([r.slot for r in rows]),
            non_spec_query_start_loc=starts,
            non_spec_token_indx=None,
            has_initial_state=ints([r.start > 0 for r in rows]),
            spec_state_indices_tensor=None,
        )
        x = torch.cat([values[r.request][r.start : r.end] for r in rows])
        y = model.gdp(bank, "", x, (conv, memory), meta)
        assert y.flatten().tolist() == [s for r in rows for s in expected[r.request][r.start : r.end]]
        # Include a padded token and poison unused table entries.
        common = NS(
            num_actual_tokens=len(x) + 1,
            num_reqs=len(rows),
            query_start_loc=starts,
            seq_lens=ints([r.end for r in rows]),
            max_seq_len=max(r.end for r in rows),
            slot_mapping=ints([s for r in rows for s in r.writes(16)] + [-1]),
            block_table_tensor=ints([list(r.pages) + [-7] * (2 - len(r.pages)) for r in rows]),
        )
        batch = sparse.Batch.from_common(common)
        padded = torch.cat((x, torch.zeros(1, 1))).to(cpu.BF)
        pages.write(batch, padded.expand(-1, 128), padded.expand(-1, 512))
        assert batch.ends.tolist() == [i + 1 for r in rows for i in range(r.start, r.end)] + [0]
        for r in rows:
            actual = pages.kv[list(r.pages)].flatten(0, 1)[: r.end]
            expected_kv = values[r.request][: r.end].to(cpu.BF).expand(-1, 512)
            assert torch.equal(actual, cpu.fp8_rows(expected_kv))
            index = cpu.fp8_rows(expected_kv[:, :128])
            keys = pages.keys[list(r.pages)].flatten(0, 1)[: r.end]
            scales = pages.scales[list(r.pages)].flatten()[: r.end]
            assert torch.equal(keys, index[:, :128])
            assert torch.equal(scales.view(torch.uint8), index[:, 128:].flatten())
    assert 1 in widths and all(w == 1 or w > 16 for w in widths)
    assert (17 in widths) == (budget == 68)
    assert (pages.cache[0] == 211).all() and (conv[0] == -1).all() and memory[0] == -1

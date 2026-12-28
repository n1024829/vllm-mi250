"""One eager worker, one experiment, always with stock row-W2 collectives."""

from vllm_cdna2.models.mistral5_nano import nano_full as nf


class Study:
    def __init__(self, bank, mode, cuda):
        nf.require(
            mode in ("overlap", "post")
            and bank.tp == 2
            and bank.ordered is not None
            and bank.row_w2
            and bank.serial_projections
            and not hasattr(bank, "tp2_study"),
            "Expected an idle ordered row-W2 target",
        )
        self.bank = bank
        self.cuda = cuda
        self.mode = mode
        self.side = cuda.Stream() if mode == "overlap" else None
        self.pending = None
        self.count = 0
        self.stop_probe = None

    def begin_stop(self, target):
        """Trace only the untimed one-token EOS request, before any scored trials."""
        from unittest.mock import patch

        nf.require(self.count == 0 and self.stop_probe is None, "TP2 stop probe already started")
        forward = target.forward
        history = []

        def observe(input_ids, positions, *args, **kwargs):
            history.append((input_ids.detach().clone(), positions.detach().clone()))
            return forward(input_ids, positions, *args, **kwargs)

        probe = patch.object(target, "forward", observe)
        probe.start()
        self.stop_probe = probe, history

    def end_stop(self, prompt):
        nf.require(self.stop_probe is not None, "Missing TP2 stop probe")
        probe, history = self.stop_probe
        self.stop_probe = None
        probe.stop()
        steps = [(ids.tolist(), pos.tolist()) for ids, pos in history]
        expected = [(prompt, list(range(len(prompt))))]
        with_eos = expected + [([2], [len(prompt)])]
        nf.require(len(prompt) > 16 and steps in (expected, with_eos), "Unexpected TP2 EOS inputs")
        consumed = int(steps == with_eos)
        nf.require(self.count == 28 * consumed and self.pending is None, "Wrong TP2 EOS dispatch")
        self.count = 0
        return self.bank.rank, consumed

    def fork(self, route, bank, prefix, shortcut, reduce):
        """Read the pre-attention shortcut, with the original collective order on both ranks."""
        nf.require(
            self.side is not None and self.pending is None and not self.cuda.is_current_stream_capturing(),
            "Unexpected TP2 fork",
        )
        main = self.cuda.current_stream()
        self.side.wait_stream(main)
        with self.cuda.stream(self.side):
            shortcut.record_stream(self.side)
            expert, ids = route(bank, prefix, shortcut, reduce)
        self.pending = main, prefix, expert, ids

    def join(self, prefix):
        nf.require(self.pending is not None, "TP2 join without work")
        main, owner, expert, ids = self.pending
        nf.require(self.cuda.current_stream() == main and owner == prefix, "Mismatched TP2 join")
        main.wait_stream(self.side)
        # Keep the side allocations live until the add and any observer reads retire.
        expert.record_stream(main)
        ids.record_stream(main)
        self.pending = None
        self.count += 1
        return expert, ids

    def combine(self, reduced, gains, latent):
        import torch

        from scripts.nano_tp2_slots import rounded_combine
        from vllm_cdna2.models.mistral5 import mistral5_launch as launch

        nf.require(
            self.mode == "post"
            and reduced.shape == (1, 10, 768)
            and reduced.dtype == torch.float32
            and reduced.is_contiguous()
            and gains.shape == (1, 10)
            and gains.dtype == torch.float32
            and latent.shape == (1, 768)
            and latent.dtype == torch.bfloat16,
            "Unexpected TP2 reduction",
        )
        mixed = torch.empty_like(latent)
        program = rounded_combine[(1, 3)](reduced, gains.contiguous(), mixed, **launch.OPTIONS)
        nf.require(program.n_spills == 0, "Spilled TP2 combine")
        if getattr(self.bank, "observer", None) is not None:
            # Compare every output word during serial parity only.
            expected = torch.empty_like(latent)
            launch.ops.combine[(1, 3)](
                reduced.bfloat16(), gains.contiguous(), expected, H=768, B=256, **launch.OPTIONS
            )
            nf.require(
                torch.equal(mixed.view(torch.int16), expected.view(torch.int16)),
                "Changed TP2 post-reduction mixture",
            )
        self.count += 1
        return mixed

    def finish(self):
        self.cuda.synchronize()
        nf.require(
            self.stop_probe is None and self.pending is None and self.count > 0, "Incomplete TP2 dispatch"
        )
        return self.mode, self.count


def count(mode, prompt, outputs):
    # A short prefill routes one row at a time inside a single block. Only
    # the post-reduction kernel sees single rows during that prefill.
    nf.require(mode in ("overlap", "post") and prompt > 0 and outputs > 0, "Invalid TP2 request")
    initial = prompt if mode == "post" and prompt <= 16 else int(prompt == 1)
    return 28 * (initial + outputs - 1)


def verify_stop(records):
    rows = sorted(map(tuple, records))
    nf.require(rows in ([(0, 0), (1, 0)], [(0, 1), (1, 1)]), "Inconsistent TP2 EOS consumption")
    return rows[0][1]


def verify(records, mode, expected):
    nf.require(
        expected > 0 and sorted(map(tuple, records)) == [(rank, mode, expected) for rank in (0, 1)],
        f"Missing TP2 experiment calls for {mode}, expected {expected} per rank, observed {records}",
    )

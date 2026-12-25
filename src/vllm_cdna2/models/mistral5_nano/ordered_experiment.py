"""Ordered TP1 tables and recurrence shared by studies and the opt-in 4K candidate."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
from torch.nn import functional as F

from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5_nano import model
from vllm_cdna2.models.mistral5_nano.ordered_fp32 import coefficients, write
from vllm_cdna2.models.mistral5_nano.weights import Bank


def _index(t):
    return t.contiguous().view(torch.int16).int() & 65535


def _reference_softplus_tail(x):
    """Match the scalar AVX2 tail in the Linux 4K reference at table construction.

    The reference rounds expf before log1p. The older runtime's log1pf
    differs at some inputs. Evaluate log1p in FP64 before rounding to FP32.
    Only the distinct arguments in the active FP32 range need scalar expf.
    """
    import ctypes

    expf = ctypes.CDLL("libm.so.6").expf
    expf.argtypes = [ctypes.c_float]
    expf.restype = ctypes.c_float
    values, inverse = torch.unique(x.nan_to_num().clamp(-104, 20), return_inverse=True)
    exponent = torch.tensor([expf(v) for v in values.tolist()], dtype=torch.float32, device="cpu")
    result = torch.log1p(exponent.double()).float()[inverse]
    return torch.where((x > 20) | x.isnan(), x, result)


def decay_table(a_log, bias, grid, *, reference_tail=False):
    """Evaluate one 24-head row at a time, including the CPU vector tail.

    A contiguous 65536 by 24 array can be flattened into one vectorised
    operation. Padded output strides keep the original row boundaries.
    """
    if a_log.numel() != 24 or bias.numel() != 24 or grid.shape != (65536,):
        raise ValueError("Expected all BF16 words and 24 decay heads")
    x = grid[:, None] + bias.float()
    scratch = x.new_empty((len(grid), 25))[:, :24]
    torch.ops.aten.softplus.out(x, 1, 20, out=scratch)
    if reference_tail:
        # AVX2 processes pairs of eight-wide vectors, then eight scalar heads.
        scratch[:, 16:] = _reference_softplus_tail(x[:, 16:])
    logs = -a_log.float().exp() * scratch
    torch.exp(logs, out=scratch)
    return scratch.contiguous()


class Tables:
    """Uniform functions of BF16 inputs, generated from model weights on the CPU."""

    def __init__(self, values, *, convolution="native", reference_tail=False):
        if convolution not in ("native", "divide", "cpu_control", "vector"):
            raise ValueError("Unknown convolution arithmetic")
        self.convolution = convolution
        self.divide_readout = False
        device = next(v.device for v in values.values() if isinstance(v, torch.Tensor))
        grid = torch.arange(65536, dtype=torch.int32, device="cpu").short().view(cpu.BF).float()
        self.gate = F.silu(grid).to(device)
        # Beta is evaluated on 24 x 3 logits, with a shorter last SIMD group.
        beta = grid.new_empty((len(grid), 73))[:, :72]
        torch.sigmoid(grid[:, None].expand(-1, 72).contiguous(), out=beta)
        self.beta = beta.contiguous().to(device)
        self.beta_column = torch.arange(72, device=device)
        self.decay = {}
        self.writer = {}
        self.reader = {}
        self.head = torch.arange(24, device=device)
        for k, v in values.items():
            if k.endswith(".writer.write_logit"):
                p = k.removesuffix(".writer.write_logit")
                self.writer[p] = coefficients(
                    v.cpu(), values[p + ".writer.discount.retention_logit"].cpu()
                ).to(device)
            if k.endswith(".read_logit"):
                self.reader[v.data_ptr()] = v.cpu().float().sigmoid().to(cpu.BF).to(device)
            if k.endswith("decay.A_log"):
                p = k.removesuffix("decay.A_log")
                bias = values[p + "decay.dt_bias"].cpu()
                self.decay[p] = decay_table(v.cpu(), bias, grid, reference_tail=reference_tail).to(device)

    def read(self, streams, logits, weight, eps):
        from vllm_cdna2.models.mistral5_nano import ordered_device as ordered

        gain = self.reader[logits.data_ptr()]
        a, b, c = (streams.float() * gain.float()[:, None]).unbind(-2)
        return ordered.rms((a + b + c).bfloat16(), weight, eps)

    def write(self, streams, update, bank, key, limit):
        if limit != 0.1:
            raise ValueError("Unexpected retention")
        gains = self.writer[key]
        dispatch = getattr(self, "experiments", None)
        if (
            dispatch is not None
            and dispatch.active
            and dispatch.writer
            and streams.is_cuda
            and streams.shape == (1, 3, 3072)
            and update.shape == (1, 3072)
            and update.dtype in (torch.bfloat16, torch.float32)
        ):
            from vllm_cdna2.models.mistral5_nano.ordered_writer import launch

            result = launch(streams, update, gains)
            evidence = getattr(self, "evidence", None)
            if evidence is not None:
                evidence.record_residual(key, result)
            dispatch.note("writer")
            return result
        result = write(streams, update, gains)
        evidence = getattr(self, "evidence", None)
        if evidence is not None:
            evidence.record_residual(key, result)
        return result

    def window(self, w, a, x, conv, state, *, prefill=None):
        from vllm_cdna2.models.mistral5_nano import ordered_device as ordered

        if not x.is_cuda or (
            len(x) != 1 and not (getattr(w, "ordered", None) is self and 16 < len(x) <= 512)
        ):
            raise ValueError("Expected single-token GDP or ordered prefill")
        dispatch = getattr(self, "experiments", None)
        stack_used = False
        beta_logits = decay_logits = gate_logits = None
        if dispatch is not None and dispatch.active and dispatch.stack and len(x) == 1 and x.is_cuda:
            stacks = getattr(self, "gdp_stack", None)
            if not isinstance(stacks, dict) or a not in stacks:
                raise ValueError("Missing stacked GDP weights")
            from vllm_cdna2.models.mistral5_nano.ordered_stack import project as stack_project

            q_all, k_all, v_all, beta_logits, decay_logits, gate_logits = stack_project(x, stacks[a])
            dispatch.note("stack")
            raw = torch.cat((q_all, k_all, v_all), -1)
            stack_used = True
        else:
            raw = torch.cat([w.linear(x, a + "w" + part) for part in "qkv"], -1)
        kernel = torch.cat([w[a + part + "_conv1d.weight"] for part in "qkv"])
        mixed, history = self._mix(conv, raw, kernel, release=prefill is not None)
        if prefill is not None:
            del raw
        q, k, v = mixed.split((3072, 9216, 4608), -1)
        if not stack_used:
            beta_logits = w.linear(x, a + "w_beta")
            decay_logits = w.linear(x, a + "w_decay")
        beta = self.beta[_index(beta_logits), self.beta_column].view(-1, 24, 3)
        decay = self.decay[a][_index(decay_logits), self.head]
        # Only independent projections batch. Advance recurrence in order, keeping
        # just the last state for prefill. Multi-token verification uses window() per row.
        if prefill is not None:
            outputs, state = prefill(state, q, k, v, beta, decay)
        else:
            outputs = []
            for i in range(len(x)):
                y, state = ordered.recurrent(
                    state,
                    q[i].view(24, 128),
                    k[i].view(24, 3, 128),
                    v[i].view(24, 3, 64),
                    beta[i],
                    decay[i],
                    divide=self.divide_readout,
                )
                outputs.append(y)
        if not stack_used:
            gate_logits = w.linear(x, a + "wo_gate")
        z = self._readout(outputs, gate_logits, w[a + "o_norm.weight"].view(24, 64))
        return w.linear(z.view(len(x), -1), a + "wo"), history, state[None]

    def _mix(self, conv, raw, kernel, *, release=False):
        history = torch.cat((conv, raw))
        dispatch = getattr(self, "fusion", None)
        if (
            dispatch is not None
            and dispatch.active
            and dispatch.conv
            and self.convolution == "vector"
            and len(raw) == 1
        ):
            from vllm_cdna2.models.mistral5_nano.ordered_fusion import conv_silu

            mixed = conv_silu(history, kernel)
            dispatch.note("conv")
            return mixed, history[1:]
        terms = (history.unfold(0, 4, 1).float() * kernel.float()).unbind(-1)
        z = terms[0] + terms[1] + terms[2] + terms[3]
        if release:
            # The unbound views pin all four FP32 planes through vector SiLU.
            # History already owns the projected rows needed for the next chunk.
            del terms, raw
        if self.convolution == "divide":
            # Round exp and the denominator independently before division.
            denom = 1.0 + (-z.double()).exp().float()
            mixed = (z.double() / denom.double()).float().bfloat16()
        elif self.convolution == "vector":
            from vllm_cdna2.models.mistral5_nano.ordered_sigmoid import vector_silu

            mixed = vector_silu(z).bfloat16()
        elif self.convolution == "cpu_control":
            mixed = F.silu(z.cpu()).bfloat16().to(z.device)
        else:
            mixed = F.silu(z).bfloat16()
        return mixed, history[1:]

    def _readout(self, outputs, logits, weight):
        # A serial window yields a list, a chunked prefill already has a tensor.
        if isinstance(outputs, list):
            outputs = torch.stack(outputs)
        dispatch = getattr(self, "fusion", None)
        if (
            dispatch is not None
            and dispatch.active
            and dispatch.rms
            and self.convolution == "vector"
            and len(logits) == 1
        ):
            from vllm_cdna2.models.mistral5_nano.ordered_fusion import gated_rms

            z = gated_rms(outputs, logits, self.gate, weight)
            dispatch.note("rms")
            return z
        from vllm_cdna2.models.mistral5_nano import ordered_device as ordered

        gate = self.gate[_index(logits)].view(-1, 24, 64)
        return ordered.rms(outputs.float() * gate, weight)


@contextmanager
def experiment(bank, tables, *, ordered_projection=True, ordered_step=True):
    from vllm_cdna2.models.mistral5_nano import ordered_device as ordered
    from vllm_cdna2.models.mistral5_nano.ordered_mv import project

    if not bank.serial_projections or bank.tp != 1 or bank.draft:
        raise ValueError("Only serial TP1 target diagnostics are supported")
    original = Bank.linear

    def linear(self, x, name, activate=False):
        if len(x) > 1:
            return torch.cat([linear(self, t, name, activate) for t in x.split(1)])
        weight = self[name + ".weight"]
        if isinstance(weight, torch.Tensor):
            if activate:
                x = cpu.activate(x, 16.0, routed=False)
            return project(x, weight)
        return original(self, x, name, activate)

    with ExitStack() as st:
        st.enter_context(patch.object(cpu, "wide_write", tables.write))
        st.enter_context(patch.object(cpu, "wide_read", tables.read))
        st.enter_context(patch.object(cpu, "rms", ordered.rms))
        if ordered_step:
            st.enter_context(patch.object(model, "gdp_window", tables.window))
        if ordered_projection:
            st.enter_context(patch.object(Bank, "linear", linear))
        else:
            st.enter_context(patch.object(bank, "precise_bf16", True))
        yield

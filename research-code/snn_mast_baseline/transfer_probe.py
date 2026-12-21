"""In-memory mechanism replay for the frozen B4 temporal path."""

from contextlib import ExitStack
from dataclasses import dataclass
from unittest.mock import patch

import torch
from torch import Tensor

from model import Detector


BLOCK_SITES = {
    "qkv": (0, 1, 2),
    "attention": (3,),
    "mlp_hidden": (4,),
    "mlp_output": (5,),
}


def _validate_mode(mode):
    if mode not in ("Q", "C", "U"):
        raise ValueError("Activation must be Q, C or U")


def _activate(value, mode):
    if mode == "Q":
        return (value + 0.5).floor().clamp(0, 4) / 4
    if mode == "C":
        return value.clamp(0, 4) / 4
    return value / 4


def qcu(value: Tensor) -> dict[str, Tensor]:
    """Apply all three operators to the same normalized preactivation tensor."""
    return {mode: _activate(value, mode) for mode in ("Q", "C", "U")}


@dataclass(frozen=True)
class LIFTrace:
    preactivation: Tensor
    output: Tensor
    reset_output: Tensor
    post_reset: Tensor


@torch.inference_mode()
def lif_replay(projected: Tensor, threshold: Tensor, tau: Tensor, *, natural: str,
               output: str | None = None, reset: str | None = None,
               steps: tuple[int, ...] | None = None, integrate: bool = True) -> LIFTrace:
    """Replay [B,T,C,...] with per-channel threshold/tau and zero initial state.

    Threshold and tau are the effective values after the model's clamps.
    Output and reset act on the current (possibly counterfactual) membrane.
    U is available for output only. Steps are zero-based; None selects all.
    """
    if projected.ndim < 3 or not all(projected.shape[:3]):
        raise ValueError("Expected nonempty [B,T,C,...] input")
    frames, channels = projected.shape[1:3]
    if threshold.shape != (channels,) or tau.shape != (channels,):
        raise ValueError("Threshold and tau must be vectors with one value per channel")
    if natural not in ("Q", "C") or reset not in (None, "Q", "C"):
        raise ValueError("Natural and reset modes use Q or C")
    if output is not None:
        _validate_mode(output)
    selected = None if steps is None else set(steps)
    if selected is not None and any(t < 0 or t >= frames for t in selected):
        raise ValueError("LIF step outside the input window")

    broadcast = (1, channels, *((1,) * (projected.ndim - 3)))
    threshold = threshold.reshape(broadcast)
    decay = 1 - tau.reshape(broadcast).reciprocal()
    potential = torch.zeros_like(projected[:, 0])
    preactivations, outputs, resets, post_reset = [], [], [], []
    for t, current in enumerate(projected.unbind(1)):
        potential = current + decay * potential if integrate else current
        value = potential / threshold
        active = selected is None or t in selected
        emit_mode = (output or natural) if active else natural
        reset_mode = (reset or natural) if active else natural
        emitted = _activate(value, emit_mode)
        feedback = emitted if emit_mode == reset_mode else _activate(value, reset_mode)
        potential = potential - feedback * threshold
        preactivations.append(value)
        outputs.append(emitted)
        resets.append(feedback)
        post_reset.append(potential)
    return LIFTrace(*(torch.stack(parts, dim=1)
                      for parts in (preactivations, outputs, resets, post_reset)))


@dataclass(frozen=True)
class BlockProbe:
    block: int
    site: str
    activation: str | None = None


@dataclass(frozen=True)
class Replay:
    logit: Tensor
    stages: dict[str, Tensor]
    lif: LIFTrace
    block_preactivations: tuple[Tensor, ...]


def _assert_identical(actual, expected, name):
    # FP32 bit patterns also distinguish signed zero.
    if not torch.equal(actual.contiguous().view(torch.int32), expected.contiguous().view(torch.int32)):
        raise RuntimeError(f"Frozen replay changed {name}")


@torch.inference_mode()
def replay(model: Detector, residual: Tensor, *, output: str | None = None,
           reset: str | None = None, steps: tuple[int, ...] | None = None,
           block_probe: BlockProbe | None = None) -> Replay:
    """Replay one eval-mode B4-style batch. Use separate model instances across threads.

    The default verifies bit identity against an uninstrumented production forward.
    Optional interventions are local to this call. Use small batches for full traces.
    """
    if any(layer.training for layer in model.modules()):
        raise ValueError("Call model.eval() before frozen replay")
    if model.dense_reference or model.bypass_transform or model.readout != "ema":
        raise ValueError("Expected the B4 temporal blocks and EMA readout")
    if (residual.ndim != 5 or residual.shape[1:3] != (8, 7) or not all(residual.shape)
            or residual.dtype != torch.float32 or not torch.isfinite(residual).all()):
        raise ValueError("Expected finite FP32 input [B,8,7,H,W]")
    if block_probe is not None:
        if not 1 <= block_probe.block <= len(model.blocks) or block_probe.site not in BLOCK_SITES:
            raise ValueError("Unknown one-based block or activation site")
        if block_probe.activation is not None:
            _validate_mode(block_probe.activation)

    natural = "Q" if model.discrete else "C"
    unchanged = (output in (None, natural) and reset in (None, natural)
                 and (block_probe is None or block_probe.activation in (None, natural)))
    if unchanged:
        reference, _ = model.temporal_features(residual)
        reference_logit = model.auxiliary_head(reference).squeeze(-1)

    batch, frames, _, height, width = residual.shape
    stages = {"input": residual}
    lif = None
    block_values = []

    def grid(value):
        return value.unflatten(0, (batch, frames))

    def capture_conv(_module, args, result):
        stages["event"] = grid(args[0])
        stages["conv"] = grid(result)

    def capture_norm(_module, _args, result):
        stages["gn"] = grid(result)

    def capture_fusion(_module, _args, result):
        stages["fusion"] = grid(result)

    def capture_block(index):
        def hook(_module, _args, result):
            stages[f"block{index}"] = result[0].transpose(-1, -2).unflatten(-1, (height, width))
        return hook

    def capture_gate(_module, _args, result):
        stages["gate_logit"] = result.squeeze(-1).reshape(batch, frames, 1, height, width)

    def capture_statistics(statistics):
        stages["gate_statistics"] = statistics
        return original_readout(statistics)

    def dynamics(projected):
        nonlocal lif
        threshold = model.log_threshold.exp().clamp(0.05, 10)
        tau = (2 * model.log_tau.exp()).clamp(1, 20)
        lif = lif_replay(projected, threshold, tau, natural=natural, output=output,
                         reset=reset, steps=steps, integrate=model.integrate)
        return lif.output

    def probe_block(_module, args):
        tokens, original_activate = args
        calls = 0
        sites = BLOCK_SITES[block_probe.site]

        def activate(value):
            nonlocal calls
            index = calls
            calls += 1
            if index in sites:
                normalized = value * model.block_scale
                if model.block_offset:
                    normalized = normalized + model.block_offset
                block_values.append(normalized)
                if block_probe.activation is not None:
                    return _activate(normalized, block_probe.activation)
            return original_activate(value)

        return tokens, activate

    original_readout = model.read_gate_statistics
    with ExitStack() as stack:
        stack.enter_context(patch.object(model, "input_dynamics", dynamics))
        stack.enter_context(patch.object(model, "read_gate_statistics", capture_statistics))
        hooks = [(model.channel_conv, capture_conv), (model.channel_norm, capture_norm),
                 (model.fusion, capture_fusion), (model.gate, capture_gate)]
        hooks.extend((layer, capture_block(index)) for index, layer in enumerate(model.blocks, 1)
                     if index in (1, 4, len(model.blocks)))
        for layer, hook in hooks:
            stack.callback(layer.register_forward_hook(hook).remove)
        if block_probe is not None:
            layer = model.blocks[block_probe.block - 1]
            stack.callback(layer.register_forward_pre_hook(probe_block).remove)
        temporal, diagnostics = model.temporal_features(residual, diagnostics=True)
        logit = model.auxiliary_head(temporal).squeeze(-1)

    if lif is None or (block_probe is not None
                       and len(block_values) != len(BLOCK_SITES[block_probe.site])):
        raise RuntimeError("Expected LIF and block probes did not fire")
    stages["gate"] = diagnostics["gate"].reshape(batch, frames, 1, height, width)
    stages["z"] = temporal
    if not all(torch.isfinite(value).all() for value in
               (*stages.values(), lif.preactivation, lif.output, lif.reset_output,
                lif.post_reset, *block_values, logit)):
        raise RuntimeError("Nonfinite activation in frozen replay")
    if unchanged:
        _assert_identical(temporal, reference, "Z")
        _assert_identical(logit, reference_logit, "O logit")
    return Replay(logit, stages, lif, tuple(block_values))


def spatial_moments(grid: Tensor) -> Tensor:
    """Per-frame/channel mean, population std, skewness and raw kurtosis."""
    if grid.ndim != 5:
        raise ValueError("Expected [B,T,C,H,W] grid")
    sites = grid.flatten(-2)
    mean = sites.mean(-1)
    std = sites.std(-1, unbiased=False)
    standardized = (sites - mean.unsqueeze(-1)) / std.clamp_min(1e-8).unsqueeze(-1)
    return torch.stack((mean, std, standardized.pow(3).mean(-1),
                        standardized.pow(4).mean(-1)), dim=-1)


@torch.inference_mode()
def gate_readout_map(model: Detector) -> tuple[Tensor, Tensor]:
    """CPU FP64 A,b with Z ≈ flatten(g) @ A.T + b for g shaped [B,8,3]."""
    if model.readout != "ema":
        raise ValueError("This affine analysis is for the B4 EMA readout")
    weights = model.anomaly_weights.softmax(0).to(device="cpu", dtype=torch.float64)
    index = torch.arange(8)
    lag = index[:, None] - index[None, :]
    ema = torch.where(lag >= 0, 0.5 ** (lag + 1).double(), 0.0)
    ema_drive = (ema[:, :, None] * weights).reshape(8, 24)
    projection = model.anomaly_projection.weight.detach().cpu().double()
    direct = model.gate_projection.weight.detach().cpu().double()
    bias = torch.cat((model.anomaly_projection.bias, model.gate_projection.bias)).cpu().double()
    return torch.cat((projection @ ema_drive, direct), dim=0), bias


def numerical_rank(matrix: Tensor, *, rtol: float = 1e-5, centered: bool = False) -> int:
    """Count singular values strictly above rtol times the largest singular value."""
    if matrix.ndim != 2 or not matrix.numel() or not 0 < rtol < 1:
        raise ValueError("Expected a nonempty matrix and 0 < rtol < 1")
    matrix = matrix.detach().cpu().double()
    if centered:
        matrix = matrix - matrix.mean(0)
    values = torch.linalg.svdvals(matrix)
    return int((values > values[0] * rtol).sum())

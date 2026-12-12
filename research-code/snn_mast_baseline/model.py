"""Paper-guided MAST reimplementation and matched 2×2 controls."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class Multispike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return (x + 0.5).floor().clamp(0, 4) / 4

    @staticmethod
    def backward(ctx, gradient):
        (x,) = ctx.saved_tensors
        slope = sum((1 + (math.pi * (x - k - 0.5)).square()).reciprocal()
                    for k in range(4))
        return gradient * slope * ((x > 0) & (x < 4)) / 4


class FusedMultispike(Multispike):
    @staticmethod
    def backward(ctx, gradient):
        from fast_multispike import backward
        return backward(ctx, gradient)


def validate_atan_backward(backend, device):
    if backend not in ('torch', 'triton'):
        raise ValueError(f'Unknown ATan backward backend: {backend}')
    if backend == 'triton':
        if torch.device(device).type != 'cuda' or not torch.cuda.is_available():
            raise ValueError('Triton ATan backward requires a CUDA device; use torch for the original path')
        from fast_multispike import backward  # fail before training if Triton is unavailable


class RectangularMultispike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return (x + 0.5).floor().clamp(0, 4) / 4

    @staticmethod
    def backward(ctx, gradient):
        (x,) = ctx.saved_tensors
        return gradient * ((x > 0) & (x < 4)) / 4


class Block(nn.Module):
    def __init__(self, width, heads, dense_reference):
        super().__init__()
        self.heads = heads
        self.dense_reference = dense_reference
        self.qkv = nn.Linear(width, 3 * width)
        self.output = nn.Linear(width, width)
        self.fc1 = nn.Linear(width, int(width * 2.5))
        self.fc2 = nn.Linear(int(width * 2.5), width)
        self.attention_norm = nn.LayerNorm(width)
        self.mlp_norm = nn.LayerNorm(width)

    def forward(self, tokens, activate, *, bypass_transform=False, output_scale=1.0,
                qkv_scale=1.0, count_nonzero=False):
        batch, frames, patches, width = tokens.shape
        stream = tokens.flatten(1, 2) if self.dense_reference else tokens
        if bypass_transform:
            stream = self.mlp_norm(self.attention_norm(stream))
            return stream.reshape_as(tokens), tokens.new_zeros(batch)
        q, k, v = (
            p.unflatten(-1, (self.heads, width // self.heads)).transpose(-2, -3)
            for p in self.qkv(stream).chunk(3, dim=-1)
        )
        if self.dense_reference:
            attention = F.scaled_dot_product_attention(q, k, v)
        else:
            q, k, v = (activate(p if qkv_scale == 1.0 else p * qkv_scale) for p in (q, k, v))
            attention = q @ (k.transpose(-1, -2) @ v) / patches
            attention = activate(attention if output_scale == 1.0 else attention * output_scale)
        attention = attention.transpose(-2, -3).flatten(-2)
        stream = self.attention_norm(stream + self.output(attention))
        mlp = F.gelu(self.fc1(stream)) if self.dense_reference else activate(self.fc1(stream))
        mlp = self.fc2(mlp)
        if not self.dense_reference:
            mlp = activate(mlp if output_scale == 1.0 else mlp * output_scale)
        values = mlp.detach().reshape(batch, frames, patches, width)
        activity = ((values != 0).float() if count_nonzero else values.abs()).mean(dim=(1, 2, 3))
        return self.mlp_norm(stream + mlp).reshape(batch, frames, patches, width), activity


class Detector(nn.Module):
    def __init__(self, integrate, discrete, video_dim=512, width=256, depth=8,
                 heads=4, channel_width=20, dense_reference=False,
                 block_surrogate="atan", block_scale=1.0,
                 readout="ema", bypass_transform=False, block_output_scale=1.0, block_qkv_scale=1.0, block_offset=0.0,
                 atan_backward="torch"):
        super().__init__()
        if atan_backward not in ('torch', 'triton'):
            raise ValueError(f'Unknown ATan backward backend: {atan_backward}')
        self.atan_backward = atan_backward
        self.integrate = integrate
        self.discrete = discrete
        self.dense_reference = dense_reference
        self.channel_width = channel_width
        if block_surrogate not in {"atan", "rectangular"} or not math.isfinite(block_scale) or block_scale <= 0:
            raise ValueError("invalid block activation configuration")
        self.block_surrogate = block_surrogate
        self.block_scale = block_scale
        if not math.isfinite(block_output_scale) or block_output_scale <= 0:
            raise ValueError("block output scale must be finite and positive")
        self.block_output_scale = block_output_scale
        if not math.isfinite(block_qkv_scale) or block_qkv_scale <= 0:
            raise ValueError("block Q/K/V scale must be finite and positive")
        self.block_qkv_scale = block_qkv_scale
        if not 0 <= block_offset < 0.5:
            raise ValueError("block offset must be in [0, 0.5)")
        self.block_offset = block_offset
        if readout not in {"ema", "positions", "unordered", "token_mean"}:
            raise ValueError("invalid temporal readout")
        self.readout = readout
        self.bypass_transform = bypass_transform
        self.log_tau = nn.Parameter(torch.zeros(7))
        self.log_threshold = nn.Parameter(torch.zeros(7))
        self.event_scale = nn.Parameter(torch.full((3,), math.log(math.expm1(1))))
        self.channel_conv = nn.Conv2d(7, 7 * channel_width, 3, padding=1, groups=7)
        self.channel_norm = nn.GroupNorm(7, 7 * channel_width)
        self.fusion = nn.Sequential(nn.Conv2d(7 * channel_width, width, 1), nn.BatchNorm2d(width))
        self.local_mix = nn.Conv2d(width, width, 3, padding=1) if dense_reference else nn.Identity()
        self.blocks = nn.ModuleList(Block(width, heads, dense_reference) for _ in range(depth))
        self.gate = nn.Linear(width, 1)
        self.anomaly_weights = nn.Parameter(torch.zeros(3))
        self.anomaly_projection = nn.Linear(8, 128)
        self.gate_projection = nn.Linear(8 * 3, 128)
        if readout == "token_mean" and width != 256:
            self.mean_projection = nn.Linear(width, 256)
        else:
            self.mean_projection = nn.Identity()
        self.auxiliary_head = nn.Linear(256, 1)
        self.classifier = nn.Sequential(nn.Linear(video_dim + 256 + 16, 256),
                                        nn.GELU(), nn.Linear(256, 1))

    def activate(self, value):
        if not self.discrete:
            return value.clamp(0, 4) / 4
        function = FusedMultispike if self.atan_backward == 'triton' else Multispike
        return function.apply(value)

    def activate_block(self, value):
        value = value * self.block_scale
        if self.block_offset:
            value = value + self.block_offset
        if self.discrete and self.block_surrogate == "rectangular":
            return RectangularMultispike.apply(value)
        return self.activate(value)

    def input_dynamics(self, projected):
        threshold = self.log_threshold.exp().clamp(0.05, 10)[None, :, None, None, None]
        tau = (2 * self.log_tau.exp()).clamp(1, 20)[None, :, None, None, None]
        potential = torch.zeros_like(projected[:, 0])
        outputs = []
        for step in projected.unbind(1):
            potential = step + (1 - tau.reciprocal()) * potential if self.integrate else step
            output = self.activate(potential / threshold)
            potential = potential - output * threshold
            outputs.append(output)
        return torch.stack(outputs, dim=1)

    def temporal_features(self, residual, diagnostics=False, *, block_rates=False):
        batch, frames, _, height, width = residual.shape
        scales = F.softplus(self.event_scale)[[0, 0, 0, 1, 2]]
        pixels = torch.sigmoid((residual[:, :, :5] * scales[None, None, :, None, None] - 0.1) / 0.025)
        pixels = torch.cat((torch.zeros_like(pixels[:, :1]), pixels[:, 1:]), dim=1)
        grid = torch.cat((pixels, residual[:, :, 5:]), dim=2)
        projected = self.channel_norm(self.channel_conv(grid.flatten(0, 1))).reshape(
            batch, frames, 7, self.channel_width, height, width
        )
        activity = F.gelu(projected) if self.dense_reference else self.input_dynamics(projected)
        mixed = self.local_mix(self.fusion(activity.flatten(0, 1).flatten(1, 2)))
        tokens = mixed.flatten(2).transpose(1, 2).unflatten(0, (batch, frames))
        layer_rms, layer_activity = [], []
        for block in self.blocks:
            if self.bypass_transform:
                tokens, firing = block(tokens, self.activate_block, bypass_transform=True)
            elif self.block_output_scale != 1.0 or self.block_qkv_scale != 1.0:
                tokens, firing = block(tokens, self.activate_block, output_scale=self.block_output_scale,
                                       qkv_scale=self.block_qkv_scale, count_nonzero=block_rates)
            else:
                tokens, firing = block(tokens, self.activate_block, count_nonzero=block_rates)
            if block_rates:
                layer_activity.append(firing)
            if diagnostics:
                if not block_rates:
                    layer_activity.append(firing)
                layer_rms.append(tokens.detach().square().mean(dim=(1, 2, 3)).sqrt())
        if self.readout == "token_mean":
            temporal = self.mean_projection(tokens.mean(dim=(1, 2)))
        if self.readout != "token_mean" or diagnostics:
            gate = self.gate(tokens).squeeze(-1).sigmoid()
        if self.readout != "token_mean":
            statistics = torch.stack((gate.mean(-1), gate.amax(-1), gate.std(-1, unbiased=False)), -1)
            temporal = self.read_gate_statistics(statistics)
        observed = {}
        if block_rates:
            observed['block_nonzero'] = (torch.stack(layer_activity, dim=-1) if layer_activity
                                         and not self.bypass_transform else None)
        if diagnostics:
            observed.update(gate=gate, input_rate=activity.detach().mean(dim=(1, 3, 4, 5)),
                            layer_rms=torch.stack(layer_rms, dim=-1),
                            layer_activity=torch.stack(layer_activity, dim=-1))
        return temporal, observed

    def read_gate_statistics(self, statistics):
        drive = (statistics * self.anomaly_weights.softmax(0)).sum(-1)
        if self.readout == "ema":
            running = torch.zeros_like(drive[:, 0])
            trace = []
            for step in drive.unbind(1):
                running = 0.5 * (running + step)
                trace.append(running)
            drive = torch.stack(trace, dim=1)
        elif self.readout == "unordered":
            # Preserve both projection widths while discarding original positions.
            drive = drive.sort(dim=1).values
            statistics = statistics.sort(dim=1).values
        return torch.cat((self.anomaly_projection(drive),
                          self.gate_projection(statistics.flatten(1))), dim=-1)

    def forward(self, residual, video, trajectory, diagnostics=False):
        temporal, observed = self.temporal_features(residual, diagnostics)
        fused = torch.cat((video, temporal, trajectory), dim=-1)
        result = dict(logit=self.classifier(fused).squeeze(-1),
                      auxiliary=self.auxiliary_head(temporal).squeeze(-1), features=fused)
        result.update(observed)
        return result


def objective(output, labels, contrastive_weight=0.3):
    smoothed = 0.9 * labels + 0.05
    bce = F.binary_cross_entropy_with_logits(output["logit"], smoothed)
    auxiliary = F.binary_cross_entropy_with_logits(output["auxiliary"], smoothed)
    features = F.normalize(output["features"], dim=-1)
    diagonal = torch.eye(len(labels), device=labels.device, dtype=torch.bool)
    positives = (labels[:, None] == labels[None, :]) & ~diagonal
    similarities = features @ features.T / 0.07
    if positives.any():
        logp = similarities - similarities.masked_fill(diagonal, float("-inf")).logsumexp(dim=-1, keepdim=True)
        counts = positives.sum(dim=-1)
        per_anchor = -logp.masked_fill(~positives, 0).sum(dim=-1) / counts.clamp_min(1)
        contrastive = per_anchor[counts > 0].mean()
    else:
        contrastive = bce.new_zeros(())
    return bce + 0.2 * auxiliary + contrastive_weight * contrastive

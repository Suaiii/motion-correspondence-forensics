"""Optional FP32 fused implementation of the existing ATan backward formula."""
import math

import torch
import triton
import triton.language as tl


@triton.jit
def _backward(x_ptr, g_ptr, out_ptr, count, block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    keep = i < count
    x = tl.load(x_ptr + i, keep, 0.)
    g = tl.load(g_ptr + i, keep, 0.)
    slope = tl.full((block,), 0, tl.float32)
    for k in tl.static_range(4):
        scaled = 3.141592653589793 * ((x - k) - 0.5)
        slope += tl.div_rn(1.0, 1.0 + scaled * scaled)
    result = (g * slope) * ((x > 0.0) & (x < 4.0)).to(tl.float32) / 4.0
    tl.store(out_ptr + i, result, keep)


def backward(ctx, gradient):
    (x,) = ctx.saved_tensors
    if x.device.type != 'cuda' or x.dtype != torch.float32 or gradient.dtype != torch.float32:
        slope = sum((1 + (math.pi * (x - k - 0.5)).square()).reciprocal() for k in range(4))
        return gradient * slope * ((x > 0) & (x < 4)) / 4
    values, grads = x.contiguous(), gradient.contiguous()
    result = torch.empty_like(values)
    _backward[(triton.cdiv(values.numel(), 256),)](values, grads, result, values.numel(), 256,
                                                    enable_fp_fusion=False)
    return result

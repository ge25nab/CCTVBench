# Derived in part from VCD (https://github.com/DAMO-NLP-SG/VCD, Apache-2.0); see LICENSE.VCD.
"""
VCD-style diffusion noise for vision tensors.

We implement the same q(x_t | x_0) closed-form used in the VCD reference code,
but generalized to any float tensor shape (images or videos).
"""

from __future__ import annotations

import torch


def add_diffusion_noise_like(x: torch.Tensor, noise_step: int) -> torch.Tensor:
    """
    Add diffusion noise at the given step (0..999) to tensor `x`.

    - Works for arbitrary shapes (e.g. [B,C,H,W], [B,T,C,H,W], ...)
    - Preserves dtype/device of input.
    """
    if not torch.is_tensor(x):
        raise TypeError(f"Expected torch.Tensor, got: {type(x)}")
    if not x.is_floating_point():
        raise TypeError(f"Expected floating tensor for noise injection, got dtype={x.dtype}")

    t = int(noise_step)
    if t < 0 or t > 999:
        raise ValueError(f"noise_step must be in [0, 999], got {noise_step}")

    num_steps = 1000
    # beta schedule (same as VCD reference)
    betas = torch.linspace(-6, 6, num_steps, device=x.device, dtype=torch.float32)
    betas = torch.sigmoid(betas) * (0.5e-2 - 1e-5) + 1e-5
    alphas = 1.0 - betas
    alphas_prod = torch.cumprod(alphas, dim=0)
    alphas_bar_sqrt = torch.sqrt(alphas_prod)
    one_minus_alphas_bar_sqrt = torch.sqrt(1.0 - alphas_prod)

    noise = torch.randn_like(x, dtype=torch.float32)
    x0 = x.to(torch.float32)
    xt = alphas_bar_sqrt[t] * x0 + one_minus_alphas_bar_sqrt[t] * noise
    return xt.to(dtype=x.dtype)



"""CASPER-Wan LoRA layers and the two training losses used in the paper.

The caller supplies the original frozen model and encoded video conditions.
This module has no downloader, model loading, training job or device side effects.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Fixed linear map with a zero-initialised rank-r residual."""

    def __init__(self, base: nn.Linear, rank: int = 8):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.rank = rank
        spec = dict(bias=False, device=base.weight.device, dtype=torch.float32)
        self.down = nn.Linear(base.in_features, rank, **spec)
        self.up = nn.Linear(rank, base.out_features, **spec)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        # The experiment calls the transformer under CUDA bfloat16 autocast.
        delta = self.up(self.down(x.float()))
        return self.base(x) + delta.to(x.dtype)


def add(model, rank=8, seed=431):
    """Attach the Q and V branches to each of the 30 attention blocks."""
    model.requires_grad_(False)
    torch.manual_seed(seed)
    for block in model.blocks:
        for name in ("q", "v"):
            layer = getattr(block.self_attn, name)
            if isinstance(layer, LoRALinear):
                raise ValueError("Adapter is already attached")
            setattr(block.self_attn, name, LoRALinear(layer, rank))
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if len(params) != 120 or sum(p.numel() for p in params.values()) != 30 * 2 * 2 * 1536 * rank:
        raise ValueError("Unexpected CASPER-Wan configuration")
    return params


def velocity(model, x, sigma, cond, text, clip):
    """Denoiser interface of the CASPER-Wan transformer."""
    if x.shape[1] != 16 or cond.shape[1] != 20:
        raise ValueError("Expected 16 latent and 20 conditioning channels")
    length = x.shape[2] * x.shape[3] * x.shape[4] // 4
    t = torch.as_tensor(sigma, device=x.device, dtype=torch.float32)
    t = t.reshape(-1).expand(x.shape[0]) * 1000
    with torch.autocast("cuda", torch.bfloat16):
        return model(x.to(torch.bfloat16), t, text, length, clip_fea=clip, y=cond).float()


def flow_loss(predict, y, area, sigma, noise):
    """predict(x, sigma) is the denoiser bound to the conditioning tensors."""
    v = predict((1 - sigma) * y + sigma * noise, sigma)
    e = (v - (noise - y)).square().mean(1, keepdim=True)
    return 0.5 * (e.mean() + (area * e).sum() / area.sum())


def energy(delta, weights):
    robust = torch.sqrt(delta.square() + 1e-4) - 0.01
    e = robust.mean(dim=1, keepdim=True)
    return (e * weights).sum() / weights.sum().clamp(min=1)


def recovery_loss(predict, y, area, sigma, noise):
    """Intermediate generation state with differentiation only at the last step."""
    remaining = 1 if sigma < 0.5 else 2
    with torch.no_grad():
        u = noise
        for j in range(4 - remaining):
            u = u - predict(u, 1 - j / 4) / 4
    s = remaining / 4
    residual = u - s * predict(u, s) - y
    inside = area[None].float() if area.ndim == 4 else area.float()
    halo = F.max_pool3d(inside, (1, 3, 3), stride=1, padding=(0, 1, 1))
    w = 0.04 + inside + 0.3 * (halo - inside)
    time_weights = torch.maximum(w[:, :, 1:], w[:, :, :-1])
    temporal = energy(torch.diff(residual, dim=2), time_weights)
    return (0.8 * energy(residual, w) + 0.2 * temporal) / s


@torch.no_grad()
def render_latent(predict, shape, seed, device, steps=16):
    x = torch.randn(shape, device=device, generator=torch.Generator(device=device).manual_seed(seed))
    for j in range(steps):
        x = x - predict(x, 1 - j / steps) / steps
    return x

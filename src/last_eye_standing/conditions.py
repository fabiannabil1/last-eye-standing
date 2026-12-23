"""Universes: eight ways the real world ruins a camera image.

Each function takes images in 0..1 of shape [B,3,H,W] and a severity [B] in 0..1.
"""
import math
import torch
import torch.nn.functional as F

NAMES = ["night", "fog", "rain", "glare", "motion", "lowres", "noise", "dirt"]


def _s(s):
    return s.view(-1, 1, 1, 1)


def _blobs(b, h, w, cells, g, dev):
    """Smooth random field in 0..1."""
    f = torch.rand(b, 1, cells, cells, device=dev, generator=g)
    f = F.interpolate(f, (h, w), mode="bicubic", align_corners=False)
    lo, hi = f.amin((2, 3), keepdim=True), f.amax((2, 3), keepdim=True)
    return (f - lo) / (hi - lo)


def _streak(x, angle, length):
    """Average each image along its own direction."""
    b, c, h, w = x.shape
    t = torch.linspace(-0.5, 0.5, 13, device=x.device)
    dx, dy = torch.cos(angle) * length * 2 / w, torch.sin(angle) * length * 2 / h
    base = F.affine_grid(torch.eye(2, 3, device=x.device).expand(b, 2, 3), (b, c, h, w), align_corners=False)
    out = 0
    for k in t:
        shift = torch.stack([dx * k, dy * k], -1).view(b, 1, 1, 2)
        out = out + F.grid_sample(x, base + shift, padding_mode="reflection", align_corners=False)
    return out / len(t)


def night(x, s, g):
    s = _s(s)
    grey = x.mean(1, keepdim=True)
    x = (x * 0.5 + grey * 0.5) * torch.tensor([0.75, 0.9, 1.2], device=x.device).view(1, 3, 1, 1)
    x = x.clamp(0, 1) ** (1 + 0.8 * s) * (0.42 - 0.3 * s)
    return x + torch.randn(x.shape, device=x.device, generator=g) * (0.015 + 0.03 * s)


def fog(x, s, g):
    b, _, h, w = x.shape
    s = _s(s)
    density = (0.45 + 0.4 * s) + 0.25 * (_blobs(b, h, w, 4, g, x.device) - 0.5)
    return x * (1 - density) + 0.8 * density


def rain(x, s, g):
    b, _, h, w = x.shape
    drops = (torch.rand(b, 1, h, w, device=x.device, generator=g) < _s(0.02 + 0.05 * s)).float()
    angle = math.pi / 2 + (torch.rand(b, device=x.device, generator=g) - 0.5) * 0.8
    drops = (_streak(drops, angle, 10 + 10 * s) * 5).clamp(0, 1)
    return x * (0.8 - 0.25 * _s(s)) + drops * 0.75


def glare(x, s, g):
    b, _, h, w = x.shape
    c = torch.rand(b, 2, device=x.device, generator=g)
    yy, xx = torch.meshgrid(torch.linspace(0, 1, h, device=x.device), torch.linspace(0, 1, w, device=x.device), indexing="ij")
    d = ((xx - c[:, 0].view(-1, 1, 1)) ** 2 + (yy - c[:, 1].view(-1, 1, 1)) ** 2).sqrt().unsqueeze(1)
    light = torch.exp(-d / (0.18 + 0.32 * _s(s))) * 1.5
    return x * (1 - 0.35 * _s(s)) + light * torch.tensor([1.0, 0.95, 0.8], device=x.device).view(1, 3, 1, 1) + 0.12 * _s(s)


def motion(x, s, g):
    return _streak(x, torch.rand(len(x), device=x.device, generator=g) * math.pi, 9 + 17 * s)


def lowres(x, s, g):
    h, w = x.shape[-2:]
    out = torch.empty_like(x)
    size = (30 - 14 * s).round().int()
    for k in size.unique().tolist():
        m = size == k
        out[m] = F.interpolate(F.interpolate(x[m], (k, k), mode="area"), (h, w), mode="nearest")
    return out


def noise(x, s, g):
    return x + torch.randn(x.shape, device=x.device, generator=g) * (0.15 + 0.3 * _s(s))


def dirt(x, s, g):
    b, _, h, w = x.shape
    mask = ((_blobs(b, h, w, 9, g, x.device) - (0.62 - 0.14 * _s(s))) * 12).clamp(0, 1)
    mud = torch.tensor([0.2, 0.15, 0.1], device=x.device).view(1, 3, 1, 1)
    return x * (1 - mask) + mud * mask


FUNCS = [night, fog, rain, glare, motion, lowres, noise, dirt]


def apply(x, law, g):
    """law[i] is the universe of image i, or -1 to leave it clean."""
    s = torch.rand(len(x), device=x.device, generator=g)
    out = x.clone()
    for k, f in enumerate(FUNCS):
        m = law == k
        if m.any():
            out[m] = f(x[m], s[m], g).clamp(0, 1).to(out.dtype)
    return out

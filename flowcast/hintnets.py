"""Hint-driven forecast networks (see flowcast/hints.py for the hints themselves).

HintedFlowCast  FlowCastNet with the hint channels concatenated to its input. The extra stem weights start at
                zero, so it starts as the trained FlowCastNet and fine-tuning measures what the hints add.

HintTex         A deterministic refiner on top of a frozen forecaster:

                    forecast = base + c + g * highpass(texture hint)

                The correction c and gain g are predicted on a coarser grid. The texture branch transports
                observed radar texture. The independent correction can still affect the forecast spectrum.

HintDiff        A conditional flow-matching (rectified flow) generator for the residual between the truth and
                the frozen forecast (CorrDiff / CasCast style, but small), conditioned on the forecast, the
                last observations and the hints. A non-adversarial replacement for the GAN refiner: it is
                trained with a plain regression loss on velocities, so it has no discriminator to fool, and
                each call draws a new sample.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import hints as H
from .data import OUT_FRAMES
from .losses import _lowpass
from .model import FlowCastNet

HINT_NAMES = ('motion', 'texture', 'valid', 'orientation')
N_HINT = sum(H.HINT_CHANNELS[n] for n in HINT_NAMES)       # 29


def _hint_stack(x, motion=None, steps=OUT_FRAMES):
    with torch.autocast('cuda', enabled=False):
        return H.stack(H.compute(x.float(), motion, steps), HINT_NAMES)


def append_input_channels(conv, count):
    """Expand a CPU stem while preserving its original weights and RNG state."""
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        expanded = nn.Conv2d(conv.in_channels + count, conv.out_channels, conv.kernel_size,
                             padding=conv.padding)
        expanded.weight.zero_()
        expanded.weight[:, :conv.in_channels].copy_(conv.weight)
        expanded.bias.copy_(conv.bias)
    return expanded


# ----------------------------------------------------------------------------- FlowCastNet + hints
class HintedFlowCast(FlowCastNet):
    def __init__(self, hint_channels=None, **kw):
        super().__init__(**kw)
        expected = N_HINT + 2 * (self.out_frames - OUT_FRAMES)
        if hint_channels is not None and hint_channels != expected:
            raise ValueError(f'Expected {expected} hint channels for {self.out_frames} forecast steps')
        self.config.update(arch='flowcast_hint', hint_channels=expected)
        self.stem[1] = append_input_channels(self.stem[1], expected * self.patch ** 2)

    def load_flowcast(self, state):
        """Load a plain FlowCastNet state dict (hint weights stay zero)."""
        key = 'stem.1.weight'
        w = state[key]
        state = dict(state)
        new = self.stem[1].weight.detach().clone()
        new[:, :w.shape[1]] = w.to(new)
        new[:, w.shape[1]:] = 0
        state[key] = new
        self.load_state_dict(state)

    def stem_input(self, x):
        return torch.cat([x, _hint_stack(x, steps=self.out_frames).to(x.dtype)], 1)


# ----------------------------------------------------------------------------- shared blocks
class ResBlock(nn.Module):
    def __init__(self, ch, emb=0):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, ch), nn.Conv2d(ch, ch, 3, padding=1)
        self.n2, self.c2 = nn.GroupNorm(8, ch), nn.Conv2d(ch, ch, 3, padding=1)
        self.emb = nn.Linear(emb, 2 * ch) if emb else None
        nn.init.zeros_(self.c2.weight)
        nn.init.zeros_(self.c2.bias)

    def forward(self, x, e=None):
        h = self.c1(F.silu(self.n1(x)))
        h = self.n2(h)
        if self.emb is not None:
            scale, shift = self.emb(e)[:, :, None, None].chunk(2, 1)
            h = h * (1 + scale) + shift
        return x + self.c2(F.silu(h))


class Attention(nn.Module):
    def __init__(self, ch, heads=4):
        super().__init__()
        self.norm, self.qkv, self.proj, self.heads = nn.GroupNorm(8, ch), nn.Conv2d(ch, 3 * ch, 1), nn.Conv2d(ch, ch, 1), heads
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, self.heads, c // self.heads, h * w).transpose(-1, -2).unbind(1)
        y = F.scaled_dot_product_attention(q, k, v)
        return x + self.proj(y.transpose(-1, -2).reshape(b, c, h, w))


def _up(t, size):
    return F.interpolate(t, size=size, mode='bilinear', align_corners=False)


# ----------------------------------------------------------------------------- HintTex
class HintTex(nn.Module):
    def __init__(self, frames=12, cond=4, hint_channels=N_HINT, widths=(48, 96, 192, 256), gain0=0.1, smooth=0.0,
                 corr_smooth=None, feather=0.0):
        super().__init__()
        self.frames, self.cond, self.smooth = frames, cond, smooth
        self.corr_smooth = smooth if corr_smooth is None else corr_smooth
        self.feather = feather    # px; also an inference option (predict.load_model '?feather=10'), see forward
        self.config = dict(frames=frames, cond=cond, hint_channels=hint_channels, widths=list(widths), gain0=gain0,
                           smooth=smooth, corr_smooth=self.corr_smooth, feather=feather)
        w0, w1, w2, w3 = widths
        self.inp = nn.Conv2d(frames + cond + hint_channels, w0, 3, padding=1)
        self.e0 = ResBlock(w0)
        self.d0 = nn.Conv2d(w0, w1, 3, stride=2, padding=1)
        self.e1 = ResBlock(w1)
        self.d1 = nn.Conv2d(w1, w2, 3, stride=2, padding=1)
        self.e2 = ResBlock(w2)
        self.d2 = nn.Conv2d(w2, w3, 3, stride=2, padding=1)
        self.mid = nn.Sequential(ResBlock(w3), ResBlock(w3), ResBlock(w3))
        self.u2 = nn.Conv2d(w3 + w2, w2, 3, padding=1)
        self.o2 = nn.Sequential(ResBlock(w2), ResBlock(w2))
        self.gain = nn.Conv2d(w2, frames, 3, padding=1)
        self.corr = nn.Conv2d(w2, frames, 3, padding=1)
        for head in (self.gain, self.corr):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        with torch.no_grad():               # g = 2 sigmoid(z), starting at gain0 everywhere
            self.gain.bias.fill_(math.log(gain0 / (2 - gain0)))

    def forward(self, base, context, hints):
        """base (B, 12, H, W), context (B, cond, H, W) on [0, 1]; hints dict from flowcast.hints.compute."""
        x = torch.cat([base, context, H.stack(hints, HINT_NAMES)], 1)
        x0 = self.e0(self.inp(x))
        x1 = self.e1(self.d0(x0))
        x2 = self.e2(self.d1(x1))
        y = self.mid(self.d2(x2))
        y = self.o2(self.u2(torch.cat([_up(y, x2.shape[-2:]), x2], 1)))
        g = 2 * torch.sigmoid(self.gain(y).float())
        c = self.corr(y).float()
        g = _up(g, base.shape[-2:])
        c = _up(c, base.shape[-2:])
        # Without low-passing, the correction c draws spots wherever the texture hint is empty, to satisfy the texture
        # loss: at its grid's Nyquist wavelength (8 km) with bilinear upsampling only, and at 12-16 km spots after a
        # sigma-4 low-pass. With sigma 8 (corr_smooth) it carries nothing below ~30 km, outside the loss's bands.
        if self.smooth > 0:
            g = _lowpass(g, self.smooth)
        if self.corr_smooth > 0:
            c = _lowpass(c, self.corr_smooth)
        detail = H.highpass(hints['texture'].float())
        if self.feather > 0:
            # The texture hint stops abruptly where its trajectories leave the domain (inflow edge); high-passed, that
            # step becomes a thin line in the forecast. Fade the detail out over a band inside the covered area.
            r = int(round(self.feather))
            covered = (hints['valid'] > 0.99).float()
            covered = -F.max_pool2d(-covered, 2 * r + 1, stride=1, padding=r)       # erode by r px
            detail = detail * _lowpass(covered, max(1.0, self.feather / 3))
        textured = g * detail
        return base.float() + c + textured, {'gain': g, 'corr': c, 'detail': detail, 'textured': textured}


# ----------------------------------------------------------------------------- HintDiff
def time_embedding(s, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=s.device, dtype=torch.float32) / half)
    a = s.float()[:, None] * 1000 * freqs[None]
    return torch.cat([a.sin(), a.cos()], 1)


class FlowMatchUNet(nn.Module):
    """Velocity network v(x_s, cond, s). Works on a 2x space-to-depth grid (384 -> 192) to save memory."""

    def __init__(self, frames=12, cond_channels=12 + 4 + N_HINT, widths=(64, 128, 256, 384), emb=256, blocks=2):
        super().__init__()
        self.frames, self.cond_channels = frames, cond_channels
        self.config = dict(frames=frames, cond_channels=cond_channels, widths=list(widths), emb=emb, blocks=blocks)
        self.emb_dim = emb
        self.t_mlp = nn.Sequential(nn.Linear(emb, emb), nn.SiLU(), nn.Linear(emb, emb))
        base_channels = min(cond_channels, frames + 4)
        self.stem = nn.Conv2d(4 * (frames + base_channels), widths[0], 3, padding=1)
        if cond_channels > base_channels:
            self.stem = append_input_channels(self.stem, 4 * (cond_channels - base_channels))
        self.down_blocks, self.downs = nn.ModuleList(), nn.ModuleList()
        for i, w in enumerate(widths):
            self.down_blocks.append(nn.ModuleList(ResBlock(w, emb) for _ in range(blocks)))
            if i < len(widths) - 1:
                self.downs.append(nn.Conv2d(w, widths[i + 1], 3, stride=2, padding=1))
        self.mid1, self.mid_attn, self.mid2 = ResBlock(widths[-1], emb), Attention(widths[-1]), ResBlock(widths[-1], emb)
        self.ups, self.fuse, self.up_blocks = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for i in reversed(range(len(widths) - 1)):
            self.ups.append(nn.Conv2d(widths[i + 1], widths[i], 3, padding=1))
            self.fuse.append(nn.Conv2d(2 * widths[i], widths[i], 1))
            self.up_blocks.append(nn.ModuleList(ResBlock(widths[i], emb) for _ in range(blocks)))
        self.out_norm = nn.GroupNorm(8, widths[0])
        self.out = nn.Conv2d(widths[0], 4 * frames, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, xs, cond, s):
        e = self.t_mlp(time_embedding(s, self.emb_dim))
        h = self.stem(F.pixel_unshuffle(torch.cat([xs, cond.to(xs.dtype)], 1), 2))
        skips = []
        for i, blocks in enumerate(self.down_blocks):
            for blk in blocks:
                h = blk(h, e)
            if i < len(self.downs):
                skips.append(h)
                h = self.downs[i](h)
        h = self.mid2(self.mid_attn(self.mid1(h, e)), e)
        for up, fuse, blocks in zip(self.ups, self.fuse, self.up_blocks):
            skip = skips.pop()
            h = fuse(torch.cat([up(_up(h, skip.shape[-2:])), skip], 1))
            for blk in blocks:
                h = blk(h, e)
        return F.pixel_shuffle(self.out(F.silu(self.out_norm(h))), 2)


def diff_condition(base, inputs, hints=None):
    parts = [base, inputs[:, -4:]]
    if hints is not None:
        parts.append(H.stack(hints, HINT_NAMES))
    return torch.cat(parts, 1).float()


@torch.no_grad()
def sample_flow(net, cond, steps=16, scale=0.1, generator=None, temp=1.0):
    """Euler integration of dx/ds = v(x, s) from noise (s = 0) to data (s = 1). Returns the residual (unscaled).
    temp < 1 shrinks the starting noise and changes the sampled distribution."""
    b = cond.shape[0]
    shape = (b, net.frames, *cond.shape[-2:])
    z = torch.randn(shape, device=cond.device, generator=generator)
    if temp != 1.0:
        z = z * temp
    for i in range(steps):
        s = torch.full((b,), i / steps, device=cond.device)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=cond.is_cuda):
            v = net(z, cond, s).float()
        z = z + v / steps
    return z * scale


# ----------------------------------------------------------------------------- model interface wrappers
class HintRefined(nn.Module):
    """Frozen base + HintTex or HintDiff behind the FlowCast model interface (x -> {'forecast'})."""

    def __init__(self, base, net, kind, use_hints=True, steps=16, scale=0.1, seed=0, temp=1.0, ens=1,
                 base_format='uint8'):
        super().__init__()
        self.base, self.net, self.kind = base, net, kind
        self.use_hints, self.steps, self.scale, self.seed = use_hints, steps, scale, seed
        self.temp, self.ens = temp, ens          # hintdiff: noise temperature; mean of `ens` samples
        self.base_format = base_format
        if steps < 1 or ens < 1 or scale <= 0 or not math.isfinite(temp) or temp < 0:
            raise ValueError('Invalid flow-matching sampling configuration')
        self.config = {'arch': getattr(base, 'config', {}).get('arch', kind)}
        self._gen = None

    def forward(self, x):
        from .predict import prepare_base
        base = prepare_base(self.base(x)['forecast'], self.base_format)
        hints = None
        if self.kind == 'hinttex' or self.use_hints:
            with torch.autocast('cuda', enabled=False):
                hints = H.compute(x.float())
        if self.kind == 'hinttex':
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=x.is_cuda):
                out, _ = self.net(base, x[:, -self.net.cond:].float(), hints)
            return {'forecast': out.float()}
        if self._gen is None or self._gen.device != x.device:
            self._gen = torch.Generator(device=x.device).manual_seed(self.seed)
        cond = diff_condition(base, x.float(), hints)
        if self.ens == 1:
            residual = sample_flow(self.net, cond, self.steps, self.scale, self._gen, temp=self.temp)
            return {'forecast': base + residual}
        mean = torch.zeros_like(base)
        for _ in range(self.ens):
            residual = sample_flow(self.net, cond, self.steps, self.scale, self._gen, temp=self.temp)
            mean += (base + residual).clamp(0, 1)
        return {'forecast': mean / self.ens}

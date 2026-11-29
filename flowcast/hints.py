"""Run-time hints for the forecast networks (the CorridorKey idea applied to nowcasting).

CorridorKey (Corridor Digital's neural green-screen keyer) does not ask its network to find the subject from
scratch: a cheap, rough "alpha hint" is computed first and fed in as an extra input channel, and the network
only refines it. Here the hints are computed from the observed radar at run time with classic computer vision,
cost nothing to learn, and are given to the network as extra input channels:

  motion       DIS optical flow (OpenCV) over the last 3 frame pairs: where every pixel is moving (2 ch)
  texture      the last observation carried along that motion for each lead time (semi-Lagrangian, on the GPU),
               with the motion smoothed first so the small-scale detail is translated rather than sheared: what
               real radar detail looks like at each lead (12 ch)
  valid        fraction of each pixel's trajectory that starts inside the domain; 0 where rain would flow in
               across the edge and the texture hint has nothing to show (12 ch)
  orientation  structure tensor of the last observation: coherence * (cos 2theta, sin 2theta) and log texture
               energy, i.e. the local orientation of bands and lines and how strongly oriented they are (3 ch)
"""
import concurrent.futures

import numpy as np
import torch
import torch.nn.functional as F

from .data import OUT_FRAMES
from .losses import _lowpass
from .optical_flow import backward_motion, legacy_config

TEXTURE_SIGMA = 12.0      # px: motion smoothing for the texture hint (rigid translation below ~30 km)
# The plain average of the last three DIS pairs. Every hinted checkpoint and cache was trained with this motion,
# so it stays fixed when the optical-flow baseline's defaults change.
MOTION_CONFIG = legacy_config()
HINT_CHANNELS = {'motion': 2, 'texture': OUT_FRAMES, 'valid': OUT_FRAMES, 'orientation': 3}


def motion_numpy(inputs, workers=8):
    """inputs uint8 (B, T, H, W) -> backward motion (B, 2, H, W) float32 in px per 5 min (DIS, CPU threads)."""
    inputs = np.asarray(inputs)
    with concurrent.futures.ThreadPoolExecutor(min(workers, len(inputs))) as pool:
        flows = list(pool.map(lambda f: backward_motion(np.ascontiguousarray(f), config=MOTION_CONFIG), inputs))
    return np.stack(flows).transpose(0, 3, 1, 2).astype(np.float32)


def motion_torch(x):
    """x (B, T, H, W) on [0, 1] (any device) -> backward motion tensor on the same device."""
    frames = (x[:, -4:].float().clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
    return torch.as_tensor(motion_numpy(frames), device=x.device)


def gaussian_blur(z, sigma):
    """Separable Gaussian blur of (B, C, H, W) with reflect padding."""
    if sigma <= 0:
        return z
    return _lowpass(z, sigma)


def _normalise(px, size):
    return px * (2.0 / (size - 1)) - 1.0


def advect(last, motion, steps=OUT_FRAMES, sigma=0.0):
    """Semi-Lagrangian extrapolation through a stationary motion field (GPU version of optical_flow.extrapolate).

    last (B, 1, H, W), motion (B, 2, H, W) backward displacement in px.
    Returns the advected field and the in-domain coverage, both (B, steps, H, W)."""
    b, _, h, w = last.shape
    motion = gaussian_blur(motion.float(), sigma)
    ys, xs = torch.meshgrid(torch.arange(h, device=last.device, dtype=torch.float32),
                            torch.arange(w, device=last.device, dtype=torch.float32), indexing='ij')
    x = xs.expand(b, h, w)
    y = ys.expand(b, h, w)
    ones = torch.ones_like(last, dtype=torch.float32)
    fields, valid = [], []
    for _ in range(steps):
        grid = torch.stack([_normalise(x, w), _normalise(y, h)], -1)
        d = F.grid_sample(motion, grid, mode='bilinear', padding_mode='border', align_corners=True)
        x, y = x + d[:, 0], y + d[:, 1]
        grid = torch.stack([_normalise(x, w), _normalise(y, h)], -1)
        fields.append(F.grid_sample(last.float(), grid, mode='bilinear', padding_mode='zeros', align_corners=True)[:, 0])
        valid.append(F.grid_sample(ones, grid, mode='bilinear', padding_mode='zeros', align_corners=True)[:, 0])
    return torch.stack(fields, 1), torch.stack(valid, 1)


def orientation(frame, rho=4.0):
    """Structure tensor of (B, 1, H, W): coherence-weighted orientation (cos 2t, sin 2t) and log energy (B, 3, H, W)."""
    f = gaussian_blur(frame.float(), 1.0)
    gx = F.pad(f[..., :, 2:] - f[..., :, :-2], (1, 1, 0, 0), mode='replicate') / 2
    gy = F.pad(f[..., 2:, :] - f[..., :-2, :], (0, 0, 1, 1), mode='replicate') / 2
    j = gaussian_blur(torch.cat([gx * gx, gy * gy, gx * gy], 1), rho)
    jxx, jyy, jxy = j[:, 0:1], j[:, 1:2], j[:, 2:3]
    trace = jxx + jyy + 1e-6
    return torch.cat([(jxx - jyy) / trace, 2 * jxy / trace, (torch.log(trace) + 9.0) / 4.0], 1)


@torch.no_grad()
def compute(x, motion=None, steps=OUT_FRAMES, sigma=TEXTURE_SIGMA):
    """All hints for inputs x (B, T, H, W) on [0, 1]. Returns a dict of (B, C, H, W) float tensors."""
    if motion is None:
        motion = motion_torch(x)
    last = x[:, -1:].float()
    texture, valid = advect(last, motion, steps, sigma)
    return {'motion': motion.float() / 10.0, 'texture': texture, 'valid': valid, 'orientation': orientation(last)}


def stack(hints, names=('motion', 'texture', 'valid', 'orientation')):
    return torch.cat([hints[n] for n in names], 1)


def highpass(z, sigma=3.0):
    """Detail below ~16 km (the same split as the scale-split losses)."""
    return z - _lowpass(z, sigma)


def texture_detail(hints, feather=0.0):
    """High-passed texture hint. With feather > 0 (px), the detail fades out over a band inside the covered area:
    the texture hint stops abruptly where its trajectories leave the domain, and high-passed, that step would
    become a thin line in the forecast."""
    detail = highpass(hints['texture'].float())
    if feather > 0:
        r = int(round(feather))
        covered = (hints['valid'] > 0.99).float()
        covered = -F.max_pool2d(-covered, 2 * r + 1, stride=1, padding=r)       # erode by r px
        detail = detail * _lowpass(covered, max(1.0, feather / 3))
    return detail

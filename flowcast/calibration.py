"""Per-lead quantile mapping of a frozen forecaster: a training-free intensity recalibration.

For each lead time, forecast values are mapped through F_obs^-1(F_fc(v)), so the forecast's intensity distribution
matches the observed one. It moves every threshold's frequency bias towards 1 without changing where storms are, which
makes it a control for losses that mainly correct bias (focal Tversky, Jaccard): if quantile mapping gains as much
CSI-M as a fine-tune does, the fine-tune is not adding spatial skill.
"""
import numpy as np
import torch

LEVELS = 4001


def _inverse_cdf(hist, probabilities):
    """Values (0-255 scale) at the given probabilities, treating each integer bin as uniform on [k - 0.5, k + 0.5]."""
    cdf = np.concatenate([[0.0], np.cumsum(hist, dtype=np.float64)])
    cdf /= cdf[-1]
    edges = np.arange(-0.5, 256.0)
    keep = np.concatenate([[True], np.diff(cdf) > 0])          # drop empty bins: the inverse jumps across them
    return np.interp(probabilities, cdf[keep], edges[keep])


def fit_quantile_map(forecast_hist, observed_hist, levels=LEVELS):
    """forecast_hist, observed_hist: (leads, 256) counts -> knots (leads, levels) for x (forecast) and y (mapped)."""
    p = np.linspace(0.0, 1.0, levels)
    x = np.stack([_inverse_cdf(h, p) for h in forecast_hist])
    y = np.stack([_inverse_cdf(h, p) for h in observed_hist])
    # Strictly increasing knots for interpolation; ties come from rounding in the cached forecasts.
    x = x + np.arange(levels) * 1e-7
    return x.astype(np.float32), np.clip(y, 0, 255).astype(np.float32)


def interp(v, xk, yk):
    """Piecewise-linear interpolation of v (N, ...) through monotone knots xk, yk (N, K), clamped at both ends."""
    flat = v.reshape(v.shape[0], -1).float().contiguous()
    xk, yk = xk.to(flat).contiguous(), yk.to(flat)
    i = torch.searchsorted(xk, flat).clamp(1, xk.shape[1] - 1)
    x0, x1 = xk.gather(1, i - 1), xk.gather(1, i)
    y0, y1 = yk.gather(1, i - 1), yk.gather(1, i)
    w = ((flat - x0) / (x1 - x0)).clamp(0, 1)
    return (y0 + w * (y1 - y0)).view_as(v)


class QuantileMapped(torch.nn.Module):
    """Frozen base forecaster followed by the per-lead quantile map, behind the FlowCast model interface."""

    def __init__(self, base, x, y):
        super().__init__()
        self.base = base
        self.register_buffer('x', torch.as_tensor(x))
        self.register_buffer('y', torch.as_tensor(y))
        self.config = {'arch': getattr(base, 'config', {}).get('arch', 'qmap')}

    def forward(self, inputs):
        pred = self.base(inputs)['forecast'].float().clamp(0, 1) * 255
        mapped = interp(pred.transpose(0, 1), self.x, self.y).transpose(0, 1)    # leads first: one map per lead
        return {'forecast': mapped / 255}

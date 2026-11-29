"""Training-free texture injection: the skill-sharpness frontier, and where advected radar detail is predictable.

For each window, one pass computes the pretrained Earthformer forecast, its per-lead quantile map (fit_qmap.py) and the
optical-flow texture hint of flowcast/hints.py, then scores

    forecast(base, gain) = base + gain * highpass(advected last observation)        (faded near the inflow edge)

for base in {Earthformer, quantile-mapped Earthformer} and every --gains value. This is HintTex with a constant gain
and no correction map and no training, so it is the frontier a trained refiner (HintTex, the GAN refiner) has to beat.

The same pass accumulates, for each lead and wavelength, the correlation with the observation of Earthformer, the
advected last observation (Lagrangian persistence) and the last observation (Eulerian persistence): the scales at which
each source still carries information at each lead.

    python frontier.py --split test --out results/frontier/test
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from evaluate import per_sample
from flowcast import hints as H
from flowcast.data import IN_FRAMES, OUT_FRAMES, iter_test_blocks, iter_val_blocks
from flowcast.losses import _radial_index
from flowcast.metrics import Scores
from flowcast.predict import forecast, load_model, source_record
from flowcast.sharpness import Sharpness

FEATHER = 10.0      # px, as in the final HintTex


class SpectralCorrelation:
    """Per lead and radial wavenumber: sum Re(A B*), sum |A|^2, sum |B|^2 over windows -> correlation."""

    def __init__(self, names, leads, size, device):
        index, counts, win = _radial_index(size, size, device)
        self.index, self.win, self.bins = index, win, counts.numel()
        self.cross = {n: torch.zeros(leads, self.bins, dtype=torch.float64, device=device) for n in names}
        self.power = {n: torch.zeros_like(self.cross[n]) for n in names}
        self.obs = torch.zeros(leads, self.bins, dtype=torch.float64, device=device)

    def _bin(self, z):
        b, t = z.shape[:2]
        out = torch.zeros(b * t, self.bins, dtype=torch.float64, device=z.device)
        return out.index_add_(1, self.index, z.flatten(0, 1).flatten(1).double()).view(b, t, -1).sum(0)

    def update(self, fields, target):
        ft = torch.fft.rfft2(target.float() * self.win, norm='ortho')
        self.obs += self._bin(ft.real ** 2 + ft.imag ** 2)
        for name, field in fields.items():
            ff = torch.fft.rfft2(field.float() * self.win, norm='ortho')
            self.cross[name] += self._bin(ff.real * ft.real + ff.imag * ft.imag)
            self.power[name] += self._bin(ff.real ** 2 + ff.imag ** 2)

    def result(self):
        size = 2 * (self.bins - 1)
        k = np.arange(self.bins)
        return {'wavelength_km': [None] + [float(size / i) for i in k[1:]],
                'correlation': {n: (self.cross[n] / (self.power[n] * self.obs).sqrt().clamp_min(1e-30)).cpu().numpy().tolist()
                                for n in self.cross}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--split', choices=('test', 'val'), default='test')
    parser.add_argument('--out', required=True)
    parser.add_argument('--base', default='earthformer-pretrained')
    parser.add_argument('--qmap', default='results/calibration/ef_qmap.npz')
    parser.add_argument('--gains', default='0,0.25,0.5,0.75,1')
    parser.add_argument('--chunk', type=int, default=4)
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--vram-gb', type=float, default=6.0)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    gains = [float(g) for g in args.gains.split(',')]
    device = args.device
    if device == 'cuda':
        device = f'cuda:{torch.cuda.current_device()}'
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.vram_gb * 1e9 / torch.cuda.mem_get_info(device)[1]), device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = load_model(args.base, device)
    from flowcast.calibration import interp
    with np.load(args.qmap) as knots:
        qx, qy = torch.as_tensor(knots['x'], device=device), torch.as_tensor(knots['y'], device=device)
    variants = {f'{prefix}_tex{g:g}': (prefix, g) for prefix in ('ef', 'efq') for g in gains}
    scores = {k: Scores(OUT_FRAMES, device=device) for k in variants}
    sharp = {k: Sharpness(OUT_FRAMES, device=device) for k in variants}
    samples = {k: {} for k in variants}
    spectra = SpectralCorrelation(('earthformer', 'advected', 'persistence'), OUT_FRAMES, 384, device)

    blocks = iter_test_blocks if args.split == 'test' else iter_val_blocks
    started, count = time.time(), 0
    for start, block in blocks():
        if args.limit is not None and start >= args.limit:
            break
        if args.limit is not None:
            block = block[:args.limit - start]
        for i in range(0, len(block), args.chunk):
            inputs = block[i:i + args.chunk, :IN_FRAMES]
            target = torch.as_tensor(block[i:i + args.chunk, IN_FRAMES:], device=device).float()
            ef = torch.cat([o['forecast'] for o in forecast(model, inputs, batch=1)]).float()
            efq = interp(ef.transpose(0, 1), qx, qy).transpose(0, 1).clamp(0, 255)
            x = torch.as_tensor(inputs, device=device).float() / 255
            hints = H.compute(x)
            detail = H.texture_detail(hints, FEATHER) * 255
            spectra.update({'earthformer': ef, 'advected': hints['texture'] * 255,
                            'persistence': (x[:, -1:] * 255).expand_as(target)}, target)
            for key, (prefix, gain) in variants.items():
                pred = ((ef if prefix == 'ef' else efq) + gain * detail).clamp(0, 255)
                scores[key].update(pred, target)
                sharp[key].update(pred, target)
                for name, value in per_sample(pred, target).items():
                    samples[key].setdefault(name, []).append(value)
            count += len(inputs)
        print(f'{count} windows ({time.time() - started:.0f}s)', flush=True)

    results = {}
    for key, (prefix, gain) in variants.items():
        result = scores[key].result()
        result['sharp'] = sharp[key].result()
        result.update(windows=count, split=args.split, limit=args.limit, gain=gain, feather=FEATHER,
                      source=f'{"qmap(" if prefix == "efq" else ""}{args.base}{")" if prefix == "efq" else ""} + {gain:g} x texture',
                      weights={'base': source_record(args.base), 'qmap': source_record(f'qmap:{args.qmap}|{args.base}')})
        results[key] = result
        np.savez(out_dir / f'per_sample_{key}.npz', **{k: np.concatenate(v) for k, v in samples[key].items()})
    (out_dir / 'metrics.json').write_text(json.dumps(results, indent=1, allow_nan=False), encoding='utf-8')
    (out_dir / 'spectra.json').write_text(json.dumps({**spectra.result(), 'windows': count, 'split': args.split}),
                                          encoding='utf-8')
    for key, r in results.items():
        o = r['overall']
        print(f"{key:12s} CSI-M {o['csi_m'][0]:.4f}  BIAS-133 {o['bias'][0][2]:.3f}  "
              f"small60 {r['sharp']['small_scale_power'][-1]:.3f}  FSS133@17 {r['sharp']['fss'][1][2]:.4f}", flush=True)


if __name__ == '__main__':
    main()

"""Figures for the hint study: what the hints look like, and forecasts side by side.

    python misc/hint_figures.py hints --out results/hint/figures            # the hint channels for one test window
    python misc/hint_figures.py cases --out results/hint/figures --models "Label=source,..."   (wraps sharpen_figures)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent      # this script lives in misc/
sys.path.insert(0, str(ROOT))                       # so the flowcast package imports from the repo root

import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from flowcast import hints as H
from flowcast import viz
from flowcast.data import IN_FRAMES, read_test_samples


def hint_panel(out, index=1852):
    x = torch.as_tensor(read_test_samples([index]), dtype=torch.float32) / 255
    inp = x[:, :IN_FRAMES]
    h = H.compute(inp)
    m = (h['motion'][0] * 10).numpy()
    last = inp[0, -1].numpy() * 255
    fig, axes = plt.subplots(1, 6, figsize=(19, 3.7), facecolor=viz.PLATE)
    panels = [('Last observation (t0)', last, 'vil'),
              ('Motion hint (DIS optical flow)', last, 'flow'),
              ('Texture hint, t+30', h['texture'][0, 5].numpy() * 255, 'vil'),
              ('Texture hint, t+60', h['texture'][0, 11].numpy() * 255, 'vil'),
              ('Inflow mask, t+60 (valid)', h['valid'][0, 11].numpy(), 'mask'),
              ('Orientation hint (structure tensor)', None, 'orient')]
    for ax, (title, img, kind) in zip(axes, panels):
        ax.set_xticks([])
        ax.set_yticks([])
        if kind in ('vil', 'flow'):
            ax.imshow(img, cmap=viz.VIL_CMAP, norm=viz.VIL_NORM, interpolation='nearest', alpha=0.45 if kind == 'flow' else 1)
        if kind == 'flow':
            s = 16
            yy, xx = np.mgrid[s // 2:384:s, s // 2:384:s]
            # backward motion b: content at p came from p + b, so it moves along -b
            ax.quiver(xx, yy, -m[0, yy, xx], m[1, yy, xx], color='white', scale=60, width=0.004)
        if kind == 'mask':
            ax.imshow(img, cmap='gray', vmin=0, vmax=1)
        if kind == 'orient':
            o = h['orientation'][0].numpy()
            theta = 0.5 * np.arctan2(o[1], o[0])
            coh = np.clip(np.hypot(o[0], o[1]), 0, 1)
            hsv = np.stack([(theta / np.pi) % 1.0, coh, np.clip(o[2] * 0.9 + 0.1, 0, 1)], -1)
            ax.imshow(matplotlib.colors.hsv_to_rgb(hsv))
        ax.set_title(title, color=viz.PLATE_INK, fontsize=10)
    fig.suptitle(f'Run-time hints for test window {index}: computed from the observed radar only, no learning',
                 color=viz.PLATE_INK, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / 'hints.png', dpi=90, facecolor=viz.PLATE)
    plt.close(fig)
    print('wrote', out / 'hints.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('what', choices=['hints', 'cases'])
    parser.add_argument('--out', default='results/hint/figures')
    parser.add_argument('--models', default='')
    parser.add_argument('--index', type=int, default=1852)
    args = parser.parse_args()
    if args.what == 'hints':
        hint_panel(Path(args.out), args.index)
    else:
        import sharpen_figures
        sys.argv = ['misc/sharpen_figures.py', '--models', args.models, '--out', args.out]
        sharpen_figures.main()


if __name__ == '__main__':
    main()

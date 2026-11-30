"""Figures for the README story: optical flow alone, machine learning alone, and the two merged.

    python misc/readme_figures.py            # charts from results/compare (compare_report.py), CPU only
    python misc/readme_figures.py --gif      # also the four-panel hero animation (GPU inference on one test window)

Writes report/assets/skill_vs_detail.png, who_knows_what.png, storm_scales.png, all_methods_storm_a.png and
hybrid_storm_a.gif.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent      # this script lives in misc/
sys.path.insert(0, str(ROOT))                       # so the flowcast package imports from the repo root

import argparse
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ASSETS = ROOT / 'report' / 'assets'
SUMMARY = ROOT / 'results' / 'compare' / 'summary.json'
OF_V3 = ROOT / 'results' / 'compare' / 'test_ofv3' / 'metrics.json'

# Reference categorical palette, first three slots (validated for scatter use) plus a neutral reference grey.
OPTICAL, ML, HYBRID, GREY = '#f47230', '#257de0', '#00b894', '#8a9099'
INK, INK2, GRID = '#191919', '#5f6670', '#e7e7e7'


def style(ax):
    ax.set_facecolor('white')
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color('#c2c2c2')
    ax.tick_params(colors=INK2, labelsize=9)


def skill_vs_detail(s):
    """One simple chart: accuracy against sharpness for the handful of forecasts the README story needs."""
    m = {k: v['test'] for k, v in s['methods'].items() if 'test' in v}
    if OF_V3.exists():      # the repository's current optical flow (version 3)
        v3 = json.loads(OF_V3.read_text(encoding='utf-8'))['Optical flow']
        optical = {'csi_m': v3['overall']['csi_m'][0], 'small_power': v3['sharp']['small_scale_power']}
    else:
        optical = m['optical_flow']
    quarter = next(f for f in s['frontier'] if f['key'] == 'ef_tex0.25')
    # label, colour, value, label offset (points), text alignment
    pts = [
        ('Optical flow', OPTICAL, optical, (-12, 0), 'right'),
        ('FlowCastNet (ours)', ML, m['fc_original'], (12, 0), 'left'),
        ('Earthformer', ML, m['ef_original'], (-6, -36), 'left'),
        ('Earthformer + ¼ optical-flow detail\n(most accurate)', HYBRID, quarter, (12, 14), 'left'),
        ('Earthformer + HintTex\n(sharpest merge)', HYBRID, m['ef_hinttex_d_deep'], (-12, -18), 'right'),
    ]
    xy = {label: (max(0.004, v['small_power'][-1]), v['csi_m']) for label, _, v, _, _ in pts}
    fig, ax = plt.subplots(figsize=(9.5, 5.4), facecolor='white')
    style(ax)
    ax.set_xscale('log')
    ax.set_xlim(0.005, 1.6)
    ax.set_ylim(0.372, 0.462)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{100 * v:g}%'))
    ax.set_xticks([0.01, 0.03, 0.1, 0.3, 1.0])
    ax.set_xlabel('Sharpness →   fine detail kept at 60 minutes (% of real radar)', color=INK2, fontsize=10)
    ax.set_ylabel('Accuracy →   CSI-M', color=INK2, fontsize=10)
    # What each corner of the chart means.
    corner = dict(fontsize=10, color='#9aa0a8', fontstyle='italic')
    ax.text(0.006, 0.458, 'accurate but blurry', va='top', **corner)
    ax.text(1.5, 0.375, 'sharp but less accurate', ha='right', va='bottom', **corner)
    ax.text(1.5, 0.458, 'goal: accurate and sharp', ha='right', va='top', fontweight='bold',
            fontsize=10, color=HYBRID, fontstyle='italic')
    # Arrows: what adding optical-flow detail to Earthformer does.
    start = xy['Earthformer']
    for label in ('Earthformer + ¼ optical-flow detail\n(most accurate)', 'Earthformer + HintTex\n(sharpest merge)'):
        ax.annotate('', xy=xy[label], xytext=start, arrowprops=dict(
            arrowstyle='->', color=HYBRID, lw=1.4, alpha=0.7, shrinkA=8, shrinkB=11))
    ax.text(0.075, 0.4395, 'add optical-flow detail', color=HYBRID, fontsize=9.5, fontstyle='italic',
            ha='center', va='top', rotation=-4)
    for label, color, value, (dx, dy), ha in pts:
        x, y = xy[label]
        star = 'most accurate' in label
        ax.scatter([x], [y], s=420 if star else 130, color=color, edgecolor='white', linewidth=1.5 if star else 2,
                   zorder=4, marker='*' if star else 'o')
        ax.annotate(f'{label}\n{y:.4f} CSI-M · {100 * x:.1f}% detail', (x, y), xytext=(dx, dy),
                    textcoords='offset points', ha=ha, va='center', fontsize=9.5, color=INK, linespacing=1.3)
    fig.tight_layout()
    fig.savefig(ASSETS / 'skill_vs_detail.png', dpi=150, facecolor='white')
    plt.close(fig)


def who_knows_what(s):
    sp = s['spectra']
    wl = sp['wavelength_km']
    bands = [((6, 12), 'Small storm cells · 6–12 km', 'single thunderstorm cores; they live well under an hour'),
             ((12, 24), 'Storm cells · 12–24 km', 'individual storms and small clusters'),
             ((48, 96), 'Storm systems · 48–96 km', 'lines and clusters of many storms; they last hours')]
    leads = np.arange(1, 13) * 5
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), facecolor='white', sharey=True)
    for ax, ((lo, hi), title, subtitle) in zip(axes, bands):
        style(ax)
        idx = [i for i, w in enumerate(wl) if w is not None and lo < w <= hi]
        for key, color, label in (('advected', OPTICAL, 'optical flow (advected radar)'),
                                  ('earthformer', ML, 'machine learning (Earthformer)')):
            c = np.array(sp['correlation'][key])[:, idx].mean(1)
            ax.plot(leads, c, color=color, lw=2, label=label, solid_capstyle='round')
            ax.scatter([leads[-1]], [c[-1]], s=30, color=color, edgecolor='white', linewidth=1.5, zorder=3)
        ax.set_title(title, loc='left', color=INK, fontsize=11, fontweight='bold', pad=20)
        ax.text(0, 1.035, subtitle, transform=ax.transAxes, color=INK2, fontsize=9, va='bottom')
        ax.set_xticks([5, 15, 30, 45, 60])
        ax.set_xlabel('Minutes ahead', color=INK2, fontsize=9.5)
        ax.set_ylim(-0.02, 1.02)
    axes[0].set_ylabel('Correlation with what happened', color=INK2, fontsize=9.5)
    axes[0].legend(frameon=False, fontsize=9, labelcolor=INK2, loc='upper right')
    fig.tight_layout()
    fig.savefig(ASSETS / 'who_knows_what.png', dpi=150, facecolor='white')
    plt.close(fig)


def storm_scales(index=302):
    """One observed radar map built up from large to small features: what 'storm system' and 'cell' mean."""
    import cv2

    from flowcast.data import IN_FRAMES, read_test_samples
    from flowcast.viz import VIL_CMAP, VIL_NORM
    frame = read_test_samples([index])[0, IN_FRAMES - 1].astype(np.float32)

    def larger_than(km):        # Gaussian low-pass with half amplitude at a wavelength of `km`
        return cv2.GaussianBlur(frame, (0, 0), 0.1874 * km, borderType=cv2.BORDER_REFLECT)
    panels = [('Storm systems only', 'features larger than ~48 km', larger_than(48), 48),
              ('+ storm cells', 'features larger than ~12 km', larger_than(12), 12),
              ('+ small storm cells', 'features larger than ~6 km', larger_than(6), 6),
              ('The real radar map', 'every detail, 1 km pixels', frame, None)]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.55), facecolor='white')
    for ax, (title, subtitle, image, bar) in zip(axes, panels):
        ax.imshow(image, cmap=VIL_CMAP, norm=VIL_NORM, interpolation='nearest')
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(title, loc='left', color=INK, fontsize=11, fontweight='bold', pad=20)
        ax.text(0, 1.035, subtitle, transform=ax.transAxes, color=INK2, fontsize=9, va='bottom')
        h = image.shape[0]
        length = bar or 50
        ax.plot([12, 12 + length], [h - 16, h - 16], color='white', lw=3, solid_capstyle='butt')
        ax.text(12, h - 24, f'{length} km', color='white', fontsize=8.5, va='bottom')
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(ASSETS / 'storm_scales.png', dpi=150, facecolor='white')
    plt.close(fig)


def all_methods_grid():
    """Storm A with every method side by side, from misc/sharpen_figures.py (case 0 is test window 302).
    The title line, which names the test window, is cropped off for the README."""
    from PIL import Image
    source = ROOT / 'results' / 'compare' / 'figures' / 'case0.png'
    if not source.exists():
        print(f'Skipped all_methods_storm_a.png: run misc/sharpen_figures.py first ({source} is missing)')
        return
    image = Image.open(source)
    image.crop((0, 44, image.width, image.height)).save(ASSETS / 'all_methods_storm_a.png')


def hero_gif(index=302, name='hybrid_storm_a.gif'):
    import torch

    from flowcast import viz
    from flowcast.data import IN_FRAMES, read_test_samples
    from flowcast.optical_flow import optical_flow
    from flowcast.predict import forecast, load_model
    device = 'cuda' if torch.cuda.is_available() else 'cpu'     # one window: the CPU is fast enough
    if device == 'cuda':
        torch.cuda.set_per_process_memory_fraction(min(1.0, 5e9 / torch.cuda.mem_get_info()[1]))
    window = read_test_samples([index])
    inputs, truth = window[:, :IN_FRAMES], window[:, IN_FRAMES:]
    rows = {'Observed': truth[0].astype(np.float32), 'Optical flow': optical_flow(inputs)[0][0].astype(np.float32)}
    for label, source in (('Earthformer (ML)', 'earthformer-pretrained'),
                          ('Optical flow + ML', 'runs/audited_depth/hint/ef_hinttex_d_deep/last.pt')):
        model = load_model(source, device)
        rows[label] = forecast(model, inputs, batch=1)[0]['forecast'][0].float().cpu().numpy()
        del model
        torch.cuda.empty_cache()
    viz.comparison_gif(ASSETS / name, inputs[0], rows, scale=0.5, columns=4)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--gif', action='store_true')
    args = parser.parse_args()
    ASSETS.mkdir(parents=True, exist_ok=True)
    s = json.loads(SUMMARY.read_text(encoding='utf-8'))
    skill_vs_detail(s)
    who_knows_what(s)
    storm_scales()
    all_methods_grid()
    if args.gif:
        hero_gif()
    print('Wrote', ', '.join(p.name for p in sorted(ASSETS.glob('*')) if p.stem in
                             ('skill_vs_detail', 'who_knows_what', 'storm_scales', 'all_methods_storm_a', 'hybrid_storm_a')))


if __name__ == '__main__':
    main()

"""Figures for the README story: optical flow alone, machine learning alone, and the two merged.

    python readme_figures.py            # charts from results/compare (compare_report.py), CPU only
    python readme_figures.py --gif      # also the four-panel hero animation (GPU inference on one test window)

Writes report/assets/skill_vs_detail.png, who_knows_what.png, storm_scales.png and hybrid_storm_a.gif.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent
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


def points(s):
    m = {k: v['test'] for k, v in s['methods'].items() if 'test' in v}
    out = [('Persistence', GREY, 'o', m['persistence'])]
    if OF_V3.exists():      # the repository's current optical flow (version 3)
        v3 = json.loads(OF_V3.read_text(encoding='utf-8'))['Optical flow']
        out.append(('Optical flow v3', OPTICAL, 'o', {'csi_m': v3['overall']['csi_m'][0],
                                                       'small_power': v3['sharp']['small_scale_power']}))
    else:
        out.append(('Optical flow (original DIS)', OPTICAL, 'o', m['optical_flow']))
    out += [('FlowCastNet', ML, 'o', m['fc_original']), ('Earthformer', ML, 'o', m['ef_original']),
            ('FlowCastNet + focal Tversky', ML, 's', m['fc_nohint']),
            ('Earthformer + focal Tversky', ML, 's', m['ef_ftversky_deep']),
            ('FlowCastNet + flow hints', HYBRID, 'D', m['fc_hint']),
            ('Earthformer + HintTex', HYBRID, 'D', m['ef_hinttex_d_deep']),
            ('Earthformer + GAN refiner', HYBRID, 'D', m['ef_gan_nohint_deep'])]
    return out


def skill_vs_detail(s):
    pts = points(s)
    curve = sorted((f for f in s['frontier'] if not f['qmap']), key=lambda f: f['gain'])
    best = next(f for f in s['frontier'] if f['key'] == 'efq_tex0.25')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), facecolor='white', gridspec_kw={'width_ratios': [1, 1.15]})
    for ax, zoom in zip(axes, (False, True)):
        style(ax)
        ax.set_xscale('log')
        xs = [max(0.004, f['small_power'][-1]) for f in curve]
        ax.plot(xs, [f['csi_m'] for f in curve], color=HYBRID, lw=2, zorder=2, solid_capstyle='round')
        ax.scatter(xs, [f['csi_m'] for f in curve], s=22, color=HYBRID, edgecolor='white', linewidth=1.5, zorder=3)
        for label, color, marker, v in pts:
            x, y = max(0.004, v['small_power'][-1]), v['csi_m']
            if zoom and y < 0.41:
                continue
            ax.scatter([x], [y], s=70 if marker == 'D' else 60, color=color, marker=marker, edgecolor='white',
                       linewidth=1.5, zorder=4)
        ax.scatter([best['small_power'][-1]], [best['csi_m']], s=170, marker='*', color=HYBRID, edgecolor='white',
                   linewidth=1.2, zorder=5)
        ax.axvline(1.0, color='#c2c2c2', lw=1, zorder=1)
        ax.set_xlabel('Fine detail kept at 60 min (4–16 km power, % of real radar)', color=INK2, fontsize=9.5)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{100 * v:g}%'))
    full, zoom = axes
    full.set_ylabel('Accuracy: CSI-M on the test set', color=INK2, fontsize=9.5)
    full.set_title('Two separate worlds', loc='left', color=INK, fontsize=12, fontweight='bold')
    zoom.set_title('Merging them: the top of the chart', loc='left', color=INK, fontsize=12, fontweight='bold')
    full.set_xlim(0.004, 2.2)
    full.set_ylim(0.24, 0.47)
    zoom.set_xlim(0.004, 1.1)
    zoom.set_ylim(0.413, 0.4535)
    by = {label: v for label, _, _, v in pts}

    def note(ax, label, text, dx, dy, ha='left'):
        v = by[label]
        x, y = max(0.004, v['small_power'][-1]), v['csi_m']
        ax.annotate(text, (x, y), xytext=(dx, dy), textcoords='offset points', ha=ha, va='center', fontsize=9,
                    color=INK, arrowprops=dict(arrowstyle='-', color='#b0b5bc', lw=0.8, shrinkA=0, shrinkB=5))
    note(full, 'Persistence', 'Persistence', -10, 0, 'right')
    note(full, 'Optical flow v3' if 'Optical flow v3' in by else 'Optical flow (original DIS)',
         'Optical flow: sharp,\nbut wrong after ~30 min', -12, -22, 'right')
    note(full, 'FlowCastNet', 'FlowCastNet (ours)', -12, -12, 'right')
    full.annotate('Earthformer (ML): accurate,\nbut blurry (0.8% detail)',
                  (by['Earthformer']['small_power'][-1], by['Earthformer']['csi_m']), xytext=(0.0045, 0.408),
                  textcoords='data', ha='left', va='center', fontsize=9, color=INK,
                  arrowprops=dict(arrowstyle='-', color='#b0b5bc', lw=0.8, shrinkB=5))
    full.annotate('merged', (0.3, 0.443), xytext=(0.05, 0.315), textcoords='data', ha='center', fontsize=9.5,
                  color=INK, fontweight='bold',
                  arrowprops=dict(arrowstyle='->', color='#7c838c', lw=1, connectionstyle='arc3,rad=-0.25'))
    note(zoom, 'Earthformer', 'Earthformer', 0, -16, 'center')
    note(zoom, 'Earthformer + focal Tversky', 'Earthformer + focal Tversky', 8, -12)
    note(zoom, 'FlowCastNet + focal Tversky', 'FlowCastNet + focal Tversky', 10, -2)
    note(zoom, 'FlowCastNet + flow hints', '+ optical-flow hints', 10, 9)
    note(zoom, 'Earthformer + HintTex', 'Earthformer + HintTex', -8, 16, 'right')
    note(zoom, 'Earthformer + GAN refiner', 'Earthformer + GAN refiner', -10, -14, 'right')
    zoom.annotate(f"Best: {best['csi_m']:.4f} CSI-M\nEarthformer + 0.25 × optical-flow detail\n(+ quantile map), no training",
                  (best['small_power'][-1], best['csi_m']), xytext=(0.0047, 0.4305), textcoords='data', fontsize=9,
                  color=INK, va='center', fontweight='bold',
                  arrowprops=dict(arrowstyle='-', color='#b0b5bc', lw=0.8, shrinkB=7))
    for f in curve[1:]:
        zoom.annotate(f"×{f['gain']:g}", (max(0.004, f['small_power'][-1]), f['csi_m']), xytext=(0, -13),
                      textcoords='offset points', ha='center', fontsize=8, color=INK2)
    handles = [plt.Line2D([], [], color=c, marker=mk, ls='', ms=8, mec='white', label=l) for c, mk, l in (
        (GREY, 'o', 'reference'), (OPTICAL, 'o', 'optical flow'), (ML, 'o', 'machine learning'),
        (ML, 's', 'ML + sharpening loss'), (HYBRID, 'D', 'optical flow + ML'))]
    handles.append(plt.Line2D([], [], color=HYBRID, lw=2, marker='o', ms=4, label='Earthformer + gain × optical-flow detail'))
    fig.legend(handles=handles, loc='lower center', ncol=6, frameon=False, fontsize=9, labelcolor=INK2,
               bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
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


def hero_gif(index=302):
    import torch

    from flowcast import viz
    from flowcast.data import IN_FRAMES, read_test_samples
    from flowcast.optical_flow import optical_flow
    from flowcast.predict import forecast, load_model
    torch.cuda.set_per_process_memory_fraction(min(1.0, 5e9 / torch.cuda.mem_get_info()[1]))
    window = read_test_samples([index])
    inputs, truth = window[:, :IN_FRAMES], window[:, IN_FRAMES:]
    rows = {'Observed': truth[0].astype(np.float32), 'Optical flow': optical_flow(inputs)[0][0].astype(np.float32)}
    for label, source in (('Earthformer (ML)', 'earthformer-pretrained'),
                          ('Optical flow + ML', 'runs/audited_depth/hint/ef_hinttex_d_deep/last.pt')):
        model = load_model(source, 'cuda')
        rows[label] = forecast(model, inputs, batch=1)[0]['forecast'][0].float().cpu().numpy()
        del model
        torch.cuda.empty_cache()
    viz.comparison_gif(ASSETS / 'hybrid_storm_a.gif', inputs[0], rows, scale=0.5, columns=4)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--gif', action='store_true')
    args = parser.parse_args()
    ASSETS.mkdir(parents=True, exist_ok=True)
    s = json.loads(SUMMARY.read_text(encoding='utf-8'))
    skill_vs_detail(s)
    who_knows_what(s)
    storm_scales()
    if args.gif:
        hero_gif()
    print('Wrote', ', '.join(p.name for p in sorted(ASSETS.glob('*')) if p.stem in
                             ('skill_vs_detail', 'who_knows_what', 'storm_scales', 'hybrid_storm_a')))


if __name__ == '__main__':
    main()

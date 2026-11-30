"""Summarise the re-scored study checkpoints (results/compare) and the texture frontier (results/frontier).

Writes results/compare/summary.md (tables, paired event-bootstrap intervals) and results/compare/summary.json (the data
behind report/overview.html, see build_overview.py). CSI-M is pooled over windows, leads and thresholds as in
flowcast/metrics.py; every interval resamples whole SEVIR events.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent      # this script lives in misc/
sys.path.insert(0, str(ROOT))                       # so the flowcast package imports from the repo root

import json


from flowcast import stats

COMPARE = ROOT / 'results' / 'compare'
FRONTIER = ROOT / 'results' / 'frontier' / 'test'

# key: (label, track, group). Keys are evaluate.py per-sample keys; display names in metrics.json match them.
METHODS = {
    'persistence': ('Persistence', 0, 'baseline'),
    'optical_flow': ('Optical flow (original DIS)', 0, 'baseline'),
    'fc_original': ('FlowCastNet', 1, 'model'),
    'ef_original': ('Earthformer (pretrained)', 1, 'model'),
    'ef_mse_deep': ('EF fine-tune: MSE', 2, 'batch 1'),
    'ef_ftversky_deep': ('EF fine-tune: MSE + focal Tversky', 2, 'batch 1'),
    'ef_ftversky_gan_deep': ('EF fine-tune: MSE + focal Tversky + GAN', 2, 'batch 1'),
    'ef_mse_accum8': ('EF fine-tune: MSE (8 per step)', 2, 'batch 8'),
    'ef_ftversky_accum8': ('EF fine-tune: MSE + focal Tversky (8 per step)', 2, 'batch 8'),
    'ef_qmap': ('Earthformer + quantile map', 2, 'no training'),
    'fc_qmap': ('FlowCastNet + quantile map', 2, 'no training'),
    'fc_nohint': ('FlowCastNet fine-tune, seed 42', 3, 'no hints'),
    'fc_nohint_s43': ('FlowCastNet fine-tune, seed 43', 3, 'no hints'),
    'fc_nohint_s44': ('FlowCastNet fine-tune, seed 44', 3, 'no hints'),
    'fc_hint': ('FlowCastNet + hints, seed 42', 3, 'hints'),
    'fc_hint_s43': ('FlowCastNet + hints, seed 43', 3, 'hints'),
    'fc_hint_s44': ('FlowCastNet + hints, seed 44', 3, 'hints'),
    'blend_oft_deep': ('EF large scales + advected detail', 3, 'no training'),
    'ef_hinttex_d_deep': ('EF + HintTex', 3, 'refiner'),
    'ef_gan_nohint_deep': ('EF + GAN refiner', 3, 'refiner'),
    'ef_gan_hint_deep': ('EF + GAN refiner + hints', 3, 'refiner'),
    'ef_gan_nohint_2019': ('EF + GAN refiner (2019 cache only)', 3, 'refiner'),
}
DISPLAY = {'persistence': 'Persistence', 'optical_flow': 'Optical flow'}
SEEDS = [('fc_nohint', 'fc_hint'), ('fc_nohint_s43', 'fc_hint_s43'), ('fc_nohint_s44', 'fc_hint_s44')]
PAIRS = [   # (track, a, b, question)
    (1, 'fc_original', 'ef_original', 'Earthformer over FlowCastNet'),
    (2, 'ef_original', 'ef_mse_deep', 'Batch-1 MSE fine-tune vs untouched Earthformer'),
    (2, 'ef_mse_deep', 'ef_ftversky_deep', 'Focal Tversky over the batch-1 MSE control'),
    (2, 'ef_ftversky_deep', 'ef_ftversky_gan_deep', 'GAN over focal Tversky (batch 1)'),
    (2, 'ef_original', 'ef_mse_accum8', '8-window MSE fine-tune vs untouched Earthformer'),
    (2, 'ef_mse_accum8', 'ef_ftversky_accum8', 'Focal Tversky over the 8-window MSE control'),
    (2, 'ef_original', 'ef_qmap', 'Quantile map (no training) vs untouched Earthformer'),
    (2, 'ef_qmap', 'ef_ftversky_deep', 'Focal Tversky fine-tune vs quantile-mapped Earthformer'),
    (2, 'fc_original', 'fc_nohint', 'FlowCastNet: focal Tversky fine-tune (seed 42) vs original'),
    (2, 'fc_original', 'fc_qmap', 'FlowCastNet: quantile map (no training) vs original'),
    (2, 'fc_qmap', 'fc_nohint', 'FlowCastNet: focal Tversky fine-tune vs quantile map'),
    (3, 'ef_gan_nohint_deep', 'ef_gan_hint_deep', 'Hints as GAN refiner inputs'),
    (3, 'ef_original', 'ef_hinttex_d_deep', 'HintTex vs untouched Earthformer'),
    (3, 'ef_original', 'ef_gan_nohint_deep', 'GAN refiner vs untouched Earthformer'),
    (3, 'ef_gan_nohint_deep', 'ef_gan_nohint_2019', 'GAN refiner trained on out-of-sample cache only'),
    (3, 'ef_original', 'blend_oft_deep', 'Scale blend vs untouched Earthformer'),
]


def profile(result):
    o, s, t = result['overall'], result['sharp'], result['thresholds']
    i, j = s['fss_thresholds'].index(133), s['fss_windows_km'].index(17)
    return {
        'csi_m': o['csi_m'][0], 'csi_m_lead': result['per_lead']['csi_m'][0],
        'csi': dict(zip(map(str, t), o['csi'][0])), 'bias': dict(zip(map(str, t), o['bias'][0])),
        'csi_m_pool4': o['csi_m'][1], 'csi_m_pool16': o['csi_m'][2], 'mse': o['mse'] * 1e3,
        'fss133_17': s['fss'][i][j], 'small_power': s['small_scale_power'],
        'psd_ratio_60': s['psd_ratio'][-1], 'psd_ratio_30': s['psd_ratio'][5],
    }


def load(directory):
    path = directory / 'metrics.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}


def main():
    out = {'methods': {}, 'pairs': [], 'contamination': [], 'frontier': [], 'frontier_selection': [], 'wavelength_km': None}
    windows = {split: stats.windows(split) for split in ('val', 'test')}
    unseen = ~windows['val'].earthformer_trained.values
    metrics = {split: load(COMPARE / split) for split in ('val', 'test')}
    counts = {split: {} for split in metrics}
    for key, (label, track, group) in METHODS.items():
        entry = {'label': label, 'track': track, 'group': group}
        for split, results in metrics.items():
            result = results.get(DISPLAY.get(key, key))
            if result is None:
                continue
            entry[split] = profile(result)
            out['wavelength_km'] = result['sharp']['wavelength_km']
            try:
                counts[split][key] = stats.load_counts(COMPARE / split, key)
            except (FileNotFoundError, KeyError):
                continue
            if split == 'val':
                c = counts[split][key]
                entry['val_ef_trained_csi_m'] = float(stats.csi_m(c, ~unseen))
                entry['val_ef_unseen_csi_m'] = float(stats.csi_m(c, unseen))
        if 'val' in entry or 'test' in entry:
            out['methods'][key] = entry

    for split in ('test', 'val'):
        events = windows[split].event.values
        for track, a, b, question in PAIRS:
            if a in counts[split] and b in counts[split]:
                d, lo, hi = stats.paired_difference(counts[split][a], counts[split][b], events)
                out['pairs'].append({'split': split, 'track': track, 'a': a, 'b': b, 'question': question,
                                     'diff': d, 'low': lo, 'high': hi})
        seeds = [(counts[split][a], counts[split][b]) for a, b in SEEDS if a in counts[split] and b in counts[split]]
        for a, b in SEEDS:
            if a in counts[split] and b in counts[split]:
                d, lo, hi = stats.paired_difference(counts[split][a], counts[split][b], events)
                out['pairs'].append({'split': split, 'track': 3, 'a': a, 'b': b, 'diff': d, 'low': lo, 'high': hi,
                                     'question': f'Hints as FlowCastNet inputs ({b.rsplit("_", 1)[-1] if "_s" in b else "s42"})'})
        if len(seeds) > 1:
            d, lo, hi = stats.mean_paired_difference(seeds, events)
            out['pairs'].append({'split': split, 'track': 3, 'a': 'fc_nohint*', 'b': 'fc_hint*', 'diff': d, 'low': lo,
                                 'high': hi, 'question': f'Hints as FlowCastNet inputs (mean of {len(seeds)} seeds)'})

    # Earthformer trained on 131 of the 155 local validation events: compare its lead on seen and unseen events.
    if {'fc_original', 'ef_original'} <= counts['val'].keys():
        ev = windows['val'].event.values
        for name, mask in (('validation, events in Earthformer training', ~unseen),
                           ('validation, events after Earthformer training', unseen)):
            d, lo, hi = stats.paired_difference(counts['val']['fc_original'], counts['val']['ef_original'], ev, mask)
            out['contamination'].append({'subset': name, 'events': int(len(set(ev[mask]))), 'diff': d, 'low': lo, 'high': hi})
    if {'fc_original', 'ef_original'} <= counts['test'].keys():
        ev = windows['test'].event.values
        d, lo, hi = stats.paired_difference(counts['test']['fc_original'], counts['test']['ef_original'], ev)
        out['contamination'].append({'subset': 'official test set (Jun-Nov 2019)', 'events': int(len(set(ev))),
                                     'diff': d, 'low': lo, 'high': hi})

    frontier = load(FRONTIER)
    if frontier:
        ev = windows['test'].event.values
        reference = stats.load_counts(FRONTIER, 'ef_tex0')
        for key, result in frontier.items():
            p = profile(result)
            d, lo, hi = stats.paired_difference(reference, stats.load_counts(FRONTIER, key), ev)
            out['frontier'].append({'key': key, 'gain': result['gain'], 'qmap': key.startswith('efq'), **p,
                                    'diff_vs_ef': d, 'low': lo, 'high': hi})
        spectra = FRONTIER / 'spectra.json'
        if spectra.exists():
            out['spectra'] = json.loads(spectra.read_text(encoding='utf-8'))
        # Choose the texture gain on validation, then report that gain's test score (no selection on the test set).
        val_frontier = load(FRONTIER.parent / 'val')
        if val_frontier:
            for prefix, base in (('ef', 'Earthformer'), ('efq', 'quantile-mapped Earthformer')):
                for subset, mask in (('all validation events', None), ('2019 validation events', unseen)):
                    keys = [k for k in val_frontier if k.startswith(prefix + '_tex')]
                    scores = {k: float(stats.csi_m(stats.load_counts(FRONTIER.parent / 'val', k), mask)) for k in keys}
                    chosen = max(scores, key=scores.get)
                    row = next(f for f in out['frontier'] if f['key'] == chosen)
                    out['frontier_selection'].append({'base': base, 'subset': subset, 'key': chosen, 'gain': row['gain'],
                                                      'val_csi_m': scores[chosen], 'test_csi_m': row['csi_m'],
                                                      'diff': row['diff_vs_ef'], 'low': row['low'], 'high': row['high']})
                    if subset == 'all validation events':
                        out['pairs'].append({'split': 'test', 'track': 3, 'a': 'ef_tex0', 'b': chosen,
                                             'diff': row['diff_vs_ef'], 'low': row['low'], 'high': row['high'],
                                             'question': f'{base} + advected detail, gain {row["gain"]:g} chosen on '
                                                         f'validation, vs untouched Earthformer'})
        for key in ('ef_hinttex_d_deep', 'ef_gan_nohint_deep'):
            if key in counts['test']:
                best = min(out['frontier'], key=lambda f: abs(f['small_power'][-1]
                                                             - out['methods'][key]['test']['small_power'][-1]))
                d, lo, hi = stats.paired_difference(stats.load_counts(FRONTIER, best['key']), counts['test'][key], ev)
                out['pairs'].append({'split': 'test', 'track': 3, 'a': best['key'], 'b': key, 'diff': d, 'low': lo,
                                     'high': hi, 'question': f'{METHODS[key][0]} vs the nearest-power training-free texture '
                                                             f'({best["small_power"][-1]:.0%} power, gain {best["gain"]:g}'
                                                             f'{", quantile-mapped" if best["qmap"] else ""})'})

    COMPARE.mkdir(parents=True, exist_ok=True)
    (COMPARE / 'summary.json').write_text(json.dumps(out, indent=1, allow_nan=False), encoding='utf-8')
    (COMPARE / 'summary.md').write_text(markdown(out), encoding='utf-8')
    sys.stdout.reconfigure(encoding='utf-8')
    print(markdown(out))


def markdown(out):
    lines = ['# Re-scored study checkpoints', '',
             'CSI-M pools hits, misses and false alarms over windows, leads and the six SEVIR thresholds. Brackets are '
             '95% intervals from resampling whole events. Fine-scale power is the ratio of forecast to observed '
             '4-16 km power at 60 minutes. "Val, EF-unseen" is the 24 validation events from 2019, after '
             "Earthformer's training period; the other 131 validation events were in Earthformer's training data.", '',
             '| Forecast | Test CSI-M | Val CSI-M | Val, EF-unseen | Test +60 min | Test CSI-219 | Test BIAS-219 | '
             'Test FSS-133 17 km | Test fine-scale power |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for key, m in out['methods'].items():
        t, v = m.get('test'), m.get('val')

        def f(x, fmt='.4f'):
            return '—' if x is None else format(x, fmt)
        lines.append(f"| {m['label']} | {f(t and t['csi_m'])} | {f(v and v['csi_m'])} | {f(m.get('val_ef_unseen_csi_m'))} | "
                     f"{f(t and t['csi_m_lead'][-1])} | {f(t and t['csi']['219'])} | {f(t and t['bias']['219'], '.2f')} | "
                     f"{f(t and t['fss133_17'])} | {f(t and t['small_power'][-1], '.1%')} |")
    for split in ('test', 'val'):
        rows = [p for p in out['pairs'] if p['split'] == split]
        if rows:
            lines += ['', f'## Paired CSI-M differences ({"official test set" if split == "test" else "local validation"})', '']
            lines += [f"- {p['question']}: {p['diff']:+.4f} [{p['low']:+.4f}, {p['high']:+.4f}]" for p in rows]
    if out['contamination']:
        lines += ['', '## Earthformer minus FlowCastNet, by evaluation set', '']
        lines += [f"- {c['subset']} ({c['events']} events): {c['diff']:+.4f} [{c['low']:+.4f}, {c['high']:+.4f}]"
                  for c in out['contamination']]
    if out['frontier']:
        lines += ['', '## Training-free texture injection (test)', '',
                  '| Base | Gain | CSI-M | vs Earthformer | +60 min | FSS-133 17 km | Fine-scale power |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        lines += [f"| {'quantile-mapped EF' if r['qmap'] else 'Earthformer'} | {r['gain']:g} | {r['csi_m']:.4f} | "
                  f"{r['diff_vs_ef']:+.4f} [{r['low']:+.4f}, {r['high']:+.4f}] | {r['csi_m_lead'][-1]:.4f} | "
                  f"{r['fss133_17']:.4f} | {r['small_power'][-1]:.1%} |" for r in out['frontier']]
    if out['frontier_selection']:
        lines += ['', '## Texture gain chosen on validation, scored on test', '']
        lines += [f"- {r['base']}, chosen on {r['subset']}: gain {r['gain']:g} (validation CSI-M {r['val_csi_m']:.4f}); "
                  f"test CSI-M {r['test_csi_m']:.4f}, {r['diff']:+.4f} [{r['low']:+.4f}, {r['high']:+.4f}] vs Earthformer"
                  for r in out['frontier_selection']]
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    main()

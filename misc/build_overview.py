"""Build report/overview.html: one page for all three study tracks, from results/compare/summary.json
(compare_report.py) and the case figures in results/compare/figures (sharpen_figures.py).

    python misc/compare_report.py && python misc/build_overview.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent      # this script lives in misc/
sys.path.insert(0, str(ROOT))                       # so the flowcast package imports from the repo root

import base64
import html
import json

SUMMARY = ROOT / 'results' / 'compare' / 'summary.json'
FIGURES = ROOT / 'results' / 'compare' / 'figures'
TEMPLATE = ROOT / 'report' / 'overview_template.html'
OUT = ROOT / 'report' / 'overview.html'


def pair(s, a, b, split='test'):
    return next((p for p in s['pairs'] if p['split'] == split and p['a'] == a and p['b'] == b), None)


def fmt(p):
    return f"{p['diff']:+.3f} [{p['low']:+.3f}, {p['high']:+.3f}]" if p else 'not run'


def d3(p, plus=True):
    """A difference for display: 3 decimals, or 4 when it would otherwise round to zero; a real minus sign."""
    v = p['diff']
    text = f"{v:+.4f}" if abs(v) < 0.005 else f"{v:+.3f}"
    if not plus:
        text = text.lstrip('+-')
    return text.replace('-', '−')


def heat_caption(s):
    sp = s.get('spectra')
    if not sp:
        return 'Run frontier.py to compute the spectral correlations.'
    wl = sp['wavelength_km']

    def band(name, lead, lo, hi):
        idx = [i for i, w in enumerate(wl) if w is not None and lo < w <= hi]
        return sum(sp['correlation'][name][lead][i] for i in idx) / len(idx)
    adv5, ef5 = band('advected', 0, 6, 12), band('earthformer', 0, 6, 12)
    adv30 = band('advected', 5, 12, 24)
    return (f"Correlation with the observed field by wavelength band and lead, over all test windows. Advected radar beats "
            f"Earthformer only at short leads and small scales ({adv5:.2f} against {ef5:.2f} for 6–12 km at 5 minutes); by "
            f"30 minutes it keeps {adv30:.2f} at 12–24 km. Texture added beyond that point adds realism, not skill, so a gain "
            f"that falls with lead time is the obvious next test.")


def signed(v):
    return f"{v:+.3f}".replace('-', '−')


def ci(p):
    fmt = '+.4f' if max(abs(p['low']), abs(p['high'])) < 0.005 else '+.3f'
    return f"{p['low']:{fmt}}, {p['high']:{fmt}}".replace('-', '−')


def narrative(s):
    """Page text. Numbers come from the summary; wording is written for the results as they stand."""
    m = s['methods']
    t = lambda k: m.get(k, {}).get('test')     # noqa: E731
    ef, fc = t('ef_original'), t('fc_original')
    gap = pair(s, 'fc_original', 'ef_original')
    seen, unseen = (next(c for c in s['contamination'] if c['subset'].startswith(prefix))
                    for prefix in ('validation, events in', 'validation, events after'))
    val_gap = pair(s, 'fc_original', 'ef_original', 'val')
    damage, tversky = pair(s, 'ef_original', 'ef_mse_deep'), pair(s, 'ef_mse_deep', 'ef_ftversky_deep')
    gan, gan_val = pair(s, 'ef_ftversky_deep', 'ef_ftversky_gan_deep'), pair(s, 'ef_ftversky_deep', 'ef_ftversky_gan_deep', 'val')
    fc_tv, ef_q, fc_q = pair(s, 'fc_original', 'fc_nohint'), pair(s, 'ef_original', 'ef_qmap'), pair(s, 'fc_original', 'fc_qmap')
    hints = next(p for p in s['pairs'] if p['split'] == 'test' and p['a'] == 'fc_nohint*')
    gan_hints, hinttex, refiner = (pair(s, 'ef_gan_nohint_deep', 'ef_gan_hint_deep'), pair(s, 'ef_original', 'ef_hinttex_d_deep'),
                                   pair(s, 'ef_original', 'ef_gan_nohint_deep'))
    ht, gr = t('ef_hinttex_d_deep'), t('ef_gan_nohint_deep')
    frontier = {f['key']: f for f in s.get('frontier', [])}
    tex1, qtex1 = frontier.get('ef_tex1'), frontier.get('efq_tex1')
    vs_tex = next((p for p in s['pairs'] if p['b'] == 'ef_hinttex_d_deep' and p['a'].startswith('ef')
                   and p['a'] in frontier), None)
    lead_gap = [e - f for e, f in zip(ef['csi_m_lead'], fc['csi_m_lead'])]

    qmap_sentence = ''
    if ef_q:
        qmap_sentence = (f" A quantile map, which only relabels Earthformer's intensities and needs no training, changes CSI-M by "
                         f"{d3(ef_q)} [{ci(ef_q)}], and the focal Tversky fine-tune scores "
                         f"{d3(pair(s, 'ef_qmap', 'ef_ftversky_deep'), False)} below it.")
    fc_q_sentence = ''
    if fc_q:
        share = fc_q['diff'] / fc_tv['diff'] if fc_tv['diff'] else 0
        fc_q_sentence = (f" A quantile map of the original FlowCastNet gives {d3(fc_q)}, so about {share:.0%} of that gain "
                         f"is recalibration of intensities and the rest is the fine-tune.")
    frontier_sentence = ''
    if tex1 and vs_tex:
        frontier_sentence = (f" Adding the same advected detail to Earthformer with a constant gain and no training reaches "
                             f"{tex1['small_power'][-1]:.0%} fine-scale power at CSI-M {tex1['csi_m']:.4f} (gain 1). HintTex, with "
                             f"slightly more fine-scale power, is {d3(vs_tex)} [{ci(vs_tex)}] above that, so its learned gain map "
                             f"earns something.")
    chosen = next((r for r in s.get('frontier_selection', []) if r['base'] == 'Earthformer'
                   and r['subset'] == 'all validation events'), None)
    chosen_q = next((r for r in s.get('frontier_selection', []) if r['base'] != 'Earthformer'
                     and r['subset'] == 'all validation events'), None)
    if chosen:
        clean = next((r for r in s['frontier_selection'] if r['base'] == 'Earthformer' and r['subset'] != chosen['subset']), None)
        frontier_sentence += (f" With the gain chosen on validation ({chosen['gain']:g}), the training-free texture changes test "
                              f"CSI-M by {d3(chosen)} [{ci(chosen)}] while adding fine detail.")
        if clean:
            frontier_sentence += (f" Choosing on only the 24 validation events from 2019 picks {clean['gain']:g}, which gives "
                                  f"{d3(clean)} [{ci(clean)}]. Small gains add detail without costing skill.")
    text = {
        'lede': (f"Three ideas for turning 65 minutes of radar into a sharp, skilful 60-minute forecast, rescored on the "
                 f"official SEVIR test set with intervals that resample whole radar events. Earthformer leads FlowCastNet by "
                 f"{d3(gap, False)} CSI-M. Most of what focal Tversky adds is intensity recalibration, which a free quantile "
                 f"map reproduces. Optical-flow texture costs about {abs(hinttex['diff']):.2f} CSI-M when HintTex or the GAN "
                 f"adds it in full, but a small constant dose of it is both sharper and slightly more skilful than Earthformer."),
        'frontier_intro': ("Each point is one forecast on the 1,872 test windows. Up is more skill; right is more fine-scale "
                           "detail at 60 minutes. Deterministic models sit far to the left because they average away detail they "
                           "cannot place. The grey line adds advected radar detail to Earthformer with a constant gain from 0 to 1, "
                           "without any training; a trained sharpener has to sit above it to earn its cost."),
        'frontier_caption': (f"Persistence ({t('persistence')['csi_m']:.3f} CSI-M, {t('persistence')['small_power'][-1]:.0%} "
                             f"fine-scale power) and the original DIS optical flow ({t('optical_flow')['csi_m']:.3f}, "
                             f"{t('optical_flow')['small_power'][-1]:.0%}) sit far below this range. Fine-scale power counts any "
                             f"variance between 4 and 16 km, including artefacts, so a point far right is not automatically "
                             f"realistic. Hover a point for its numbers; the full table is below."),
        't1_verdict': (f"Earthformer is the stronger forecaster: {d3(gap)} CSI-M [{ci(gap)}] over "
                       f"the 624 test events, from {signed(lead_gap[0])} at 5 minutes (FlowCastNet is slightly better there) to "
                       f"{signed(lead_gap[-1])} at 60. "
                       f"The validation split overstated the gap ({d3(val_gap)}) because Earthformer was trained on 131 of its 155 "
                       f"events. Earthformer also had external pretraining compute, so this compares the two trained systems, "
                       f"not the architectures alone."),
        'contamination_caption': (f"Earthformer's training split ends on 1 January 2019; the local events were drawn from before "
                                  f"June 2019. On the {unseen['events']} later validation events the gap is {d3(unseen)}, close "
                                  f"to the test set's {d3(gap)}. On the {seen['events']} events it trained on, it is "
                                  f"{d3(seen)}."),
        't2_verdict': (f"No loss made Earthformer better than it already was. The batch-1 MSE fine-tune damaged it ({d3(damage)} "
                       f"CSI-M, bias at the 219 threshold from {ef['bias']['219']:.2f} to {t('ef_mse_deep')['bias']['219']:.2f}); "
                       f"focal Tversky recovered {d3(tversky)} of that, and the GAN term changed nothing measurable on the test set "
                       f"({d3(gan)}), although validation had suggested {d3(gan_val)}.{qmap_sentence} On FlowCastNet the same "
                       f"focal Tversky fine-tune is the largest gain in the study, {d3(fc_tv)}.{fc_q_sentence}"),
        'bias_caption': ("Frequency bias is forecast area over observed area above each threshold; 1 is unbiased. MSE training "
                         "shrinks intense cores, so bias falls towards 0 at high thresholds. Focal Tversky and the quantile map "
                         "both push it back towards 1."),
        't3_verdict': (f"As extra input channels, the hints add a small, consistent {d3(hints)} CSI-M to FlowCastNet "
                       f"[{ci(hints)}, mean of three seeds] and cost the GAN refiner {d3(gan_hints)}. "
                       f"Used to carry real radar texture into the output (HintTex), they raise 60-minute fine-scale power from "
                       f"{ef['small_power'][-1]:.1%} to {ht['small_power'][-1]:.0%} and FSS-133 at 17 km from {ef['fss133_17']:.3f} "
                       f"to {ht['fss133_17']:.3f}, for {d3(hinttex)} CSI-M. The GAN refiner trades the same way ({d3(refiner)}) but "
                       f"wins at 60 minutes ({gr['csi_m_lead'][-1]:.3f} against {ef['csi_m_lead'][-1]:.3f}).{frontier_sentence}"),
        'heat_caption': heat_caption(s),
        'psd_caption': ("Forecast power over observed power. Earthformer loses power below about 40 km; the texture branch "
                        "high-passes at about 16 km, so HintTex and the constant-gain texture leave a gap between 16 and 40 km. "
                        "The GAN refiner fills that gap but drops off below 8 km. Power also counts artefacts such as advection "
                        "streaks, so read it with the skill scores."),
        'cases_intro': ("Rows are 15, 30 and 60 minutes ahead, then a 128 km zoom on the strongest observed storm at 60 minutes "
                        "(dashed box). All columns start from the same 65 minutes of radar. The last column adds the advected "
                        "detail at gain 1, the same amount of texture as HintTex; the streaks in it and in HintTex come from "
                        "carrying the last frame along a smoothed motion field."),
        'table_caption': ("Test: official SEVIR nowcast test set, 1,872 windows from 624 events (June to November 2019). Val: 465 "
                          "windows from 155 local events. Val, EF-unseen: the 24 validation events from 2019, outside "
                          "Earthformer's training data. Fine power: forecast over observed 4–16 km power at 60 minutes."),
        'footer': ("Built by misc/build_overview.py from results/compare/summary.json (misc/compare_report.py). Checkpoint SHA-256 "
                   "fingerprints are in results/compare/*/metrics.json. Intervals: 4,000 bootstrap draws over radar events."),
    }
    findings = [
        {'label': 'Earthformer lead', 'value': f"{d3(val_gap)} → {d3(gap)}",
         'text': (f"Over FlowCastNet, on validation and on the test set. On validation events Earthformer never trained on "
                  f"it is {d3(unseen)}.")},
        {'label': 'MSE control', 'value': d3(damage), 'tone': 'neg',
         'text': (f"Test CSI-M lost by the batch-1 Earthformer MSE fine-tune. Focal Tversky's {d3(tversky)} is measured "
                  f"from it; the GAN term then adds {d3(gan)} on the test set (validation: {d3(gan_val)}).")},
        {'label': 'Focal Tversky, FlowCastNet', 'value': d3(fc_tv), 'tone': 'pos',
         'text': (f"Largest gain in the study. Bias at 219 rose from {fc['bias']['219']:.2f} to "
                  f"{t('fc_nohint')['bias']['219']:.2f}." + (f" A quantile map alone, no training: {d3(fc_q)}." if fc_q else ''))},
        {'label': 'Hints as inputs', 'value': d3(hints), 'tone': 'pos',
         'text': f"FlowCastNet, mean of three seeds, 95% interval {hints['low']:+.4f} to {hints['high']:+.4f}."},
        {'label': 'Texture via HintTex', 'value': d3(hinttex), 'tone': 'neg',
         'text': (f"CSI-M against Earthformer, for fine-scale power {ef['small_power'][-1]:.1%} → {ht['small_power'][-1]:.0%} "
                  f"and FSS-133 {ef['fss133_17']:.3f} → {ht['fss133_17']:.3f}.")},
        *([{'label': 'Texture without training', 'value': d3(chosen), 'tone': 'pos',
             'text': (f"Earthformer plus {chosen['gain']:g} × advected detail, gain chosen on validation, against Earthformer "
                      f"on the test set (interval {ci(chosen)}). Sharper and slightly more skilful, with no training.")}]
          if chosen else []),
    ]
    data = {
        'findings': findings,
        'frontier_labels': {'fc_original': [9, 4], 'ef_original': [0, 19, 'middle', 'Earthformer'],
                            'ef_hinttex_d_deep': [6, -10, 'start', 'EF + HintTex'],
                            'ef_gan_nohint_deep': [-12, 22, 'end', 'EF + GAN refiner'],
                            'ef_ftversky_gan_deep': [9, 4, 'start', 'focal Tversky + GAN'],
                            'ef_mse_deep': [9, 4, 'start', 'MSE fine-tune'], 'ef_ftversky_deep': [0, 19, 'middle', 'focal Tversky'],
                            'fc_hint': [9, 4, 'start', 'FlowCastNet fine-tunes, with and without hints'],
                            'fc_qmap': [9, 4, 'start', 'FlowCastNet + quantile map']},
        'forest2': [['ef_original', 'ef_mse_deep'], ['ef_mse_deep', 'ef_ftversky_deep'], ['ef_ftversky_deep', 'ef_ftversky_gan_deep'],
                    ['ef_original', 'ef_mse_accum8'], ['ef_mse_accum8', 'ef_ftversky_accum8'], ['ef_original', 'ef_qmap'],
                    ['ef_qmap', 'ef_ftversky_deep'], ['fc_original', 'fc_nohint'], ['fc_original', 'fc_qmap'],
                    ['fc_qmap', 'fc_nohint']],
        'forest3': [['fc_nohint*', 'fc_hint*'], ['ef_gan_nohint_deep', 'ef_gan_hint_deep'], ['ef_original', 'ef_hinttex_d_deep'],
                    ['ef_original', 'ef_gan_nohint_deep'], ['ef_original', 'blend_oft_deep'], ['ef_gan_nohint_deep', 'ef_gan_nohint_2019']]
                   + [[p['a'], p['b']] for p in s['pairs'] if p['split'] == 'test' and p['a'] in frontier],
        'bias_series': [['ef_original', 'c-t1x', 'Earthformer'], ['ef_mse_deep', 'c-t2s', 'MSE fine-tune (batch 1)'],
                        ['ef_ftversky_deep', 'c-t2x', 'Focal Tversky fine-tune'], ['ef_qmap', 'c-t2', 'Quantile map']],
        'psd_series': [['ef_original', 'c-t1x', 'Earthformer'], ['ef_hinttex_d_deep', 'c-t3x', 'EF + HintTex'],
                       ['ef_gan_nohint_deep', 'c-t3s', 'EF + GAN refiner'], ['frontier:ef_tex1', 'c-ink', 'EF + texture, gain 1']],
        'next': [
            ['Hints that carry new information',
             'Every hint channel is computed from the 13 VIL frames the network already sees, which is why a network that '
             'learns motion gains only +0.002 from them. The SEVIR test file also holds GOES infrared (10.7 and 6.9 µm) and '
             'GLM lightning for every window. Cooling cloud tops and lightning jumps come before storms intensify, which '
             'advection cannot predict. Feeding those as hints asks whether hints help when they add information, the '
             'question the CorridorKey idea is really about. It needs the same channels downloaded for the training events.'],
            ['Predictability-scaled texture',
             'The correlation map shows, for each scale and lead, how much the advected radar still says about the future. '
             'Splitting forecasts into a scale cascade and setting each band\'s texture gain from that correlation, with the '
             'remaining power filled by decorrelated texture as STEPS does with noise (Bowler, Pierce and Seed 2006), gives an '
             'interpretable, almost training-free version of HintTex with a deep-learning model as the large-scale component.'],
            ['Score sharpening against a training-free frontier',
             'Report every sharpening method against the constant-gain texture curve on the skill and detail chart, not only '
             'against the blurry model. A trained sharpener is worth its cost only above that curve. The same comparison '
             'exposes artefacts that raise spectral power without skill.'],
            ['Calibrated controls for every loss',
             'Quantile mapping is a free control for any loss whose main effect is on intensity bias (focal Tversky, Jaccard, '
             'Dice). Pairing each loss with a recalibrated baseline separates spatial skill from bias correction, which the '
             'loss-function literature for nowcasting rarely does.'],
            ['A clean selection split for pretrained baselines',
             'Select models on events after the pretrained model\'s training data, such as the 2019 January to May events '
             '(Earthformer\'s own validation period), and keep the official test set for final numbers only. Any local '
             'benchmark against a pretrained SEVIR model has this leak unless the dates are checked.'],
        ],
    }
    return text, data


def cases():
    info = FIGURES / 'cases.json'
    if not info.exists():
        return []
    meta = json.loads(info.read_text(encoding='utf-8'))
    out = []
    for n, case in enumerate(meta['cases']):
        png = FIGURES / f'case{n}.png'
        if png.exists():
            src = 'data:image/png;base64,' + base64.b64encode(png.read_bytes()).decode('ascii')
            out.append({'label': f"Window {case['index']}", 'src': src,
                        'alt': f"Forecast panels for test window {case['index']} ({case['kind']}, {case['time_utc']} UTC): "
                               + ', '.join(meta['methods'])})
    return out


def main():
    summary = json.loads(SUMMARY.read_text(encoding='utf-8'))
    text, data = narrative(summary)
    page = TEMPLATE.read_text(encoding='utf-8')
    for key, value in text.items():
        page = page.replace('{{' + key + '}}', html.escape(value, quote=False))
    payload = {**summary, 'text': data, 'cases': cases()}
    page = page.replace('/*DATA*/null', json.dumps(payload, separators=(',', ':')).replace('</', '<\\/'))
    if '{{' in page:
        raise ValueError('Unfilled placeholder in the overview template')
    OUT.write_text(page, encoding='utf-8')
    print(f'Wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1e6:.1f} MB)')


if __name__ == '__main__':
    main()

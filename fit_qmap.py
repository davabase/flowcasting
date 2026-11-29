"""Fit a per-lead quantile map for a frozen forecaster from its cached training forecasts (cache_base.py).

Uses only the cache periods the base model never trained on (2019JanMay for the pretrained Earthformer), so the
map corrects the model's out-of-sample intensity distribution. Evaluate the result as 'qmap:<out>|<base source>':

    python fit_qmap.py --cache data/cache/ef --base earthformer-pretrained --out results/calibration/ef_qmap.npz
    python evaluate.py --split test --methods= --models "ef_qmap=qmap:results/calibration/ef_qmap.npz|earthformer-pretrained"

For a model trained only on the local training events (FlowCastNet), --from-val fits on its forecasts for the held-out
validation windows instead (GPU):

    python fit_qmap.py --from-val --base runs/flowcast/best.pt --out results/calibration/fc_qmap.npz
"""
import argparse
import json
from pathlib import Path

import numpy as np

from flowcast.cache import cache_index
from flowcast.calibration import fit_quantile_map
from flowcast.data import IN_FRAMES, OUT_FRAMES, WINDOW, _EventArray, iter_val_blocks
from flowcast.predict import source_record


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cache', default='data/cache/ef')
    parser.add_argument('--base', default='earthformer-pretrained')
    parser.add_argument('--periods', default='2019JanMay', help='Cache periods to fit on (comma-separated)')
    parser.add_argument('--windows', type=int, default=1500, help='Random cached windows to use (0 = all)')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', default='results/calibration/ef_qmap.npz')
    parser.add_argument('--from-val', action='store_true',
                        help='Fit on the base model forecasts for the validation windows (for models that never saw them)')
    args = parser.parse_args()
    fc_hist = np.zeros((OUT_FRAMES, 256), np.int64)
    obs_hist = np.zeros((OUT_FRAMES, 256), np.int64)

    if args.from_val:
        if args.base == 'earthformer-pretrained':
            raise SystemExit('The pretrained Earthformer trained on most validation events; fit it on the 2019 cache')
        import torch
        from flowcast.predict import forecast, load_model
        model = load_model(args.base, 'cuda')
        count = 0
        for _, block in iter_val_blocks():
            pred = torch.cat([o['forecast'] for o in forecast(model, block[:, :IN_FRAMES], batch=4)])
            pred = pred.round().to(torch.uint8).cpu().numpy()
            for lead in range(OUT_FRAMES):
                fc_hist[lead] += np.bincount(pred[:, lead].ravel(), minlength=256)
                obs_hist[lead] += np.bincount(block[:, IN_FRAMES + lead].ravel(), minlength=256)
            count += len(block)
        save(args, fc_hist, obs_hist, {'split': 'val', 'windows': count})
        return

    index, done = cache_index(args.cache, args.base)
    periods = args.periods.split(',')
    rows = np.flatnonzero(done & index.period.isin(periods).values)
    if not len(rows):
        raise SystemExit(f'No completed cache rows in {periods}')
    if args.windows and args.windows < len(rows):
        rows = np.sort(np.random.default_rng(args.seed).choice(rows, args.windows, replace=False))
    base = np.load(Path(args.cache) / 'base.npy', mmap_mode='r')
    reader = _EventArray()
    for n, row in enumerate(rows):
        target = reader.read(index.slot[row], index.start[row], WINDOW)[IN_FRAMES:]
        forecast = np.asarray(base[row])
        for lead in range(OUT_FRAMES):
            fc_hist[lead] += np.bincount(forecast[lead].ravel(), minlength=256)
            obs_hist[lead] += np.bincount(target[lead].ravel(), minlength=256)
        if (n + 1) % 250 == 0:
            print(f'{n + 1}/{len(rows)} windows', flush=True)
    save(args, fc_hist, obs_hist, {'cache': args.cache, 'periods': periods, 'windows': int(len(rows)), 'seed': args.seed})


def save(args, fc_hist, obs_hist, record):
    x, y = fit_quantile_map(fc_hist, obs_hist)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, x=x, y=y, forecast_hist=fc_hist, observed_hist=obs_hist)
    out.with_suffix('.json').write_text(json.dumps({'base': source_record(args.base), **record}, indent=1),
                                        encoding='utf-8')
    for lead in (2, 5, 11):
        probe = np.interp([16, 74, 133, 181, 219], x[lead], y[lead])
        print(f'+{5 * (lead + 1)} min: forecast 16/74/133/181/219 -> {np.round(probe, 1).tolist()}')


if __name__ == '__main__':
    main()

"""Cache a frozen forecaster's predictions on a fixed list of SEVIR training windows.

Writes uint8 forecasts, an index, the base source and a completion mask. The cache
uses local training events from January-May 2019 and June-December 2018.

    python cache_base.py --base earthformer-pretrained --out data/cache/ef
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from flowcast.cache import cache_index
from flowcast.data import IN_FRAMES, OUT_FRAMES, _EventArray, load_manifest
from flowcast.predict import forecast, load_model, source_record


def windows():
    events = load_manifest('train')
    times = pd.to_datetime(events.time_utc)
    rows = []
    for start, end, starts, period in [
        ('2019-01-01', '2019-06-01', (0, 6, 12, 18, 24), '2019JanMay'),
        ('2018-06-01', '2019-01-01', (0, 12, 24), '2018JunDec'),
    ]:
        for event in events[(times >= start) & (times < end)].itertuples():
            rows.extend((event.slot, s, period, event.id) for s in starts)
    return pd.DataFrame(rows, columns=['slot', 'start', 'period', 'id'])


def save_done(path, done):
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as f:
        np.save(f, done)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--base', default='earthformer-pretrained')
    parser.add_argument('--out', default='data/cache/ef')
    parser.add_argument('--batch', type=int, default=2)
    parser.add_argument('--vram-gb', type=float, default=4.0)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error('--batch must be positive')

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path, done_path = out / 'base.npy', out / 'done.npy'
    index_path, metadata = out / 'index.csv', out / 'metadata.json'
    if path.exists():
        index, done = cache_index(out, args.base, allow_empty=True)
        if done.all():
            print(f'Already cached {len(index)} windows.', flush=True)
            return
        if not metadata.exists():
            raise SystemExit(f'{out}: cannot resume a partial cache with unknown base weights. Use a new --out')
        store = np.lib.format.open_memmap(path, mode='r+')
    else:
        if done_path.exists():
            raise SystemExit(f'{out}: completion mask exists without forecasts. Use a new --out')
        index = windows()
        if index.empty:
            raise SystemExit('No eligible downloaded training windows for the forecast cache')
        index.to_csv(index_path, index=False)
        metadata.write_text(json.dumps(source_record(args.base), indent=2), encoding='utf-8')
        store = np.lib.format.open_memmap(path, mode='w+', dtype=np.uint8, shape=(len(index), OUT_FRAMES, 384, 384))
        done = np.zeros(len(index), dtype=bool)

    torch.cuda.set_per_process_memory_fraction(min(1.0, args.vram_gb * 1e9 / torch.cuda.mem_get_info()[1]))
    model = load_model(args.base, 'cuda')
    reader = _EventArray()
    todo = np.flatnonzero(~done)
    print(f'{len(index)} windows, {len(todo)} to do', flush=True)
    tic = time.time()
    for k in range(0, len(todo), args.batch):
        rows = todo[k:k + args.batch]
        x = np.stack([reader.read(index.slot[i], index.start[i], IN_FRAMES) for i in rows])
        pred = torch.cat([o['forecast'] for o in forecast(model, x, batch=args.batch)])
        if not torch.isfinite(pred).all():
            raise ValueError(f'Non-finite base forecast for cache rows {rows.tolist()}')
        store[rows] = pred.round().to(torch.uint8).cpu().numpy()
        done[rows] = True
        if (k // args.batch) % 200 == 0 or k + args.batch >= len(todo):
            store.flush()
            save_done(done_path, done)
            print(f'{done.sum()}/{len(index)} ({(k + len(rows)) / (time.time() - tic):.1f} windows/s)', flush=True)
    print('Done.', flush=True)


if __name__ == '__main__':
    main()

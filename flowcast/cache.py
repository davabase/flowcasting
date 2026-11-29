"""Read cached frozen forecasts and their matching SEVIR training windows."""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import IN_FRAMES, OUT_FRAMES, WINDOW, _EventArray, load_manifest
from .hints import MOTION_CONFIG
from .optical_flow import backward_motion
from .predict import source_record


def cache_index(cache, source, allow_empty=False):
    """Read and validate the mapping from forecast rows to currently available training events."""
    cache = Path(cache)
    index = pd.read_csv(cache / 'index.csv')
    done_path = cache / 'done.npy'
    done = np.load(done_path) if done_path.exists() else np.zeros(len(index), dtype=bool)
    base = np.load(cache / 'base.npy', mmap_mode='r')
    expected = (len(index), OUT_FRAMES, 384, 384)
    if base.shape != expected or base.dtype != np.uint8 or done.shape != (len(index),) or done.dtype != np.bool_:
        raise ValueError(f'{cache}: inconsistent forecast array, index or completion mask')
    if index.duplicated(['slot', 'start']).any() or not index.start.between(0, 49 - WINDOW).all():
        raise ValueError(f'{cache}: duplicate or invalid SEVIR window')
    events = load_manifest('train').set_index('slot')
    if not index.slot.isin(events.index).all():
        raise ValueError(f'{cache}: index includes unavailable or non-training events')
    if 'id' in index and not np.array_equal(events.loc[index.slot, 'id'].values, index.id.values):
        raise ValueError(f'{cache}: event IDs differ from the current training manifest')
    metadata = cache / 'metadata.json'
    if metadata.exists():
        recorded = json.loads(metadata.read_text(encoding='utf-8'))
        if recorded != source_record(source):
            raise ValueError(f'{cache}: cached forecasts do not match {source}')
    else:
        warnings.warn(f'{cache}: legacy cache has no source metadata; assuming {source}', stacklevel=2)
    if not allow_empty and not done.any():
        raise ValueError(f'{cache}: no completed cached forecasts. Run cache_base.py first')
    if not allow_empty and not done.all():
        warnings.warn(f'{cache}: training will use only completed cache rows', stacklevel=2)
    return index, done


class CachedWindows(_EventArray, torch.utils.data.Dataset):
    """Paired VIL windows and quantized base forecasts, with optional observed DIS motion."""

    def __init__(self, cache, source, samples, augment=True, seed=0, offset=0, motion=True, periods=None):
        """periods: optional cache_base.py period labels to train on. The 2018JunDec rows fall inside the
        pretrained Earthformer's own training period, so its cached forecasts there are in-sample."""
        self.cache = Path(cache)
        index, done = cache_index(self.cache, source)
        if periods:
            if 'period' not in index or not set(periods) <= set(index.period):
                raise ValueError(f'{cache}: unknown cache periods {sorted(periods)}')
            done = done & index.period.isin(periods).values
            if not done.any():
                raise ValueError(f'{cache}: no completed rows in periods {sorted(periods)}')
        self.rows = np.flatnonzero(done)
        self.slot, self.start = index.slot.values, index.start.values
        self.samples, self.augment, self.seed, self.offset = samples, augment, seed, offset
        self.motion = motion
        self._base = None

    def __len__(self):
        return self.samples

    def __getitem__(self, i):
        if self._base is None:
            self._base = np.load(self.cache / 'base.npy', mmap_mode='r')
            if self.motion:
                import cv2
                cv2.setNumThreads(1)
        rng = np.random.default_rng((self.seed, self.offset + i))
        row = self.rows[rng.integers(len(self.rows))]
        x = self.read(self.slot[row], self.start[row], WINDOW)
        b = np.array(self._base[row])
        if self.augment:
            k = int(rng.integers(4))
            x, b = np.rot90(x, k, axes=(1, 2)), np.rot90(b, k, axes=(1, 2))
            if rng.random() < 0.5:
                x, b = x[:, :, ::-1], b[:, :, ::-1]
        x, b = np.ascontiguousarray(x), np.ascontiguousarray(b)
        if self.motion:
            m = backward_motion(x[:IN_FRAMES], config=MOTION_CONFIG).transpose(2, 0, 1).copy()
            return torch.from_numpy(x), torch.from_numpy(b), torch.from_numpy(m)
        return torch.from_numpy(x), torch.from_numpy(b), torch.empty(0)

    def __getstate__(self):
        state = super().__getstate__()
        state['_base'] = None
        return state

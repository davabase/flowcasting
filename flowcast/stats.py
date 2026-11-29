"""Pooled CSI-M from per-window contingency counts (evaluate.py per_sample_<key>.npz), on any subset of windows,
with paired event-block bootstrap intervals.

Windows from the same SEVIR event are strongly correlated (three windows per event on both the official test set
and the local validation split), so the bootstrap resamples whole events.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TEST_META = ROOT / 'data' / 'sevir' / 'nowcast_testing_000_META.csv'
EARTHFORMER_TRAIN_END = '2019-01-01'     # Earthformer's SEVIR split: train < 2019-01-01 <= val < 2019-06-01 <= test


def windows(split):
    """One row per scored window, in evaluation order: event id, time and whether Earthformer trained on it."""
    if split == 'test':
        meta = pd.read_csv(TEST_META)
        frame = pd.DataFrame({'event': meta.id.values, 'time': pd.to_datetime(meta.time_utc.values)})
    elif split == 'val':
        from .data import ValWindows, load_manifest
        events = load_manifest('val').set_index('slot')
        slots = [slot for slot, _ in ValWindows().items]
        frame = pd.DataFrame({'event': events.loc[slots, 'id'].values,
                              'time': pd.to_datetime(events.loc[slots, 'time_utc'].values)})
    else:
        raise ValueError(f'Unknown split {split!r}')
    frame['earthformer_trained'] = frame.time < pd.Timestamp(EARTHFORMER_TRAIN_END)
    return frame


def load_counts(directory, key):
    """(hits, misses, false_alarms), each int64 (windows, thresholds, leads)."""
    with np.load(Path(directory) / f'per_sample_{key}.npz') as data:
        if 'hits' not in data:
            raise KeyError(f'{directory}/per_sample_{key}.npz predates per-window counts; rerun evaluate.py')
        return tuple(data[k].astype(np.int64) for k in ('hits', 'misses', 'false_alarms'))


def csi_m(counts, mask=None, per_lead=False):
    """Pooled CSI averaged over thresholds, from counts summed over the selected windows."""
    h, m, f = (c if mask is None else c[mask] for c in counts)
    h, m, f = h.sum(0), m.sum(0), f.sum(0)                     # (thresholds, leads)
    if not per_lead:
        h, m, f = h.sum(-1), m.sum(-1), f.sum(-1)
    return (h / np.maximum(h + m + f, 1)).mean(0)


def _event_totals(counts, events):
    codes, inverse = np.unique(events, return_inverse=True)
    stacked = np.stack(counts, 1).reshape(len(events), -1)     # (windows, 3 * thresholds * leads)
    totals = np.zeros((len(codes), stacked.shape[1]))
    np.add.at(totals, inverse, stacked)
    return totals


def _csi_m_rows(totals, shape):
    h, m, f = totals.reshape(len(totals), *shape).sum(-1).transpose(1, 0, 2)    # each (draws, thresholds)
    return (h / np.maximum(h + m + f, 1)).mean(-1)


def paired_difference(counts_a, counts_b, events, mask=None, draws=4000, seed=0):
    """CSI-M(b) - CSI-M(a) with a 95% event-bootstrap interval. Returns (difference, low, high)."""
    if mask is not None:
        counts_a = tuple(c[mask] for c in counts_a)
        counts_b = tuple(c[mask] for c in counts_b)
        events = np.asarray(events)[mask]
    shape = (3, *counts_a[0].shape[1:])
    ta, tb = _event_totals(counts_a, events), _event_totals(counts_b, events)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(ta), np.full(len(ta), 1 / len(ta)), size=draws).astype(float)
    diff = _csi_m_rows(weights @ tb, shape) - _csi_m_rows(weights @ ta, shape)
    point = csi_m(counts_b) - csi_m(counts_a)
    low, high = np.quantile(diff, [0.025, 0.975])
    return float(point), float(low), float(high)


def mean_paired_difference(pairs, events, mask=None, draws=4000, seed=0):
    """Average of several paired differences (e.g. one per training seed), resampling the same events for all."""
    shape = (3, *pairs[0][0][0].shape[1:])
    if mask is not None:
        pairs = [(tuple(c[mask] for c in a), tuple(c[mask] for c in b)) for a, b in pairs]
        events = np.asarray(events)[mask]
    totals = [(_event_totals(a, events), _event_totals(b, events)) for a, b in pairs]
    rng = np.random.default_rng(seed)
    n = len(totals[0][0])
    weights = rng.multinomial(n, np.full(n, 1 / n), size=draws).astype(float)
    diff = np.mean([_csi_m_rows(weights @ tb, shape) - _csi_m_rows(weights @ ta, shape) for ta, tb in totals], 0)
    point = float(np.mean([csi_m(b) - csi_m(a) for a, b in pairs]))
    low, high = np.quantile(diff, [0.025, 0.975])
    return point, float(low), float(high)

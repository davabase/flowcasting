import json

import numpy as np
import pandas as pd
import pytest
import torch

import flowcast.cache as cache
from flowcast import stats
from flowcast.calibration import QuantileMapped, fit_quantile_map, interp
from flowcast.metrics import Scores


def _counts(pred, target):
    out = []
    for t in (16, 74, 133, 160, 181, 219):
        a, b = pred >= t, target >= t
        out.append(np.stack([(a & b).sum((2, 3)), (~a & b).sum((2, 3)), (a & ~b).sum((2, 3))]))
    return tuple(np.stack([o[i] for o in out], 1).astype(np.int64) for i in range(3))     # (N, K, T) each


def test_pooled_csi_m_from_window_counts_matches_scores_and_subsets():
    rng = np.random.default_rng(0)
    target = rng.integers(0, 256, (6, 3, 16, 16)).astype(np.float32)
    pred = np.clip(target + rng.normal(0, 40, target.shape), 0, 255).astype(np.float32)
    counts = _counts(pred, target)
    scores = Scores(3, pools=(1,), device='cpu')
    scores.update(torch.as_tensor(pred), torch.as_tensor(target))
    assert stats.csi_m(counts) == pytest.approx(scores.result()['overall']['csi_m'][0])
    mask = np.array([True, False, True, False, True, False])
    subset = Scores(3, pools=(1,), device='cpu')
    subset.update(torch.as_tensor(pred[mask]), torch.as_tensor(target[mask]))
    assert stats.csi_m(counts, mask) == pytest.approx(subset.result()['overall']['csi_m'][0])


def test_event_bootstrap_of_identical_forecasts_is_exactly_zero():
    rng = np.random.default_rng(1)
    counts = tuple(rng.integers(0, 50, (9, 6, 12)) for _ in range(3))
    events = np.repeat(['a', 'b', 'c'], 3)
    assert stats.paired_difference(counts, counts, events, draws=200) == (0.0, 0.0, 0.0)
    better = (counts[0] + 5, counts[1], counts[2])
    d, low, high = stats.paired_difference(counts, better, events, draws=200)
    assert 0 < low <= d <= high


def test_quantile_map_matches_the_observed_distribution():
    rng = np.random.default_rng(2)
    forecast = np.clip(rng.normal(60, 20, 200_000), 0, 255)
    observed = np.clip(rng.gamma(2.0, 40.0, 200_000), 0, 255)
    hist = lambda v: np.bincount(np.round(v).astype(int), minlength=256)[None]     # noqa: E731
    x, y = fit_quantile_map(hist(forecast), hist(observed))
    mapped = interp(torch.as_tensor(forecast, dtype=torch.float32)[None], torch.as_tensor(x), torch.as_tensor(y))[0].numpy()
    for q in (0.5, 0.9, 0.99):
        assert np.quantile(mapped, q) == pytest.approx(np.quantile(observed, q), abs=2.0)
    assert np.all(np.diff(y[0]) >= 0)


def test_quantile_mapped_model_uses_one_map_per_lead():
    class Constant(torch.nn.Module):
        def forward(self, x):
            return {'forecast': torch.full((x.shape[0], 2, 4, 4), 0.5)}
    knots = np.linspace(0, 255, 5, dtype=np.float32)
    x = np.stack([knots, knots])
    y = np.stack([knots, np.minimum(255, 2 * knots)])          # lead 0 identity, lead 1 doubles
    out = QuantileMapped(Constant(), x, y)(torch.zeros(1, 13, 4, 4))['forecast'] * 255
    assert out[0, 0].unique().item() == pytest.approx(127.5)
    assert out[0, 1].unique().item() == pytest.approx(255.0)


def test_cached_windows_can_exclude_in_sample_periods(tmp_path, monkeypatch):
    path = tmp_path / 'base.pt'
    path.write_bytes(b'weights')
    (tmp_path / 'metadata.json').write_text(json.dumps(cache.source_record(str(path))), encoding='utf-8')
    index = pd.DataFrame({'id': ['S0', 'S1', 'S2'], 'slot': [3, 4, 5], 'start': [0, 0, 0],
                          'period': ['2018JunDec', '2019JanMay', '2019JanMay']})
    index.to_csv(tmp_path / 'index.csv', index=False)
    np.save(tmp_path / 'done.npy', np.array([True, True, False]))
    np.save(tmp_path / 'base.npy', np.zeros((3, 12, 384, 384), dtype=np.uint8))
    monkeypatch.setattr(cache, 'load_manifest', lambda split: index)
    dataset = cache.CachedWindows(tmp_path, str(path), 1, augment=False, motion=False, periods=['2019JanMay'])
    assert dataset.rows.tolist() == [1]
    with pytest.raises(ValueError, match='unknown cache periods'):
        cache.CachedWindows(tmp_path, str(path), 1, motion=False, periods=['2020'])

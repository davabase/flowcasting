import json

import numpy as np
import pandas as pd
import pytest
import torch

import flowcast.cache as cache
from flowcast.hintnets import FlowMatchUNet, HintedFlowCast
from flowcast.hints import advect
from flowcast.losses import LossMixer, PatchDiscriminator, focal_tversky, soft_masks
from flowcast.model import FlowCastNet
from flowcast.predict import prepare_base
from flowcast.sharpness import Sharpness


def test_dry_forecast_has_no_soft_echo_area():
    dry = torch.zeros(1, 2, 32, 32)
    assert torch.count_nonzero(soft_masks(dry)) == 0
    assert focal_tversky(dry, dry).item() < 1e-4
    wet = dry.clone()
    wet[..., 10:20, 10:20] = 0.9
    assert focal_tversky(wet, dry) > focal_tversky(dry, dry)
    sharpness = Sharpness(2, device='cpu', size=32)
    sharpness.update(dry, dry)
    result = sharpness.result()
    assert result['small_scale_power'] == [0, 0]
    assert np.count_nonzero(result['fss']) == 0
    json.dumps(result, allow_nan=False)


def test_generator_gradient_keeps_discriminator_state_fixed():
    mixer = LossMixer('mse:1,ftversky:1,gan:0.25', device='cpu', gan_ramp=1)
    # The compact discriminator still exercises spectral norm and the generator/discriminator toggle.
    mixer.disc = PatchDiscriminator(out_frames=2, width=8)
    mixer.d_opt = torch.optim.Adam(mixer.disc.parameters())
    before = {name: tensor.clone() for name, tensor in mixer.disc.state_dict().items()}
    pred = torch.randn(1, 2, 24, 24)
    target = torch.rand_like(pred)
    inputs = torch.rand(1, 4, 24, 24)
    grad, logs = mixer.output_grad(inputs, pred, target, step=1)
    assert torch.isfinite(grad).all()
    assert 'gan' in logs
    assert all(torch.equal(t, before[k]) for k, t in mixer.disc.state_dict().items())
    assert mixer.disc_step(inputs, pred, target)['d_loss'] >= 0
    assert any(not torch.equal(t, before[k]) for k, t in mixer.disc.state_dict().items())


def test_advection_translates_echo_and_fades_partial_coverage():
    img = torch.zeros(1, 1, 16, 16)
    img[0, 0, 6, 4] = 1
    motion = torch.zeros(1, 2, 16, 16)
    motion[:, 0] = -1
    fields, valid = advect(img, motion, steps=3)
    torch.testing.assert_close(fields[0, :, 6, [5, 6, 7]], torch.eye(3), atol=1e-6, rtol=0)
    assert valid[0, 2, 0, :3].sum().item() < 1e-6
    motion[:, 0] = -0.5
    fields, valid = advect(torch.ones_like(img), motion, steps=1)
    torch.testing.assert_close(fields, valid)
    assert valid[0, 0, 0, 0].item() == pytest.approx(0.5)


def test_optional_flow_matching_inputs_preserve_shared_initial_weights():
    torch.manual_seed(42)
    raw = FlowMatchUNet(cond_channels=16, widths=(8, 8), emb=16, blocks=1)
    torch.manual_seed(42)
    hinted = FlowMatchUNet(cond_channels=45, widths=(8, 8), emb=16, blocks=1)
    for name, tensor in raw.state_dict().items():
        candidate = hinted.state_dict()[name]
        if name == 'stem.weight':
            torch.testing.assert_close(candidate[:, :tensor.shape[1]], tensor)
            assert torch.count_nonzero(candidate[:, tensor.shape[1]:]) == 0
        else:
            torch.testing.assert_close(candidate, tensor)


def test_hinted_flowcast_starts_as_the_loaded_plain_model(monkeypatch):
    options = {'widths': (8, 16), 'depths': (1, 1)}
    raw = FlowCastNet(**options)
    with torch.no_grad():
        raw.residual_head.weight.normal_(std=0.01)
    hinted = HintedFlowCast(**options)
    hinted.load_flowcast(raw.state_dict())
    monkeypatch.setattr('flowcast.hintnets._hint_stack',
                        lambda x, steps: torch.rand(x.shape[0], 29, *x.shape[-2:]))
    inputs = torch.rand(1, 13, 32, 32)
    with torch.no_grad():
        torch.testing.assert_close(raw(inputs)['forecast'], hinted(inputs)['forecast'])


def test_cached_refiner_input_and_index_agree(tmp_path, monkeypatch):
    path = tmp_path / 'test.pt'
    path.write_bytes(b'base weights')
    source = str(path)
    (tmp_path / 'metadata.json').write_text(json.dumps(cache.source_record(source)), encoding='utf-8')
    index = pd.DataFrame({'id': ['S0', 'S1'], 'slot': [3, 4], 'start': [0, 10]})
    index.to_csv(tmp_path / 'index.csv', index=False)
    np.save(tmp_path / 'done.npy', [False, True])
    frames = np.zeros((2, 12, 384, 384), dtype=np.uint8)
    frames[1] = 39
    np.save(tmp_path / 'base.npy', frames)
    monkeypatch.setattr(cache, 'load_manifest', lambda split: index)
    monkeypatch.setattr(cache._EventArray, 'read', lambda self, slot, start, count: np.zeros((count, 384, 384), np.uint8))
    with pytest.warns(UserWarning, match='completed cache rows'):
        dataset = cache.CachedWindows(tmp_path, source, 1, augment=False, motion=False)
    _, cached, motion = dataset[0]
    torch.testing.assert_close(cached.float() / 255, prepare_base(torch.full_like(cached, 0.154, dtype=torch.float32), 'uint8'))
    assert motion.numel() == 0
    path.write_bytes(b'changed weights')
    with pytest.raises(ValueError, match='cached forecasts do not match'):
        cache.cache_index(tmp_path, source)

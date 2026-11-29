"""Inference helpers: load a trained model, forecast, and roll out autoregressively.

`path` is a FlowCast checkpoint (FlowCastNet or a fine-tuned Earthformer) or the literal
'earthformer-pretrained' for the official SEVIR Earthformer weights.
"""
import hashlib
import inspect
import math
from pathlib import Path

import numpy as np
import torch

from .model import FlowCastNet


def model_kwargs(config):
    """Constructor arguments from a checkpoint config (which may also record e.g. the training loss)."""
    params = inspect.signature(FlowCastNet.__init__).parameters
    return {k: v for k, v in config.items() if k in params}


def source_record(source):
    """Record the source specification and a fingerprint of the corresponding weights."""
    if source == 'earthformer-pretrained':
        from .earthformer import PRETRAINED
        path = PRETRAINED
    elif source == 'optical-flow':
        return {'source': source}
    elif source.startswith('blend:'):
        return {'source': source, 'components': [source_record(part) for part in source[6:].split('|', 1)]}
    elif source.startswith('qmap:'):
        table, base = source[5:].split('|', 1)
        return {'source': source, 'components': [_file_record(table), source_record(base)]}
    elif source.startswith('tex:'):
        return {'source': source, 'components': [source_record(source[4:].split('|', 1)[1])]}
    else:
        path = Path(checkpoint_options(source)[0])
    return {'source': source, 'sha256': _file_record(path)['sha256']}


def _file_record(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as weights:
        for block in iter(lambda: weights.read(1024 * 1024), b''):
            digest.update(block)
    return {'source': str(path), 'sha256': digest.hexdigest()}


def checkpoint_options(source):
    path, _, query = str(source).partition('?')
    options = dict(kv.split('=', 1) for kv in query.split(';')) if query else {}
    seed = 0
    if path.count('@') == 1 and path.rsplit('@', 1)[1].isdigit():
        path, seed = path.rsplit('@', 1)
    return path, options, int(seed)


class ScaleBlend(torch.nn.Module):
    """Large scales (> ~16 km) from one model, small-scale detail from another: lowpass(a) + (b - lowpass(b)).

    Classic nowcasting scale decomposition, used here to pair Earthformer's large-scale skill with the
    fine-scale texture of a sharpened FlowCastNet. No training involved."""

    def __init__(self, large, small):
        super().__init__()
        self.large, self.small = large, small
        self.config = {'arch': 'earthformer' if getattr(large, 'config', {}).get('arch') == 'earthformer' else 'blend'}

    def forward(self, x):
        from .losses import _lowpass
        a = self.large(x)['forecast'].float()
        out = self.small(x)
        b = out['forecast'].float()
        if 'valid' in out:
            # The advected field already contains the coverage weight from zero padding.
            b = b + (1 - out['valid']) * a
        return {'forecast': _lowpass(a) + b - _lowpass(b)}


class TextureInjected(torch.nn.Module):
    """base + gain x high-passed advected last observation (frontier.py): HintTex with a constant gain, no training."""

    def __init__(self, base, gain, feather=10.0):
        super().__init__()
        self.base, self.gain, self.feather = base, gain, feather
        self.config = {'arch': getattr(base, 'config', {}).get('arch', 'texture')}

    def forward(self, x):
        from . import hints as H
        base = self.base(x)['forecast'].float()
        with torch.autocast(x.device.type, enabled=False):
            detail = H.texture_detail(H.compute(x.float()), self.feather)
        return {'forecast': base + self.gain * detail}


class OpticalFlowModel(torch.nn.Module):
    """Original DIS extrapolation with zero inflow (the legacy settings of optical_flow_valid, CPU) behind the model
    interface, for use in a ScaleBlend. The blends in the sharpening and hint studies were scored with it."""

    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()), requires_grad=False)   # gives the module a device
        self.config = {'arch': 'optical_flow'}

    def forward(self, x):
        from .optical_flow import optical_flow_valid
        frames = (x.float().clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
        fc, valid = optical_flow_valid(frames)
        return {'forecast': torch.as_tensor(fc, device=x.device).float() / 255,
                'valid': torch.as_tensor(valid, device=x.device)}


def load_model(path, device='cuda', use_ema=True):
    if str(path) == 'optical-flow':
        return OpticalFlowModel().to(device)
    if str(path).startswith('blend:'):          # 'blend:<large-scale source>|<small-scale source>'
        large, small = str(path)[6:].split('|')
        return ScaleBlend(load_model(large, device, use_ema), load_model(small, device, use_ema)).eval()
    if str(path).startswith('tex:'):            # 'tex:<gain>|<base source>'
        gain, base = str(path)[4:].split('|', 1)
        return TextureInjected(load_model(base, device, use_ema), float(gain)).eval()
    if str(path).startswith('qmap:'):           # 'qmap:<fit_qmap.py table>|<base source>'
        from .calibration import QuantileMapped
        table, base = str(path)[5:].split('|', 1)
        with np.load(table) as knots:
            return QuantileMapped(load_model(base, device, use_ema), knots['x'], knots['y']).to(device).eval()
    if str(path) == 'earthformer-pretrained':
        from .earthformer import load_pretrained
        return load_pretrained(device)[0]
    path, options, seed = checkpoint_options(path)
    ckpt = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    cfg = ckpt['config']
    arch = cfg.get('arch')
    allowed = {'hinttex': {'feather'}, 'hintdiff': {'temp', 'ens'}}.get(arch, set())
    if options.keys() - allowed:
        raise ValueError(f'Unsupported model options for {path}: {sorted(options.keys() - allowed)}')
    if arch == 'refiner':      # generative texture refiner on a frozen base forecaster
        from .refiner import RefinedModel, TextureGenerator
        gen = TextureGenerator(cond=ckpt['config'].get('cond', 4)).to(device)
        gen.load_state_dict(ckpt['ema' if use_ema else 'gen'])
        base_format = cfg.get('base_format', 'uint8' if cfg.get('cache') else 'raw')
        return RefinedModel(load_model(cfg['base'], device, use_ema), gen.eval(), seed=seed,
                            use_hints=cfg.get('hints', False), base_format=base_format).eval()
    if arch in ('hinttex', 'hintdiff'):     # hint-driven refiner on a frozen base
        from .hintnets import FlowMatchUNet, HintRefined, HintTex
        net = (HintTex if arch == 'hinttex' else FlowMatchUNet)(**cfg['net'])
        net.load_state_dict(ckpt['ema' if use_ema else 'model'])
        if 'feather' in options:          # hinttex: fade texture detail near the inflow edge
            net.feather = float(options['feather'])
            if not math.isfinite(net.feather) or net.feather < 0:
                raise ValueError('feather must be a finite nonnegative radius')
        return HintRefined(load_model(cfg['base'], device, use_ema), net.to(device).eval(), cfg['arch'],
                           use_hints=cfg.get('use_hints', True), steps=cfg.get('sample_steps', 16),
                           scale=cfg.get('scale', 0.1), seed=seed, temp=float(options.get('temp', 1.0)),
                           ens=int(options.get('ens', 1)), base_format=cfg.get('base_format', 'uint8')).eval()
    if arch == 'earthformer':
        from .earthformer import EarthformerNowcaster
        model = EarthformerNowcaster()
    elif arch == 'flowcast_hint':
        from .hintnets import HintedFlowCast
        model = HintedFlowCast(hint_channels=ckpt['config']['hint_channels'], **model_kwargs(ckpt['config']))
    else:
        model = FlowCastNet(**model_kwargs(ckpt['config']))
    model.load_state_dict(ckpt['ema' if use_ema else 'model'])
    return model.to(device).to(memory_format=torch.channels_last).eval()


def prepare_base(pred, base_format):
    """Match the base distribution used by the refiner during training."""
    pred = pred.float()
    if base_format == 'uint8':
        return (pred * 255).clamp(0, 255).round() / 255
    if base_format == 'raw':
        return pred
    raise ValueError(f'Unknown base format {base_format!r}')


@torch.no_grad()
def forecast(model, inputs, batch=4, return_parts=False):
    """inputs: uint8 array/tensor (B, 13, H, W). Yields float tensors on the 0-255 scale per mini-batch.

    Returns a list of dicts with 'forecast' (b, 12, H, W) and, if requested, 'flow' and 'residual'.
    """
    device = next(model.parameters()).device
    outputs = []
    for i in range(0, len(inputs), batch):
        x = torch.as_tensor(np.asarray(inputs[i:i + batch])).to(device).float().div_(255)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            out = model(x.contiguous(memory_format=torch.channels_last))
        pred = out['forecast'].float()
        if not torch.isfinite(pred).all():
            raise ValueError('Model returned a non-finite forecast')
        item = {'forecast': (pred * 255).clamp_(0, 255)}
        if return_parts:
            item['flow'] = out['flow']
            item['residual'] = out['residual'] * 255
            item['advected'] = out['advected'] * 255
        outputs.append(item)
    return outputs


@torch.no_grad()
def rollout(model, inputs, steps, batch=4):
    """Autoregressive simulation: feed the model's own forecasts back as context until `steps` frames.

    inputs uint8 (B, 13, H, W) -> float32 numpy (B, steps, H, W) on the 0-255 scale.
    """
    context = np.asarray(inputs).astype(np.float32)
    produced = []
    total = 0
    while total < steps:
        pred = torch.cat([o['forecast'] for o in forecast(model, np.clip(np.rint(context), 0, 255).astype(np.uint8),
                                                          batch)]).float().cpu().numpy()
        produced.append(pred)
        total += pred.shape[1]
        context = np.concatenate([context, pred], axis=1)[:, -inputs.shape[1]:]
    return np.concatenate(produced, axis=1)[:, :steps]

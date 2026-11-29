"""Score forecasts on the official SEVIR test set or the fixed local validation windows.

Methods: persistence, DIS optical flow, pysteps Lucas-Kanade extrapolation and neural models, plus any
checkpoint via --models "Display name=path,...". Metrics follow the SEVIR/Earthformer convention (see
flowcast/metrics.py), plus sharpness metrics (flowcast/sharpness.py: power spectrum, FSS, intensity histogram).
Each method's results are cached in <out>/metrics.json, plus per-sample scores in <out>/per_sample_<key>.npz.
"""
import argparse
import json
import os
import time

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')   # before torch
from pathlib import Path

import numpy as np
import torch
import cv2

from flowcast import baselines
from flowcast.optical_flow import configuration, load_config, optical_flow
from flowcast.pysteps import pysteps
from flowcast.data import IN_FRAMES, OUT_FRAMES, iter_test_blocks, iter_val_blocks
from flowcast.metrics import THRESHOLDS, Scores, summary_row
from flowcast.sharpness import Sharpness, sharp_row

CHUNK = 4   # windows per GPU batch (inference + scoring stay well under the VRAM cap)
NAMES = {'persistence': 'Persistence', 'optical_flow': 'Optical flow', 'flowcast': 'FlowCastNet',
         'earthformer': 'Earthformer', 'earthformer_ft': 'Earthformer FT', 'pysteps': 'Pysteps LK',
         'optical_flow_cuda': 'Optical flow CUDA'}


def per_sample(pred, target):
    """Per-window scores: CSI at 74/133 (all leads pooled) and MSE for picking showcase cases, plus the
    hit / miss / false-alarm counts (window, threshold, lead) at full resolution. Summing the counts over any
    subset of windows reproduces the pooled CSI-M of that subset, so subsets and event bootstraps need no rerun."""
    out = {}
    for t in (74, 133):
        a, b = pred >= t, target >= t
        h = (a & b).sum(dim=(1, 2, 3)).float()
        out[f'csi{t}'] = (h / ((a | b).sum(dim=(1, 2, 3)).float().clamp(min=1))).cpu().numpy()
        out[f'cover{t}'] = b.float().mean(dim=(1, 2, 3)).cpu().numpy()
    out['mse'] = (((pred - target) / 255) ** 2).mean(dim=(1, 2, 3)).cpu().numpy()
    counts = {'hits': [], 'misses': [], 'false_alarms': []}
    for t in THRESHOLDS:
        a, b = pred >= t, target >= t
        counts['hits'].append((a & b).sum(dim=(2, 3)))
        counts['misses'].append((~a & b).sum(dim=(2, 3)))
        counts['false_alarms'].append((a & ~b).sum(dim=(2, 3)))
    for name, values in counts.items():
        out[name] = torch.stack(values, 1).to(torch.int32).cpu().numpy()      # (B, thresholds, leads)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--methods', default='persistence,optical_flow,pysteps,flowcast')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--threads', type=int, default=4, help='PyTorch CPU threads')
    parser.add_argument('--checkpoint', default='runs/flowcast/best.pt')
    parser.add_argument('--ft-checkpoint', default='runs/earthformer_ft/best.pt', help='Fine-tuned Earthformer')
    parser.add_argument('--split', choices=('test', 'val'), default='test')
    parser.add_argument('--out', help='Defaults to results for the test set and results/validation for validation')
    parser.add_argument('--limit', type=int, default=None, help='Score only the first N windows')
    parser.add_argument('--chunk', type=int, default=CHUNK, help='Windows per GPU batch')
    parser.add_argument('--models', default='', help='Extra checkpoints: "Display name=path,Other=path2"')
    parser.add_argument('--vram-gb', type=float, default=2.5)
    parser.add_argument('--duty', type=float, default=1.0, help='Fraction of wall time on the GPU (<1 throttles)')
    parser.add_argument('--optical-flow-config', help='JSON overrides for FlowCast Optical Flow')
    args = parser.parse_args()
    optical_config = load_config(args.optical_flow_config)
    methods = [m for m in args.methods.split(',') if m]     # --methods= scores only --models
    if any(m not in NAMES for m in methods):
        parser.error(f'Methods must be chosen from {list(NAMES)}')
    if args.chunk < 1 or args.threads < 1 or (args.limit is not None and args.limit < 1):
        parser.error('--chunk, --threads and --limit must be positive')
    if args.limit is not None and args.out is None:
        parser.error('--limit requires a separate --out directory')
    if not 0 < args.duty <= 1:
        parser.error('--duty must be in (0, 1]')
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)  # Optical flow already parallelizes independent windows.
    out_dir = Path(args.out or ('results' if args.split == 'test' else 'results/validation'))
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / 'metrics.json'
    all_results = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    for result in all_results.values():
        if (result.get('split', 'test') != args.split
                or result.get('limit', None if result.get('windows') == 1872 else result.get('windows')) != args.limit):
            parser.error(f'{metrics_path} already contains a different evaluation split or window limit')
    device = args.device
    if device.startswith('cuda'):
        if device == 'cuda':
            device = f'cuda:{torch.cuda.current_device()}'
        total_memory = torch.cuda.mem_get_info(device)[1]
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.vram_gb * 1e9 / total_memory), device=device)

    cuda_flow = None
    if 'optical_flow_cuda' in methods:
        from flowcast.optical_flow_cuda import CudaOpticalFlow
        cuda_flow = CudaOpticalFlow()
    jobs = []   # (key, display name, model source or None)
    for method in methods:
        source = {'flowcast': args.checkpoint, 'earthformer': 'earthformer-pretrained',
                  'earthformer_ft': args.ft_checkpoint}.get(method)
        jobs.append((method, NAMES[method], source))
    for item in filter(None, args.models.split(',')):
        name, _, source = item.partition('=')
        if not name or not source:
            parser.error('--models entries must be NAME=SOURCE')
        jobs.append((''.join(c if c.isalnum() else '_' for c in name.lower()), name, source))
    if not jobs:
        parser.error('Select at least one method or model')
    if len({key for key, _, _ in jobs}) != len(jobs) or len({name for _, name, _ in jobs}) != len(jobs):
        parser.error('Methods and model names must be unique')

    blocks = iter_test_blocks if args.split == 'test' else iter_val_blocks
    for method, display, source in jobs:
        model = None
        weights = None
        if source is not None:
            from flowcast.predict import forecast, load_model, source_record
            weights = source_record(source)
            model = load_model(source, device)
        # Earthformer's full-resolution conv stem needs ~1 GB per window at inference: one window per batch.
        is_earthformer = source is not None and getattr(model, 'config', {}).get('arch') == 'earthformer'
        chunk = 1 if is_earthformer else args.chunk
        scores = Scores(OUT_FRAMES, device=device)
        sharp = Sharpness(OUT_FRAMES, device=device)
        samples = {}
        started, count = time.time(), 0
        for start, block in blocks():
            if args.limit is not None and start >= args.limit:
                break
            if args.limit is not None:
                block = block[:args.limit - start]
            inputs, target = block[:, :IN_FRAMES], block[:, IN_FRAMES:]
            fc = optical_flow(inputs, config=optical_config)[0] if method == 'optical_flow' else None
            if method == 'optical_flow_cuda':
                fc = cuda_flow.predict(inputs, config=optical_config)[0]
            if method == 'pysteps':
                fc = pysteps(inputs)[0]

            def chunk_forecasts():
                for i in range(0, len(inputs), chunk):
                    if method == 'persistence':
                        yield torch.as_tensor(baselines.persistence(inputs[i:i + chunk]), device=device)
                    elif method in ('optical_flow', 'optical_flow_cuda', 'pysteps'):
                        yield torch.as_tensor(fc[i:i + chunk], device=device)
                    else:
                        yield forecast(model, inputs[i:i + chunk], batch=chunk)[0]['forecast']

            tick = time.time()
            for i, pred in enumerate(chunk_forecasts()):
                tgt = torch.as_tensor(target[i * chunk:(i + 1) * chunk], device=device).float()
                pred = pred.float()
                if pred.shape != tgt.shape or not torch.isfinite(pred).all():
                    raise ValueError(f'{display}: invalid forecast for block starting at window {start + i * chunk}')
                scores.update(pred, tgt)
                sharp.update(pred, tgt)
                for k, v in per_sample(pred, tgt).items():
                    samples.setdefault(k, []).append(v)
                if args.duty < 1.0:
                    if device.startswith('cuda'):
                        torch.cuda.synchronize(device)
                    time.sleep(max(0.0, (time.time() - tick) * (1 - args.duty) / args.duty))
                    tick = time.time()
            count += len(block)
            print(f'{method}: {count} windows scored ({time.time() - started:.0f}s)', flush=True)
        result = scores.result()
        result['sharp'] = sharp.result()
        result['windows'] = count
        result['split'] = args.split
        result['limit'] = args.limit
        result['chunk'] = chunk
        result['elapsed_seconds'] = time.time() - started
        result['source'] = source
        result['weights'] = weights
        result['torch'] = str(torch.__version__)
        result['device'] = torch.cuda.get_device_name(device) if device.startswith('cuda') else device
        if method == 'optical_flow':
            result['configuration'] = configuration(optical_config)
        if method == 'optical_flow_cuda':
            result['configuration'] = cuda_flow.configuration(optical_config)
        if method == 'pysteps':
            from importlib.metadata import version
            result['configuration'] = {
                'package': 'pysteps', 'version': version('pysteps'), 'motion': 'LK',
                'motion_frames': 4, 'extrapolation': 'semilagrangian',
                'interp_order': 1, 'n_iter': 1, 'outval': 0,
                'input_scale': 'encoded SEVIR VIL 0-255', 'output': 'rounded uint8',
            }
        all_results[display] = result
        np.savez(out_dir / f'per_sample_{method}.npz', **{k: np.concatenate(v) for k, v in samples.items()})
        temporary = metrics_path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(all_results, indent=1, allow_nan=False), encoding='utf-8')
        temporary.replace(metrics_path)
        print(json.dumps({k: round(v, 4) for k, v in {**summary_row(result), **sharp_row(result)}.items()}),
              flush=True)

    def row(r):
        return {**summary_row(r), **(sharp_row(r) if 'sharp' in r else {})}
    first = next(iter(all_results.values()))
    print('\n' + ' | '.join(['Method'] + list(row(first).keys())))
    columns = list(row(first))
    for name, r in all_results.items():
        values = row(r)
        print(' | '.join([name] + [f'{values[key]:.4f}' if key in values else '—' for key in columns]))


if __name__ == '__main__':
    main()

"""Train FlowCastNet on SEVIR VIL: 13 past radar frames (65 min) -> next 12 frames (60 min).

GPU-friendly by design: bf16 autocast, a hard per-process VRAM cap (fails instead of spilling into
shared memory on Windows), and an optional duty cycle that leaves compute for other GPU users.
"""
import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from flowcast.data import IN_FRAMES, OUT_FRAMES, TrainWindows, ValWindows
from flowcast.losses import LossMixer, mse, wmse
from flowcast.sharpness import Sharpness
from flowcast.metrics import Scores
from flowcast.model import FlowCastNet, warp


def _blur(z):
    return F.avg_pool2d(z, 9, stride=1, padding=4, count_include_pad=False)


def advection_loss(inputs, out, target):
    """Make the motion branch explain as much as possible on its own (NowcastNet-style evolution loss).

    Bilinear warping only has local gradients, so we also warp a blurred copy of the last frame and
    compare it with the blurred target: that widens the basin for learning large displacements.
    """
    coarse = warp(_blur(inputs[:, -1:].float()), out['flow'])
    return wmse(out['advected'], target) + 2 * (coarse - _blur(target)).abs().mean()


def smoothness(flow_latent):
    """Total variation of the displacement fields (latent grid) keeps the learned motion physical."""
    return ((flow_latent[..., :, 1:] - flow_latent[..., :, :-1]).abs().mean()
            + (flow_latent[..., 1:, :] - flow_latent[..., :-1, :]).abs().mean())


@torch.no_grad()
def validate(model, loader, device):
    was_training = model.training
    model.eval()
    scores = Scores(OUT_FRAMES, pools=(1,), device=device)
    sharp = Sharpness(OUT_FRAMES, device=device)
    for x in loader:
        x = x.to(device, non_blocking=True).float()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = model((x[:, :IN_FRAMES] / 255).contiguous(memory_format=torch.channels_last))
        pred = (out['forecast'].float() * 255).clamp(0, 255)
        scores.update(pred, x[:, IN_FRAMES:])
        sharp.update(pred, x[:, IN_FRAMES:])
    r, s = scores.result(), sharp.result()
    model.train(was_training)
    k = r['thresholds'].index(133)
    return {'val_csi_m': r['overall']['csi_m'][0], 'val_csi_133': r['overall']['csi'][0][k],
            'val_csi_219': r['overall']['csi'][0][-1], 'val_bias_133': r['overall']['bias'][0][k],
            'val_mse': r['overall']['mse'], 'val_small_power_60': s['small_scale_power'][-1],
            'val_eff_res_60': s['effective_resolution_km'][-1]}


def lr_at(step, args):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    progress = (step - args.warmup) / max(1, args.steps - args.warmup)
    return args.lr * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', default='runs/flowcast')
    parser.add_argument('--steps', type=int, default=60000)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--accum', type=int, default=1,
                        help='Micro-batches per optimizer step (effective batch = batch x accum); --steps counts optimizer steps')
    parser.add_argument('--lr', type=float, default=8e-4)
    parser.add_argument('--warmup', type=int, default=1500)
    parser.add_argument('--weight-decay', type=float, default=0.02)
    parser.add_argument('--smooth', type=float, default=0.01, help='Flow smoothness weight')
    parser.add_argument('--adv', type=float, default=0.5, help='Auxiliary advection-only loss weight')
    parser.add_argument('--ema', type=float, default=0.999)
    parser.add_argument('--arch', choices=['flowcast', 'earthformer'], default='flowcast')
    parser.add_argument('--init', choices=['scratch', 'pretrained'], default='scratch',
                        help='earthformer only: start from the official SEVIR weights')
    parser.add_argument('--freeze-stem', action='store_true', help='earthformer only: freeze the full-resolution conv stem')
    parser.add_argument('--checkpoint-level', type=int, default=2,
                        help='earthformer only: activation checkpointing (0 = off, 2 = most memory saved)')
    parser.add_argument('--widths', default='96,192,384,384')
    parser.add_argument('--depths', default='2,2,4,2')
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--val-every', type=int, default=5000)
    parser.add_argument('--val-events', type=int, default=60)
    parser.add_argument('--log-every', type=int, default=200)
    parser.add_argument('--ckpt-every', type=int, default=1000, help='Save last.pt this often (for --resume)')
    parser.add_argument('--vram-gb', type=float, default=3.0, help='Hard cap on this process\'s VRAM')
    parser.add_argument('--duty', type=float, default=1.0, help='Fraction of wall time spent computing (<1 throttles)')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--no-augment', action='store_true', help='Disable rotation/flip augmentation')
    parser.add_argument('--loss', default=None,
                        help="Loss mix on the forecast, e.g. 'mse:1,jaccard:0.5,gan:0.3' (see flowcast/losses.py); "
                             'the first term is the anchor, others are gradient-balanced against it. '
                             "Defaults to weighted MSE+MAE for FlowCastNet and MSE for Earthformer")
    parser.add_argument('--init-from', default=None, help='Start from this FlowCast checkpoint (its EMA weights)')
    parser.add_argument('--d-lr', type=float, default=2e-4, help='Discriminator learning rate (gan term)')
    parser.add_argument('--hints', action='store_true',
                        help='flowcast: add run-time hint channels (optical flow, texture, orientation)')
    args = parser.parse_args()
    if args.arch == 'earthformer' and (args.hints or args.init_from):
        parser.error('--hints and --init-from apply to FlowCastNet')
    if args.arch == 'flowcast' and (args.init != 'scratch' or args.freeze_stem):
        parser.error('--init pretrained and --freeze-stem apply to Earthformer')
    if min(args.batch, args.accum, args.steps, args.val_every, args.val_events, args.log_every, args.ckpt_every) < 1:
        parser.error('Batch size, accumulation, step counts, validation size and logging intervals must be positive')
    if args.workers < 0 or not 0 < args.duty <= 1:
        parser.error('--workers must be nonnegative and --duty must be in (0, 1]')
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)

    run = Path(args.run)
    last = run / 'last.pt'
    ckpt = torch.load(last, map_location='cpu', weights_only=True, mmap=True) if args.resume and last.exists() else None
    if ckpt is not None and ckpt['step'] >= args.steps:
        print(f'Already completed {ckpt["step"]} steps', flush=True)
        return

    device = 'cuda'
    torch.backends.cudnn.benchmark = False     # autotuning grabs large workspaces; not worth it here
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.cuda.set_per_process_memory_fraction(min(1.0, args.vram_gb * 1e9 / torch.cuda.mem_get_info()[1]))
    run.mkdir(parents=True, exist_ok=True)

    saved_config = ckpt['config'] if ckpt is not None else None
    if saved_config is not None:
        saved_arch = saved_config.get('arch', 'flowcast')
        if (saved_arch == 'earthformer') != (args.arch == 'earthformer'):
            parser.error('--arch does not match the saved checkpoint')
        if args.hints and saved_arch != 'flowcast_hint':
            parser.error('--hints does not match the saved checkpoint')
        args.hints = saved_arch == 'flowcast_hint'
        saved_loss = saved_config.get('loss', 'wmse')
        if args.loss is not None and args.loss != saved_loss:
            parser.error('--loss does not match the saved checkpoint')
    baseline_loss = saved_config.get('loss', 'wmse') if saved_config is not None else (
        'mse' if args.arch == 'earthformer' else 'wmse')
    args.loss = args.loss or baseline_loss

    if args.arch == 'earthformer':
        from flowcast.earthformer import EarthformerNowcaster, load_pretrained
        if ckpt is None and args.init == 'pretrained':
            model = load_pretrained(device, checkpoint_level=args.checkpoint_level)[0].train()
        else:
            model = EarthformerNowcaster(args.checkpoint_level).to(device)
        model.config = {'arch': 'earthformer'}     # inference rebuilds it without activation checkpointing
        if args.freeze_stem:   # frozen full-resolution conv stem stores no activations for backward (3.4 -> 2.2 GB)
            model.net.initial_encoder.requires_grad_(False)
    else:
        from flowcast.predict import model_kwargs
        init = None
        if ckpt is None and args.init_from:
            init = torch.load(args.init_from, map_location='cpu', weights_only=True, mmap=True)
            if init['config'].get('arch', 'flowcast') != 'flowcast':
                parser.error('--init-from requires a plain FlowCastNet checkpoint')
        cfg = saved_config if ckpt is not None else init['config'] if init is not None else {
            'widths': [int(w) for w in args.widths.split(',')], 'depths': [int(d) for d in args.depths.split(',')]}
        if args.hints:
            from flowcast.hintnets import HintedFlowCast
            model = HintedFlowCast(**model_kwargs(cfg))
        else:
            model = FlowCastNet(**model_kwargs(cfg))
        if init is not None:
            if args.hints:
                model.load_flowcast(init['ema'])
            else:
                model.load_state_dict(init['ema'])
            print(f'Initialised from {args.init_from} (EMA weights, step {init["step"]})', flush=True)
            del init
        model = model.to(device)
    model = model.to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model).requires_grad_(False)
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (no_decay if p.ndim <= 1 or name.endswith('gamma') else decay).append(p)
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': args.weight_decay},
                             {'params': no_decay, 'weight_decay': 0.0}], lr=args.lr, betas=(0.9, 0.99))
    # Legacy baseline checkpoints omitted the loss and used the direct weighted objective.
    mixer = None if args.loss in ('mse', 'wmse') else LossMixer(args.loss, device, d_lr=args.d_lr)
    step, best = 0, -1.0
    if ckpt is not None:
        model.load_state_dict(ckpt['model'])
        ema.load_state_dict(ckpt['ema'])
        opt.load_state_dict(ckpt['opt'])
        step, best = ckpt['step'], ckpt.get('best', -1.0)
        if mixer is not None and ckpt.get('mixer'):
            mixer.load_state_dict(ckpt['mixer'])
        print(f'Resumed from step {step}', flush=True)
        del ckpt

    windows_per_step = args.batch * args.accum
    train = TrainWindows(samples_per_epoch=(args.steps - step) * windows_per_step, seed=args.seed,
                         offset=step * windows_per_step, augment=not args.no_augment)
    val = ValWindows(max_events=args.val_events)
    print(f'{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params | '
          f'{len(train.slots)} training events | {len(val)} validation windows', flush=True)
    model.config['loss'] = args.loss
    (run / 'config.json').write_text(json.dumps({**vars(args), 'model': model.config,
                                               'gpu': torch.cuda.get_device_name(),
                                               'torch': torch.__version__}, indent=1))
    loader = torch.utils.data.DataLoader(train, batch_size=args.batch, num_workers=args.workers,
                                         pin_memory=True, persistent_workers=args.workers > 0,
                                         prefetch_factor=4 if args.workers else None,
                                         drop_last=True)
    val_loader = torch.utils.data.DataLoader(val, batch_size=8 if args.arch == 'flowcast' else args.batch, num_workers=2)
    log = (run / 'log.jsonl').open('a')
    ema_params, model_params = list(ema.parameters()), list(model.parameters())

    def checkpoint(name, metrics=None):
        temporary = run / (name + '.tmp')
        torch.save({'model': model.state_dict(), 'ema': ema.state_dict(), 'opt': opt.state_dict(),
                    'step': step, 'best': best, 'config': model.config, 'metrics': metrics,
                    'mixer': mixer.state_dict() if mixer is not None else None}, temporary)
        temporary.replace(run / name)

    model.train()
    tic, seen, running = time.time(), 0, {}
    micro, micro_terms = 0, {}
    for x in loader:
        x = x.to(device, non_blocking=True).float().div_(255)
        inputs = x[:, :IN_FRAMES].contiguous(memory_format=torch.channels_last)
        target = x[:, IN_FRAMES:]
        if micro == 0:
            start = time.time()
            for group in opt.param_groups:
                group['lr'] = lr_at(step, args)
            opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = model(inputs)
        if 'flow_latent' in out:          # FlowCastNet's motion-field terms
            adv_loss = advection_loss(inputs, out, target)
            smooth_loss = smoothness(out['flow_latent'])
        else:
            adv_loss = smooth_loss = torch.zeros((), device=device)
        terms = {}
        if mixer is None:
            data_loss = (mse if args.loss == 'mse' else wmse)(out['forecast'], target)
            ((data_loss + args.adv * adv_loss + args.smooth * smooth_loss) / args.accum).backward()
        else:
            # The mixed forecast loss enters as a gradient on the output (gradient-balanced terms).
            grad_out, terms = mixer.output_grad(inputs, out['forecast'], target, step)
            data_loss = terms[mixer.anchor]
            aux = args.adv * adv_loss + args.smooth * smooth_loss
            tensors, grads = [out['forecast']], [grad_out / args.accum]
            if aux.requires_grad:
                tensors.append(aux)
                grads.append(torch.full_like(aux, 1 / args.accum))
            torch.autograd.backward(tensors, grads)
            terms.update(mixer.disc_step(inputs, out['forecast'], target))
        seen += x.shape[0]
        for k, v in (('loss', data_loss), ('adv', adv_loss), ('smooth', smooth_loss),
                     ('flow_px', out['flow_latent'][:, -1].norm(dim=1).mean() if 'flow_latent' in out else 0.0),
                     *((f't_{name}', value) for name, value in terms.items())):
            micro_terms[k] = micro_terms.get(k, 0.0) + float(v.detach() if torch.is_tensor(v) else v) / args.accum
        micro += 1
        if micro < args.accum:            # gradient accumulation: effective batch = batch x accum
            continue
        micro = 0
        grad_norm = torch.nn.utils.clip_grad_norm_(model_params, 1.0)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(ema_params, model_params, 1 - min(args.ema, (1 + step) / (10 + step)))
        step += 1
        micro_terms['grad'] = float(grad_norm)
        for k, v in micro_terms.items():
            running[k] = running.get(k, 0.0) + v
        micro_terms = {}
        if args.duty < 1.0:
            torch.cuda.synchronize()
            time.sleep(max(0.0, (time.time() - start) * (1 - args.duty) / args.duty))

        if step % args.log_every == 0:
            elapsed = time.time() - tic
            entry = {'step': step, 'lr': lr_at(step, args), 'samples_per_s': seen / elapsed,
                     'peak_vram_gb': torch.cuda.max_memory_allocated() / 1e9,
                     **{k: v / args.log_every for k, v in running.items()}}
            print(' '.join(f'{k}={v:.4g}' if isinstance(v, float) else f'{k}={v}' for k, v in entry.items()), flush=True)
            log.write(json.dumps(entry) + '\n')
            log.flush()
            tic, seen, running = time.time(), 0, {}
        if step % args.val_every == 0 or step == args.steps:
            metrics = validate(ema, val_loader, device)
            print(f'[val @ {step}] ' + ' '.join(f'{k}={v:.4f}' for k, v in metrics.items()), flush=True)
            log.write(json.dumps({'step': step, **metrics}) + '\n')
            log.flush()
            if metrics['val_csi_m'] > best:
                best = metrics['val_csi_m']
                checkpoint('best.pt', metrics)
            checkpoint('last.pt', metrics)
            tic = time.time()
        elif step % args.ckpt_every == 0:
            checkpoint('last.pt')
        if step >= args.steps:
            break
    print(f'Done. Best validation CSI-M {best:.4f}', flush=True)


if __name__ == '__main__':
    main()

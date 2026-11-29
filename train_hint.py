"""Train a hint-driven refiner (flowcast/hintnets.py) on cached forecasts of a frozen base model (cache_base.py).

  --arch hinttex   deterministic texture-transfer refiner; loss mix via --loss (default: scale-split anchor +
                   focal Tversky + local oriented energy, all gradient-balanced; see flowcast/losses.py)
  --arch hintdiff  conditional flow matching on the residual truth - base; --no-hints drops the hint channels
                   (ablation: the same generator conditioned only on the forecast and the last 4 observations)

    python train_hint.py --arch hinttex --run runs/hint/ef_hinttex
    python train_hint.py --arch hintdiff --run runs/hint/ef_hintdiff --steps 20000
"""
import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from flowcast import hints as H
from flowcast.cache import CachedWindows
from flowcast.data import IN_FRAMES
from flowcast.hintnets import FlowMatchUNet, HintTex, diff_condition, N_HINT
from flowcast.losses import LossMixer


def lr_at(step, args):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    p = (step - args.warmup) / max(1, args.steps - args.warmup)
    return args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, p))))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--arch', choices=['hinttex', 'hintdiff'], required=True)
    parser.add_argument('--run', required=True)
    parser.add_argument('--cache', default='data/cache/ef')
    parser.add_argument('--base', default='earthformer-pretrained', help='Source of the cached forecasts (for inference)')
    parser.add_argument('--steps', type=int, default=6000)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--warmup', type=int, default=300)
    parser.add_argument('--ema', type=float, default=0.999)
    parser.add_argument('--loss', default='lpwmse:1,ftversky:1,loe:1', help='hinttex: loss mix on the output')
    parser.add_argument('--no-hints', action='store_true', help='hintdiff: condition on forecast + observations only')
    parser.add_argument('--scale', type=float, default=0.1, help='hintdiff: residual scale (truth - base) / scale')
    parser.add_argument('--sample-steps', type=int, default=16, help='hintdiff: Euler steps at inference')
    parser.add_argument('--widths', default=None)
    parser.add_argument('--smooth', type=float, default=0.0,
                        help='hinttex: Gaussian low-pass (px) on the gain and correction maps (0 = bilinear only)')
    parser.add_argument('--feather', type=float, default=0.0,
                        help='hinttex: fade texture detail over this many px inside the inflow edge')
    parser.add_argument('--tex-gain-only', action='store_true',
                        help='hinttex: route the oriented-energy gradient through the texture term (gain x hint)')
    parser.add_argument('--corr-smooth', type=float, default=None,
                        help='hinttex: Gaussian low-pass (px) on the correction map only (default: --smooth)')
    parser.add_argument('--no-augment', action='store_true')
    parser.add_argument('--cache-periods', default=None,
                        help='Comma-separated cache periods to train on, e.g. 2019JanMay (outside Earthformer pretraining)')
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--log-every', type=int, default=100)
    parser.add_argument('--ckpt-every', type=int, default=500)
    parser.add_argument('--vram-gb', type=float, default=6.8)
    parser.add_argument('--duty', type=float, default=0.85)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.no_hints and args.arch != 'hintdiff':
        parser.error('--no-hints applies to hintdiff')
    if args.tex_gain_only and args.arch != 'hinttex':
        parser.error('--tex-gain-only applies to hinttex')
    if min(args.batch, args.steps, args.sample_steps, args.log_every, args.ckpt_every) < 1 or args.scale <= 0:
        parser.error('Batch size, step counts, logging intervals and --scale must be positive')
    if args.workers < 0 or not 0 < args.duty <= 1:
        parser.error('--workers must be nonnegative and --duty must be in (0, 1]')
    torch.manual_seed(args.seed)
    device = 'cuda'
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.cuda.set_per_process_memory_fraction(min(1.0, args.vram_gb * 1e9 / torch.cuda.mem_get_info()[1]))
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)

    widths = [int(w) for w in args.widths.split(',')] if args.widths else None
    if args.arch == 'hinttex':
        net = HintTex(smooth=args.smooth, corr_smooth=args.corr_smooth, feather=args.feather, **({'widths': widths} if widths else {}))
    else:
        cond = 12 + 4 + (0 if args.no_hints else N_HINT)
        net = FlowMatchUNet(cond_channels=cond, **({'widths': widths} if widths else {}))
    net = net.to(device)
    ema = copy.deepcopy(net).requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)
    mixer = LossMixer(args.loss, device) if args.arch == 'hinttex' else None
    config = {'arch': args.arch, 'base': args.base, 'net': net.config, 'use_hints': not args.no_hints,
              'scale': args.scale, 'sample_steps': args.sample_steps, 'loss': args.loss if mixer else 'flow-matching',
              'base_format': 'uint8', 'cache_periods': args.cache_periods}
    step = 0
    if args.resume and (run / 'last.pt').exists():
        ck = torch.load(run / 'last.pt', map_location='cpu', weights_only=True, mmap=True)
        net.load_state_dict(ck['model'])
        ema.load_state_dict(ck['ema'])
        opt.load_state_dict(ck['opt'])
        step = ck['step']
        if mixer is not None and ck.get('mixer'):
            mixer.load_state_dict(ck['mixer'])
        print(f'Resumed from step {step}', flush=True)
        del ck
    if step >= args.steps:
        return
    (run / 'config.json').write_text(json.dumps({**vars(args), 'model': config, 'gpu': torch.cuda.get_device_name(),
                                                 'torch': torch.__version__}, indent=1))
    print(f'{args.arch}: {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M params', flush=True)

    data = CachedWindows(args.cache, args.base, (args.steps - step) * args.batch, augment=not args.no_augment,
                         seed=args.seed, offset=step * args.batch, motion=not args.no_hints,
                         periods=args.cache_periods.split(',') if args.cache_periods else None)
    print(f'{len(data.rows)} cached windows', flush=True)
    loader = torch.utils.data.DataLoader(data, batch_size=args.batch, num_workers=args.workers, pin_memory=True,
                                         persistent_workers=args.workers > 0,
                                         prefetch_factor=2 if args.workers else None, drop_last=True)

    def save(name):
        tmp = run / (name + '.tmp')
        torch.save({'model': net.state_dict(), 'ema': ema.state_dict(), 'opt': opt.state_dict(), 'step': step,
                    'config': config, 'mixer': mixer.state_dict() if mixer else None}, tmp)
        tmp.replace(run / name)

    log = (run / 'log.jsonl').open('a')
    ema_p, net_p = list(ema.parameters()), list(net.parameters())
    tic, running = time.time(), {}
    net.train()
    for x, b, m in loader:
        start = time.time()
        x = x.to(device, non_blocking=True).float().div_(255)
        b = b.to(device, non_blocking=True).float().div_(255)
        inputs, target = x[:, :IN_FRAMES], x[:, IN_FRAMES:]
        for g in opt.param_groups:
            g['lr'] = lr_at(step, args)
        hints = None if args.no_hints else H.compute(inputs, m.to(device, non_blocking=True))
        opt.zero_grad(set_to_none=True)
        if args.arch == 'hinttex':
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out, parts = net(b, inputs[:, -4:], hints)
            if args.tex_gain_only:
                grad, grad_tex, terms = mixer.output_grad(inputs, out, target, step, split={'loe'})
                torch.autograd.backward([out, parts['textured']], [grad, grad_tex])
            else:
                grad, terms = mixer.output_grad(inputs, out, target, step)
                out.backward(grad)
            terms.update(mixer.disc_step(inputs, out, target))
            terms['gain'] = parts['gain'].mean()
        else:
            cond = diff_condition(b, inputs, hints)
            r = (target - b) / args.scale
            x0 = torch.randn_like(r)
            s = torch.sigmoid(torch.randn(r.shape[0], device=device))      # logit-normal times (SD3)
            xs = (1 - s.view(-1, 1, 1, 1)) * x0 + s.view(-1, 1, 1, 1) * r
            with torch.autocast('cuda', dtype=torch.bfloat16):
                v = net(xs, cond, s)
            loss = F.mse_loss(v.float(), r - x0)
            loss.backward()
            terms = {'fm': loss}
        grad_norm = torch.nn.utils.clip_grad_norm_(net_p, 1.0)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(ema_p, net_p, 1 - min(args.ema, (1 + step) / (10 + step)))
        step += 1
        for k, v in (('grad', grad_norm), *terms.items()):
            running[k] = running.get(k, 0.0) + float(v.detach() if torch.is_tensor(v) else v)
        if args.duty < 1.0:
            torch.cuda.synchronize()
            time.sleep(max(0.0, (time.time() - start) * (1 - args.duty) / args.duty))
        if step % args.log_every == 0:
            entry = {'step': step, 'lr': lr_at(step, args), 'windows_per_s': args.log_every * args.batch / (time.time() - tic),
                     'peak_vram_gb': torch.cuda.max_memory_allocated() / 1e9,
                     **{k: v / args.log_every for k, v in running.items()}}
            print(' '.join(f'{k}={v:.4g}' if isinstance(v, float) else f'{k}={v}' for k, v in entry.items()), flush=True)
            log.write(json.dumps(entry) + '\n')
            log.flush()
            tic, running = time.time(), {}
        if step % args.ckpt_every == 0 or step >= args.steps:
            save('last.pt')
        if step >= args.steps:
            break
    print('Done.', flush=True)


if __name__ == '__main__':
    main()

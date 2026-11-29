"""Train the generative texture refiner (flowcast/refiner.py) on top of a frozen forecaster.

Losses, per training window, with K noise samples from the generator:
  * adversarial: hinge loss from a conditional PatchGAN (last 4 observed frames + 12 forecast frames);
  * pool regularisation (NowcastNet-style): the mean over the K samples of the 4 km max-pooled forecast must match
    the max-pooled observation (intensity-weighted MSE + MAE). Averaging over samples, not pixels, lets every
    individual sample stay sharp while the ensemble stays faithful to the observations.
  * optional focal Tversky (--tversky) on the same pooled ensemble mean: misses of each VIL threshold region cost
    more than false alarms, which counters the refiner's tendency to shrink intense cores.
All terms are gradient-balanced on the generator output (adversarial pull = --adv x pool pull, etc.).

    python train_refiner.py --base earthformer-pretrained --run runs/refine/ef
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from flowcast.cache import CachedWindows
from flowcast.data import IN_FRAMES, TrainWindows
from flowcast.losses import focal_tversky, wmse
from flowcast.predict import load_model
from flowcast.refiner import TextureDiscriminator, TextureGenerator, refiner_context


def pooled(samples, target, k=4):
    """Mean over samples of the k x k max-pooled forecast, and the max-pooled observation.
    samples (B, K, T, H, W), target (B, T, H, W) on [0, 1]."""
    b, n, t, h, w = samples.shape
    ps = F.max_pool2d(samples.reshape(b * n * t, 1, h, w), k).view(b, n, t, h // k, w // k).mean(1)
    pt = F.max_pool2d(target.reshape(b * t, 1, h, w), k).view(b, t, h // k, w // k)
    return ps, pt


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--base', required=True, help='Frozen forecaster checkpoint (any load_model source)')
    parser.add_argument('--run', required=True)
    parser.add_argument('--steps', type=int, default=4000)
    parser.add_argument('--batch', type=int, default=2)
    parser.add_argument('--samples', type=int, default=2, help='Noise samples per window (K)')
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--d-lr', type=float, default=4e-4)
    parser.add_argument('--adv', type=float, default=0.3, help='Adversarial pull relative to pool regularisation')
    parser.add_argument('--tversky', type=float, default=0.0,
                        help='Focal Tversky pull on the pooled ensemble mean, relative to pool regularisation (0 = off)')
    parser.add_argument('--d-warmup', type=int, default=300, help='Discriminator-only steps before the generator trains')
    parser.add_argument('--d-steps', type=int, default=2, help='Discriminator updates per generator update')
    parser.add_argument('--warmup', type=int, default=300, help='Ramp the adversarial term in over this many steps')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--log-every', type=int, default=100)
    parser.add_argument('--ckpt-every', type=int, default=500)
    parser.add_argument('--vram-gb', type=float, default=6.8)
    parser.add_argument('--duty', type=float, default=0.85)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--hints', action='store_true', help='Give the generator the run-time hint channels (flowcast/hints.py)')
    parser.add_argument('--cache', default=None, help='Train on cached base forecasts (cache_base.py) instead of running the base')
    parser.add_argument('--cache-periods', default=None,
                        help='Comma-separated cache periods to train on, e.g. 2019JanMay (outside Earthformer pretraining)')
    args = parser.parse_args()
    if args.cache_periods and not args.cache:
        parser.error('--cache-periods requires --cache')
    if min(args.steps, args.batch, args.samples, args.d_steps, args.log_every, args.ckpt_every) < 1:
        parser.error('Step counts, batch size, sample count and logging intervals must be positive')
    if args.workers < 0 or not 0 < args.duty <= 1 or min(args.adv, args.tversky, args.d_warmup, args.warmup) < 0:
        parser.error('Invalid loss weight, warmup, worker count or duty cycle')
    if args.adv and args.d_warmup >= args.steps:
        parser.error('--steps must exceed --d-warmup to train the generator')
    torch.manual_seed(args.seed)

    device = 'cuda'
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.cuda.set_per_process_memory_fraction(min(1.0, args.vram_gb * 1e9 / torch.cuda.mem_get_info()[1]))
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)

    base = None if args.cache else load_model(args.base, device).eval().requires_grad_(False)
    from flowcast.hintnets import N_HINT
    cond = 4 + (N_HINT if args.hints else 0)
    gen = TextureGenerator(cond=cond).to(device)
    disc = TextureDiscriminator().to(device)
    ema = TextureGenerator(cond=cond).to(device).requires_grad_(False)
    ema.load_state_dict(gen.state_dict())
    g_opt = torch.optim.Adam(gen.parameters(), lr=args.lr, betas=(0.0, 0.9))
    d_opt = torch.optim.Adam(disc.parameters(), lr=args.d_lr, betas=(0.0, 0.9))
    step, norms = 0, {}
    if args.resume and (run / 'last.pt').exists():
        ck = torch.load(run / 'last.pt', map_location='cpu', weights_only=True, mmap=True)
        gen.load_state_dict(ck['gen'])
        ema.load_state_dict(ck['ema'])
        disc.load_state_dict(ck['disc'])
        g_opt.load_state_dict(ck['g_opt'])
        d_opt.load_state_dict(ck['d_opt'])
        step, norms = ck['step'], ck.get('norms', {})
        print(f'Resumed from step {step}', flush=True)
        del ck
    if step >= args.steps:
        return
    config = {'arch': 'refiner', 'base': args.base, 'samples': args.samples, 'adv': args.adv, 'd_steps': args.d_steps,
              'tversky': args.tversky, 'cond': cond, 'hints': args.hints, 'cache': args.cache,
              'cache_periods': args.cache_periods,
              'base_format': 'uint8' if args.cache else 'raw'}
    (run / 'config.json').write_text(json.dumps({**vars(args), 'model': config}, indent=1))
    print(f'generator {sum(p.numel() for p in gen.parameters()) / 1e6:.2f}M params, '
          f'discriminator {sum(p.numel() for p in disc.parameters()) / 1e6:.2f}M', flush=True)

    augment = getattr(base, 'config', {}).get('arch') != 'earthformer'   # Earthformer was trained without flips
    samples = (args.steps - step) * args.batch
    offset = step * args.batch
    if args.cache:
        data = CachedWindows(args.cache, args.base, samples, seed=args.seed, offset=offset, motion=args.hints,
                             periods=args.cache_periods.split(',') if args.cache_periods else None)
    else:
        data = TrainWindows(samples_per_epoch=samples, seed=args.seed, offset=offset, augment=augment)
    loader = torch.utils.data.DataLoader(data, batch_size=args.batch, num_workers=args.workers, pin_memory=True,
                                         persistent_workers=args.workers > 0,
                                         prefetch_factor=2 if args.workers else None, drop_last=True)

    def save(name):
        temporary = run / (name + '.tmp')
        torch.save({'gen': gen.state_dict(), 'ema': ema.state_dict(), 'disc': disc.state_dict(),
                    'g_opt': g_opt.state_dict(), 'd_opt': d_opt.state_dict(), 'step': step, 'norms': norms,
                    'config': config}, temporary)
        temporary.replace(run / name)

    log = (run / 'log.jsonl').open('a')
    tic, running = time.time(), {}
    warmup = args.d_warmup if args.adv else 0
    for batch in loader:
        start = time.time()
        x, cached, motion = batch if args.cache else (batch, None, None)
        x = x.to(device, non_blocking=True).float().div_(255)
        inputs, target = x[:, :IN_FRAMES], x[:, IN_FRAMES:]
        if args.hints and motion is not None:
            motion = motion.to(device, non_blocking=True)
        context = refiner_context(inputs, args.hints, motion)
        if cached is not None:
            fc = cached.to(device, non_blocking=True).float().div_(255)
        else:
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                fc = base(inputs.contiguous(memory_format=torch.channels_last))['forecast'].float()
        k = args.samples
        update_gen = step >= warmup
        with torch.set_grad_enabled(update_gen), torch.autocast('cuda', dtype=torch.bfloat16):
            out = gen(fc.repeat_interleave(k, 0), context.repeat_interleave(k, 0)).float()

        # ---- generator: gradient-balanced pool regularisation + adversarial on the samples.
        # During the discriminator warm-up the generator stays at its initial identity (= the blurry base), so the
        # discriminator first learns what "too smooth" looks like before the generator starts chasing it.
        values = {}
        if update_gen:
            p = out.detach().requires_grad_(True)
            ps, pt = pooled(p.reshape(-1, k, *p.shape[1:]), target)
            l_pool = wmse(ps, pt)
            g_pool, = torch.autograd.grad(l_pool, p, retain_graph=args.tversky > 0)
            values['pool'] = l_pool.detach()
            terms = [('pool', g_pool, 1.0)]
            if args.tversky:
                l_tv = focal_tversky(ps, pt)
                g_tv, = torch.autograd.grad(l_tv, p)
                terms.append(('tv', g_tv, args.tversky))
                values['tv'] = l_tv.detach()
            if args.adv:
                disc.eval().requires_grad_(False)
                fake = p + (p.clamp(0, 1) - p).detach()
                l_adv = -disc(inputs.repeat_interleave(k, 0), fake).mean()
                g_adv, = torch.autograd.grad(l_adv, p)
                ramp = min(1.0, (step - warmup) / args.warmup) if args.warmup else 1.0
                terms.append(('adv', g_adv, args.adv * ramp))
                values['adv'] = l_adv.detach()
            for name, g, _ in terms:
                n = float(g.norm()) + 1e-12
                norms[name] = n if name not in norms else 0.98 * norms[name] + 0.02 * n
            grad = g_pool
            for name, g, w in terms[1:]:
                grad = grad + w * norms['pool'] / norms[name] * g
            g_opt.zero_grad(set_to_none=True)
            out.backward(grad)
            torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0)
            g_opt.step()
            with torch.no_grad():
                updates = step - warmup
                torch._foreach_lerp_(list(ema.parameters()), list(gen.parameters()),
                                     1 - min(0.999, (1 + updates) / (10 + updates)))

        # ---- discriminator (two-timescale: several hinge steps per generator step, one sample each)
        if args.adv:
            disc.train().requires_grad_(True)
            fakes = out.detach().clamp(0, 1).reshape(-1, k, *out.shape[1:])
            for j in range(args.d_steps):
                real = disc(inputs, target)
                fake = disc(inputs, fakes[:, (step * args.d_steps + j) % k])
                l_d = F.relu(1 - real).mean() + F.relu(1 + fake).mean()
                d_opt.zero_grad(set_to_none=True)
                l_d.backward()
                d_opt.step()
            values.update(d=l_d.detach(), d_real=real.detach().mean(), d_fake=fake.detach().mean())

        step += 1
        for name, v in values.items():
            running[name] = running.get(name, 0.0) + float(v)
        if args.duty < 1.0:
            torch.cuda.synchronize()
            time.sleep(max(0.0, (time.time() - start) * (1 - args.duty) / args.duty))
        if step % args.log_every == 0:
            entry = {'step': step, 'windows_per_s': args.log_every * args.batch / (time.time() - tic),
                     'peak_vram_gb': torch.cuda.max_memory_allocated() / 1e9,
                     **{k2: v / args.log_every for k2, v in running.items()}}
            print(' '.join(f'{a}={b:.4g}' if isinstance(b, float) else f'{a}={b}' for a, b in entry.items()), flush=True)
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

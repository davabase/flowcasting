"""Train the sharpening recipes and compare them on fixed local validation windows."""
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LIST = ROOT / 'experiments' / 'sharpen.txt'
OUT = 'results/sharp_val'
COMMON = {
    'earthformer': '--arch earthformer --init pretrained --checkpoint-level 0 --batch 1 --lr 5e-5 --warmup 200 '
                   '--weight-decay 0 --no-augment --workers 4 --steps 4000',
    'flowcast': '--arch flowcast --init-from runs/flowcast/best.pt --batch 4 --lr 1e-4 --warmup 200 --workers 6 '
                '--steps 5000',
}
SHARED = '--vram-gb 6.8 --duty 0.85 --log-every 100 --ckpt-every 500 --val-events 155'


def experiments(path):
    for line in path.read_text(encoding='utf-8').splitlines():
        line = line.partition('#')[0].strip()
        if line:
            name, _, spec = line.partition('|')
            yield name.strip(), spec.strip()


def scored(out, name):
    path = ROOT / out / 'metrics.json'
    return path.exists() and name in json.loads(path.read_text(encoding='utf-8'))


def run(args, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('a', encoding='utf-8') as f:
        print(f'\n$ {subprocess.list2cmdline(args)}', file=f, flush=True)
        return subprocess.run([sys.executable, '-u', *args], stdout=f, stderr=subprocess.STDOUT, cwd=ROOT,
                              env={**os.environ, 'PYTHONUTF8': '1'}).returncode


def train(script, arguments, run_dir, log, default_steps):
    args = shlex.split(arguments)
    steps = next((int(args[i + 1]) for i in reversed(range(len(args))) if args[i] == '--steps'), default_steps)
    last = run_dir / 'last.pt'

    def completed():
        if not (ROOT / last).exists():
            return False
        import torch
        return torch.load(ROOT / last, map_location='cpu', weights_only=True, mmap=True)['step'] >= steps

    for attempt in range(6):
        if completed():
            return last.as_posix()
        resume = ['--resume'] if (ROOT / last).exists() else []
        code = run([script, *args, '--run', run_dir.as_posix(), *resume], log)
        if code == 0 and completed():
            return last.as_posix()
        if attempt < 5:
            print(f'{run_dir}: training ended with {code}; retrying from the last checkpoint', flush=True)
            time.sleep(30)
    raise SystemExit(f'{run_dir}: training did not reach {steps} steps. See {log}')


def score(out, log, methods='', models=''):
    code = run(['evaluate.py', '--split', 'val', f'--methods={methods}', f'--models={models}',
                '--out', out, '--vram-gb', '5', '--duty', '0.85'], log)
    if code != 0:
        raise SystemExit(f'Validation failed. See {log}')


def main():
    logs = ROOT / 'logs'
    for method, display in [('persistence', 'Persistence'), ('optical_flow', 'Optical flow')]:
        if not scored(OUT, display):
            score(OUT, logs / f'sharp_val_{method}.log', methods=method)
    while True:
        pending = [(name, spec) for name, spec in experiments(LIST) if not scored(OUT, name)]
        if not pending:
            return
        name, spec = pending[0]
        print(f'{name}: {spec}', flush=True)
        if spec.startswith('eval:'):
            source = spec.removeprefix('eval:')
        elif spec.startswith('refine:'):
            source = train('train_refiner.py', spec.removeprefix('refine:'), Path('runs/audited/refine') / name,
                           logs / f'sharp_{name}.log', default_steps=4000)
        else:
            arch = 'flowcast' if name.startswith('fc_') else 'earthformer'
            source = train('train.py', f'{COMMON[arch]} {SHARED} {spec}', Path('runs/audited/sharp') / name,
                           logs / f'sharp_{name}.log', default_steps=60000)
        score(OUT, logs / f'sharp_val_{name}.log', models=f'{name}={source}')


if __name__ == '__main__':
    main()

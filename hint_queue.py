"""Train hint recipes and score them on fixed local validation windows.

Experiment entries use name | kind:args with cache, train, hint, refine or eval as the kind.
"""
import shlex
from pathlib import Path

import numpy as np

from sharpen_queue import ROOT, SHARED, experiments, run, score, scored, train

LIST = ROOT / 'experiments' / 'hints.txt'
OUT = 'results/hint_val'
LOGS = ROOT / 'logs' / 'hint'
SCRIPTS = {'train': ('train.py', 60000), 'hint': ('train_hint.py', 6000), 'refine': ('train_refiner.py', 4000)}


def main():
    while True:
        for name, spec in experiments(LIST):
            kind, _, extra = spec.partition(':')
            if kind == 'cache':
                arguments = shlex.split(extra)
                path = ROOT / arguments[arguments.index('--out') + 1] / 'done.npy'
                if not (path.exists() and np.load(path).all()):
                    log = LOGS / f'{name}.log'
                    if run(['cache_base.py', *arguments], log) or not (path.exists() and np.load(path).all()):
                        raise SystemExit(f'Cache generation failed. See {log}')
            elif not scored(OUT, name):
                print(f'{name}: {kind}', flush=True)
                if kind == 'eval':
                    source = extra
                else:
                    script, steps = SCRIPTS[kind]
                    arguments = f'{SHARED} {extra}' if kind == 'train' else extra
                    source = train(script, arguments, Path('runs/audited/hint') / name, LOGS / f'{name}.log', steps)
                score(OUT, LOGS / f'val_{name}.log', models=f'{name}={source}')
                break
        else:
            return


if __name__ == '__main__':
    main()

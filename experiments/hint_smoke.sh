#!/usr/bin/env bash
# Run short GPU training and inference checks with downloaded SEVIR data and a populated cache.
set -euo pipefail
cd "$(dirname "$0")/.."
S=${1:-runs/hint_smoke}
PYTHON=${PYTHON:-python}
export PYTHONUTF8=1

"$PYTHON" train.py --run "$S/flowcast" --widths 8,16 --depths 1,1 --steps 1 --batch 1 --workers 0 --val-events 1
"$PYTHON" train.py --run "$S/fc_hint" --init-from "$S/flowcast/best.pt" --batch 1 --steps 1 --warmup 0 \
  --loss wmse:1,ftversky:1 --hints --val-events 1 --workers 0
"$PYTHON" train.py --run "$S/fc_hint" --resume --batch 1 --steps 2 --warmup 0 --val-events 1 --workers 0
"$PYTHON" train_hint.py --run "$S/hinttex" --arch hinttex --steps 2 --batch 1 --workers 0 \
  --widths 8,8,16,16 --smooth 4 --corr-smooth 8 --feather 10 --tex-gain-only
"$PYTHON" train_hint.py --run "$S/hintdiff" --arch hintdiff --steps 2 --batch 1 --workers 0 \
  --widths 8,8,16,16 --sample-steps 2
"$PYTHON" train_hint.py --run "$S/diff_nohint" --arch hintdiff --steps 2 --batch 1 --workers 0 \
  --widths 8,8,16,16 --sample-steps 2 --no-hints
"$PYTHON" train_refiner.py --run "$S/gan_hint" --base earthformer-pretrained --cache data/cache/ef \
  --hints --tversky 1 --steps 2 --batch 1 --d-warmup 1 --warmup 0 --workers 0 --d-steps 1
"$PYTHON" evaluate.py --split val --methods= --limit 1 --out "$S/eval" --vram-gb 5 \
  --models "fc_hint=$S/fc_hint/last.pt,hinttex=$S/hinttex/last.pt,hintdiff=$S/hintdiff/last.pt,diff_nohint=$S/diff_nohint/last.pt,gan_hint=$S/gan_hint/last.pt"

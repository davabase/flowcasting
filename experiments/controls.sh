#!/usr/bin/env bash
# Controls for the three study tracks (see report/audit.md, "Second audit"). Run from the repository root after
# fit_qmap.py; one GPU job at a time. Scores go to results/compare/{val,test} and results/frontier/{val,test}.
# Steps 2 and 3 train new models and run only with TRAIN=1; the reported results did not use them.
set -euo pipefail
PY=${PY:-python}
MODELS_VAL=results/compare/val
MODELS_TEST=results/compare/test

score() {   # name source
  $PY evaluate.py --split val --methods= --models "$1=$2" --out "$MODELS_VAL" --vram-gb 6
  $PY evaluate.py --split test --methods= --models "$1=$2" --out "$MODELS_TEST" --vram-gb 6
}

# 1. Training-free texture injection and quantile mapping (one pass per split, all gains). The gain is chosen on
#    validation (compare_report.py) and scored on the test set.
$PY frontier.py --split val --out results/frontier/val
$PY frontier.py --split test --out results/frontier/test
score ef_qmap "qmap:results/calibration/ef_qmap.npz|earthformer-pretrained"
# FlowCastNet never saw the validation events, so its map is fit on its validation forecasts (test scores only).
$PY fit_qmap.py --from-val --base runs/flowcast/best.pt --out results/calibration/fc_qmap.npz
$PY evaluate.py --split test --methods= --models "fc_qmap=qmap:results/calibration/fc_qmap.npz|runs/flowcast/best.pt"     --out "$MODELS_TEST" --vram-gb 6
# Case figures for report/overview.html: the same four test windows as the earlier study pages.
$PY misc/sharpen_figures.py --out results/compare/figures --models "FlowCastNet=runs/flowcast/best.pt,Earthformer=earthformer-pretrained,\
EF + focal Tversky=runs/audited_depth/sharp/ef_ftversky_deep/last.pt,EF + GAN refiner=runs/audited_depth/hint/ef_gan_nohint_deep/last.pt,\
EF + HintTex=runs/audited_depth/hint/ef_hinttex_d_deep/last.pt,EF + optical-flow detail=tex:1|earthformer-pretrained"

[ "${TRAIN:-0}" = 1 ] || exit 0

# 2. Track 2 with an Earthformer fine-tune that does not damage the control: the same 4,000 windows, learning rate
#    and losses as the *_deep runs, but 8 windows per optimizer step instead of 1 (500 steps instead of 4,000).
EF="--arch earthformer --init pretrained --checkpoint-level 0 --batch 1 --accum 8 --lr 5e-5 --warmup 25 --weight-decay 0
    --no-augment --workers 3 --steps 500 --val-events 155 --vram-gb 6.8 --duty 0.9 --log-every 25 --ckpt-every 100"
for recipe in "mse:mse:1" "ftversky:mse:1,ftversky:1"; do
  tag=${recipe%%:*}; loss=${recipe#*:}
  run=runs/controls/ef_${tag}_accum8
  $PY train.py $EF --loss "$loss" --run "$run" $( [ -f "$run/last.pt" ] && echo --resume )
  score "ef_${tag}_accum8" "$run/last.pt"
done

# 3. Track 3: the cached GAN refiner trained only on forecasts outside Earthformer's training period (2019 Jan-May).
run=runs/controls/ef_gan_nohint_2019
$PY train_refiner.py --base earthformer-pretrained --cache data/cache/ef --cache-periods 2019JanMay --tversky 1 \
    --steps 6000 --workers 3 --run "$run" $( [ -f "$run/last.pt" ] && echo --resume )
score ef_gan_nohint_2019 "$run/last.pt"

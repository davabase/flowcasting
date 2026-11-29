# SEVIR radar viewer

Install dependencies and open the interactive viewer in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe view_sevir.py
```

Choose an **Example** (0–1871), then select **Frames** such as `0,3,8`
or `0:12:2` and click **Apply selection**. Ranges exclude the stop index.
Alternatively, enter **N frames** and click **Show first N**.
**Save PNG** saves the current view into `renders/`.

The default dataset, `IN_vil`, contains 13 input radar frames per example.
Change **Dataset** to `OUT_vil` for the corresponding 12 future target frames.
Frame numbers are local to each dataset and start at zero. Colors show encoded
SEVIR values on a fixed 0–255 scale for radar, not rainfall in physical units.
Other available channels are printed at startup; their colors use the minimum
and maximum of the selected frames.

Render six frames, or export a specific selection without opening a window:

```powershell
.\.venv\Scripts\python.exe view_sevir.py --sample 10 -n 6
.\.venv\Scripts\python.exe view_sevir.py --sample 10 --frames 0,3,8,12 --output renders/example10.png
.\.venv\Scripts\python.exe view_sevir.py --dataset OUT_vil --sample 10 --frames 0:12 --output renders/targets10.png
```

Use `--file PATH` for another HDF5 file with datasets shaped
`(examples, height, width, frames)` and `--columns N` to change the grid layout.
Only selected frames are read into memory. The viewer limits grids to 64 frames.

# FlowCast: learning to simulate radar

FlowCast is a proof-of-concept neural radar simulator: given the last 13 VIL frames (65 minutes),
it predicts the next 12 frames (60 minutes) and can be rolled out autoregressively for hours.
It is scored against ground truth on the official SEVIR nowcast test set alongside persistence and
an optical-flow (DIS + semi-Lagrangian) baseline.

## Pysteps optical flow comparison

Install `requirements.txt`, then evaluate the open-source [pysteps](https://pysteps.github.io/)
baseline on the same official SEVIR test set:

```powershell
.\.venv\Scripts\python.exe evaluate.py --methods persistence,optical_flow,pysteps --device cpu
.\.venv\Scripts\python.exe build_report.py
```

Open `results/report/index.html`. Metrics are saved in `results/metrics.json` and
per-window scores in `results/per_sample_pysteps.npz`. Evaluation uses CUDA automatically
when available; `--device cpu` supports machines without CUDA. Use `--limit 8 --out results/smoke`
for a separate smoke run, so partial metrics do not replace full-test results.

The full-test results and method details are recorded in [report/pysteps.md](report/pysteps.md).

`Pysteps LK` uses pysteps 1.21.5 Lucas–Kanade motion on the last four observations
(the same three recent frame pairs as DIS), followed by deterministic semi-Lagrangian
extrapolation for all 12 leads. Linear interpolation, one midpoint iteration, zero
outside the grid, and rounded uint8 outputs make the settings explicit. It operates
directly on encoded VIL, without conversion to rain rate or a logarithmic transform.
This is an optical flow baseline, not the stochastic STEPS ensemble nowcast.
All methods share the original grid, targets, lead times, thresholds and scoring code.

To include trained models, append `flowcast,earthformer,earthformer_ft` to `--methods`
once their checkpoints are available, then regenerate the figures and report.
The report includes a baseline-only comparison when ML evaluation artifacts are absent.

## GPU model training and comparison

Completed test results are recorded in [report/model_comparison.md](report/model_comparison.md).
The [nowcasting audit](report/audit.md) describes the three experiment tracks, fixes and limitations of the historical scores.

With a CUDA-enabled PyTorch installation, train FlowCastNet from scratch and fine-tune
Earthformer using the downloaded training events. These commands use validation CSI-M
to select `best.pt`; the official test windows are evaluated only afterward.

```powershell
.\.venv\Scripts\python.exe train.py --run runs/flowcast --steps 20000 --batch 4 --workers 4 --vram-gb 10 --val-every 1000 --log-every 50 --ckpt-every 500
.\.venv\Scripts\python.exe train.py --run runs/earthformer_ft --arch earthformer --init pretrained --freeze-stem --no-augment --steps 8000 --batch 1 --lr 5e-5 --weight-decay 0 --workers 2 --vram-gb 6 --val-every 1000 --log-every 50 --ckpt-every 500
.\.venv\Scripts\python.exe evaluate.py --methods flowcast,earthformer,earthformer_ft --chunk 1
.\.venv\Scripts\python.exe make_figures.py --models "Earthformer=earthformer-pretrained,Earthformer FT=runs/earthformer_ft/best.pt,FlowCastNet=runs/flowcast/best.pt"
.\.venv\Scripts\python.exe build_report.py
```

The Earthformer initialization file must be at `data/pretrained/earthformer_sevir.pdparams`;
its URL is recorded in `flowcast/earthformer.py`. Install `requirements.txt` for its `einops`
dependency. The training seed defaults to 42, and run configs record the GPU and PyTorch
version. Checkpoints are replaced atomically; add `--resume` to continue an interrupted
run from `last.pt`. Existing baseline scores in `results/metrics.json` are preserved
when evaluating the models. VRAM caps are per process; adjust them to your GPU.

To resume both configured runs and then automatically evaluate, render figures, and
rebuild the report, run `python run_comparison.py`. It reads each run's existing
`config.json`, skips completed training schedules, and records its current stage in
`logs/comparison_status.json`. Per-stage output is in `logs/comparison_<stage>.log`.
Only one runner can run at a time. The computer must remain awake; rerun the same
command after an interruption to continue from the saved checkpoints.

## Sharpening and optical-flow hints

```powershell
python sharpen_queue.py
python hint_queue.py
```

The queues train recipes from `experiments/sharpen.txt` and `experiments/hints.txt` under
`runs/audited/`. They score the fixed local validation windows in `results/sharp_val`
and `results/hint_val`. The hint queue uses frozen Earthformer forecasts from
`data/cache/ef` and compares paired runs with and without the radar-derived channels.
Use `evaluate.py --split val` for standalone validation and `--split test` for the
official test set. When using `--limit`, supply a separate `--out` directory.

## Comparing the three tracks

The pretrained Earthformer was trained on SEVIR events before 2019, which includes 131 of the
155 local validation events. Compare anything against it on the official test set, or on the
24 validation events from 2019. `evaluate.py` saves hit, miss and false-alarm counts for every
window, so `compare_report.py` can rescore any subset and resample whole storm events for 95%
intervals without rerunning a model.

```powershell
python fit_qmap.py                       # per-lead quantile map for Earthformer, from 2019 cache rows
bash experiments/controls.sh             # texture frontier, quantile map, batch-8 fine-tunes, 2019-only GAN
python compare_report.py                 # results/compare/summary.md and summary.json
python build_overview.py                 # report/overview.html: all three tracks on one page
```

`controls.sh` expects the study checkpoints to have been scored into `results/compare/val` and
`results/compare/test` with `evaluate.py --out`. `frontier.py` scores Earthformer plus a constant
gain times the advected radar detail (HintTex without training) and records, for each lead and
wavelength, how well the advected radar and Earthformer still correlate with the observations.
Model sources also accept `qmap:<table>|<base>` (quantile-mapped base) and `tex:<gain>|<base>`
(base plus advected detail). `train.py --accum N` accumulates N micro-batches per optimizer step,
and `--cache-periods 2019JanMay` restricts cached refiner training to forecasts Earthformer did
not see during its own training.

## Pipeline

```powershell
python download_sevir_test.py                  # official test set: 1,872 windows, Jun-Nov 2019 (5 GB)
python download_sevir_train.py --budget-gb 40  # raw VIL training events (resumable byte-range fetch)
bash train_supervised.sh --run runs/flowcast --steps 20000 --duty 0.75 --vram-gb 2.5
python evaluate.py                             # metrics for persistence, optical flow and FlowCastNet
python rollout.py                              # 3-hour autoregressive simulation on held-out events
python make_figures.py                         # figures and animations in results/figures
python build_report.py                         # self-contained report in results/report
```

**Training data.** `download_sevir_train.py` reads the SEVIR catalog and selects every storm event plus a
random sample of "random" events dated before 2019-06-01, so nothing overlaps the test period. The raw
SEVIR VIL files store an uncompressed, contiguous `(N, 384, 384, 49)` uint8 array, so each 4-hour event is
fetched with a single HTTP range request instead of downloading whole 10-17 GB files. Events are written
time-first to `data/sevir/vil_train/events.npy` with a manifest (`events.csv`) and an event-level
train/validation split.

**Model.** `flowcast/model.py` is a ConvNeXt U-Net in a 4x space-to-depth latent space. For every lead time it
predicts a displacement field, which advects the latest frame (a learned semi-Lagrangian step), and an
intensity residual for growth and decay. Both heads start at zero, so the untrained model is exactly persistence.

**Shared GPU.** `train.py` caps its own VRAM (`--vram-gb`), can throttle itself (`--duty`), and checkpoints
every `--ckpt-every` steps; `train_supervised.sh` resumes automatically if another process's memory spike
kills a step.

**Metrics.** CSI/POD/SUCC/BIAS are computed from hits, misses and false alarms summed over the whole test set
at the SEVIR thresholds 16, 74, 133, 160, 181 and 219 (CSI-M is their mean), plus max-pooled CSI at 4 and 16 km
and MSE/MAE on 0-1 scaled VIL. These follow the Earthformer convention, so the published numbers are comparable.

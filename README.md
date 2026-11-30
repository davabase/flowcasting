# FlowCast: Optical Flow + Machine Learning for Radar Nowcasting

Predicts the next **60 minutes** of weather radar using the past **65 minutes** data on the SEVIR benchmark
([Veillette et al., NeurIPS 2020](https://github.com/MIT-AI-Accelerator/neurips-2020-sevir)).
We built in parallel a GPU-accelerated **optical-flow** forecaster and **machine-learning** models to predict radar maps
(each covering **384 × 384 km**, one pixel per **1 km × 1 km**), then diagnosed where each one fails, and found that our
best forecasts come from **merging the two ideas**.

| Best accuracy | Most realistic detail | Optical flow: GPU (CUDA) vs CPU | Evaluated on |
| :---: | :---: | :---: | :---: |
| **0.4500 CSI-M**<br>+0.0035 over Earthformer | **60% of real radar detail**<br>Earthformer + HintTex | **44× faster on the GPU**<br>9.3 ms vs 410 ms per forecast · 8.4× more forecasts per second | **1,872 test forecasts**<br>624 radar events, Jun–Nov 2019 |

![Observed radar, optical flow, Earthformer and the merged forecast for the same storm](report/assets/hybrid_storm_a.gif)

*Storm A (30 Aug 2019): 65 min observed → 60 min forecast. Each panel is one 384 × 384 km radar map at 1 km per pixel.
**Optical flow** stays sharp but drifts off target.
**Earthformer (ML)** ([Gao et al., NeurIPS 2022](https://arxiv.org/abs/2207.05833)) tracks where the storm goes but blurs its detail. **Merged (Earthformer + HintTex)**, our most
realistic merge, keeps the ML layout and adds real optical-flow detail on top.*

![The same storm forecast by every method at 15, 30 and 60 minutes ahead, with a zoom on the strongest storm](report/assets/all_methods_storm_a.png)

*Side by side comparision of different methods we tested. Rows are 15, 30 and 60 minutes ahead, then a 128 km zoom on the
strongest storm at 60 minutes (dashed box). Optical flow keeps real detail but drifts; FlowCastNet, Earthformer and
the focal Tversky fine-tune blur it away; the GAN refiner, HintTex and the optical-flow detail (added at full strength,
no training) bring detail back on top of Earthformer.*

[Why merge](#why-merge) · [What we built](#what-we-built) · [Results](#results) · [Key findings](#key-findings) ·
[CPU vs CUDA](#cpu-vs-cuda-optical-flow) · [What's next](#whats-next) · [Metrics](#metrics) · [Run it](#run-it)

---

## Why merge

| | Optical flow (classical, no training) | Machine learning |
|---|---|---|
| **How it works** | Extrapolate the latest radar frame along measured pixel motion | Learn 60-min storm evolution from past SEVIR events (5,146 for FlowCastNet) |
| **Strength** | Keeps real radar sharpness; best on small, local rain cores in the first 15 min | Captures position, growth and decay of large storm bands over the whole hour |
| **Weakness** | Local rain cores form and fade within ~30 min, so advected detail lands in the wrong place | Averages uncertain futures into a blur (only 0.8–5.6% of fine detail remains at 60 min) |
| **Test CSI-M** | 0.3835 | 0.3878 (FlowCastNet, ours) · 0.4465 (Earthformer, pretrained) |

**Large storms are predictable; small cells are not.** Every radar map mixes two kinds of features.
**Storm systems** are broad bands of rain, tens to hundreds of km across, that can last for hours.
**Storm cells** are the compact rain cores inside them, under about 20 km across, that usually form and fade
within half an hour. Below is one such radar map, which is built up from its storm systems down to its smallest cells:

![The same radar map keeping only storm systems, then adding storm cells and small storm cells, next to the real map](report/assets/storm_scales.png)

Splitting every test forecast into those sizes reveals each method's advantages and disadvantages over the hour.
The chart shows how closely each forecast matches the observed radar at each size, from 1 (an exact match)
to 0 (no better than a random guess):

![Correlation with the observed radar by lead time, for small cells, cells and storm systems](report/assets/who_knows_what.png)

*Optical flow (orange) is better at predicting small storm cells in the first 15 minutes. Machine learning (blue)
is better at storm systems and at everything further ahead. The merged forecast therefore takes the best of both worlds by combining the overall
storm layout from machine learning with optical-flow detail on top.*

---

## What we built

1. **Optical flow: CPU and native CUDA.**
   OpenCV DIS motion ([Kroeger et al., ECCV 2016](https://arxiv.org/abs/1603.03590)) over 10-, 15- and
   30-minute gaps, weighted by reliability, then semi-Lagrangian advection of the latest frame with damped
   growth/decay and multiscale detail. No training. Our [native CUDA port](flowcasting_cuda/README.md)
   matches CPU accuracy with **44× lower latency** and **8.4× higher throughput**; see
   [CPU vs CUDA optical flow](#cpu-vs-cuda-optical-flow).

2. **Machine learning: FlowCastNet and Earthformer.**
   - **FlowCastNet (ours):** a ConvNeXt U-Net trained from scratch on 5,146 SEVIR events. It predicts a
     motion field that moves the last frame, plus a growth/decay correction.
   - **Earthformer (baseline):** a pretrained space-time transformer
     ([Gao et al., NeurIPS 2022](https://arxiv.org/abs/2207.05833)).
   - **Sharpening losses:** to fight MSE blur we fine-tuned both models with **focal Tversky**
     ([Abraham & Khan, ISBI 2019](https://arxiv.org/abs/1810.07842); rewards
     overlap with storm areas at every intensity and penalizes missed storms more than false alarms), and
     Earthformer also with a **GAN** loss. A free **intensity calibration** is the control for both.

   ![FlowCastNet forecast decomposition: observed radar and motion, advection, growth/decay residual, final prediction and ground truth](report/assets/flowcastnet_anatomy.png)

3. **Three ways to merge optical flow and ML.**
   - **Input hints:** optical-flow motion, advected radar and orientation maps as extra input channels for FlowCastNet.
   - **HintTex (learned merge):** a small network on top of frozen Earthformer that learns, region by region,
     how much advected radar detail to add. A GAN refiner on the same base is the comparison.
   - **Fixed-dose merge (no training):** Earthformer plus a validation-chosen fraction of the advected
     radar's fine detail (scales below ~16 km).

---

## Results

Scored on the **official SEVIR test set**: 1,872 forecasts from 624 radar events (June–November 2019) that
was left out of model training. Brackets are 95% intervals from 4,000 bootstrap draws that resample whole events.

![Accuracy against sharpness for optical flow, FlowCastNet, Earthformer and the two Earthformer merges](report/assets/skill_vs_detail.png)

*How to read it: higher is more accurate, further right is sharper. Earthformer is accurate but blurry; optical
flow is sharp but less accurate. Adding a quarter of the optical-flow detail to Earthformer makes it both more
accurate and five times sharper (0.4500 with intensity calibration). Adding the detail at full strength
(HintTex) makes it far sharper for a small loss in accuracy. Every other forecast is in the table below.*

| Forecast | Type | CSI-M ↑ | 60-min CSI-M ↑ | FSS-133 (17 km) ↑ | Fine detail (60 min) |
|---|---|---:|---:|---:|---:|
| Persistence (repeat the last frame) | baseline | 0.2654 | 0.1707 | 0.6045 | 110% |
| Optical flow (CPU; CUDA matches) | optical flow | 0.3835 | 0.2546 | 0.7713 | 88% |
| FlowCastNet (ours) | ML | 0.3878 | 0.2450 | 0.7749 | 5.6% |
| FlowCastNet + focal Tversky | ML | 0.4189 | 0.2704 | 0.7787 | 5.1% |
| Earthformer (pretrained) | ML | 0.4465 | 0.3099 | 0.8056 | 0.8% |
| Earthformer + focal Tversky | ML | 0.4424 | 0.2880 | 0.7996 | 1.5% |
| Earthformer + intensity calibration (no training) | ML | 0.4482 | **0.3363** | 0.8022 | 1.4% |
| Earthformer + GAN refiner | merged | 0.4363 | 0.3186 | 0.8139 | 48% |
| **Earthformer + HintTex** | **merged** | 0.4358 | 0.3064 | **0.8289** | 60% |
| Earthformer + 0.25 × optical-flow detail (no training) | merged | 0.4490 | 0.3094 | 0.8098 | 4.4% |
| **Earthformer + intensity calibration + 0.25 × optical-flow detail** | **merged** | **0.4500** | 0.3357 | 0.8052 | 5.0% |

---

## Key findings

**What worked**

- **Merging beats the strongest single model.** Adding 0.25 × the optical-flow detail to Earthformer,
  with no training, gives **+0.0025 CSI-M** [+0.0020, +0.0031] and 5× more fine detail. With free
  intensity calibration it reaches **0.4500**, the best score in the study (+0.0035 [+0.0016, +0.0053] over Earthformer).
- **HintTex gives the most realistic forecasts.** It restores **60%** of real fine detail (Earthformer: 0.8%),
  has the best neighbourhood skill (**FSS 0.806 → 0.829**), and beats the fixed-dose merge at about the
  same sharpness by **+0.0035** [+0.0024, +0.0046]. Full-strength detail still costs 0.011 pixel-wise CSI-M,
  because small cells have moved on by 60 minutes.
- **Focal Tversky and hints lift FlowCastNet.** The focal Tversky fine-tune adds **+0.031 CSI-M**; about 78%
  of that is intensity calibration, which a free calibration step also gives (+0.024), and the remaining
  **+0.0069** [+0.0052, +0.0089] comes from the fine-tune itself. Optical-flow hints add a small,
  seed-consistent **+0.0016** [+0.0011, +0.0020].

**What didn't, and how the audit caught it**

- **Fine-tuning Earthformer didn't beat it.** Our batch-1 MSE fine-tune lowered CSI-M by 0.034; focal
  Tversky recovered to 0.4424, still below the untouched model, and the GAN loss added nothing (−0.0002).
- **Radar-derived hints add little to deep models.** As GAN-refiner inputs they cost 0.0011, because the
  network already sees the radar frames the hints are computed from.
- **A validation leak, caught and fixed.** Earthformer's pretraining included 131 of our 155 validation
  events, which inflated its lead over FlowCastNet from **+0.059** [+0.055, +0.063] to +0.088. Every result
  above therefore comes from the test set. Earthformer's lead also reflects its far larger pretraining
  compute, and FlowCastNet is slightly ahead at +5 minutes.
- **How much to trust small differences.** The texture dose was chosen on validation (all 155 events). Choosing
  it on only the 24 clean 2019 validation events picks 0.5 instead of 0.25, which gives +0.0008
  [−0.0001, +0.0018]; neither dose hurt. The other recipes come from earlier exploratory rounds that also
  looked at test scores, so treat differences of a few thousandths between them with care. Full details in
  [report/audit.md](report/audit.md#second-audit-29-november-2026).

---

## CPU vs CUDA optical flow

The native CUDA implementation moves motion estimation, confidence weighting, history alignment,
growth/decay, filtering and advection onto the GPU. The CPU version uses Python, NumPy and OpenCV DIS.
Both use the selected multi-gap settings and were evaluated on the same **1,872 official test windows**.

| Implementation | CSI-M ↑ | CSI ≥ 133 ↑ | CSI ≥ 219 ↑ | MSE ×10⁻³ ↓ |
|---|---:|---:|---:|---:|
| CPU (Python / OpenCV) | 0.38343 | 0.35121 | 0.13942 | 5.75543 |
| CUDA | 0.38309 | 0.35054 | 0.13828 | 5.74234 |

| Implementation | Single-window mean | Batch mean per window | Batch throughput |
|---|---:|---:|---:|
| CPU (Python / OpenCV) | 410.23 ms | 77.44 ms | 12.91 windows/s |
| CUDA | 9.26 ms | 9.20 ms | 108.65 windows/s |

CUDA gives **44.3× lower single-window latency** and **8.4× higher batch throughput** on the measured
machine: RTX 5060 Ti, Intel Core i9-12900K, Windows, CUDA 13.1, OpenCV 5.0.0 (November 18, 2026).

<details>
<summary>Timing protocol and hardware</summary>

Warm timing uses 32 fixed test windows with three repeats, with input uploads, forecast/motion downloads
and synchronization included. Disk reads, scoring and initial setup are excluded. Batch calls contain
eight windows; CPU uses eight workers with one OpenCV thread each, while CUDA processes windows
sequentially and parallelizes motion pairs, patches and pixels.

</details>

![CPU and CUDA single-window latency, batch computation time and forecast CSI-M by lead time](report/assets/cpu_cuda_performance.png)

The parallel CUDA DIS solver produces different local forecasts from OpenCV DIS. Aggregate CSI-M is
slightly lower and MSE slightly lower in this run; these are point estimates without confidence intervals.
See [the measured comparison](report/optical_flow_cuda.md) for output differences and timing details,
and [the CUDA guide](flowcasting_cuda/README.md) for build and benchmark commands.

---

## What's next

- **Lead- and scale-dependent texture gain:** fade the optical-flow detail with lead time and wavelength,
  following the measured correlation curves, instead of a fixed 0.25 dose.
- **Hints with genuinely new signal:** SEVIR's **GOES infrared** (cooling cloud tops) and **GLM lightning**
  (lightning jumps) often change *before* storms intensify on radar, which radar-derived hints cannot see.
- **Leak-free selection split:** tune anything involving pretrained models only on events after
  1 January 2019, outside Earthformer's training data.

---

## Metrics

<details>
<summary>Metric definitions (VIL, vertically integrated liquid, encoded 0–255; higher means a heavier storm)</summary>

| Metric | What it measures | Better |
|---|---|---|
| **CSI-M** | Pixel overlap, Hits / (Hits + Misses + False alarms), counted over all test forecasts and averaged over six VIL thresholds (16, 74, 133, 160, 181, 219). The standard SEVIR score. | Higher |
| **60-min CSI-M** | The same score on the final (+60 min) forecast frame only. | Higher |
| **FSS-133 (17 km)** | Fractions Skill Score ([Roberts & Lean, 2008](https://doi.org/10.1175/2007MWR2123.1)) for heavy rain (VIL ≥ 133) in a 17 × 17 km window, so a storm a few km off is not counted as a total miss. | Higher |
| **Fine detail** | 4–16 km spectral power at 60 min as a share of observed radar (~1% is a blur, 100% looks like radar). It also counts artefacts, so read it with CSI-M. | ~100% |
| **Frequency bias** | Forecast storm area over observed storm area above a threshold. MSE-trained models fall far below 1 on severe cores. | 1.0 |
| **Intensity calibration** | Not a metric but a control: a zero-training, per-lead-time remapping of forecast intensities so their distribution matches real radar (quantile mapping). It cannot move storms, so it separates calibration from spatial skill. | — |

</details>

<details>
<summary>More visuals: all methods on four test storms</summary>

Each animation shows 65 minutes of observed radar followed by 60 minutes of forecasts from Earthformer,
fine-tuned Earthformer, FlowCastNet, CPU and CUDA optical flow, and pySTEPS LK. The three strongest cases
were selected by observed heavy-echo coverage, with distinct events; the moderate case was sampled at random.

**Storm A · August 30, 2019 · test window #302**

![Storm A: observed radar and forecasts from all methods](report/assets/storm_a.gif)

**Storm B · August 8, 2019 · test window #1852**

![Storm B: observed radar and forecasts from all methods](report/assets/storm_b.gif)

**Storm C · September 28, 2019 · test window #908**

![Storm C: observed radar and forecasts from all methods](report/assets/storm_c.gif)

**Moderate event · November 28, 2019 · test window #1591**

![Moderate event: observed radar and forecasts from all methods](report/assets/storm_moderate.gif)

</details>

---

## Run it

<details>
<summary><strong>1. Setup and SEVIR data</strong></summary>

Create and activate a virtual environment once; every command after this assumes it is active and
that you are in the repository root.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1                   # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python download_sevir_test.py                  # official test set: 1,872 windows, Jun-Nov 2019 (5 GB)
python download_sevir_train.py --budget-gb 40  # raw VIL training events (resumable byte-range fetch)
```

`download_sevir_train.py` selects every storm event plus a random sample of "random" events dated before
2019-06-01, so nothing overlaps the test period. Each 4-hour event is fetched with a single HTTP range request
instead of whole 10–17 GB files, and written time-first to `data/sevir/vil_train/events.npy` with a manifest
(`events.csv`) and an event-level train/validation split.

</details>

<details>
<summary><strong>2. Optical flow: CPU, CUDA and pySTEPS</strong></summary>

```powershell
python evaluate.py --methods persistence,optical_flow,pysteps --device cpu
python misc/build_report.py
```

Open `results/report/index.html`. Metrics are saved in `results/metrics.json` and per-window scores in
`results/per_sample_<method>.npz`. Evaluation uses CUDA when available; `--device cpu` works without it.
Use `--limit 8 --out results/smoke` for a separate smoke run, so partial metrics do not replace full-test
results. Evaluation records the resolved optical-flow configuration; `--optical-flow-config PATH.json`
overrides it (selected preset: `configs/optical_flow_v3.json`; details in [report/optical_flow.md](report/optical_flow.md)).

For the [native CUDA implementation](flowcasting_cuda/README.md), build with xmake, then run
`python benchmark_optical_flow_cuda.py` and `misc/build_report.py` ([measured comparison](report/optical_flow_cuda.md);
32 fixed test windows × 3 repeats, transfers included, RTX 5060 Ti + Core i9-12900K, CUDA 13.1, OpenCV 5.0.0).

`Pysteps LK` ([details](report/pysteps.md)) is the external baseline: [pysteps](https://pysteps.github.io/) 1.21.5 Lucas–Kanade motion on the
last four observations and deterministic semi-Lagrangian extrapolation directly on encoded VIL. It is an
optical-flow baseline, not the stochastic STEPS ensemble.

</details>

<details>
<summary><strong>3. Train and evaluate the ML models</strong></summary>

```powershell
python train.py --run runs/flowcast --steps 20000 --batch 4 --workers 4 --vram-gb 10 --val-every 1000 --log-every 50 --ckpt-every 500
python train.py --run runs/earthformer_ft --arch earthformer --init pretrained --freeze-stem --no-augment --steps 8000 --batch 1 --lr 5e-5 --weight-decay 0 --workers 2 --vram-gb 6 --val-every 1000 --log-every 50 --ckpt-every 500
python evaluate.py --methods flowcast,earthformer,earthformer_ft --chunk 1
python misc/make_figures.py --models "Earthformer=earthformer-pretrained,Earthformer FT=runs/earthformer_ft/best.pt,FlowCastNet=runs/flowcast/best.pt"
python misc/build_report.py
```

Validation CSI-M selects `best.pt`; the test set is evaluated only afterward. The Earthformer fine-tune above
(batch 1, learning rate 5e-5) lowers test CSI-M rather than raising it (see [Key findings](#key-findings));
`--accum N` accumulates N micro-batches per optimizer step. Put the Earthformer weights at
`data/pretrained/earthformer_sevir.pdparams` (URL in `flowcast/earthformer.py`). `--resume` continues from
`last.pt`; `--vram-gb` and `--duty` cap and throttle GPU use; `train_supervised.sh` resumes after a crash;
`python run_comparison.py` runs training, evaluation, figures and the report end to end;
`python misc/make_figures.py --cuda --readme-assets --models "..."` refreshes the storm animations; and
`python rollout.py` runs 3-hour autoregressive rollouts.

</details>

<details>
<summary><strong>4. Sharpening, hints, calibration and the README figures</strong></summary>

```powershell
python sharpen_queue.py      # loss study: recipes in experiments/sharpen.txt
python hint_queue.py         # hint study: recipes in experiments/hints.txt

python fit_qmap.py                                   # Earthformer intensity calibration, from its 2019 forecasts
python fit_qmap.py --from-val --base runs/flowcast/best.pt --out results/calibration/fc_qmap.npz   # FlowCastNet's
python frontier.py --split val --out results/frontier/val     # choose the optical-flow detail dose
python frontier.py --split test --out results/frontier/test
python misc/compare_report.py                        # results/compare/summary.md and summary.json
python misc/build_overview.py                        # report/overview.html: interactive one-page overview
python misc/readme_figures.py --gif                  # the charts and animation in this README
```

The queues train under `runs/audited/` and score the local validation windows in `results/sharp_val` and
`results/hint_val`. The hint queue uses frozen Earthformer forecasts cached by `cache_base.py` in `data/cache/ef`;
`--cache-periods 2019JanMay` restricts refiner training to forecasts outside Earthformer's own training data.
The comparison scripts expect the study checkpoints scored into `results/compare/val` and `results/compare/test`
with `evaluate.py --out`; `evaluate.py` saves per-window hit, miss and false-alarm counts, so `misc/compare_report.py`
can rescore any subset and resample whole events without rerunning a model. Model sources also accept
`qmap:<table>|<base>` (calibrated base) and `tex:<gain>|<base>` (base plus optical-flow detail). `experiments/controls.sh` records every command, with two optional
training controls behind `TRAIN=1` that were not part of the reported results.

</details>

<details>
<summary><strong>5. Interactive radar viewer</strong></summary>

```powershell
python view_sevir.py
python view_sevir.py --sample 10 -n 6
python view_sevir.py --sample 10 --frames 0,3,8,12 --output renders/example10.png
python view_sevir.py --dataset OUT_vil --sample 10 --frames 0:12 --output renders/targets10.png
```

Choose an **Example** (0–1871), then select **Frames** such as `0,3,8` or `0:12:2` and click **Apply selection**
(ranges exclude the stop index), or enter **N frames** and click **Show first N**. **Save PNG** saves the view into
`renders/`. `IN_vil` holds the 13 input frames and `OUT_vil` the 12 target frames, on a fixed 0–255 VIL scale.
`--file PATH` opens another HDF5 file shaped `(examples, height, width, frames)`, `--columns N` changes the grid,
and grids are limited to 64 frames.

</details>

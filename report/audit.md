# Radar nowcasting audit

## 1. FlowCastNet and Earthformer

The downloaded data contain 5,146 usable local training events, 155 local validation events (465 fixed windows), and 1,872 official test windows. The event IDs are disjoint across the three groups. Each forecast uses 13 observed VIL frames and predicts 12 future frames on the 384 by 384 grid. The evaluator pools contingency counts across leads before computing CSI-M, matching Earthformer's mode 0. FlowCast clips forecasts to the encoded VIL range before scoring. [Earthformer SEVIR configuration](https://github.com/amazon-science/earth-forecasting-transformer/blob/main/scripts/cuboid_transformer/sevir/earthformer_sevir_v1.yaml)

The checked-in comparison records CSI-M of 0.3966 for FlowCastNet, 0.4469 for pretrained Earthformer, and 0.4279 for fine-tuned Earthformer. The current workspace holds a different fine-tuned checkpoint at step 8,000. The historical report records selection at step 1,000. The results also compare a locally trained FlowCastNet with an externally pretrained Earthformer, so they measure the performance of those runs. The updated evaluator records checkpoint hashes, the split, the window limit, and the runtime for new scores. [Historical model comparison](model_comparison.md)

The historical Earthformer fine-tune inherited the FlowCastNet intensity-weighted MSE plus MAE objective. New Earthformer runs default to plain MSE. FlowCastNet retains its intensity-weighted objective and advection and smoothness terms. Legacy resumes infer the saved objective.

## 2. Sharpening losses and GAN

When several different storm positions are plausible, MSE favors their conditional mean. Averaging across positions weakens the peaks and blurs the edges. In the historical sharpening study, the Earthformer MSE fine-tune scored 0.4123 CSI-M. Focal Tversky recovered it to 0.4434, while retaining about 1.4% of observed 4–16 km power at 60 minutes. The Tversky-aware GAN brought that power to about 35% at 0.4432 CSI-M. The spectrum measures power across scales and also counts artificial texture, such as the repeated patterns visible in some GAN forecasts.

The soft threshold losses now give dry pixels exactly zero echo area. During generator updates, the discriminator's spectral-normalization state stays fixed. The discriminator receives forecasts in the same VIL range used at evaluation. The refiner skips generator backpropagation during discriminator warmup and starts the generator's EMA schedule when its first update occurs. The effective-resolution metric now reports the last wavelength bin meeting the half-power criterion.

## 3. Optical-flow hints

DIS estimates apparent echo displacement from the last four observed radar frames. The network gets the displacement, the advected last observation at each forecast lead, the valid-coverage mask, and structure-tensor features. These are radar-derived quantities. The available inputs contain no measured wind.

Cached refiners were trained against clipped, rounded base forecasts and inferred against raw base outputs. Inference now uses the cache's encoding for those checkpoints. New caches fingerprint the base weights and record event IDs, and cache resume keeps existing row assignments. The 10,416 legacy cache rows all map to local training events. The legacy cache predates the source fingerprint. Cached controls now skip the hint computation and the new ablations use the same sample seed, recipe and shared initial weights. A hinted FlowCastNet can resume directly from its own checkpoint. HintTex's oriented-energy gradient enters through the transported-texture branch. Its shared features and independent correction head can still affect fine-scale power.

The saved FlowCastNet runs went from 0.4179 to 0.4209 CSI-M with hints, while the GAN pair stayed effectively tied at 0.4392 and 0.4391. Flow matching retained more 60-minute power with hints (39% to 55%) while CSI-M fell from 0.4006 to 0.3930. The hinted flow-matching job was resumed and used a different number of workers. The historical figures and scores are exploratory, because the official test set was inspected while variants were being developed.

## Reproducing the corrected workflow

```powershell
python sharpen_queue.py
python hint_queue.py
```

The queues write new checkpoints under `runs/audited/` and validation scores under `results/sharp_val` and `results/hint_val`. Each fine-tune in a study is compared at its specified training budget. The local validation split holds out events from local training. Of its 155 events, 131 fall within Earthformer's pretraining period, and the remaining 24 fall within Earthformer's original model-selection period. The current official test set was already used during development. A new unseen period would be needed to confirm generalization after model selection.

The repository includes a short GPU smoke test at `experiments/hint_smoke.sh`. The historical reports can be rebuilt with `python misc/build_sharp_report.py` and `python misc/build_sharp_report.py --study hint` when their saved scores and figures are present.

## Second audit (29 November 2026)

The first audit selected and reported on the local validation split. This pass rescored every study checkpoint on the official test set (1,872 windows, 624 events) and on validation, with hit, miss and false-alarm counts saved per window. Every interval below resamples whole SEVIR events (4,000 draws). Full tables are in `results/compare/summary.md` and the page in `report/overview.html` (`python misc/compare_report.py && python misc/build_overview.py`).

**Validation leak.** Earthformer's SEVIR training split ends on 1 January 2019, and 131 of the 155 local validation events precede it. On those events Earthformer beats FlowCastNet by +0.094 CSI-M [+0.086, +0.101]; on the 24 validation events from 2019 the gap is +0.047 [+0.035, +0.052], and on the test set +0.059 [+0.055, +0.063]. Validation scores for anything built on the pretrained Earthformer are inflated; use the test set or the 2019 validation events. The cached Earthformer forecasts used to train the refiners have the same problem: 5,901 of 10,416 rows come from June to December 2018. `--cache-periods 2019JanMay` now excludes them.

**Track 2 control.** The batch-1 Earthformer MSE fine-tune loses 0.034 test CSI-M [−0.036, −0.032] against the untouched model, and its frequency bias at the 219 threshold falls from 0.61 to 0.18. Focal Tversky's +0.030 is measured from that damaged control and still ends 0.004 below the untouched model. On the test set the GAN term adds −0.0002 [−0.0005, +0.0001]; the +0.0018 on validation did not hold. A per-lead quantile map of Earthformer (`fit_qmap.py`, fitted on 2019 cache rows, no training) gives +0.0017 [+0.0001, +0.0032], and the focal Tversky fine-tune is 0.0057 below it. On FlowCastNet, the focal Tversky fine-tune gives +0.031, the largest gain in the study; a quantile map of the original FlowCastNet, fitted on its validation forecasts, gives +0.024 of that without training. Most of what focal Tversky buys is intensity recalibration. `train.py --accum` exists to rerun the Earthformer control with 8 windows per step on the same data; those runs (`experiments/controls.sh`, step 2) have not been run.

**Track 3.** Hints as FlowCastNet inputs give +0.0016 [+0.0011, +0.0020] (mean of three seeds), the same as on validation. As GAN refiner inputs they cost 0.0011 [−0.0020, −0.0002]. HintTex and the GAN refiner each lose about 0.010 CSI-M against Earthformer on the test set while raising fine-scale power at 60 minutes from 0.8% to 60% and 48%; the GAN refiner is better than Earthformer at 60 minutes (0.319 against 0.310). `frontier.py` scores Earthformer plus a constant gain times the same advected detail HintTex uses, with no training. At gain 1 it reaches 55% fine-scale power at 0.4323. HintTex has more fine-scale power (60%) and is still 0.0035 [+0.0024, +0.0046] higher, so its learned gain map earns something. The GAN refiner (48%) is about 0.001 above the curve interpolated at its own power. Choosing the gain on validation, without looking at the test set, picks 0.25 and gives test CSI-M +0.0025 [+0.0020, +0.0031] against Earthformer, with fine-scale power at 60 minutes rising from 0.8% to 4.4% and FSS-133 at 17 km from 0.806 to 0.810. On the quantile-mapped Earthformer the same gain gives +0.0035 [+0.0016, +0.0053]. Choosing on only the 24 validation events from 2019 picks 0.5, which gives +0.0008 [−0.0001, +0.0018]. Small constant gains add detail without costing skill; they are the only variants in this study that are both sharper than Earthformer and at least as skilful.

**What the spectra show.** Advected radar correlates with the future better than Earthformer only at short leads and small scales (0.65 against 0.39 for 6–12 km at 5 minutes); by 30 minutes it keeps almost nothing below 24 km. Earthformer loses power below about 40 km and the texture branch high-passes at about 16 km, so neither HintTex nor the constant-gain texture fills 16–40 km.

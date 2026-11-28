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

The repository includes a short GPU smoke test at `experiments/hint_smoke.sh`. The historical reports can be rebuilt with `python build_sharp_report.py` and `python build_sharp_report.py --study hint` when their saved scores and figures are present.

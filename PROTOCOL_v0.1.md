# P9 protocol v0.1 (DRAFT, written before any model was run on any data)
Date: 2026-12-06. Status: draft for critic review; no predictions exist.

## Question
Do rankings and robustness scores from synthetic-corruption benchmarks predict how chest X-ray classifiers behave under real cross-site shift, beyond what in-distribution (ID) accuracy already predicts?

## Units
- Models: public pretrained chest X-ray classifiers (torchxrayvision family, jfhealthcare, Stanford CheXpert baseline, open vision-language models used zero-shot). Target >= 15; below 12 the model-level analysis is labelled descriptive and model-by-dataset pairs are the unit with cluster bootstrap by model.
- Real shift: external datasets a model did not train on (NIH ChestX-ray14, OpenI, RSNA pneumonia; CheXpert and PadChest only if the author obtains access before predictions are produced). Each model has a home set (its training data); ID = home set test split, real shift = every non-training dataset.
- Tasks: findings with harmonised labels in every dataset used (decided by label mapping fixed before predictions, from torchxrayvision's default_pathologies; list written into v0.2 before predictions).
- Synthetic shift: a fixed corruption suite (noise, blur, JPEG, contrast, brightness, gamma, down-resolution, motion-like blur, sharpening) at three severities, applied to ID test images, specified in code and hashed before predictions.

## Estimands (primary)
E1. Real-shift score r_{m,d}: AUROC(model m, dataset d) macro over harmonised findings; effective robustness ER_{m,d} = probit-AUROC residual from the line fitted across models of ID AUROC vs shifted AUROC (Taori et al. style).
E2. Synthetic score s_m: mean relative AUROC retention under the suite; per-corruption scores secondary.
E3. Agreement: Kendall tau_b between s_m and ER_m (mean over real datasets), and the partial tau given ID AUROC. Per-corruption tau secondary.
## Decision rule (fixed in advance)
"Synthetic suite predicts real shift" if the lower bound of the 95% bootstrap interval of the partial tau exceeds 0.30; "does not predict" if the upper bound is below 0.30; otherwise inconclusive. Holm over the 3 predeclared dataset-level tests. Bootstrap: B=10000, resample test images paired across models, then models for the model-level interval; seed 9.
## Not claimed
Anything about clinical performance, causality, or other modalities. Label noise, prevalence shift and acquisition differences are not separated; this is an observation about benchmark rank agreement.
## Process
Protocol files are committed to a public repository BEFORE predictions are produced so that dates can be verified; amendments are new versions, never edits.

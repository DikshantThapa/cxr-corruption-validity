# P9 protocol v0.3 (DRAFT; becomes FROZEN only after gates G2/G4 pass and Codex review; no predictions exist)
Date: 2026-12-06. Supersedes v0.2 (kept). See ELIGIBILITY_MATRIX.md.

## Primary comparison (fixed now)
- Source: NIH ChestX-ray14, patient-disjoint split 70/10/20 (train/val/test) fixed by seed 9 and hashed.
- Findings: Cardiomegaly and Effusion (frontal views only). Primary endpoint = macro mean of the two finding-level AUROCs; finding-level results always shown.
- External targets, each its own replication with its own count table: OpenI, PadChest (frontal, labelled cardiomegaly/pleural effusion by the dataset's own labels), CheXpert if access granted (uncertain labels dropped; sensitivity: uncertain=positive).
- Panel A: 16 classifiers trained on NIH-train only, factorial: architecture {DenseNet-121, ResNet-50, ConvNeXt-T, ViT-S/16} x pretraining {ImageNet, none} x augmentation {standard, strong} (=16), one seed each; a second seed of the 4 ImageNet-standard cells is the noise check. Recipes (lr, epochs, input 224) frozen in code before training; checkpoint chosen by NIH-val AUROC.
- Panel B (replication, no training): single-source public checkpoints (xrv nih/pc/chex/mimic, jfhealthcare, Stanford baseline), each scored only on targets outside its training data. 'all'/512 models and zero-shot VLMs: descriptive only.

## Corruption suite (frozen in code, hashed before inference)
Applied to the NIH test split before model-specific resizing, in this order: geometry (none) -> intensity -> noise -> blur -> JPEG. Families x 3 severities: gaussian noise, poisson/speckle noise, gaussian blur, motion blur, JPEG quality, contrast, brightness, gamma, down-resolution (bilinear down then up), sharpening. Severity units and clipping to [0,255] in code. Corruption score s_m = mean absolute AUROC drop (clean minus corrupted) averaged over families and severities; per-family scores secondary.

## Selectors compared on each external target
S0: rank by clean NIH-test AUROC. S1: rank by clean NIH-test AUROC minus lambda * s_m, lambda fitted on DEVELOPMENT targets only (Panel B models on a dev target) and frozen; if no dev target exists, report S1 with lambda in {0.5,1,2} as a sensitivity grid, not as confirmatory.
Outcomes: (a) pairwise ordering accuracy vs true target AUROC order; (b) selection regret = best eligible target AUROC minus target AUROC of the selector's winner; (c) Kendall tau with target AUROC. Effective-robustness residuals secondary with leave-one-lineage-out.
Contrast of interest: ordering accuracy(S1) - ordering accuracy(S0) and regret(S0) - regret(S1).

## Inference
Patient-level bootstrap within each cohort, B=10000, seed 9, resampling clean/corrupted/target scores jointly for all models; lambda refit inside loop when estimated. Model-family-clustered interval reported separately (4 architecture families). Intervals describe these checkpoints, not future models or hospitals.

## Decision rules (set before inference; margin pending simulation)
Verdict 'corruption score adds information' if the lower bound of the ordering-accuracy gain exceeds delta on at least two independent external targets; 'adds none' if the upper bound is below delta on all; else inconclusive. delta (planned 0.05) must be justified by a simulation of the actual design (ties, family clustering, patient-level uncertainty) committed as v0.3b BEFORE inference. No Holm needed if one primary endpoint per target; cross-target statement is the stated conjunction.

## Gate conditions to freeze
G2: every target has >=100 positives and >=100 negatives for each primary finding; else drop that target (and say so). G4: >=2 independent targets remain. If only one remains the paper is scoped to one transfer and the verdict is descriptive.

## Outputs
Validity table (corruption family x target x finding: S0 vs S1 ordering accuracy, regret, uncertainty), recommended minimal corruption set only if selected on development data and confirmed on the untouched target, split manifests, checkpoint hashes, scoring code.

## Process
Public dated commit of v0.3 and the code before any training. Amendments are new files. Deviations listed in the paper.

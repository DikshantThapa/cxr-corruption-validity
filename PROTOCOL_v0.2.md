# P9 protocol v0.2 (DRAFT, supersedes v0.1; still no predictions, no model run on any data)
Date: 2026-12-06. Changes follow the Codex area-chair critique of v0.1 (see git history); v0.1 is kept unedited.

## Question (reframed as a model-selection problem)
When choosing between chest X-ray classifiers for an institution they were not trained on, does a synthetic-corruption score add information beyond clean source-validation AUROC? Measured by pairwise ordering accuracy and selection regret on genuinely external hospitals.

## Feasibility gate (must pass before any inference; written into v0.3)
G1. Eligibility matrix checkpoint x dataset x finding: training/tuning exposure, patient overlap, supported output, split, access.
G2. Endpoint crosswalk for candidate findings (start: cardiomegaly, pleural effusion): definition, uncertain/missing policy, view restriction, positive and negative counts per dataset.
G3. Dataset ancestry: RSNA pneumonia is drawn from NIH ChestX-ray14, so NIH->RSNA is not independent transfer and is excluded as a target. OpenI (Indiana) is independent of NIH. Models in the torchxrayvision "all" family saw OpenI, so OpenI is not external for them.
G4. At least two independent external targets with open or user-obtained access (OpenI plus at least one of CheXpert, PadChest). With one target only, the claim is scoped to that transfer and the paper is downgraded.

## Panels
Panel A (primary, controlled): I train a panel of >= 16 classifiers on ONE fixed source (candidate: NIH ChestX-ray14 patient-disjoint train/val/test), varying architecture (e.g. DenseNet-121, ResNet-50, ConvNeXt-T, ViT-S/16), pretraining (random, ImageNet), augmentation (none, standard, strong), input resolution, and seed. All share the source test split, so ID is well defined. Training on Kaggle/Colab GPU; recipes and seeds frozen in code before training.
Panel B (replication): public checkpoints (torchxrayvision single-source DenseNet-121 variants, jfhealthcare, Stanford CheXpert baseline). Each checkpoint scored only on targets it did not train on; mixed-source ("all") models and zero-shot VLMs are analysed separately and never pooled into the confirmatory comparison.

## Design
- One primary comparison fixed in v0.3: source, finding, external target(s), eligible panel. Other targets/findings are replications with their own panels; no averaging over whichever models remain.
- Splits: development sites/models for choosing any corruption subset or combination; held-out institution untouched until the frozen rule is scored.
- Corruptions: transform order, intensity units, clipping, resolution and whether corruption precedes model-specific resizing specified in code and hashed before inference. Families: noise, blur, JPEG, contrast/brightness/gamma, down-resolution, sharpening. Absolute AUROC change is primary; relative retention is a sensitivity analysis.
- Selectors compared on the held-out target: (S0) clean source AUROC alone; (S1) clean source AUROC + frozen corruption score. Outputs: pairwise ordering accuracy and selection regret (target AUROC lost by picking each rule's winner vs the best eligible model), with raw site AUROCs and rank agreement reported alongside.
- Probit effective-robustness residuals are secondary, with reference models and boundary handling stated and leave-one-lineage-out influence reported.
- Inference: bootstrap patients (all views, all models, clean/corrupted paired). Any fitted rule is refit inside the resampling loop. Model-level intervals describe these fixed checkpoints, not future model families or hospitals; a model-family-clustered interval is reported separately.
- Usefulness margin: the 0.30 Kendall threshold is dropped. The margin on ordering accuracy and regret is set from a simulation of the actual eligible design (ties, family clustering, patient-level score uncertainty) and written into v0.3 before inference.
- Primary output: validity table, corruption family x target x finding, with severity, eligible models and patients, S0 vs S1 agreement and uncertainty; minimal corruption set recommended only if chosen on development data and confirmed on the untouched institution.

## Not claimed
Clinical performance, causality, other modalities, generalisation to model families outside the panels. Label noise, prevalence, case mix and acquisition differences are not separated.

## Process
Public repository with dated commits of every protocol version before any predictions exist (the user decides when/where to publish). Amendments are new files, never edits.

## Known unknowns
Number of independent institutions obtainable; whether CheXpert/PadChest access is granted in time; GPU quota for >= 16 trainings; whether a 2026 paper already tests clean-only vs clean+corruption selection on held-out hospitals (full-text check pending; also check Cohen et al. 2020 "On the limits of cross-domain generalization in automated X-ray prediction", DeGrave et al. 2021, CheXphoto).

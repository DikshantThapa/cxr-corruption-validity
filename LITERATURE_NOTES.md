# P9 candidate: do synthetic-corruption robustness benchmarks predict real multi-site shift in medical imaging? (2026-12-06, from web search snippets only; full texts not read)

## Crowded (avoid as a method paper)
- MedFM-Robust (arXiv 2605.19027, MICCAI 2026): 40 perturbation types, 8 modalities, VLMs + MedSAM/SAM-Med2D. Reviewers/Pith: synthetic corruptions have no external check against real multi-site data.
- RobustMedSAM (arXiv 2604.09814), ultrasound corruption benchmark (MICCAI 2026 workshop), occlusion benchmark (arXiv 2604.11711), MediMeta-C (arXiv 2505.15425), MedMNIST-C (says medical validation lacking beyond histopathology).
- Low-field MRI: HalluGen (arXiv 2512.03345, CVPR 2026), ULF-Synth (2605.24625), "You Cannot Recover What Was Never Measured" (2609.36837: synthetic degradation optimistic vs real 64mT/3T pairs).
- Eval audits: "Metrics or Mirage?" colonoscopy polyp seg audit (2607.08203), MedSegBenchmarker (2608.29677), decision-aware uncertainty protocol (2610.21616).
- CXR: CXR-LT 2026 (2604.15555), MedCLIP shortcuts (2608.12086), label-free model selection (2608.25810).

## Gap (one search each, unconfirmed)
- No medical-imaging study found that measures rank correlation / effective robustness between synthetic corruption suites and REAL multi-site/scanner shift (Taori et al. 2020 style). Non-medical: Taori (NeurIPS 2020), BMVC 2021 (2107.12052), driving segmentation (2612.05740: ranks transfer, conformal coverage does not). Medical VQA: SURE-VQA (2411.19688) synthetic != real shift.

## Candidate design (not started)
- Inference-only. Public pretrained models (>=15), real shift = external-site evaluation (e.g. CXR: NIH, CheXpert, PadChest, RSNA; alt: Camelyon17-WILDS pathology), synthetic = MedMNIST-C / MedFM-Robust style corruptions on the in-distribution site.
- Predeclared protocol, paired bootstrap over images and over models, Kendall tau with CIs, effective robustness beyond ID accuracy, Holm.
- Risks: scooped, null result still informative, data access forms (CheXpert, PadChest), MIMIC credentialed (avoid).

## Extra checks 2026-12-06 (search snippets)
- Still no CXR study computing effective robustness or rank correlation between corruption robustness and external-site performance. Adjacent: Zech 2018 (PLOS Med, site signal), CheXphoto/CheXpedition (photo corruption vs institution shift look separate), arXiv 2007.05786 (internal > external), medRxiv 2026.01.25.26344809 (rankings reverse on external data, acquisition parameters), arXiv 2609.21763 (TB audit, 0.999 -> 0.629 external), DINOv3 study (label corruption reverses advantage).
- Data: NIH ChestX-ray14 open; OpenI (7,470 images, open, NLM); RSNA pneumonia / SIIM via Kaggle rules; CheXpert (Stanford AIMI) and PadChest (BIMCV) need user registration; VinDr-CXR PhysioNet credentialed (avoid); MIMIC credentialed (avoid).
- Models: torchxrayvision 1.5.7: densenet121-res224-{all,nih,pc,chex,rsna,mimic_nb,mimic_ch}, resnet50-res512-all, jfhealthcare, chexpert baseline (~10) + open VLMs (BiomedCLIP etc.) to reach >=15.

## Codex critic 2026-12-06
- Verdict: major redesign before inference (v0.1 confounds home population and target). v0.2 adopts model-selection framing, controlled Panel A (own trained models, one source), feasibility gates G1-G4. Check arXiv id: 2007.05786 is 'Generalization of Deep CNNs... Open-source Chest Radiographs', NOT Cohen et al. 2020 (arXiv 2002.02497 'On the limits of cross-domain generalization...').
- Scoop leads to read in full: 2026 label-free model-selection paper (2608.25810) and medRxiv 2026.01.25.26344809.

## 2026-12-06 scoop reads, venues, access
- 2608.25810 (Larrea, Mansilla, Ferrante): label-free model selection for CXR under inter-hospital shift (AURCC/SUDO), compares to held-out source accuracy baseline. NOT a corruption-benchmark study; use as related work and as extra comparator selector. medRxiv 2026.01.25.26344809: view-type (AP/PA) robustness, rankings reverse NIH vs RSNA; adjacent, not a scoop.
- Scientific Reports (nature.com/srep): IF 4.9 (2025), soundness-focused review, first decision aim within 45 days, APC GBP 2290 / USD 2850 on acceptance; full waiver only lowest-income countries; Nepal appears on Springer Nature 50% discount list (secondary source, not seen on 2026 primary page); discretionary waiver must be requested at submission.
- MICCAI 2027: full paper deadline 2027-02-25 23:59 PST (abstract/reviewer sign-up 2027-02-11, platform opens 2027-01-04), Auckland 27 Sep-1 Oct 2027. MIDL 2027 full paper deadline 2026-12-11 (too soon).
- Access: CheXpert via stanfordaimi.azurewebsites.net/datasets/8cbd9ed4-2eb9-4565-affc-111cf4f7ebe2 (login, user registers); PadChest via Google Form (email, name, objective, affiliation), full set 1.02 TB, sample 167 MB (Kaggle raddar/padchest-chest-xrays-sample); NIH and OpenI open (Kaggle mirrors); VinDr/MIMIC credentialed (skip).

## 2026-12-06 Kaggle facts (read from user's logged-in Kaggle)
- NIH Chest X-rays at kaggle.com/datasets/nih-chest-xrays/data: Version 3, 45.08 GB, CC0; contents images_001..images_012, Data_Entry_2017.csv, BBox_List_2017.csv, train_val_list.txt, test_list.txt (matches train.py assumptions; images_*/images/*.png path still to be confirmed in a notebook run).
- User Kaggle GPU quota: 09:12 of 30 hrs used (about 20.8 h left this week, resets weekly). 48-model training estimated 15-30 GPU-h (unmeasured) => fits in ~1-2 weeks.

## Correction 2026-12-06
2608.25810 is "Label-Free Foundational Model Selection for Medical Image Classification under Distribution Shift via Pseudo Label Discrepancy" (Larrea, Mansilla, Ferrante, 26 Aug 2026): general medical image classification foundation models, not CXR-specific. Earlier notes calling it a CXR paper were wrong. Not a scoop (no corruption benchmark), a related-work item.

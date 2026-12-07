# P9 Requirements Traceability Matrix (RTM) and file map

Paper: do synthetic-corruption benchmarks predict real cross-hospital CXR classifier behaviour (model-selection framing).
Author: Dikshant Bikram Thapa (sole). Created 2026-12-06. Update at every milestone.
Status legend: DONE (verified by an artefact), RUNNING, TODO, BLOCKED (needs user), RISK.
Rule: a row is DONE only when the artefact exists and was checked. Numbers in the paper must come from `code/analysis.py` output, never typed by hand.

## 1. Requirement chain (question -> protocol -> code -> data -> result -> paper)

| ID | Requirement (source) | Implemented by | Evidence / artefact | Verification | Paper location | Status |
|---|---|---|---|---|---|---|
| R1 | Research question: does corruption response add information about external AUROC beyond clean source AUROC (PROTOCOL_v0.4 item 2) | `code/analysis.py` (partial Spearman D_m vs T_m given C_m) | `tests/test_analysis.py` synthetic pass | synthetic tests only; real data not yet | Intro, Methods | analysis code DONE, real run TODO |
| R2 | Panel A = 48 NIH-only checkpoints: 4 arch x {imagenet,none} x {standard,strong} x seeds 0-2 (v0.4 item 1) | `code/train_cached.py`, `code/job_chunk.py` | Kaggle datasets below; per-model `.json` (val_auc, split_hash a1a5b051ea57b501) | count 12 per arch | Methods, Table (panel) | densenet 12, resnet 12, vit 12 DONE; convnext 0 saved (retrain RUNNING, sister's Kaggle) |
| R3 | 3 epochs, checkpoint by NIH-val macro AUROC (v0.5 item 6) | `train_cached.py` | json `epochs:3` | spot check ViT json | Methods, Limitations (under-trained scratch cells) | DONE |
| R4 | NIH patient-disjoint split (v0.4 item 6) | train_cached.py split + `split_hash` | json `n_train 77696, n_val 8828, n_test 25596` | same hash across models | Methods | DONE (hash-leakage vs external still TODO) |
| R5 | Corruption suite frozen and hashed: 10 families x 3 severities + clean (v0.4 item 6, v0.5 item 2) | `code/corruptions.py`, `code/prep_corrupt.py` | J1 notebook output (n=8000 arrays), tests pass | `tests/test_corruptions.py` | Methods, Supplement | DONE |
| R6 | Corrupted-test subsample n=8000, seed 9, same patients for S0/S1 (v0.5 item 2) | `prep_corrupt.py` | `test_sub.csv` in J1 output | count | Methods | DONE; Cardiomegaly positives in subsample must be counted before inference (v0.5 item 3) = TODO |
| R7 | External cohort OpenI, frozen labels, G2 (>=100 pos and neg patients per finding) (v0.4 item 6) | `code/openi_labels.py`, `prep_external.py` | ELIGIBILITY_MATRIX.md: Cardiomegaly 319/3370, Effusion 138/3551 | counts logged | Methods, Table (gates) | DONE |
| R8 | External cohort PadChest (confirmatory second target) | none yet | access not granted to us | n/a | Methods | BLOCKED (user: PadChest access) |
| R9 | External cohort CheXpert (replication) | none yet | HF request pending | n/a | optional | BLOCKED (user) |
| R10 | Scoring: all models on 31 conditions + external (v0.5 item 7) | `code/score_cached.py` | resnet50_scores.npz in Kaggle `<acct-B>/p9-resnet50-scores` | return code 0, 31 conditions + openi | Results | resnet50 DONE; densenet, vit, convnext TODO |
| R11 | Decision rule: lower CI of rho_p > 0.20 on OpenI AND PadChest = "adds information"; <=0 on both = "no evidence"; else inconclusive (v0.4 item 4) | `analysis.py` | sim_stage2.log: rho=0 -> P(adds)=0.00, P(no evidence)=0.93; rho=1 -> P(adds)=1.00 | simulation | Results | rule frozen; cannot be met in full without PadChest (v0.5 item 8: single-cohort wording) |
| R12 | Bootstrap: resample recipe cells (16) jointly with patients, B=10000, seed 9 (v0.4 item 3) | `analysis.py` | to be run | tests | Methods | TODO |
| R13 | Secondary: ordering accuracy and selection regret S0 vs S1, per-family validity table, leave-one-arch-out (v0.4 item 5) | `analysis.py` | to be run | tests | Results | TODO |
| R14 | Gate: hash-leakage check between NIH and external images | none yet | n/a | n/a | Methods | TODO (open gate) |
| R15 | Gate: label audit (OpenI label vocabulary vs NIH) | `openi_labels.py` | G2 only so far | n/a | Methods | PARTIAL |
| R16 | Dated public protocol before training | GitHub `DikshantThapa/cxr-corruption-validity` tags protocol-v0.4, protocol-v0.5 | commits 312c0b3, 25078b2 | tags exist | Methods, Data availability | DONE |
| R17 | Independent review (critic) before submission | Codex read-only | none this round (usage limit) | n/a | Disclosure | TODO |
| R18 | Pre-submission hard gates: checker script, recompute numbers, verify 9 unverified refs, critic on MICCAI rules, disclosures | scripts TBD | n/a | n/a | n/a | TODO |
| R19 | Manuscript with zero `[RESULT]` markers | `paper/main.tex` | 4 markers remain (abstract, contributions, results) | grep | whole paper | TODO |

## 2. Where everything is

### Local folder `Research/papers/P9-medical-benchmark-validity/`
| Path | What it is |
|---|---|
| `PROTOCOL_v0.1.md` ... `v0.4.md`, `PROTOCOL_v0.5_amendment.md` | design history, kept unedited; v0.4 + v0.5 amendment are binding |
| `ELIGIBILITY_MATRIX.md` | which datasets/findings are eligible, G2 counts |
| `SIM_PLAN.md`, `sim_power.py`, `sim_power2.py`, `sim_stage2.py`, `sim_stage2.log` | power simulations and results |
| `LITERATURE_NOTES.md` | related work, scoop check (2608.25810 not a scoop) |
| `code/corruptions.py` | frozen corruption suite |
| `code/prep_cache.py`, `prep_external.py`, `prep_corrupt.py`, `openi_labels.py` | build NIH 224 cache, OpenI arrays and labels, corrupted-test arrays |
| `code/train.py` (never run), `train_cached.py`, `job_chunk.py` | training one arch (12 cells) over GPUs |
| `code/score.py` (old), `score_cached.py` | scoring checkpoints on corrupted + external sets |
| `code/analysis.py` | primary and secondary statistics |
| `code/colab_fetch.sh`, `smoke.sh` | helper scripts |
| `tests/` | synthetic-data tests |
| `paper/main.tex`, `refs.bib`, `main.pdf` | manuscript skeleton (4 `[RESULT]` markers) |
| `TRACEABILITY.md` | this file |

### Remote locations
| What | Where | Owner |
|---|---|---|
| Public protocol repo | https://github.com/DikshantThapa/cxr-corruption-validity (tags protocol-v0.4, protocol-v0.5) | user |
| NIH 224 cache + OpenI arrays (J0) | Kaggle notebook `notebook3b9566cb58` output | user |
| Corrupted-test arrays (J1) | Kaggle notebook `notebookab52041350` output | user |
| DenseNet-121 checkpoints (12) | Kaggle dataset `dikshantthapa3/p9-densenet121-ckpts` | user |
| ViT-Small checkpoints (12) | Kaggle dataset `dikshantthapa3/p9-vit-ckpts` | user |
| ResNet-50 checkpoints (12) | Kaggle dataset `<acct-B>/p9-resnet50-ckpts` (shared, Editor) | second account |
| ResNet-50 scores | Kaggle dataset `<acct-B>/p9-resnet50-scores` (shared) | second account |
| ConvNeXt-Tiny retrain | running in sister's Kaggle notebook; output must be saved as `p9-convnext-ckpts` | second account |
| Lost: first 10 ConvNeXt models (Colab session died, quota) | unrecoverable; val AUROCs lost | n/a |

## 3. Experiment grid status (4 archs x 12 cells)
| Arch | Trained | Checkpoint dataset | Scored |
|---|---|---|---|
| DenseNet-121 | 12/12 | dikshantthapa3/p9-densenet121-ckpts | no |
| ResNet-50 | 12/12 | <acct-B>/p9-resnet50-ckpts | yes (31 cond + OpenI) |
| ConvNeXt-Tiny | 0/12 saved | pending retrain | no |
| ViT-Small | 12/12 | dikshantthapa3/p9-vit-ckpts | no |

## 4. Open risks
1. Single external cohort unless PadChest access arrives before any scoring on it (v0.5 item 8).
2. From-scratch cells under-trained at 3 epochs (stated limitation).
3. Hash-leakage check and label audit not done.
4. Codex independent review not yet done for the final design.
5. Sister's Kaggle account holds ResNet-50 and the ConvNeXt retrain; her API token must be deleted by her afterwards.
6. 9 references unverified.

## 5. Change log
- 2026-12-06: file created. State: 3 of 4 archs trained, 1 of 4 scored.

Hub: ../../TRACEABILITY/README.md
- 2026-12-07 GATE v0.5 item 3: n=8000 subsample positives Cardiomegaly 338 (>=100 PASS, both endpoints kept), Effusion 1494. OpenI csv 3609 rows. Source: Kaggle notebook28d1a55bfc cell from test_sub.csv.
- 2026-12-07 refs: 9 'unverified' checked via Crossref/arXiv API: 8 VERIFIED (4 venue-from-knowledge flagged in bib comments), degrave PARTIAL. Remaining: manually confirm 4 conference venues + DeGrave NMI at publisher before submit.
- 2026-12-07 VinBigData: rules page says Data Access and Use = Non-commercial, Research/Academic Use Only. USER must click accept on the competition page. v0.6 drafted+committed locally, NOT tagged/pushed.
- 2026-12-07 16:26 NPT VinBigData prep (notebook C = notebookb40810bbdb, competition input mounted at /kaggle/input/competitions/vinbigdata-chest-xray-abnormalities-detection): 8000-image subsample seed 9, 3 annotators/image. Gate counts: Cardiomegaly pos 969 / neg 6759 / excluded 272; Effusion pos 361 / neg 7442 / excluded 197 -> G2 PASS. Arrays (vin224.npy, vin_labels.csv) building. NEXT: score 48 models on vin224 (score_cached --ext vin=...), run bootstrap with both cohorts.
- 2026-12-07 user: P9: two joint first authors (names withheld from public repo) (details held privately), joint first authors. main.tex author block updated; contribution roles + corresponding author + order to confirm. Protocol v0.4-0.6 were pre-registered under one author: disclose author change in manuscript.

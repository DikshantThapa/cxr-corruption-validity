# P9 eligibility matrix (draft 2026-12-06; counts NOT yet computed, no data downloaded)
Status legend: OK = by documentation; TBD = must be verified from data before v0.3 is frozen.

## Datasets
| Dataset | Site | Access | Label source | Candidate findings | Role |
|---|---|---|---|---|---|
| NIH ChestX-ray14 | NIH Clinical Center, US | open (Kaggle mirror) | report text-mining | Cardiomegaly, Effusion | SOURCE for Panel A (patient-disjoint train/val/test; official split is patient-level, verify) |
| OpenI (Indiana) | Indiana Univ. hospitals, US | open (NLM) | report-derived (xrv mapping) | Cardiomegaly, Effusion | EXTERNAL target 1 (independent of NIH) |
| PadChest | Hospital San Juan, Spain | Google Form (user submitted) | 27% manual, rest RNN-labelled | Cardiomegaly, Pleural effusion | EXTERNAL target 2 (slice via Kaggle) |
| CheXpert | Stanford, US | Redivis / HF gated (user requests) | rule-based labeller, uncertain labels | Cardiomegaly, Pleural Effusion | EXTERNAL target 3 if granted; uncertain policy fixed in v0.3 |
| RSNA Pneumonia | drawn from NIH images | Kaggle | radiologist boxes | Lung opacity | EXCLUDED as external target (NIH-derived) |
| MIMIC-CXR, VinDr | credentialed | n/a | | | OUT of scope |

## Models
| Model | Training data | External targets valid |
|---|---|---|
| Panel A (own, 16+) | NIH train split only | OpenI, PadChest, CheXpert |
| xrv densenet121-res224-nih | NIH | OpenI, PadChest, CheXpert |
| xrv ...-pc | PadChest | NIH, OpenI, CheXpert |
| xrv ...-chex | CheXpert | NIH, OpenI, PadChest |
| xrv ...-mimic_nb / mimic_ch | MIMIC-CXR | NIH, OpenI, PadChest, CheXpert |
| xrv ...-rsna | RSNA (NIH images) | OpenI, PadChest, CheXpert (NOT NIH) |
| xrv ...-all, resnet50-res512-all | merged incl. OpenI, NIH, PadChest, CheXpert (TBD exact list) | none cleanly; analysed separately as 'mixed', never in confirmatory comparison |
| jfhealthcare, Stanford chexpert baseline | CheXpert | NIH, OpenI, PadChest |
| zero-shot VLMs (e.g. BiomedCLIP) | unknown exposure | descriptive only |

## Gates (pass/fail to be recorded in v0.3 with counts)
- G1 matrix above: DONE as draft; mixed-source and VLM rows resolved by exclusion from confirmatory panel.
- G2 endpoint crosswalk: TBD. Per dataset and finding record positives/negatives, view restriction (frontal only), uncertain/missing policy. Needs data; gate fails if any target has <100 positives for the finding.
- G3 ancestry: RSNA excluded (NIH-derived). Check patient overlap NIH vs OpenI impossible (de-identified); documented as assumption, both public US sites independent by collection.
- G4 >=2 independent external targets: OpenI + PadChest (+CheXpert). Passes if G2 counts pass.
## Known risk: NIH labels are noisy (text-mined) so source-ID AUROC is a noisy anchor; reported as limitation, mitigated by using the held-out NIH test split and cardiomegaly/effusion only.

## G2 result, OpenI (2026-12-06, Kaggle run of code/openi_labels.py, Kaggle raddar/chest-xrays-indiana-university)
3,689 frontal studies (one frontal image per uid; uid used as patient proxy: real patient identity not available, so patient-level counts are study-level). Cardiomegaly 319 pos / 3,370 neg; Effusion 138 pos / 3,551 neg. Gate (>=100 pos and >=100 neg) PASSES for both. Labels = MeSH tags; absence of tag = negative (limitation); 0 reports dropped for missing MeSH (check whether blank MeSH is encoded as the string 'normal'/'No Indexing'; to audit before freeze). Effusion has only 138 positives: AUROC SE about 0.02.

## Candidate external cohorts found 2026-12-07 (NOT in protocol; need v0.6 amendment + label map BEFORE any scoring)
- VinBigData/VinDr-CXR (Hanoi hospitals): Kaggle copy raddar/vinbigdata-competition-jpg-data-3x-downsampled (4 GB, train_downsampled.csv, 15000 train images, 3 radiologists R1-R17 per image, class Cardiomegaly=3, Pleural effusion=10). Kaggle dataset license: Unknown; original VinDr-CXR on PhysioNet is credentialed-access. USER must check terms before use. Label rule (e.g. >=2 of 3 radiologists) must be frozen first.
- PadChest: access only via Google Form / bimcv@gva.es; Kaggle sample (raddar/padchest-chest-xrays-sample) ~25 rows = unusable.
- raddar = Darius Barusauskas (Kaggle GM, Lithuania), NOT a PadChest author; he only mirrored the sample.

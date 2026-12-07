# Protocol v0.6 amendment (DRAFT, revised 2026-12-07 after an independent Codex review)

Status: draft. Binding only when committed and tagged `protocol-v0.6` in the public repo. Nothing below changes the 48-model panel, the corruption suite, or the statistic.

## 0. Chronology (what was known when; to be completed from notebook logs before tagging)
- OpenI predictions for all 48 models existed before this amendment was drafted. A 200-replicate interim run (about 15:30 Nepal time, 2026-12-07) had produced an OpenI point estimate (rho_p = -0.022) and an interim 95% interval ([-0.36, 0.379]). The final 10,000-replicate OpenI interval had not been read.
- VinBigData was chosen after OpenI analysis had begun. It is therefore an external follow-up cohort and the OpenI + VinBigData conjunction is an AMENDED analysis, not the originally preregistered one (PadChest, the preregistered second cohort, has not been obtained).
- First local commit of this draft: 15:49 Nepal time. VinBigData preparation (labels and 224x224 arrays) finished about 16:59 Nepal time (11:14 UTC); no model had been scored on VinBigData at that time. Gate counts from the prep log (images): Cardiomegaly 969 pos / 6,759 neg / 272 excluded; Effusion 361 pos / 7,442 neg / 197 excluded. These counts were seen before this revision; the label and sampling rules below were fixed before they were seen.
- Correction to the bootstrap implementation (2026-12-07 evening): the first driver resampled images independently per finding and ignored patient ids, which departed from v0.4 item 3. It was replaced by the patient-level resampling specified in v0.4 (section 4). The partial chunks of the first version were deleted unread.

## 1. Added external cohort: VinBigData (VinDr-CXR, Hanoi, Vietnam)
- Source of the scored pixels: the DICOM training images (train.csv and train/*.dicom) mounted from the Kaggle competition "VinBigData Chest X-ray Abnormalities Detection" in a private notebook of the single account that accepted the competition rules. No third-party JPEG mirror is used. Rules page heading read 2026-12-07: "Non-commercial, Research/Academic Use Only". This is non-commercial academic research. Raw images and annotations stay inside the authorised environment; only derived scores and aggregate statistics are released, subject to the applicable terms (to be re-read before any release). This access statement concerns the Kaggle competition copy; the PhysioNet VinDr-CXR licence was not used.
- Role: second external cohort. If PadChest or other cohorts are obtained they are reported separately.

## 2. Frozen label rule
Per image and finding (Cardiomegaly = class 3, Pleural effusion = class 10), count at most one positive vote per distinct reader (rad_id). Two or three votes = positive; zero votes with three verified reader assessments = negative; exactly one vote = excluded for that finding. Missing reader assessments are reported separately from zero votes. Primary AUROC therefore estimates discrimination among images retained by this agreement rule (one-vote images, which may be subtler, are excluded). Frozen sensitivity analysis on the same sampled images: keep one-vote images as negatives and report the resulting AUROCs and partial correlations.

## 2b. Frozen sampling frame
Draw 8,000 unique image ids without replacement from the sorted ids of the 15,000-image competition training release with NumPy `default_rng(9)`. Sample size chosen for disk and runtime reasons only (it matches the NIH corrupted subsample but has no statistical justification). Membership is reproduced from the saved selected-id manifest; its hash, the hash of the ordered input id list, and the NumPy version are recorded in the run log. No redraw.

## 3. Gate (image-level adaptation of G2)
At least 100 eligible positive and 100 eligible negative images per finding. This is an image-level gate: no patient ids are released, so distinct-patient counts are unavailable. The external bootstrap resamples images and cannot account for repeat examinations of the same patient (intervals may be somewhat too narrow). If a finding or cohort fails its gate, results are reported descriptively and no conjunction verdict is issued.

## 4. Preprocessing
Same pipeline as the OpenI cache: pydicom pixel_array with VOI LUT, MONOCHROME1 inversion, min-max to uint8, grayscale, PIL bilinear resize to 224x224. Image-hash check against NIH and OpenI before scoring; duplicates removed before scoring and counted.

## 5. Inference and decision rule
Interval: percentile bootstrap, B=10000, seed 9 (chunked seeds 9+i). Each replicate resamples the 16 recipe cells with their seeds, NIH patients once (carried across findings and corruption conditions), and external units once per cohort (carried across findings, then finding-specific eligibility masks). Fixed-checkpoint interval and leave-one-architecture-out are reported separately; the recipe-cell interval supplies the verdict.
Verdict (lower bounds, as in v0.4): "adds information" if the lower 95% bound exceeds 0.20 on both cohorts; "no evidence of added information" if the lower bound is at or below 0 on both cohorts; otherwise "inconclusive".

## 6. Rules that cannot change after VinBigData scoring starts
Label rule, sampling frame and manifest, preprocessing code, gates and decision rule. Any later change must be dated and the already-available outputs disclosed.

## 7. Frozen manifest (computed 2026-12-07 ~17:35 Nepal time, before scoring; numpy 2.1.3; 3 readers per image verified for all 15,000 images)
- sha256 ordered input ids: `1b5a2af34bbdeba0f6e2776235f341774e6a2daf7622cb557f67033fb89904b3`
- sha256 selected ids: `5f8ddcd1019ee58eb5cb889d37457b2bd34eb5e8c83488275af2d2ec90a11d72`
- sha256 labels csv: `fa1a7db211bb44769f3604aaee8f500d60f6326321c35973a43684840f5d8f65`
- sha256 224x224 arrays: `d4c6ac2c0b0335d3b9d208352313c83b8a1f5fa1ac4219c3efee122e10c13c0e`
- Selected ids match the label file row order (checked). Selected-id list saved as vin_selected_ids.txt in the notebook.

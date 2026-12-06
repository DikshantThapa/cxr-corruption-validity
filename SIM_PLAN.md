# SIM_PLAN stage 1 result (2026-12-06, toy parametric model, sim_power.py; stage 2 with real cohort counts still required)
Finding: with 16 checkpoints and 120 pairs, even when the population ordering gain is about +0.10 the interval lower bound exceeded 0.05 in only 0-3% of simulated studies (rho=0.5..2), and the interval is far too wide to separate gains of 0.05 and 0.10. Coverage was 0.80 at rho=0 (population gain negative because K adds noise), 0.92-1.00 otherwise.
Implication: delta=0.05 with 16 models cannot be confirmed; the confirmatory claim as written in v0.3b would almost always be 'inconclusive'.
Options for v0.4 (decide with Codex before any GPU): (a) more checkpoints (e.g. 48-64 via seeds/hyperparameters, cheap on 224px DenseNet/ResNet); (b) make regret/Kendall tau secondary and make the primary a continuous statistic (correlation of selector score with target AUROC, partial on C_m) which has more power than a 120-pair count; (c) pool targets by hierarchical model instead of requiring both; (d) reframe as a descriptive validity table with no confirmatory verdict. Toy limits: Gaussian scores, no patient correlation, arbitrary effect sizes.

## Stage 1b (sim_power2.py)
Continuous partial Spearman, toy model, 200 studies per cell. Moderate effect (rho=1): P(lower>0.2) 0.43 at N=16, 0.82 at N=32, 0.95 at N=48, 1.00 at N=64. Null: P(lower>0) <= 0.02 at all N. P(upper<0.2 | null) 0.04/0.14/0.27/0.35 for N=16/32/48/64. Adopted in PROTOCOL_v0.4.md with N=48.

## GPU timing (2026-12-06, Kaggle T4, train_cached.py, densenet121 ImageNet standard aug, run alone)
1 epoch (train 90% of NIH train_val = ~63k imgs + val) = 398 s, val macro AUROC 0.8934. 8 epochs = 53 min/model; 48 models = 42 GPU-h single-GPU (21 h wall on 2 T4s) vs ~19 h quota left: does NOT fit as in v0.4. Needs v0.5 change: 4-5 epochs and/or fewer cells; other architectures' speed unmeasured.

## Stage 2 partial (sim_stage2.py, 30 studies/scenario, B=80, real expected cohort sizes, toy binormal model)
rho=0 (null): P(adds info)=0.00, P(no evidence)=0.93, P(any lower>0)=0.07. rho=1 (moderate): mean rho_p +0.90, P(adds info)=1.00. Strong scenario unfinished. Only 30 studies and B=80: rough; confirms rule is not anti-conservative in the toy model. Toy effect sizes are large (rho_p 0.9), so power is optimistic.

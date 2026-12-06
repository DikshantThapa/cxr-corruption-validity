"""SIM_PLAN stage 2: operating characteristics of the v0.4/v0.5 primary decision rule with REAL expected cohort sizes.
Design: M=48 models = 16 recipe cells x 3 seeds; 2 findings; NIH-test subsample n=8000 (prev card 2.1%, eff 12%); OpenI n=3689 (prev 8.6%, 3.7%); 2nd target 'PadChest' n=4000 (prev 5%,5%) as placeholder (real counts pending).
Scores are binormal with per-model class separation a: source clean a=q; corrupted a=max(q+r-0.2,.05); target a=q+rho*r. rho=0 null, 1 moderate, 2 strong. Cells share q, seeds add noise. Only 3 corruption conditions are simulated (K is a mean over conditions): approximation.
usage: python sim_stage2.py STUDIES B   (reduced replicates: runtime)"""
import sys, numpy as np; sys.path.insert(0, "code"); import analysis as A
rng = np.random.default_rng(9); M = 48; CELL = np.repeat(np.arange(16), 3)
def labels(n, p): return (rng.random(n) < p).astype(int)
def sep(a, y): return a[:, None] * y[None] + rng.normal(0, 1, (len(a), len(y)))
def study(rho, tg):
    q = 1.0 + np.repeat(rng.normal(0, .25, 16), 3) + rng.normal(0, .05, M); r = np.repeat(rng.normal(0, .25, 16), 3) + rng.normal(0, .05, M)
    out = []
    for (nt, pt) in tg:
        fd = {}
        for k, (ps, pp) in enumerate([(.021, pt[0]), (.12, pt[1])]):
            ys = labels(8000, ps); yt = labels(nt, pp)
            fd[f"f{k}"] = dict(src_clean=sep(q, ys), src_corr=np.stack([np.stack([sep(np.maximum(q + r - .2, .05), ys) for _ in range(1)]) for _ in range(3)]), y_src=ys, tgt=sep(q + rho * r, yt), y_tgt=yt)
        (lo, hi), n = A.bootstrap(fd, CELL, B=B, seed=int(rng.integers(1e9))); out.append((A.rho_p(fd), lo))
    return out
S, B = int(sys.argv[1]), int(sys.argv[2]); TG = [(3689, (.086, .037)), (4000, (.05, .05))]
for rho in (0, 1, 2):
    R = [study(rho, TG) for _ in range(S)]; est = np.array([[t[0] for t in s] for s in R]); lo = np.array([[t[1] for t in s] for s in R])
    print(f"rho={rho} studies={S} B={B} | mean rho_p OpenI {est[:,0].mean():+.2f} PadChest {est[:,1].mean():+.2f} | P(adds info: both lower>0.2) {np.mean((lo>.2).all(1)):.2f} | P(no evidence: both lower<=0) {np.mean((lo<=0).all(1)):.2f} | P(any lower>0) {np.mean((lo>0).any(1)):.2f}", flush=True)

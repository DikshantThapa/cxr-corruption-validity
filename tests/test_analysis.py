import sys, numpy as np; sys.path.insert(0, "code"); import analysis as A
from scipy.stats import rankdata
rng = np.random.default_rng(1)
assert abs(A.auroc_rows(np.array([[.1, .4, .35, .8]]), np.array([0, 0, 1, 1]))[0] - .75) < 1e-12
def make(M=24, ns=1500, nt=1500, F=2, rob=1.0):
    # AUROC is driven by per-model class separation: source clean a=q, corrupted a=q+r-0.2, target a=q+rob*r
    cell = np.repeat(np.arange(M // 3), 3); q = 1.0 + np.repeat(rng.normal(0, .25, M // 3), 3) + rng.normal(0, .05, M); r = rng.normal(0, .25, M); fd = {}
    for k in range(F):
        ys = rng.integers(0, 2, ns); yt = rng.integers(0, 2, nt)
        sep = lambda a, y: a[:, None] * y[None] + rng.normal(0, 1, (M, len(y)))
        src = sep(q, ys); tgt = sep(q + rob * r, yt)
        corr = np.stack([np.stack([sep(np.maximum(q + r - .2, .05), ys) for _ in range(2)]) for _ in range(2)])
        fd[f"f{k}"] = dict(src_clean=src, src_corr=corr, y_src=ys, tgt=tgt, y_tgt=yt)
    return fd, cell
null, cell = make(rob=0.0); real, cell2 = make(rob=2.0)
rn = A.rho_p(null); rr = A.rho_p(real); print("rho_p null", round(rn, 2), "rho_p real", round(rr, 2))
(lo_r, hi_r), n = A.bootstrap(real, cell2, B=150); (lo_n, hi_n), _ = A.bootstrap(null, cell, B=150)
print("CI real", round(lo_r, 2), round(hi_r, 2), "CI null", round(lo_n, 2), round(hi_n, 2), "valid reps", n)
assert lo_r > hi_n - 0.5 and rr > rn, "real effect should exceed null"
assert A.verdict(.3, .25) == "corruption response adds information" and A.verdict(-.1, 0.) == "no evidence of added information" and A.verdict(.3, .1) == "inconclusive"
print("analysis tests OK")

"""P9 primary analysis (protocol v0.4). Pure numpy/scipy.
Inputs per finding f:
  src_clean[M,n_s]   scores on NIH-test patients (clean);  src_corr[F,S,M,n_s] scores under corruption family F, severity S (same patients)
  y_src[n_s]         labels;  tgt[M,n_t], y_tgt[n_t] external cohort scores/labels (clean)
  cell[M]            recipe-cell id (models in the same cell are seeds; bootstrap resamples cells)
Statistic: rho_p = partial Spearman( D_m , T_m | C_m ), D_m = K_m - C_m (mean signed AUROC change over families x severities), C_m clean NIH AUROC, T_m target AUROC, macro over findings."""
import numpy as np
from scipy.stats import rankdata
def auroc_rows(S, y):
    """AUROC of each row of S[M,n] vs binary y[n] (rank-sum, average ties)."""
    r = np.apply_along_axis(rankdata, 1, S); n1 = y.sum(); n0 = len(y) - n1
    return (r[:, y == 1].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)
def partial_spearman(x, y, z):
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    def res(a, b): c = np.polyfit(b, a, 1); return a - np.polyval(c, b)
    ex, ey = res(rx, rz), res(ry, rz)
    if ex.std() == 0 or ey.std() == 0: return np.nan
    return float(np.corrcoef(ex, ey)[0, 1])
def model_stats(findings, ps=None, pt=None, ss=None):
    """macro over findings of C, K, T per model; ps/pt/ss are optional patient-index resamples per finding (dict f->(idx)), shared by clean/corrupted."""
    C, K, T = [], [], []
    for f, d in findings.items():
        i = ps[f] if ps else slice(None); j = pt[f] if pt else slice(None)
        y = d["y_src"][i]; C.append(auroc_rows(d["src_clean"][:, i], y))
        Kf = np.mean([auroc_rows(d["src_corr"][a, b][:, i], y) for a in range(d["src_corr"].shape[0]) for b in range(d["src_corr"].shape[1])], axis=0); K.append(Kf)
        T.append(auroc_rows(d["tgt"][:, j], d["y_tgt"][j]))
    return np.mean(C, 0), np.mean(K, 0), np.mean(T, 0)
def rho_p(findings, ps=None, pt=None, cells=None):
    C, K, T = model_stats(findings, ps, pt)
    if cells is not None: C, K, T = C[cells], K[cells], T[cells]
    return partial_spearman(K - C, T, C)
def bootstrap(findings, cell, B=2000, seed=9):
    rng = np.random.default_rng(seed); cell = np.asarray(cell); uc = np.unique(cell); out = []
    for _ in range(B):
        pick = rng.choice(uc, len(uc)); idx = np.concatenate([np.where(cell == c)[0] for c in pick])
        ps = {f: rng.integers(0, len(d["y_src"]), len(d["y_src"])) for f, d in findings.items()}
        pt = {f: rng.integers(0, len(d["y_tgt"]), len(d["y_tgt"])) for f, d in findings.items()}
        v = rho_p(findings, ps, pt, idx)
        if not np.isnan(v): out.append(v)
    return np.percentile(out, [2.5, 97.5]), len(out)
def verdict(lo_open, lo_pad, thr=0.20):
    if lo_open > thr and lo_pad > thr: return "corruption response adds information"
    if lo_open <= 0 and lo_pad <= 0: return "no evidence of added information"
    return "inconclusive"

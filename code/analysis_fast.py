"""Fast exact equivalent of analysis.rho_p for bootstrap: patient resampling as integer weights on pre-ranked scores.
AUROC of a resample == weighted AUROC with multiplicities w, midrank tie handling (identical to rankdata average ties).
prep() ranks once; rho_fast() does one bincount per finding per replicate. Verified equal to analysis.rho_p in tests/test_fast.py."""
import numpy as np
from analysis import partial_spearman
def _dense(Z):
    """Z[R,n] -> dense rank per row (ties share a rank), int32 [R,n], and Gmax."""
    R, n = Z.shape; out = np.empty((R, n), np.int32); gm = 0
    for r in range(R):
        u, inv = np.unique(Z[r], return_inverse=True); out[r] = inv; gm = max(gm, len(u))
    return out, gm
def prep(findings):
    P = {}
    for f, d in findings.items():
        C = d["src_corr"].shape[0] * d["src_corr"].shape[1]; M = d["src_clean"].shape[0]
        Zs = np.concatenate([d["src_clean"][None], d["src_corr"].reshape(C, M, -1)], 0)  # [1+C, M, n_s]
        Ks, gs = _dense(Zs.reshape((1 + C) * M, -1)); Kt, gt = _dense(d["tgt"])
        P[f] = dict(Ks=(Ks + (np.arange((1 + C) * M, dtype=np.int64)[:, None] * gs)).astype(np.int32).ravel(), gs=gs, rows_s=(1 + C) * M, ns=Zs.shape[2],
                    Kt=(Kt + (np.arange(M, dtype=np.int64)[:, None] * gt)).astype(np.int32).ravel(), gt=gt, rows_t=M, nt=d["tgt"].shape[1], M=M, C=C, ys=d["y_src"], yt=d["y_tgt"])
    return P
def _auc(K, g, rows, n, y, w):
    wp = (w * (y == 1)).astype(np.float64); wn = (w * (y == 0)).astype(np.float64)  # y<0 = excluded
    pos = np.bincount(K, weights=np.tile(wp, rows), minlength=rows * g).reshape(rows, g); neg = np.bincount(K, weights=np.tile(wn, rows), minlength=rows * g).reshape(rows, g)
    nc = np.cumsum(neg, 1) - neg
    return (pos * (nc + 0.5 * neg)).sum(1) / (wp.sum() * wn.sum())
def stats(P, ps=None, pt=None, ws=None, wt=None):
    Cs, Ks, Ts = [], [], []
    for f, p in P.items():
        w_s = ws[f] if ws else (np.bincount(ps[f], minlength=p["ns"]) if ps else np.ones(p["ns"])); w_t = wt[f] if wt else (np.bincount(pt[f], minlength=p["nt"]) if pt else np.ones(p["nt"]))
        a = _auc(p["Ks"], p["gs"], p["rows_s"], p["ns"], p["ys"], w_s).reshape(1 + p["C"], p["M"]); Cs.append(a[0]); Ks.append(a[1:].mean(0))
        Ts.append(_auc(p["Kt"], p["gt"], p["rows_t"], p["nt"], p["yt"], w_t))
    return np.mean(Cs, 0), np.mean(Ks, 0), np.mean(Ts, 0)
def rho_fast(P, ps=None, pt=None, cells=None, ws=None, wt=None):
    C, K, T = stats(P, ps, pt, ws, wt)
    if cells is not None: C, K, T = C[cells], K[cells], T[cells]
    return partial_spearman(K - C, T, C)

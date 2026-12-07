"""Driver: load the 4 *_scores.npz (score_cached.py output), build findings, run protocol v0.4/v0.5 primary analysis.
usage: python run_analysis.py --scores DIR_WITH_NPZ --B 10000 --out results.json [--procs 6]
Bootstrap: B split into chunks, each chunk calls analysis.bootstrap with seed 9+chunk (documented deviation from one RNG stream; still seed-9 based, deterministic).
Only OpenI is available as external cohort; verdict is descriptive for single cohort (v0.5 item 8)."""
import argparse, glob, json, os, sys, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__)); import analysis as A, analysis_fast as F
FIND = ["Cardiomegaly", "Effusion"]
def load(d):
    S = {}; ys = yt = None
    for f in sorted(glob.glob(f"{d}/*_scores.npz")):
        z = np.load(f, allow_pickle=True)
        for m in z["models"]: S[str(m)] = {k.split("|", 1)[1]: z[k] for k in z.files if k.startswith(str(m) + "|")}
        if ys is None: ys, yt = z["nih_y"], z["openi_y"]; PIDS[0], PIDS[1] = z["nih_pid"], z["openi_pid"]
        else: assert (ys == z["nih_y"]).all() and (yt == z["openi_y"]).all(), f"label mismatch in {f}"
    return S, ys, yt
def build(S, ys, yt, names):
    conds = sorted({k[4:] for k in S[names[0]] if k.startswith("nih_")} - {"clean"})
    fam = sorted({c.rsplit("_", 1)[0] for c in conds}); sev = sorted({c.rsplit("_", 1)[1] for c in conds})
    fd = {}
    for j, f in enumerate(FIND):
        g = lambda key: np.stack([S[m][key][:, j].astype(np.float64) for m in names])
        fd[f] = dict(src_clean=g("nih_clean"), src_corr=np.stack([np.stack([g(f"nih_{a}_{b}") for b in sev]) for a in fam]), y_src=ys[:, j].astype(int), tgt=g("openi"), y_tgt=yt[:, j].astype(int))
    return fd, fam, sev
PIDS = [None, None]  # (nih_pid, external pid) set by main
G = {}  # set before Pool (fork): fast-prepared data, cell ids
def boot(fd, cell, B, procs, cdir="chunks", c0=0, c1=None):
    os.makedirs(cdir, exist_ok=True); n = B // 50; sizes = [50] * n + ([B - 50 * n] if B - 50 * n > 0 else []); c1 = len(sizes) if c1 is None else c1
    jobs = [(sizes[i], 9 + i, f"{cdir}/c{i}.npy") for i in range(c0, c1) if not os.path.exists(f"{cdir}/c{i}.npy")]  # resumable; chunk i always uses seed 9+i
    if jobs:
        G["fd"] = fd; G["P"] = F.prep(fd); G["cell"] = np.asarray(cell); G["wsrc"] = cluster_sampler(PIDS[0], {f: d["y_src"] for f, d in fd.items()}); G["wtgt"] = cluster_sampler(PIDS[1], {f: d["y_tgt"] for f, d in fd.items()})
        with Pool(procs) as p: list(p.imap_unordered(chunk_save, jobs))
    missing = [i for i in range(len(sizes)) if not os.path.exists(f"{cdir}/c{i}.npy")]
    if missing: return None, len(missing)
    reps = np.concatenate([np.load(f"{cdir}/c{i}.npy") for i in range(len(sizes))]); return np.percentile(reps, [2.5, 97.5]).tolist(), len(reps)
def cluster_sampler(pid, y_by_f):
    """returns rng -> {finding: per-image weights}: draw patients with replacement once, weight = times its patient drawn; images with label<0 (excluded) get weight 0 per finding."""
    u, inv = np.unique(pid, return_inverse=True); n = len(u)
    return lambda rng: (lambda w: {f: w * (y >= 0) for f, y in y_by_f.items()})(np.bincount(rng.integers(0, n, n), minlength=n)[inv].astype(np.float64))
def chunk_save(args):
    B, seed, path = args; np.save(path + ".tmp.npy", chunk_raw(B, seed)); os.replace(path + ".tmp.npy", path)
def chunk_raw(B, seed):
    fd, P, cell = G["fd"], G["P"], G["cell"]; rng = np.random.default_rng(seed); uc = np.unique(cell); out = []
    for _ in range(B):  # same RNG draw order as analysis.bootstrap
        pick = rng.choice(uc, len(uc)); idx = np.concatenate([np.where(cell == c)[0] for c in pick])
        ws = G["wsrc"](rng); wt = G["wtgt"](rng)  # patient-level draw once per cohort, shared by both findings (protocol v0.4 item 3)
        v = F.rho_fast(P, None, None, idx, ws, wt)
        if not np.isnan(v): out.append(v)
    return np.array(out)
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--scores"); ap.add_argument("--B", type=int, default=10000); ap.add_argument("--out"); ap.add_argument("--procs", type=int, default=6); ap.add_argument("--archs", default=""); ap.add_argument("--c0", type=int, default=0); ap.add_argument("--c1", type=int, default=None); a = ap.parse_args()
    S, ys, yt = load(a.scores); names = sorted(S); print(len(names), "models", flush=True)
    if a.archs: names = [n for n in names if n.rsplit("_", 3)[0] in a.archs.split(",")]
    cellname = [n.rsplit("_s", 1)[0] for n in names]; cell = np.array([sorted(set(cellname)).index(c) for c in cellname])
    fd, fam, sev = build(S, ys, yt, names); print("families", fam, "sev", sev, "pos/neg src", {f: (int(d["y_src"].sum()), int((1 - d["y_src"]).sum())) for f, d in fd.items()}, "tgt", {f: (int(d["y_tgt"].sum()), int((1 - d["y_tgt"]).sum())) for f, d in fd.items()}, flush=True)
    C, K, T = A.model_stats(fd); rho = A.rho_p(fd); lo_hi, nrep = boot(fd, cell, a.B, a.procs, c0=a.c0, c1=a.c1)
    if lo_hi is None: print('PARTIAL: chunks missing =', nrep); return
    out = dict(n_models=len(names), n_cells=int(len(set(cellname))), rho_p=rho, ci95=lo_hi, valid_reps=nrep, B=a.B, verdict_single_cohort_lower_ci=lo_hi[0], models=names, C=C.tolist(), K=K.tolist(), T=T.tolist(), D=(K - C).tolist())
    json.dump(out, open(a.out, "w"), indent=1); print("rho_p", round(rho, 3), "CI", [round(x, 3) for x in lo_hi], "reps", nrep)
if __name__ == "__main__": main()

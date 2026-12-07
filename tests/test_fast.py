import sys, numpy as np; sys.path.insert(0, "code"); import analysis as A, analysis_fast as F
rng = np.random.default_rng(3); M, ns, nt = 6, 400, 300
fd = {}
for f in ["a", "b"]:
    q = lambda n: np.round(rng.random((M, n)) * 20) / 20  # many ties
    fd[f] = dict(src_clean=q(ns), src_corr=np.stack([np.stack([q(ns) for _ in range(2)]) for _ in range(3)]), y_src=rng.integers(0, 2, ns), tgt=q(nt), y_tgt=rng.integers(0, 2, nt))
P = F.prep(fd)
for _ in range(5):
    ps = {f: rng.integers(0, ns, ns) for f in fd}; pt = {f: rng.integers(0, nt, nt) for f in fd}; idx = np.array([0, 2, 3, 3, 5])
    a = A.rho_p(fd, ps, pt, idx); b = F.rho_fast(P, ps, pt, idx); assert abs(a - b) < 1e-9, (a, b)
    ca = A.model_stats(fd, ps, pt); cb = F.stats(P, ps, pt)
    assert all(np.allclose(x, y) for x, y in zip(ca, cb))
assert abs(A.rho_p(fd) - F.rho_fast(P)) < 1e-9
print("fast == original OK")
# cluster weights == explicit index resample
sys.path.insert(0,"code"); import run_analysis as RA
pid_s = rng.integers(0, 120, ns); pid_t = rng.integers(0, 90, nt)
RA.G["wsrc"] = RA.cluster_sampler(pid_s, {f: fd[f]["y_src"] for f in fd}); RA.G["wtgt"] = RA.cluster_sampler(pid_t, {f: fd[f]["y_tgt"] for f in fd})
r1 = np.random.default_rng(5); ws = RA.G["wsrc"](r1); wt = RA.G["wtgt"](r1)
r2 = np.random.default_rng(5); us, ins = np.unique(pid_s, return_inverse=True); pk = r2.integers(0, len(us), len(us)); idx_s = np.concatenate([np.where(ins == c)[0] for c in pk])
ut, intt = np.unique(pid_t, return_inverse=True); pk = r2.integers(0, len(ut), len(ut)); idx_t = np.concatenate([np.where(intt == c)[0] for c in pk])
cells = np.array([0, 1, 2, 4])
a = A.rho_p(fd, {f: idx_s for f in fd}, {f: idx_t for f in fd}, cells); b = F.rho_fast(P, None, None, cells, ws, wt); assert abs(a - b) < 1e-9, (a, b)
print("cluster == explicit patient resample OK")

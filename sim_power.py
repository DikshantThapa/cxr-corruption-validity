"""Rough pre-GPU check (SIM_PLAN stage 1): can ordering-accuracy gain S1-S0 be resolved at delta=0.05 with 16 checkpoints?
Parametric, ignores patient-level correlation structure (stage 2 will use real cohort counts). usage: python sim_power.py"""
import numpy as np, itertools
rng=np.random.default_rng(9); M=16; PAIRS=np.array(list(itertools.combinations(range(M),2)))
def acc(sel,T):  # mean concordance over 120 pairs
    i,j=PAIRS.T; return np.mean(np.sign(sel[i]-sel[j])==np.sign(T[i]-T[j]))
def one(rho,se_src,se_tgt):
    # latent quality q (shared by all sites), robustness r (matters at target only if rho>0)
    arch=np.repeat(rng.normal(0,.02,4),4); q=arch+rng.normal(0,.012,M); r=rng.normal(0,.012,M)
    T=q+rho*r; C=q; K=(q+r)*1.0   # K sees robustness; C does not
    return T,C,K
def trial(rho,se_src=.004,se_tgt=.008):
    T,C,K=one(rho,se_src,se_tgt)
    pop=acc((C+K)/2,T)-acc(C,T)
    Tn=T+rng.normal(0,se_tgt,M); Cn=C+rng.normal(0,se_src,M); Kn=K+rng.normal(0,se_src,M)
    est=acc((Cn+Kn)/2,Tn)-acc(Cn,Tn)
    # bootstrap interval: resample scores with noise (parametric)
    b=[acc((Cn+rng.normal(0,se_src,M)+Kn+rng.normal(0,se_src,M))/2, Tn+rng.normal(0,se_tgt,M))-acc(Cn+rng.normal(0,se_src,M),Tn+rng.normal(0,se_tgt,M)) for _ in range(200)]
    return pop,est,np.percentile(b,2.5),np.percentile(b,97.5)
for rho in (0,.5,1,2):
    R=np.array([trial(rho) for _ in range(300)]); pop=R[:,0].mean()
    print(f"rho={rho}: mean population gain {pop:+.3f} | P(lower>0.05) {np.mean(R[:,2]>.05):.2f} | P(upper<0.05) {np.mean(R[:,3]<.05):.2f} | coverage of pop gain {np.mean((R[:,2]<=R[:,0])&(R[:,0]<=R[:,3])):.2f}")

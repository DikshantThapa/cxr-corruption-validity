"""SIM_PLAN stage 1b: power of a continuous primary statistic (partial Spearman of corruption-adjusted score vs target AUROC given clean AUROC) as number of checkpoints N grows. Toy parametric model; stage 2 will use real counts. usage: python sim_power2.py"""
import numpy as np
from scipy.stats import rankdata
rng=np.random.default_rng(9)
def partial_spearman(x,y,z):
    x,y,z=map(rankdata,(x,y,z)); 
    def res(a,b): bb=np.polyfit(b,a,1); return a-np.polyval(bb,b)
    return np.corrcoef(res(x,z),res(y,z))[0,1]
def study(N,rho,se_src=.004,se_tgt=.008):
    fam=np.repeat(rng.normal(0,.02,N//4 if N>=4 else 1),4)[:N]; q=fam+rng.normal(0,.012,N); r=rng.normal(0,.012,N)
    T=q+rho*r; C=q; D=r   # D = corrupted-minus-clean information component (K - C ~ r)
    Cn=C+rng.normal(0,se_src,N); Dn=D+rng.normal(0,se_src*1.4,N); Tn=T+rng.normal(0,se_tgt,N)
    est=partial_spearman(Dn,Tn,Cn)
    bs=[]
    for _ in range(150):
        i=rng.integers(0,N,N); bs.append(partial_spearman(Dn[i],Tn[i],Cn[i]))   # model-level bootstrap
    return est,np.percentile(bs,2.5),np.percentile(bs,97.5)
print("N rho | mean est | P(lower>0)  P(lower>0.2)  P(upper<0.2)")
for N in (16,32,48,64):
    for rho in (0,1,2):
        R=np.array([study(N,rho) for _ in range(200)])
        print(f"{N:2d} {rho} | {R[:,0].mean():+.2f} | {np.mean(R[:,1]>0):.2f}  {np.mean(R[:,1]>.2):.2f}  {np.mean(R[:,2]<.2):.2f}")

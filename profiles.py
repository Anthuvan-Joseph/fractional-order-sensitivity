import numpy as np, warnings
from multiprocessing import Pool
from kernels import *
warnings.simplefilter('ignore')
KS=np.arange(1,402,2); TP=[0.1,0.5,1.0]
def w(k): return np.array([dhk(k,t,0.6,1.5) for t in TP])
if __name__=='__main__':
    with Pool(2) as p: C=np.array(p.map(w,KS))   # (modes, times, 3)
    x=np.linspace(0,1,401)
    Phi=np.sqrt(2)*np.sin(np.outer(KS,x)*np.pi)   # (modes, x)
    prof=np.einsum('kti,kx->tix',C,Phi)           # (times, {h,Sa,Sb}, x)
    np.savez('profiles.npz',x=x,TP=TP,prof=prof)
    for i,t in enumerate(TP):
        print(t, "max|Sa|=%.4f max|Sb|=%.4f"%(abs(prof[i,1]).max(),abs(prof[i,2]).max()))

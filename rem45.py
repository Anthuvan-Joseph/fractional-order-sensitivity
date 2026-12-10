"""Remark 4.5: sup_t |d_beta m_k(t)| grows like log(lambda_k)."""
import numpy as np, warnings
from scipy.optimize import minimize_scalar
from kernels import *
warnings.simplefilter('ignore')
a,b=0.6,1.5
def bm(k,t): return contour(symbols(a,mu(k,b),mu_beta(k,b))['bm'],t)
# limit constant L = (1/(2a)) sup_X X E_{a,a}(-X),  E_{a,a}(-X) = q(1) with mu=X
EaaX=lambda X: contour(lambda s: 1/(s**a+X),1.0).real
r=minimize_scalar(lambda lx: -np.exp(lx)*EaaX(np.exp(lx)), bounds=(-3,4), method='bounded', options={'xatol':1e-10})
L=-r.fun/(2*a)
print("E_aa(-1)=%.6f  sup_X X E_aa(-X)=%.6f at X=%.4f  ->  L=%.6f"%(EaaX(1.0),-r.fun,np.exp(r.x),L))
rows=[]
for k in [1,10,100,1000,10000,100000]:
    lt=np.log(np.logspace(-20,0,201)); vals=[abs(bm(k,np.exp(x))) for x in lt]
    i=int(np.argmax(vals)); lo,hi=lt[max(i-1,0)],lt[min(i+1,len(lt)-1)]
    rr=minimize_scalar(lambda x:-abs(bm(k,np.exp(x))),bounds=(lo,hi),method='bounded',options={'xatol':1e-10})
    s=max(-rr.fun,vals[i]); ts=np.exp(rr.x)
    rows.append((k,np.log(lam(k)),s,s/np.log(lam(k)),ts,abs(mu(k,b))*ts**a))
    print("k=%6d log(lam)=%7.3f sup|d_b m_k|=%.5f ratio=%.5f t*=%.3e X*=%.4f"%rows[-1])
np.save('rem45.npy',np.array(rows)); np.save('rem45_L.npy',np.array([L]))

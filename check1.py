import numpy as np, time
from kernels import *
from series_ref import series_all
print("theta0=%.4f theta1=%.4f eta=%.4f"%(THETA0,THETA1,ETA))
# Hankel sanity: g=1/s -> 1 ; g = s^{-2} -> t
for t in [1e-3,0.1,1.0]:
    print(t, contour(lambda s:1/s,t), contour(lambda s:s**-2.0,t), "expect",1,t)
maxrel=0; t0=time.time()
rows=[]
for k in [1,3,5,11,21]:
    for t in [1e-3,0.01,0.1,0.5,1.0]:
        for (a,b) in [(0.6,1.5),(0.5,1.3),(0.7,1.7)]:
            z=abs(mu(k,b))*t**a
            if z**(1/a)>300: continue
            c=kernels(k,t,a,b); s=series_all(k,t,a,b)
            for w in c:
                rel=abs(c[w]-s[w])/max(abs(s[w]),1e-300)
                maxrel=max(maxrel,rel); rows.append((k,t,a,b,w,rel,z))
print("cases",len(rows),"max rel err contour vs series = %.2e"%maxrel, "time %.1fs"%(time.time()-t0))
worst=sorted(rows,key=lambda r:-r[5])[:5]
for r in worst: print(r)

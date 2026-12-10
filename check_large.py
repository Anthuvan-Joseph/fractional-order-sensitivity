"""Subsection 6.1 (ii)-(iii): large arguments - asymptotic expansion and contour-angle independence."""
import numpy as np, warnings
from scipy.special import rgamma
from kernels import *
warnings.simplefilter('ignore')
mx_abs=0; mx_asy=0; zs=[]
for k in [101,401,1001]:
    for t in [0.1,1.0]:
        for (a,b) in [(0.6,1.5),(0.5,1.3),(0.7,1.7)]:
            sy=symbols(a,mu(k,b),mu_beta(k,b)); th2=0.5*(THETA1+np.pi/2)+0.05
            for w in sy:
                mx_abs=max(mx_abs,abs(contour(sy[w],t)-contour(sy[w],t,th=th2)))
            z=mu(k,b)*t**a; zs.append(abs(z))
            asy=sum((-1)**(j+1)*z**(-j)*rgamma(1-a*j) for j in range(1,8))
            mx_asy=max(mx_asy,abs(contour(sy['m'],t)-asy)/abs(asy))
print("|z| in [%.1f, %.1f]; max abs change with contour angle %.1e; max rel dev from asymptotics %.1e"%(min(zs),max(zs),mx_abs,mx_asy))

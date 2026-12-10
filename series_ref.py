"""Independent reference: power series (2.9) evaluated in high precision with mpmath.
Valid for moderate |mu| t^alpha (used only for cross-checking)."""
import mpmath as mp
from kernels import KAPPA, GAMMA, OMEGA

mp.mp.dps = 60


def mu_mp(k, b):
    lam = (k*mp.pi)**2
    return KAPPA*lam**(mp.mpf(b)/2) + GAMMA + 1j*OMEGA, mp.mpf(1)/2*KAPPA*lam**(mp.mpf(b)/2)*mp.log(lam)


def series_all(k, t, a, b, tol=mp.mpf('1e-40')):
    """Return m, Q, d_beta m, d_beta Q, d_alpha m, d_alpha Q via termwise series."""
    # largest term ~ exp(|z|^(1/a)): raise precision to absorb cancellation
    from kernels import mu as mu_np
    zz = abs(mu_np(k, b))*t**a
    mp.mp.dps = int(40 + 1.3*zz**(1.0/a)/2.302585)
    a, t = mp.mpf(a), mp.mpf(t)
    m_, mb = mu_mp(k, b)
    z = -m_
    lt = mp.log(t)
    m = Q = bm = bQ = am = aQ = mp.mpc(0)
    n = 0
    while True:
        g1 = mp.rgamma(a*n+1)
        g2 = mp.rgamma(a*(n+1)+1)
        tn = t**(a*n)
        tn1 = t**(a*(n+1))
        zn = z**n
        tm = zn*tn*g1
        tQ = zn*tn1*g2
        m += tm
        Q += tQ
        if n >= 1:
            dz = n*z**(n-1)*(-mb)
            bm += dz*tn*g1
            bQ += dz*tn1*g2
        am += tm*n*(lt - mp.digamma(a*n+1))
        aQ += tQ*(n+1)*(lt - mp.digamma(a*(n+1)+1))
        if n > 5 and abs(tm) + abs(tQ) < tol and abs(tm*n*n) < tol:
            break
        n += 1
        if n > 20000:
            raise RuntimeError('series did not converge')
    return {k_: complex(v) for k_, v in
            dict(m=m, Q=Q, bm=bm, bQ=bQ, am=am, aQ=aQ).items()}

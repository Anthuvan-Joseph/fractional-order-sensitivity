"""Vectorized evaluation of the contour representation (Lemma 2.8) on Gamma_{1/t}
with fixed composite Gauss-Legendre nodes (used for the identification experiments).
Validated against the adaptive evaluator in kernels.py."""
import numpy as np
from kernels import THETA1, KAPPA, GAMMA, OMEGA, lam, h0k, fk

_xg, _wg = np.polynomial.legendre.leggauss(16)
C_DEC = -np.cos(THETA1)
UMAX = 45.0/C_DEC                       # e^{-c u} < 1e-19 beyond UMAX
NPAN = 60
_edges = np.linspace(0, UMAX, NPAN+1)
U = (0.5*(_edges[1:]-_edges[:-1])[:, None]*(_xg[None, :]+1) + _edges[:-1, None]).ravel()
WU = (0.5*(_edges[1:]-_edges[:-1])[:, None]*_wg[None, :]).ravel()
_xa, _wa = np.polynomial.legendre.leggauss(64)
V = THETA1*_xa                           # arc parameter in [-theta1, theta1]
WV = THETA1*_wa


def kernels_vec(ks, ts, a, b):
    """Return dict of arrays (len(ks), len(ts)) for m, Q, bm, bQ, am, aQ."""
    ks = np.asarray(ks, float)[:, None, None]
    ts = np.asarray(ts, float)[None, :, None]
    lk = (ks*np.pi)**2
    mu = KAPPA*lk**(b/2) + GAMMA + 1j*OMEGA
    mub = 0.5*KAPPA*lk**(b/2)*np.log(lk)
    eu, ed = np.exp(1j*THETA1), np.exp(-1j*THETA1)
    rho = 1.0 + U[None, None, :]
    # nodes and weights (including e^{st} ds) for the three pieces
    s_up = rho*eu/ts
    s_dn = rho*ed/ts
    s_ar = np.exp(1j*V)[None, None, :]/ts
    w_up = np.exp(rho*eu)*eu/ts*WU
    w_dn = -np.exp(rho*ed)*ed/ts*WU
    w_ar = np.exp(np.exp(1j*V))*1j*np.exp(1j*V)/ts*WV
    out = {}
    for s, w in ((s_up, w_up), (s_dn, w_dn), (s_ar, w_ar)):
        sa = s**a
        D = sa + mu
        ls = np.log(s)
        g = {'m': s**(a-1)/D, 'Q': 1/(s*D), 'bm': -mub*s**(a-1)/D**2,
             'bQ': -mub/(s*D**2), 'am': mu*s**(a-1)*ls/D**2, 'aQ': -s**(a-1)*ls/D**2}
        for key, val in g.items():
            out[key] = out.get(key, 0) + (val*w).sum(axis=-1)
    return {k_: v/(2j*np.pi) for k_, v in out.items()}


def modal_vec(ks, ts, a, b):
    """h_k, d_alpha h_k, d_beta h_k for h0=x(1-x), f=1 (Section 6 data)."""
    K = kernels_vec(ks, ts, a, b)
    h0 = np.array([h0k(k) for k in ks])[:, None]
    f = np.array([fk(k) for k in ks])[:, None]
    return (K['m']*h0 + K['Q']*f, K['am']*h0 + K['aQ']*f, K['bm']*h0 + K['bQ']*f)

"""Time-domain checks of Proposition 5.1 (beta) and Proposition 5.2 (alpha):
    S_beta,k(t) = -mu_beta * int_0^t q_k(r) h_k(t-r) dr
    S_alpha,k(t) = F_k(t) - mu * int_0^t q_k(r) F_k(t-r) dr,  F_k = J_1^alpha (f_k - mu h_k)
compared with the kernel formulas of Theorem 4.2 (dhk)."""
import numpy as np, warnings
from multiprocessing import Pool
from scipy.integrate import quad
from scipy.special import gamma, digamma
from kernels import *
warnings.simplefilter('ignore')
A0, B0 = 0.6, 1.5
OPT = dict(epsabs=1e-13, epsrel=1e-10, limit=200)


from ts import ts_nodes
_X, _OMX, _W = ts_nodes()


def cq(fun, lo, hi):
    """tanh-sinh quadrature on [lo,hi]; fun receives (x, hi-x)."""
    L = hi - lo
    return L*sum(w*fun(lo+L*x, L*om) for x, om, w in zip(_X, _OMX, _W))


def qk(k, r, a=A0, b=B0):              # q_k(r) * r^(1-a)  (smooth near r=0)
    return contour(lambda s: 1/(s**a+mu(k, b)), r)*r**(1-a)


def conv_q(k, t, g, a=A0):
    """int_0^t q_k(r) g(t-r) dr, substitution r=u^(1/a): q(r)dr = [q(r) r^(1-a)] du / a."""
    # tail-safe: t - u^(1/a) computed from (t^a - u) when u is close to t^a
    def integrand(u, om):
        r = u**(1/a)
        tr = t - r if om > 1e-3*t**a else t*(1-(1-om/t**a)**(1/a))
        return qk(k, r)*g(tr)/a
    return cq(integrand, 0.0, t**a)


def F(k, s, a=A0):
    """J_1^a (f_k - mu h_k)(s); r=u^(1/a): r^(a-1)dr=du/a, log r = log(u)/a."""
    if s == 0:
        return 0j
    m_ = mu(k, B0)
    def g(u, om):
        r = u**(1/a)
        sr = s - r if om > 1e-3*s**a else s*(1-(1-om/s**a)**(1/a))
        hv = hk(k, sr, a, B0) if sr > 0 else h0k(k)
        return (np.log(u)/a - digamma(a))*(fk(k) - m_*hv)
    return cq(g, 0.0, s**a)/(a*gamma(a))


def case(args):
    k, t = args
    h, Sa, Sb = dhk(k, t, A0, B0)
    hfun = lambda s: hk(k, s, A0, B0) if s > 0 else h0k(k)
    Fc = lambda s: F(k, s) if s > 0 else 0j
    Sb_conv = -mu_beta(k, B0)*conv_q(k, t, hfun)
    Sa_conv = F(k, t) - mu(k, B0)*conv_q(k, t, Fc)
    return k, t, Sb, Sb_conv, abs(Sb-Sb_conv)/abs(Sb), Sa, Sa_conv, abs(Sa-Sa_conv)/abs(Sa)


if __name__ == '__main__':
    cases = [(1, 0.25), (1, 1.0), (3, 0.5), (5, 1.0)]
    with Pool(2) as p:
        out = p.map(case, cases)
    for o in out:
        print("k=%d t=%.2f | beta: rel.diff=%.2e | alpha: rel.diff=%.2e" % (o[0], o[1], o[4], o[7]))
        print("    S_beta formula %s  conv %s" % (o[2], o[3]))
        print("    S_alpha formula %s  conv %s" % (o[5], o[6]))

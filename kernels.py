"""Kernel evaluation for Section 6 (numerical illustration).

Problem: Omega=(0,1), lambda_k=(k pi)^2, phi_k=sqrt(2) sin(k pi x),
h0(x)=x(1-x), f(x,t)=1.
mu_k(beta)=kappa*lambda_k^(beta/2)+gamma+i*omega.

Modal solution with time-constant forcing f_k:
    h_k(t) = m_k(t) h0_k + Q_k(t) f_k,  Q_k(t)=int_0^t q_k(r) dr.
All kernels and their alpha/beta derivatives are evaluated with the
contour representation of Lemma 2.8 on Gamma_{1/t}:
    (1/2 pi i) int_{Gamma_R} e^{st} g(s) ds,
with Laplace-domain symbols
    m      : s^(a-1)/(s^a+mu)
    Q      : s^(-1)/(s^a+mu)
    d_b m  : -mu_b s^(a-1)/(s^a+mu)^2
    d_b Q  : -mu_b s^(-1)/(s^a+mu)^2
    d_a m  :  mu s^(a-1) log s/(s^a+mu)^2
    d_a Q  : -s^(a-1) log s/(s^a+mu)^2
"""
import numpy as np
from scipy.integrate import quad

KAPPA, GAMMA, OMEGA, T = 0.05, 0.2, np.pi, 1.0
ALPHA_RANGE = (0.5, 0.7)   # K = [0.5,0.7] x [1.3,1.7]
BETA_RANGE = (1.3, 1.7)

lam1 = np.pi**2
ell = min(lam1**(BETA_RANGE[0]/2), lam1**(BETA_RANGE[1]/2))
THETA0 = np.arctan(abs(OMEGA)/(KAPPA*ell))
TH_UP = min(np.pi, (np.pi-THETA0)/ALPHA_RANGE[1])
THETA1 = 0.5*(np.pi/2 + TH_UP)          # pi/2 < theta1 < min(pi,(pi-theta0)/alpha_+)
ETA = min(np.pi/2, np.pi-THETA0-ALPHA_RANGE[1]*THETA1)
assert np.pi/2 < THETA1 < TH_UP and ETA > 0


def lam(k):
    return (k*np.pi)**2


def mu(k, beta):
    return KAPPA*lam(k)**(beta/2) + GAMMA + 1j*OMEGA


def mu_beta(k, beta):
    return 0.5*KAPPA*lam(k)**(beta/2)*np.log(lam(k))


def h0k(k):
    return 2*np.sqrt(2)*(1-(-1)**k)/(k*np.pi)**3


def fk(k):
    return np.sqrt(2)*(1-(-1)**k)/(k*np.pi)


def symbols(a, m_, mb):
    """Laplace symbols (as functions of s) for the six kernels."""
    return {
        'm':  lambda s: s**(a-1)/(s**a+m_),
        'Q':  lambda s: 1/(s*(s**a+m_)),
        'bm': lambda s: -mb*s**(a-1)/(s**a+m_)**2,
        'bQ': lambda s: -mb/(s*(s**a+m_)**2),
        'am': lambda s: m_*s**(a-1)*np.log(s)/(s**a+m_)**2,
        'aQ': lambda s: -s**(a-1)*np.log(s)/(s**a+m_)**2,
    }


def _cquad(fun, lo, hi):
    re = quad(lambda x: fun(x).real, lo, hi, epsabs=1e-15, epsrel=1e-13, limit=400)[0]
    im = quad(lambda x: fun(x).imag, lo, hi, epsabs=1e-15, epsrel=1e-13, limit=400)[0]
    return re + 1j*im


def contour(g, t, th=THETA1):
    """(1/2 pi i) int_{Gamma_{1/t}} e^{st} g(s) ds, with s = rho e^{i phi}/t."""
    eu, ed = np.exp(1j*th), np.exp(-1j*th)
    up = _cquad(lambda r: np.exp(r*eu)*g(r*eu/t)*eu/t, 1.0, np.inf)
    dn = _cquad(lambda r: np.exp(r*ed)*g(r*ed/t)*ed/t, 1.0, np.inf)
    arc = _cquad(lambda v: np.exp(np.exp(1j*v))*g(np.exp(1j*v)/t)*1j*np.exp(1j*v)/t, -th, th)
    return (up - dn + arc)/(2j*np.pi)


def kernels(k, t, a, b, which=('m', 'Q', 'bm', 'bQ', 'am', 'aQ')):
    sy = symbols(a, mu(k, b), mu_beta(k, b))
    return {w: contour(sy[w], t) for w in which}


def hk(k, t, a, b):
    kk = kernels(k, t, a, b, ('m', 'Q'))
    return kk['m']*h0k(k) + kk['Q']*fk(k)


def dhk(k, t, a, b):
    kk = kernels(k, t, a, b)
    h = kk['m']*h0k(k) + kk['Q']*fk(k)
    Sa = kk['am']*h0k(k) + kk['aQ']*fk(k)
    Sb = kk['bm']*h0k(k) + kk['bQ']*fk(k)
    return h, Sa, Sb

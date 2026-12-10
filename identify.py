"""Section 7 (identification): sensor-average observation, Gram-matrix nondegeneracy,
Gauss-Newton reconstruction of (alpha,beta) from noisy data.
Data: adaptive evaluator, modes k<=401.  Inversion: fast evaluator, modes k<=301 (no inverse crime)."""
import numpy as np, warnings, time, json
from multiprocessing import Pool
from kernels import hk
from fast import modal_vec
warnings.simplefilter('ignore')

TAU, T = 0.1, 1.0
P_TRUE = np.array([0.6, 1.5])
P_INIT = np.array([0.55, 1.40])
KLO, KHI = np.array([0.5, 1.3]), np.array([0.7, 1.7])
xg, wg = np.polynomial.legendre.leggauss(40)
TN = TAU + (T-TAU)*(xg+1)/2            # time nodes on [tau,T]
WT = (T-TAU)/2*wg                       # weights
A_, B_ = 0.2, 0.4                       # sensor region omega=(0.2,0.4)


def wk(k):
    return np.sqrt(2)/((B_-A_)*k*np.pi)*(np.cos(k*np.pi*A_)-np.cos(k*np.pi*B_))


KS_DATA = np.arange(1, 402, 2)
KS_INV = np.arange(1, 302, 2)
W_INV = np.array([wk(k) for k in KS_INV])[:, None]


def nrm(y):
    return np.sqrt(np.sum(WT*abs(y)**2))


def F_and_J(p):
    h, ha, hb = modal_vec(KS_INV, TN, p[0], p[1])
    return (W_INV*h).sum(0), (W_INV*ha).sum(0), (W_INV*hb).sum(0)


def data_mode(k):
    return np.array([hk(k, t, P_TRUE[0], P_TRUE[1]) for t in TN])*wk(k)


def gauss_newton(y, p0, maxit=30, tol=1e-12):
    p = p0.copy(); hist = []
    for it in range(maxit):
        F, Ja, Jb = F_and_J(p)
        r = y - F
        sw = np.sqrt(WT)
        A = np.vstack([np.concatenate([(sw*Ja).real, (sw*Ja).imag]),
                       np.concatenate([(sw*Jb).real, (sw*Jb).imag])]).T
        rr = np.concatenate([(sw*r).real, (sw*r).imag])
        d = np.linalg.lstsq(A, rr, rcond=None)[0]
        p = np.clip(p + d, KLO, KHI)
        hist.append(np.abs(d).sum())
        if np.abs(d).sum() < tol:
            break
    return p, it+1, nrm(y - F_and_J(p)[0])


if __name__ == '__main__':
    t0 = time.time()
    with Pool(2) as pool:
        y_exact = np.array(pool.map(data_mode, KS_DATA)).sum(0)
    print('data generated in %.0fs, ||y||=%.4e' % (time.time()-t0, nrm(y_exact)))
    F0, Ja, Jb = F_and_J(P_TRUE)
    model_err = nrm(F0-y_exact)/nrm(y_exact)
    print('relative model discrepancy (301 vs 401 modes, fast vs adaptive): %.2e' % model_err)
    G = np.array([[np.sum(WT*(np.conj(u)*v).real) for v in (Ja, Jb)] for u in (Ja, Jb)])
    ev = np.linalg.eigvalsh(G)
    th = np.linspace(0, 2*np.pi, 20001)
    V = np.stack([np.cos(th), np.sin(th)]); V = V/np.abs(V).sum(0)   # l1-unit circle
    c0 = min(nrm(V[0, i]*Ja+V[1, i]*Jb) for i in range(0, 20001, 10))
    print('Gram eigenvalues', ev, 'cond %.2e' % (ev[1]/ev[0]), 'c0(l1)=%.4e' % c0)
    rng = np.random.default_rng(20261210)
    levels = [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4]
    NREP = 5
    rows = []
    # noise-free reconstruction (model error only)
    p, it, res = gauss_newton(y_exact, P_INIT)
    print('noise-free: p=%s err=%.2e it=%d' % (p, np.abs(p-P_TRUE).sum(), it))
    rows.append(dict(rel=0.0, delta=0.0, err_mean=float(np.abs(p-P_TRUE).sum()), err_max=float(np.abs(p-P_TRUE).sum()), it=it))
    for lv in levels:
        errs = []; its = []
        for rep in range(NREP):
            eta = rng.standard_normal(len(TN)) + 1j*rng.standard_normal(len(TN))
            delta = lv*nrm(y_exact)
            y = y_exact + delta*eta/nrm(eta)
            p, it, res = gauss_newton(y, P_INIT)
            errs.append(np.abs(p-P_TRUE).sum()); its.append(it)
        rows.append(dict(rel=lv, delta=float(lv*nrm(y_exact)), err_mean=float(np.mean(errs)),
                         err_max=float(np.max(errs)), it=int(np.max(its))))
        print('rel noise %.0e delta=%.3e  mean err=%.3e  max err=%.3e  ratio max/delta=%.2f  its<=%d' %
              (lv, lv*nrm(y_exact), np.mean(errs), np.max(errs), np.max(errs)/(lv*nrm(y_exact)), np.max(its)))
    json.dump(dict(rows=rows, G=G.tolist(), ev=ev.tolist(), c0=c0, model_err=model_err,
                   ynorm=nrm(y_exact)), open('identify.json', 'w'), indent=1)
    print('total %.0fs' % (time.time()-t0))

"""Theorem 4.2 derivative formulas vs central finite differences; truncation study.
Outputs: results_fd.npz"""
import numpy as np, warnings, time
from multiprocessing import Pool
from kernels import *

warnings.simplefilter('ignore')
A0, B0 = 0.6, 1.5
KMAX = 401                       # modes k=1..401 (odd k nonzero): 201 nonzero modes
KS = np.arange(1, KMAX+1, 2)
TS = np.concatenate([np.logspace(-6, -2, 21)[:-1], np.linspace(0.01, 1.0, 30)])   # 50 times, log-spaced near t=0
DELTAS = [1e-2, 1e-3, 1e-4]


def work(k):
    out = np.zeros((len(TS), 3 + 4*len(DELTAS)), dtype=complex)
    for i, t in enumerate(TS):
        h, Sa, Sb = dhk(k, t, A0, B0)
        row = [h, Sa, Sb]
        for d in DELTAS:
            row += [hk(k, t, A0+d, B0), hk(k, t, A0-d, B0),
                    hk(k, t, A0, B0+d), hk(k, t, A0, B0-d)]
        out[i] = row
    return out


if __name__ == '__main__':
    t0 = time.time()
    with Pool(2) as p:
        res = np.array(p.map(work, KS))       # shape (modes, times, cols)
    np.savez('results_fd.npz', res=res, KS=KS, TS=TS, DELTAS=np.array(DELTAS))
    print('done in %.0fs' % (time.time()-t0), res.shape)

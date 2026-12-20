"""Adversarial test of Thm 4.1(3): maximise ||w(s*)-x1|| over polygonal unit-speed curves that stay outside the growing disc."""
import numpy as np
from scipy.optimize import minimize
from check_main import Geo, E_exact
rng = np.random.default_rng(1)
for (q, gm, L) in [(.5, 4/3, .977508), (.5, 1.1, .9), (.25, 1.6, 2.775511), (.5, 1.25, 1.0)]:
    g = Geo(q, L); E, br, u0, ss = E_exact(g, gm, True)
    x1 = np.array([1-gm, 0.0])
    Rt = np.linalg.norm(g.z(u0) - x1) + (ss - u0)
    n = 80; h = ss/n; sn = h*np.arange(1, n+1)
    Rn = np.array([g.R(s) for s in sn])
    def path(th):
        return np.cumsum(h*np.stack([np.cos(th), np.sin(th)], 1), axis=0)
    obj = lambda th: -np.linalg.norm(path(th)[-1] - x1)
    con = {'type': 'ineq', 'fun': lambda th: np.linalg.norm(path(th) - np.array([2.0, 0]), axis=1) - Rn}
    best = -np.inf
    starts = [np.array([np.arctan2(g.T(s)[1], g.T(s)[0]) for s in sn - h/2])]
    starts += [rng.uniform(np.pi/2, np.pi, n) for _ in range(6)] + [np.full(n, a) for a in (np.pi, 2.5, 2.0)]
    for th0 in starts:
        r = minimize(obj, th0, constraints=[con], method='SLSQP', options={'maxiter': 500, 'ftol': 1e-12})
        if con['fun'](r.x).min() > -1e-9: best = max(best, -r.fun)
    print('q=%.2f g=%.3f L=%.3f branch %s: s*=%.4f  R_targ=%.6f  best polygonal curve found=%.6f  (trivial bound s*+g-1=%.4f)' % (
        q, gm, L, br, ss, Rt, best, ss+gm-1))

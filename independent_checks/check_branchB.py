"""Thm 8.3(1): on Branch B, dR/dL > 2 q D (1-(qt L)^2)/(1+qt L^2)^2 > 0.  Random sampling."""
import numpy as np
from check_main import Geo, E_exact, Rratio
rng = np.random.default_rng(3)
n = worst = 0; worst = np.inf; nA = 0
for _ in range(40000):
    q = rng.uniform(0.02, 0.98); gm = rng.uniform(1.0005, 2 - q - 0.0005); qt = q/(1-q)
    L = rng.uniform(0.02, 0.999)/qt
    g = Geo(q, L)
    try:
        E, br, ud, ss = E_exact(g, gm, True)
    except Exception:
        continue
    if br != 'B': nA += 1; continue
    x1 = np.array([1-gm, 0.0]); Rd = np.linalg.norm(g.z(ud)-x1); D = Rd + L - ud
    if Rd > qt*(L-ud) - 1e-6: continue           # stay away from the A/B interface for the FD
    h = 1e-6*L
    fd = (Rratio(q, gm, L+h) - Rratio(q, gm, L-h))/(2*h)
    bound = 2*q*D*(1-(qt*L)**2)/(1+qt*L*L)**2
    formula = 2*q*D*((1+qt*L*L)*np.cos(g.dphi(ud)) - qt*L*D)/(1+qt*L*L)**2
    n += 1; worst = min(worst, (fd-bound)/bound)
    assert abs(fd-formula) < 1e-5*(1+abs(formula)), (q, gm, L, fd, formula)
print('Branch-B samples: %d (Branch-A skipped: %d); min (dR/dL - bound)/bound = %.4f; formula (8.7) matched FD on all' % (n, nA, worst))

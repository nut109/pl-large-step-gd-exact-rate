"""Float sanity checks of the two analytic premises the exact B&B verifiers take from the paper.

(a) chi(.; L) has a single sign change on the pre-cut arc (0, s_cut]  (Thm 3.1), which is what makes
    "chi(s0) > 0" equivalent to "s0 is before the detachment point u_d" in the B&B test-point bound.
(b) In Phase III, R(L) < (gamma-1)^2 also on (0, L_min), the range the B&B does not cover (Lemma L5),
    with R(L) -> (gamma-1)^2 as L -> 0+ (so sup_{L>0} R equals (gamma-1)^2 and is not attained).
Floating point only: evidence, not proof.
"""
import numpy as np
from check_main import Geo, GeoCvx, Rratio

rng = np.random.default_rng(7)
bad = 0; n_cases = 0; n_with_root = 0
for _ in range(4000):
    q = rng.uniform(0.02, 0.98); gm = rng.uniform(1.0, 2.0 - q); cvx = bool(rng.integers(2))
    L = rng.uniform(1e-3, 1.0) * (1 - q) / q
    g = GeoCvx(q, L) if cvx else Geo(q, L)
    x1 = np.array([1 - gm, 0.0])
    s = np.linspace(1e-9 * L, g.scut, 2001)
    chi = np.array([float(np.dot(g.z(u) - x1, g.N(u))) for u in s])
    sgn = np.sign(chi[np.abs(chi) > 1e-13])
    changes = int(np.sum(sgn[1:] != sgn[:-1]))
    n_cases += 1; n_with_root += (changes >= 1)
    if changes > 1 or (changes == 1 and sgn[0] < 0):
        bad += 1; print("VIOLATION", q, gm, L, cvx, changes)
print(f"(a) chi sign scan: {n_cases} random (q,gamma,L,class) cases, {n_with_root} with a root on (0,s_cut], violations={bad}")

ok = True
for q, gm, cvx, Lmin in [(.5, 1.42, True, .1), (.5, 1.5, False, .1), (.25, 1.72, False, .2)]:
    t = (gm - 1) ** 2
    Ls = np.geomspace(1e-3, Lmin, 400)
    gaps = np.array([t - Rratio(q, gm, L, cvx) for L in Ls])
    ok &= bool(np.all(gaps > 0))
    print(f"(b) q={q} gamma={gm} {'CVX' if cvx else 'NCVX'}: min[(gamma-1)^2 - R(L)] on [1e-3,{Lmin}] = {gaps.min():.3e} (>0), "
          f"gap at L=1e-3: {gaps[0]:.3e}, gap/L^2 at L=1e-3: {gaps[0] / 1e-6:.4f}")
print("PREMISE CHECKS", "OK" if (bad == 0 and ok) else "FAILED")
raise SystemExit(0 if (bad == 0 and ok) else 1)

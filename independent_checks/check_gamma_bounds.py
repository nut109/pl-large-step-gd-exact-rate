"""Float test of the two lemmas behind code/certify_gamma_opt.py (evidence, not proof).

For the extremizer f_i at (gamma_i, L_i), with E_i = f_i(x1), f0_i = f_i(x0) and
m_i = <prox(x1) - x1, e1> (m_i = z_x(s*) - x1_x on Branch A, m_i = q*D*T_x(u_d) on Branch B):
  convex class:  Phi_cvx(gamma) >= (E_i + m_i*(gamma - gamma_i)) / f0_i                     for all gamma,
  general class: Phi(gamma)     >= (E_i + m_i*(gamma - gamma_i) - (gamma - gamma_i)^2/2) / f0_i.
Also checks that m_i/f0_i equals dPhi/dgamma (envelope theorem) at the maximising L, and that the
certified enclosures printed by code/certify_gamma_opt.py contain the float values.
"""
import numpy as np
from check_main import Geo, GeoCvx, E_exact, Phi

def point(q, gm, L, cvx):
    g = GeoCvx(q, L) if cvx else Geo(q, L)
    E, br, u, ss = E_exact(g, gm, True)
    x1 = np.array([1 - gm, 0.0]); f0 = 0.5 + g.qt / 2 * L * L
    if br == 'A':
        m = g.z(ss)[0] - x1[0]
    else:
        D = float(np.linalg.norm(g.z(u) - x1)) + L - u
        m = q * D * g.T(u)[0]
    return E, f0, m

rng = np.random.default_rng(3); worst = 0.0; worst_env = 0.0; n = 0
for q in (0.5, 0.25, 0.1, 0.8):
    for cvx in (True, False):
        grid = np.linspace(1.001, 2 - q - 1e-3, 41)
        phi = np.array([Phi(q, g, cvx, n=1500)[0] for g in grid])
        for _ in range(12):
            gi = rng.uniform(1.01, 2 - q - 0.01)
            v, Ls = Phi(q, gi, cvx, n=1500)
            for L in (Ls, Ls * rng.uniform(0.5, 1.0)):
                E, f0, m = point(q, gi, L, cvx)
                d = grid - gi
                lb = (E + m * d - (0.0 if cvx else 0.5) * d * d) / f0
                worst = max(worst, float(np.max(lb - phi))); n += 1
            h = 1e-5
            fd = (Phi(q, gi + h, cvx, n=1500)[0] - Phi(q, gi - h, cvx, n=1500)[0]) / (2 * h)
            E, f0, m = point(q, gi, Ls, cvx)
            if abs(v - (gi - 1) ** 2) > 1e-6:      # envelope formula needs an attained maximiser (Phase II)
                worst_env = max(worst_env, abs(fd - m / f0))
print(f"lower-bound lemmas: {n} extremizers x 41 gammas, max(lower bound - Phi) = {worst:.2e} (must be <= ~1e-9)")
print(f"envelope identity dPhi/dgamma = m/f0: max abs deviation {worst_env:.2e}")

encl = [  # (q, gamma, cvx, lo, hi) from logs/certify_gamma_opt.log
    (1/3, 1.3, False, 0.3645697863, 0.3645697927), (1/3, 1.3, True, 0.3449008956, 0.3449009022),
    (0.8, 1.1, False, 0.0261990182, 0.0261990263), (0.8, 1.1, True, 0.0250986686, 0.0250986731),
    (1/21, 1.5, False, 0.8773367986, 0.8773368037), (1/21, 1.5, True, 0.8638793649, 0.8638793716),
    (1/21, 1.9, False, 0.8742528943, 0.8742529039), (1/21, 1.9, True, 0.8334161745, 0.8334161838),
]
ok = worst <= 1e-8 and worst_env <= 1e-4
for q, g, cvx, lo, hi in encl:
    v = Phi(q, g, cvx, n=4000)[0]
    inside = lo - 2e-9 <= v <= hi + 2e-9
    ok &= inside
    print(f"q={q:.5f} gamma={g} {'CVX' if cvx else 'NCVX'}: float Phi={v:.10f} in [{lo}, {hi}]: {inside}")
print("GAMMA BOUND CHECKS", "OK" if ok else "FAILED")
raise SystemExit(0 if ok else 1)

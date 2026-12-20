import math
import numpy as np
from scipy.optimize import brentq, minimize_scalar

def analyze_case(q, gamma, L):
    qt = q / (1.0 - q)
    A = 1.0 + 0.5 * qt * L * L
    alpha_q = 2.0 * q / (1.0 + q)
    c = math.sqrt(qt * (qt + 0.5) / A)
    x1 = np.array([1.0 - gamma, 0.0])

    def R_bar(s):
        tau = L - s
        return 2.0 * math.sqrt(A - 0.5 * qt * tau * tau)

    def eta(s):
        tau = L - s
        u = min(1.0, c * tau)
        if u >= 1.0 - 1e-15:
            return math.pi / 2.0
        return math.atan(math.sqrt(alpha_q) * u / math.sqrt(1.0 - u * u))

    def F(tau):
        u = min(1.0, c * tau)
        if u >= 1.0 - 1e-15:
            return math.pi / (2.0 * math.sqrt(alpha_q)) - math.pi / 2.0
        return math.asin(u) / math.sqrt(alpha_q) - math.atan(math.sqrt(alpha_q) * u / math.sqrt(1.0 - u * u))

    FL = F(L)
    eta0 = eta(0.0)
    theta0 = math.pi / 2.0 + eta0
    uL = min(1.0, c * L)

    def alpha_bar(s):
        return FL - F(L - s)

    def theta(s):
        u = min(1.0, c * (L - s))
        return math.pi / 2.0 + eta0 - (math.asin(uL) - math.asin(u)) / math.sqrt(alpha_q)

    def z_bar(s):
        r = R_bar(s)
        a = alpha_bar(s)
        return np.array([2.0 - r * math.cos(a), r * math.sin(a)])

    def T(s):
        th = theta(s)
        return np.array([math.cos(th), math.sin(th)])

    def N(s):
        th = theta(s)
        return np.array([math.sin(th), -math.cos(th)])

    def chi(s):
        return float(np.dot(z_bar(s) - x1, N(s)))

    def sigma(s):
        return float(np.dot(z_bar(s) - x1, T(s)))

    def max_dist_on_front(s):
        # max over u in [0, s] of ||z_bar(u) + (s-u)*T(u) - x1||
        if s <= 1e-15:
            return abs(1.0 - gamma), 0.0
        us = np.linspace(0.0, s, 400)
        dists = [np.linalg.norm(z_bar(u) + (s - u) * T(u) - x1) for u in us]
        # also check circular cap and x-axis: (-s, 0) and (2 - R_bar(s), 0)
        d_left = abs(-s - (1.0 - gamma))
        d_right = abs((2.0 - R_bar(s)) - (1.0 - gamma))
        idx = int(np.argmax(dists))
        return max(dists[idx], d_left, d_right), us[idx]

    def E_of_s(s):
        d, _ = max_dist_on_front(s)
        return 0.5 * qt * (L - s)**2 + 0.5 * d**2

    s_vert = brentq(lambda s: theta(s) - math.pi / 2.0, 0.0, L)
    ss = np.linspace(0.0, s_vert, 200)
    Es = [E_of_s(s) for s in ss]
    best_i = int(np.argmin(Es))
    s_best = ss[best_i]
    d_best, u_best = max_dist_on_front(s_best)

    # Also check global E(s) over [0, L]
    ssL = np.linspace(0.0, L, 200)
    EsL = [E_of_s(s) for s in ssL]
    best_iL = int(np.argmin(EsL))

    denom = 0.5 + 0.5 * qt * L * L
    triv = max(1.0 - gamma * q, gamma - 1.0)**2
    return {
        "q": q, "gamma": gamma, "L_frac": L * qt, "L": L,
        "s_vert": s_vert, "s_best_sv": s_best, "u_best": u_best,
        "s_best_L": ssL[best_iL],
        "E_best_ratio": Es[best_i] / denom,
        "E_bestL_ratio": EsL[best_iL] / denom,
        "triv": triv,
        "chi_s_best": chi(s_best),
        "sigma_s_best": sigma(s_best),
        "theta_s_best": theta(s_best),
        "z_bar_s_best": z_bar(s_best).tolist(),
        "d_best": d_best,
        "qt_L_minus_s": qt * (L - s_best),
    }

print("=== Test (q=0.5, gamma=4/3) across L_frac ===")
for Lf in [0.05, 0.2, 0.4, 0.6, 0.8, 0.95, 1.0]:
    r = analyze_case(0.5, 4.0/3.0, Lf / 1.0)
    print(f"Lf={Lf:.2f}: s_best={r['s_best_sv']:.4f}, u_best={r['u_best']:.4f}, s_vert={r['s_vert']:.4f}, "
          f"ratio={r['E_best_ratio']:.6f} (triv={r['triv']:.6f}), chi(s*)={r['chi_s_best']:.4f}, "
          f"d={r['d_best']:.4f}, qt(L-s*)={r['qt_L_minus_s']:.4f}")

print("\n=== Test (q=0.01, gamma=1.495) across L_frac ===")
qt = 0.01 / 0.99
for Lf in [0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]:
    r = analyze_case(0.01, 1.495, Lf / qt)
    print(f"Lf={Lf:.2f}: s_best={r['s_best_sv']:.4f}, u_best={r['u_best']:.4f}, s_vert={r['s_vert']:.4f}, "
          f"ratio={r['E_best_ratio']:.6f} (triv={r['triv']:.6f}), chi(s*)={r['chi_s_best']:.4f}, "
          f"d={r['d_best']:.4f}, qt(L-s*)={r['qt_L_minus_s']:.4f}")

print("\n=== Test (q=0.5, gamma=1.1) and (q=0.5, gamma=1.45) ===")
for gamma in [1.1, 1.45]:
    print(f"--- gamma={gamma} ---")
    for Lf in [0.05, 0.2, 0.5, 0.8, 1.0]:
        r = analyze_case(0.5, gamma, Lf / 1.0)
        print(f"Lf={Lf:.2f}: s_best={r['s_best_sv']:.4f}, u_best={r['u_best']:.4f}, s_vert={r['s_vert']:.4f}, "
              f"ratio={r['E_best_ratio']:.6f} (triv={r['triv']:.6f}), chi(s*)={r['chi_s_best']:.4f}, "
              f"d={r['d_best']:.4f}, qt(L-s*)={r['qt_L_minus_s']:.4f}")

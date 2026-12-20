import math
import numpy as np
from scipy.optimize import brentq

def check_all(q, gamma, L):
    qt = q / (1.0 - q)
    A = 1.0 + 0.5 * qt * L * L
    alpha_q = 2.0 * q / (1.0 + q)
    c = math.sqrt(qt * (qt + 0.5) / A)
    x1 = np.array([1.0 - gamma, 0.0])

    def R_bar(s):
        tau = L - s
        return 2.0 * math.sqrt(max(0.0, A - 0.5 * qt * tau * tau))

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

    # 1. s_vert where theta(s) = pi/2
    s_vert = brentq(lambda s: theta(s) - math.pi / 2.0, 0.0, L)

    # 2. Check sigma and chi on [0, s_vert]
    # Find u_crit in (0, s_vert] if chi(s_vert) <= 0
    chi_sv = chi(s_vert)
    if chi_sv <= 0.0:
        # Note chi(0) >= 0; if L = 1/qt, chi(0) = 0 and chi(eps) > 0
        lo = 0.0
        if abs(chi(0.0)) < 1e-12:
            lo = 1e-9 * s_vert
        u_crit = brentq(chi, lo, s_vert)
    else:
        u_crit = None

    # 3. Define E_true'(s) on [0, s_vert]
    def Ep(s):
        if u_crit is None or s <= u_crit:
            return -qt * (L - s) + sigma(s)
        else:
            d0 = float(np.linalg.norm(z_bar(u_crit) - x1))
            return -qt * (L - s) + d0 + (s - u_crit)

    Ep_0 = Ep(0.0)
    Ep_sv = Ep(s_vert)
    assert Ep_0 < 0, f"Ep(0) >= 0! {Ep_0}"

    if Ep_sv > 0:
        s_star = brentq(Ep, 0.0, s_vert)
    else:
        s_star = None

    u0 = s_star if (u_crit is None or (s_star is not None and s_star <= u_crit)) else u_crit

    # Check sigma(s) > 0 on [u0, s_star] if u0 < s_star, and chi(s) sign on [0, s_star]
    chi_bad = False
    if s_star is not None:
        ts1 = np.linspace(0.0, u0, 50)
        if min(chi(t) for t in ts1) < -1e-10:
            chi_bad = True
        if u0 < s_star:
            ts2 = np.linspace(u0, s_star, 50)
            if max(chi(t) for t in ts2) > 1e-10:
                chi_bad = True

    return {
        "Ep_sv": Ep_sv,
        "s_vert": s_vert,
        "s_star": s_star,
        "u0": u0,
        "u_crit": u_crit,
        "chi_bad": chi_bad,
        "theta_s_star": theta(s_star) if s_star is not None else -1.0,
        "alpha_s_star": alpha_bar(s_star) if s_star is not None else 99.0,
        "z_bar_x_sv": z_bar(s_vert)[0],
        "sigma_sv": sigma(s_vert),
        "qt_L_minus_sv": qt * (L - s_vert),
    }

qs = [1e-4, 0.005, 0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98, 0.999]
gfs = [1e-4, 0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 0.9999]
Lfs = [1e-4, 0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 1.0]

min_Ep_sv = 1e9
min_theta_gap = 1e9
max_alpha = -1e9
n_case1 = 0
n_case2 = 0
n_fail_sv = 0
n_chi_bad = 0
worst_sv_case = None

for q in qs:
    qt = q / (1.0 - q)
    for gf in gfs:
        gamma = 1.0 + gf * (1.0 - q)
        for Lf in Lfs:
            L = Lf / qt
            r = check_all(q, gamma, L)
            if r["Ep_sv"] < min_Ep_sv:
                min_Ep_sv = r["Ep_sv"]
                worst_sv_case = (q, gamma, Lf, r)
            if r["s_star"] is None:
                n_fail_sv += 1
            else:
                min_theta_gap = min(min_theta_gap, r["theta_s_star"] - math.pi / 2.0)
                max_alpha = max(max_alpha, r["alpha_s_star"])
                if r["u0"] < r["s_star"] - 1e-12:
                    n_case1 += 1
                else:
                    n_case2 += 1
                if r["chi_bad"]:
                    n_chi_bad += 1

print(f"Total tested: {len(qs)*len(gfs)*len(Lfs)}")
print(f"n_fail_sv (s* >= s_vert): {n_fail_sv}")
print(f"n_chi_bad: {n_chi_bad}")
print(f"n_case1 (u0 < s*): {n_case1}, n_case2 (u0 = s*): {n_case2}")
print(f"min Ep(s_vert): {min_Ep_sv:.6e}")
print(f"min (theta(s*) - pi/2): {min_theta_gap:.6e}")
print(f"max alpha_bar(s*): {max_alpha:.6f}")
print(f"worst_sv_case: q={worst_sv_case[0]}, gamma={worst_sv_case[1]}, Lf={worst_sv_case[2]}, Ep_sv={worst_sv_case[3]['Ep_sv']:.6e}, s_vert={worst_sv_case[3]['s_vert']:.6e}, s_star={worst_sv_case[3]['s_star']}")

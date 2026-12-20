import math
import numpy as np
from scipy.optimize import brentq

def compute_L2(q, gamma, L):
    qt = q / (1.0 - q)
    A = 1.0 + 0.5 * qt * L * L
    alpha_q = 2.0 * q / (1.0 + q)
    c = math.sqrt(qt * (qt + 0.5) / A)
    x1 = np.array([1.0 - gamma, 0.0])

    def R_bar(s):
        tau = L - s
        return 2.0 * math.sqrt(A - 0.5 * qt * tau * tau)

    def R_bar_p(s):
        tau = L - s
        return qt * tau / math.sqrt(A - 0.5 * qt * tau * tau)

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

    def alpha_bar(s):
        return FL - F(L - s)

    def theta(s):
        tau = L - s
        u = min(1.0, c * tau)
        uL = min(1.0, c * L)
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

    # Find s_vert where theta(s) = pi/2
    s_vert = brentq(lambda s: theta(s) - math.pi / 2.0, 0.0, L)

    # Check chi at 0, s_vert, L
    chi_0 = chi(0.0)
    chi_sv = chi(s_vert)
    chi_L = chi(L)

    # Find u0 (root of chi on [0, L])
    # Wait: check if chi(0) = 0 (when L = 1/qt), then chi > 0 for small u > 0
    us = np.linspace(0, L, 200)
    chis = [chi(u) for u in us]
    # Find where chi goes from positive to negative
    u0 = None
    for i in range(len(us) - 1):
        if chis[i] > 0 and chis[i+1] <= 0:
            u0 = brentq(chi, us[i], us[i+1])
            break
    if u0 is None:
        # Check if chi <= 0 everywhere
        u0 = 0.0 if chi_0 <= 1e-12 else L

    # Compute R_targ(s) = ||z_bar(u0) - x1|| + (s - u0)
    dist_u0 = float(np.linalg.norm(z_bar(u0) - x1))
    s_star_unclamped = (qt * L - dist_u0 + u0) / (1.0 + qt)
    return {
        "q": q, "gamma": gamma, "L": L, "L_frac": L * qt,
        "theta0": theta0, "s_vert": s_vert,
        "chi_0": chi_0, "chi_sv": chi_sv, "chi_L": chi_L,
        "u0": u0, "sigma_u0": sigma(u0),
        "dist_u0": dist_u0,
        "s_star_unclamped": s_star_unclamped,
        "s_star_minus_u0": s_star_unclamped - u0,
        "s_vert_minus_s_star": s_vert - s_star_unclamped,
        "alpha_bar_s_star": alpha_bar(max(0.0, min(L, s_star_unclamped))),
        "theta_s_star": theta(max(0.0, min(L, s_star_unclamped))),
        "theta_u0": theta(u0),
        "alpha_bar_L": alpha_bar(L),
        "theta_L": theta(L),
    }

qs = [0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99]
min_s_minus_u0 = 1e9
min_sv_minus_s = 1e9
max_alpha_s_star = -1e9
max_theta_turn = -1e9
min_theta_s_star = 1e9
anomalies = []

for q in qs:
    qt = q / (1.0 - q)
    for gf in [0.01, 0.2, 0.5, 0.8, 0.99]:
        gamma = 1.0 + gf * (1.0 - q)
        for Lf in [0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 1.0]:
            L = Lf / qt
            res = compute_L2(q, gamma, L)
            min_s_minus_u0 = min(min_s_minus_u0, res["s_star_minus_u0"])
            min_sv_minus_s = min(min_sv_minus_s, res["s_vert_minus_s_star"])
            max_alpha_s_star = max(max_alpha_s_star, res["alpha_bar_s_star"])
            min_theta_s_star = min(min_theta_s_star, res["theta_s_star"])
            max_theta_turn = max(max_theta_turn, res["theta0"] - res["theta_s_star"])
            if res["s_star_minus_u0"] < 0 or res["s_vert_minus_s_star"] < 0 or res["alpha_bar_s_star"] >= math.pi/2:
                anomalies.append(res)

print(f"min(s* - u0) = {min_s_minus_u0:.6e}")
print(f"min(s_vert - s*) = {min_sv_minus_s:.6e}")
print(f"max alpha_bar(s*) = {max_alpha_s_star:.6f} (pi/2 = {math.pi/2:.6f})")
print(f"min theta(s*) = {min_theta_s_star:.6f} (pi/2 = {math.pi/2:.6f})")
print(f"max (theta0 - theta(s*)) = {max_theta_turn:.6f} (pi/2 = {math.pi/2:.6f})")
print(f"num anomalies = {len(anomalies)}")
for a in anomalies[:10]:
    print("ANOMALY:", {k: round(v, 5) if isinstance(v, float) else v for k, v in a.items()})

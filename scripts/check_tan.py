import math
import numpy as np
from scipy.optimize import brentq

def eval_L2(q, gamma, L):
    qt = q / (1.0 - q)
    A = 1.0 + 0.5 * qt * L * L
    alpha_q = 2.0 * q / (1.0 + q)
    c = math.sqrt(qt * (qt + 0.5) / A)

    def R_bar(s):
        tau = L - s
        return 2.0 * math.sqrt(max(0.0, A - 0.5 * qt * tau * tau))

    def F(tau):
        ct = min(1.0, max(-1.0, c * tau))
        t1 = math.asin(ct) / math.sqrt(alpha_q)
        if abs(ct) >= 1.0:
            t2 = math.pi / 2.0 * (1.0 if ct >= 0 else -1.0)
        else:
            t2 = math.atan(math.sqrt(alpha_q) * ct / math.sqrt(1.0 - ct * ct))
        return t1 - t2

    F_L = F(L)
    def theta(s):
        return F_L - F(L - s)

    def eta(s):
        tau = L - s
        ct = min(1.0, max(-1.0, c * tau))
        return F_L - math.asin(ct) / math.sqrt(alpha_q)

    def z_bar(s):
        R = R_bar(s)
        th = theta(s)
        return np.array([2.0 - R * math.cos(th), R * math.sin(th)])

    def T_vec(s):
        e = eta(s)
        return np.array([math.sin(e), math.cos(e)])

    def N_vec(s):
        e = eta(s)
        return np.array([math.cos(e), -math.sin(e)])

    x1 = np.array([1.0 - gamma, 0.0])
    s_vert = L - math.sin(math.sqrt(alpha_q) * F_L) / c

    def g(s):
        return float(np.dot(z_bar(s) - x1, N_vec(s)))

    def Hp(s):
        return float(-qt * (L - s) + np.dot(z_bar(s) - x1, T_vec(s)))

    def d_proj(s):
        return float(np.dot(z_bar(s) - x1, T_vec(s)))

    g_sv = g(s_vert)
    if g_sv < 0:
        s_peak = brentq(d_proj, 0.0, s_vert, xtol=1e-14, rtol=1e-14)
        u_tan = brentq(g, s_peak, s_vert, xtol=1e-14, rtol=1e-14)
    else:
        u_tan = None

    if u_tan is not None and Hp(u_tan) < 0:
        u0 = u_tan
        s_star = u0 - Hp(u0) / (qt + 1.0)
        regime = "tangent"
    else:
        hi = u_tan if u_tan is not None else s_vert
        u0 = brentq(Hp, 0.0, hi, xtol=1e-14, rtol=1e-14)
        s_star = u0
        regime = "arc"

    return {
        "regime": regime, "s_vert": s_vert, "u0": u0, "s_star": s_star,
        "L": L, "s_star_over_svert": s_star / s_vert,
        "s_star_over_L": s_star / L,
        "eta_u0": eta(u0), "eta_sstar": eta(s_star),
        "z1_svert": z_bar(s_vert)[0],
    }

tan_count = 0
arc_count = 0
max_tan_sstar_svert = -1.0
worst_tan = None
tan_exceed_svert = 0
for q in [1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.99]:
    qt = q / (1.0 - q)
    for g_frac in [1e-6, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.95]:
        gamma = 1.0 + g_frac * (1.0 - q)
        for L_frac in [1e-3, 0.05, 0.2, 0.5, 0.8, 0.95, 0.999, 1.0]:
            L = L_frac / qt
            r = eval_L2(q, gamma, L)
            if r["regime"] == "tangent":
                tan_count += 1
                if r["s_star_over_svert"] > max_tan_sstar_svert:
                    max_tan_sstar_svert = r["s_star_over_svert"]
                    worst_tan = (q, gamma, L_frac, r)
                if r["s_star"] >= r["s_vert"]:
                    tan_exceed_svert += 1
            else:
                arc_count += 1

print(f"tan_count={tan_count}, arc_count={arc_count}, tan_exceed_svert={tan_exceed_svert}")
print(f"max_tan_sstar_svert={max_tan_sstar_svert}")
print("worst_tan:", worst_tan)

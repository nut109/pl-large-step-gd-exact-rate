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

    # s_vert where eta(s) = 0
    s_vert = L - math.sin(math.sqrt(alpha_q) * F_L) / c

    # Also check where z_1(s) = 0 (for s > s_vert) or where eta(s) = pi/2
    def g(s):
        return float(np.dot(z_bar(s) - x1, N_vec(s)))

    def Hp(s):
        return float(-qt * (L - s) + np.dot(z_bar(s) - x1, T_vec(s)))

    # On [0, s_vert], Hp(0) = -gamma*qt*L < 0, Hp(s_vert) = +qt*(L - s_vert) > 0
    # Wait: could g(s) become < 0 on (0, s_vert)?
    # Check g'(s) = -kappa(s)*<z(s)-x1, T(s)>.
    # Note at s=0, <z(0)-x1, T(0)> = -(gamma-1)*qt*L < 0, so g'(0) > 0.
    # Let's check g(s_vert) = z_1(s_vert) + gamma - 1.
    # Find u_stat in (0, s_vert):
    # Wait: is Hp strictly increasing on [0, u_tan]? Yes, because H''(s) = qt + 1 + kappa*g(s) > 0 while g >= 0!
    # Check if g has a root in (0, s_vert)
    def d_proj(s):
        return float(np.dot(z_bar(s) - x1, T_vec(s)))

    g_sv = g(s_vert)
    if g_sv < 0:
        # At s=0, d_proj(0) = -(gamma-1)*qt*L < 0. At s_vert, d_proj(s_vert) = z_2(s_vert) > 0.
        # Find unique root s_peak where d_proj(s) = 0; g(s) strictly increases on [0, s_peak] so g(s_peak) > 0!
        s_peak = brentq(d_proj, 0.0, s_vert, xtol=1e-14, rtol=1e-14)
        u_tan = brentq(g, s_peak, s_vert, xtol=1e-14, rtol=1e-14)
    else:
        u_tan = None

    # Check Hp at u_tan (if exists)
    if u_tan is not None and Hp(u_tan) < 0:
        u0 = u_tan
        s_star = u0 - Hp(u0) / (qt + 1.0)
        regime = "tangent"
    else:
        hi = u_tan if u_tan is not None else s_vert
        u0 = brentq(Hp, 0.0, hi, xtol=1e-14, rtol=1e-14)
        s_star = u0
        regime = "arc"

    z0 = z_bar(u0)
    T0 = T_vec(u0)
    v_star = z0 + (s_star - u0) * T0
    E_exact = 0.5 * qt * (L - s_star)**2 + 0.5 * float(np.sum((v_star - x1)**2))
    f0 = 0.5 + 0.5 * qt * L * L
    ratio = E_exact / f0
    return {
        "regime": regime, "s_vert": s_vert, "u0": u0, "s_star": s_star,
        "L": L, "s_star_over_svert": s_star / s_vert,
        "s_star_over_L": s_star / L,
        "E_exact": E_exact, "ratio": ratio, "f0": f0,
        "eta_L": eta(L),
    }

# Test extreme corners to see if s_star can exceed s_vert!
max_ratio_sstar_svert = -1.0
worst_sstar = None
for q in [1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 0.999]:
    qt = q / (1.0 - q)
    for g_frac in [1e-5, 1e-3, 1e-2, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 1 - 1e-4]:
        gamma = 1.0 + g_frac * (1.0 - q)
        for L_frac in [1e-4, 1e-2, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 1.0]:
            L = L_frac / qt
            r = eval_L2(q, gamma, L)
            if r["s_star_over_svert"] > max_ratio_sstar_svert:
                max_ratio_sstar_svert = r["s_star_over_svert"]
                worst_sstar = (q, gamma, L_frac, r)

print("max s_star / s_vert:", max_ratio_sstar_svert)
print("worst s_star case:", worst_sstar)

# Also check (q=0.5, gamma=4/3) across L
print("\nCase q=0.5, gamma=4/3 (trivial LB = 1/9 = 0.111111):")
q = 0.5; gamma = 4.0/3.0; qt = 1.0
best = (0, 0)
for L_frac in np.linspace(0.01, 1.0, 20):
    r = eval_L2(q, gamma, L_frac / qt)
    if r["ratio"] > best[0]:
        best = (r["ratio"], L_frac, r["regime"], r["u0"], r["s_star"], r["s_vert"])
    print(f"L={L_frac:.3f}: ratio={r['ratio']:.6f}, regime={r['regime']}, u0={r['u0']:.4f}, s*={r['s_star']:.4f}, s_vert={r['s_vert']:.4f}")
print("Best:", best)

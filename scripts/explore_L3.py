import math
import numpy as np
from scipy import optimize

def compute_L2_geometry(q, gamma, L):
    qt = q / (1.0 - q)
    A = 1.0 + 0.5 * qt * L * L
    alpha_q = 2.0 * q / (1.0 + q)
    c = math.sqrt(qt * (qt + 0.5) / A)

    def R_bar(s):
        tau = L - s
        return 2.0 * math.sqrt(max(0.0, A - 0.5 * qt * tau * tau))

    def R_bar_p(s):
        tau = L - s
        return qt * tau / math.sqrt(A - 0.5 * qt * tau * tau)

    def F(tau):
        ct = min(1.0, max(0.0, c * tau))
        if ct >= 1.0 - 1e-15:
            return (math.pi / 2.0) / math.sqrt(alpha_q) - math.pi / 2.0
        return math.asin(ct) / math.sqrt(alpha_q) - math.atan(math.sqrt(alpha_q) * ct / math.sqrt(1.0 - ct * ct))

    FL = F(L)
    def alpha_bar(s):
        return FL - F(L - s)

    def theta(s):
        tau = L - s
        ct = min(1.0, max(0.0, c * tau))
        return math.pi / 2.0 - FL + math.asin(ct) / math.sqrt(alpha_q)

    def z_bar(s):
        R = R_bar(s)
        al = alpha_bar(s)
        return np.array([2.0 - R * math.cos(al), R * math.sin(al)])

    def T(s):
        th = theta(s)
        return np.array([math.cos(th), math.sin(th)])

    def N(s):
        th = theta(s)
        return np.array([math.sin(th), -math.cos(th)])

    x1 = np.array([1.0 - gamma, 0.0])

    def chi(u):
        return float(np.dot(z_bar(u) - x1, N(u)))

    def xi(u):
        return float(np.dot(z_bar(u) - x1, T(u)))

    # Find s_vert where theta(s_vert) = pi/2
    # pi/2 - FL + asin(c*(L - s_vert))/sqrt(alpha_q) = pi/2
    # => asin(c*tau_vert) = sqrt(alpha_q) * FL
    arg = math.sqrt(alpha_q) * FL
    if arg >= math.pi / 2.0:
        s_vert = None
    else:
        tau_vert = math.sin(arg) / c
        s_vert = L - tau_vert

    # Check chi on [0, s_vert]
    chi_sv = chi(s_vert) if s_vert is not None else None
    xi_sv = xi(s_vert) if s_vert is not None else None
    E_p_sv = -qt * (L - s_vert) + xi_sv if s_vert is not None else None

    # Find u_crit where chi(u) = 0 on (0, L]
    chi_L = chi(L)
    u_crit = None
    if chi_L <= 0.0:
        # find root after max of chi (which is where xi(u)=0)
        # First check where chi is positive near 0
        u_lo = 1e-12 * L
        # Find where xi crosses 0 or scan
        us = np.linspace(1e-10 * L, L, 200)
        vals = [chi(u) for u in us]
        idx = None
        for i in range(len(vals) - 1):
            if vals[i] > 0 and vals[i+1] <= 0:
                idx = i
                break
        if idx is not None:
            u_crit = optimize.brentq(chi, us[idx], us[idx+1], xtol=1e-14)
    # Check E'(s) for s in [0, s_vert]
    def H_and_Ep(s):
        if u_crit is not None and s >= u_crit:
            D0 = float(np.linalg.norm(z_bar(u_crit) - x1))
            H = D0 + (s - u_crit)
            Ep = -qt * (L - s) + H
            return H, Ep
        else:
            H = float(np.linalg.norm(z_bar(s) - x1))
            Ep = -qt * (L - s) + xi(s)
            return H, Ep

    _, Ep_0 = H_and_Ep(0.0)
    _, Ep_sv_H = H_and_Ep(s_vert)
    s_star = optimize.brentq(lambda s: H_and_Ep(s)[1], 0.0, s_vert, xtol=1e-14)
    H_star, _ = H_and_Ep(s_star)
    E_exact = 0.5 * qt * (L - s_star)**2 + 0.5 * H_star**2
    ratio = E_exact / (0.5 + 0.5 * qt * L * L)
    u0 = min(u_crit, s_star) if u_crit is not None else s_star
    return {
        "s_vert": s_vert,
        "s_star": s_star,
        "u_crit": u_crit,
        "u0": u0,
        "theta_0": theta(0.0),
        "theta_star": theta(s_star),
        "alpha_star": alpha_bar(s_star),
        "Ep_0": Ep_0,
        "Ep_sv": Ep_sv_H,
        "E_exact": E_exact,
        "ratio": ratio,
        "u_crit_lt_s_star": (u_crit is not None and u_crit < s_star),
        "u_crit_lt_s_vert": (u_crit is not None and u_crit < s_vert),
    }

# Test at (q, gamma) = (0.5, 4/3) across L in (0, 1/qt]
q = 0.5
gamma = 4.0 / 3.0
qt = q / (1.0 - q)
print(f"=== q={q}, gamma={gamma:.6f}, 1D bound={(max(1-gamma*q, gamma-1))**2:.8f} ===")
best_ratio = 0.0
best_L = 0.0
for frac in [0.01, 0.1, 0.25, 0.5, 0.7, 0.85, 0.95, 1.0]:
    L = frac / qt
    res = compute_L2_geometry(q, gamma, L)
    print(f"L={L:.4f}: s*={res['s_star']:.4f}, s_vert={res['s_vert']:.4f}, u_crit={res['u_crit']}, "
          f"u0={res['u0']:.4f}, u_crit<s*={res['u_crit_lt_s_star']}, "
          f"Ep_sv={res['Ep_sv']:.4f}, ratio={res['ratio']:.8f}")

# Optimize over L
Ls = np.linspace(1e-4 / qt, 1.0 / qt, 500)
ratios = [compute_L2_geometry(q, gamma, L)['ratio'] for L in Ls]
imax = int(np.argmax(ratios))
print(f"Max over L at (0.5, 4/3): L={Ls[imax]:.6f}, ratio={ratios[imax]:.10f} (vs 1/9={1/9:.10f})")

# Broad sweep across (q, gamma, L)
min_Ep_sv = 1e9
max_alpha_star = -1e9
min_theta_star = 1e9
count_u_crit_lt_s_star = 0
count_u_crit_ge_s_star = 0
count_no_u_crit = 0
total = 0
for q in [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99]:
    qt = q / (1.0 - q)
    for g_frac in [0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99]:
        gamma = 1.0 + g_frac * (1.0 - q)
        for L_frac in [1e-4, 0.05, 0.2, 0.5, 0.8, 0.99, 1.0]:
            L = L_frac / qt
            res = compute_L2_geometry(q, gamma, L)
            total += 1
            min_Ep_sv = min(min_Ep_sv, res["Ep_sv"])
            max_alpha_star = max(max_alpha_star, res["alpha_star"])
            min_theta_star = min(min_theta_star, res["theta_star"])
            if res["u_crit"] is None:
                count_no_u_crit += 1
            elif res["u_crit"] < res["s_star"]:
                count_u_crit_lt_s_star += 1
            else:
                count_u_crit_ge_s_star += 1

print(f"\nSweep ({total} points):")
print(f"min E'(s_vert) = {min_Ep_sv:.6e}")
print(f"max alpha_bar(s*) = {max_alpha_star:.6f} (pi/2 = {math.pi/2:.6f})")
print(f"min theta(s*) = {min_theta_star:.6f} (pi/2 = {math.pi/2:.6f})")
print(f"u_crit < s*: {count_u_crit_lt_s_star}, u_crit >= s*: {count_u_crit_ge_s_star}, no u_crit: {count_no_u_crit}")

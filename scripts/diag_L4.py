import math
import numpy as np

def analyze_case(q, gamma, L):
    qt = q / (1.0 - q)
    A = 1.0 + 0.5 * qt * L * L
    alpha_q = 2.0 * q / (1.0 + q)
    c = math.sqrt(qt * (qt + 0.5) / A)

    def R_bar(s):
        tau = L - s
        return 2.0 * math.sqrt(max(0.0, A - 0.5 * qt * tau * tau))

    def R_bar_p(s):
        tau = L - s
        return 2.0 * qt * tau / R_bar(s)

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

    # Scan s in [0, L]
    ss = np.linspace(0, L, 2001)
    # Find s_vert (where eta(s) = 0, i.e. T_1(s) = 0)
    # Find s_z1zero (where z_1(s) = 0 for s > 0)
    # Find s_pend1zero (where z_1(s) + (L-s)*T_1(s) = 0)
    # Find u_tan (where <z(u) - x1, N(u)> = 0)
    # Find u_stat (where -qt*(L-u) + <z(u) - x1, T(u)> = 0)
    # Also find s where eta(s) = pi/2 (T_2 = 0)
    # Also find s where <2*e1 - 0, N(s)> = 0 (i.e. N_1(s) = 0 -> eta = pi/2)
    # Wait: <2*e1 - p_end, N(s)> = <2*e1 - z(s), N(s)> = sigma_max(s) > 0 ALWAYS!

    s_vert = None
    s_pend1 = None
    s_z1 = None
    u_tan = None
    u_stat = None

    prev_eta = eta(0)
    prev_g = np.dot(z_bar(0) - x1, N_vec(0))
    prev_Hp = -qt * L + np.dot(z_bar(0) - x1, T_vec(0))
    prev_p1 = z_bar(0)[0] + L * T_vec(0)[0]
    prev_z1 = 0.0

    for s in ss[1:]:
        e = eta(s)
        z = z_bar(s)
        T = T_vec(s)
        N = N_vec(s)
        g = np.dot(z - x1, N)
        Hp = -qt * (L - s) + np.dot(z - x1, T)
        p1 = z[0] + (L - s) * T[0]

        if s_vert is None and prev_eta <= 0 < e:
            s_vert = s
        if s_pend1 is None and prev_p1 <= 0 < p1:
            s_pend1 = s
        if s_z1 is None and s > 1e-4 * L and prev_z1 <= 0 < z[0]:
            s_z1 = s
        if u_tan is None and prev_g >= 0 > g:
            u_tan = s
        if u_stat is None and prev_Hp <= 0 < Hp:
            u_stat = s

        prev_eta, prev_g, prev_Hp, prev_p1, prev_z1 = e, g, Hp, p1, z[0]

    # Determine u0 and s*
    # Candidates for u0: min of u_tan and u_stat
    cands = [u for u in [u_tan, u_stat] if u is not None]
    u0 = min(cands) if cands else L
    z0 = z_bar(u0)
    T0 = T_vec(u0)
    N0 = N_vec(u0)
    Hp0 = -qt * (L - u0) + np.dot(z0 - x1, T0)
    s_star = u0 + max(0.0, -Hp0 / (qt + 1.0))
    p_end = z0 + (L - u0) * T0

    return {
        "q": q, "gamma": gamma, "L": L, "qt": qt, "L_frac": L * qt,
        "u0": u0, "s_star": s_star, "u_tan": u_tan, "u_stat": u_stat,
        "s_vert": s_vert, "s_pend1": s_pend1, "s_z1": s_z1,
        "eta_u0": eta(u0), "eta_0": eta(0), "turn_u0": eta(u0) - eta(0),
        "p_end": p_end, "z0": z0,
        "dot_z0_T0": float(np.dot(z0, T0)),
        "sigma_0": float(np.dot(-z0, N0)),
        "sigma_max": float(np.dot(np.array([2.0, 0.0]) - z0, N0)),
        "dot_2e1_N0": float(2.0 * N0[0]),
        "eta_L": eta(L),
        "T0_1": float(T0[0]), "T0_2": float(T0[1]),
    }

# Test a wide grid
max_p_end_1 = -1e9
min_p_end_2 = 1e9
min_dot_z0_T0 = 1e9
max_turn = -1e9
max_eta_u0 = -1e9
min_dot_2e1_N0 = 1e9
u0_gt_svert = 0
u0_gt_spend1 = 0
s_star_gt_svert = 0
s_star_gt_spend1 = 0
s_star_gt_L = 0
total = 0

worst_cases = []
for q in [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99]:
    qt = q / (1.0 - q)
    for g_frac in [0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99]:
        gamma = 1.0 + g_frac * (1.0 - q)
        for L_frac in [0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 1.0]:
            L = L_frac / qt
            res = analyze_case(q, gamma, L)
            total += 1
            if res["p_end"][0] > max_p_end_1:
                max_p_end_1 = res["p_end"][0]
            if res["p_end"][1] < min_p_end_2:
                min_p_end_2 = res["p_end"][1]
            if res["dot_z0_T0"] < min_dot_z0_T0:
                min_dot_z0_T0 = res["dot_z0_T0"]
            if res["turn_u0"] > max_turn:
                max_turn = res["turn_u0"]
            if res["eta_u0"] > max_eta_u0:
                max_eta_u0 = res["eta_u0"]
                worst_eta = res
            if res["dot_2e1_N0"] < min_dot_2e1_N0:
                min_dot_2e1_N0 = res["dot_2e1_N0"]
            if res["s_vert"] is not None and res["u0"] > res["s_vert"]:
                u0_gt_svert += 1
            if res["s_pend1"] is not None and res["u0"] > res["s_pend1"]:
                u0_gt_spend1 += 1
            if res["s_vert"] is not None and res["s_star"] > res["s_vert"]:
                s_star_gt_svert += 1
            if res["s_pend1"] is not None and res["s_star"] > res["s_pend1"]:
                s_star_gt_spend1 += 1
            if res["s_star"] > L:
                s_star_gt_L += 1

print(f"Total grid points: {total}")
print(f"max p_end_1: {max_p_end_1:.6f}")
print(f"min p_end_2: {min_p_end_2:.6f}")
print(f"min <z0, T0>: {min_dot_z0_T0:.6f}")
print(f"max turn angle eta(u0)-eta(0): {max_turn:.6f} (pi/2={math.pi/2:.6f})")
print(f"max eta(u0): {max_eta_u0:.6f}")
print(f"min <2e1, N0>: {min_dot_2e1_N0:.6f}")
print(f"u0 > s_vert: {u0_gt_svert}, u0 > s_pend1: {u0_gt_spend1}")
print(f"s_star > s_vert: {s_star_gt_svert}, s_star > s_pend1: {s_star_gt_spend1}, s_star > L: {s_star_gt_L}")
print("Worst eta(u0) case:", {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in worst_eta.items()})

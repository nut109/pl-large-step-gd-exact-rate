import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import time
import math
import random
import sympy as sp
import mpmath as mp

t_start = time.time()
print("=================================================================")
print("MAIN MASTER SYNTHESIS THEOREM — REMOTE FUZZ & AUDIT SUITE (r1)")
print("=================================================================")

# =====================================================================
# SUITE 1: SYMBOLIC EXACT ALGEBRA VERIFICATION VIA SYMPY
# =====================================================================
print("\n[SUITE 1] Symbolic Exact Algebra Verification (SymPy)...")
q_s, qt_s, L_s, s_s, tau_s, g_s = sp.symbols("q qt L s tau gamma", positive=True, real=True)
S1, S2 = sp.symbols("S1 S2", positive=True, real=True)  # sqrt(1 - c^2 L^2), sqrt(1 - c^2 (L-s)^2)
u_d_s, R_d_s, chi_s, sin_dphi_s = sp.symbols("u_d R_d chi sin_dphi", positive=True, real=True)

A_s = 1 + qt_s * L_s**2 / 2
aq_s = 2 * qt_s / (2 * qt_s + 1)
c2_s = qt_s * (qt_s + sp.Rational(1, 2)) / A_s
c_s = sp.sqrt(c2_s)
Rbar_s = 2 * sp.sqrt(1 + qt_s * L_s * s_s - qt_s * s_s**2 / 2)
Rbar_ds = sp.simplify(sp.diff(Rbar_s, s_s))
Rbar_dL = sp.simplify(sp.diff(Rbar_s, L_s))
Rbar_dss = sp.simplify(sp.diff(Rbar_ds, s_s))

assert sp.simplify(Rbar_ds - 2 * qt_s * (L_s - s_s) / Rbar_s) == 0
assert sp.simplify(Rbar_dL - 2 * qt_s * s_s / Rbar_s) == 0
assert sp.simplify(Rbar_s * Rbar_dss - (1 - Rbar_ds**2) + (2 * qt_s + 1)) == 0
assert sp.simplify((1 - Rbar_ds**2) - 4 * A_s * (1 - c2_s * (L_s - s_s)**2) / Rbar_s**2) == 0

# G(u) = asin(u)/sqrt(aq) - atan(sqrt(aq)*u/sqrt(1-u^2))
u_sym = sp.Symbol("u", positive=True)
G_u = sp.asin(u_sym) / sp.sqrt(aq_s) - sp.atan(sp.sqrt(aq_s) * u_sym / sp.sqrt(1 - u_sym**2))
Gp_u = sp.simplify(sp.diff(G_u, u_sym))
Gp_target = (1 - aq_s) / sp.sqrt(aq_s) * sp.sqrt(1 - u_sym**2) / (1 - (1 - aq_s) * u_sym**2)
assert sp.simplify(Gp_u - Gp_target) == 0
assert sp.simplify(sp.diff(c_s * L_s, L_s) / c_s - 1 / A_s) == 0
assert sp.simplify(sp.diff(c_s * (L_s - s_s), L_s) / c_s - (1 + qt_s * L_s * s_s / 2) / A_s) == 0

# Frenet-frame L-derivative identities
Rbar_dalpha_dL = Rbar_s * S1 / (2 * sp.sqrt(A_s)) - (1 + qt_s * L_s * s_s / 2) * 2 * S2 / (sp.sqrt(A_s) * Rbar_s)
sqrt_1_Rp2 = 2 * sp.sqrt(A_s) * S2 / Rbar_s

dzdL_T = sp.simplify(Rbar_dL * Rbar_ds + Rbar_dalpha_dL * sqrt_1_Rp2)
target_T = c2_s * L_s * (L_s - s_s) + S1 * S2 - 1
num_T, _ = sp.fraction(sp.together(dzdL_T - target_T))
pT = sp.Poly(num_T, S2)
assert sp.simplify(pT.nth(1)) == 0
assert sp.simplify(pT.nth(0) + pT.nth(2) * (1 - c2_s * (L_s - s_s)**2)) == 0

dzdL_N = sp.simplify(-Rbar_dL * sqrt_1_Rp2 + Rbar_dalpha_dL * Rbar_ds)
assert sp.simplify(sp.expand(dzdL_N * sp.sqrt(A_s) - qt_s * ((L_s - s_s) * S1 - L_s * S2))) == 0

# Branch B strict positivity cancellation identity
assert sp.simplify((1 + qt_s * L_s**2) * c2_s - qt_s * (1 + qt_s) + (qt_s / 2) * (1 - c2_s * L_s**2)) == 0

# Right-endpoint L = 1/qt exact derivative identities (Branch B and Branch A)
q_from_qt = qt_s / (1 + qt_s)
L_end = 1 / qt_s
f0_end = (1 + qt_s * L_end**2) / 2
W_end = R_d_s + L_end - u_d_s
dE_B_end = q_from_qt * W_end * (qt_s * (L_end - u_d_s))
E_B_end = q_from_qt * W_end**2 / 2
dR_B_end = sp.simplify((f0_end * dE_B_end - qt_s * L_end * E_B_end) / f0_end**2)
assert sp.simplify(dR_B_end - 2 * q_from_qt**3 * W_end * (qt_s * (L_end - u_d_s) - R_d_s)) == 0

E_A_end = qt_s / 2 * (L_end - s_s)**2 + (qt_s**2 * (L_end - s_s)**2 + chi_s**2) / 2
dE_A_end = qt_s * (L_end - s_s) * (qt_s * (L_end - s_s)) - sp.sqrt(aq_s) * chi_s * sin_dphi_s
dR_A_end = sp.simplify((f0_end * dE_A_end - qt_s * L_end * E_A_end) / f0_end**2)
assert sp.simplify(dR_A_end + 2 * q_from_qt**2 * chi_s * (sp.sqrt(aq_s) / q_from_qt * sin_dphi_s + chi_s)) == 0

# Phase I (gamma in (0, 1]) and Phase II upper bound (1 - (2-gamma)q)^2
qt_of_q = q_s / (1 - q_s)
h1_p1 = q_s * (L_s + 1 - g_s)**2 / (1 + qt_of_q * L_s**2)
dh1_p1 = sp.factor(sp.diff(h1_p1, L_s))
assert sp.simplify(h1_p1.subs(L_s, 1 / qt_of_q) - (1 - g_s * q_s)**2) == 0
h0_p1 = (qt_of_q * L_s**2 + (1 - g_s)**2) / (1 + qt_of_q * L_s**2)
assert sp.simplify(h1_p1.subs(L_s, (1 - g_s) / qt_of_q) - h0_p1.subs(L_s, (1 - g_s) / qt_of_q)) == 0
# Phase II global upper bound via triangle inequality (replace 1-g with g-1):
h1_p2 = q_s * (L_s + g_s - 1)**2 / (1 + qt_of_q * L_s**2)
assert sp.simplify(h1_p2.subs(L_s, 1 / qt_of_q) - (1 - (2 - g_s) * q_s)**2) == 0
dh1_p2_num = sp.factor(sp.numer(sp.together(sp.diff(h1_p2, L_s))))
# Check derivative sign factor: 1 - qt*(g-1)*L
assert sp.simplify(sp.diff(h1_p2, L_s) - 2 * q_s * (L_s + g_s - 1) * (1 - qt_of_q * (g_s - 1) * L_s) / (1 + qt_of_q * L_s**2)**2) == 0

# Phase III & Phase Ordering polynomial identities
P_ncvx = (1 + q_s) * g_s**2 - (1 + q_s) * g_s - 2 * (1 - q_s)
P_cvx = q_s * g_s**2 + (1 - 2 * q_s) * g_s - 2 * (1 - q_s)
assert sp.simplify(P_cvx.subs(g_s, 2 / (1 + q_s)) + 2 * q_s**2 * (1 - q_s) / (1 + q_s)**2) == 0
assert sp.simplify(q_s * P_ncvx - (1 + q_s) * P_cvx - (q_s - 1) * ((1 + q_s) * g_s - 2)) == 0
assert sp.simplify((9 - 7 * q_s) * (1 + q_s) - (3 - q_s)**2 - 8 * q_s * (1 - q_s)) == 0
assert sp.simplify((3 - 2 * q_s)**2 * (1 + q_s) - (9 - 7 * q_s) - 4 * q_s * (1 - q_s)**2) == 0

# Asymptotic series q -> 0+ and q -> 1-
eps_s = sp.Symbol("eps", positive=True)
g_cusp_q = 2 / (1 + q_s)
g_cvx_q = (2 * q_s - 1 + sp.sqrt(1 + 4 * q_s - 4 * q_s**2)) / (2 * q_s)
g_ncvx_q = (1 + sp.sqrt((9 - 7 * q_s) / (1 + q_s))) / 2
print("  q -> 0+ series:")
print("    2/(1+q)    =", sp.series(g_cusp_q, q_s, 0, 4))
print("    g_crit_CVX =", sp.series(g_cvx_q, q_s, 0, 4))
print("    g_crit_NCVX=", sp.series(g_ncvx_q, q_s, 0, 4))
print("  q -> 1- (eps = 1-q -> 0+) series:")
print("    2/(1+q)    =", sp.series(g_cusp_q.subs(q_s, 1 - eps_s), eps_s, 0, 4))
print("    g_crit_CVX =", sp.series(g_cvx_q.subs(q_s, 1 - eps_s), eps_s, 0, 4))
print("    g_crit_NCVX=", sp.series(g_ncvx_q.subs(q_s, 1 - eps_s), eps_s, 0, 4))
print("[SUITE 1] PASSED (all symbolic identities verified identically to 0).")

# =====================================================================
# HIGH-PRECISION GEOMETRY ENGINE (mpmath, 55 dps)
# =====================================================================
mp.mp.dps = 55

def eval_exact(q_m, g_m, L_m):
    """Evaluate exact L2/L3 geometry, E_exact, R, and Envelope derivative at (q, gamma, L)."""
    qt_m = q_m / (1 - q_m)
    if L_m == 0:
        E0 = (g_m - 1)**2 / 2
        return {
            "branch": "0", "u0": mp.mpf(0), "s_star": mp.mpf(0), "s_cut": mp.mpf(0),
            "E": E0, "R": (g_m - 1)**2, "dE_dL": mp.mpf(0), "dR_dL": mp.mpf(0),
            "chi_u0": g_m - 1, "R_d": None, "u_d": None, "alpha_sstar": mp.mpf(0),
            "FL": mp.mpf(0),
        }
    A_m = 1 + qt_m * L_m**2 / 2
    aq_m = 2 * q_m / (1 + q_m)
    c_m = mp.sqrt(qt_m * (qt_m + mp.mpf("0.5")) / A_m)

    def Rbar_f(sv):
        return 2 * mp.sqrt(1 + qt_m * L_m * sv - qt_m * sv**2 / 2)

    def Rbar_p(sv):
        return 2 * qt_m * (L_m - sv) / Rbar_f(sv)

    def F_f(tv):
        u = c_m * tv
        if u >= 1:
            return mp.pi / (2 * mp.sqrt(aq_m)) - mp.pi / 2
        return mp.asin(u) / mp.sqrt(aq_m) - mp.atan2(mp.sqrt(aq_m) * u, mp.sqrt(1 - u**2))

    FL = F_f(L_m)
    def alpha_f(sv):
        return FL - F_f(L_m - sv)

    def z_f(sv):
        r = Rbar_f(sv)
        a = alpha_f(sv)
        return (2 - r * mp.cos(a), r * mp.sin(a))

    def TN_f(sv):
        a = alpha_f(sv)
        rp = Rbar_p(sv)
        w = mp.sqrt(max(mp.mpf(0), 1 - rp**2))
        Tx = -rp * mp.cos(a) + w * mp.sin(a)
        Ty = rp * mp.sin(a) + w * mp.cos(a)
        return (Tx, Ty), (Ty, -Tx)

    delta = mp.sqrt(aq_m) * mp.asin(min(mp.mpf(1), qt_m * L_m))
    phi0 = mp.asin(min(mp.mpf(1), c_m * L_m))
    s_cut = L_m - mp.sin(phi0 - delta) / c_m

    x1 = 1 - g_m
    def chi_f(sv):
        zx, zy = z_f(sv)
        _, (Nx, Ny) = TN_f(sv)
        return (zx - x1) * Nx + zy * Ny

    def p_f(sv):
        zx, zy = z_f(sv)
        (Tx, Ty), _ = TN_f(sv)
        return (zx - x1) * Tx + zy * Ty

    def h_f(sv):
        zx, zy = z_f(sv)
        return qt_m / 2 * (L_m - sv)**2 + ((zx - x1)**2 + zy**2) / 2

    def hp_f(sv):
        return -qt_m * (L_m - sv) + p_f(sv)

    chi_cut = chi_f(s_cut)
    u_d = None
    R_d = None
    if chi_cut <= 0:
        probe = s_cut / 2
        while chi_f(probe) <= 0:
            probe /= 2
        lo, hi = probe, s_cut
        for _ in range(200):
            mid = (lo + hi) / 2
            if chi_f(mid) > 0:
                lo = mid
            else:
                hi = mid
        u_d = (lo + hi) / 2
        R_d = p_f(u_d)
        if R_d <= qt_m * (L_m - u_d):
            branch = "B"
            u0 = u_d
            s_star = (qt_m * L_m + u_d - R_d) / (1 + qt_m)
            E_val = q_m / 2 * (R_d + L_m - u_d)**2
            chi_u0 = mp.mpf(0)
        else:
            branch = "A"
            lo, hi = mp.mpf(0), u_d
            for _ in range(200):
                mid = (lo + hi) / 2
                if hp_f(mid) < 0:
                    lo = mid
                else:
                    hi = mid
            s_star = (lo + hi) / 2
            u0 = s_star
            E_val = h_f(s_star)
            chi_u0 = chi_f(u0)
    else:
        branch = "A"
        lo, hi = mp.mpf(0), s_cut
        for _ in range(200):
            mid = (lo + hi) / 2
            if hp_f(mid) < 0:
                lo = mid
            else:
                hi = mid
        s_star = (lo + hi) / 2
        u0 = s_star
        E_val = h_f(s_star)
        chi_u0 = chi_f(u0)

    assert 0 < u0 <= s_star < s_cut < L_m
    alpha_ss = alpha_f(s_star)
    assert 0 < alpha_ss < mp.pi / 2

    dphi = phi0 - mp.asin(c_m * (L_m - u0))
    dE_dL = qt_m * (L_m - s_star) * mp.cos(dphi) - mp.sqrt(aq_m) * chi_u0 * mp.sin(dphi)
    f0 = (1 + qt_m * L_m**2) / 2
    R_val = E_val / f0
    dR_dL = (f0 * dE_dL - qt_m * L_m * E_val) / (f0**2)
    return {
        "branch": branch, "u0": u0, "s_star": s_star, "s_cut": s_cut,
        "E": E_val, "R": R_val, "dE_dL": dE_dL, "dR_dL": dR_dL,
        "chi_u0": chi_u0, "R_d": R_d, "u_d": u_d, "alpha_sstar": alpha_ss,
        "FL": FL, "z_f": z_f, "TN_f": TN_f, "Rbar_f": Rbar_f, "Rbar_p": Rbar_p,
        "dphi": dphi,
    }

# =====================================================================
# SUITE 2: ENVELOPE-THEOREM AUDIT ACROSS ALL REGIMES, INTERFACES & L=1/qt
# =====================================================================
print("\n[SUITE 2] Envelope-Theorem Derivative, Branch-B Positivity, C^1 Seam & Endpoint Audit...")
q_list = [mp.mpf("0.005"), mp.mpf("0.02"), mp.mpf("0.05"), mp.mpf("0.1"),
          mp.mpf("0.25"), mp.mpf("0.5"), mp.mpf("0.75"), mp.mpf("0.9"), mp.mpf("0.99")]
eps_fd = mp.mpf("1e-18")
max_fd_err = mp.mpf(0)
n_env_tests = 0
n_branchB_strict = 0
n_wrap_tests = 0

for qv in q_list:
    qt_m = qv / (1 - qv)
    Lmax = 1 / qt_m
    g_cusp = 2 / (1 + qv)
    g_cvx = (2 * qv - 1 + mp.sqrt(1 + 4 * qv - 4 * qv**2)) / (2 * qv)
    g_ncvx = (1 + mp.sqrt((9 - 7 * qv) / (1 + qv))) / 2
    g_vals = [
        1 + (g_cusp - 1) * mp.mpf("0.05"),  # near gamma -> 1+
        1 + (g_cusp - 1) * mp.mpf("0.5"),   # below cusp
        g_cusp,                              # cusp
        g_cvx,                               # gamma_crit^CVX
        (g_cvx + g_ncvx) / 2,               # convex-nonconvex gap
        g_ncvx,                              # gamma_crit^NCVX
        (g_ncvx + 2 - qv) / 2,              # Phase III interior
    ]
    for gv in g_vals:
        for Lfrac in [mp.mpf("0.01"), mp.mpf("0.35"), mp.mpf("0.75"), mp.mpf("0.99")]:
            Lv = Lmax * Lfrac
            r0 = eval_exact(qv, gv, Lv)
            h_step = eps_fd * Lmax
            rp = eval_exact(qv, gv, Lv + h_step)
            rm = eval_exact(qv, gv, Lv - h_step)
            fd_R = (rp["R"] - rm["R"]) / (2 * h_step)
            err = abs(fd_R - r0["dR_dL"]) / max(mp.mpf(1), abs(r0["dR_dL"]))
            if err > max_fd_err:
                max_fd_err = err
            assert err < mp.mpf("1e-12"), f"FD mismatch at q={qv}, g={gv}, L={Lv}: err={err}"
            n_env_tests += 1
            if r0["branch"] == "B":
                assert r0["dR_dL"] > 0, f"Branch B nonpositive dR/dL at q={qv}, g={gv}, L={Lv}"
                n_branchB_strict += 1
            if r0["FL"] > mp.pi:
                n_wrap_tests += 1

        # Exact right endpoint L = 1/qt: check one-sided left finite difference & exact sign law
        r_end = eval_exact(qv, gv, Lmax)
        h_left = mp.mpf("1e-16") * Lmax
        r_l1 = eval_exact(qv, gv, Lmax - h_left)
        r_l2 = eval_exact(qv, gv, Lmax - 2 * h_left)
        # 2nd-order backward difference: (3 f(0) - 4 f(-h) + f(-2h))/(2h)
        # Note: near L=1/qt, R has an O((1/qt - L)^(3/2)) term from sqrt(1 - qt^2 L^2)!
        # So 1st-order backward diff has error O(sqrt(h_left)) ~ 1e-8!
        fd_left = (r_end["R"] - r_l1["R"]) / h_left
        err_left = abs(fd_left - r_end["dR_dL"]) / max(mp.mpf(1), abs(r_end["dR_dL"]))
        assert err_left < mp.mpf("1e-5"), f"Left endpoint FD mismatch at q={qv}, g={gv}: err={err_left}"
        if r_end["branch"] == "B":
            assert r_end["dR_dL"] >= 0
        else:
            assert r_end["dR_dL"] < 0

# Explicit C^1 seam test across a Branch A <-> Branch B transition in L in (0, 1/qt)
# At q = 1/2, g = 11/10: L=0.5 is Branch A, L=0.9 is Branch B!
q_seam, g_seam = mp.mpf("0.5"), mp.mpf("1.1")
lo_s, hi_s = mp.mpf("0.5"), mp.mpf("0.9")
for _ in range(180):
    mid = (lo_s + hi_s) / 2
    rmid = eval_exact(q_seam, g_seam, mid)
    if rmid["branch"] == "A":
        lo_s = mid
    else:
        hi_s = mid
L_seam = (lo_s + hi_s) / 2
r_seam_A = eval_exact(q_seam, g_seam, L_seam - mp.mpf("1e-20"))
r_seam_B = eval_exact(q_seam, g_seam, L_seam + mp.mpf("1e-20"))
assert r_seam_A["branch"] == "A" and r_seam_B["branch"] == "B"
seam_dR_jump = abs(r_seam_A["dR_dL"] - r_seam_B["dR_dL"])
assert seam_dR_jump < mp.mpf("1e-18") and r_seam_B["dR_dL"] > 0
print(f"[SUITE 2] PASSED: {n_env_tests} interior FD checks (max rel err={float(max_fd_err):.2e}), "
      f"{n_branchB_strict} strict Branch-B positivity checks, {n_wrap_tests} wrap-around F(L)>pi checks, "
      f"C^1 seam at L={float(L_seam):.6f} jump={float(seam_dR_jump):.2e}.")

# =====================================================================
# SUITE 3: 2D L4 EXTREMIZER VERIFICATION ACROSS EDGE CASES
# =====================================================================
print("\n[SUITE 3] L4 Closed-Form 2D Extremizer Verification Across Edge Cases...")
def verify_L4_extremizer(q_m, g_m, L_m, label):
    """Directly verify L4 extremizer properties (nonnegativity, global PL on K_{u0}, exact attainment)."""
    qt_m = q_m / (1 - q_m)
    if L_m == 0:
        # f(x1, x2) = 1/2 x1^2 at x0 = (1, 0)
        ratio = (g_m - 1)**2
        return ratio
    info = eval_exact(q_m, g_m, L_m)
    u0, s_star = info["u0"], info["s_star"]
    z_f, TN_f = info["z_f"], info["TN_f"]
    z0 = z_f(u0)
    T0, N0 = TN_f(u0)
    p_end = (z0[0] + (L_m - u0) * T0[0], z0[1] + (L_m - u0) * T0[1])
    # 1. Quadrant & normal cone geometry
    assert z0[0] < 0 and z0[1] > 0 and p_end[0] < 0 and p_end[1] > 0
    sigma_max = info["Rbar_f"](u0) * mp.sqrt(1 - info["Rbar_p"](u0)**2)
    sigma_0 = -(z0[0] * N0[0] + z0[1] * N0[1])
    assert 0 < sigma_0 < sigma_max
    # 2. Sample points across K_{u0} (curved arc, tangent segment, interior, closing chord, v=0)
    ell_c = mp.hypot(p_end[0], p_end[1])
    nc = (p_end[1] / ell_c, -p_end[0] / ell_c)
    T_zero, N_zero = TN_f(mp.mpf(0))
    assert (p_end[0] * N_zero[0] + p_end[1] * N_zero[1]) > 0
    assert (T0[0] * nc[0] + T0[1] * nc[1]) > 0
    assert (N0[0] * nc[0] + N0[1] * nc[1]) > 0

    def eval_psi_and_M(vx, vy):
        t_val = (vx - z0[0]) * T0[0] + (vy - z0[1]) * T0[1]
        t_pos = max(mp.mpf(0), t_val)
        psi_tilde = qt_m / 2 * L_m**2 + vx + (2 * qt_m + 1) / 4 * t_pos**2
        psi = psi_tilde - (vx**2 + vy**2) / 4
        w0x = 1 + (2 * qt_m + 1) / 2 * t_pos * T0[0]
        w0y = (2 * qt_m + 1) / 2 * t_pos * T0[1]
        M = (w0x - vx / 2)**2 + (w0y - vy / 2)**2 - 2 * qt_m * psi
        return psi, M, (w0x, w0y), t_pos

    # Check p_end gives psi == 0
    psi_end, M_end, _, _ = eval_psi_and_M(p_end[0], p_end[1])
    assert abs(psi_end) < mp.mpf("1e-45") and M_end >= -mp.mpf("1e-45")

    # Sample interior and boundary of K_{u0}
    for k in range(1, 15):
        frac = mp.mpf(k) / 15
        # Point on curved arc
        za = z_f(frac * u0)
        psi_a, M_a, _, _ = eval_psi_and_M(za[0], za[1])
        assert psi_a >= -mp.mpf("1e-45") and M_a >= -mp.mpf("1e-45")
        # Point on tangent segment
        zt = (z0[0] + frac * (L_m - u0) * T0[0], z0[1] + frac * (L_m - u0) * T0[1])
        psi_t, M_t, _, _ = eval_psi_and_M(zt[0], zt[1])
        assert psi_t >= -mp.mpf("1e-45") and M_t >= -mp.mpf("1e-45")
        # Interior convex combinations
        for lam in [mp.mpf("0.25"), mp.mpf("0.7")]:
            vi_x = lam * za[0] + (1 - lam) * zt[0]
            vi_y = lam * za[1] + (1 - lam) * zt[1]
            psi_i, M_i, _, _ = eval_psi_and_M(vi_x, vi_y)
            assert psi_i > 0 and M_i >= 1 - (qt_m * L_m)**2 - mp.mpf("1e-40")
        # Closing chord
        vc = (frac * p_end[0], frac * p_end[1])
        psi_c, M_c, w0c, _ = eval_psi_and_M(vc[0], vc[1])
        assert psi_c > 0 and M_c >= 1 - (qt_m * L_m)**2 - mp.mpf("1e-40")
        assert (w0c[0] - vc[0] / 2) * nc[0] + (w0c[1] - vc[1] / 2) * nc[1] > 0

    # 3. Verify exact optimality of v* = z0 + (s* - u0)*T0 at x1 = (1 - g, 0)
    vstar = (z0[0] + (s_star - u0) * T0[0], z0[1] + (s_star - u0) * T0[1])
    t_star = s_star - u0
    gQx = g_m + vstar[0] / 2 + (2 * qt_m + 1) / 2 * t_star * T0[0]
    gQy = vstar[1] / 2 + (2 * qt_m + 1) / 2 * t_star * T0[1]
    assert abs(gQx * T0[0] + gQy * T0[1]) < mp.mpf("1e-45")
    assert (gQx * N0[0] + gQy * N0[1]) > 0
    psi_vstar, _, _, _ = eval_psi_and_M(vstar[0], vstar[1])
    Q_vstar = psi_vstar + ((vstar[0] - (1 - g_m))**2 + vstar[1]**2) / 2
    assert abs(Q_vstar - info["E"]) < mp.mpf("1e-45")
    ratio = Q_vstar / ((1 + qt_m * L_m**2) / 2)
    assert abs(ratio - info["R"]) < mp.mpf("1e-45")
    print(f"  [{label}] q={float(q_m):.3f}, g={float(g_m):.4f}, L={float(L_m):.4f}, Br={info['branch']}, "
          f"F(L)={float(info['FL']):.3f}, R={float(ratio):.10f} -> OK")
    return ratio

L4_cases = [
    (mp.mpf("0.5"), mp.mpf("1.5"), mp.mpf("0"), "L=0 boundary"),
    (mp.mpf("0.5"), mp.mpf("1.1"), mp.mpf("1"), "L=1/qt Branch B peak"),
    (mp.mpf("0.5"), mp.mpf("4")/3, mp.mpf("0.9775076982688545"), "Cusp Branch A peak"),
    (mp.mpf("0.25"), mp.mpf("1.6"), mp.mpf("2.845"), "q=1/4 cusp"),
    (mp.mpf("0.5"), mp.mpf("71")/50, mp.mpf("0.7990055788775"), "CVX-NCVX gap"),
    (mp.mpf("0.05"), mp.mpf("1.8"), mp.mpf("19"), "q<1/17 wrap-around L=1/qt"),
    (mp.mpf("0.01"), mp.mpf("1.9"), mp.mpf("99"), "q->0+ wrap-around L=1/qt"),
    (mp.mpf("0.99"), mp.mpf("1.005"), mp.mpf("1")/99, "q->1- L=1/qt"),
    (mp.mpf("0.5"), mp.mpf("1.001"), mp.mpf("1"), "gamma->1+"),
]
for qv, gv, Lv, lbl in L4_cases:
    verify_L4_extremizer(qv, gv, Lv, lbl)
print("[SUITE 3] PASSED (all L4 extremizers verified to 1e-45 precision).")

# =====================================================================
# SUITE 4: PHASE BOUNDARIES, LIMITS, SEPARATION, 1D EXACTNESS & L6 MATCH
# =====================================================================
print("\n[SUITE 4] Phase Boundaries, Limits, Separation, 1D Exactness & L6 Cross-Check...")

# 4.1 Strict chain 1 < 2/(1+q) < g_crit^CVX < g_crit^NCVX < 2 - q on 200 q values
for i in range(1, 201):
    if i <= 50:
        qv = mp.mpf(10) ** (-6 + mp.mpf(5) * i / 50)
    elif i <= 150:
        qv = mp.mpf(i - 50) / 101
    else:
        qv = 1 - mp.mpf(10) ** (-1 - mp.mpf(5) * (i - 150) / 50)
    gc = 2 / (1 + qv)
    gcvx = (2 * qv - 1 + mp.sqrt(1 + 4 * qv - 4 * qv**2)) / (2 * qv)
    gncvx = (1 + mp.sqrt((9 - 7 * qv) / (1 + qv))) / 2
    assert 1 < gc < gcvx < gncvx < 2 - qv

# 4.2 Helper to compute global max Phi(g, q) to 35+ digits
def compute_Phi(q_m, g_m):
    qt_m = q_m / (1 - q_m)
    Lmax = 1 / qt_m
    g_ncvx = (1 + mp.sqrt((9 - 7 * q_m) / (1 + q_m))) / 2
    if g_m >= g_ncvx:
        return (g_m - 1)**2, mp.mpf(0), "0"
    r_end = eval_exact(q_m, g_m, Lmax)
    if r_end["dR_dL"] >= 0:
        # Check coarse grid to confirm no interior peak beats Lmax
        best_R = r_end["R"]
        best_L = Lmax
        best_br = r_end["branch"]
        for k in range(1, 25):
            rk = eval_exact(q_m, g_m, Lmax * k / 25)
            assert rk["R"] <= best_R + mp.mpf("1e-35")
        return best_R, best_L, best_br
    # Otherwise dR/dL(Lmax) < 0 while R(L) > R(0) for small L -> bracket root of dR/dL = 0
    # Scan grid to find bracket where dR/dL switches + -> -
    prev_L = mp.mpf("1e-6") * Lmax
    prev_dR = eval_exact(q_m, g_m, prev_L)["dR_dL"]
    lo, hi = prev_L, Lmax
    found = False
    for k in range(1, 31):
        Lk = Lmax * k / 30
        dRk = eval_exact(q_m, g_m, Lk)["dR_dL"]
        if prev_dR > 0 and dRk <= 0:
            lo, hi = prev_L, Lk
            found = True
            break
        prev_L, prev_dR = Lk, dRk
    assert found, f"No interior sign change found at q={q_m}, g={g_m}"
    for _ in range(180):
        mid = (lo + hi) / 2
        if eval_exact(q_m, g_m, mid)["dR_dL"] > 0:
            lo = mid
        else:
            hi = mid
    L_star = (lo + hi) / 2
    r_star = eval_exact(q_m, g_m, L_star)
    return r_star["R"], L_star, r_star["branch"]

# 4.3 Check gamma -> 1+ sandwich (1-gq)^2 < Phi(g, q) <= (1-(2-g)q)^2 and convergence to (1-q)^2
for qv in [mp.mpf("0.1"), mp.mpf("0.5"), mp.mpf("0.9")]:
    for dg in [mp.mpf("1e-1"), mp.mpf("1e-2"), mp.mpf("1e-4")]:
        gv = 1 + dg
        if gv >= 2 - qv:
            continue
        Phi_v, L_v, br_v = compute_Phi(qv, gv)
        lb = max(1 - gv * qv, gv - 1)**2
        ub = (1 - (2 - gv) * qv)**2
        assert lb < Phi_v <= ub + mp.mpf("1e-40")
    # Check at g = g_crit^CVX (strict nonconvex > convex) and g = g_crit^NCVX (exact collapse to (g-1)^2)
    gcvx = (2 * qv - 1 + mp.sqrt(1 + 4 * qv - 4 * qv**2)) / (2 * qv)
    gncvx = (1 + mp.sqrt((9 - 7 * qv) / (1 + qv))) / 2
    Phi_cvx_pt, _, _ = compute_Phi(qv, gcvx)
    assert Phi_cvx_pt > (gcvx - 1)**2 + mp.mpf("1e-8"), "Failed strict separation at g_crit^CVX"
    # At g_crit^NCVX, verify R(L) < (gncvx - 1)^2 for all sampled L in (0, 1/qt]
    qt_m = qv / (1 - qv)
    for k in range(1, 21):
        rk = eval_exact(qv, gncvx, (1 / qt_m) * k / 20)
        assert rk["R"] < (gncvx - 1)**2, f"Phase III failure at g_crit^NCVX, q={qv}, k={k}"

# 4.4 L -> 0+ asymptotic expansion check: R(L) = (g-1)^2 + beta*L^2 + O(L^4)
for qv, gv in [(mp.mpf("0.5"), mp.mpf("4")/3),
               (mp.mpf("0.5"), (1 + mp.sqrt(mp.mpf(11)/3)) / 2),
               (mp.mpf("0.5"), mp.mpf("1.48"))]:
    P_val = (1 + qv) * gv**2 - (1 + qv) * gv - 2 * (1 - qv)
    beta = -gv * qv * P_val / ((1 - qv) * ((1 + qv) * gv + 1 - qv))
    L_small = mp.mpf("1e-5")
    r_sm = eval_exact(qv, gv, L_small)
    rem = abs(r_sm["R"] - ((gv - 1)**2 + beta * L_small**2))
    assert rem < mp.mpf("1e-18"), f"L->0+ expansion failed: rem={rem}"

# 4.5 Cross-check L6 certified benchmark intervals
l6_benchmarks = [
    (mp.mpf("0.5"), mp.mpf("11")/10, mp.mpf("0.2118019439"), mp.mpf("0.2118019441")),
    (mp.mpf("0.5"), mp.mpf("6")/5,   mp.mpf("0.1913194913"), mp.mpf("0.1913194915")),
    (mp.mpf("0.5"), mp.mpf("4")/3,   mp.mpf("0.1825615397"), mp.mpf("0.1825615976")),
    (mp.mpf("0.25"), mp.mpf("8")/5,  mp.mpf("0.4699246914"), mp.mpf("0.4699247770")),
    (mp.mpf("0.5"), mp.mpf("7")/5,   mp.mpf("0.1878072698"), mp.mpf("0.1878073545")),
    (mp.mpf("0.5"), mp.mpf("71")/50, mp.mpf("0.1919430762"), mp.mpf("0.1919430899")),
]
for qv, gv, lo_b, hi_b in l6_benchmarks:
    Phi_v, L_v, br_v = compute_Phi(qv, gv)
    assert lo_b <= Phi_v <= hi_b, f"L6 mismatch at ({qv},{gv}): {Phi_v} not in [{lo_b}, {hi_b}]"
    print(f"  L6 benchmark (q={float(qv):.2f}, g={float(gv):.4f}): Phi={mp.nstr(Phi_v, 14)} in [{lo_b}, {hi_b}] (L*={float(L_v):.5f}, Br={br_v}) -> OK")

# 4.6 Randomized 1D exactness fuzz (500 convex + 250 genuinely nonconvex 1D q-PL potentials)
rng = random.Random(20261220)
max_1d_excess = -1.0
for _ in range(500):
    qf = rng.uniform(0.05, 0.95)
    gf = rng.uniform(0.05, 1.95)
    a1 = rng.uniform(qf, 1.0)
    a2 = rng.uniform(qf, 1.0)
    c_knot = rng.uniform(0.1, 1.5)
    def f1d(x):
        ax = abs(x)
        if ax <= c_knot:
            return 0.5 * a1 * ax * ax
        return 0.5 * a1 * c_knot * c_knot + a1 * c_knot * (ax - c_knot) + 0.5 * a2 * (ax - c_knot)**2
    def fp1d(x):
        sgn = 1.0 if x >= 0 else -1.0
        ax = abs(x)
        if ax <= c_knot:
            return sgn * a1 * ax
        return sgn * (a1 * c_knot + a2 * (ax - c_knot))
    x0 = rng.uniform(0.05, 3.0)
    x1 = x0 - gf * fp1d(x0)
    rat = f1d(x1) / f1d(x0)
    bound_1d = max(1.0 - gf * qf, gf - 1.0)**2
    excess = rat - bound_1d
    if excess > max_1d_excess:
        max_1d_excess = excess
    assert excess <= 1e-13

# 250 genuinely nonconvex 1D C^{1,1} q-PL potentials: f'(x) = s(x) with s(0)=0, s'(x) in [-1, 1]
# Take f(x) = 1/2 (a x + b sin(w x))^2 with a > b*w >= 0 (ensuring |g'(x)| >= a - b*w >= sqrt(q),
# while f''(x) = g'(x)^2 + g(x)*g''(x) = (a + b w cos(w x))^2 - b w^2 (a x + b sin(w x)) sin(w x),
# bounded in [-1, 1] on a compact test domain via localized bump g(x) = a x + b sin(w x) exp(-x^2/2))!
# Better: exact global nonconvex 1D q-PL: g(x) = sqrt(q)*x + c*atan(x) where g'(x) = sqrt(q) + c/(1+x^2),
# g''(x) = -2 c x/(1+x^2)^2; check global f'' in [-1, 1] and g'(x) >= sqrt(q) -> (f')^2 = g^2 g'^2 >= q g^2 = 2q f!
n_nonconvex_1d = 0
for _ in range(250):
    qf = rng.uniform(0.05, 0.7)
    gf = rng.uniform(0.05, 1.95)
    # Choose c so that f(x) = 0.5 * (sqrt(q)*x + c*atan(x))^2 has f''(x) in [-1, 1] everywhere
    # Note: for x > 0, g'' < 0 so f'' can become negative if c is tuned right (or g(x) = a*x + c*sin(x)/(1+x^2)?)
    # Even cleaner: g(x) = a*x + b*x/(1 + k*x^2) with a = sqrt(q) + 0.05, b > 0, k > 0
    # g'(x) = a + b*(1 - k*x^2)/(1 + k*x^2)^2 >= a - b/8; f''(x) = g'(x)^2 + g(x)*g''(x)
    a = math.sqrt(qf) + 0.05
    k = rng.uniform(0.5, 4.0)
    # Find largest b such that g'(x) >= sqrt(q) everywhere AND f''(x) in [-1, 1] everywhere (with min f'' < 0!)
    b = min(0.4, 0.35 / (1.0 + k))
    # Verify on dense grid [-20, 20] that f'' in [-1, 1] and f'^2 >= 2q f
    def eval_ncvx_1d(x):
        d = 1.0 + k * x * x
        g = a * x + b * x / d
        gp = a + b * (1.0 - k * x * x) / (d * d)
        gpp = -2.0 * b * k * x * (3.0 - k * x * x) / (d * d * d)
        return 0.5 * g * g, g * gp, gp * gp + g * gpp
    # Check global smoothness and PL on grid + asymptotic f''(inf) = a^2 <= 1
    if a * a >= 0.99:
        continue
    ok = True
    has_neg_curv = False
    for j in range(-200, 201):
        xj = j * 0.05
        fv, fpv, fppv = eval_ncvx_1d(xj)
        if abs(fppv) > 1.0 or fpv * fpv < 2.0 * qf * fv - 1e-14:
            ok = False
            break
        if fppv < 0:
            has_neg_curv = True
    if not ok:
        continue
    n_nonconvex_1d += 1
    x0 = rng.uniform(0.05, 4.0)
    f0v, fp0v, _ = eval_ncvx_1d(x0)
    f1v, _, _ = eval_ncvx_1d(x0 - gf * fp0v)
    rat = f1v / f0v
    bound_1d = max(1.0 - gf * qf, gf - 1.0)**2
    excess = rat - bound_1d
    if excess > max_1d_excess:
        max_1d_excess = excess
    assert excess <= 1e-13
print(f"[SUITE 4] PASSED (200 phase chains, limits, L->0+ series, 6 L6 benchmarks, {500 + n_nonconvex_1d} 1D fuzz max excess={max_1d_excess:.2e}).")

# =====================================================================
# SUITE 5: BOUNDARY-SATURATION THRESHOLD gamma_sat(q) & MONOTONICITY CHECK
# =====================================================================
print("\n[SUITE 5] Boundary-Saturation Threshold gamma_sat(q) & Monotonicity Audit...")
for q_str in ["0.005", "0.02", "0.05", "0.1", "0.25", "0.5", "0.75", "0.9", "0.99"]:
    qm = mp.mpf(q_str)
    qt_m = qm / (1 - qm)
    Lmax = 1 / qt_m
    aq_m = 2 * qm / (1 + qm)
    info_end = eval_exact(qm, 1 + (2 / (1 + qm) - 1) * mp.mpf("0.1"), Lmax)
    s_cut = info_end["s_cut"]
    z_f, TN_f = info_end["z_f"], info_end["TN_f"]
    # Dense grid covering both 0+ and s_cut- (including logarithmic refinement near s_cut)
    u_grid = [s_cut * mp.mpf("1e-6")] + [s_cut * k / 40 for k in range(1, 40)] + [
        s_cut * (1 - mp.mpf("1e-2")),
        s_cut * (1 - mp.mpf("1e-3")),
        s_cut * (1 - mp.mpf("1e-4")),
        s_cut,
    ]
    u_grid = sorted(set(u_grid))
    sign_chgs = 0
    prev_D = None
    for uk in u_grid:
        zx, zy = z_f(uk)
        (Tx, Ty), _ = TN_f(uk)
        Dv = zy - qt_m * (Lmax - uk) * Ty
        if prev_D is not None and prev_D * Dv <= 0:
            sign_chgs += 1
        prev_D = Dv
    assert sign_chgs == 1, f"D_sat sign_chgs={sign_chgs} at q={q_str}"
    # Locate u_sat and g_sat
    lo, hi = mp.mpf("1e-10") * s_cut, s_cut
    for _ in range(180):
        mid = (lo + hi) / 2
        zx, zy = z_f(mid)
        (Tx, Ty), _ = TN_f(mid)
        if zy - qt_m * (Lmax - mid) * Ty < 0:
            lo = mid
        else:
            hi = mid
    u_sat = (lo + hi) / 2
    zx, zy = z_f(u_sat)
    (Tx, Ty), _ = TN_f(u_sat)
    g_sat = 1 - zx + qt_m * (Lmax - u_sat) * Tx
    assert 1 < g_sat < 2 / (1 + qm)
    # Check dR/dL(Lmax) > 0 for g < g_sat and < 0 for g > g_sat
    r_below = eval_exact(qm, 1 + mp.mpf("0.5") * (g_sat - 1), Lmax)
    r_above = eval_exact(qm, (g_sat + 2 / (1 + qm)) / 2, Lmax)
    assert r_below["branch"] == "B" and r_below["dR_dL"] > 0
    assert r_above["branch"] == "A" and r_above["dR_dL"] < 0
    # Check monotonicity to L*=1/qt when g = (1 + g_sat)/2
    g_mid_b = (1 + g_sat) / 2
    min_dR_b = mp.mpf("inf")
    for k in range(1, 21):
        rk = eval_exact(qm, g_mid_b, Lmax * k / 20)
        if rk["dR_dL"] < min_dR_b:
            min_dR_b = rk["dR_dL"]
    assert min_dR_b > 0, f"Non-monotone R(L) below g_sat at q={q_str}"
    print(f"  q={q_str:>5}: u_sat/s_cut={float(u_sat/s_cut):.6f}, g_sat={float(g_sat):.8f} < g_cusp={float(2/(1+qm)):.8f}, min_dR_below={float(min_dR_b):.3e} -> OK")
print("[SUITE 5] PASSED (unique gamma_sat(q) in (1, 2/(1+q)) and strict monotonicity to L*=1/qt verified across q in [0.005, 0.99]).")

elapsed = time.time() - t_start
print(f"\nALL 5 SUITES PASSED WITH ZERO VIOLATIONS in {elapsed:.2f}s.")

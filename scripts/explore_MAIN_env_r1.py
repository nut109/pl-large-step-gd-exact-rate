import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sympy as sp
import mpmath as mp

print("=== 1. SYMBOLIC SYMPY VERIFICATION OF ENVELOPE IDENTITIES ===")
q, qt, L, s, tau, gamma = sp.symbols("q qt L s tau gamma", positive=True, real=True)
# Relations: qt = q/(1-q), A = 1 + qt/2 * L^2, alpha_q = 2*qt/(2*qt+1), c = sqrt(qt*(qt+1/2)/A)
A = 1 + qt * L**2 / 2
alpha_q = 2 * qt / (2 * qt + 1)
c2 = qt * (qt + sp.Rational(1, 2)) / A
Rbar = 2 * sp.sqrt(1 + qt * L * s - qt * s**2 / 2)
Rbar_s = sp.simplify(sp.diff(Rbar, s))
Rbar_L = sp.simplify(sp.diff(Rbar, L))

print("Rbar_s =", Rbar_s)
print("Rbar_L =", Rbar_L)
assert sp.simplify(Rbar_s - 2 * qt * (L - s) / Rbar) == 0
assert sp.simplify(Rbar_L - 2 * qt * s / Rbar) == 0

# Check 1 - Rbar_s^2 = 4*A*(1 - c^2*(L-s)^2) / Rbar^2
one_minus_Rp2 = sp.simplify(1 - Rbar_s**2)
expr_1_minus_Rp2 = sp.simplify(4 * A * (1 - c2 * (L - s)**2) / Rbar**2)
assert sp.simplify(one_minus_Rp2 - expr_1_minus_Rp2) == 0
print("1 - Rbar'^2 identity: OK")

# Compute d/dL of alpha_bar(s; L) = F(L; L) - F(L-s; L) symbolically
# Define F(t, L) = asin(c*t)/sqrt(alpha_q) - atan(sqrt(alpha_q)*c*t/sqrt(1 - c^2*t^2))
c = sp.sqrt(c2)
def F_expr(t_sym):
    u = c * t_sym
    return sp.asin(u) / sp.sqrt(alpha_q) - sp.atan(sp.sqrt(alpha_q) * u / sp.sqrt(1 - u**2))

# Verify d/dt F(t) = sqrt(1 - Rbar_s^2)/Rbar at s = L - t
t_sym = sp.Symbol("t", positive=True, real=True)
dF_dt = sp.simplify(sp.diff(F_expr(t_sym), t_sym))
# Compare squared (to avoid branch sign issues in generic sympy)
target_dF_dt_sq = sp.simplify((1 - Rbar_s**2) / Rbar**2).subs(s, L - t_sym)
diff_dF = sp.simplify(dF_dt**2 - target_dF_dt_sq)
print("dF/dt squared diff =", diff_dF)
assert diff_dF == 0

# Now check d/dL of alpha_bar(s; L) = F(L) - F(L-s)
alpha_bar = F_expr(L) - F_expr(L - s)
dalpha_dL = sp.diff(alpha_bar, L)
# Target formula:
# sqrt(1 - qt^2*L^2)/(2*A) - (1 + qt*L*s/2)*sqrt(1 - Rbar_s^2)/(A*Rbar)
# Express using sqrt(1 - c^2*L^2) = sqrt((1 - qt^2*L^2)/A) and sqrt(1 - c^2*(L-s)^2) = Rbar*sqrt(1-Rbar_s^2)/(2*sqrt(A))
# Better: substitute numeric positive values AND check algebraic numerator with symbols for the square roots
S1 = sp.Symbol("S1", positive=True)  # sqrt(1 - c^2*L^2)
S2 = sp.Symbol("S2", positive=True)  # sqrt(1 - c^2*(L-s)^2)
target_dalpha_dL = (sp.sqrt(A) * S1) / (2 * A) - (1 + qt * L * s / 2) * (2 * sp.sqrt(A) * S2) / (A * Rbar**2)

# Verify d(F(L))/dL and d(F(L-s))/dL via chain rule on G(u):
u_sym = sp.Symbol("u", positive=True)
G_u = sp.asin(u_sym) / sp.sqrt(alpha_q) - sp.atan(sp.sqrt(alpha_q) * u_sym / sp.sqrt(1 - u_sym**2))
G_prime = sp.simplify(sp.diff(G_u, u_sym))
print("G'(u) =", G_prime)
# Check G'(u) = (1 - alpha_q)/sqrt(alpha_q) * sqrt(1 - u^2) / (1 - (1 - alpha_q)*u^2)
G_prime_target = (1 - alpha_q) / sp.sqrt(alpha_q) * sp.sqrt(1 - u_sym**2) / (1 - (1 - alpha_q) * u_sym**2)
assert sp.simplify(G_prime - G_prime_target) == 0
print("G'(u) exact identity: OK")

du0_dL = sp.simplify(sp.diff(c * L, L) / c)
du1_dL = sp.simplify(sp.diff(c * (L - s), L) / c)
print("(1/c) d(cL)/dL =", du0_dL)
print("(1/c) d(c(L-s))/dL =", du1_dL)
assert sp.simplify(du0_dL - 1 / A) == 0
assert sp.simplify(du1_dL - (1 + qt * L * s / 2) / A) == 0

# Now check <dz/dL, T> and <dz/dL, N> algebraically in terms of S1 = sqrt(1 - c^2 L^2), S2 = sqrt(1 - c^2 (L-s)^2)
# Recall Rbar' = 2*qt*(L-s)/Rbar, sqrt(1 - Rbar'^2) = 2*sqrt(A)*S2/Rbar
# dR/dL = 2*qt*s/Rbar
# Rbar * dalpha/dL = Rbar*S1/(2*sqrt(A)) - (1 + qt*L*s/2)*2*S2/(sqrt(A)*Rbar)
Rbar_dalpha_dL = Rbar * S1 / (2 * sp.sqrt(A)) - (1 + qt * L * s / 2) * 2 * S2 / (sp.sqrt(A) * Rbar)
sqrt_1_Rp2 = 2 * sp.sqrt(A) * S2 / Rbar

dzdL_dot_T = sp.simplify(Rbar_L * Rbar_s + Rbar_dalpha_dL * sqrt_1_Rp2)
target_T = c2 * L * (L - s) + S1 * S2 - 1
# Replace S2**2 -> 1 - c2*(L-s)**2 only for even powers using sp.Poly in S2
poly_diff_T = sp.Poly(sp.together(dzdL_dot_T - target_T), S2)
diff_T = sp.simplify(poly_diff_T.as_expr().subs(S2**2, 1 - c2 * (L - s)**2))
# Better: eliminate S2^2 directly in numerator:
num_T, den_T = sp.fraction(sp.together(dzdL_dot_T - target_T))
pT = sp.Poly(num_T, S2)
# Check coefficient of S2^1 is 0 and S2^2*(1-c2*(L-s)^2) + S2^0 == 0
c0_T = pT.nth(0)
c1_T = pT.nth(1)
c2_T = pT.nth(2)
assert sp.simplify(c1_T) == 0, f"c1_T = {c1_T}"
rem_T = sp.simplify(c0_T + c2_T * (1 - c2 * (L - s)**2))
print("<dz/dL, T> coeff of S2^1 =", sp.simplify(c1_T), "remainder =", rem_T)
assert rem_T == 0

dzdL_dot_N = sp.simplify(-Rbar_L * sqrt_1_Rp2 + Rbar_dalpha_dL * Rbar_s)
diff_N2 = sp.simplify(sp.expand(dzdL_dot_N * sp.sqrt(A) - qt * ((L - s) * S1 - L * S2)))
print("sqrt(A)*(<dz/dL, N> - target_N) =", diff_N2)
assert diff_N2 == 0
print("EXACT MIRACLE VECTOR IDENTITIES FOR dz/dL IN FRENET FRAME: 100% VERIFIED!")

# Also verify Phase I algebraic inequality
print("\n=== 2. PHASE I (gamma in (0, 1]) SYMBOLIC CHECKS ===")
q_sym, g_sym, L_sym = sp.symbols("q_sym g_sym L_sym", positive=True, real=True)
qt_s = q_sym / (1 - q_sym)
h1 = q_sym * (L_sym + 1 - g_sym)**2 / (1 + qt_s * L_sym**2)
dh1_dL = sp.factor(sp.diff(h1, L_sym))
print("d/dL [q(L + 1 - gamma)^2 / (1 + qt L^2)] =", dh1_dL)
val_at_end = sp.factor(h1.subs(L_sym, 1 / qt_s))
print("h1(1/qt) =", val_at_end)
assert sp.simplify(val_at_end - (1 - g_sym * q_sym)**2) == 0
val_at_join_h1 = sp.factor(h1.subs(L_sym, (1 - g_sym) / qt_s))
h0 = (qt_s * L_sym**2 + (1 - g_sym)**2) / (1 + qt_s * L_sym**2)
val_at_join_h0 = sp.factor(h0.subs(L_sym, (1 - g_sym) / qt_s))
assert sp.simplify(val_at_join_h1 - val_at_join_h0) == 0
print("Phase I join & endpoint identities: OK")

# Phase III extension to gamma in [gamma_crit^NCVX, 2)
P_ncvx = (1 + q_sym) * g_sym**2 - (1 + q_sym) * g_sym - 2 * (1 - q_sym)
D_ncvx = (1 + q_sym) * g_sym + 1 - q_sym
s_ncvx = 2 * g_sym * q_sym * L_sym / D_ncvx
diff_Q = (D_ncvx / (4 * (1 - q_sym))) * s_ncvx**2 - (g_sym * q_sym / (1 - q_sym)) * L_sym * s_ncvx + (g_sym * q_sym * (2 - g_sym) / (2 * (1 - q_sym))) * L_sym**2
target_diff_Q = -g_sym * q_sym * L_sym**2 / (2 * (1 - q_sym) * D_ncvx) * P_ncvx
assert sp.simplify(diff_Q - target_diff_Q) == 0
assert sp.simplify(D_ncvx - 2 * g_sym * q_sym - (1 - q_sym) * (g_sym + 1)) == 0
print("Phase III 5-line identity valid for all gamma > 1: OK")

print("\n=== 3. HIGH-PRECISION MPMATH VERIFICATION OF ENVELOPE DERIVATIVE & L*(gamma, q) ===")
mp.mp.dps = 50

def eval_geom(q_val, gamma_val, L_val):
    q_m = mp.mpf(q_val)
    g_m = mp.mpf(gamma_val)
    L_m = mp.mpf(L_val)
    qt_m = q_m / (1 - q_m)
    A_m = 1 + qt_m * L_m**2 / 2
    aq_m = 2 * q_m / (1 + q_m)
    c_m = mp.sqrt(qt_m * (qt_m + mp.mpf("0.5")) / A_m)

    def Rbar_f(s_v):
        return 2 * mp.sqrt(1 + qt_m * L_m * s_v - qt_m * s_v**2 / 2)

    def Rbar_p(s_v):
        return 2 * qt_m * (L_m - s_v) / Rbar_f(s_v)

    def F_f(t_v):
        u = c_m * t_v
        if u >= 1:
            return mp.pi / (2 * mp.sqrt(aq_m)) - mp.pi / 2
        return mp.asin(u) / mp.sqrt(aq_m) - mp.atan2(mp.sqrt(aq_m) * u, mp.sqrt(1 - u**2))

    FL = F_f(L_m)
    def alpha_f(s_v):
        return FL - F_f(L_m - s_v)

    def z_f(s_v):
        r = Rbar_f(s_v)
        a = alpha_f(s_v)
        return (2 - r * mp.cos(a), r * mp.sin(a))

    def TN_f(s_v):
        a = alpha_f(s_v)
        rp = Rbar_p(s_v)
        w = mp.sqrt(max(mp.mpf(0), 1 - rp**2))
        Tx = -rp * mp.cos(a) + w * mp.sin(a)
        Ty = rp * mp.sin(a) + w * mp.cos(a)
        return (Tx, Ty), (Ty, -Tx)

    # s_cut: eta(s) = 0 -> asin(c*(L-s)) = asin(cL) - sqrt(aq)*asin(qt*L)
    delta = mp.sqrt(aq_m) * mp.asin(min(mp.mpf(1), qt_m * L_m))
    phi0 = mp.asin(min(mp.mpf(1), c_m * L_m))
    s_cut = L_m - mp.sin(phi0 - delta) / c_m

    x1 = 1 - g_m
    def chi_f(s_v):
        zx, zy = z_f(s_v)
        _, (Nx, Ny) = TN_f(s_v)
        return (zx - x1) * Nx + zy * Ny

    def p_f(s_v):
        zx, zy = z_f(s_v)
        (Tx, Ty), _ = TN_f(s_v)
        return (zx - x1) * Tx + zy * Ty

    def h_f(s_v):
        zx, zy = z_f(s_v)
        return qt_m / 2 * (L_m - s_v)**2 + ((zx - x1)**2 + zy**2) / 2

    def hp_f(s_v):
        return -qt_m * (L_m - s_v) + p_f(s_v)

    chi_cut = chi_f(s_cut)
    # Find u_d if chi_cut <= 0
    if chi_cut <= 0:
        lo, hi = mp.mpf(0), s_cut
        # find interior point where chi > 0
        probe = s_cut / 2
        while chi_f(probe) <= 0:
            probe /= 2
        lo = probe
        for _ in range(180):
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
            for _ in range(180):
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
        for _ in range(180):
            mid = (lo + hi) / 2
            if hp_f(mid) < 0:
                lo = mid
            else:
                hi = mid
        s_star = (lo + hi) / 2
        u0 = s_star
        E_val = h_f(s_star)
        chi_u0 = chi_f(u0)

    dphi = phi0 - mp.asin(c_m * (L_m - u0))
    dE_dL = qt_m * (L_m - s_star) * mp.cos(dphi) - mp.sqrt(aq_m) * chi_u0 * mp.sin(dphi)
    f0 = (1 + qt_m * L_m**2) / 2
    R_val = E_val / f0
    dR_dL = (f0 * dE_dL - qt_m * L_m * E_val) / (f0**2)
    return {
        "branch": branch,
        "u0": u0,
        "s_star": s_star,
        "s_cut": s_cut,
        "E": E_val,
        "R": R_val,
        "dE_dL": dE_dL,
        "dR_dL": dR_dL,
        "dphi": dphi,
        "chi_u0": chi_u0,
    }

# Test finite-difference agreement across Branch A, Branch B, and near boundary
tests = [
    (mp.mpf("0.5"), mp.mpf("1.1"), mp.mpf("0.9")),   # likely Branch B
    (mp.mpf("0.5"), mp.mpf("1.1"), mp.mpf("0.5")),   # likely Branch B or A
    (mp.mpf("0.5"), mp.mpf("4")/3, mp.mpf("0.9")),   # cusp
    (mp.mpf("0.5"), mp.mpf("4")/3, mp.mpf("0.99")),  # near 1/qt
    (mp.mpf("0.5"), mp.mpf("71")/50, mp.mpf("0.8")), # above cvx crit
    (mp.mpf("0.25"), mp.mpf("1.6"), mp.mpf("2.5")),  # q=1/4 cusp
    (mp.mpf("0.05"), mp.mpf("1.5"), mp.mpf("10.0")), # q < 1/17
    (mp.mpf("0.9"), mp.mpf("1.05"), mp.mpf("0.08")), # q -> 1
]
eps = mp.mpf("1e-18")
for qv, gv, Lv in tests:
    res = eval_geom(qv, gv, Lv)
    res_p = eval_geom(qv, gv, Lv + eps)
    res_m = eval_geom(qv, gv, Lv - eps)
    fd_E = (res_p["E"] - res_m["E"]) / (2 * eps)
    fd_R = (res_p["R"] - res_m["R"]) / (2 * eps)
    err_E = abs(fd_E - res["dE_dL"])
    err_R = abs(fd_R - res["dR_dL"])
    print(f"q={float(qv):.2f} g={float(gv):.4f} L={float(Lv):.3f} Br={res['branch']} "
          f"err_dE={float(err_E):.2e} err_dR={float(err_R):.2e} dR_dL={float(res['dR_dL']):+.6e}")
    assert err_E < mp.mpf("1e-14")
    assert err_R < mp.mpf("1e-14")

print("\n=== 4. CHECKING BOUNDARY dR/dL AT L = 1/qt AND MAXIMIZER L*(gamma, q) ===")
for qv in [mp.mpf("0.05"), mp.mpf("0.25"), mp.mpf("0.5"), mp.mpf("0.75"), mp.mpf("0.95")]:
    qt_m = qv / (1 - qv)
    Lmax = 1 / qt_m
    g_crit = (1 + mp.sqrt((9 - 7 * qv) / (1 + qv))) / 2
    print(f"\n--- q = {float(qv)}, 1/qt = {float(Lmax):.4f}, g_cusp = {float(2/(1+qv)):.4f}, g_crit_NCVX = {float(g_crit):.4f} ---")
    for frac in [mp.mpf("0.01"), mp.mpf("0.05"), mp.mpf("0.15"), mp.mpf("0.3"), mp.mpf("0.5"), mp.mpf("0.7"), mp.mpf("0.9"), mp.mpf("0.99")]:
        gv = 1 + frac * (g_crit - 1)
        res_end = eval_geom(qv, gv, Lmax)
        # Scan 40 points in (0, Lmax] to locate L*
        best_R = (gv - 1)**2
        best_L = mp.mpf(0)
        best_br = "0"
        prev_dR = None
        sign_changes = 0
        for k in range(1, 41):
            Lv = Lmax * k / 40
            r = eval_geom(qv, gv, Lv)
            if r["R"] > best_R:
                best_R = r["R"]
                best_L = Lv
                best_br = r["branch"]
            if prev_dR is not None and prev_dR * r["dR_dL"] < 0:
                sign_changes += 1
            prev_dR = r["dR_dL"]
        print(f"  g={float(gv):.5f}: dR/dL(1/qt)={float(res_end['dR_dL']):+.4e} (Br_end={res_end['branch']}), "
              f"grid_L*/(1/qt)={float(best_L/Lmax):.3f} (Br={best_br}), sign_chg={sign_changes}, R*={float(best_R):.6f}")

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sympy as sp
import mpmath as mp

print("=== 1. SYMBOLIC VERIFICATION OF BRANCH-B STRICT POSITIVITY & L=1/qt IDENTITIES ===")
qt, L, s, u_d, R_d, chi_v = sp.symbols("qt L s u_d R_d chi_v", positive=True, real=True)
q = qt / (1 + qt)
A = 1 + qt * L**2 / 2
c2 = qt * (qt + sp.Rational(1, 2)) / A
alpha_q = 2 * qt / (2 * qt + 1)

# Verify (1 + qt*L^2)*c^2 - qt*(1 + qt) == -(qt/2)*(1 - c^2*L^2)
lhs = sp.simplify((1 + qt * L**2) * c2 - qt * (1 + qt))
rhs = sp.simplify(-(qt / 2) * (1 - c2 * L**2))
print("(1+qt L^2)c^2 - qt(1+qt) =", lhs)
print("-(qt/2)(1 - c^2 L^2)     =", rhs)
assert sp.simplify(lhs - rhs) == 0
print("Exact Branch-B algebraic cancellation identity: VERIFIED!")

# Verify L = 1/qt Branch B bracket:
# (1 + qt*L^2)*cos(dphi) - qt*L*W at L = 1/qt where cos(dphi) = qt*(L - u_d), W = R_d + L - u_d
L_end = 1 / qt
f0_end = (1 + qt * L_end**2) / 2
cos_dphi_end = qt * (L_end - u_d)
W_end = R_d + L_end - u_d
# dR/dL = (f0*dE/dL - qt*L*E)/f0^2
dE_B_end = q * W_end * cos_dphi_end
E_B_end = q * W_end**2 / 2
dR_B_end = sp.factor((f0_end * dE_B_end - qt * L_end * E_B_end) / f0_end**2)
target_dR_B_end = sp.factor(2 * q**3 * W_end * (qt * (L_end - u_d) - R_d))
print("dR/dL at L=1/qt (Branch B) =", dR_B_end)
assert sp.simplify(dR_B_end - target_dR_B_end) == 0
print("Branch B boundary derivative identity: VERIFIED!")

# Verify L = 1/qt Branch A bracket:
# E = qt/2*(L-s)^2 + (p^2 + chi^2)/2 with p = qt*(L-s)
# dE/dL = qt*(L-s)*cos(dphi) - sqrt(alpha_q)*chi*sin(dphi) with cos(dphi) = qt*(L-s)
sin_dphi = sp.Symbol("sin_dphi", positive=True)
E_A_end = qt / 2 * (L_end - s)**2 + (qt**2 * (L_end - s)**2 + chi_v**2) / 2
dE_A_end = qt * (L_end - s) * (qt * (L_end - s)) - sp.sqrt(alpha_q) * chi_v * sin_dphi
dR_A_end = sp.simplify((f0_end * dE_A_end - qt * L_end * E_A_end) / f0_end**2)
target_dR_A_end = sp.simplify(-2 * q**2 * chi_v * (sp.sqrt(alpha_q) / q * sin_dphi + chi_v))
print("dR/dL at L=1/qt (Branch A) =", dR_A_end)
assert sp.simplify(dR_A_end - target_dR_A_end) == 0
print("Branch A boundary derivative identity: VERIFIED!")

print("\n=== 2. HIGH-PRECISION MPMATH CHECK OF gamma_sat(q), TRANSITION, AND PSLQ ===")
mp.mp.dps = 80

def eval_geom_mp(q_m, g_m, L_m):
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
    if chi_cut <= 0:
        probe = s_cut / 2
        while chi_f(probe) <= 0:
            probe /= 2
        lo, hi = probe, s_cut
        for _ in range(280):
            mid = (lo + hi) / 2
            if chi_f(mid) > 0:
                lo = mid
            else:
                hi = mid
        u_d = (lo + hi) / 2
        R_d_v = p_f(u_d)
        if R_d_v <= qt_m * (L_m - u_d):
            branch = "B"
            u0 = u_d
            s_star = (qt_m * L_m + u_d - R_d_v) / (1 + qt_m)
            E_val = q_m / 2 * (R_d_v + L_m - u_d)**2
            chi_u0 = mp.mpf(0)
        else:
            branch = "A"
            lo, hi = mp.mpf(0), u_d
            for _ in range(280):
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
        for _ in range(280):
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
    return branch, R_val, dR_dL, u0, s_star

# Compute gamma_sat(q) for several q values
print("Exact boundary-saturation threshold gamma_sat(q) where L=1/qt switches Branch B -> Branch A:")
for q_str in ["0.01", "0.05", "0.1", "0.25", "0.5", "0.75", "0.9", "0.99"]:
    q_m = mp.mpf(q_str)
    qt_m = q_m / (1 - q_m)
    Lmax = 1 / qt_m
    aq_m = 2 * q_m / (1 + q_m)
    A_m = 1 / aq_m
    c_m = qt_m
    def Rbar_f(s_v):
        return 2 * mp.sqrt(1 + qt_m * Lmax * s_v - qt_m * s_v**2 / 2)
    def Rbar_p(s_v):
        return 2 * qt_m * (Lmax - s_v) / Rbar_f(s_v)
    def F_f(t_v):
        u = c_m * t_v
        if u >= 1:
            return mp.pi / (2 * mp.sqrt(aq_m)) - mp.pi / 2
        return mp.asin(u) / mp.sqrt(aq_m) - mp.atan2(mp.sqrt(aq_m) * u, mp.sqrt(1 - u**2))
    FL = F_f(Lmax)
    def zTN(s_v):
        r = Rbar_f(s_v)
        a = FL - F_f(Lmax - s_v)
        rp = Rbar_p(s_v)
        w = mp.sqrt(max(mp.mpf(0), 1 - rp**2))
        zx, zy = 2 - r * mp.cos(a), r * mp.sin(a)
        Tx = -rp * mp.cos(a) + w * mp.sin(a)
        Ty = rp * mp.sin(a) + w * mp.cos(a)
        return zx, zy, Tx, Ty
    s_cut = Lmax - mp.sin(mp.pi / 2 - mp.sqrt(aq_m) * mp.pi / 2) / c_m
    # Solve zy(u) - qt*(Lmax - u)*Ty(u) = 0 on (0, s_cut)
    def D_sat(u):
        zx, zy, Tx, Ty = zTN(u)
        return zy - qt_m * (Lmax - u) * Ty
    lo, hi = mp.mpf("1e-12") * s_cut, s_cut
    assert D_sat(lo) < 0 and D_sat(hi) > 0
    for _ in range(280):
        mid = (lo + hi) / 2
        if D_sat(mid) < 0:
            lo = mid
        else:
            hi = mid
    u_sat = (lo + hi) / 2
    zx, zy, Tx, Ty = zTN(u_sat)
    g_sat = 1 - zx + qt_m * (Lmax - u_sat) * Tx
    g_cusp = 2 / (1 + q_m)
    g_ncvx = (1 + mp.sqrt((9 - 7 * q_m) / (1 + q_m))) / 2
    # Check dR/dL(1/qt) at g_sat
    br, R_s, dR_s, u0_s, ss_s = eval_geom_mp(q_m, g_sat, Lmax)
    print(f"  q={q_str:>4}: g_sat={mp.nstr(g_sat, 12)} < g_cusp={mp.nstr(g_cusp, 12)} < g_ncvx={mp.nstr(g_ncvx, 12)}, |dR/dL(1/qt)|={float(abs(dR_s)):.2e}")
    assert g_sat > 1 and g_sat < g_cusp
    assert abs(dR_s) < mp.mpf("1e-40")

# Find exact L* and Phi at (q=1/2, gamma=4/3) and (q=1/2, gamma=11/10) to 75 digits and run PSLQ
print("\n=== 3. 75-DIGIT STATIONARY ROOT & PSLQ ALGEBRAICITY PROBE ===")
# (a) (q=1/2, gamma=4/3) - interior Branch A maximizer
q_m = mp.mpf("0.5")
g_m = mp.mpf(4) / 3
lo, hi = mp.mpf("0.9"), mp.mpf("0.99")
for _ in range(260):
    mid = (lo + hi) / 2
    _, _, dR_m, _, _ = eval_geom_mp(q_m, g_m, mid)
    if dR_m > 0:
        lo = mid
    else:
        hi = mid
L_star_cusp = (lo + hi) / 2
br, Phi_cusp, dR_cusp, u0_cusp, ss_cusp = eval_geom_mp(q_m, g_m, L_star_cusp)
print(f"(q=1/2, g=4/3): Br={br}, L*={mp.nstr(L_star_cusp, 30)}, s*={mp.nstr(ss_cusp, 30)}, Phi={mp.nstr(Phi_cusp, 30)}, |dR/dL|={float(abs(dR_cusp)):.2e}")

# Check PSLQ for algebraic degree <= 8 with maxcoeff 10^6
for name, val in [("L*(4/3, 1/2)", L_star_cusp), ("Phi(4/3, 1/2)", Phi_cusp)]:
    rel = mp.identify(val, constants=["pi", "sqrt(2)", "sqrt(3)"])
    poly = mp.pslq([val**k for k in range(9)], tol=mp.mpf("1e-50"), maxcoeff=10**6)
    print(f"  {name}: identify={rel}, deg<=8 PSLQ={poly}")

# (b) (q=1/2, gamma=11/10) - boundary-saturated Branch B maximizer L*=1/qt=1!
g_m2 = mp.mpf(11) / 10
br2, Phi_b, dR_b, u0_b, ss_b = eval_geom_mp(q_m, g_m2, mp.mpf(1))
print(f"(q=1/2, g=11/10) at L=1: Br={br2}, u_d={mp.nstr(u0_b, 30)}, s*={mp.nstr(ss_b, 30)}, Phi={mp.nstr(Phi_b, 30)}, dR/dL(1)={mp.nstr(dR_b, 12)}")
for name, val in [("u_d(11/10, 1/2)", u0_b), ("Phi(11/10, 1/2)", Phi_b)]:
    poly = mp.pslq([val**k for k in range(9)], tol=mp.mpf("1e-50"), maxcoeff=10**6)
    print(f"  {name}: deg<=8 PSLQ={poly}")

# Also check whether at (q=1/2, g=11/10) dR/dL > 0 on ALL of (0, 1]
min_dR = mp.mpf("inf")
for k in range(1, 51):
    Lv = mp.mpf(k) / 50
    br_k, R_k, dR_k, _, _ = eval_geom_mp(q_m, g_m2, Lv)
    if dR_k < min_dR:
        min_dR = dR_k
print(f"(q=1/2, g=11/10): min dR/dL on 50-point grid in (0, 1] = {mp.nstr(min_dR, 8)} (>0 confirms strictly increasing to L*=1!)")

# Also check L=1/qt at g = g_sat(1/2)
q_m = mp.mpf("0.5")
# re-check g_sat(1/2)
qt_m = mp.mpf(1)
Lmax = mp.mpf(1)
aq_m = mp.mpf(2) / 3
c_m = mp.mpf(1)
def zTN_half(s_v):
    r = 2 * mp.sqrt(1 + s_v - s_v**2 / 2)
    rp = 2 * (1 - s_v) / r
    def Fh(t_v):
        if t_v >= 1:
            return mp.pi / (2 * mp.sqrt(aq_m)) - mp.pi / 2
        return mp.asin(t_v) / mp.sqrt(aq_m) - mp.atan2(mp.sqrt(aq_m) * t_v, mp.sqrt(1 - t_v**2))
    a = Fh(1) - Fh(1 - s_v)
    w = mp.sqrt(max(mp.mpf(0), 1 - rp**2))
    return 2 - r * mp.cos(a), r * mp.sin(a), -rp * mp.cos(a) + w * mp.sin(a), rp * mp.sin(a) + w * mp.cos(a)
s_cut = 1 - mp.sin(mp.pi / 2 - mp.sqrt(aq_m) * mp.pi / 2)
lo, hi = mp.mpf("1e-12"), s_cut
for _ in range(280):
    mid = (lo + hi) / 2
    zx, zy, Tx, Ty = zTN_half(mid)
    if zy - (1 - mid) * Ty < 0:
        lo = mid
    else:
        hi = mid
u_sat_h = (lo + hi) / 2
zx, zy, Tx, Ty = zTN_half(u_sat_h)
g_sat_h = 1 - zx + (1 - u_sat_h) * Tx
print(f"g_sat(1/2) = {mp.nstr(g_sat_h, 30)}, deg<=8 PSLQ={mp.pslq([g_sat_h**k for k in range(9)], tol=mp.mpf('1e-50'), maxcoeff=10**6)}")

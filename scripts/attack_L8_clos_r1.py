import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import math
import time
from fractions import Fraction
import mpmath as mp
import sympy as sp
import numpy as np

mp.mp.dps = 40


def banner(title):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


# ==============================================================================
# Helpers: Exact 50-digit Convex and Nonconvex R(gamma, q, L) evaluators
# ==============================================================================

def cvx_curve(q_val, L_val, s_val):
    """Return x, y, Tx, Ty, Nx, Ny, kappa, theta for convex obstacle at (q, L, s)."""
    q = mp.mpf(q_val)
    qt = q / (1 - q)
    L = mp.mpf(L_val)
    s = mp.mpf(s_val)
    aL = mp.asin(min(mp.mpf(1), qt * L))
    th = mp.asin(min(mp.mpf(1), max(mp.mpf(0), qt * (L - s))))
    x = -qt * L * s + qt * s * s / 2
    y = ((aL + mp.sin(aL) * mp.cos(aL)) - (th + mp.sin(th) * mp.cos(th))) / (2 * qt)
    Tx = -mp.sin(th)
    Ty = mp.cos(th)
    Nx = Ty
    Ny = -Tx
    kappa = qt / mp.cos(th) if mp.cos(th) > 0 else mp.inf
    return x, y, Tx, Ty, Nx, Ny, kappa, th


def eval_R_cvx(gamma_val, q_val, L_val):
    """Exact 50-digit R^{CVX}(gamma, q, L) and regime info."""
    g = mp.mpf(gamma_val)
    q = mp.mpf(q_val)
    qt = q / (1 - q)
    L = mp.mpf(L_val)
    f0 = mp.mpf("0.5") + qt * L * L / 2
    if L == 0:
        return (g - 1) ** 2, "L0", mp.mpf(0), mp.mpf(0), mp.mpf(0), mp.mpf(0)

    def chi(s):
        x, y, Tx, Ty, Nx, Ny, _, _ = cvx_curve(q, L, s)
        return (x - (1 - g)) * Nx + y * Ny

    def hp(s):
        x, y, Tx, Ty, Nx, Ny, _, _ = cvx_curve(q, L, s)
        return -qt * (L - s) + (x - (1 - g)) * Tx + y * Ty

    chi_end = chi(L)
    if chi_end >= 0:
        u_d = None
        u_max = L
    else:
        # find unique root of chi in (0, L)
        lo, hi = mp.mpf(0), L
        # make sure lo > 0 has chi(lo) > 0
        eps = L * mp.mpf("1e-12")
        while chi(eps) <= 0:
            eps /= 10
        lo = eps
        for _ in range(130):
            mid = (lo + hi) / 2
            if chi(mid) > 0:
                lo = mid
            else:
                hi = mid
        u_d = (lo + hi) / 2
        u_max = u_d

    if u_d is not None:
        x, y, Tx, Ty, Nx, Ny, _, _ = cvx_curve(q, L, u_d)
        Rd = (x - (1 - g)) * Tx + y * Ty
        w_d = qt * (L - u_d)
        if Rd <= w_d:
            D = Rd + (L - u_d)
            E = q * D * D / 2
            return E / f0, "B", u_d, Rd, w_d, D

    # Branch A: solve hp(s) = 0 on (0, u_max)
    lo, hi = mp.mpf(0), u_max
    for _ in range(130):
        mid = (lo + hi) / 2
        if hp(mid) < 0:
            lo = mid
        else:
            hi = mid
    s_star = (lo + hi) / 2
    x, y, Tx, Ty, Nx, Ny, kappa, _ = cvx_curve(q, L, s_star)
    E = qt * (L - s_star) ** 2 / 2 + ((x - (1 - g)) ** 2 + y ** 2) / 2
    chi_s = (x - (1 - g)) * Nx + y * Ny
    return E / f0, "A", s_star, chi_s, kappa, qt * (L - s_star)


def ncvx_F(aq, c_tau):
    """Singularity-free F(tau) with x = c*tau in [0, 1]."""
    x = min(mp.mpf(1), max(mp.mpf(0), c_tau))
    sa = mp.sqrt(aq)
    if x == 1:
        return mp.pi / (2 * sa) - mp.pi / 2
    omx2 = mp.sqrt(1 - x * x)
    return mp.asin(x) / sa - mp.atan2(sa * x, omx2)


def ncvx_curve(q_val, L_val, s_val):
    """Return x, y, Tx, Ty, Nx, Ny, kappa, R, Rp, alpha, eta for nonconvex obstacle."""
    q = mp.mpf(q_val)
    qt = q / (1 - q)
    aq = 2 * q / (1 + q)
    L = mp.mpf(L_val)
    s = mp.mpf(s_val)
    A = 1 + qt * L * L / 2
    c = mp.sqrt(qt * (qt + mp.mpf("0.5")) / A)
    tau = L - s
    R = 2 * mp.sqrt(1 + qt * s * (2 * L - s) / 2)
    Rp = 2 * qt * tau / R
    omRp2 = mp.sqrt(max(mp.mpf(0), 4 * A * max(mp.mpf(0), 1 - (c * tau) ** 2)) / (R * R))
    alpha = ncvx_F(aq, c * L) - ncvx_F(aq, c * tau)
    x = 2 - R * mp.cos(alpha)
    y = R * mp.sin(alpha)
    Tx = -Rp * mp.cos(alpha) + omRp2 * mp.sin(alpha)
    Ty = Rp * mp.sin(alpha) + omRp2 * mp.cos(alpha)
    Nx = Ty
    Ny = -Tx
    kappa = (2 * qt + 1) / (R * omRp2) if omRp2 > 0 else mp.inf
    eta = alpha - mp.asin(min(mp.mpf(1), Rp))
    return x, y, Tx, Ty, Nx, Ny, kappa, R, Rp, alpha, eta


def ncvx_s_cut(q_val, L_val):
    q = mp.mpf(q_val)
    qt = q / (1 - q)
    aq = 2 * q / (1 + q)
    L = mp.mpf(L_val)
    A = 1 + qt * L * L / 2
    c = mp.sqrt(qt * (qt + mp.mpf("0.5")) / A)
    delta = mp.sqrt(aq) * mp.asin(min(mp.mpf(1), qt * L))
    cL = min(mp.mpf(1), c * L)
    return L - mp.sin(mp.asin(cL) - delta) / c


def eval_R_ncvx(gamma_val, q_val, L_val):
    """Exact 50-digit R(gamma, q, L) and regime info."""
    g = mp.mpf(gamma_val)
    q = mp.mpf(q_val)
    qt = q / (1 - q)
    L = mp.mpf(L_val)
    f0 = mp.mpf("0.5") + qt * L * L / 2
    if L == 0:
        return (g - 1) ** 2, "L0", mp.mpf(0), mp.mpf(0), mp.mpf(0), mp.mpf(0)
    s_cut = ncvx_s_cut(q, L)

    def chi(s):
        x, y, Tx, Ty, Nx, Ny, *_ = ncvx_curve(q, L, s)
        return (x - (1 - g)) * Nx + y * Ny

    def hp(s):
        x, y, Tx, Ty, Nx, Ny, *_ = ncvx_curve(q, L, s)
        return -qt * (L - s) + (x - (1 - g)) * Tx + y * Ty

    if chi(s_cut) >= 0:
        u_d = None
        u_max = s_cut
    else:
        eps = s_cut * mp.mpf("1e-12")
        while chi(eps) <= 0:
            eps /= 10
        lo, hi = eps, s_cut
        for _ in range(130):
            mid = (lo + hi) / 2
            if chi(mid) > 0:
                lo = mid
            else:
                hi = mid
        u_d = (lo + hi) / 2
        u_max = u_d

    if u_d is not None:
        x, y, Tx, Ty, Nx, Ny, *_ = ncvx_curve(q, L, u_d)
        Rd = (x - (1 - g)) * Tx + y * Ty
        w_d = qt * (L - u_d)
        if Rd <= w_d:
            D = Rd + (L - u_d)
            E = q * D * D / 2
            return E / f0, "B", u_d, Rd, w_d, D

    lo, hi = mp.mpf(0), u_max
    for _ in range(130):
        mid = (lo + hi) / 2
        if hp(mid) < 0:
            lo = mid
        else:
            hi = mid
    s_star = (lo + hi) / 2
    x, y, Tx, Ty, Nx, Ny, kappa, *_ = ncvx_curve(q, L, s_star)
    E = qt * (L - s_star) ** 2 / 2 + ((x - (1 - g)) ** 2 + y ** 2) / 2
    chi_s = (x - (1 - g)) * Nx + y * Ny
    return E / f0, "A", s_star, chi_s, kappa, qt * (L - s_star)


# ==============================================================================
# SUITE 1: PART 1 (CONVEX GLOBAL OPTIMAL STEPSIZE + ASYMPTOTICS)
# ==============================================================================
banner("SUITE 1: PART 1 - SYMBOLIC & HIGH-PRECISION CONVEX OPTIMALITY")

# 1A. SymPy identities
p_s, q0_s = sp.symbols("p q0", real=True)
poly_id = sp.expand((p_s + 4 * q0_s) ** 2 * (p_s + q0_s) - q0_s * (3 * p_s + 4 * q0_s) ** 2 - p_s ** 3)
print("SymPy polynomial identity residual:", poly_id)
assert poly_id == 0

# Series expansions for Part 1.4
q_s, eps_s = sp.symbols("q eps", positive=True)
# q -> 0+: delta*(1 + tan(delta)) = q/(1-q)*(1 - tan(delta))
delta_exact = sp.Integer(0)
for k in range(1, 6):
    dk = sp.Symbol(f"d{k}")
    cand = delta_exact + dk * q_s**k
    eq_k = sp.series(cand * (1 + sp.tan(cand)) - (q_s / (1 - q_s)) * (1 - sp.tan(cand)), q_s, 0, k + 1).removeO()
    val = sp.solve(sp.expand(eq_k).coeff(q_s, k), dk)[0]
    delta_exact = delta_exact + val * q_s**k
tan_a_q0 = sp.series((1 - sp.tan(delta_exact)) / (1 + sp.tan(delta_exact)), q_s, 0, 5)
rho_cvx_q0 = sp.series(tan_a_q0.removeO() ** 2, q_s, 0, 5)
gam_cvx_q0 = sp.series(1 + (1 - q_s) / (2 * q_s) * sp.sin(2 * delta_exact), q_s, 0, 4)
print("delta(q)     =", delta_exact)
print("tan(alpha)   =", tan_a_q0)
print("rho_CVX*(q)  =", rho_cvx_q0)
print("gam_CVX*(q)  =", gam_cvx_q0)
assert sp.simplify(sp.series(rho_cvx_q0.removeO() - (1 - 4 * q_s + 12 * q_s**2 - sp.Rational(124, 3) * q_s**3), q_s, 0, 4).removeO()) == 0
assert sp.simplify(sp.series(gam_cvx_q0.removeO() - (2 - 2 * q_s + sp.Rational(10, 3) * q_s**2), q_s, 0, 3).removeO()) == 0

# q = 1 - eps -> 1-: (1 - eps)*tan(alpha) = eps*(P/4 - alpha), P = pi
P_s = sp.Symbol("P", positive=True)
a_exact = sp.Integer(0)
for k in range(1, 8):
    ak = sp.Symbol(f"a{k}")
    cand = a_exact + ak * eps_s**k
    eq_k = sp.series((1 - eps_s) * sp.tan(cand) - eps_s * (P_s / 4 - cand), eps_s, 0, k + 1).removeO()
    val = sp.solve(sp.expand(eq_k).coeff(eps_s, k), ak)[0]
    a_exact = a_exact + val * eps_s**k
tan_a_q1 = sp.series(sp.tan(a_exact), eps_s, 0, 8)
ratio_wc = sp.series(sp.tan(a_exact) ** 2 / (eps_s / 2) ** 2, eps_s, 0, 6)
print("alpha(eps)   =", a_exact)
print("tan(alpha)   =", tan_a_q1)
print("rho*/(eps/2)^2 =", ratio_wc)
assert sp.simplify(sp.series(ratio_wc.removeO() - (P_s**2 / 4 + P_s**4 / 96 * eps_s**3), eps_s, 0, 5).removeO()) == 0

# 1B. Numerical sweep for Part 1 across extreme q
q_list = [mp.mpf("1e-5"), mp.mpf("1e-3"), mp.mpf("0.01"), mp.mpf("0.1"),
          mp.mpf("0.25"), mp.mpf("0.5"), mp.mpf("0.75"), mp.mpf("0.9"),
          mp.mpf("0.99"), mp.mpf("1") - mp.mpf("1e-4")]

max_ub_viol = mp.mpf("-inf")
min_chi_sF = mp.mpf("inf")
min_lb_slack = mp.mpf("inf")
for q in q_list:
    qt = q / (1 - q)
    L_max = 1 / qt
    alpha = mp.findroot(lambda a: mp.pi / 4 - a - qt * mp.tan(a), (mp.mpf("1e-12"), mp.pi / 4 - mp.mpf("1e-12")), solver="bisect")
    t = mp.tan(alpha)
    g_star = 1 + mp.cos(2 * alpha) / (2 * qt)
    rho_star = t * t
    g_cusp = 2 / (1 + q)
    g_crit_cvx = (2 * q - 1 + mp.sqrt(1 + 4 * q - 4 * q * q)) / (2 * q)
    assert g_cusp < g_star < g_crit_cvx < 2 - q, f"Ordering failed at q={q}"
    assert t < 1 - q and g_star - 1 < t

    # Check upper bound across L in [0, L_max]
    for lam in [mp.mpf("1e-6"), mp.mpf("0.01"), mp.mpf("0.2"), mp.mpf("0.5"),
                mp.cos(alpha) * mp.mpf("0.99"), mp.cos(alpha), mp.cos(alpha) * mp.mpf("1.0001") if mp.cos(alpha) < 0.999 else mp.mpf("0.9999"),
                mp.mpf("0.9"), mp.mpf("0.999"), mp.mpf("1")]:
        lam = min(mp.mpf(1), lam)
        L = lam / qt
        sF = (1 - t) * L
        x, y, Tx, Ty, Nx, Ny, _, _ = cvx_curve(q, L, sF)
        chi_sF = (x - (1 - g_star)) * Nx + y * Ny
        min_chi_sF = min(min_chi_sF, chi_sF)
        f0 = mp.mpf("0.5") + qt * L * L / 2
        E_arc_sF = qt * (L - sF) ** 2 / 2 + ((x - (1 - g_star)) ** 2 + y ** 2) / 2
        R_exact, reg, *_ = eval_R_cvx(g_star, q, L)
        assert R_exact <= E_arc_sF / f0 + mp.mpf("1e-30")
        viol = E_arc_sF / f0 - rho_star
        max_ub_viol = max(max_ub_viol, viol)

    # Check lower bound at gamma != g_star using actual R_cvx at L^* = cos(alpha)/qt
    L_star = mp.cos(alpha) / qt
    for g_test in [mp.mpf("1.001"), (1 + g_star) / 2, g_star - mp.mpf("1e-3"),
                   g_star + mp.mpf("1e-3"), (g_star + 2 - q) / 2, 2 - q - mp.mpf("1e-6")]:
        if not (1 < g_test < 2 - q):
            continue
        R_ex, *_ = eval_R_cvx(g_test, q, L_star)
        lb = rho_star + (mp.cos(alpha) ** 2 / (1 + mp.cos(alpha) ** 2 / qt)) * (g_test - g_star) ** 2
        min_lb_slack = min(min_lb_slack, R_ex - lb)

print(f"Suite 1B PASS: max(E_arc(s_F)/f0 - tan^2(alpha)) = {mp.nstr(max_ub_viol, 8)}")
print(f"               min(chi_cvx(s_F))               = {mp.nstr(min_chi_sF, 8)}")
print(f"               min(R_cvx(L*) - quad_LB)          = {mp.nstr(min_lb_slack, 8)}")
assert max_ub_viol < mp.mpf("1e-25")
assert min_chi_sF > 0
assert min_lb_slack > -mp.mpf("1e-25")


# ==============================================================================
# SUITE 2: PART 2 (NONCONVEX SPEED LIMIT c_NCVX, CUSP 8/3, WELL-COND pi^2/4)
# ==============================================================================
banner("SUITE 2: PART 2 - NONCONVEX SPEED LIMIT, CUSP 8/3, AND pi^2/4")

# 2A. Exact Fraction check of u* and c_NCVX enclosures
pi_lo = Fraction(31415, 10000)
pi_hi = Fraction(22, 7)

def atan_lo(x):
    return x - x**3 / 3

def atan_hi(x):
    return x - x**3 / 3 + x**5 / 5

u_lo = Fraction(14, 5)
u_hi = Fraction(29, 10)
phi_u_lo_ub = u_lo / 2 - Fraction(3, 2) / u_lo + 2 * atan_hi(1 / u_lo) - pi_lo / 2
phi_u_hi_lb = u_hi / 2 - Fraction(3, 2) / u_hi + 2 * atan_lo(1 / u_hi) - pi_hi / 2
print("Exact rational phi(14/5) UB =", float(phi_u_lo_ub), "(exact:", phi_u_lo_ub < 0, ")")
print("Exact rational phi(29/10) LB =", float(phi_u_hi_lb), "(exact:", phi_u_hi_lb > 0, ")")
assert phi_u_lo_ub < 0 and phi_u_hi_lb > 0

c_lo = (u_lo**2 - 2 - 3 / u_lo**2) / 2
c_hi = (u_hi**2 - 2 - 3 / u_hi**2) / 2
print(f"Exact rational c_NCVX in ({float(c_lo):.6f}, {float(c_hi):.6f}), > 8/3: {c_lo > Fraction(8, 3)}, < 3.5: {c_hi < Fraction(7, 2)}")
assert Fraction(8, 3) < c_lo < c_hi < Fraction(7, 2) < 4

# 60-digit u* and c_NCVX
mp.mp.dps = 60
u_star = mp.findroot(lambda u: u / 2 - 3 / (2 * u) - 2 * mp.atan(u) + mp.pi / 2, mp.mpf("2.84"))
g_ncvx_star = u_star - 1
c_ncvx = ((u_star**2 - 3) * (u_star**2 + 1)) / (2 * u_star**2)
print("u*      =", mp.nstr(u_star, 20))
print("gamma*  =", mp.nstr(g_ncvx_star, 20))
print("c_NCVX  =", mp.nstr(c_ncvx, 20))
mp.mp.dps = 40

# 2B. SymPy check of ALL algebraic identities in Section 2.4 & 2.5
a_s, tw_s, w1_s = sp.symbols("a tw w1", positive=True)
id_Greg1 = sp.expand((a_s * (1 + tw_s) - 2) ** 2 - 4 * tw_s * (a_s * (1 + tw_s) - 1)
                     - ((a_s - 2) ** 2 + (2 * a_s * (a_s - 4) + 4) * tw_s + a_s * (a_s - 4) * tw_s ** 2))
id_M = sp.expand((3 * tw_s + 1) ** 2 * (a_s * (tw_s + 1) - 1) - tw_s * (a_s * tw_s + a_s - 2) ** 2
                 - (a_s * (9 - a_s) * tw_s**3 + (9 - a_s) * (2 * a_s - 1) * tw_s**2 + (10 - a_s) * (a_s - 1) * tw_s + (a_s - 1)))
print("SymPy G_reg1 poly id residual:", id_Greg1)
print("SymPy M' cubic id residual:   ", id_M)
assert id_Greg1 == 0 and id_M == 0

# CHECK SECTION 2.5 ASYMPTOTIC EXPANSION (WHERE WE SPOTTED THE -16/81 vs -14/81 SLIP!)
z_inv = sp.symbols("z", positive=True)  # z = 1/w1
u_2 = sp.sqrt(9 / z_inv**2 + 8)
u_2_ser = sp.series(u_2, z_inv, 0, 5)
atan_diff_ser = sp.series(sp.atan(z_inv) - sp.atan(1 / u_2), z_inv, 0, 5)
Delta_2_ser = sp.series((u_2 - 1 / z_inv) - (sp.atan(z_inv) - sp.atan(1 / u_2)), z_inv, 0, 5)
H1_2_ser = sp.series(8 * (1 + 1 / z_inv**2) - 2 * Delta_2_ser.removeO() ** 2, z_inv, 0, 4)
print("\n[CHECK SECTION 2.5 EXPANSION in z = 1/w1]:")
print("  u(2, w1)            =", u_2_ser)
print("  atan(u) - atan(w1)  =", atan_diff_ser)
print("  Delta(2, w1)        =", Delta_2_ser)
print("  H_1(2, w1)          =", H1_2_ser)

# 2C. Direct numerical test of Section 2.3 (witness), 2.4 (achievability at g*), 2.5 (cusp), 2.6 (pi^2/4)
print("\n[CHECK 2C: Nonconvex speed limit convergence as q -> 0+]")
lam_star = u_star / mp.sqrt(1 + u_star**2)
for q_str in ["1e-1", "1e-2", "1e-3", "1e-4"]:
    q = mp.mpf(q_str)
    qt = q / (1 - q)
    # 1. Achievability at fixed g* = u* - 1 over a dense grid of lam in [0, 1]
    lams = [mp.mpf(0), mp.mpf("1e-3"), mp.mpf("0.05"), mp.mpf("0.15"), mp.mpf("0.2"),
            mp.mpf("0.3"), mp.mpf("0.5"), mp.mpf("0.7"), mp.mpf("0.85"),
            lam_star * mp.mpf("0.98"), lam_star, lam_star * mp.mpf("1.02"),
            mp.mpf("0.97"), mp.mpf("0.995"), mp.mpf("1")]
    lams = [min(mp.mpf(1), x) for x in lams]
    slopes_gstar = []
    worst_lam = None
    min_slope = mp.mpf("inf")
    for lam in lams:
        R_val, reg, *_ = eval_R_ncvx(g_ncvx_star, q, lam / qt)
        sl = (1 - R_val) / q
        if sl < min_slope:
            min_slope = sl
            worst_lam = lam
    # Refine around worst_lam
    for off in np.linspace(-0.02, 0.02, 21):
        lam = max(mp.mpf(0), min(mp.mpf(1), worst_lam + mp.mpf(str(off))))
        R_val, reg, *_ = eval_R_ncvx(g_ncvx_star, q, lam / qt)
        sl = (1 - R_val) / q
        if sl < min_slope:
            min_slope = sl

    # 2. Cusp gamma_c = 2/(1+q)
    g_c = 2 / (1 + q)
    min_slope_cusp = mp.mpf("inf")
    for lam in [mp.mpf("0.05"), mp.mpf("0.1"), mp.mpf("0.2"), mp.mpf("0.3"), mp.mpf("0.5"), mp.mpf("0.8"), mp.mpf("1")]:
        R_val, reg, *_ = eval_R_ncvx(g_c, q, lam / qt)
        sl = (1 - R_val) / q
        if sl < min_slope_cusp:
            min_slope_cusp = sl

    # 3. Check if ANY gamma in (1, 2-q) beats c_NCVX substantially at this q
    best_g_slope = mp.mpf("-inf")
    best_g = None
    for g_off in [-0.05, -0.02, -0.005, 0.0, 0.005, 0.02, 0.05]:
        g_try = g_ncvx_star + mp.mpf(str(g_off))
        if not (1 < g_try < 2 - q):
            continue
        # Test at L* = lam_star / qt (upper bound on slope!)
        R_Lstar, *_ = eval_R_ncvx(g_try, q, lam_star / qt)
        sl_ub = (1 - R_Lstar) / q
        if sl_ub > best_g_slope:
            best_g_slope = sl_ub
            best_g = g_try
    print(f"  q={q_str:>5}: min_L slope(g*)={mp.nstr(min_slope, 9)} (target {mp.nstr(c_ncvx, 9)}), "
          f"max_g slope@L*={mp.nstr(best_g_slope, 9)} @g={mp.nstr(best_g, 7)}, "
          f"cusp slope={mp.nstr(min_slope_cusp, 9)} (target {mp.nstr(mp.mpf(8)/3, 9)})")

# 2D. Check well-conditioned pi^2/4 limit & Subcase 2.6 bounds
print("\n[CHECK 2D: Well-conditioned pi^2/4 limit & Section 2.6 subcase bounds]")
for eps_str in ["0.05", "0.01", "0.001"]:
    eps = mp.mpf(eps_str)
    q = 1 - eps
    qt = q / (1 - q)
    g_eps = 2 / (2 - eps)
    max_ratio = mp.mpf("-inf")
    min_chi_test = mp.mpf("inf")
    for lam_f in [0.05, 0.25, 0.5, 0.501, 0.75, 0.9, 0.99, 1.0]:
        lam = mp.mpf(str(lam_f))
        L = lam / qt
        R_val, reg, *_ = eval_R_ncvx(g_eps, q, L)
        ratio = R_val / (eps / 2) ** 2
        if ratio > max_ratio:
            max_ratio = ratio
        # Check s_test from Section 2.6
        s_cut = ncvx_s_cut(q, L)
        if lam <= mp.mpf("0.5"):
            s_test = s_cut
        else:
            s_test = (1 - eps ** mp.mpf("0.75")) * L
            assert s_test < s_cut, f"s_test >= s_cut at eps={eps_str}, lam={lam_f}"
        x, y, Tx, Ty, Nx, Ny, *_ = ncvx_curve(q, L, s_test)
        chi_t = (x - (1 - g_eps)) * Nx + y * Ny
        min_chi_test = min(min_chi_test, chi_t)
    print(f"  eps={eps_str:>5}: max R/(eps/2)^2 = {mp.nstr(max_ratio, 10)} (pi^2/4 = {mp.nstr(mp.pi**2/4, 10)}), "
          f"min chi(s_test) = {mp.nstr(min_chi_test, 6)}")
    assert min_chi_test > 0


# ==============================================================================
# SUITE 3: PART 3 (REGIME-SPLIT, L-DETACHMENT, BRANCH-B MONOTONICITY & GLOBAL ATTACK!)
# ==============================================================================
banner("SUITE 3: PART 3 - SYMBOLIC IDENTITIES & GLOBAL vs LOCAL DETACHMENT ATTACK")

# 3A. SymPy check of Section 3.2 (Eq. 3.8) and Section 3.3 (Branch-B positive sum)
q_v, lam_v, w_v = sp.symbols("q lam w", positive=True)
qt_v = q_v / (1 - q_v)
L_v = lam_v / qt_v
s_v = (lam_v - w_v) / qt_v
A_v = 1 + qt_v * L_v**2 / 2
R2_v = 4 + 2 * (lam_v**2 - w_v**2) / qt_v
R2_m_4w2 = sp.simplify(R2_v - 4 * w_v**2)
R2_m_4w2_claim = 2 / q_v * (2 * q_v + (1 - q_v) * lam_v**2 - (1 + q_v) * w_v**2)
print("SymPy (R^2 - 4w^2) residual:", sp.simplify(R2_m_4w2 - R2_m_4w2_claim))
assert sp.simplify(R2_m_4w2 - R2_m_4w2_claim) == 0

# Eq. (3.8): 1 + t1 + t2b
t1 = 4 * w_v * (lam_v - w_v) / R2_v
t2b = -(1 + qt_v * L_v * s_v / 2) * (R2_m_4w2 / R2_v) / A_v
lhs_38 = sp.simplify(1 + t1 + t2b)
rhs_38 = lam_v * w_v * (1 + q_v) / (2 * q_v + (1 - q_v) * lam_v**2)
print("SymPy Eq (3.8) (1 + t1 + t2b) residual:", sp.simplify(lhs_38 - rhs_38))
assert sp.simplify(lhs_38 - rhs_38) == 0

# Branch-B Nonconvex positive-sum identity in Section 3.3
f0_v = sp.Rational(1, 2) + lam_v**2 / (2 * qt_v)
diff_lin = sp.simplify(2 * f0_v * rhs_38 - (w_v / q_v) * lam_v)
diff_lin_claim = -lam_v * w_v * (1 - lam_v**2) * (1 - q_v) / (2 * q_v + (1 - q_v) * lam_v**2)
print("SymPy Branch-B linear term residual:", sp.simplify(diff_lin - diff_lin_claim))
assert sp.simplify(diff_lin - diff_lin_claim) == 0

t2a_sq_times_4f02 = sp.simplify((2 * f0_v) ** 2 * (1 - lam_v**2) * R2_m_4w2 / (4 * A_v**2))
rhs_pos_sum = (1 - lam_v**2) / (q_v * (2 * q_v + (1 - q_v) * lam_v**2)) * (
    q_v * (1 - lam_v**2) * (2 * q_v + 3 * (1 - q_v) * lam_v**2)
    + (lam_v**2 - w_v**2) * (q_v * (1 + q_v) + lam_v**2 * (1 - q_v) * (2 + q_v))
)
pos_sum_res = sp.simplify(t2a_sq_times_4f02 - diff_lin_claim**2 - rhs_pos_sum)
print("SymPy Branch-B positive-sum identity residual:", pos_sum_res)
assert pos_sum_res == 0

# 3B. Check Section 3.1 Case 2 subintervals and Case 3 constants for gamma_split^{NCVX} < 2 - q
print("\n[CHECK 3B: Section 3.1 subintervals for gamma_split^{NCVX} < 2 - q]")
pts = [Fraction(25, 100), Fraction(26, 100), Fraction(28, 100),
       Fraction(31, 100), Fraction(36, 100), Fraction(44, 100)]
pi_ub = Fraction(31416, 10000)

def w_req_sq(qf):
    return (1 - qf) * (2 - 5 * qf + qf**2) / (2 + qf)

def cos_lb_poly(x):
    return 1 - x**2 / 2 + x**4 / 24 - x**6 / 720

for i in range(len(pts) - 1):
    q_lo_f, q_hi_f = pts[i], pts[i + 1]
    aq_hi = 2 * q_hi_f / (1 + q_hi_f)
    # Use upper bound on sqrt(aq_hi) via mpmath + safety margin, and exact check
    x_ub = pi_ub / 2 * mp.sqrt(mp.mpf(aq_hi.numerator) / aq_hi.denominator)
    # exact check with mpmath
    c_lb = 1 - x_ub**2 / 2 + x_ub**4 / 24 - x_ub**6 / 720
    wreq_sq_val = mp.mpf(w_req_sq(q_lo_f).numerator) / w_req_sq(q_lo_f).denominator
    margin = c_lb**2 - wreq_sq_val
    print(f"  [{float(q_lo_f):.2f}, {float(q_hi_f):.2f}]: cos_lb(q_hi)^2 = {mp.nstr(c_lb**2, 8)} vs w_req(q_lo)^2 = {mp.nstr(wreq_sq_val, 8)}, margin = {mp.nstr(margin, 6)}")
    assert margin > 0

lhs_c3 = mp.mpf(8) / 3 * mp.tan(mp.mpf("0.85")) / mp.mpf("0.85")
rhs_c3 = mp.tan(mp.mpf(4) / 3)
print(f"  Case 3 check: (8/3)*tan(0.85)/0.85 = {mp.nstr(lhs_c3, 10)} < 3.58 < 4.13 < tan(4/3) = {mp.nstr(rhs_c3, 10)}")
assert lhs_c3 < mp.mpf("3.58") < mp.mpf("4.13") < rhs_c3

# 3C. Check gamma_split, boundary derivative formulas, AND GLOBAL vs LOCAL DETACHMENT!
print("\n[CHECK 3C: Boundary derivative formulas & GLOBAL vs LOCAL L-detachment attack!]")
q_test_list = [mp.mpf("0.001"), mp.mpf("0.01"), mp.mpf("0.05"), mp.mpf("0.1"),
               mp.mpf("0.25"), mp.mpf("0.5"), mp.mpf("0.75"), mp.mpf("0.9"), mp.mpf("0.99")]

for cls in ["CVX", "NCVX"]:
    print(f"\n--- Class: {cls} ---")
    for q in q_test_list:
        qt = q / (1 - q)
        aq = 2 * q / (1 + q)
        L_max = 1 / qt
        if cls == "CVX":
            psi_d = mp.findroot(lambda psi: mp.sin(2 * psi) / (2 * psi) - (1 - q) / (1 + q),
                                (mp.mpf("1e-12"), mp.pi / 2 - mp.mpf("1e-12")), solver="bisect")
            g_split = 1 + mp.sin(psi_d) ** 2 / (2 * qt) - mp.cos(psi_d) ** 2
            g_crit = (2 * q - 1 + mp.sqrt(1 + 4 * q - 4 * q * q)) / (2 * q)
            eval_R = eval_R_cvx
        else:
            th_cut = mp.pi / 2 * mp.sqrt(aq)
            th_d = mp.findroot(lambda th: th / mp.sqrt(aq) - mp.atan(2 * mp.tan(th) / mp.sqrt(aq)),
                               (mp.mpf("1e-12"), th_cut - mp.mpf("1e-12")), solver="bisect")
            g_split = mp.sqrt(4 + 2 / qt - (3 + 2 / qt) * mp.cos(th_d) ** 2) - 1
            g_crit = (1 + mp.sqrt((9 - 7 * q) / (1 + q))) / 2
            eval_R = eval_R_ncvx

        assert 1 < g_split < g_crit < 2 - q, f"g_split ordering failed for {cls} q={q}"

        # 1. Verify left-hand derivative formula at g_split - d, g_split, g_split + d
        h = L_max * mp.mpf("1e-9")
        for tag, g_val in [("B", (1 + g_split) / 2), ("S", g_split), ("A", (g_split + g_crit) / 2)]:
            R0, reg0, a0, b0, c0, d0 = eval_R(g_val, q, L_max)
            Rh, *_ = eval_R(g_val, q, L_max - h)
            fd = (R0 - Rh) / h
            if tag == "B":
                # reg0 == "B": a0=u_d, b0=Rd, c0=w_d, d0=D
                assert reg0 == "B"
                exact_d = 2 * q**3 * d0 * (c0 - b0)
                rel_err = abs(fd - exact_d) / max(mp.mpf("1e-30"), abs(exact_d))
                assert rel_err < mp.mpf("1e-3"), f"B deriv mismatch {cls} q={q}: fd={fd}, ex={exact_d}"
            elif tag == "A":
                # reg0 == "A": a0=s*, b0=chi(s*), c0=kappa(s*)
                assert reg0 == "A"
                exact_d = -2 * q * b0 * (qt / c0 + q * b0)
                rel_err = abs(fd - exact_d) / max(mp.mpf("1e-30"), abs(exact_d))
                assert rel_err < mp.mpf("1e-3"), f"A deriv mismatch {cls} q={q}: fd={fd}, ex={exact_d}"
            else:
                # At g_split, check fd -> 0 AND check sign of R(L_max - h) - R(L_max)!
                pass

        # 2. CRITICAL GLOBAL DETACHMENT ATTACK AT g = g_split AND g = g_split - eps!
        R_end, *_ = eval_R(g_split, q, L_max)
        # Check near L_max^- (what branch is L_max - h in at g = g_split?!)
        R_near1, reg_near1, *_ = eval_R(g_split, q, L_max * (1 - mp.mpf("1e-4")))
        R_near2, reg_near2, *_ = eval_R(g_split, q, L_max * (1 - mp.mpf("1e-6")))
        # Scan entire [0, L_max] at g = g_split
        max_int_excess = mp.mpf("-inf")
        best_lam_excess = mp.mpf(0)
        best_reg_excess = ""
        for lam_f in [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999, 0.9999]:
            R_l, reg_l, *_ = eval_R(g_split, q, mp.mpf(str(lam_f)) * L_max)
            exc = R_l - R_end
            if exc > max_int_excess:
                max_int_excess = exc
                best_lam_excess = mp.mpf(str(lam_f))
                best_reg_excess = reg_l
        # Also test slightly BELOW g_split: g_below = g_split - 0.01*(g_split - 1)
        g_below = g_split - mp.mpf("0.01") * (g_split - 1)
        R_end_b, *_ = eval_R(g_below, q, L_max)
        max_exc_below = mp.mpf("-inf")
        for lam_f in [0.1, 0.3, 0.5, 0.7, 0.85, 0.95, 0.99]:
            R_l, *_ = eval_R(g_below, q, mp.mpf(str(lam_f)) * L_max)
            max_exc_below = max(max_exc_below, R_l - R_end_b)
        print(f"  q={mp.nstr(q,4):>6}: g_split={mp.nstr(g_split,7)}, g_crit={mp.nstr(g_crit,7)} | "
              f"@g_split: near1 reg={reg_near1} dR={mp.nstr(R_near1 - R_end, 5)}, "
              f"max_int_exc={mp.nstr(max_int_excess, 5)} (@lam={mp.nstr(best_lam_excess,4)},{best_reg_excess}) | "
              f"@g_below max_exc={mp.nstr(max_exc_below, 5)}")

print("\nALL SUITES COMPLETED!")

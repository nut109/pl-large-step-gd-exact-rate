#!/usr/bin/env python3
"""
Comprehensive Remote Adversarial Verification Suite for Lemma L8 (Round 2/3).
Tests EVERY intermediate algebraic identity, zero-float rational bracket,
series expansion, 2D Moreau witness (incl. gamma >= 2 - q), self-contained
convex Eikonal/involute upper bound, nonconvex speed limit & cusp 8/3 &
well-conditioned pi^2/4 limit, and Part 3 C^1 branch-matching, boundary
derivatives, and Branch-B monotonicity.

Strictly CPU-only (CUDA_VISIBLE_DEVICES=""), single-threaded BLAS, zero local compute.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys
import time
from fractions import Fraction
import numpy as np
import sympy as sp
import mpmath as mp

sys.stdout.reconfigure(line_buffering=True)
mp.mp.dps = 60

t0 = time.time()
failures = []


def check(cond, msg):
    if not cond:
        failures.append(msg)
        print(f"  [FAIL] {msg}")
    else:
        print(f"  [PASS] {msg}")


# =============================================================================
# SHARED HIGH-PRECISION CURVE & TWO-BRANCH EVALUATORS
# =============================================================================

def bisect_root(fn, a, b, iters=210):
    fa, fb = fn(a), fn(b)
    if fa == 0:
        return a
    if fb == 0:
        return b
    assert fa * fb < 0, f"bad bracket fa={fa}, fb={fb}"
    for _ in range(iters):
        m = (a + b) / 2
        fm = fn(m)
        if fm == 0:
            return m
        if fa * fm < 0:
            b, fb = m, fm
        else:
            a, fa = m, fm
    return (a + b) / 2


def cvx_curve(q_val, L_val, s_val):
    qt = q_val / (1 - q_val)
    aL = mp.asin(min(mp.mpf(1), qt * L_val))
    th = mp.asin(min(mp.mpf(1), max(mp.mpf(0), qt * (L_val - s_val))))
    x = -qt * L_val * s_val + qt * s_val**2 / 2
    y = ((aL + mp.sin(aL) * mp.cos(aL)) - (th + mp.sin(th) * mp.cos(th))) / (2 * qt)
    Tx, Ty = -mp.sin(th), mp.cos(th)
    Nx, Ny = Ty, -Tx
    kap = qt / mp.cos(th) if mp.cos(th) > 0 else mp.inf
    return x, y, Tx, Ty, Nx, Ny, kap, th


def eval_R_cvx(g_val, q_val, L_val):
    qt = q_val / (1 - q_val)
    f0 = mp.mpf("0.5") + qt * L_val**2 / 2
    if L_val == 0:
        return (g_val - 1)**2, "L0", ()

    def chi(s):
        x, y, Tx, Ty, Nx, Ny, _, _ = cvx_curve(q_val, L_val, s)
        return (x + g_val - 1) * Nx + y * Ny

    def hp(s):
        x, y, Tx, Ty, Nx, Ny, _, _ = cvx_curve(q_val, L_val, s)
        return -qt * (L_val - s) + (x + g_val - 1) * Tx + y * Ty

    if chi(L_val) < 0:
        eps = L_val * mp.mpf("1e-12")
        while chi(eps) <= 0:
            eps /= 10
        ud = bisect_root(chi, eps, L_val)
        x, y, Tx, Ty, Nx, Ny, _, _ = cvx_curve(q_val, L_val, ud)
        Rd = (x + g_val - 1) * Tx + y * Ty
        wd = qt * (L_val - ud)
        if Rd <= wd:
            D = Rd + (L_val - ud)
            return (q_val / 2) * D**2 / f0, "B", (ud, Rd, wd, D)
        u_max = ud
    else:
        u_max = L_val

    s_star = bisect_root(hp, mp.mpf(0), u_max)
    x, y, Tx, Ty, Nx, Ny, kap, _ = cvx_curve(q_val, L_val, s_star)
    E = qt * (L_val - s_star)**2 / 2 + ((x + g_val - 1)**2 + y**2) / 2
    chi_s = (x + g_val - 1) * Nx + y * Ny
    return E / f0, "A", (s_star, chi_s, kap, qt * (L_val - s_star))


def ncvx_G(aq, u):
    u = min(mp.mpf(1), max(mp.mpf(0), u))
    sa = mp.sqrt(aq)
    if u == 1:
        return (1 / sa - 1) * mp.pi / 2
    if u > mp.mpf("0.7"):
        som = mp.sqrt(1 - u**2)
        return (mp.pi / 2 - mp.asin(som)) / sa - (mp.pi / 2 - mp.atan(som / (sa * u)))
    return mp.asin(u) / sa - mp.atan(sa * u / mp.sqrt(1 - u**2))


def ncvx_curve(q_val, L_val, s_val):
    qt = q_val / (1 - q_val)
    aq = 2 * q_val / (1 + q_val)
    A = 1 + qt * L_val**2 / 2
    c = mp.sqrt(qt * (qt + mp.mpf("0.5")) / A)
    tau = L_val - s_val
    rad = 1 + qt * s_val * (2 * L_val - s_val) / 2
    R = 2 * mp.sqrt(rad)
    Rp = 2 * qt * tau / R
    omRp2 = mp.sqrt(max(mp.mpf(0), 4 * A * max(mp.mpf(0), 1 - (c * tau)**2)) / (R**2))
    al = ncvx_G(aq, c * L_val) - ncvx_G(aq, c * tau)
    x = 2 - R * mp.cos(al)
    y = R * mp.sin(al)
    Tx = -Rp * mp.cos(al) + omRp2 * mp.sin(al)
    Ty = Rp * mp.sin(al) + omRp2 * mp.cos(al)
    Nx, Ny = Ty, -Tx
    kap = (2 * qt + 1) / (R * omRp2) if omRp2 > 0 else mp.inf
    return x, y, Tx, Ty, Nx, Ny, kap, R, Rp, omRp2


def ncvx_s_cut(q_val, L_val):
    qt = q_val / (1 - q_val)
    aq = 2 * q_val / (1 + q_val)
    A = 1 + qt * L_val**2 / 2
    c = mp.sqrt(qt * (qt + mp.mpf("0.5")) / A)
    delta = mp.sqrt(aq) * mp.asin(min(mp.mpf(1), qt * L_val))
    cL = min(mp.mpf(1), c * L_val)
    return L_val - mp.sin(mp.asin(cL) - delta) / c


def eval_R_ncvx(g_val, q_val, L_val):
    qt = q_val / (1 - q_val)
    f0 = mp.mpf("0.5") + qt * L_val**2 / 2
    if L_val == 0:
        return (g_val - 1)**2, "L0", ()
    sc = ncvx_s_cut(q_val, L_val)

    def chi(s):
        x, y, Tx, Ty, Nx, Ny, *_ = ncvx_curve(q_val, L_val, s)
        return (x + g_val - 1) * Nx + y * Ny

    def hp(s):
        x, y, Tx, Ty, Nx, Ny, *_ = ncvx_curve(q_val, L_val, s)
        return -qt * (L_val - s) + (x + g_val - 1) * Tx + y * Ty

    if chi(sc) < 0:
        eps = sc * mp.mpf("1e-12")
        while chi(eps) <= 0:
            eps /= 10
        ud = bisect_root(chi, eps, sc)
        x, y, Tx, Ty, *_ = ncvx_curve(q_val, L_val, ud)
        Rd = (x + g_val - 1) * Tx + y * Ty
        wd = qt * (L_val - ud)
        if Rd <= wd:
            D = Rd + (L_val - ud)
            return (q_val / 2) * D**2 / f0, "B", (ud, Rd, wd, D)
        u_max = ud
    else:
        u_max = sc

    s_star = bisect_root(hp, mp.mpf(0), u_max)
    x, y, Tx, Ty, Nx, Ny, kap, *_ = ncvx_curve(q_val, L_val, s_star)
    E = qt * (L_val - s_star)**2 / 2 + ((x + g_val - 1)**2 + y**2) / 2
    chi_s = (x + g_val - 1) * Nx + y * Ny
    return E / f0, "A", (s_star, chi_s, kap, qt * (L_val - s_star))


# =============================================================================
# SUITE 1: PART 1 — CONVEX GLOBAL OPTIMAL CONSTANT STEPSIZE + SELF-CONTAINED EIKONAL
# =============================================================================
print("=" * 88)
print("SUITE 1: PART 1 — CONVEX OPTIMAL STEPSIZE, SADDLE WITNESS, EIKONAL, & ASYMPTOTICS")
print("=" * 88)

p_s, q0_s, t_s, u_s, qt_s, d_s = sp.symbols("p q0 t u qt d", positive=True)
check(sp.simplify((p_s + 4 * q0_s)**2 * (p_s + q0_s) - q0_s * (3 * p_s + 4 * q0_s)**2 - p_s**3) == 0,
      "Exact polynomial identity (p+4q0)^2(p+q0) - q0(3p+4q0)^2 === p^3")

# Verify gamma_CVX* - 2/(1+q) === cos(2*delta)*(tan(2*delta) - 2*delta) / (2*qt*(1+2*qt))
td_s = sp.tan(d_s)
two_qt_d = 2 * d_s * (1 + td_s) / (1 - td_s)
sin2d_s = 2 * td_s / (1 + td_s**2)
cos2d_s = (1 - td_s**2) / (1 + td_s**2)
check(sp.simplify(sin2d_s * (1 + two_qt_d) - two_qt_d - (sin2d_s - 2 * d_s * cos2d_s)) == 0,
      "Exact identity sin(2d)*(1+2qt) - 2qt === cos(2d)*(tan(2d) - 2d) for gamma_CVX* > 2/(1+q)")

# Verify X(u), D'(u) = (2*cos(u)*(cos(u) - t*cos(th))/qt) * W(u), W'(u), and chi_cvx(s_F) lower bound
su, cu = sp.sin(u_s), sp.cos(u_s)
sth, cth = t_s * su, sp.sqrt(1 - t_s**2 * su**2)
X_u = (1 - t_s**2) / (2 * qt_s) * (1 / (1 + t_s**2) - su**2)
check(sp.simplify(X_u - (cu**2 - t_s**2 * cth**2) / (2 * qt_s * (1 + t_s**2))) == 0,
      "Exact X(u) factorization (cos^2 u - t^2 cos^2 th)/(2*qt*(1+t^2))")

dth_du = t_s * cu / cth
dW2qt_du = (1 - dth_du) + 2 * (t_s**2 / (1 + t_s**2)) * (2 * cu**2 - 1) - 2 * (1 / (1 + t_s**2)) * (2 * cth**2 - 1) * dth_du
A_expr = (1 - t_s**2) + 4 * t_s**2 * cu**2
B_expr = -t_s * cu * (3 * (1 - t_s**2) + 4 * t_s**2 * cu**2)
check(sp.simplify(dW2qt_du - (A_expr * cth + B_expr) / ((1 + t_s**2) * cth)) == 0,
      "Exact formula 2*qt*W'(u) === (A*cos(th) + B)/((1+t^2)*cos(th))")

# Verify 1/2 * d/du(X^2 + Y^2) === (cos(u)*(cos(u) - t*cos(th))/qt) * W(u)
Y_sym = sp.Symbol("Y", positive=True)
dX_du = sp.diff(X_u, u_s)
dY_du = cu * (cu - t_s * cth) / qt_s
W_sym = Y_sym - ((1 - t_s**2) / (2 * qt_s * (1 + t_s**2))) * (su * cu + sth * cth)
check(sp.simplify(X_u * dX_du + Y_sym * dY_du - cu * (cu - t_s * cth) / qt_s * W_sym) == 0,
      "Exact factorization X*X' + Y*Y' === (cos(u)*(cos(u)-t*cos(th))/qt) * W(u)")

check(sp.simplify((1 - t_s**2) * (1 / (1 + t_s**2) - su**2) * cth
                  + ((1 - t_s**2) / (1 + t_s**2)) * (su * cu + sth * cth) * sth
                  - ((1 - t_s**2) / (1 + t_s**2)) * cu * (cu * cth + t_s * su**2)) == 0,
      "Exact chi_cvx(s_F) lower bound === ((1-t^2)/(1+t^2))*cos(u)*(cos(u)*cos(th) + t*sin^2(u))")

# Series expansions (Fix #5a clean order-by-order)
q_s, eps_s, P_s = sp.symbols("q eps P", positive=True)
d_q0 = q_s - q_s**2 + 3 * q_s**3 - sp.Rational(29, 3) * q_s**4
check(sp.series((1 - q_s) * d_q0 * (1 + sp.tan(d_q0)) - q_s * (1 - sp.tan(d_q0)), q_s, 0, 5).removeO() == 0,
      "Clean q->0+ delta(q) = q - q^2 + 3q^3 - (29/3)q^4 + O(q^5)")
tan_a_q0 = sp.series((1 - sp.tan(d_q0)) / (1 + sp.tan(d_q0)), q_s, 0, 4).removeO()
rho_q0 = sp.series(tan_a_q0**2, q_s, 0, 4).removeO()
gam_q0 = sp.series(1 + (1 - q_s) / (2 * q_s) * sp.sin(2 * d_q0), q_s, 0, 4).removeO()
check(sp.simplify(rho_q0 - (1 - 4 * q_s + 12 * q_s**2 - sp.Rational(124, 3) * q_s**3)) == 0,
      "Exact q->0+ rho_CVX*(q) = 1 - 4q + 12q^2 - (124/3)q^3 + O(q^4)")
check(sp.simplify(gam_q0 - (2 - 2 * q_s + sp.Rational(10, 3) * q_s**2 - 10 * q_s**3)) == 0,
      "Exact q->0+ gamma_CVX*(q) = 2 - 2q + (10/3)q^2 - 10q^3 + O(q^4)")

ta_q1 = (P_s / 4) * eps_s + sp.Rational(1, 3) * (P_s / 4)**3 * eps_s**4 - sp.Rational(1, 5) * (P_s / 4)**5 * eps_s**6
a_q1 = sp.series(sp.atan(ta_q1), eps_s, 0, 7).removeO()
check(sp.series((1 - eps_s) * sp.tan(a_q1) - eps_s * (P_s / 4 - a_q1), eps_s, 0, 7).removeO() == 0,
      "Clean q=1-eps->1- tan(alpha) = (pi/4)eps + (pi^3/192)eps^4 - (pi^5/5120)eps^6 + O(eps^7)")
ratio_q1 = sp.series(4 * ta_q1**2 / eps_s**2, eps_s, 0, 6).removeO()
check(sp.simplify(ratio_q1 - (P_s**2 / 4 + P_s**4 / 96 * eps_s**3 - P_s**6 / 2560 * eps_s**5)) == 0,
      "Exact q=1-eps->1- rho_CVX*(1-eps)/(eps/2)^2 = pi^2/4 + (pi^4/96)eps^3 - (pi^6/2560)eps^5 + O(eps^6)")

# High-precision sweep across q including L=0 and L=L_max
q_sweep = [mp.mpf(s) for s in ["1e-5", "1e-3", "0.01", "0.1", "0.25", "0.5", "0.75", "0.9", "0.99", "0.9999"]]
max_ub_exc = mp.mpf("-1e9")
min_chi_sF = mp.mpf("1e9")
order_ok = True
for qv in q_sweep:
    qt = qv / (1 - qv)
    al = bisect_root(lambda a: mp.pi / 4 - a - qt * mp.tan(a), mp.mpf("1e-18"), mp.pi / 4 - mp.mpf("1e-18"))
    t = mp.tan(al)
    gstar = 1 + mp.cos(2 * al) / (2 * qt)
    gcusp = 2 / (1 + qv)
    gcrit = (2 * qv - 1 + mp.sqrt(1 + 4 * qv - 4 * qv**2)) / (2 * qv)
    if not (1 < gcusp < gstar < gcrit < 2 - qv and gstar - 1 < t < 1 - qv):
        order_ok = False
    # Check L = 0 explicitly (Fix #4)
    if not (gstar - 1 > 0 and (gstar - 1)**2 < t**2):
        order_ok = False
    for k in range(1, 41):
        u = (mp.pi / 2) * k / 40
        L = mp.sin(u) / qt
        sF = (1 - t) * L
        x, y, Tx, Ty, Nx, Ny, _, _ = cvx_curve(qv, L, sF)
        chi_v = (x + gstar - 1) * Nx + y * Ny
        min_chi_sF = min(min_chi_sF, chi_v)
        f0 = mp.mpf("0.5") + qt * L**2 / 2
        E_arc = qt * (L - sF)**2 / 2 + ((x + gstar - 1)**2 + y**2) / 2
        max_ub_exc = max(max_ub_exc, E_arc / f0 - t**2)
        # Also verify E_exact^{CVX} <= E_arc(sF)
        if k in (1, 10, 20, 30, 40):
            R_ex, _, _ = eval_R_cvx(gstar, qv, L)
            if R_ex > E_arc / f0 + mp.mpf("1e-45"):
                order_ok = False

check(order_ok, "Ordering 1 < 2/(1+q) < gamma_CVX* < gamma_crit^CVX < 2-q, L=0 check, and R^CVX <= E_arc(s_F)/f0")
check(max_ub_exc <= mp.mpf("1e-55"), f"Global convex upper bound at s_F=(1-tan(al))*L: max excess = {mp.nstr(max_ub_exc, 6)}")
check(min_chi_sF > 0, f"Strict positivity chi_cvx(s_F) > 0 across all (q, L) incl. L=L_max: min = {mp.nstr(min_chi_sF, 6)}")

# Direct 2D Moreau witness verification of f_* (incl. Fix #9 g_c'' > 0 and ALL gamma in (1, 2) incl. gamma >= 2-q)
moreau_cvx_ok = True
for q_f in [0.1, 0.25, 0.5, 0.8]:
    qt_f = q_f / (1.0 - q_f)
    al_f = float(bisect_root(lambda a: mp.pi / 4 - a - mp.mpf(str(qt_f)) * mp.tan(a), mp.mpf("1e-12"), mp.pi / 4 - mp.mpf("1e-12")))
    Ls_f = np.cos(al_f) / qt_f
    gs_f = 1.0 + np.cos(2 * al_f) / (2 * qt_f)
    aL_f = np.pi / 2 - al_f
    ss = np.linspace(0.0, Ls_f, 400)
    ths = np.arcsin(np.clip(qt_f * (Ls_f - ss), 0.0, 1.0))
    xs = -qt_f * Ls_f * ss + 0.5 * qt_f * ss**2
    ys = ((aL_f + np.sin(aL_f) * np.cos(aL_f)) - (ths + np.sin(ths) * np.cos(ths))) / (2 * qt_f)
    pts = np.column_stack([xs, ys])
    p_end = pts[-1]
    n_c = np.array([p_end[1], -p_end[0]]) / np.linalg.norm(p_end)
    # Fix #9 check: g_c(s) < 0 on (0, L*) and g_c''(s) = kappa * <N, n_c> > 0 on [0, L*]
    g_c_vals = pts @ n_c
    Ns = np.column_stack([np.cos(ths), np.sin(ths)])
    if not (np.all(g_c_vals[1:-1] < 0) and np.all(Ns @ n_c > 0)):
        moreau_cvx_ok = False

    def eval_f_star(x_vec):
        p = x_vec - np.array([1.0, 0.0])
        best_d2 = np.inf
        best_v = None
        inside = True
        N = len(pts)
        for i in range(N):
            a = pts[i]
            b = pts[(i + 1) % N]
            ab = b - a
            cross = ab[0] * (p[1] - a[1]) - ab[1] * (p[0] - a[0])
            if cross > 1e-12:
                inside = False
            lam_t = np.clip(np.dot(p - a, ab) / (np.dot(ab, ab) + 1e-30), 0.0, 1.0)
            proj = a + lam_t * ab
            d2 = np.sum((p - proj)**2)
            if d2 < best_d2:
                best_d2 = d2
                best_v = proj
        if inside:
            best_v = p
        val = 0.5 * qt_f * Ls_f**2 + best_v[0] + 0.5 * np.sum((x_vec - best_v)**2)
        return val, x_vec - best_v

    f0_v, _ = eval_f_star(np.array([1.0, 0.0]))
    for gam in [1.01, 1.2, gs_f, 2.0 - q_f, 1.95, 1.999]:
        if not (1.0 < gam < 2.0):
            continue
        f1_v, _ = eval_f_star(np.array([1.0 - gam, 0.0]))
        lb = np.tan(al_f)**2 + (np.cos(al_f)**2 / (1.0 + np.cos(al_f)**2 / qt_f)) * (gam - gs_f)**2
        if f1_v / f0_v < lb - 1e-5:
            moreau_cvx_ok = False
check(moreau_cvx_ok, "Direct 2D Moreau f_* checks (Fix #9 g_c'' > 0, global quad LB incl. gamma >= 2-q)")


# =============================================================================
# SUITE 2: PART 2 — NONCONVEX SPEED LIMIT, CUSP 8/3, & WELL-CONDITIONED pi^2/4
# =============================================================================
print("\n" + "=" * 88)
print("SUITE 2: PART 2 — NONCONVEX SPEED LIMIT, CUSP 8/3 (FIX #2), & pi^2/4 LIMIT")
print("=" * 88)

# 2.1 Zero-float rational brackets on u*, c_NCVX (Fix #7), and G_reg1(0)
pi_lo = Fraction(31415, 10000)
pi_hi = Fraction(22, 7)
u_lo, u_hi = Fraction(14, 5), Fraction(29, 10)
x_lo, x_hi = Fraction(1, 1) / u_lo, Fraction(1, 1) / u_hi
phi_ulo_hi = u_lo / 2 - Fraction(3, 2) / u_lo + 2 * (x_lo - x_lo**3 / 3 + x_lo**5 / 5) - pi_lo / 2
phi_uhi_lo = u_hi / 2 - Fraction(3, 2) / u_hi + 2 * (x_hi - x_hi**3 / 3) - pi_hi / 2
check(phi_ulo_hi < 0 and phi_uhi_lo > 0,
      f"Zero-float bracket 14/5 < u* < 29/10: phi(14/5) < {float(phi_ulo_hi):.5f} < 0 < {float(phi_uhi_lo):.5f} < phi(29/10)")

a_lo, a_hi = u_lo**2, u_hi**2
c_lo = (a_lo - 2 - Fraction(3, 1) / a_lo) / 2
c_hi = (a_hi - 2 - Fraction(3, 1) / a_hi) / 2
check(c_lo == Fraction(26741, 9800) and c_hi == Fraction(509081, 168200)
      and Fraction(8, 3) < c_lo < c_hi < Fraction(303, 100) < Fraction(7, 2) < 4,
      f"Zero-float Fix #7 bracket: 8/3 < {c_lo} < c_NCVX < {c_hi} < 3.03 < 3.5 < 4")

g0_lo = Fraction(5, 2) - pi_hi + 2 * (Fraction(2, 5) - Fraction(8, 375))
check(a_lo - 1 > Fraction(5, 2)**2 and g0_lo == Fraction(601, 5250) and g0_lo > Fraction(1, 10),
      f"Zero-float G_reg1(0) > {g0_lo} = {float(g0_lo):.6f} > 1/10")

# 2.2 Symbolic identities for G_reg1'(w1) > 0, M'(w1) > 0, L5 small-lambda bound, and Fix #2 series
a_s, tw_s, z_s, g_s = sp.symbols("a tw z g", positive=True)
check(sp.expand((a_s * (1 + tw_s) - 2)**2 - 4 * tw_s * (a_s * (1 + tw_s) - 1)
                - ((a_s - 2)**2 + (2 * a_s * (a_s - 4) + 4) * tw_s + a_s * (a_s - 4) * tw_s**2)) == 0,
      "Exact positive-coeff quadratic for G_reg1'(w1) > 0 (a > 4)")
check(sp.expand((3 * tw_s + 1)**2 * (a_s * (tw_s + 1) - 1) - tw_s * (a_s * tw_s + a_s - 2)**2
                - (a_s * (9 - a_s) * tw_s**3 + (9 - a_s) * (2 * a_s - 1) * tw_s**2 + (10 - a_s) * (a_s - 1) * tw_s + (a_s - 1))) == 0,
      "Exact positive-coeff cubic for M'(w1) > 0 (1 < a < 9)")

# Fix #2 exact series at gamma = 2, z = 1/w1 -> 0+
u2_z = sp.sqrt(9 / z_s**2 + 8)
atan_diff_z = sp.series(sp.atan(z_s) - sp.atan(1 / u2_z), z_s, 0, 5).removeO()
Delta2_z = sp.series((u2_z - 1 / z_s) - (sp.atan(z_s) - sp.atan(1 / u2_z)), z_s, 0, 5).removeO()
H1_2_z = sp.series(8 * (1 + 1 / z_s**2) - 2 * Delta2_z**2, z_s, 0, 4).removeO()
check(sp.simplify(atan_diff_z - (sp.Rational(2, 3) * z_s - sp.Rational(14, 81) * z_s**3)) == 0,
      "Fix #2 exact: atan(u) - atan(w1) = 2/(3*w1) - 14/(81*w1^3) + O(w1^-5)")
check(sp.simplify(Delta2_z - (2 / z_s + sp.Rational(2, 3) * z_s - sp.Rational(10, 81) * z_s**3)) == 0,
      "Fix #2 exact: Delta(2, w1) = 2*w1 + 2/(3*w1) - 10/(81*w1^3) + O(w1^-5)")
check(sp.simplify(H1_2_z - (sp.Rational(8, 3) + sp.Rational(8, 81) * z_s**2)) == 0,
      "Fix #2 exact: H1(2, w1) = 8/3 + 8/(81*w1^2) + O(w1^-4)")

# L5 simplification & cusp bound
lam_s = sp.Symbol("lam", positive=True)
qt_sy = q_s / (1 - q_s)
L_sy = lam_s / qt_sy
f0_sy = sp.Rational(1, 2) + sp.Rational(1, 2) * qt_sy * L_sy**2
D_ncvx = (1 + q_s) * g_s + 1 - q_s
P_ncvx = (1 + q_s) * g_s**2 - (1 + q_s) * g_s - 2 * (1 - q_s)
diff_L5 = sp.simplify((1 - (g_s - 1)**2) * f0_sy + g_s * q_s * L_sy**2 / (2 * (1 - q_s) * D_ncvx) * P_ncvx)
diff_L5_clean = g_s * (2 - g_s) / 2 + g_s**2 * q_s / D_ncvx * qt_sy * L_sy**2
check(sp.simplify(diff_L5 - diff_L5_clean) == 0, "Exact L5 identity f0 - Q_L5 === g(2-g)/2 + (g^2*q/D_ncvx)*qt*L^2")
cusp_L5 = sp.simplify((diff_L5_clean / (q_s * f0_sy)).subs(g_s, 2 / (1 + q_s)))
cusp_L5_ex = (4 / (1 + q_s)**2 + 8 / ((1 + q_s)**2 * (3 - q_s)) * qt_sy * L_sy**2) / (1 + qt_sy * L_sy**2)
check(sp.simplify(cusp_L5 - cusp_L5_ex) == 0, "Exact all-q L5 cusp bound >= 8/((1+q)^2*(3-q))")

# 2.3 High-precision nonconvex speed limit, single-witness saddle (incl. gamma >= 2-q), Fix #8 & cusp 8/3
u_star = bisect_root(lambda u: u / 2 - mp.mpf(3) / (2 * u) - 2 * mp.atan(u) + mp.pi / 2, mp.mpf("2.8"), mp.mpf("2.9"))
g_star_0 = u_star - 1
lam_star_0 = u_star / mp.sqrt(1 + u_star**2)
c_ncvx_0 = (u_star**2 - 3) * (u_star**2 + 1) / (2 * u_star**2)

ncvx_saddle_ok = True
for q_str in ["1e-3", "1e-4", "1e-5"]:
    qv = mp.mpf(q_str)
    qt = qv / (1 - qv)
    L_st = lam_star_0 / qt
    f0 = mp.mpf("0.5") + lam_star_0**2 / (2 * qt)
    sc = ncvx_s_cut(qv, L_st)
    R_val, reg, info = eval_R_ncvx(g_star_0, qv, L_st)
    if reg != "A":
        ncvx_saddle_ok = False
    u0 = info[0]
    x0, y0, Tx0, Ty0, Nx0, Ny0, *_ = ncvx_curve(qv, L_st, u0)
    c_sig_1 = Nx0 + mp.mpf("0.5") * (x0 * Nx0 + y0 * Ny0)
    Q_gstar = R_val * f0
    if not (c_sig_1 > mp.mpf("0.7") and mp.mpf("0.5") - Tx0**2 > mp.mpf("0.38")):
        ncvx_saddle_ok = False
    for gf in ["1.01", "1.5", "1.843983776", "1.99", "1.9999"]:
        gv = mp.mpf(gf)
        Q_lb = Q_gstar + (gv - g_star_0) * (x0 + g_star_0 - 1) + (mp.mpf("0.5") - Tx0**2) * (gv - g_star_0)**2
        if (1 - Q_lb / f0) / qv > c_ncvx_0 + 10 * qv:
            ncvx_saddle_ok = False
    # Check achievability over lam in [0.2, 1] at g*
    min_ach = mp.mpf("1e9")
    for k in range(0, 21):
        lv = mp.mpf("0.2") + mp.mpf("0.8") * k / 20
        R_l, _, _ = eval_R_ncvx(g_star_0, qv, lv / qt)
        min_ach = min(min_ach, (1 - R_l) / qv)
    if min_ach < c_ncvx_0 - 10 * qv:
        ncvx_saddle_ok = False
    # Check Fix #2 cusp convergence at w1 = 2 and w1 = 5 for gamma_c(q) = 2/(1+q)
    g_c = 2 / (1 + qv)
    for w1_f in [2, 5]:
        w1 = mp.mpf(w1_f)
        lv = 1 / mp.sqrt(1 + w1**2)
        R_c, reg_c, _ = eval_R_ncvx(g_c, qv, lv / qt)
        u_w = mp.sqrt(9 * w1**2 + 8)
        Del_w = (u_w - mp.atan(u_w)) - (w1 - mp.atan(w1))
        H1_2_w = 8 * (1 + w1**2) - 2 * Del_w**2
        if reg_c != "A" or abs((1 - R_c) / qv - H1_2_w) > 500 * qv:
            ncvx_saddle_ok = False

check(ncvx_saddle_ok, "Nonconvex single-witness saddle (incl. gamma >= 2-q), achievability, & Fix #2 cusp gamma_c(q)->2")

# 2.4 Well-conditioned pi^2/4 derivative & uniform s_test verification
th_wc = sp.Symbol("th_wc", positive=True)
check(sp.simplify(sp.diff(sp.cos(th_wc)**4 + (th_wc + sp.sin(th_wc) * sp.cos(th_wc))**2, th_wc) - 4 * th_wc * sp.cos(th_wc)**2) == 0,
      "Exact well-conditioned derivative d/dth[cos^4(th) + (th + sin(th)cos(th))^2] === 4*th*cos^2(th) >= 0")

wc_ok = True
for eps_str in ["1e-2", "1e-3", "1e-4"]:
    ev = mp.mpf(eps_str)
    qv = 1 - ev
    qt = qv / ev
    gv = 2 / (2 - ev)
    for li in range(1, 21):
        lv = mp.mpf(li) / 20
        L = lv / qt
        sc = ncvx_s_cut(qv, L)
        s_test = sc if lv <= mp.mpf("0.5") else (1 - ev**mp.mpf("0.75")) * L
        if s_test > sc + mp.mpf("1e-50"):
            wc_ok = False
        x, y, Tx, Ty, Nx, Ny, *_ = ncvx_curve(qv, L, s_test)
        chi_v = (x + gv - 1) * Nx + y * Ny
        f0 = mp.mpf("0.5") + lv**2 / (2 * qt)
        E_t = qt * (L - s_test)**2 / 2 + ((x + gv - 1)**2 + y**2) / 2
        if not (chi_v > 0 and (E_t / f0) / (ev / 2)**2 < mp.pi**2 / 4 + 2 * ev**mp.mpf("0.25")):
            wc_ok = False
check(wc_ok, "Well-conditioned pi^2/4 uniform s_test upper bound across eps in [1e-4, 1e-2], all lam in (0, 1]")


# =============================================================================
# SUITE 3: PART 3 — EXACT REGIME-SPLIT, C^1 BOUNDARY DERIVATIVES, & BRANCH-B MONOTONICITY
# =============================================================================
print("\n" + "=" * 88)
print("SUITE 3: PART 3 — FIX #1, #3, #5(b), #6, BOUNDARY DERIVATIVES, & BRANCH-B MONOTONICITY")
print("=" * 88)

# 3.1 Fix #1 exact trig identity for 2/(1+q) - gamma_split^{CVX}(q) > 0
psi_s = sp.Symbol("psi", positive=True)
check(sp.simplify(
    sp.cos(psi_s) * (sp.sin(psi_s) / psi_s - (sp.sin(psi_s) - psi_s * sp.cos(psi_s)) / (psi_s - sp.sin(psi_s) * sp.cos(psi_s)))
    - sp.cos(psi_s)**2 * (psi_s**2 - sp.sin(psi_s)**2) / (psi_s * (psi_s - sp.sin(psi_s) * sp.cos(psi_s)))
) == 0, "Fix #1 exact identity: 2/(1+q) - gamma_split^CVX === cos^2(psi)*(psi^2-sin^2(psi))/(psi*(psi-sin(psi)cos(psi))) > 0")

# 3.2 Fix #6: d/dq[w_req^2] < 0 on [0, 44/100], (5-sqrt(17))/2 < 44/100, and zero-float Cases 1-3 for gamma_split^NCVX < 2-q
w_req2_sym = (1 - q_s) * (2 - 5 * q_s + q_s**2) / (2 + q_s)
check(sp.simplify(sp.diff(w_req2_sym, q_s) - (-16 + 24 * q_s - 2 * q_s**3) / (2 + q_s)**2) == 0,
      "Fix #6 exact derivative: d/dq[w_req^2] === (-16 + 24*q - 2*q^3)/(2+q)^2 < 0 on [0, 44/100]")
check(Fraction(412, 100)**2 < 17 and 24 * Fraction(44, 100) < 16,
      "Fix #6 zero-float: 4.12^2 = 16.9744 < 17 => (5-sqrt(17))/2 < 44/100, and 24*(44/100) = 10.56 < 16")

pts = [Fraction(25, 100), Fraction(26, 100), Fraction(28, 100), Fraction(31, 100), Fraction(36, 100), Fraction(44, 100)]
pi_u = Fraction(31416, 10000)
zf_case2_ok = True
for i in range(len(pts) - 1):
    qL, qR = pts[i], pts[i + 1]
    x2_hi = (pi_u / 2)**2 * (2 * qR) / (1 + qR)
    cos_lb = 1 - x2_hi / 2 + x2_hi**2 / 24 - x2_hi**3 / 720
    w_req2_L = (1 - qL) * (2 - 5 * qL + qL**2) / (2 + qL)
    if not (cos_lb > 0 and cos_lb**2 > w_req2_L):
        zf_case2_ok = False
check(zf_case2_ok, "Zero-float 5-subinterval proof w_cut(q)^2 > w_req(q)^2 on [1/4, 44/100]")

x85, x43 = Fraction(85, 100), Fraction(4, 3)
tan85_hi = (x85 - x85**3 / 6 + x85**5 / 120) / (1 - x85**2 / 2 + x85**4 / 24 - x85**6 / 720)
tan43_lo = (x43 - x43**3 / 6 + x43**5 / 120 - x43**7 / 5040) / (1 - x43**2 / 2 + x43**4 / 24 - x43**6 / 720 + x43**8 / 40320)
check(Fraction(32, 45) < x85**2 and Fraction(8, 3) * (tan85_hi / x85) < Fraction(358, 100) < Fraction(413, 100) < tan43_lo
      and Fraction(8) - Fraction(14, 4) - Fraction(45, 16) > 0,
      "Zero-float Case 3 proof for gamma_split^NCVX(q) < 2 - q on (0, 1/4]")

# 3.3 Exact symbolic identities for Part 3 (Fix #5b cleaned!)
w_s = sp.Symbol("w", positive=True)
R2_v = 4 + 2 * (lam_s**2 - w_s**2) / qt_sy
R2_m_4w2 = sp.simplify(R2_v - 4 * w_s**2)
check(sp.simplify(R2_m_4w2 - 2 / q_s * (2 * q_s + (1 - q_s) * lam_s**2 - (1 + q_s) * w_s**2)) == 0,
      "Fix #5b exact identity: R^2 - 4w^2 === (2/q)*(2q + (1-q)lam^2 - (1+q)w^2)")

A_v = 1 + qt_sy * L_sy**2 / 2
s_v = (lam_s - w_s) / qt_sy
t1 = 4 * w_s * (lam_s - w_s) / R2_v
t2b = -(1 + qt_sy * L_sy * s_v / 2) * (R2_m_4w2 / R2_v) / A_v
rhs_38 = lam_s * w_s * (1 + q_s) / (2 * q_s + (1 - q_s) * lam_s**2)
check(sp.simplify(1 + t1 + t2b - rhs_38) == 0,
      "Exact Eq. (3.8): 1 + t1 + t2b === lam*w*(1+q)/(2q + (1-q)lam^2)")

T_lin = lam_s * w_s * (1 - lam_s**2) * (1 - q_s) / (2 * q_s + (1 - q_s) * lam_s**2)
check(sp.simplify(2 * f0_sy * rhs_38 - (w_s / q_s) * lam_s + T_lin) == 0,
      "Exact Branch-B rational part: 2*f0*(1+t1+t2b) - (w/q)*lam === -T_lin")

T_rad_sq = sp.simplify((2 * f0_sy)**2 * (1 - lam_s**2) * R2_m_4w2 / (4 * A_v**2))
pos_sum = (1 - lam_s**2) / (q_s * (2 * q_s + (1 - q_s) * lam_s**2)) * (
    q_s * (1 - lam_s**2) * (2 * q_s + 3 * (1 - q_s) * lam_s**2)
    + (lam_s**2 - w_s**2) * (q_s * (1 + q_s) + lam_s**2 * (1 - q_s) * (2 + q_s))
)
check(sp.simplify(T_rad_sq - T_lin**2 - pos_sum) == 0,
      "Exact Nonconvex Branch-B positive-sum identity T_rad^2 - T_lin^2 > 0")

# Exact <N, dz/dL>|_{L=Lmax} === -qt/kappa for Nonconvex
R2_m = 2 * (2 * qt_sy + 1 - w_s**2) / qt_sy
R_m = sp.sqrt(R2_m)
Rp_m = 2 * w_s / R_m
omRp2_m = sp.sqrt(1 - Rp_m**2)
A_m = 1 + 1 / (2 * qt_sy)
s_m = (1 - w_s) / qt_sy
L_m = 1 / qt_sy
N_dot_dzdL = sp.simplify(-omRp2_m * (2 * (1 - w_s) / R_m) - Rp_m * (1 + sp.Rational(1, 2) * qt_sy * L_m * s_m) * omRp2_m / A_m)
kap_m = (2 * qt_sy + 1) / (R_m * omRp2_m)
check(sp.simplify(N_dot_dzdL + qt_sy / kap_m) == 0,
      "Exact boundary identity <N, dz/dL>|_{L=L_max} === -qt/kappa (Nonconvex)")

# 3.4 60-digit finite-difference verification of dR/dL(L_max^-) across Branch B, Split, Branch A
# AND C^1 matching across interior Branch-A/B transitions (Fix #3b)!
fd_ok = True
h_fd = mp.mpf("1e-18")
for q_str in ["0.005", "0.1", "0.5", "0.9", "0.99"]:
    qv = mp.mpf(q_str)
    qt = qv / (1 - qv)
    aq = 2 * qv / (1 + qv)
    Lmax = 1 / qt

    # Convex split
    psi_d = bisect_root(lambda p: mp.sin(2 * p) / (2 * p) - (1 - qv) / (1 + qv), mp.mpf("1e-15"), mp.pi / 2 - mp.mpf("1e-15"))
    g_sp_cvx = 1 + mp.sin(psi_d)**2 / (2 * qt) - mp.cos(psi_d)**2
    g_cusp = 2 / (1 + qv)
    g_crit_cvx = (2 * qv - 1 + mp.sqrt(1 + 4 * qv - 4 * qv**2)) / (2 * qv)
    if not (1 < g_sp_cvx < g_cusp < g_crit_cvx < 2 - qv):
        fd_ok = False

    # Nonconvex split
    th_cut = mp.pi / 2 * mp.sqrt(aq)
    th_d = bisect_root(lambda th: th / mp.sqrt(aq) - mp.atan(2 * mp.tan(th) / mp.sqrt(aq)),
                       mp.mpf("1e-15"), th_cut - mp.mpf("1e-15"))
    g_sp_ncvx = mp.sqrt(4 + 2 / qt - (3 + 2 / qt) * mp.cos(th_d)**2) - 1
    g_crit_ncvx = (1 + mp.sqrt((9 - 7 * qv) / (1 + qv))) / 2
    if not (1 < g_sp_ncvx < g_crit_ncvx < 2 - qv):
        fd_ok = False

    for cls, eval_R, g_sp, g_cr in [("CVX", eval_R_cvx, g_sp_cvx, g_crit_cvx),
                                    ("NCVX", eval_R_ncvx, g_sp_ncvx, g_crit_ncvx)]:
        for tag, gv in [("B", 1 + mp.mpf("0.6") * (g_sp - 1)), ("S", g_sp), ("A", (g_sp + g_cr) / 2)]:
            R0, reg0, info0 = eval_R(gv, qv, Lmax)
            R1, _, _ = eval_R(gv, qv, Lmax - h_fd)
            fd = (R0 - R1) / h_fd
            if tag == "B":
                ud, Rd, wd, D = info0
                pred = 2 * qv**3 * D * (wd - Rd)
                if not (reg0 == "B" and pred > 0 and abs(fd - pred) < mp.mpf("1e-6") * pred):
                    fd_ok = False
            elif tag == "A":
                s_s, chi_s, kap_s, _ = info0
                pred = -2 * qv * chi_s * (qt / kap_s + qv * chi_s)
                if not (reg0 == "A" and pred < 0 and abs(fd - pred) < mp.mpf("1e-6") * abs(pred)):
                    fd_ok = False
            else:
                if abs(fd) > mp.mpf("1e-6"):
                    fd_ok = False

check(fd_ok, "60-digit dR/dL(L_max^-) across B/Split/A for BOTH CVX & NCVX (5 q x 6 regimes = 30 checks)")

# 3.5 Verify interior Branch-A/B transition C^1 smoothness (Fix #3b) at q = 0.5, gamma = 1 + 0.5*(g_split - 1)
c1_trans_ok = True
qv = mp.mpf("0.5")
qt = qv / (1 - qv)
Lmax = 1 / qt
for cls, eval_R, g_sp in [
    ("CVX", eval_R_cvx, 1 + mp.sin(bisect_root(lambda p: mp.sin(2 * p) / (2 * p) - (1 - qv) / (1 + qv), mp.mpf("1e-12"), mp.pi / 2 - mp.mpf("1e-12")))**2 / (2 * qt) - mp.cos(bisect_root(lambda p: mp.sin(2 * p) / (2 * p) - (1 - qv) / (1 + qv), mp.mpf("1e-12"), mp.pi / 2 - mp.mpf("1e-12")))**2),
    ("NCVX", eval_R_ncvx, mp.sqrt(4 + 2 / qt - (3 + 2 / qt) * mp.cos(bisect_root(lambda th: th / mp.sqrt(2 * qv / (1 + qv)) - mp.atan(2 * mp.tan(th) / mp.sqrt(2 * qv / (1 + qv))), mp.mpf("1e-12"), mp.pi / 2 * mp.sqrt(2 * qv / (1 + qv)) - mp.mpf("1e-12")))**2) - 1),
]:
    gv = 1 + mp.mpf("0.5") * (g_sp - 1)
    # Find interior transition L_tr where Branch A meets Branch B
    lo, hi = mp.mpf("0.01") * Lmax, Lmax
    assert eval_R(gv, qv, lo)[1] == "A" and eval_R(gv, qv, hi)[1] == "B"
    for _ in range(160):
        mid = (lo + hi) / 2
        if eval_R(gv, qv, mid)[1] == "A":
            lo = mid
        else:
            hi = mid
    L_tr = (lo + hi) / 2
    h_t = mp.mpf("1e-16")
    R_mid = eval_R(gv, qv, L_tr)[0]
    dL_left = (R_mid - eval_R(gv, qv, L_tr - h_t)[0]) / h_t
    dL_right = (eval_R(gv, qv, L_tr + h_t)[0] - R_mid) / h_t
    if not (dL_left > 0 and dL_right > 0 and abs(dL_left - dL_right) < mp.mpf("1e-12") * dL_left):
        c1_trans_ok = False
check(c1_trans_ok, "Fix #3b interior Branch-A/B transition C^1 derivative match (left == right to < 1e-12) for CVX & NCVX")

elapsed = time.time() - t0
print("\n" + "=" * 88)
if failures:
    print(f"RESULT: FAILED ({len(failures)} failures) in {elapsed:.2f}s")
    for f in failures:
        print("  -", f)
    sys.exit(1)
else:
    print(f"RESULT: ALL SUITES PASSED (0 failures) in {elapsed:.2f}s")
print("=" * 88)

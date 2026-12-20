#!/usr/bin/env python3
"""
Comprehensive Remote Adversarial Verification Suite for Lemma L8 (Round 3/3).

Tests EVERY symbolic identity, zero-float rational bracket, asymptotic series,
direct 2D Moreau witness (including gamma >= 2 - q and L = 0), self-contained
convex Eikonal/involute upper bound (with Fix 1 angle range), nonconvex speed
limit & cusp 8/3 & well-conditioned pi^2/4 limit (with Fix 2 exact O(eps^{1/2})
remainder and Fix 4b singularity-free substitution), and Part 3 exact strict
ordering 1 < gamma_split < 2/(1+q) < gamma_crit < 2 - q (via F1'' > 0 and
F2'' < 0), C^1 branch-matching (including Fix 3 u_d = s_cut loci), exact
boundary derivatives at L_max^-, and Branch-B monotonicity.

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
# SHARED 60-DIGIT CURVE & TWO-BRANCH EVALUATORS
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
    if L_val == 0:
        return mp.mpf(0), mp.mpf(0), mp.mpf(0), mp.mpf(1), mp.mpf(1), mp.mpf(0), qt, mp.mpf(0)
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


def ncvx_G0(aq, u):
    """Explicit G_0(u) := arcsin(u)/sqrt(aq) - atan2(sqrt(aq)*u, sqrt(1 - u^2)) (Fix 4a)."""
    u = min(mp.mpf(1), max(mp.mpf(0), u))
    sa = mp.sqrt(aq)
    if u == 1:
        return (1 / sa - 1) * mp.pi / 2
    som = mp.sqrt(max(mp.mpf(0), 1 - u**2))
    if u > mp.mpf("0.7"):
        return (mp.pi / 2 - mp.asin(som)) / sa - (mp.pi / 2 - mp.atan(som / (sa * u)))
    return mp.asin(u) / sa - mp.atan(sa * u / som)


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
    al = ncvx_G0(aq, c * L_val) - ncvx_G0(aq, c * tau)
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
# SUITE 1: PART 1 — CONVEX GLOBAL OPTIMAL STEPSIZE, FIX 1 ANGLE RANGE, EIKONAL, ASYMPTOTICS
# =============================================================================
print("=" * 88)
print("SUITE 1: PART 1 — CONVEX OPTIMAL STEPSIZE, SADDLE WITNESS, FIX 1, & ASYMPTOTICS")
print("=" * 88)

p_s, q0_s, t_s, u_s, qt_s, d_s = sp.symbols("p q0 t u qt d", positive=True)
check(sp.simplify((p_s + 4 * q0_s)**2 * (p_s + q0_s) - q0_s * (3 * p_s + 4 * q0_s)**2 - p_s**3) == 0,
      "Exact identity (p+4q0)^2(p+q0) - q0(3p+4q0)^2 === p^3")

# gamma_CVX* - 2/(1+q) === cos(2*delta)*(tan(2*delta) - 2*delta) / (2*qt*(1+2*qt))
td_s = sp.tan(d_s)
two_qt_d = 2 * d_s * (1 + td_s) / (1 - td_s)
sin2d_s = 2 * td_s / (1 + td_s**2)
cos2d_s = (1 - td_s**2) / (1 + td_s**2)
check(sp.simplify(sin2d_s * (1 + two_qt_d) - two_qt_d - (sin2d_s - 2 * d_s * cos2d_s)) == 0,
      "Exact identity sin(2d)*(1+2qt) - 2qt === cos(2d)*(tan(2d) - 2d)")

# X(u), D'(u), W'(u), chi_cvx(s_F) lower bound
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
      "Exact 2*qt*W'(u) === (A*cos(th) + B)/((1+t^2)*cos(th))")

Y_sym = sp.Symbol("Y", positive=True)
dX_du = sp.diff(X_u, u_s)
dY_du = cu * (cu - t_s * cth) / qt_s
W_sym = Y_sym - ((1 - t_s**2) / (2 * qt_s * (1 + t_s**2))) * (su * cu + sth * cth)
check(sp.simplify(X_u * dX_du + Y_sym * dY_du - cu * (cu - t_s * cth) / qt_s * W_sym) == 0,
      "Exact D'(u) = X*X' + Y*Y' === (cos(u)*(cos(u)-t*cos(th))/qt) * W(u)")

check(sp.simplify((1 - t_s**2) * (1 / (1 + t_s**2) - su**2) * cth
                  + ((1 - t_s**2) / (1 + t_s**2)) * (su * cu + sth * cth) * sth
                  - ((1 - t_s**2) / (1 + t_s**2)) * cu * (cu * cth + t_s * su**2)) == 0,
      "Exact chi_cvx(s_F) lower bound === ((1-t^2)/(1+t^2))*cos(u)*(cos(u)*cos(th) + t*sin^2(u))")

# Series expansions
q_s, eps_s, P_s = sp.symbols("q eps P", positive=True)
d_q0 = q_s - q_s**2 + 3 * q_s**3 - sp.Rational(29, 3) * q_s**4
check(sp.series((1 - q_s) * d_q0 * (1 + sp.tan(d_q0)) - q_s * (1 - sp.tan(d_q0)), q_s, 0, 5).removeO() == 0,
      "Exact q->0+ delta(q) = q - q^2 + 3q^3 - (29/3)q^4 + O(q^5)")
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
      "Exact q=1-eps->1- tan(alpha) = (pi/4)eps + (pi^3/192)eps^4 - (pi^5/5120)eps^6 + O(eps^7)")
ratio_q1 = sp.series(4 * ta_q1**2 / eps_s**2, eps_s, 0, 6).removeO()
check(sp.simplify(ratio_q1 - (P_s**2 / 4 + P_s**4 / 96 * eps_s**3 - P_s**6 / 2560 * eps_s**5)) == 0,
      "Exact q=1-eps->1- rho_CVX*(1-eps)/(eps/2)^2 = pi^2/4 + (pi^4/96)eps^3 - (pi^6/2560)eps^5 + O(eps^6)")

# High-precision sweep across q including Fix 1 angle range verification!
q_sweep = [mp.mpf(s) for s in ["1e-6", "1e-4", "1e-2", "0.1", "0.25", "0.5", "0.75", "0.9", "0.99", "0.99999"]]
max_ub_exc = mp.mpf("-1e9")
min_chi_sF = mp.mpf("1e9")
order_ok = True
fix1_angle_ok = True
for qv in q_sweep:
    qt = qv / (1 - qv)
    al = bisect_root(lambda a: mp.pi / 4 - a - qt * mp.tan(a), mp.mpf("1e-20"), mp.pi / 4 - mp.mpf("1e-20"))
    t = mp.tan(al)
    asin_t = mp.asin(t)
    gstar = 1 + mp.cos(2 * al) / (2 * qt)
    gcusp = 2 / (1 + qv)
    gcrit = (2 * qv - 1 + mp.sqrt(1 + 4 * qv - 4 * qv**2)) / (2 * qv)
    if not (1 < gcusp < gstar < gcrit < 2 - qv and 0 < gstar - 1 < t < 1 - qv):
        order_ok = False
    for k in range(1, 41):
        u = (mp.pi / 2) * k / 40
        L = mp.sin(u) / qt
        sF = (1 - t) * L
        x, y, Tx, Ty, Nx, Ny, _, th = cvx_curve(qv, L, sF)
        # Fix 1 exact check: 0 < th <= arcsin(t) < pi/2 AND 0 < th < u!
        if not (mp.mpf(0) < th <= asin_t + mp.mpf("1e-55") and th < u and th < mp.pi / 2):
            fix1_angle_ok = False
        chi_v = (x + gstar - 1) * Nx + y * Ny
        min_chi_sF = min(min_chi_sF, chi_v)
        f0 = mp.mpf("0.5") + qt * L**2 / 2
        E_arc = qt * (L - sF)**2 / 2 + ((x + gstar - 1)**2 + y**2) / 2
        max_ub_exc = max(max_ub_exc, E_arc / f0 - t**2)
        if k in (1, 15, 30, 40):
            R_ex, _, _ = eval_R_cvx(gstar, qv, L)
            if R_ex > E_arc / f0 + mp.mpf("1e-45"):
                order_ok = False

check(order_ok, "Ordering 1 < 2/(1+q) < gamma_CVX* < gamma_crit^CVX < 2-q, L=0, and R^CVX <= E_arc(s_F)/f0")
check(fix1_angle_ok, "Fix 1 angle range: 0 < theta(s_F) <= arcsin(tan(alpha)) < pi/2 AND theta(s_F) < u everywhere")
check(max_ub_exc <= mp.mpf("1e-55"), f"Global convex UB at s_F=(1-tan(al))*L: max excess = {mp.nstr(max_ub_exc, 6)}")
check(min_chi_sF > 0, f"Strict positivity chi_cvx(s_F) > 0 across all (q, L) incl. L=L_max: min = {mp.nstr(min_chi_sF, 6)}")

# Direct 2D convex Moreau witness f_* check (global convexity, 1-smoothness, q-PL, and ALL gamma in (0, 2))
moreau_cvx_ok = True
for q_f in [0.05, 0.25, 0.5, 0.85]:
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
    Ns = np.column_stack([np.cos(ths), np.sin(ths)])
    if not (np.all((pts @ n_c)[1:-1] < 0) and np.all(Ns @ n_c > 0)):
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

    f0_v, g0_v = eval_f_star(np.array([1.0, 0.0]))
    if abs(f0_v - (0.5 + 0.5 * qt_f * Ls_f**2)) > 1e-10 or np.linalg.norm(g0_v - np.array([1.0, 0.0])) > 1e-10:
        moreau_cvx_ok = False
    for gam in [1.0, 1.05, 1.3, gs_f, 2.0 - q_f, 1.98, 1.999]:
        if not (1.0 <= gam < 2.0):
            continue
        f1_v, _ = eval_f_star(np.array([1.0 - gam, 0.0]))
        lb = np.tan(al_f)**2 + (np.cos(al_f)**2 / (1.0 + np.cos(al_f)**2 / qt_f)) * (gam - gs_f)**2
        if f1_v / f0_v < lb - 1e-5:
            moreau_cvx_ok = False
    # Check 1D quadratic on (0, 1] strictly beats tan^2(alpha)
    if not ((1.0 - q_f)**2 > np.tan(al_f)**2):
        moreau_cvx_ok = False
check(moreau_cvx_ok, "Direct 2D Moreau f_* witness (all gamma in [1, 2) incl. >= 2-q) + 1D quad on (0, 1]")


# =============================================================================
# SUITE 2: PART 2 — NONCONVEX SPEED LIMIT, CUSP 8/3, & WELL-CONDITIONED pi^2/4 (FIX 2 & 4b)
# =============================================================================
print("\n" + "=" * 88)
print("SUITE 2: PART 2 — NONCONVEX SPEED LIMIT, CUSP 8/3, & pi^2/4 (FIX 2 & FIX 4b)")
print("=" * 88)

# Zero-float rational brackets on u*, c_NCVX, G_reg1(0)
pi_lo = Fraction(31415, 10000)
pi_hi = Fraction(22, 7)
u_lo, u_hi = Fraction(14, 5), Fraction(29, 10)
x_lo, x_hi = Fraction(1) / u_lo, Fraction(1) / u_hi
phi_ulo_hi = u_lo / 2 - Fraction(3, 2) / u_lo + 2 * (x_lo - x_lo**3 / 3 + x_lo**5 / 5) - pi_lo / 2
phi_uhi_lo = u_hi / 2 - Fraction(3, 2) / u_hi + 2 * (x_hi - x_hi**3 / 3) - pi_hi / 2
check(phi_ulo_hi == Fraction(-4078793, 201684000) and phi_ulo_hi < 0
      and phi_uhi_lo == Fraction(242261, 10243380) and phi_uhi_lo > 0,
      f"Zero-float bracket 14/5 < u* < 29/10: {phi_ulo_hi} < 0 < {phi_uhi_lo}")

a_lo, a_hi = u_lo**2, u_hi**2
c_lo = (a_lo - 2 - Fraction(3) / a_lo) / 2
c_hi = (a_hi - 2 - Fraction(3) / a_hi) / 2
check(c_lo == Fraction(26741, 9800) and c_hi == Fraction(509081, 168200)
      and Fraction(8, 3) < c_lo < c_hi < Fraction(303, 100) < Fraction(7, 2) < 4,
      f"Zero-float c_NCVX bracket: 8/3 < {c_lo} < c_NCVX < {c_hi} < 3.03 < 3.5 < 4")

g0_lo = Fraction(5, 2) - pi_hi + 2 * (Fraction(2, 5) - Fraction(8, 375))
check(a_lo - 1 > Fraction(5, 2)**2 and g0_lo == Fraction(601, 5250) and g0_lo > Fraction(1, 10),
      f"Zero-float G_reg1(0) > {g0_lo} > 1/10")

# Symbolic derivative phi'(u) = (u^4 + 3)/(2*u^2*(1+u^2)) and Fix 4b integral substitution
u_sy = sp.Symbol("u", positive=True)
check(sp.simplify(sp.diff(u_sy / 2 - 3 / (2 * u_sy) - 2 * sp.atan(u_sy) + sp.pi / 2, u_sy) - (u_sy**4 + 3) / (2 * u_sy**2 * (1 + u_sy**2))) == 0,
      "Exact phi'(u) === (u^4 + 3)/(2*u^2*(1+u^2)) > 0")

v_sy, w1_sy, lam_sy = sp.symbols("v w1 lam", positive=True)
# Fix 4b: r = lam*(v^2 - w1^2), dr = 2*lam*v dv => int v/(2*lam*(1+v^2)) * 2*lam*v dv = int v^2/(1+v^2) dv = (v - atan(v)) - (w1 - atan(w1))
check(sp.simplify(sp.integrate(v_sy / (2 * lam_sy * (1 + v_sy**2)) * (2 * lam_sy * v_sy), (v_sy, w1_sy, v_sy))
                  - ((v_sy - sp.atan(v_sy)) - (w1_sy - sp.atan(w1_sy)))) == 0,
      "Fix 4b singularity-free integral via r = lam*(v^2 - w1^2) (valid even at w1 = 0, v = 0)")

# Symbolic polynomials for G_reg1'(w1) > 0, M'(w1) > 0, L5 small-lam & cusp identities, and H1(2, w1) series
a_s, tw_s, z_s, g_s, lam_s = sp.symbols("a tw z g lam", positive=True)
check(sp.expand((a_s * (1 + tw_s) - 2)**2 - 4 * tw_s * (a_s * (1 + tw_s) - 1)
                - ((a_s - 2)**2 + (2 * a_s * (a_s - 4) + 4) * tw_s + a_s * (a_s - 4) * tw_s**2)) == 0,
      "Exact positive-coeff quadratic for G_reg1'(w1) > 0 (a > 4)")
check(sp.expand((3 * tw_s + 1)**2 * (a_s * (tw_s + 1) - 1) - tw_s * (a_s * tw_s + a_s - 2)**2
                - (a_s * (9 - a_s) * tw_s**3 + (9 - a_s) * (2 * a_s - 1) * tw_s**2 + (10 - a_s) * (a_s - 1) * tw_s + (a_s - 1))) == 0,
      "Exact positive-coeff cubic for M'(w1) > 0 (1 < a < 9)")

u2_z = sp.sqrt(9 / z_s**2 + 8)
Delta2_z = sp.series((u2_z - 1 / z_s) - (sp.atan(z_s) - sp.atan(1 / u2_z)), z_s, 0, 5).removeO()
H1_2_z = sp.series(8 * (1 + 1 / z_s**2) - 2 * Delta2_z**2, z_s, 0, 4).removeO()
check(sp.simplify(H1_2_z - (sp.Rational(8, 3) + sp.Rational(8, 81) * z_s**2)) == 0,
      "Exact cusp series H1(2, w1) = 8/3 + 8/(81*w1^2) + O(w1^-4)")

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
check(sp.simplify(cusp_L5 - cusp_L5_ex) == 0, "Exact all-q L5 cusp lower bound >= 8/((1+q)^2*(3-q))")

# Nonconvex saddle witness (incl. gamma >= 2 - q), achievability, & cusp convergence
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
    R_val, reg, info = eval_R_ncvx(g_star_0, qv, L_st)
    if reg != "A":
        ncvx_saddle_ok = False
    u0 = info[0]
    x0, y0, Tx0, Ty0, Nx0, Ny0, *_ = ncvx_curve(qv, L_st, u0)
    c_sig_1 = Nx0 + mp.mpf("0.5") * (x0 * Nx0 + y0 * Ny0)
    Q_gstar = R_val * f0
    if not (c_sig_1 > mp.mpf("0.7") and mp.mpf("0.5") - Tx0**2 > mp.mpf("0.38") and abs(x0 + g_star_0 - 1) < 10 * qv):
        ncvx_saddle_ok = False
    for gf in ["1.0", "1.5", "1.843983776", "1.99", "1.9999"]:
        gv = mp.mpf(gf)
        Q_lb = Q_gstar + (gv - g_star_0) * (x0 + g_star_0 - 1) + (mp.mpf("0.5") - Tx0**2) * (gv - g_star_0)**2
        if (1 - Q_lb / f0) / qv > c_ncvx_0 + 10 * qv:
            ncvx_saddle_ok = False
    # Universal test point s0*(lam) check across lam in [0.2, 1]
    for k in range(0, 21):
        lv = mp.mpf("0.2") + mp.mpf("0.8") * k / 20
        L_k = lv / qt
        w1v = mp.sqrt(1 - lv**2) / lv
        uv = mp.sqrt((1 + g_star_0)**2 * (1 + w1v**2) - 1)
        v_st = mp.atan(uv) + w1v - mp.atan(w1v)
        s0_st = lv * (v_st**2 - w1v**2)
        sc_k = ncvx_s_cut(qv, L_k)
        xk, yk, Txk, Tyk, Nxk, Nyk, *_ = ncvx_curve(qv, L_k, s0_st)
        chik = (xk + g_star_0 - 1) * Nxk + yk * Nyk
        f0k = mp.mpf("0.5") + lv**2 / (2 * qt)
        hk = qt * (L_k - s0_st)**2 / 2 + ((xk + g_star_0 - 1)**2 + yk**2) / 2
        if not (0 < s0_st < sc_k and chik > 0 and (1 - hk / f0k) / qv >= c_ncvx_0 - 20 * qv):
            ncvx_saddle_ok = False
    # Cusp convergence at w1 = 2, 5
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

check(ncvx_saddle_ok, "Nonconvex single-witness saddle (incl. gamma >= 2-q), uniform s0*(lam) test point, & cusp 8/3")

# Well-conditioned pi^2/4 derivative & Fix 2 exact O(eps^{1/2}) remainder check
th_wc = sp.Symbol("th_wc", positive=True)
check(sp.simplify(sp.diff(sp.cos(th_wc)**4 + (th_wc + sp.sin(th_wc) * sp.cos(th_wc))**2, th_wc) - 4 * th_wc * sp.cos(th_wc)**2) == 0,
      "Exact well-conditioned derivative Psi'(theta) === 4*theta*cos^2(theta) >= 0")

wc_ok = True
max_O_half_ratio = mp.mpf(0)
for eps_str in ["1e-2", "1e-3", "1e-4", "1e-5"]:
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
        thL = mp.asin(lv)
        Psi_val = mp.cos(thL)**4 + (thL + mp.sin(thL) * mp.cos(thL))**2
        rem_half = abs((E_t / (f0 * (ev / 2)**2)) - Psi_val) / mp.sqrt(ev)
        max_O_half_ratio = max(max_O_half_ratio, rem_half)
        if not (chi_v > 0 and rem_half < mp.mpf("5.0")):
            wc_ok = False
check(wc_ok, f"Fix 2 well-conditioned O(eps^(1/2)) bound across eps in [1e-5, 1e-2], all lam: max |rem|/sqrt(eps) = {mp.nstr(max_O_half_ratio, 6)}")


# =============================================================================
# SUITE 3: PART 3 — EXACT REGIME-SPLIT, F1/F2 STRICT ORDERING, FIX 3 C^1, BOUNDARY DERIV, BRANCH-B MONOTONICITY
# =============================================================================
print("\n" + "=" * 88)
print("SUITE 3: PART 3 — F1/F2 ORDERING, G_0 IDENTITIES, FIX 3 C^1, & BRANCH-B MONOTONICITY")
print("=" * 88)

# 3.1 Convex ordering identity
psi_s = sp.Symbol("psi", positive=True)
check(sp.simplify(
    sp.cos(psi_s) * (sp.sin(psi_s) / psi_s - (sp.sin(psi_s) - psi_s * sp.cos(psi_s)) / (psi_s - sp.sin(psi_s) * sp.cos(psi_s)))
    - sp.cos(psi_s)**2 * (psi_s**2 - sp.sin(psi_s)**2) / (psi_s * (psi_s - sp.sin(psi_s) * sp.cos(psi_s)))
) == 0, "Convex ordering identity: 2/(1+q) - gamma_split^CVX === cos^2(psi)*(psi^2-sin^2(psi))/(psi*(psi-sin(psi)cos(psi))) > 0")

# 3.2 NEW 6-line Nonconvex ordering identities: F1'' > 0 and F2'' < 0 AND (2+w)^2 - (1+g_split)^2!
s_v = sp.Symbol("s", positive=True)
F1_sym = sp.atan(sp.sqrt(3) * s_v / (2 * sp.sqrt(1 - s_v**2))) - s_v * sp.atan(sp.sqrt(3) / sp.sqrt(1 - s_v**2))
F1_d2_target = 3 * sp.sqrt(3) * s_v**3 / ((1 - s_v**2)**sp.Rational(3, 2) * (4 - s_v**2)**2)
check(sp.simplify(sp.diff(F1_sym, s_v, 2) - F1_d2_target) == 0,
      "Exact Nonconvex F1''(s) === 3*sqrt(3)*s^3 / ((1-s^2)^(3/2)*(4-s^2)^2) > 0 => gamma_split^NCVX > 1")

F2_sym = sp.acos(1 - s_v**2) - s_v * sp.atan(2 * sp.sqrt(2 - s_v**2) / (1 - s_v**2))
F2_d2_target = -2 * s_v * (9 - 2 * s_v**2 - s_v**4) / ((2 - s_v**2)**sp.Rational(3, 2) * (3 - s_v**2)**2)
check(sp.simplify(sp.diff(F2_sym, s_v, 2) - F2_d2_target) == 0,
      "Exact Nonconvex F2''(s) === -2*s*(9 - 2s^2 - s^4) / ((2-s^2)^(3/2)*(3-s^2)^2) < 0 => gamma_split^NCVX < 2/(1+q)")

w_s = sp.Symbol("w", positive=True)
check(sp.simplify((2 + w_s)**2 - (4 + 2 / qt_sy - (3 + 2 / qt_sy) * w_s**2)
                  - 2 * (w_s + 1) * ((1 + q_s) * w_s - (1 - q_s)) / q_s) == 0,
      "Exact identity (2+w)^2 - (1+g_split)^2 === 2(w+1)((1+q)w - (1-q))/q (=> w_d > (1-q)/(1+q) <=> g_split < 2/(1+q))")

# Verify (tan(th_targ)^2 - tan(th_1)^2) > 0 and d^2/ds^2[acos(1-s^2)] = 2*s/(2-s^2)^(3/2) > 0
check(sp.simplify(s_v**2 * (2 - s_v**2) / (1 - s_v**2)**2 - 3 * s_v**2 / (4 * (1 - s_v**2))
                  - s_v**2 * (5 - s_v**2) / (4 * (1 - s_v**2)**2)) == 0,
      "Exact identity tan^2(th_targ) - tan^2(th_1) === s^2*(5-s^2)/(4*(1-s^2)^2) > 0")
check(sp.simplify(sp.diff(sp.acos(1 - s_v**2), s_v, 2) - 2 * s_v / (2 - s_v**2)**sp.Rational(3, 2)) == 0,
      "Exact strict convexity d^2/ds^2[acos(1-s^2)] === 2*s/(2-s^2)^(3/2) > 0 => th_targ < th_cut")

# 3.3 Exact symbolic identities for Part 3 L-variations, boundary derivative, and Branch-B monotonicity
R2_v = 4 + 2 * (lam_s**2 - w_s**2) / qt_sy
R2_m_4w2 = sp.simplify(R2_v - 4 * w_s**2)
check(sp.simplify(R2_m_4w2 - 2 / q_s * (2 * q_s + (1 - q_s) * lam_s**2 - (1 + q_s) * w_s**2)) == 0,
      "Exact identity R^2 - 4w^2 === (2/q)*(2q + (1-q)lam^2 - (1+q)w^2)")

A_v = 1 + qt_sy * L_sy**2 / 2
s_lw = (lam_s - w_s) / qt_sy
t1 = 4 * w_s * (lam_s - w_s) / R2_v
t2b = -(1 + qt_sy * L_sy * s_lw / 2) * (R2_m_4w2 / R2_v) / A_v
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

# 3.4 60-digit verification of full strict ordering, boundary derivatives at L_max^-,
# interior A/B transitions, AND Fix 3 u_d(L_0) = s_cut(L_0) C^1 loci!
fd_ok = True
h_fd = mp.mpf("1e-22")
for q_str in ["1e-4", "0.01", "0.1", "0.5", "0.9", "0.99", "0.9999"]:
    qv = mp.mpf(q_str)
    qt = qv / (1 - qv)
    aq = 2 * qv / (1 + qv)
    Lmax = 1 / qt
    g_cusp = 2 / (1 + qv)

    # Convex split
    psi_d = bisect_root(lambda p: mp.sin(2 * p) / (2 * p) - (1 - qv) / (1 + qv), mp.mpf("1e-18"), mp.pi / 2 - mp.mpf("1e-18"))
    g_sp_cvx = 1 + mp.sin(psi_d)**2 / (2 * qt) - mp.cos(psi_d)**2
    g_crit_cvx = (2 * qv - 1 + mp.sqrt(1 + 4 * qv - 4 * qv**2)) / (2 * qv)
    if not (1 < g_sp_cvx < g_cusp < g_crit_cvx < 2 - qv):
        fd_ok = False

    # Nonconvex split
    th_cut = mp.pi / 2 * mp.sqrt(aq)
    th_d = bisect_root(lambda th: th / mp.sqrt(aq) - mp.atan(2 * mp.tan(th) / mp.sqrt(aq)),
                       mp.mpf("1e-18"), th_cut - mp.mpf("1e-18"))
    g_sp_ncvx = mp.sqrt(4 + 2 / qt - (3 + 2 / qt) * mp.cos(th_d)**2) - 1
    g_crit_ncvx = (1 + mp.sqrt((9 - 7 * qv) / (1 + qv))) / 2
    if not (1 < g_sp_ncvx < g_cusp < g_crit_ncvx < 2 - qv):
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
                if not (reg0 == "B" and pred > 0 and abs(fd - pred) < mp.mpf("1e-7") * pred):
                    fd_ok = False
            elif tag == "A":
                s_s, chi_s, kap_s, _ = info0
                pred = -2 * qv * chi_s * (qt / kap_s + qv * chi_s)
                if not (reg0 == "A" and pred < 0 and abs(fd - pred) < mp.mpf("1e-7") * abs(pred)):
                    fd_ok = False
            else:
                if abs(fd) > mp.mpf("1e-7"):
                    fd_ok = False

check(fd_ok, "60-digit strict ordering 1 < g_split < 2/(1+q) < g_crit < 2-q & dR/dL(L_max^-) (7 q x 6 cases = 42 checks)")

# Fix 3 & C^1 smoothness check at BOTH interior A/B transitions AND u_d(L_0) = s_cut(L_0) loci!
c1_ok = True
for q_str in ["0.2", "0.5", "0.8"]:
    qv = mp.mpf(q_str)
    qt = qv / (1 - qv)
    aq = 2 * qv / (1 + qv)
    Lmax = 1 / qt
    psi_d = bisect_root(lambda p: mp.sin(2 * p) / (2 * p) - (1 - qv) / (1 + qv), mp.mpf("1e-15"), mp.pi / 2 - mp.mpf("1e-15"))
    g_sp_cvx = 1 + mp.sin(psi_d)**2 / (2 * qt) - mp.cos(psi_d)**2
    th_cut = mp.pi / 2 * mp.sqrt(aq)
    th_d = bisect_root(lambda th: th / mp.sqrt(aq) - mp.atan(2 * mp.tan(th) / mp.sqrt(aq)),
                       mp.mpf("1e-15"), th_cut - mp.mpf("1e-15"))
    g_sp_ncvx = mp.sqrt(4 + 2 / qt - (3 + 2 / qt) * mp.cos(th_d)**2) - 1

    # (a) Interior A/B transition C^1 match
    for eval_R, g_sp in [(eval_R_cvx, g_sp_cvx), (eval_R_ncvx, g_sp_ncvx)]:
        gv = 1 + mp.mpf("0.5") * (g_sp - 1)
        lo, hi = mp.mpf("0.01") * Lmax, Lmax
        assert eval_R(gv, qv, lo)[1] == "A" and eval_R(gv, qv, hi)[1] == "B"
        for _ in range(170):
            mid = (lo + hi) / 2
            if eval_R(gv, qv, mid)[1] == "A":
                lo = mid
            else:
                hi = mid
        L_tr = (lo + hi) / 2
        ht = mp.mpf("1e-18")
        Rm = eval_R(gv, qv, L_tr)[0]
        dl = (Rm - eval_R(gv, qv, L_tr - ht)[0]) / ht
        dr = (eval_R(gv, qv, L_tr + ht)[0] - Rm) / ht
        if not (dl > 0 and dr > 0 and abs(dl - dr) < mp.mpf("1e-12") * dl):
            c1_ok = False

    # (b) Fix 3: u_d(L_0) = s_cut(L_0) locus (where chi(s_cut(L_0); L_0) == 0!)
    # Convex: chi(L; L) = gamma - 1 - qt*L^2/2 = 0 => L_0 = sqrt(2*(gamma-1)/qt)
    g_test_c = 1 + mp.mpf("0.3") / (2 * qt)  # ensures L_0 < Lmax
    L0_c = mp.sqrt(2 * (g_test_c - 1) / qt)
    ht = mp.mpf("1e-18")
    R0_c, reg0_c, info0_c = eval_R_cvx(g_test_c, qv, L0_c)
    dl_c = (R0_c - eval_R_cvx(g_test_c, qv, L0_c - ht)[0]) / ht
    dr_c = (eval_R_cvx(g_test_c, qv, L0_c + ht)[0] - R0_c) / ht
    if not (reg0_c == "A" and info0_c[1] > 0 and abs(dl_c - dr_c) < mp.mpf("1e-12") * (abs(dl_c) + 1)):
        c1_ok = False

    # Nonconvex: chi(s_cut(L_0); L_0) = x_bar(s_cut(L_0); L_0) + gamma - 1 = 0
    L0_n = mp.mpf("0.7") * Lmax
    sc0 = ncvx_s_cut(qv, L0_n)
    x_sc0, *_ = ncvx_curve(qv, L0_n, sc0)
    g_test_n = 1 - x_sc0
    if 1 < g_test_n < 2 - qv:
        R0_n, reg0_n, info0_n = eval_R_ncvx(g_test_n, qv, L0_n)
        dl_n = (R0_n - eval_R_ncvx(g_test_n, qv, L0_n - ht)[0]) / ht
        dr_n = (eval_R_ncvx(g_test_n, qv, L0_n + ht)[0] - R0_n) / ht
        if not (reg0_n == "A" and info0_n[1] > 0 and abs(dl_n - dr_n) < mp.mpf("1e-12") * (abs(dl_n) + 1)):
            c1_ok = False

check(c1_ok, "C^1 derivative continuity at interior A/B transitions AND Fix 3 u_d(L_0)=s_cut(L_0) loci (CVX & NCVX)")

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

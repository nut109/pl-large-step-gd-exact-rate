#!/usr/bin/env python3
"""
Comprehensive Remote Adversarial Verification Suite for Lemma L8 (Round 1/3).
Tests EVERY intermediate algebraic identity, rational bracket, inequality,
edge case (L=0, L=1/qt, q->0+, q->1-), and theorem statement in L8.
Strictly CPU-only (CUDA_VISIBLE_DEVICES=""), workers <= 12.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys
import time
from fractions import Fraction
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
# SUITE 1: PART 1 — CONVEX GLOBAL OPTIMAL CONSTANT STEPSIZE (ALL q in (0, 1))
# =============================================================================
print("=" * 88)
print("SUITE 1: CONVEX GLOBAL OPTIMAL CONSTANT STEPSIZE & ASYMPTOTICS")
print("=" * 88)

# 1.1 Exact polynomial identity (p + 4*q0)^2*(p + q0) - q0*(3*p + 4*q0)^2 === p^3
p_s, q0_s, t_s, u_s = sp.symbols("p q0 t u", positive=True)
id_W = sp.simplify((p_s + 4 * q0_s)**2 * (p_s + q0_s) - q0_s * (3 * p_s + 4 * q0_s)**2 - p_s**3)
check(id_W == 0, "Exact identity (p + 4*q0)^2*(p + q0) - q0*(3*p + 4*q0)^2 === p^3")

# 1.2 Verify exact derivative of X(u)^2 + Y(u)^2 and W'(u) symbolically
su, cu = sp.sin(u_s), sp.cos(u_s)
sth = t_s * su
cth = sp.sqrt(1 - t_s**2 * su**2)
qt_s = sp.Symbol("qt", positive=True)
# Note c2 = 1/(1+t^2), s2 = t^2/(1+t^2), cos(2*al) = (1-t^2)/(1+t^2)
X_u = (1 - t_s**2) / (2 * qt_s) * (1 / (1 + t_s**2) - su**2)
# Check X_u == (cos(u)^2 - t^2*cos(th)^2) / (2*qt*(1+t^2))
X_u_alt = (cu**2 - t_s**2 * cth**2) / (2 * qt_s * (1 + t_s**2))
check(sp.simplify(X_u - X_u_alt) == 0, "Exact factorization X(u) === (cos^2 u - t^2 cos^2 th) / (2*qt*(1+t^2))")

# Verify 2*qt*W'(u) = (A*cth + B) / ((1+t^2)*cth) with A = p + 4*q0, B = -t*cu*(3*p + 4*q0)
dth_du = t_s * cu / cth
dW2qt_du = (1 - dth_du) + 2 * (t_s**2 / (1 + t_s**2)) * (2 * cu**2 - 1) - 2 * (1 / (1 + t_s**2)) * (2 * cth**2 - 1) * dth_du
A_expr = (1 - t_s**2) + 4 * t_s**2 * cu**2
B_expr = -t_s * cu * (3 * (1 - t_s**2) + 4 * t_s**2 * cu**2)
check(sp.simplify(dW2qt_du - (A_expr * cth + B_expr) / ((1 + t_s**2) * cth)) == 0,
      "Exact formula 2*qt*W'(u) === (A*cos(th) + B) / ((1+t^2)*cos(th))")

# Verify exact chi_cvx lower bound from W(u) > 0
# 2*qt*chi = (1-t^2)*(1/(1+t^2) - su^2)*cth + 2*qt*Y*sth
# With 2*qt*Y > ((1-t^2)/(1+t^2))*(su*cu + sth*cth):
chi_lb_sym = sp.simplify(
    (1 - t_s**2) * (1 / (1 + t_s**2) - su**2) * cth
    + ((1 - t_s**2) / (1 + t_s**2)) * (su * cu + sth * cth) * sth
    - ((1 - t_s**2) / (1 + t_s**2)) * cu * (cu * cth + t_s * su**2)
)
check(chi_lb_sym == 0, "Exact chi_cvx(s_F) lower bound === ((1-t^2)/(1+t^2))*cos(u)*(cos(u)*cos(th) + t*sin^2(u)) >= 0")

# 1.3 Verify exact Convex q -> 0+ and q = 1 - eps -> 1- series expansions
q_sym, eps_sym, x_sym = sp.symbols("q eps x", positive=True)
tan_ser = sp.series(sp.tan(x_sym), x_sym, 0, 8).removeO()
sin2_ser = sp.series(sp.sin(2 * x_sym), x_sym, 0, 8).removeO()
cos2_ser = sp.series(sp.cos(2 * x_sym), x_sym, 0, 8).removeO()

# q -> 0+: delta = pi/4 - alpha = (q/(1-q)) * (1 - tan(delta))/(1 + tan(delta))
qt_ser0 = sp.series(q_sym / (1 - q_sym), q_sym, 0, 6).removeO()
d_sol = sp.Integer(0)
for k in range(1, 6):
    dk = sp.Symbol(f"d{k}", real=True)
    d_try = d_sol + dk * q_sym**k
    td = sp.expand(tan_ser.subs(x_sym, d_try))
    eq = sp.expand(d_try * (1 + td) - qt_ser0 * (1 - td))
    d_sol += sp.solve(eq.coeff(q_sym, k), dk)[0] * q_sym**k
td_sol = sp.series(tan_ser.subs(x_sym, d_sol), q_sym, 0, 6).removeO()
rho_cvx_0 = sp.series(((1 - td_sol) / (1 + td_sol))**2, q_sym, 0, 4)
gam_cvx_0 = sp.series(1 + ((1 - q_sym) / (2 * q_sym)) * sin2_ser.subs(x_sym, d_sol), q_sym, 0, 4)
check(sp.simplify(rho_cvx_0.removeO() - (1 - 4 * q_sym + 12 * q_sym**2 - sp.Rational(124, 3) * q_sym**3)) == 0,
      f"Convex q->0+ exact rho_CVX*(q) = {rho_cvx_0}")
check(sp.simplify(gam_cvx_0.removeO() - (2 - 2 * q_sym + sp.Rational(10, 3) * q_sym**2 - 10 * q_sym**3)) == 0,
      f"Convex q->0+ exact gamma_CVX*(q) = {gam_cvx_0}")

# q = 1 - eps -> 1-: eps*(pi/4 - alpha) = (1 - eps)*tan(alpha)
a_sol = sp.Integer(0)
for k in range(1, 7):
    ak = sp.Symbol(f"a{k}", real=True)
    a_try = a_sol + ak * eps_sym**k
    ta = sp.expand(tan_ser.subs(x_sym, a_try))
    eq = sp.expand(eps_sym * (sp.pi / 4 - a_try) - (1 - eps_sym) * ta)
    a_sol += sp.solve(eq.coeff(eps_sym, k), ak)[0] * eps_sym**k
ta_sol = sp.series(tan_ser.subs(x_sym, a_sol), eps_sym, 0, 8).removeO()
rho_cvx_1 = sp.series(ta_sol**2 / (eps_sym / 2)**2, eps_sym, 0, 5)
gam_cvx_1 = sp.series(1 + (eps_sym / (2 * (1 - eps_sym))) * cos2_ser.subs(x_sym, a_sol), eps_sym, 0, 5)
check(sp.simplify(rho_cvx_1.removeO() - (sp.pi**2 / 4 + sp.pi**4 / 96 * eps_sym**3)) == 0,
      f"Convex q->1- exact rho_CVX*(1-eps)/(eps/2)^2 = {rho_cvx_1}")
check(sp.simplify(gam_cvx_1.removeO() - (1 + eps_sym / 2 + eps_sym**2 / 2 + (sp.Rational(1, 2) - sp.pi**2 / 16) * eps_sym**3 + (sp.Rational(1, 2) - sp.pi**2 / 16) * eps_sym**4)) == 0,
      f"Convex q->1- exact gamma_CVX*(1-eps) = {gam_cvx_1}")

# 1.4 Numerical adversarial sweep across q in [1e-5, 1-1e-5]:
# Check saddle lower bound for ALL gamma in (0, 2), upper bound at s_F for ALL L in [0, 1/qt],
# ordering 2/(1+q) < gamma_CVX* < gamma_crit^CVX < 2 - q, and 1 - q > tan(alpha).
q_sweep = [mp.mpf(s) for s in ["1e-5", "1e-3", "0.01", "0.05", "0.1", "0.25", "0.5", "0.75", "0.9", "0.99", "0.999", "0.99999"]]
max_ub_excess = mp.mpf("-1e9")
min_lb_margin = mp.mpf("1e9")
min_chi_cvx = mp.mpf("1e9")
all_order_ok = True
for qv in q_sweep:
    qt = qv / (1 - qv)
    al = mp.findroot(lambda a: mp.pi / 4 - a - qt * mp.tan(a), mp.pi / 8 if qv < 0.5 else (1 - qv) * mp.pi / 4)
    gstar = 1 + mp.cos(2 * al) / (2 * qt)
    gcusp = 2 / (1 + qv)
    gcrit = (2 * qv - 1 + mp.sqrt(1 + 4 * qv - 4 * qv**2)) / (2 * qv)
    t = mp.tan(al)
    rho_star = t**2
    if not (1 < gcusp < gstar < gcrit < 2 - qv and t < 1 - qv and gstar - 1 < t):
        all_order_ok = False
    # Check lower bound on gamma in (0, 2):
    # - gamma in (0, 1]: (1 - gamma*q)^2 >= (1 - q)^2 > tan^2(alpha)
    if (1 - qv)**2 - rho_star < min_lb_margin:
        min_lb_margin = (1 - qv)**2 - rho_star
    # - gamma in (1, 2): halfspace lower bound on f_* requires sec^2(al) + gamma - gstar > 0
    if not (1 / mp.cos(al)**2 + 1 - gstar > 0):
        all_order_ok = False
    # Check exact value at gamma = gstar, u = pi/2 - al:
    # Check upper bound E_arc(gstar, q, L, s_F) <= rho_star * f0(L) across 100 values of u = aL in [0, pi/2]
    for k in range(0, 101):
        u = (mp.pi / 2) * k / 100
        if k == 0:
            # L = 0
            exc = (gstar - 1)**2 - rho_star
        else:
            su_m, cu_m = mp.sin(u), mp.cos(u)
            sth_m = t * su_m
            cth_m = mp.sqrt(1 - sth_m**2)
            th_m = mp.asin(sth_m)
            X_m = (1 - t**2) / (2 * qt) * (mp.cos(al)**2 - su_m**2)
            Y_m = ((u + su_m * cu_m) - (th_m + sth_m * cth_m)) / (2 * qt)
            chi_m = X_m * cth_m + Y_m * sth_m
            if chi_m < min_chi_cvx:
                min_chi_cvx = chi_m
            f0_m = mp.mpf("0.5") + su_m**2 / (2 * qt)
            E_m = sth_m**2 / (2 * qt) + mp.mpf("0.5") * (X_m**2 + Y_m**2)
            exc = E_m / f0_m - rho_star
        if exc > max_ub_excess:
            max_ub_excess = exc
    # Also test exact attainment at u = pi/2 - al:
    u_opt = mp.pi / 2 - al
    sth_o = t * mp.sin(u_opt)
    assert abs(mp.asin(sth_o) - al) < mp.mpf("1e-50")

check(all_order_ok, "Strict ordering 1 < 2/(1+q) < gamma_CVX*(q) < gamma_crit^CVX(q) < 2-q and tan(al) < 1-q across all 12 q values")
check(max_ub_excess <= mp.mpf("1e-55"), f"Global convex upper bound at s_F=(1-tan(al))*L: max excess = {mp.nstr(max_ub_excess, 6)} <= 0")
check(min_chi_cvx > 0, f"Strict positivity chi_cvx(s_F) > 0 across all (q, L): min = {mp.nstr(min_chi_cvx, 6)}")
check(min_lb_margin > 0, f"Strict lower-bound margin (1-q)^2 - tan^2(al) > 0: min = {mp.nstr(min_lb_margin, 6)}")


# =============================================================================
# SUITE 2: PART 2 — NONCONVEX UNIVERSAL SPEED LIMIT, CUSP 8/3, & pi^2/4 LIMIT
# =============================================================================
print("\n" + "=" * 88)
print("SUITE 2: NONCONVEX UNIVERSAL SPEED LIMIT, CUSP 8/3, & WELL-CONDITIONED pi^2/4")
print("=" * 88)

# 2.1 Exact rational brackets on u*: prove 14/5 = 2.8 < u* < 29/10 = 2.9 using ONLY rational bounds on atan & pi!
# Recall phi(u) = u/2 - 3/(2u) - 2*atan(u) + pi/2 = u/2 - 3/(2u) + 2*atan(1/u) - pi/2.
# For x > 0: x - x^3/3 < atan(x) < x - x^3/3 + x^5/5 (alternating Taylor series!)
# And 31415/10000 < pi < 31416/10000 (or 3.14 < pi < 22/7; let's check with 3.14159 < pi < 22/7!)
pi_lo = Fraction(31415, 10000)   # 3.1415 < pi
pi_hi = Fraction(22, 7)          # 3.142857... > pi

# At u = 14/5 = 2.8 (1/u = 5/14):
u_lo = Fraction(14, 5)
x_lo = Fraction(5, 14)
atan_xlo_hi = x_lo - x_lo**3 / 3 + x_lo**5 / 5
phi_ulo_hi = u_lo / 2 - Fraction(3, 2) / u_lo + 2 * atan_xlo_hi - pi_lo / 2
check(phi_ulo_hi < 0, f"Zero-float rational proof phi(14/5) < {float(phi_ulo_hi):.6f} < 0 => u* > 2.8")

# At u = 29/10 = 2.9 (1/u = 10/29):
u_hi = Fraction(29, 10)
x_hi = Fraction(10, 29)
atan_xhi_lo = x_hi - x_hi**3 / 3
phi_uhi_lo = u_hi / 2 - Fraction(3, 2) / u_hi + 2 * atan_xhi_lo - pi_hi / 2
check(phi_uhi_lo > 0, f"Zero-float rational proof phi(29/10) > {float(phi_uhi_lo):.6f} > 0 => u* < 2.9")

# Deduce c_NCVX in (8/3, 4) purely from a = (u*)^2 in ((14/5)^2, (29/10)^2) = (196/25, 841/100):
a_lo = u_lo**2
a_hi = u_hi**2
# c_NCVX(a) = (a - 2 - 3/a)/2 is strictly increasing in a > 0!
c_lo = (a_lo - 2 - Fraction(3, 1) / a_lo) / 2
c_hi = (a_hi - 2 - Fraction(3, 1) / a_hi) / 2
check(c_lo > Fraction(8, 3) and c_hi < 4,
      f"Zero-float rational proof 8/3 = 2.6667 < {float(c_lo):.6f} < c_NCVX < {float(c_hi):.6f} < 4")

# Also prove G_reg1(0) = sqrt(a - 1) - 2*atan(sqrt(a - 1)) > 0 from a > 196/25 = 7.84 => sqrt(a - 1) > sqrt(6.84) > 5/2:
x0 = Fraction(5, 2)
# x0 - 2*atan(x0) = x0 - pi + 2*atan(1/x0) > x0 - pi_hi + 2*(2/5 - (2/5)^3/3)
g0_lo = x0 - pi_hi + 2 * (Fraction(2, 5) - Fraction(8, 375))
check(a_lo - 1 > x0**2 and g0_lo > 0,
      f"Zero-float rational proof G_reg1(0) > {float(g0_lo):.6f} > 0")

# 2.2 Symbolic checks for H1(gamma*, w1), M'(w1) > 0, G_reg1'(w1) > 0, and H1(2, w1) -> 8/3
w1_s, a_s, t_w = sp.symbols("w1 a t_w", positive=True)
# M'(w1) polynomial check:
poly_M = sp.expand((3 * t_w + 1)**2 * (a_s * (t_w + 1) - 1) - t_w * (a_s * t_w + a_s - 2)**2)
poly_M_expected = a_s * (9 - a_s) * t_w**3 + (9 - a_s) * (2 * a_s - 1) * t_w**2 + (10 - a_s) * (a_s - 1) * t_w + (a_s - 1)
check(sp.simplify(poly_M - poly_M_expected) == 0, "Exact positive-coefficient cubic for M'(w1) > 0 (all a in (1, 9))")

# G_reg1'(w1) polynomial check:
poly_G = sp.expand((a_s * (1 + t_w) - 2)**2 - 4 * t_w * (a_s * (1 + t_w) - 1))
poly_G_expected = (a_s - 2)**2 + (2 * a_s * (a_s - 4) + 4) * t_w + a_s * (a_s - 4) * t_w**2
check(sp.simplify(poly_G - poly_G_expected) == 0, "Exact positive-coefficient quadratic for G_reg1'(w1) > 0 (all a > 4)")

# L5 small-lambda lower bound on (1 - R)/q:
# Verify exact algebraic identity for f0 - Q(s_ncvx) from L5 (2.4):
g_s, q_s, lam_s = sp.symbols("g q lam", positive=True)
qt_sy = q_s / (1 - q_s)
L_sy = lam_s / qt_sy
f0_sy = sp.Rational(1, 2) + sp.Rational(1, 2) * qt_sy * L_sy**2
D_ncvx = (1 + q_s) * g_s + 1 - q_s
P_ncvx = (1 + q_s) * g_s**2 - (1 + q_s) * g_s - 2 * (1 - q_s)
# L5 (2.4): f(x1) <= (g - 1)^2 * f0 - g*q*L^2 / (2*(1-q)*D_ncvx) * P_ncvx
diff_L5 = sp.simplify((1 - (g_s - 1)**2) * f0_sy + g_s * q_s * L_sy**2 / (2 * (1 - q_s) * D_ncvx) * P_ncvx)
diff_L5_clean = g_s * (2 - g_s) / 2 + g_s**2 * q_s / D_ncvx * qt_sy * L_sy**2
check(sp.simplify(diff_L5 - diff_L5_clean) == 0, "Exact L5 simplification f0 - Q(s_ncvx) === g(2-g)/2 + (g^2*q/D_ncvx)*qt*L^2")
# At cusp g = 2/(1+q):
cusp_L5 = sp.factor(sp.simplify((diff_L5_clean / (q_s * f0_sy)).subs(g_s, 2 / (1 + q_s))))
cusp_L5_expected = (4 * (1 - q_s) * (3 - q_s) + 8 * lam_s**2 * (1 - q_s) / q_s) # wait let's check exact form:
cusp_L5_exact = (4 / (1 + q_s)**2 + (8 / ((1 + q_s)**2 * (3 - q_s))) * qt_sy * L_sy**2) / (1 + qt_sy * L_sy**2)
check(sp.simplify(cusp_L5 - cusp_L5_exact) == 0, "Exact all-q L5 cusp bound (1 - R)/q >= (4/(1+q)^2 + 8/((1+q)^2*(3-q))*qt*L^2)/(1 + qt*L^2) >= 8/((1+q)^2*(3-q))")

# 2.3 Verify single-function nonconvex saddle lower bound numerically at small q across ALL gamma in (1, 2)!
u_star = mp.findroot(lambda x: x / 2 - mp.mpf(3) / (2 * x) - 2 * mp.atan(x) + mp.pi / 2, mp.mpf("2.84"))
g_star_0 = u_star - 1
lam_star_0 = u_star / mp.sqrt(1 + u_star**2)
c_ncvx_0 = (u_star**2 - 3) * (u_star**2 + 1) / (2 * u_star**2)

def ncvx_curve_pt(q_val, lam_val, s_val):
    qt = q_val / (1 - q_val)
    L = lam_val / qt
    A = 1 + lam_val**2 / (2 * qt)
    aq = 2 * q_val / (1 + q_val)
    c = mp.sqrt(qt * (qt + mp.mpf("0.5")) / A)
    def G_fn(u):
        if u >= 1:
            return (1 / mp.sqrt(aq) - 1) * mp.pi / 2
        if u > mp.mpf("0.7"):
            som = mp.sqrt(1 - u**2)
            return (mp.pi / 2 - mp.asin(som)) / mp.sqrt(aq) - (mp.pi / 2 - mp.atan(som / (mp.sqrt(aq) * u)))
        return mp.asin(u) / mp.sqrt(aq) - mp.atan(mp.sqrt(aq) * u / mp.sqrt(1 - u**2))
    al = G_fn(c * L) - G_fn(c * (L - s_val))
    rad = 1 + lam_val * s_val - mp.mpf("0.5") * qt * s_val**2
    R = 2 * mp.sqrt(rad)
    dR = (lam_val - qt * s_val) / mp.sqrt(rad)
    Rdal = mp.sqrt(max(mp.mpf(0), 1 - dR**2))
    x = 2 - R * mp.cos(al)
    y = R * mp.sin(al)
    Tx = -dR * mp.cos(al) + Rdal * mp.sin(al)
    Ty = dR * mp.sin(al) + Rdal * mp.cos(al)
    Nx, Ny = Ty, -Tx
    return x, y, Tx, Ty, Nx, Ny, R, dR, Rdal

print("  Checking single-function L4 saddle lower bound as q -> 0+:")
saddle_lb_ok = True
for q_str in ["1e-3", "1e-4", "1e-5", "1e-6"]:
    qv = mp.mpf(q_str)
    qt = qv / (1 - qv)
    L = lam_star_0 / qt
    f0 = mp.mpf("0.5") + lam_star_0**2 / (2 * qt)
    # Find Regime-1 root u0 of h'_{g*}(u0) = 0:
    def hprime(s):
        x, y, Tx, Ty, Nx, Ny, _, _, _ = ncvx_curve_pt(qv, lam_star_0, s)
        return -(lam_star_0 - qt * s) + (x + g_star_0 - 1) * Tx + y * Ty
    v_s0 = (u_star**2 - 1) / (2 * u_star)
    s_guess = lam_star_0 * (v_s0**2 - 1 / u_star**2)
    u0 = mp.findroot(hprime, s_guess)
    x0, y0, Tx0, Ty0, Nx0, Ny0, R0, dR0, Rdal0 = ncvx_curve_pt(qv, lam_star_0, u0)
    chi0 = (x0 + g_star_0 - 1) * Nx0 + y0 * Ny0
    # Check c_sigma(gamma) > 0 for all gamma in [1, 2]:
    c_sig_1 = 1 * Nx0 + mp.mpf("0.5") * (x0 * Nx0 + y0 * Ny0)
    # Check Q_{g*}(z0) and lower bound at gamma in {1.01, 1.5, g_star_0, 1.95, 1.999}:
    Q_gstar = mp.mpf("0.5") * qt * (L - u0)**2 + mp.mpf("0.5") * ((x0 + g_star_0 - 1)**2 + y0**2)
    slope_gstar = (1 - Q_gstar / f0) / qv
    max_slope_over_g = mp.mpf("-1e9")
    for gf in ["1.01", "1.3", "1.6", "1.843983776", "1.95", "1.999"]:
        gv = mp.mpf(gf)
        # Exact lower bound Q_g(v) >= Q_{g*}(z0) + (g - g*)(x0 + g* - 1) + (0.5 - Tx0^2)*(g - g*)^2
        Q_lb = Q_gstar + (gv - g_star_0) * (x0 + g_star_0 - 1) + (mp.mpf("0.5") - Tx0**2) * (gv - g_star_0)**2
        sl_ub = (1 - Q_lb / f0) / qv
        if sl_ub > max_slope_over_g:
            max_slope_over_g = sl_ub
    print(f"    q={q_str:>5s} | chi0={mp.nstr(chi0,6)} | c_sig(1)={mp.nstr(c_sig_1,6)} | x0+g*-1={mp.nstr(x0+g_star_0-1,6)} | 0.5-Tx0^2={mp.nstr(0.5-Tx0**2,6)} | slope(g*)={mp.nstr(slope_gstar,10)} | max_g_ub={mp.nstr(max_slope_over_g,10)}")
    chi0_lim = 1 / mp.sqrt(1 + u_star**2)
    if not (chi0 > mp.mpf("0.3") and abs(chi0 - chi0_lim) < 2 * qv and c_sig_1 > mp.mpf("0.7") and mp.mpf("0.5") - Tx0**2 > mp.mpf("0.38") and abs(slope_gstar - c_ncvx_0) < 10 * qv and max_slope_over_g <= c_ncvx_0 + 10 * qv):
        saddle_lb_ok = False
check(saddle_lb_ok, "Single-function L4 saddle lower bound verified across q in [1e-6, 1e-3] and all gamma in (1, 2)")

# 2.3b Verify uniform convergence of (1 - h_q(s0(lam))/f0)/q -> H1(g*, w1) on lam in [0.2, 1] and L5 kill on [0, 0.2]
unif_ach_ok = True
for q_str in ["1e-3", "1e-4", "1e-5"]:
    qv = mp.mpf(q_str)
    qt = qv / (1 - qv)
    # Check L5 bound on [0, 0.2]:
    l5_min = g_star_0 * (2 - g_star_0) / (qt + mp.mpf("0.04"))
    if not (l5_min > c_ncvx_0 + 3):
        unif_ach_ok = False
    min_slope_q = mp.mpf("1e9")
    min_chi_q = mp.mpf("1e9")
    max_H1_err = mp.mpf(0)
    for k in range(0, 41):
        lv = mp.mpf("0.2") + mp.mpf("0.8") * k / 40
        w1 = mp.sqrt(1 - lv**2) / lv
        u_w = mp.sqrt(u_star**2 * (1 + w1**2) - 1)
        v_s = mp.atan(u_w) + w1 - mp.atan(w1)
        s0 = lv * (v_s**2 - w1**2)
        L = lv / qt
        f0 = mp.mpf("0.5") + lv**2 / (2 * qt)
        x, y, Tx, Ty, Nx, Ny, _, _, _ = ncvx_curve_pt(qv, lv, s0)
        chi_v = (x + g_star_0 - 1) * Nx + y * Ny
        E_s0 = mp.mpf("0.5") * qt * (L - s0)**2 + mp.mpf("0.5") * ((x + g_star_0 - 1)**2 + y**2)
        sl = (1 - E_s0 / f0) / qv
        Delta = (u_w - mp.atan(u_w)) - (w1 - mp.atan(w1))
        H1_v = g_star_0 * (g_star_0 + 2) * (1 + w1**2) - 2 * Delta**2
        min_slope_q = min(min_slope_q, sl)
        min_chi_q = min(min_chi_q, chi_v)
        max_H1_err = max(max_H1_err, abs(sl - H1_v))
    print(f"    achievability q={q_str:>5s} | L5_min[0,0.2]={mp.nstr(l5_min,6)} | min_chi={mp.nstr(min_chi_q,6)} | min_slope={mp.nstr(min_slope_q,10)} | max|sl-H1|={mp.nstr(max_H1_err,6)}")
    if not (min_chi_q > mp.mpf("0.2") and max_H1_err < 300 * qv and min_slope_q >= c_ncvx_0 - 10 * qv):
        unif_ach_ok = False
check(unif_ach_ok, "Uniform achievability at gamma*=u*-1 on ALL lam in [0, 1] (L5 on [0,0.2] + uniform involute on [0.2,1])")

# 2.4 Verify Well-Conditioned pi^2/4 upper bound proof: Psi'(th) === 4*th*cos^2(th) and uniform s_test
th_wc = sp.Symbol("th_wc", positive=True)
Psi_wc = sp.cos(th_wc)**4 + (th_wc + sp.sin(th_wc) * sp.cos(th_wc))**2
check(sp.simplify(sp.diff(Psi_wc, th_wc) - 4 * th_wc * sp.cos(th_wc)**2) == 0,
      "Exact well-conditioned derivative d/dth [cos^4(th) + (th + sin(th)*cos(th))^2] === 4*th*cos^2(th) >= 0")

print("  Checking uniform well-conditioned upper bound at gamma = 2/(2-eps) as eps -> 0+:")
wc_ok = True
for eps_str in ["1e-2", "1e-3", "1e-4", "1e-5"]:
    ev = mp.mpf(eps_str)
    qv = 1 - ev
    qt = qv / ev
    gv = 2 / (2 - ev)
    aq = 2 * qv / (1 + qv)
    max_norm_ratio = mp.mpf(0)
    min_chi_wc = mp.mpf("1e9")
    for li in range(1, 41):
        lv = mp.mpf(li) / 40
        L = lv / qt
        A = 1 + lv**2 / (2 * qt)
        c = mp.sqrt(qt * (qt + mp.mpf("0.5")) / A)
        delta_cut = mp.sqrt(aq) * mp.asin(lv)
        s_vert = L - mp.sin(mp.asin(min(mp.mpf(1), c * L)) - delta_cut) / c
        if lv <= mp.mpf("0.5"):
            s_test = s_vert
        else:
            s_test = (1 - ev**mp.mpf("0.75")) * L
        x, y, Tx, Ty, Nx, Ny, _, _, _ = ncvx_curve_pt(qv, lv, s_test)
        chi_v = (x + gv - 1) * Nx + y * Ny
        if chi_v < min_chi_wc:
            min_chi_wc = chi_v
        if not (s_test <= s_vert + mp.mpf("1e-50")):
            wc_ok = False
        f0 = mp.mpf("0.5") + lv**2 / (2 * qt)
        E_v = mp.mpf("0.5") * qt * (L - s_test)**2 + mp.mpf("0.5") * ((x + gv - 1)**2 + y**2)
        nr = (E_v / f0) / (ev / 2)**2
        if nr > max_norm_ratio:
            max_norm_ratio = nr
    diff_pi = max_norm_ratio - mp.pi**2 / 4
    print(f"    eps={eps_str:>5s} | min_chi={mp.nstr(min_chi_wc,6):>12s} | max_ratio/(eps/2)^2={mp.nstr(max_norm_ratio,10)} | diff from pi^2/4={mp.nstr(diff_pi,6)}")
    if not (min_chi_wc > 0 and diff_pi < 2 * ev**mp.mpf("0.25")):
        wc_ok = False
check(wc_ok, "Uniform well-conditioned pi^2/4 upper bound verified across eps in [1e-5, 1e-2] and all lam in (0, 1]")


# =============================================================================
# SUITE 3: PART 3 — EXACT REGIME-SPLIT & L-DETACHMENT IDENTITY + BRANCH B MONOTONICITY
# =============================================================================
print("\n" + "=" * 88)
print("SUITE 3: REGIME-SPLIT === L-DETACHMENT IDENTITY & BRANCH-B STRICT MONOTONICITY")
print("=" * 88)

# 3.1 Verify nonconvex exact trig reduction: atan(z) + atan(z/(1+2*z^2)) === atan(2*z)
z_s = sp.Symbol("z", positive=True)
check(sp.simplify((z_s + z_s / (1 + 2 * z_s**2)) / (1 - z_s**2 / (1 + 2 * z_s**2)) - 2 * z_s) == 0,
      "Exact trig identity atan(z) + atan(z/(1+2*z^2)) === atan(2*z)")

# 3.2 Verify exact nonconvex split formula (gamma_split + 1)^2 === 4 + 2/qt - (3 + 2/qt)*w_d^2
# and verify elementary proof of gamma_split^NCVX(q) < 2 - q for ALL q in (0, 1)!
# Check the 3 intervals:
#   (i) q in [(5 - sqrt(17))/2, 1): 4 + 2/qt <= (3 - q)^2
#   (ii) q in [1/4, (5 - sqrt(17))/2): w_cut(q)^2 > w_req(q)^2
#   (iii) q in (0, 1/4): theta_0 = (4/3)*sqrt(aq) satisfies w_0 > w_req(q) AND theta_0/sqrt(aq) = 4/3 > atan(2*tan(theta_0)/sqrt(aq))
q_split_bound = (5 - mp.sqrt(17)) / 2
# Zero-float finite-partition proof of w_cut(q)^2 > w_req(q)^2 on ALL q in [1/4, (5 - sqrt(17))/2]:
# Both w_cut^2(q) = cos^2((pi/2)*sqrt(2q/(1+q))) and w_req^2(q) = (1-q)*(2-5q+q^2)/(2+q) are strictly decreasing!
# So on each [q_i, q_{i+1}], proving cos_lb(q_{i+1})^2 > w_req^2(q_i) certifies the ENTIRE subinterval!
pi_u = Fraction(31416, 10000)
# Partition [1/4, 44/100] (note (5 - sqrt(17))/2 < 44/100 since (5 - 0.88)^2 = 4.12^2 = 16.9744 < 17):
pts = [Fraction(25, 100), Fraction(26, 100), Fraction(28, 100), Fraction(31, 100), Fraction(36, 100), Fraction(44, 100)]
zf_ii_ok = (Fraction(5) - Fraction(88, 100))**2 < 17
for i in range(len(pts) - 1):
    qL, qR = pts[i], pts[i + 1]
    # Exact upper bound on x^2 = (pi/2)^2 * 2*qR/(1+qR)
    x2_hi = (pi_u / 2)**2 * (2 * qR) / (1 + qR)
    # Wait: cos(x) = 1 - x^2/2 + x^4/24 - x^6/720 + ...; since x^2 < pi^2/4 < 2.5,
    # g(s) = 1 - s/2 + s^2/24 - s^3/720 has g'(s) = -1/2 + s/12 - s^2/240 < 0 on [0, 3]!
    # So cos(x) >= g(x^2) >= g(x2_hi) > 0!
    cos_lb_R = 1 - x2_hi / 2 + x2_hi**2 / 24 - x2_hi**3 / 720
    w_req2_L = (1 - qL) * (2 - 5 * qL + qL**2) / (2 + qL)
    if not (cos_lb_R > 0 and cos_lb_R**2 > w_req2_L):
        zf_ii_ok = False
        print(f"    [FAIL subinterval] [{qL}, {qR}]: cos_lb^2={float(cos_lb_R**2):.6f} vs w_req2={float(w_req2_L):.6f}")
check(zf_ii_ok, "Zero-float 5-subinterval rational proof w_cut(q)^2 > w_req(q)^2 on ALL q in [1/4, (5-sqrt(17))/2]")

# Zero-float proof of 2*tan(theta_0)/sqrt(aq) < tan(4/3) on q in (0, 1/4]:
# On q in (0, 1/4], theta_0 = (4/3)*sqrt(aq) <= (4/3)*sqrt(2/5) < 85/100 (since (16/9)*(2/5) = 32/45 = 0.7111 < 7225/10000 = 0.7225).
# Use tan(x) < x / (1 - x^2/2)?? Wait: check sin(x)/cos(x) with sin(x) <= x - x^3/6 + x^5/120 and cos(x) >= 1 - x^2/2 + x^4/24 - x^6/720!
x85 = Fraction(85, 100)
sin85_hi = x85 - x85**3 / 6 + x85**5 / 120
cos85_lo = 1 - x85**2 / 2 + x85**4 / 24 - x85**6 / 720
tan85_hi = sin85_hi / cos85_lo
# tan(theta_0)/theta_0 <= tan(0.85)/0.85 => 2*tan(theta_0)/sqrt(aq) = (8/3)*(tan(theta_0)/theta_0) <= (8/3)*(tan85_hi / x85)
lhs_zf = Fraction(8, 3) * (tan85_hi / x85)
# Lower bound tan(4/3) = sin(4/3)/cos(4/3): sin(4/3) >= 4/3 - (4/3)^3/6 + (4/3)^5/120 - (4/3)^7/5040,
# cos(4/3) <= 1 - (4/3)^2/2 + (4/3)^4/24 - (4/3)^6/720 + (4/3)^8/40320:
x43 = Fraction(4, 3)
sin43_lo = x43 - x43**3 / 6 + x43**5 / 120 - x43**7 / 5040
cos43_hi = 1 - x43**2 / 2 + x43**4 / 24 - x43**6 / 720 + x43**8 / 40320
tan43_lo = sin43_lo / cos43_hi
check(Fraction(32, 45) < x85**2 and lhs_zf < tan43_lo,
      f"Zero-float rational proof 2*tan(th0)/sqrt(aq) <= {float(lhs_zf):.6f} < {float(tan43_lo):.6f} <= tan(4/3)")

# Check (iii) on q in (0, 1/4]: theta_0 = (4/3)*sqrt(aq)
# (a) 1 - w_0^2 = sin^2(theta_0) < (16/9)*aq = 32*q/(9*(1+q)) < q*(4-q)*(2-q)/(2+q) = 1 - w_req^2
poly_iii = sp.expand((4 - q_s) * (2 - q_s) * 9 * (1 + q_s) - 32 * (2 + q_s))
print("  Exact polynomial 9*(4-q)*(2-q)*(1+q) - 32*(2+q) =", poly_iii)
# Verify positive on [0, 1/4]: 8 - 14q - 45q^2 + 9q^3: at q <= 1/4, 14*q <= 3.5, 45*q^2 <= 45/16 = 2.8125, sum = 6.3125 < 8!
check(Fraction(8) - Fraction(14, 4) - Fraction(45, 16) > 0,
      "Zero-float proof sin^2((4/3)*sqrt(aq)) < 1 - w_req^2 on ALL q in (0, 1/4]")
# (b) 2*tan(theta_0)/sqrt(aq) < tan(4/3) on q in (0, 1/4]:
# Since theta_0 <= (4/3)*sqrt(2/5) < 0.85, 2*tan(theta_0)/sqrt(aq) = (8/3)*(tan(theta_0)/theta_0) <= (8/3)*(tan(0.85)/0.85) < 3.6 < 4 < tan(4/3)!
th0_max = mp.mpf(4) / 3 * mp.sqrt(mp.mpf(2) / 5)
lhs_iii = 2 * mp.tan(th0_max) / mp.sqrt(mp.mpf(2) / 5)
rhs_iii = mp.tan(mp.mpf(4) / 3)
check(lhs_iii < rhs_iii,
      f"Proof 2*tan(theta_0)/sqrt(aq) <= {mp.nstr(lhs_iii, 6)} < {mp.nstr(rhs_iii, 6)} = tan(4/3) on ALL q in (0, 1/4]")

# 3.3 Verify exact Nonconvex Branch-B strict monotonicity polynomial identity!
lam_v, w_v, q_v = sp.symbols("lam w q", positive=True)
P_branchB = 2 * (q_v + (1 - q_v) * lam_v**2)**2 - w_v**2 * (q_v * (1 + q_v) + lam_v**2 * (1 - q_v) * (2 + q_v))
P_branchB_factored = q_v * (1 - lam_v**2) * (2 * q_v + 3 * (1 - q_v) * lam_v**2) + (lam_v**2 - w_v**2) * (q_v * (1 + q_v) + lam_v**2 * (1 - q_v) * (2 + q_v))
check(sp.simplify(P_branchB - P_branchB_factored) == 0,
      "Exact positive-sum identity for Nonconvex Branch-B strict monotonicity dR/dL > 0 on ALL (0, 1/qt)")

# 3.4 High-precision finite-difference check of dR/dL(L_max^-) across Branch B, Split, and Branch A
# for BOTH Convex and Nonconvex across q in {0.01, 0.25, 0.5, 0.9, 0.99}!
print("  Checking exact dR/dL(L_max^-) formula vs 60-digit finite difference (h = 1e-18):")
fd_ok = True
h_fd = mp.mpf("1e-18")
for q_str in ["0.01", "0.25", "0.5", "0.9", "0.99"]:
    qv = mp.mpf(q_str)
    qt = qv / (1 - qv)
    Lmax = 1 / qt
    f0_max = mp.mpf("1") / (2 * qv)
    aq = 2 * qv / (1 + qv)

    # --- CONVEX ---
    psi_d = mp.findroot(lambda p: mp.sin(2 * p) / (2 * p) - (1 - qv) / (1 + qv), mp.mpf("0.5"))
    g_sp_cvx = 1 + mp.sin(psi_d)**2 / (2 * qt) - mp.cos(psi_d)**2
    g_crit_cvx = (2 * qv - 1 + mp.sqrt(1 + 4 * qv - 4 * qv**2)) / (2 * qv)

    def bisect_root(fn, a, b, iters=210):
        fa, fb = fn(a), fn(b)
        assert fa * fb <= 0, f"bad bracket fa={fa}, fb={fb}"
        for _ in range(iters):
            m = (a + b) / 2
            fm = fn(m)
            if fm == 0:
                return m
            if fa * fm <= 0:
                b, fb = m, fm
            else:
                a, fa = m, fm
        return (a + b) / 2

    def R_cvx_exact(gv, Lv):
        aL = mp.asin(min(mp.mpf(1), qt * Lv))
        sL, cL = mp.sin(aL), mp.cos(aL)
        f0 = mp.mpf("0.5") + sL**2 / (2 * qt)
        def xy(th):
            x = (mp.sin(th)**2 - sL**2) / (2 * qt)
            y = ((aL + sL * cL) - (th + mp.sin(th) * mp.cos(th))) / (2 * qt)
            return x, y
        def chi_f(th):
            x, y = xy(th)
            return (x + gv - 1) * mp.cos(th) + y * mp.sin(th)
        # Check if chi vanishes on (0, aL) (note chi(aL)=0 when aL=pi/2, so bracket below aL!)
        if chi_f(mp.mpf(0)) < 0:
            th_hi = aL * (1 - mp.mpf("1e-8"))
            while chi_f(th_hi) <= 0:
                th_hi = (th_hi + aL) / 2
            th_d = bisect_root(chi_f, mp.mpf(0), th_hi)
            xd, yd = xy(th_d)
            Rd = -(xd + gv - 1) * mp.sin(th_d) + yd * mp.cos(th_d)
            if Rd <= mp.sin(th_d):
                ud = Lv - mp.sin(th_d) / qt
                D = Rd + Lv - ud
                return (qv / 2) * D**2 / f0, "B", (D, mp.sin(th_d), Rd, th_d)
            th_lo_s = th_d
        else:
            th_lo_s = mp.mpf(0)
        # Branch A: solve (1 + x + gv - 1)*sin(th) - y*cos(th) = 0 on (th_lo_s, aL)
        def hp_f(th):
            x, y = xy(th)
            return (x + gv) * mp.sin(th) - y * mp.cos(th)
        th_s = bisect_root(hp_f, th_lo_s, aL)
        xs, ys = xy(th_s)
        E = mp.sin(th_s)**2 / (2 * qt) + mp.mpf("0.5") * ((xs + gv - 1)**2 + ys**2)
        return E / f0, "A", (chi_f(th_s), th_s)

    for tag, gv in [("B", 1 + (g_sp_cvx - 1) * mp.mpf("0.6")), ("S", g_sp_cvx), ("A", (g_sp_cvx + g_crit_cvx) / 2)]:
        R0, br0, info0 = R_cvx_exact(gv, Lmax)
        R1, _, _ = R_cvx_exact(gv, Lmax - h_fd)
        fd = (R0 - R1) / h_fd
        if tag == "B":
            D, wd, Rd, _ = info0
            pred = 2 * qv**3 * D * (wd - Rd)
            assert pred > 0
        elif tag == "S":
            pred = mp.mpf(0)
        else:
            chi_s, th_s = info0
            pred = -(chi_s / f0_max) * (mp.cos(th_s) + chi_s / (2 * f0_max))
            assert pred < 0
        err = abs(fd - pred)
        tol = mp.mpf("1e-7") * max(mp.mpf(1), abs(pred))
        if err > tol:
            print(f"    [CVX MISMATCH] q={q_str} {tag}: fd={mp.nstr(fd,12)} pred={mp.nstr(pred,12)} err={mp.nstr(err,6)}")
            fd_ok = False

    # --- NONCONVEX ---
    w_cut = mp.cos(mp.pi / 2 * mp.sqrt(aq))
    th_d = bisect_root(lambda th: th / mp.sqrt(aq) - mp.atan(2 * mp.tan(th) / mp.sqrt(aq)),
                       mp.mpf("0.01") * mp.pi / 2 * mp.sqrt(aq), mp.mpf("0.999999") * mp.pi / 2 * mp.sqrt(aq))
    w_d = mp.cos(th_d)
    g_sp_ncvx = mp.sqrt(4 + 2 / qt - (3 + 2 / qt) * w_d**2) - 1
    g_crit_ncvx = (1 + mp.sqrt((9 - 7 * qv) / (1 + qv))) / 2
    # Check exact formula agrees with 1 - x(u_d) + w_d*Tx(u_d)!
    u_d_max = (1 - w_d) / qt
    xd, yd, Txd, Tyd, _, _, _, _, _ = ncvx_curve_pt(qv, mp.mpf(1), u_d_max)
    assert abs(yd - w_d * Tyd) < mp.mpf("1e-45")
    assert abs(g_sp_ncvx - (1 - xd + w_d * Txd)) < mp.mpf("1e-45")

    def R_ncvx_exact(gv, Lv):
        lv = qt * Lv
        f0 = mp.mpf("0.5") + lv**2 / (2 * qt)
        A = 1 + lv**2 / (2 * qt)
        c = mp.sqrt(qt * (qt + mp.mpf("0.5")) / A)
        delta_c = mp.sqrt(aq) * mp.asin(min(mp.mpf(1), lv))
        s_cut = Lv - mp.sin(mp.asin(min(mp.mpf(1), c * Lv)) - delta_c) / c
        def chi_n(s):
            x, y, Tx, Ty, Nx, Ny, _, _, _ = ncvx_curve_pt(qv, lv, s)
            return (x + gv - 1) * Nx + y * Ny
        if chi_n(s_cut) < 0:
            s_lo_n = s_cut * mp.mpf("1e-10")
            while chi_n(s_lo_n) <= 0:
                s_lo_n /= 2
            ud = bisect_root(chi_n, s_lo_n, s_cut)
            x, y, Tx, Ty, _, _, _, _, _ = ncvx_curve_pt(qv, lv, ud)
            Rd = (x + gv - 1) * Tx + y * Ty
            w_u = qt * (Lv - ud)
            if Rd <= w_u:
                D = Rd + Lv - ud
                return (qv / 2) * D**2 / f0, "B", (D, w_u, Rd, ud)
            u_hi_s = ud
        else:
            u_hi_s = s_cut
        def hp_n(s):
            x, y, Tx, Ty, _, _, _, _, _ = ncvx_curve_pt(qv, lv, s)
            return -qt * (Lv - s) + (x + gv - 1) * Tx + y * Ty
        s_s = bisect_root(hp_n, mp.mpf(0), u_hi_s)
        x, y, Tx, Ty, Nx, Ny, R_s, dR_s, Rdal_s = ncvx_curve_pt(qv, lv, s_s)
        E = mp.mpf("0.5") * qt * (Lv - s_s)**2 + mp.mpf("0.5") * ((x + gv - 1)**2 + y**2)
        kap_s = (2 * qt + 1) / (R_s * Rdal_s)
        return E / f0, "A", ((x + gv - 1) * Nx + y * Ny, kap_s)

    for tag, gv in [("B", 1 + (g_sp_ncvx - 1) * mp.mpf("0.6")), ("S", g_sp_ncvx), ("A", (g_sp_ncvx + g_crit_ncvx) / 2)]:
        R0, br0, info0 = R_ncvx_exact(gv, Lmax)
        R1, _, _ = R_ncvx_exact(gv, Lmax - h_fd)
        fd = (R0 - R1) / h_fd
        if tag == "B":
            D, wd_v, Rd, _ = info0
            pred = 2 * qv**3 * D * (wd_v - Rd)
            assert pred > 0
        elif tag == "S":
            pred = mp.mpf(0)
        else:
            chi_s, kap_s = info0
            pred = -(chi_s / f0_max) * (qt / kap_s + chi_s / (2 * f0_max))
            assert pred < 0
        err = abs(fd - pred)
        tol = mp.mpf("1e-7") * max(mp.mpf(1), abs(pred))
        if err > tol:
            print(f"    [NCVX MISMATCH] q={q_str} {tag}: fd={mp.nstr(fd,12)} pred={mp.nstr(pred,12)} err={mp.nstr(err,6)}")
            fd_ok = False

check(fd_ok, "Exact boundary derivative dR/dL(L_max^-) verified across Branch B, Split, and Branch A for BOTH Convex & Nonconvex (5 q-values x 6 regimes = 30 checks)")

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

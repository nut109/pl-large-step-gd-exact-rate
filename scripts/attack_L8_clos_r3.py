import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys
import math
from fractions import Fraction
import sympy as sp
import mpmath as mp

mp.mp.dps = 50

FAILURES = []

def check(cond, msg):
    if not cond:
        print(f"[FAIL] {msg}")
        FAILURES.append(msg)
    else:
        print(f"[PASS] {msg}")

print("=" * 80)
print("SUITE 1: SYMBOLIC EXACT VERIFICATION (SYMPY + EXACT FRACTIONS)")
print("=" * 80)

# 1.1 Check Part 1.1 & 1.3 symbolic identities
t, u, p, q0, qt_s, q_s, w_s, lam_s, a_s, tw_s, s_s, th_s = sp.symbols(
    't u p q0 qt q w lam a tw s th', positive=True
)

# Check A^2 cos^2(theta) - B^2 == p^3
A_expr = p + 4 * q0
B_sq = q0 * (3 * p + 4 * q0) ** 2
cos_th_sq = p + q0
id_W = sp.simplify(A_expr**2 * cos_th_sq - B_sq - p**3)
check(id_W == 0, f"Part 1.3 Step A: A^2 cos^2(theta) - B^2 - p^3 == 0 (got {id_W})")

# Check X(u) and D'(u) factorization
cos_th = sp.sqrt(1 - t**2 * sp.sin(u)**2)
sin_th = t * sp.sin(u)
X_u = (1 - t**2) / (2 * qt_s) * (1 / (1 + t**2) - sp.sin(u)**2)
X_u_alt = (sp.cos(u)**2 - t**2 * cos_th**2) / (2 * qt_s * (1 + t**2))
check(sp.simplify(X_u - X_u_alt) == 0, "Part 1.3 Eq. (1.9): X(u) alternate form")

# Check Eq. (1.11) chi_cvx(s_F) lower bound algebra
rhs_111 = (1 - t**2) * (1 / (1 + t**2) - sp.sin(u)**2) * cos_th + (1 - t**2) / (1 + t**2) * (sp.sin(u) * sp.cos(u) + sin_th * cos_th) * sin_th
target_111 = (1 - t**2) / (1 + t**2) * sp.cos(u) * (sp.cos(u) * cos_th + t * sp.sin(u)**2)
check(sp.simplify(rhs_111 - target_111) == 0, "Part 1.3 Eq. (1.11): chi_cvx(s_F) exact reduction")

# Check W'(u) symbolic derivative
# 2*qt*W(u) = (u - arcsin(t*sin(u))) + 2*t^2/(1+t^2)*sin(u)*cos(u) - 2/(1+t^2)*t*sin(u)*sqrt(1 - t^2*sin^2(u))
W2qt = (u - sp.asin(t * sp.sin(u))) + 2 * t**2 / (1 + t**2) * sp.sin(u) * sp.cos(u) - 2 / (1 + t**2) * t * sp.sin(u) * cos_th
W2qt_diff = sp.diff(W2qt, u)
A_u = (1 - t**2) + 4 * t**2 * sp.cos(u)**2
B_u = -t * sp.cos(u) * (3 * (1 - t**2) + 4 * t**2 * sp.cos(u)**2)
W2qt_target = (A_u * cos_th + B_u) / ((1 + t**2) * cos_th)
check(sp.simplify(W2qt_diff - W2qt_target) == 0, "Part 1.3 Step A: 2*qt*W'(u) exact formula")

# 1.2 Check Part 1.4 exact power series (q -> 0+ and q = 1 - eps -> 1-)
q_sym = sp.Symbol('q')
# (1 - q) * d * (1 + tan(d)) - q * (1 - tan(d)) = 0
d1, d2, d3, d4, d5 = sp.symbols('d1 d2 d3 d4 d5')
d_ser = d1*q_sym + d2*q_sym**2 + d3*q_sym**3 + d4*q_sym**4 + d5*q_sym**5
tan_d_ser = sp.series(sp.tan(d_ser), q_sym, 0, 6).removeO()
F_ser = sp.expand((1 - q_sym) * d_ser * (1 + tan_d_ser) - q_sym * (1 - tan_d_ser))
eqs = [sp.Poly(F_ser, q_sym).nth(k) for k in range(1, 6)]
sol_d = sp.solve(eqs, [d1, d2, d3, d4, d5], dict=True)[0]
d_exact = d_ser.subs(sol_d)
check(d_exact - (q_sym - q_sym**2 + 3*q_sym**3 - sp.Rational(29, 3)*q_sym**4 + sol_d[d5]*q_sym**5) == 0,
      f"Part 1.4: delta(q) series = {d_exact}")
tan_d_exact = sp.series(sp.tan(d_exact), q_sym, 0, 5).removeO()
check(tan_d_exact == q_sym - q_sym**2 + sp.Rational(10, 3)*q_sym**3 - sp.Rational(32, 3)*q_sym**4,
      f"Part 1.4: tan(delta) series = {tan_d_exact}")
tan_a_exact = sp.series((1 - tan_d_exact) / (1 + tan_d_exact), q_sym, 0, 4).removeO()
check(tan_a_exact == 1 - 2*q_sym + 4*q_sym**2 - sp.Rational(38, 3)*q_sym**3,
      f"Part 1.4: tan(alpha) series = {tan_a_exact}")
rho_cvx_ser = sp.series(tan_a_exact**2, q_sym, 0, 4).removeO()
check(rho_cvx_ser == 1 - 4*q_sym + 12*q_sym**2 - sp.Rational(124, 3)*q_sym**3,
      f"Part 1.4: rho_CVX*(q) series = {rho_cvx_ser}")
gam_cvx_ser = sp.series(1 + (1 - q_sym) / (2 * q_sym) * sp.sin(2 * d_exact), q_sym, 0, 4).removeO()
check(gam_cvx_ser == 2 - 2*q_sym + sp.Rational(10, 3)*q_sym**2 - 10*q_sym**3,
      f"Part 1.4: gamma_CVX*(q) series = {gam_cvx_ser}")

# q = 1 - eps -> 1-
eps = sp.Symbol('eps')
a1, a2, a3, a4, a5, a6 = sp.symbols('a1 a2 a3 a4 a5 a6')
ta_ser = a1*eps + a2*eps**2 + a3*eps**3 + a4*eps**4 + a5*eps**5 + a6*eps**6
# tan(alpha) = (pi/4)*eps + eps*(tan(alpha) - atan(tan(alpha)))
atan_ta = sp.series(sp.atan(ta_ser), eps, 0, 7).removeO()
H_ser = sp.expand(ta_ser - sp.pi/4 * eps - eps * (ta_ser - atan_ta))
eqs_e = [sp.Poly(H_ser, eps).nth(k) for k in range(1, 7)]
sol_a = sp.solve(eqs_e, [a1, a2, a3, a4, a5, a6], dict=True)[0]
ta_exact = ta_ser.subs(sol_a)
target_ta = sp.pi/4*eps + sp.pi**3/192*eps**4 - sp.pi**5/5120*eps**6
check(sp.simplify(ta_exact - target_ta) == 0, f"Part 1.4: tan(alpha)(eps) series = {ta_exact}")
ratio_eps = sp.series(4 * ta_exact**2 / eps**2, eps, 0, 6).removeO()
target_ratio_eps = sp.pi**2/4 + sp.pi**4/96*eps**3 - sp.pi**6/2560*eps**5
check(sp.simplify(ratio_eps - target_ratio_eps) == 0, f"Part 1.4: rho_CVX*(1-eps)/(eps/2)^2 = {ratio_eps}")

# 1.3 Part 2.1 exact rational arithmetic (ZERO floats)
u_lo = Fraction(14, 5)
u_hi = Fraction(29, 10)
pi_lo = Fraction(31415, 10000)
pi_hi = Fraction(22, 7)

x_lo = Fraction(1, 1) / u_lo  # 5/14
phi_lo_ub = u_lo / 2 - Fraction(3, 2) / u_lo + 2 * (x_lo - x_lo**3 / 3 + x_lo**5 / 5) - pi_lo / 2
check(phi_lo_ub == Fraction(-4078793, 201684000) and phi_lo_ub < 0,
      f"Part 2.1: phi(14/5) upper bound == -4078793/201684000 (got {phi_lo_ub})")

x_hi = Fraction(1, 1) / u_hi  # 10/29
phi_hi_lb = u_hi / 2 - Fraction(3, 2) / u_hi + 2 * (x_hi - x_hi**3 / 3) - pi_hi / 2
check(phi_hi_lb == Fraction(242261, 10243380) and phi_hi_lb > 0,
      f"Part 2.1: phi(29/10) lower bound == 242261/10243380 (got {phi_hi_lb})")

a_lo = u_lo**2
a_hi = u_hi**2
c_lo = (a_lo - 3) * (a_lo + 1) / (2 * a_lo)
c_hi = (a_hi - 3) * (a_hi + 1) / (2 * a_hi)
check(c_lo == Fraction(26741, 9800) and Fraction(8, 3) < c_lo,
      f"Part 2.1: c_NCVX lower bound == 26741/9800 > 8/3 (got {c_lo})")
check(c_hi == Fraction(509081, 168200) and c_hi < Fraction(303, 100),
      f"Part 2.1: c_NCVX upper bound == 509081/168200 < 303/100 (got {c_hi})")

# Part 2.4 G_reg1(0) rational lower bound
g0_lb = Fraction(5, 2) - Fraction(22, 7) + 2 * (Fraction(2, 5) - Fraction(2, 5)**3 / 3)
check(g0_lb == Fraction(601, 5250) and g0_lb > Fraction(1, 10),
      f"Part 2.4: G_reg1(0) rational lower bound == 601/5250 > 1/10 (got {g0_lb})")

# 1.4 Part 2.4 & 2.5 symbolic identities
id_214 = sp.expand((a_s * (1 + tw_s) - 2)**2 - 4 * tw_s * (a_s * (1 + tw_s) - 1) - (
    (a_s - 2)**2 + (2 * a_s * (a_s - 4) + 4) * tw_s + a_s * (a_s - 4) * tw_s**2
))
check(id_214 == 0, f"Part 2.4 Eq. (2.14) polynomial identity (got {id_214})")

id_M = sp.expand((3 * tw_s + 1)**2 * (a_s * (tw_s + 1) - 1) - tw_s * (a_s * tw_s + a_s - 2)**2 - (
    a_s * (9 - a_s) * tw_s**3 + (9 - a_s) * (2 * a_s - 1) * tw_s**2 + (10 - a_s) * (a_s - 1) * tw_s + (a_s - 1)
))
check(id_M == 0, f"Part 2.4 M'(w1) cubic identity (got {id_M})")

# Check Part 2.4 Eq. (2.13) identity from L5 Eq. (2.4)
gam_s, L_s = sp.symbols('gam L', positive=True)
f0_s = sp.Rational(1, 2) + q_s / (2 * (1 - q_s)) * L_s**2
D_ncvx = (1 + q_s) * gam_s + 1 - q_s
P_ncvx = (1 + q_s) * gam_s**2 - (1 + q_s) * gam_s - 2 * (1 - q_s)
lhs_213 = (1 - (gam_s - 1)**2) * f0_s + gam_s * q_s * L_s**2 / (2 * (1 - q_s) * D_ncvx) * P_ncvx
rhs_213 = gam_s * (2 - gam_s) / 2 + gam_s**2 * q_s / D_ncvx * (q_s / (1 - q_s)) * L_s**2
check(sp.simplify(lhs_213 - rhs_213) == 0, "Part 2.4 Eq. (2.13) algebraic identity")

# Check Part 2.5 H_1(2, 1/z) expansion as z -> 0+
z = sp.Symbol('z', positive=True)
u_z = sp.sqrt(9 / z**2 + 8)
# Delta(2, 1/z) = u_z - 1/z - (atan(u_z) - atan(1/z)) = u_z - 1/z - (atan(z) - atan(1/u_z))
Delta_z = u_z - 1 / z - (sp.atan(z) - sp.atan(1 / u_z))
H1_2_ser = sp.series(8 * (1 + 1 / z**2) - 2 * Delta_z**2, z, 0, 5).removeO()
H1_2_diff = sp.simplify(H1_2_ser - (sp.Rational(8, 3) + sp.Rational(8, 81) * z**2))
check(sp.series(H1_2_diff, z, 0, 4).removeO() == 0,
      f"Part 2.5: H_1(2, 1/z) series = {H1_2_ser}")

# Check Part 2.6 Psi'(theta)
Psi_th = sp.cos(th_s)**4 + (th_s + sp.sin(th_s) * sp.cos(th_s))**2
check(sp.simplify(sp.diff(Psi_th, th_s) - 4 * th_s * sp.cos(th_s)**2) == 0,
      "Part 2.6: Psi'(theta) == 4*theta*cos^2(theta)")

# 1.5 Part 3.1 symbolic checks (CRITICAL: check h_sp'(theta), F1''(s), F2''(s)!)
sq = sp.Symbol('sq', positive=True)
h_sp = th_s / sq - sp.atan(2 * sp.tan(th_s) / sq)
h_sp_diff = sp.simplify(sp.diff(h_sp, th_s))
h_sp_cand = (2 * sp.tan(th_s)**2 - (2 - sq**2)) / (sq * (sq**2 + 4 * sp.tan(th_s)**2))
h_sp_true = (2 * (2 - sq**2) * sp.tan(th_s)**2 - sq**2) / (sq * (sq**2 + 4 * sp.tan(th_s)**2))
diff_cand = sp.simplify(h_sp_diff - h_sp_cand)
diff_true = sp.simplify(h_sp_diff - h_sp_true)
print(f"  [AUDIT] h_sp'(theta) true       = {h_sp_diff}")
print(f"  [AUDIT] h_sp_diff - candidate   = {diff_cand}")
print(f"  [AUDIT] h_sp_diff - corrected   = {diff_true}")
check(diff_cand == 0, f"Part 3.1 CANDIDATE h_sp'(theta) formula (EXPECTED FAIL! diff = {diff_cand})")
check(diff_true == 0, "Part 3.1 CORRECTED h_sp'(theta) formula")

# Check F1''(s) and F2''(s)
s_01 = sp.Symbol('s', positive=True)
# Note assume s in (0, 1) -> substitute s = sin(x) or simplify directly with positive sqrt(1-s^2)
F1 = sp.atan(sp.sqrt(3) * s_01 / (2 * sp.sqrt(1 - s_01**2))) - s_01 * sp.atan(sp.sqrt(3) / sp.sqrt(1 - s_01**2))
F1_dd = sp.simplify(sp.diff(F1, s_01, 2))
F1_dd_cand = 3 * sp.sqrt(3) * s_01**3 / ((1 - s_01**2)**sp.Rational(3, 2) * (4 - s_01**2)**2)
check(sp.simplify(F1_dd - F1_dd_cand) == 0, f"Part 3.1: F1''(s) exact formula (got {F1_dd})")

F2 = sp.acos(1 - s_01**2) - s_01 * sp.atan(2 * sp.sqrt(2 - s_01**2) / (1 - s_01**2))
F2_dd = sp.simplify(sp.diff(F2, s_01, 2))
F2_dd_cand = -2 * s_01 * (9 - 2 * s_01**2 - s_01**4) / ((2 - s_01**2)**sp.Rational(3, 2) * (3 - s_01**2)**2)
# Evaluate numerically at 5 points to avoid branch-cut confusion in sympy simplify
x_test = sp.Rational(1, 2)
err_F2 = sp.simplify((F2_dd - F2_dd_cand).subs(s_01, x_test))
# Also exact algebraic simplification via s = sqrt(1 - y)
y_pos = sp.Symbol('y', positive=True) # y = 1 - s^2 in (0, 1)
F2_y = sp.simplify((F2_dd - F2_dd_cand).subs(s_01, sp.sqrt(1 - y_pos)))
check(F2_y == 0 and err_F2 == 0, f"Part 3.1: F2''(s) exact formula (diff at 1/2: {err_F2}, symbolic: {F2_y})")

# Check Part 3.1 algebraic identity for gamma_split^{NCVX} < 2/(1+q)
id_31 = sp.simplify((2 + w_s)**2 - (4 + 2*(1 - q_s)/q_s - (3 + 2*(1 - q_s)/q_s) * w_s**2) - 2*(w_s + 1)/q_s * ((1 + q_s)*w_s - (1 - q_s)))
check(id_31 == 0, f"Part 3.1: gamma_split^{{NCVX}} < 2/(1+q) algebraic identity (got {id_31})")

# 1.6 Part 3.2 & 3.4 symbolic identities
qt_q = q_s / (1 - q_s)
L_lam = lam_s / qt_q
s_lam_w = (lam_s - w_s) / qt_q
A_ncvx = 1 + qt_q / 2 * L_lam**2
Rbar_sq = 4 + 2 * (lam_s**2 - w_s**2) / qt_q
lhs_38_rat = 1 + 4 * w_s * (lam_s - w_s) / Rbar_sq - (1 + qt_q / 2 * L_lam * s_lam_w) / A_ncvx * (Rbar_sq - 4 * w_s**2) / Rbar_sq
rhs_38_rat = lam_s * w_s * (1 + q_s) / (2 * q_s + (1 - q_s) * lam_s**2)
check(sp.simplify(lhs_38_rat - rhs_38_rat) == 0, "Part 3.2 Eq. (3.8): rational part identity")

# Check Part 3.4 T_rad^2 - T_lin^2 identity
f0_lam = (q_s + (1 - q_s) * lam_s**2) / (2 * q_s)
T_lin = lam_s * w_s * (1 - lam_s**2) * (1 - q_s) / (2 * q_s + (1 - q_s) * lam_s**2)
T_rad_sq = (2 * f0_lam)**2 * (Rbar_sq - 4 * w_s**2) * (1 - lam_s**2) / (4 * A_ncvx**2)
target_34 = (1 - lam_s**2) / (q_s * (2 * q_s + (1 - q_s) * lam_s**2)) * (
    q_s * (1 - lam_s**2) * (2 * q_s + 3 * (1 - q_s) * lam_s**2)
    + (lam_s**2 - w_s**2) * (q_s * (1 + q_s) + lam_s**2 * (1 - q_s) * (2 + q_s))
)
check(sp.simplify(T_rad_sq - T_lin**2 - target_34) == 0, "Part 3.4: T_rad^2 - T_lin^2 positive-sum identity")

# Check Part 3.2 Eq. (3.10) N dot partial_L z_bar at L = L_max
Rbar_sq_max = 2 * (2 * qt_s + 1 - w_s**2) / qt_s
lhs_310 = 2 * (1 - w_s) + 2 * w_s * (2 * qt_s + 1 - w_s) / (2 * qt_s + 1)
rhs_310 = qt_s * Rbar_sq_max / (2 * qt_s + 1)
check(sp.simplify(lhs_310 - rhs_310) == 0, "Part 3.2 Eq. (3.10): boundary normal projection identity")


print("\n" + "=" * 80)
print("SUITE 2: 50-DPS MPMATH ATTACK ON PART 1 (CONVEX OPTIMAL STEPSIZE)")
print("=" * 80)

def solve_alpha_cvx(q):
    qt = q / (1 - q)
    f = lambda a: mp.pi / 4 - a - qt * mp.tan(a)
    # bisection on (0, pi/4)
    lo, hi = mp.mpf(0), mp.pi / 4
    for _ in range(180):
        mid = (lo + hi) / 2
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2

def cvx_curve(q, L, s):
    qt = q / (1 - q)
    aL = mp.asin(min(mp.mpf(1), qt * L))
    th = mp.asin(min(mp.mpf(1), max(mp.mpf(0), qt * (L - s))))
    xb = -qt * L * s + qt / 2 * s**2
    yb = ((aL + mp.sin(aL) * mp.cos(aL)) - (th + mp.sin(th) * mp.cos(th))) / (2 * qt)
    Tx, Ty = -mp.sin(th), mp.cos(th)
    Nx, Ny = mp.cos(th), mp.sin(th)
    return xb, yb, Tx, Ty, Nx, Ny, th

def R_cvx_exact(gam, q, L):
    if L == 0:
        return (gam - 1)**2, "A0", mp.mpf(0), mp.mpf(0)
    qt = q / (1 - q)
    f0 = mp.mpf('0.5') + qt / 2 * L**2
    def chi(s):
        xb, yb, Tx, Ty, Nx, Ny, _ = cvx_curve(q, L, s)
        return (xb + gam - 1) * Nx + yb * Ny
    def p_fn(s):
        xb, yb, Tx, Ty, Nx, Ny, _ = cvx_curve(q, L, s)
        return (xb + gam - 1) * Tx + yb * Ty
    def hp(s):
        return -qt * (L - s) + p_fn(s)
    def h_fn(s):
        xb, yb, _, _, _, _, _ = cvx_curve(q, L, s)
        return qt / 2 * (L - s)**2 + mp.mpf('0.5') * ((xb + gam - 1)**2 + yb**2)

    # Check if u_d in (0, L) exists: chi(L) < 0
    chi_L = chi(L)
    if chi_L < 0:
        # find root u_d in (0, L)
        # find small delta where chi > 0
        lo = L * mp.mpf('1e-12')
        while chi(lo) <= 0:
            lo /= 10
        hi = L
        for _ in range(180):
            mid = (lo + hi) / 2
            if chi(mid) > 0:
                lo = mid
            else:
                hi = mid
        ud = (lo + hi) / 2
        Rd = p_fn(ud)
        if Rd <= qt * (L - ud):
            E = q / 2 * (Rd + L - ud)**2
            return E / f0, "B", ud, Rd
        u_max = ud
    else:
        u_max = L

    # Branch A: unique root of hp in (0, u_max)
    lo, hi = mp.mpf(0), u_max
    for _ in range(180):
        mid = (lo + hi) / 2
        if hp(mid) < 0:
            lo = mid
        else:
            hi = mid
    s_star = (lo + hi) / 2
    return h_fn(s_star) / f0, "A", s_star, chi(s_star)

q_grid_cvx = [mp.mpf(s) for s in ['1e-6', '1e-4', '0.01', '0.05', '0.25', '0.5', '0.75', '0.95', '0.999', '0.999999']]
max_cvx_excess = mp.mpf('-1')
min_cvx_chi_sF = mp.mpf('1e9')
max_saddle_viol = mp.mpf('-1')

for q in q_grid_cvx:
    qt = q / (1 - q)
    Lmax = 1 / qt
    al = solve_alpha_cvx(q)
    t_val = mp.tan(al)
    rho_star = t_val**2
    gam_star = 1 + mp.cos(2 * al) / (2 * qt)
    L_star = mp.cos(al) / qt
    gam_crit_cvx = (2 * q - 1 + mp.sqrt(1 + 4 * q - 4 * q**2)) / (2 * q)
    gam_c = 2 / (1 + q)

    check(1 < gam_c < gam_star < 1 + t_val < 2 - q and gam_star < gam_crit_cvx,
          f"Part 1 ordering at q={mp.nstr(q, 6)}")

    # Check E_arc(L, s_F(L)) / f0(L) <= tan^2(alpha) and chi(s_F) > 0 across L
    for frac in [mp.mpf('1e-5'), mp.mpf('0.01'), mp.mpf('0.2'), mp.mpf('0.5'), mp.cos(al), mp.mpf('0.9'), mp.mpf('0.999'), mp.mpf('1')]:
        L = frac * Lmax
        sF = (1 - t_val) * L
        xb, yb, Tx, Ty, Nx, Ny, _ = cvx_curve(q, L, sF)
        f0 = mp.mpf('0.5') + qt / 2 * L**2
        E_arc = qt / 2 * (L - sF)**2 + mp.mpf('0.5') * ((xb + gam_star - 1)**2 + yb**2)
        excess = E_arc / f0 - rho_star
        if excess > max_cvx_excess:
            max_cvx_excess = excess
        chi_val = (xb + gam_star - 1) * Nx + yb * Ny
        if chi_val < min_cvx_chi_sF:
            min_cvx_chi_sF = chi_val
        R_val, _, _, _ = R_cvx_exact(gam_star, q, L)
        check(R_val <= rho_star + mp.mpf('1e-40'), f"R^CVX(gam*, q={mp.nstr(q,4)}, lam={mp.nstr(frac,4)}) <= tan^2(a)")

    # Check saddle-point lower bound (1.6) directly by minimizing Q_gamma(v) over K_* boundary & interior!
    f0_star = mp.mpf('0.5') + qt / 2 * L_star**2
    coeff_lb = mp.cos(al)**2 / (1 + mp.cos(al)**2 / qt)
    # Sample gam in [1, 2) including gam >= 2 - q!
    gam_samples = [mp.mpf('1'), gam_c, gam_star, (gam_star + 2 - q) / 2, 2 - q, 2 - q / 2, mp.mpf('1.999999') if q > mp.mpf('1e-5') else 2 - q/10]
    for gam in gam_samples:
        # Since Q_gamma is strictly convex quadratic with unconstrained min at (-(gam), 0),
        # min over K_* = conv(z_bar([0, L*])) is attained either at unconstrained min (if in K_*, note y=0 -> only 0) or on boundary (curve or chord).
        # Evaluate min over curve s in [0, L*] and chord t in [0, 1].
        # Unconstrained min is (-gam, 0) which has x < 0, y = 0 -> NOT in K_* (since K_* cap {y=0} = {(0,0)}).
        # Check curve via fine grid + golden section around minimum
        def Q_curve(s):
            xb, yb, _, _, _, _, _ = cvx_curve(q, L_star, s)
            return qt / 2 * L_star**2 + xb + mp.mpf('0.5') * ((xb + gam - 1)**2 + yb**2)
        p_end_x, p_end_y, _, _, _, _, _ = cvx_curve(q, L_star, L_star)
        def Q_chord(lam):
            vx, vy = lam * p_end_x, lam * p_end_y
            return qt / 2 * L_star**2 + vx + mp.mpf('0.5') * ((vx + gam - 1)**2 + vy**2)

        # Minimize Q_curve on [0, L_star] using convexity/derivative
        # Q_curve'(s) = (-sin(th)) + (xb + gam - 1)(-sin(th)) + yb cos(th) = (xb + gam)(-sin(th)) + yb cos(th)
        def dQ_curve(s):
            xb, yb, Tx, Ty, _, _, _ = cvx_curve(q, L_star, s)
            return (xb + gam) * Tx + yb * Ty
        if dQ_curve(mp.mpf(0)) >= 0:
            min_Qc = Q_curve(mp.mpf(0))
        elif dQ_curve(L_star) <= 0:
            min_Qc = Q_curve(L_star)
        else:
            lo, hi = mp.mpf(0), L_star
            for _ in range(180):
                mid = (lo + hi) / 2
                if dQ_curve(mid) < 0:
                    lo = mid
                else:
                    hi = mid
            min_Qc = Q_curve((lo + hi) / 2)
        # Min on chord: quadratic in lam in [0, 1]
        # Q_chord'(lam) = p_end_x + (lam p_end_x + gam - 1) p_end_x + lam p_end_y^2 = gam*p_end_x + lam*(p_end_x^2 + p_end_y^2)
        lam_opt = max(mp.mpf(0), min(mp.mpf(1), -gam * p_end_x / (p_end_x**2 + p_end_y**2)))
        min_Q = min(min_Qc, Q_chord(lam_opt))
        lb_16 = rho_star + coeff_lb * (gam - gam_star)**2
        viol = lb_16 - min_Q / f0_star
        if viol > max_saddle_viol:
            max_saddle_viol = viol

check(max_cvx_excess <= mp.mpf('1e-40'), f"Part 1.3 max(E_arc/f0 - tan^2(a)) = {mp.nstr(max_cvx_excess, 8)}")
check(min_cvx_chi_sF > 0, f"Part 1.3 min chi_cvx(s_F) = {mp.nstr(min_cvx_chi_sF, 8)}")
check(max_saddle_viol <= mp.mpf('1e-40'), f"Part 1.2 max violation of Eq. (1.6) across all gamma in [1,2) = {mp.nstr(max_saddle_viol, 8)}")


print("\n" + "=" * 80)
print("SUITE 3: 50-DPS MPMATH ATTACK ON PART 2 (NONCONVEX SPEED LIMIT, CUSP 8/3, PI^2/4)")
print("=" * 80)

# Solve u*
phi_u = lambda u: u / 2 - mp.mpf(3) / (2 * u) - 2 * mp.atan(u) + mp.pi / 2
lo, hi = mp.mpf('2.8'), mp.mpf('2.9')
for _ in range(180):
    mid = (lo + hi) / 2
    if phi_u(mid) < 0:
        lo = mid
    else:
        hi = mid
u_star = (lo + hi) / 2
c_ncvx = (u_star**2 - 3) * (u_star**2 + 1) / (2 * u_star**2)
gam_star_ncvx = u_star - 1
lam_star_ncvx = u_star / mp.sqrt(1 + u_star**2)
print(f"  u*       = {mp.nstr(u_star, 25)}")
print(f"  gamma*   = {mp.nstr(gam_star_ncvx, 25)}")
print(f"  c_NCVX   = {mp.nstr(c_ncvx, 25)}")
check(mp.mpf(26741) / 9800 < c_ncvx < mp.mpf(509081) / 168200, "Part 2.1 exact rational bracket contains c_NCVX")

def ncvx_curve(q, L, s):
    qt = q / (1 - q)
    aq = 2 * q / (1 + q)
    sq = mp.sqrt(aq)
    A = 1 + qt / 2 * L**2
    c = mp.sqrt(qt * (qt + mp.mpf('0.5')) / A)
    tau = L - s
    Rbar = 2 * mp.sqrt(1 + qt * s * (L - s / 2))
    Rbar_p = 2 * qt * tau / Rbar
    # Singularity-free G(u)
    def G0(u):
        u = min(mp.mpf(1), max(mp.mpf(0), u))
        return mp.asin(u) / sq - mp.atan2(sq * u, mp.sqrt(max(mp.mpf(0), 1 - u**2)))
    uL = min(mp.mpf(1), c * L)
    ut = min(mp.mpf(1), c * tau)
    abar = G0(uL) - G0(ut)
    Theta = (mp.asin(uL) - mp.asin(ut)) / sq - mp.asin(min(mp.mpf(1), qt * L))
    Tx, Ty = mp.sin(Theta), mp.cos(Theta)
    Nx, Ny = mp.cos(Theta), -mp.sin(Theta)
    xb = 2 - Rbar * mp.cos(abar)
    yb = Rbar * mp.sin(abar)
    one_m_Rp2 = max(mp.mpf(0), 1 - Rbar_p**2)
    kap = (2 * qt + 1) / (Rbar * mp.sqrt(one_m_Rp2)) if one_m_Rp2 > 0 else mp.inf
    return xb, yb, Tx, Ty, Nx, Ny, Rbar, Rbar_p, abar, Theta, kap

def s_cut_ncvx(q, L):
    qt = q / (1 - q)
    aq = 2 * q / (1 + q)
    sq = mp.sqrt(aq)
    A = 1 + qt / 2 * L**2
    c = mp.sqrt(qt * (qt + mp.mpf('0.5')) / A)
    uL = min(mp.mpf(1), c * L)
    delta = sq * mp.asin(min(mp.mpf(1), qt * L))
    return L - mp.sin(mp.asin(uL) - delta) / c

def R_ncvx_exact(gam, q, L):
    if L == 0:
        return (gam - 1)**2, "A0", mp.mpf(0), mp.mpf(0)
    qt = q / (1 - q)
    f0 = mp.mpf('0.5') + qt / 2 * L**2
    sc = s_cut_ncvx(q, L)
    def chi(s):
        xb, yb, Tx, Ty, Nx, Ny, *_ = ncvx_curve(q, L, s)
        return (xb + gam - 1) * Nx + yb * Ny
    def p_fn(s):
        xb, yb, Tx, Ty, Nx, Ny, *_ = ncvx_curve(q, L, s)
        return (xb + gam - 1) * Tx + yb * Ty
    def hp(s):
        return -qt * (L - s) + p_fn(s)
    def h_fn(s):
        xb, yb, *_ = ncvx_curve(q, L, s)
        return qt / 2 * (L - s)**2 + mp.mpf('0.5') * ((xb + gam - 1)**2 + yb**2)

    chi_sc = chi(sc)
    if chi_sc < 0:
        lo = sc * mp.mpf('1e-12')
        while chi(lo) <= 0:
            lo /= 10
        hi = sc
        for _ in range(180):
            mid = (lo + hi) / 2
            if chi(mid) > 0:
                lo = mid
            else:
                hi = mid
        ud = (lo + hi) / 2
        Rd = p_fn(ud)
        if Rd <= qt * (L - ud):
            E = q / 2 * (Rd + L - ud)**2
            return E / f0, "B", ud, Rd
        u_max = ud
    else:
        u_max = sc

    lo, hi = mp.mpf(0), u_max
    for _ in range(180):
        mid = (lo + hi) / 2
        if hp(mid) < 0:
            lo = mid
        else:
            hi = mid
    s_star = (lo + hi) / 2
    return h_fn(s_star) / f0, "A", s_star, chi(s_star)

# 3.1 Test uniform O(q) convergence at the corner lambda=1, small s!
max_theta_ratio = mp.mpf(0)
for q in [mp.mpf('1e-3'), mp.mpf('1e-5'), mp.mpf('1e-7')]:
    qt = q / (1 - q)
    L = 1 / qt # lambda = 1
    for s in [mp.mpf(0), q**2, q, mp.sqrt(q), mp.mpf('0.5'), mp.mpf('2')]:
        xb, yb, Tx, Ty, Nx, Ny, Rb, Rbp, ab, Th, _ = ncvx_curve(q, L, s)
        # q = 0 limit at lambda = 1 (w1 = 0): v = sqrt(s), alpha0 = v - atan(v), phi0 = v, Theta0 = v - pi/2
        v0 = mp.sqrt(s)
        Th0 = v0 - mp.pi / 2
        ratio = abs(Th - Th0) / q
        if ratio > max_theta_ratio:
            max_theta_ratio = ratio
print(f"  Max |Theta_q - Theta_0|/q at lambda=1 across s in [0, q^2, q, sqrt(q), 0.5, 2]: {mp.nstr(max_theta_ratio, 8)}")
check(max_theta_ratio < mp.mpf('20'), "Part 2.2 uniform O(q) convergence of Theta_q at lambda=1, s -> 0+")

# 3.2 Test universal speed limit c_NCVX (both achievability at gamma* and optimality over gamma in (1, 2-q))
for q in [mp.mpf('1e-2'), mp.mpf('1e-3'), mp.mpf('1e-4')]:
    qt = q / (1 - q)
    Lmax = 1 / qt
    # Sweep lambda in [0, 1] at gamma*
    min_slope_at_gstar = mp.mpf('1e9')
    for lam in [mp.mpf(0), mp.mpf('0.05'), mp.mpf('0.15'), mp.mpf('0.2'), mp.mpf('0.5'), mp.mpf('0.8'), lam_star_ncvx, mp.mpf('0.98'), mp.mpf('1')]:
        Rval, br, _, _ = R_ncvx_exact(gam_star_ncvx, q, lam * Lmax)
        slope = (1 - Rval) / q
        if slope < min_slope_at_gstar:
            min_slope_at_gstar = slope
    print(f"  q={mp.nstr(q,4)}: inf_L (1 - R(gamma*, q, L))/q = {mp.nstr(min_slope_at_gstar, 10)} vs c_NCVX = {mp.nstr(c_ncvx, 10)}")
    check(abs(min_slope_at_gstar - c_ncvx) < 20 * q, f"Part 2(a) achievability at gamma*, q={mp.nstr(q,4)}")

    # Try to BEAT c_NCVX with other gamma in (1, 2-q) by testing gamma = gamma* +/- delta at L = L*(q)
    for g_test in [mp.mpf('1.2'), mp.mpf('1.5'), mp.mpf('1.75'), gam_star_ncvx - mp.mpf('0.05'), gam_star_ncvx + mp.mpf('0.05'), 2 / (1 + q)]:
        if g_test >= 2 - q:
            continue
        # Evaluate at L_star_q (must have slope <= c_NCVX + O(q))
        Rval_Ls, _, _, _ = R_ncvx_exact(g_test, q, lam_star_ncvx * Lmax)
        slope_Ls = (1 - Rval_Ls) / q
        check(slope_Ls <= c_ncvx + 50 * q, f"Part 2(a) no gamma={mp.nstr(g_test,5)} beats c_NCVX at q={mp.nstr(q,4)} (slope={mp.nstr(slope_Ls,8)})")

# 3.3 Test cusp 8/3 limit at gamma_c(q) = 2/(1+q)
for q in [mp.mpf('1e-2'), mp.mpf('1e-3'), mp.mpf('1e-4')]:
    qt = q / (1 - q)
    Lmax = 1 / qt
    gc = 2 / (1 + q)
    lb_nonasymp = 8 / ((1 + q)**2 * (3 - q))
    min_slope_c = mp.mpf('1e9')
    for lam in [mp.mpf(0), mp.mpf('0.01'), mp.mpf('0.05'), mp.mpf('0.1'), mp.mpf('0.2'), mp.mpf('0.5'), mp.mpf('0.9'), mp.mpf('1')]:
        Rval, _, _, _ = R_ncvx_exact(gc, q, lam * Lmax)
        sl = (1 - Rval) / q
        if sl < min_slope_c:
            min_slope_c = sl
    print(f"  Cusp q={mp.nstr(q,4)}: min_L slope = {mp.nstr(min_slope_c, 10)}, nonasymp LB = {mp.nstr(lb_nonasymp, 10)}, 8/3 = 2.666666667")
    check(min_slope_c >= lb_nonasymp - mp.mpf('1e-30'), f"Part 2.5 non-asymptotic LB at q={mp.nstr(q,4)}")

# 3.4 Test well-conditioned pi^2/4 limit and s_test(L) uniformly over lambda in (0, 1]
for eps_str in ['1e-2', '1e-3', '1e-4', '1e-5']:
    eps_v = mp.mpf(eps_str)
    q = 1 - eps_v
    qt = q / (1 - q)
    Lmax = 1 / qt
    gc = 2 / (1 + q)
    max_excess_pi24 = mp.mpf('-1')
    min_chi_stest = mp.mpf('1e9')
    for lam_str in ['1e-5', '0.01', '0.25', '0.499', '0.5', '0.501', '0.75', '0.95', '0.9999', '1']:
        lam = mp.mpf(lam_str)
        L = lam * Lmax
        sc = s_cut_ncvx(q, L)
        if lam <= mp.mpf('0.5'):
            st = sc
        else:
            st = (1 - eps_v**mp.mpf('0.75')) * L
            check(st < sc, f"Part 2.6 s_test < s_cut at eps={eps_str}, lam={lam_str}")
        xb, yb, Tx, Ty, Nx, Ny, *_ = ncvx_curve(q, L, st)
        chi_st = (xb + gc - 1) * Nx + yb * Ny
        if chi_st < min_chi_stest:
            min_chi_stest = chi_st
        f0 = mp.mpf('0.5') + qt / 2 * L**2
        h_st = qt / 2 * (L - st)**2 + mp.mpf('0.5') * ((xb + gc - 1)**2 + yb**2)
        ratio = (h_st / f0) / (eps_v / 2)**2
        excess = ratio - mp.pi**2 / 4
        if excess > max_excess_pi24:
            max_excess_pi24 = excess
    print(f"  eps={eps_str}: min chi(s_test)={mp.nstr(min_chi_stest, 6)}, max(h(s_test)/(f0*(eps/2)^2) - pi^2/4)={mp.nstr(max_excess_pi24, 6)}")
    check(min_chi_stest > 0, f"Part 2.6 chi(s_test) > 0 uniformly at eps={eps_str}")
    check(max_excess_pi24 < 5 * mp.sqrt(eps_v), f"Part 2.6 upper bound pi^2/4 + O(eps^(1/2)) at eps={eps_str}")


print("\n" + "=" * 80)
print("SUITE 4: 50-DPS MPMATH ATTACK ON PART 3 (REGIME-SPLIT, C^1, DETACHMENT, BRANCH-B MONOTONICITY)")
print("=" * 80)

def solve_gamma_split_cvx(q):
    qt = q / (1 - q)
    targ = (1 - q) / (1 + q)
    lo, hi = mp.mpf(0), mp.pi / 2
    for _ in range(180):
        mid = (lo + hi) / 2
        val = mp.sin(2 * mid) / (2 * mid) if mid > 0 else mp.mpf(1)
        if val > targ:
            lo = mid
        else:
            hi = mid
    psi_d = (lo + hi) / 2
    return 1 + mp.sin(psi_d)**2 / (2 * qt) - mp.cos(psi_d)**2, psi_d

def solve_gamma_split_ncvx(q):
    qt = q / (1 - q)
    aq = 2 * q / (1 + q)
    sq = mp.sqrt(aq)
    th_cut = mp.pi / 2 * sq
    hsp = lambda th: th / sq - mp.atan(2 * mp.tan(th) / sq)
    # Find turning point where tan^2(th) = sq^2 / (2*(2 - sq^2))
    th_min = mp.atan(sq / mp.sqrt(2 * (2 - sq**2)))
    lo, hi = th_min, th_cut
    for _ in range(180):
        mid = (lo + hi) / 2
        if hsp(mid) < 0:
            lo = mid
        else:
            hi = mid
    th_d = (lo + hi) / 2
    wd = mp.cos(th_d)
    return mp.sqrt(4 + 2 / qt - (3 + 2 / qt) * wd**2) - 1, th_d

q_grid_p3 = [mp.mpf(s) for s in ['1e-4', '0.01', '0.04', '0.0588235294117647', '0.25', '0.5', '0.8', '0.99']]
max_bdy_deriv_err = mp.mpf(0)
max_c1_jump = mp.mpf(0)
min_branchB_deriv = mp.mpf('1e9')

for q in q_grid_p3:
    qt = q / (1 - q)
    Lmax = 1 / qt
    gc = 2 / (1 + q)
    gsp_cvx, _ = solve_gamma_split_cvx(q)
    gsp_ncvx, _ = solve_gamma_split_ncvx(q)
    al = solve_alpha_cvx(q)
    gstar_cvx = 1 + mp.cos(2 * al) / (2 * qt)
    gcrit_cvx = (2 * q - 1 + mp.sqrt(1 + 4 * q - 4 * q**2)) / (2 * q)
    gcrit_ncvx = (1 + mp.sqrt((9 - 7 * q) / (1 + q))) / 2

    check(1 < gsp_cvx < gc < gstar_cvx < gcrit_cvx < 2 - q, f"Part 3(a) CVX ordering at q={mp.nstr(q,4)}")
    check(1 < gsp_ncvx < gc < gcrit_ncvx < 2 - q, f"Part 3(a) NCVX ordering at q={mp.nstr(q,4)}")

    # Check exact left-hand boundary derivative at L = Lmax for BOTH CVX and NCVX
    h_fd = Lmax * mp.mpf('1e-18')
    for cls_name, gsp, R_fn, curve_fn in [
        ("CVX", gsp_cvx, R_cvx_exact, cvx_curve),
        ("NCVX", gsp_ncvx, R_ncvx_exact, ncvx_curve),
    ]:
        test_gams = [
            ("below", (1 + gsp) / 2),
            ("split", gsp),
            ("above", (gsp + gc) / 2),
            ("high", (gc + 2 - q) / 2),
        ]
        for label, gam in test_gams:
            R1, br1, par1, val1 = R_fn(gam, q, Lmax)
            R0, _, _, _ = R_fn(gam, q, Lmax - h_fd)
            d_num = (R1 - R0) / h_fd
            if label == "below":
                check(br1 == "B", f"Part 3(a) {cls_name} strict Branch B at Lmax, q={mp.nstr(q,4)}")
                ud, Rd = par1, val1
                wd = qt * (Lmax - ud)
                D_val = Rd + Lmax - ud
                d_ana = 2 * q**3 * D_val * (wd - Rd)
                check(d_ana > 0, f"Part 3(b) {cls_name} d_ana > 0 below split")
            elif label == "split":
                d_ana = mp.mpf(0)
            else:
                check(br1 == "A", f"Part 3(a) {cls_name} strict Branch A at Lmax, q={mp.nstr(q,4)}, {label}")
                s_st, chi_st = par1, val1
                if cls_name == "CVX":
                    _, _, _, _, _, _, th = curve_fn(q, Lmax, s_st)
                    kap = qt / mp.cos(th)
                else:
                    *_, kap = curve_fn(q, Lmax, s_st)
                d_ana = -2 * q * chi_st * (qt / kap + q * chi_st)
                check(d_ana < 0, f"Part 3(b) {cls_name} d_ana < 0 above split ({label})")
            err = abs(d_num - d_ana) / (1 + abs(d_ana))
            if err > max_bdy_deriv_err:
                max_bdy_deriv_err = err

    # Check interior Branch-B monotonicity AND C^1 continuity across interior A/B transition!
    for cls_name, gsp, R_fn in [("CVX", gsp_cvx, R_cvx_exact), ("NCVX", gsp_ncvx, R_ncvx_exact)]:
        gam_b = (1 + gsp) / 2
        # Locate interior A/B transition L_ab in (0, Lmax) (since small L is A and Lmax is B)
        lo, hi = Lmax * mp.mpf('1e-6'), Lmax
        # Confirm lo is A and hi is B
        _, br_lo, _, _ = R_fn(gam_b, q, lo)
        _, br_hi, _, _ = R_fn(gam_b, q, hi)
        if br_lo == "A" and br_hi == "B":
            for _ in range(140):
                mid = (lo + hi) / 2
                _, br_m, _, _ = R_fn(gam_b, q, mid)
                if br_m == "A":
                    lo = mid
                else:
                    hi = mid
            L_ab = (lo + hi) / 2
            h_c1 = L_ab * mp.mpf('1e-12')
            d_left = (R_fn(gam_b, q, L_ab)[0] - R_fn(gam_b, q, L_ab - h_c1)[0]) / h_c1
            d_right = (R_fn(gam_b, q, L_ab + h_c1)[0] - R_fn(gam_b, q, L_ab)[0]) / h_c1
            jump = abs(d_right - d_left) / (1 + abs(d_left))
            if jump > max_c1_jump:
                max_c1_jump = jump
            # Check strict Branch-B monotonicity on (L_ab, Lmax)
            for frac in [mp.mpf('0.1'), mp.mpf('0.5'), mp.mpf('0.9')]:
                L_test = L_ab + frac * (Lmax - L_ab)
                h_m = L_test * mp.mpf('1e-14')
                d_b = (R_fn(gam_b, q, L_test + h_m)[0] - R_fn(gam_b, q, L_test - h_m)[0]) / (2 * h_m)
                if d_b < min_branchB_deriv:
                    min_branchB_deriv = d_b

        # Also locate u_d(L0) = s_cut(L0) locus (occurs for some gamma in (gsp, 2-q), e.g. at gam_b where chi(s_cut) changes sign!)
        # For gam_b, small L has chi(s_cut) > 0, L_ab has chi(s_cut) < 0 -> find L_sc where chi(s_cut) = 0!
        def chi_at_scut(L_val):
            if cls_name == "CVX":
                xb, yb, _, _, Nx, Ny, _ = cvx_curve(q, L_val, L_val)
                return (xb + gam_b - 1) * Nx + yb * Ny
            else:
                sc = s_cut_ncvx(q, L_val)
                xb, yb, _, _, Nx, Ny, *_ = ncvx_curve(q, L_val, sc)
                return (xb + gam_b - 1) * Nx + yb * Ny
        lo2, hi2 = Lmax * mp.mpf('1e-6'), Lmax
        if chi_at_scut(lo2) > 0 and chi_at_scut(hi2) < 0:
            for _ in range(140):
                mid = (lo2 + hi2) / 2
                if chi_at_scut(mid) > 0:
                    lo2 = mid
                else:
                    hi2 = mid
            L_sc = (lo2 + hi2) / 2
            h_c1 = L_sc * mp.mpf('1e-12')
            d_left = (R_fn(gam_b, q, L_sc)[0] - R_fn(gam_b, q, L_sc - h_c1)[0]) / h_c1
            d_right = (R_fn(gam_b, q, L_sc + h_c1)[0] - R_fn(gam_b, q, L_sc)[0]) / h_c1
            jump = abs(d_right - d_left) / (1 + abs(d_left))
            if jump > max_c1_jump:
                max_c1_jump = jump

check(max_bdy_deriv_err < mp.mpf('1e-7'), f"Part 3(b) max rel error in boundary derivative d_L^- R(L_max) = {mp.nstr(max_bdy_deriv_err, 8)}")
check(max_c1_jump < mp.mpf('1e-7'), f"Part 3(b) max C^1 derivative jump across interior A/B and u_d=s_cut loci = {mp.nstr(max_c1_jump, 8)}")
check(min_branchB_deriv > 0, f"Part 3(c) min interior Branch-B derivative = {mp.nstr(min_branchB_deriv, 8)}")

# Also add Suite 5: Direct Numerical Verification of Single Extremizer f_q* (Eq. 2.9-2.10) & Convex f_* 5-Strata PL Check
print("\n" + "=" * 80)
print("SUITE 5: DIRECT EXTREMIZER VERIFICATION (f_* 5-STRATA PL & f_q* EQ. 2.9-2.10)")
print("=" * 80)

# 5.1 Verify f_* in Part 1.2 satisfies global qt-PL across all 5 strata for several q
min_pl_margin_cvx = mp.mpf('1e9')
for q in [mp.mpf('0.01'), mp.mpf('0.25'), mp.mpf('0.5'), mp.mpf('0.99')]:
    qt = q / (1 - q)
    al = solve_alpha_cvx(q)
    L_st = mp.cos(al) / qt
    xe, ye, _, _, _, _, _ = cvx_curve(q, L_st, L_st)
    norm_pe = mp.sqrt(xe**2 + ye**2)
    ncx, ncy = ye / norm_pe, -xe / norm_pe
    # Check curve strict convexity g_c(s) < 0 and sigma_u(s) > 0
    for k in range(1, 10):
        s = L_st * k / 10
        xb, yb, Tx, Ty, Nx, Ny, th = cvx_curve(q, L_st, s)
        gc_val = xb * ncx + yb * ncy
        check(gc_val < 0, f"Suite 5.1 g_c < 0 at q={mp.nstr(q,3)}, k={k}")
        # Stratum 2 (curved arc): g = e1 - a N, min_a ||g||^2 = (-T_x)^2 = sin^2(th) = 2*qt*psi
        psi_v = qt / 2 * (L_st - s)**2
        margin_arc = (-Tx)**2 - 2 * qt * psi_v
        if margin_arc < min_pl_margin_cvx:
            min_pl_margin_cvx = margin_arc
        # Stratum 3 (chord): v = (k/10) p_end, g = e1 + b n_c, b >= 0 -> min ||g||^2 = 1
        psi_ch = qt / 2 * L_st**2 + (k / 10) * xe
        margin_ch = mp.mpf(1) - 2 * qt * psi_ch
        if margin_ch < min_pl_margin_cvx:
            min_pl_margin_cvx = margin_ch
    # Stratum 5 (corner v = 0): test extreme rays and interior of cone
    _, _, T0x, T0y, N0x, N0y, _ = cvx_curve(q, L_st, mp.mpf(0))
    sigma0_L = xe * N0x + ye * N0y
    check(sigma0_L > 0, f"Suite 5.1 sigma_0(L*) > 0 at q={mp.nstr(q,3)}")
    psi_0 = qt / 2 * L_st**2
    for a_v in [mp.mpf(0), mp.mpf('0.5'), mp.mpf(1), mp.mpf(5)]:
        for b_v in [mp.mpf(0), mp.mpf('0.5'), mp.mpf(2)]:
            gx = 1 - a_v * N0x + b_v * ncx
            gy = -a_v * N0y + b_v * ncy
            margin_0 = gx**2 + gy**2 - 2 * qt * psi_0
            if margin_0 < min_pl_margin_cvx:
                min_pl_margin_cvx = margin_0
check(min_pl_margin_cvx >= -mp.mpf('1e-40'), f"Suite 5.1 f_* global qt-PL min margin = {mp.nstr(min_pl_margin_cvx, 8)}")

# 5.2 Direct check of L4 witness f_q* at (gamma*, q, L*(q)) for ALL gamma in [1, 2) including [2-q, 2)!
max_210_viol = mp.mpf('-1')
for q in [mp.mpf('1e-2'), mp.mpf('1e-3'), mp.mpf('1e-4')]:
    qt = q / (1 - q)
    L_st = lam_star_ncvx / qt
    f0_st = mp.mpf('0.5') + qt / 2 * L_st**2
    R_at_gs, br, u0_q, chi_u0 = R_ncvx_exact(gam_star_ncvx, q, L_st)
    check(br == "A", f"Suite 5.2 (gamma*, q={mp.nstr(q,4)}, L*(q)) strictly in Regime 1")
    z0x, z0y, T0x, T0y, N0x, N0y, Rb, Rbp, ab, Th, kap = ncvx_curve(q, L_st, u0_q)
    # Check z0x + gamma* - 1 = O(q)
    check(abs(z0x + gam_star_ncvx - 1) < 20 * q, f"Suite 5.2 |z0x + gamma* - 1| = {mp.nstr(abs(z0x + gam_star_ncvx - 1), 6)} = O(q)")
    # Check c_sigma_1 > 0.6 and 1/2 - T0x^2 > 0.35
    c_sig = chi_u0 + mp.mpf('0.5') * Rb * mp.sqrt(1 - Rbp**2)
    c_sig_1 = c_sig + (1 - gam_star_ncvx) * N0x
    check(c_sig_1 > mp.mpf('0.6'), f"Suite 5.2 c_sigma_1 = {mp.nstr(c_sig_1, 8)} > 0.6 at q={mp.nstr(q,4)}")
    check(mp.mpf('0.5') - T0x**2 > mp.mpf('0.35'), f"Suite 5.2 1/2 - T0x^2 = {mp.nstr(mp.mpf('0.5') - T0x**2, 8)} > 0.35")

    # Directly minimize Q_{gamma, q}(v) on boundary of K_q across gamma in [1, 2) including 2 - q/2!
    # Boundary of K_q consists of: arc z_bar([0, u0_q]), tangent ray [z0, p_end], chord [0, p_end].
    # Note Q is strictly convex quadratic on {t<=0} and {t>=0}; unconstrained min of Q_quad is at (-2*gamma, 0) which is outside K_q (y=0, x<0).
    # Wait: for t > 0, grad Q = gamma e1 + v/2 + (2*qt+1)/2 * t * T0 = 0 -> since T0y > 0 and vy >= 0? Wait, vy could be > 0, check interior too!
    pex = z0x + (L_st - u0_q) * T0x
    pey = z0y + (L_st - u0_q) * T0y
    def Q_eval(vx, vy, gam):
        t_pos = max(mp.mpf(0), (vx - z0x) * T0x + (vy - z0y) * T0y)
        return qt / 2 * L_st**2 + gam * vx + (2 * qt + 1) / 4 * t_pos**2 + (vx**2 + vy**2) / 4 + (1 - gam)**2 / 2
    for gam in [mp.mpf('1'), mp.mpf('1.3'), mp.mpf('1.6'), gam_star_ncvx, mp.mpf('1.9'), 2 - q, 2 - q / 2]:
        # Sample dense points in K_q (convex hull of arc + p_end): boundary + interior grid
        best_Q = mp.mpf('1e99')
        # Arc
        for k in range(41):
            s = u0_q * k / 40
            vx, vy, *_ = ncvx_curve(q, L_st, s)
            best_Q = min(best_Q, Q_eval(vx, vy, gam))
        # Tangent segment
        for k in range(41):
            t_seg = (L_st - u0_q) * k / 40
            best_Q = min(best_Q, Q_eval(z0x + t_seg * T0x, z0y + t_seg * T0y, gam))
        # Chord
        for k in range(41):
            lam_c = mp.mpf(k) / 40
            best_Q = min(best_Q, Q_eval(lam_c * pex, lam_c * pey, gam))
        # Check that Eq. (2.9) analytical lower bound <= best_Q
        E_gs = R_at_gs * f0_st
        lb_29 = E_gs + (gam - gam_star_ncvx) * (z0x + gam_star_ncvx - 1) + (mp.mpf('0.5') - T0x**2) * (gam - gam_star_ncvx)**2
        # Check slope bound
        slope_ub = (1 - lb_29 / f0_st) / q
        slope_emp = (1 - best_Q / f0_st) / q
        if slope_emp > slope_ub + mp.mpf('1e-30'):
            max_210_viol = max(max_210_viol, slope_emp - slope_ub)
check(max_210_viol <= mp.mpf('1e-30'), f"Suite 5.2 Eq. (2.9)-(2.10) max violation = {mp.nstr(max_210_viol, 8)}")

print("\n" + "=" * 80)
print(f"SUMMARY: {len(FAILURES)} failure(s)")
for f in FAILURES:
    print("  - " + f)
print("=" * 80)
sys.exit(0 if len(FAILURES) == 0 else 1)

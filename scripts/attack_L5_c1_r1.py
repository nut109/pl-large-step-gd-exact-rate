#!/usr/bin/env python3
"""
Ruthless Blind Adversarial Verifier for Lemma L5 (Cycle 1, Attempt 1).
Independent verification of both Candidate A and Candidate B across:
  - Stack A: SymPy exact symbolic algebra + pure-Python fractions.Fraction exact certificates
  - Stack B: High-precision directed-rounding decimal.Decimal outward interval arithmetic
             + 60-digit mpmath obstacle/involute geometry checks (both on-curve & detached regimes)
  - Adversarial optimization & multi-scale grid hunting for counterexamples/violations
"""
from __future__ import annotations

import math
import sys
import time
from decimal import Decimal, localcontext, ROUND_FLOOR, ROUND_CEILING
from fractions import Fraction

import mpmath as mp
import numpy as np
import scipy.optimize as opt
import sympy as sp

t0 = time.time()
FAILURES: list[str] = []


def check(cond: bool, msg: str) -> None:
    if not cond:
        FAILURES.append(msg)
        print(f"[FAIL] {msg}")


# ============================================================================
# 1. STACK A (SYMPY): INDEPENDENT SYMBOLIC VERIFICATION OF ALL IDENTITIES
# ============================================================================
print("=== [1] SymPy Exact Symbolic Verification ===")
q, g, L, s, t, u, d = sp.symbols("q g L s t u d", real=True)
qt = q / (1 - q)

P_ncvx = (1 + q) * g**2 - (1 + q) * g - 2 * (1 - q)
P_cvx = q * g**2 + (1 - 2 * q) * g - 2 * (1 - q)

g_ncvx = (1 + sp.sqrt((9 - 7 * q) / (1 + q))) / 2
g_cvx = (2 * q - 1 + sp.sqrt(1 + 4 * q - 4 * q**2)) / (2 * q)

# 1.1 Exact roots
check(sp.simplify(P_ncvx.subs(g, g_ncvx)) == 0, "P_ncvx(g_ncvx) != 0")
check(sp.simplify(P_cvx.subs(g, g_cvx)) == 0, "P_cvx(g_cvx) != 0")

# 1.2 Phase ordering identities
id1 = sp.simplify(P_cvx.subs(g, 2 / (1 + q)) + 2 * q**2 * (1 - q) / (1 + q) ** 2)
check(id1 == 0, f"P_cvx(2/(1+q)) mismatch: {id1}")

id2 = sp.simplify(q * P_ncvx - (1 + q) * P_cvx - (q - 1) * ((1 + q) * g - 2))
check(id2 == 0, f"q*P_ncvx - (1+q)*P_cvx identity mismatch: {id2}")

id3 = sp.simplify((9 - 7 * q) * (1 + q) - (3 - q) ** 2 - 8 * q * (1 - q))
check(id3 == 0, f"radical lower identity mismatch: {id3}")

id4 = sp.simplify((3 - 2 * q) ** 2 * (1 + q) - (9 - 7 * q) - 4 * q * (1 - q) ** 2)
check(id4 == 0, f"radical upper identity mismatch: {id4}")

id5 = sp.simplify(P_ncvx.subs(g, 2 - q) - q * (1 - q) ** 2)
check(id5 == 0, f"P_ncvx(2-q) mismatch: {id5}")

id6 = sp.simplify((1 + 4 * q - 4 * q**2) * (1 + q) ** 2 - (1 + 3 * q - 2 * q**2) ** 2 - 8 * q**3 * (1 - q))
check(id6 == 0, f"Candidate B CVX radical identity mismatch: {id6}")

# 1.3 Part (2) 5-line upper bound exact algebra (nonconvex & convex)
f0 = sp.Rational(1, 2) + qt * L**2 / 2
X_ncvx = s**2 / 4 - qt * L * s + qt * s**2 / 2
rhs_ncvx = qt * (L - s) ** 2 / 2 + (s**2 + 2 * (g - 1) * X_ncvx + (g - 1) ** 2) / 2
diff_ncvx = sp.expand(rhs_ncvx - (g - 1) ** 2 * f0)
s_ncvx = 2 * g * q * L / ((1 + q) * g + 1 - q)
check(sp.simplify(sp.diff(diff_ncvx, s).subs(s, s_ncvx)) == 0, "s_ncvx not stationary")
val_ncvx = sp.simplify(diff_ncvx.subs(s, s_ncvx))
target_ncvx = -g * q * L**2 * P_ncvx / (2 * (1 - q) * ((1 + q) * g + 1 - q))
check(sp.simplify(val_ncvx - target_ncvx) == 0, f"Part 2 NCVX mismatch: {sp.simplify(val_ncvx - target_ncvx)}")
check(sp.simplify(((1 + q) * g + 1 - q) - 2 * g * q - (1 - q) * (g + 1)) == 0, "L - s_ncvx identity mismatch")

X_cvx = -qt * L * s + qt * s**2 / 2
rhs_cvx = qt * (L - s) ** 2 / 2 + (s**2 + 2 * (g - 1) * X_cvx + (g - 1) ** 2) / 2
diff_cvx = sp.expand(rhs_cvx - (g - 1) ** 2 * f0)
s_cvx = g * q * L / (1 - q + g * q)
check(sp.simplify(sp.diff(diff_cvx, s).subs(s, s_cvx)) == 0, "s_cvx not stationary")
val_cvx = sp.simplify(diff_cvx.subs(s, s_cvx))
target_cvx = -g * q * L**2 * P_cvx / (2 * (1 - q) * (1 - q + g * q))
check(sp.simplify(val_cvx - target_cvx) == 0, f"Part 2 CVX mismatch: {sp.simplify(val_cvx - target_cvx)}")

# 1.4 Part (3a) exact unit speed & F'(tau) & Q_on(t) identities
q_p, L_p, tau_p = sp.symbols("q_p L_p tau_p", positive=True)
qt_p = q_p / (1 - q_p)
A_p = 1 + qt_p * L_p**2 / 2
alpha_p = 2 * q_p / (1 + q_p)
c_p = sp.sqrt(qt_p * (qt_p + sp.Rational(1, 2)) / A_p)
R_bar_sq = 4 * (A_p - qt_p * tau_p**2 / 2)

F_candA = sp.asin(c_p * tau_p) / sp.sqrt(alpha_p) - sp.atan(sp.sqrt(alpha_p) * c_p * tau_p / sp.sqrt(1 - c_p**2 * tau_p**2))
Fp_candA = sp.simplify(sp.diff(F_candA, tau_p))
Fp_claimed = 2 * sp.sqrt(A_p) * sp.sqrt(1 - c_p**2 * tau_p**2) / R_bar_sq
r_p = sp.symbols("r_p", positive=True)
ratio_Fp = sp.simplify((Fp_candA / Fp_claimed).subs(q_p, 1 / (1 + r_p)))
check(ratio_Fp == 1, f"F'(tau) ratio mismatch: {ratio_Fp}")

speed_sq = sp.simplify(((2 * qt_p * tau_p) ** 2 / R_bar_sq + R_bar_sq * Fp_claimed**2).subs(q_p, 1 / (1 + r_p)))
check(speed_sq == 1, f"Unit speed mismatch: {speed_sq}")
check(sp.simplify((1 - c_p**2 * L_p**2 - (1 - qt_p**2 * L_p**2) / A_p).subs(q_p, 1 / (1 + r_p))) == 0, "1 - c^2 L^2 mismatch")

sin_beta_sq = (alpha_p * c_p**2 * tau_p**2) / (1 - (1 - alpha_p) * c_p**2 * tau_p**2)
Rprime_sq = 4 * qt_p**2 * tau_p**2 / R_bar_sq
check(sp.simplify((sin_beta_sq - Rprime_sq).subs(q_p, 1 / (1 + r_p))) == 0, "sin(beta)^2 != R_bar'^2")

zsq = sp.Symbol("zsq", real=True)
x_exact = zsq / 4 - qt * L * s + qt * s**2 / 2
h_expr = qt * (L - s) ** 2 / 2 + (zsq + 2 * (g - 1) * x_exact + (g - 1) ** 2) / 2
Q_expr = rhs_ncvx
check(sp.simplify(h_expr - (Q_expr - (g + 1) * (s**2 - zsq) / 4)) == 0, "Eq (3.3) mismatch")

# 1.5 Part (3b) exact symbolic identities for BOTH Candidate A and Candidate B
s3 = 35 * t**4 - 84 * t**5 + 70 * t**6 - 20 * t**7
check(sp.simplify(s3.subs(t, 0)) == 0 and sp.simplify(s3.subs(t, 1)) == 1 and sp.simplify(s3.subs(t, sp.Rational(1, 2))) == sp.Rational(1, 2), "s3 values")
check(sp.simplify(sp.diff(s3, t) - 140 * t**3 * (1 - t) ** 3) == 0, "s3'")
check(sp.simplify(sp.diff(s3, t, 2) - 420 * t**2 * (1 - t) ** 2 * (1 - 2 * t)) == 0, "s3''")
check(sp.simplify(sp.diff(s3, t, 3) - 840 * t * (1 - t) * (1 - 5 * t + 5 * t**2)) == 0, "s3'''")

Phi0 = u**2 / (1 + u**2)
check(sp.simplify(sp.diff(Phi0, u) - 2 * u / (1 + u**2) ** 2) == 0, "Phi0'")
check(sp.simplify(sp.diff(Phi0, u, 2) - 2 * (1 - 3 * u**2) / (1 + u**2) ** 3) == 0, "Phi0''")
check(sp.expand(2 * (1 - 3 * u**2) + sp.Rational(1, 2) * (1 + u**2) ** 3 - sp.Rational(1, 2) * (u**2 - 1) ** 2 * (u**2 + 5)) == 0, "Phi0'' lower SOS")
check(sp.expand(2 * (1 + u**2) ** 3 - 2 * (1 - 3 * u**2) - 2 * u**2 * (6 + 3 * u**2 + u**4)) == 0, "Phi0'' upper SOS")

M_A = (1 - d) * (1 - q - d) - (2 - q - 2 * d) * d
check(sp.expand(M_A - ((1 - q) - (4 - 2 * q) * d + 3 * d**2)) == 0, "CandA M_delta")
K_A = M_A - sp.Rational(35, 32) * q * d
check(sp.expand(K_A - ((1 - q) - (4 - sp.Rational(29, 32) * q) * d + 3 * d**2)) == 0, "CandA K_delta")
Delta_A = (1 - d) * (1 - g + sp.Rational(3, 2) * g * d) ** 2 - (1 - g * q) ** 2 * (1 - sp.Rational(3, 2) * d) + g * (1 - g * q) * K_A
Delta_max = g * (1 - q) * (g - 1)
check(sp.simplify(Delta_A.subs(d, 0) - Delta_max) == 0, "CandA Delta(0) != Delta_max")
term1_A = sp.expand((1 - d) * (1 - g + sp.Rational(3, 2) * g * d) ** 2 - (1 - g) ** 2)
term1_A_claim = sp.expand(-(g - 1) * (4 * g - 1) * d + 3 * g * (g - 1) * d**2 + sp.Rational(9, 4) * g**2 * d**2 * (1 - d))
check(term1_A == term1_A_claim, f"CandA term1 mismatch: {sp.simplify(term1_A - term1_A_claim)}")

M_B = (1 - d) * (1 - q - 3 * d)
K_B = M_B - sp.Rational(35, 32) * q * d
Delta_B = (1 - d) * (1 - g + sp.Rational(3, 2) * g * d) ** 2 - (1 - g * q) ** 2 * (1 - sp.Rational(3, 2) * d) + g * (1 - g * q) * K_B
c1_B = sp.Rational(51, 32) * g**2 * q**2 - 4 * g**2 * (1 - q) - sp.Rational(99, 32) * g * q + g + sp.Rational(1, 2)
Delta_B_claim = Delta_max + c1_B * d + g**2 * d**2 * (sp.Rational(21, 4) - 3 * q - sp.Rational(9, 4) * d)
check(sp.expand(Delta_B - Delta_B_claim) == 0, f"CandB Delta(d) mismatch: {sp.expand(Delta_B - Delta_B_claim)}")

# Verify exact PL cancellation algebra (symbolic proof that cancelled PL formula == gx^2 + gy^2 - 2*q*f)
x_s, y_s, ph, phx, et, ety = sp.symbols("x_s y_s ph phx et ety", real=True)
f_sym = (1 - d) * x_s**2 / 2 + q * y_s**2 / 2 - ph * et / 2
gx_sym = (1 - d) * x_s - phx * et / 2
gy_sym = q * y_s - ph * ety / 2
pl_raw = sp.expand(gx_sym**2 + gy_sym**2 - 2 * q * f_sym)
pl_can = sp.expand((1 - d) * (1 - d - q) * x_s**2 - (1 - d) * x_s * phx * et + phx**2 * et**2 / 4 + q * ph * et - q * y_s * ph * ety + ph**2 * ety**2 / 4)
check(pl_raw == pl_can, "PL algebraic cancellation identity failed")

print(f"Section 1 done. Failures so far: {len(FAILURES)}")


# ============================================================================
# 2. STACK B (DIRECTED-ROUNDING DECIMAL OUTWARD INTERVALS): PHASE ORDERING
# ============================================================================
print("=== [2] Outward-Interval Decimal Verification of Phase Ordering ===")


def dec_sqrt_lo(x: Decimal, prec: int = 80) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = prec
        ctx.rounding = ROUND_FLOOR
        return x.sqrt()


def dec_sqrt_hi(x: Decimal, prec: int = 80) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = prec
        ctx.rounding = ROUND_CEILING
        return x.sqrt()


def interval_div(a_lo: Decimal, a_hi: Decimal, b_lo: Decimal, b_hi: Decimal, prec: int = 80) -> tuple[Decimal, Decimal]:
    assert b_lo > 0
    with localcontext() as ctx:
        ctx.prec = prec
        ctx.rounding = ROUND_FLOOR
        lo = a_lo / b_hi if a_lo >= 0 else a_lo / b_lo
        ctx.rounding = ROUND_CEILING
        hi = a_hi / b_lo if a_hi >= 0 else a_hi / b_hi
    return lo, hi


q_grid_dec = (
    [Decimal(10) ** (-k) for k in range(1, 10)]
    + [Decimal(1) - Decimal(10) ** (-k) for k in range(1, 10)]
    + [Decimal(i) / Decimal(200) for i in range(1, 200)]
)

for qd in q_grid_dec:
    with localcontext() as ctx:
        ctx.prec = 80
        one, two, four, seven, nine = Decimal(1), Decimal(2), Decimal(4), Decimal(7), Decimal(9)
        cusp_lo, cusp_hi = interval_div(two, two, one + qd, one + qd)

        disc_cvx = one + four * qd - four * qd * qd
        s_cvx_lo, s_cvx_hi = dec_sqrt_lo(disc_cvx), dec_sqrt_hi(disc_cvx)
        g_cvx_lo, g_cvx_hi = interval_div(two * qd - one + s_cvx_lo, two * qd - one + s_cvx_hi, two * qd, two * qd)

        rad_lo, rad_hi = interval_div(nine - seven * qd, nine - seven * qd, one + qd, one + qd)
        s_ncvx_lo, s_ncvx_hi = dec_sqrt_lo(rad_lo), dec_sqrt_hi(rad_hi)
        g_ncvx_lo, g_ncvx_hi = interval_div(one + s_ncvx_lo, one + s_ncvx_hi, two, two)

        upper = two - qd
        check(one < cusp_lo, f"1 < cusp failed at q={qd}")
        check(cusp_hi < g_cvx_lo, f"cusp < g_cvx failed at q={qd}")
        check(g_cvx_hi < g_ncvx_lo, f"g_cvx < g_ncvx failed at q={qd}")
        check(g_ncvx_hi < upper, f"g_ncvx < 2-q failed at q={qd}")

print(f"Section 2 done ({len(q_grid_dec)} q points). Failures so far: {len(FAILURES)}")


# ============================================================================
# 3. PART (3a) HIGH-PRECISION ADVERSARIAL VERIFICATION (60-DIGIT MPMATH)
# ============================================================================
print("=== [3] Part (3a) 60-digit mpmath Obstacle/Involute Sandwich Attack ===")
mp.mp.dps = 60
n_detached = 0
n_oncurve = 0


def eval_obstacle_and_involute(q_val: mp.mpf, g_val: mp.mpf, L_val: mp.mpf):
    global n_detached, n_oncurve
    qt_v = q_val / (1 - q_val)
    A_v = 1 + qt_v * L_val**2 / 2
    alpha_v = 2 * q_val / (1 + q_val)
    c_v = mp.sqrt(qt_v * (qt_v + mp.mpf("0.5")) / A_v)

    def R_bar(sv):
        tau = L_val - sv
        return 2 * mp.sqrt(A_v - qt_v * tau**2 / 2)

    def F_only(tau):
        return mp.asin(c_v * tau) / mp.sqrt(alpha_v)

    def beta_ang(tau):
        ct = c_v * tau
        return mp.atan(mp.sqrt(alpha_v) * ct / mp.sqrt(1 - ct**2))

    def F_angle(tau):
        return F_only(tau) - beta_ang(tau)

    FL = F_angle(L_val)

    def theta(sv):
        return FL - F_angle(L_val - sv)

    def z_bar(sv):
        R = R_bar(sv)
        th = theta(sv)
        return (2 - R * mp.cos(th), R * mp.sin(th))

    def TN(sv):
        tau = L_val - sv
        Th = FL - F_only(tau)
        return (mp.sin(Th), mp.cos(Th)), (mp.cos(Th), -mp.sin(Th))

    def h_on(sv):
        zx, zy = z_bar(sv)
        return qt_v * (L_val - sv) ** 2 / 2 + ((zx + g_val - 1) ** 2 + zy**2) / 2

    def h_on_prime(sv):
        zx, zy = z_bar(sv)
        T, _ = TN(sv)
        return -qt_v * (L_val - sv) + (zx + g_val - 1) * T[0] + zy * T[1]

    def detach_fn(sv):
        zx, zy = z_bar(sv)
        _, N = TN(sv)
        return (zx + g_val - 1) * N[0] + zy * N[1]

    Cq = max(mp.mpf("0.5"), qt_v)
    L_max = min(1 / qt_v, mp.pi / 2)
    check(L_val < L_max, f"L >= L_max in test: L={L_val}, L_max={L_max}")

    # Verify Candidate A pointwise obstacle bounds at 41 points on [0, L]
    for k in range(41):
        sv = L_val * k / 40
        th = theta(sv)
        zx, zy = z_bar(sv)
        tau = L_val - sv
        R = R_bar(sv)
        Rdot = 2 * qt_v * tau / R
        thdot = 2 * mp.sqrt(A_v) * mp.sqrt(1 - c_v**2 * tau**2) / (R**2)
        ydot = Rdot * mp.sin(th) + R * thdot * mp.cos(th)
        xdot = -Rdot * mp.cos(th) + R * thdot * mp.sin(th)

        check(th >= 0 and th < mp.pi / 2, f"theta out of [0, pi/2): q={q_val}, L={L_val}, th={th}")
        check(ydot > 0, f"ydot <= 0: q={q_val}, L={L_val}, ydot={ydot}")
        check(abs(xdot**2 + ydot**2 - 1) < mp.mpf("1e-50"), f"non-unit speed: {xdot**2 + ydot**2}")
        check(abs(xdot) <= Cq * L_val + mp.mpf("1e-50"), f"|xdot| > Cq*L")
        check(ydot >= 1 - (Cq * L_val) ** 2 - mp.mpf("1e-50"), f"ydot < 1 - Cq^2 L^2")
        gap = sv**2 - (zx**2 + zy**2)
        check(gap >= -mp.mpf("1e-50") and gap <= 2 * Cq**2 * sv**2 * L_val**2 + mp.mpf("1e-50"),
              f"s^2 - ||z||^2 bound violated")

    # Find true global min of h_on on [0, L]
    grid_s = [L_val * k / 200 for k in range(201)]
    grid_vals = [h_on(sv) for sv in grid_s]
    best_i = min(range(len(grid_s)), key=lambda i: grid_vals[i])
    a_b = grid_s[max(0, best_i - 1)]
    b_b = grid_s[min(200, best_i + 1)]
    if h_on_prime(a_b) <= 0 and h_on_prime(b_b) >= 0:
        s_min = mp.findroot(h_on_prime, (a_b, b_b), solver="anderson")
        min_h_on = h_on(s_min)
    else:
        s_min = grid_s[best_i]
        min_h_on = grid_vals[best_i]

    # Exact L2/L4 optimum: detachment occurs iff detach_fn(s_min) < 0 (with detach_fn(0) > 0)!
    # When detach_fn(s_min) >= 0, u0 = s* = s_min and E_exact = min_h_on.
    if detach_fn(s_min) >= 0:
        n_oncurve += 1
        E_exact = min_h_on
    else:
        n_detached += 1
        u0 = mp.findroot(detach_fn, (mp.mpf(0), s_min), solver="anderson")
        check(h_on_prime(u0) <= mp.mpf("1e-45"), f"Detached u0 has h_on'(u0) > 0: {h_on_prime(u0)}")
        zx0, zy0 = z_bar(u0)
        T0, _ = TN(u0)
        r_star = (qt_v * (L_val - u0) - ((zx0 + g_val - 1) * T0[0] + zy0 * T0[1])) / (1 + qt_v)
        check(r_star >= 0 and u0 + r_star <= L_val + mp.mpf("1e-50"), f"Invalid r_star={r_star}")
        px = zx0 + r_star * T0[0]
        py = zy0 + r_star * T0[1]
        # Verify tangent ray point stays outside the growing sphere!
        check(mp.sqrt((px - 2) ** 2 + py**2) >= R_bar(u0 + r_star) - mp.mpf("1e-50"),
              "Detached tangent ray entered growing sphere!")
        E_exact = qt_v * (L_val - u0 - r_star) ** 2 / 2 + ((px + g_val - 1) ** 2 + py**2) / 2

    P_n = (1 + q_val) * g_val**2 - (1 + q_val) * g_val - 2 * (1 - q_val)
    beta_v = -g_val * q_val * P_n / ((1 - q_val) * ((1 + q_val) * g_val + 1 - q_val))
    f0_v = (1 + qt_v * L_val**2) / 2
    Q_s = (g_val - 1) ** 2 * f0_v + beta_v * L_val**2 / 2
    J_v = E_exact / f0_v

    lo_E = Q_s - (g_val + 1) * Cq**2 * L_val**4 / 2
    check(lo_E <= min_h_on + mp.mpf("1e-50"), f"lo_E > min_h_on at q={q_val}, g={g_val}, L={L_val}")
    check(min_h_on <= E_exact + mp.mpf("1e-50"), f"min_h_on > E_exact at q={q_val}, g={g_val}, L={L_val}")
    check(E_exact <= Q_s + mp.mpf("1e-50"), f"E_exact > Q_s at q={q_val}, g={g_val}, L={L_val}")

    err_J = abs(J_v - ((g_val - 1) ** 2 + beta_v * L_val**2))
    err_bnd = (abs(beta_v) * qt_v + (g_val + 1) * Cq**2) * L_val**4
    check(err_J <= err_bnd + mp.mpf("1e-50"), f"J error bound violated at q={q_val}, g={g_val}, L={L_val}: {err_J} > {err_bnd}")

    return J_v, beta_v, Cq, L_max


test_qs = [mp.mpf(s) for s in ["1e-4", "0.01", "0.2", "0.5", "0.8", "0.99", "0.9999"]]
n_3a_tests = 0
for qv in test_qs:
    qt_v = qv / (1 - qv)
    g_cusp = 2 / (1 + qv)
    g_cvx_v = (2 * qv - 1 + mp.sqrt(1 + 4 * qv - 4 * qv**2)) / (2 * qv)
    g_ncvx_v = (1 + mp.sqrt((9 - 7 * qv) / (1 + qv))) / 2
    g_list = [
        1 + (g_cusp - 1) * mp.mpf("0.01"),
        g_cusp,
        (g_cusp + g_cvx_v) / 2,
        g_cvx_v,
        (g_cvx_v + g_ncvx_v) / 2,
        g_ncvx_v - (g_ncvx_v - g_cvx_v) * mp.mpf("0.01"),
        g_ncvx_v,
        (g_ncvx_v + (2 - qv)) / 2,
    ]
    L_max = min(1 / qt_v, mp.pi / 2)
    for gv in g_list:
        P_n = (1 + qv) * gv**2 - (1 + qv) * gv - 2 * (1 - qv)
        beta_v = -gv * qv * P_n / ((1 - qv) * ((1 + qv) * gv + 1 - qv))
        Cq = max(mp.mpf("0.5"), qt_v)

        for frac in [mp.mpf("0.01"), mp.mpf("0.5"), mp.mpf("0.99")]:
            eval_obstacle_and_involute(qv, gv, frac * L_max)
            n_3a_tests += 1

        if gv < g_ncvx_v:
            L_wit = mp.mpf("0.5") * min(L_max, mp.sqrt(beta_v / ((gv + 1) * Cq**2)))
            J_wit, _, _, _ = eval_obstacle_and_involute(qv, gv, L_wit)
            check(J_wit > (gv - 1) ** 2, f"Explicit witness L failed strict separation at q={qv}, g={gv}")
            n_3a_tests += 1

print(f"Section 3 done ({n_3a_tests} 60-digit tests; on-curve={n_oncurve}, detached={n_detached}). Failures so far: {len(FAILURES)}")


# ============================================================================
# 4. ADVERSARIAL ATTACK ON PART (3b) f_delta(x, y): BOTH CANDIDATE A & B
# ============================================================================
print("=== [4] Adversarial Global Attack on Part (3b) (Candidates A & B) ===")


def s3_np(t):
    t_c = np.clip(t, 0.0, 1.0)
    val = t_c**4 * (35.0 - 84.0 * t_c + 70.0 * t_c**2 - 20.0 * t_c**3)
    d1 = np.where((t > 0.0) & (t < 1.0), 140.0 * t_c**3 * (1.0 - t_c) ** 3, 0.0)
    d2 = np.where((t > 0.0) & (t < 1.0), 420.0 * t_c**2 * (1.0 - t_c) ** 2 * (1.0 - 2.0 * t_c), 0.0)
    return val, d1, d2


def phi0_np(u):
    den = 1.0 + u**2
    val = u**2 / den
    d1 = 2.0 * u / (den**2)
    d2 = 2.0 * (1.0 - 3.0 * u**2) / (den**3)
    return val, d1, d2


def make_f_delta(q_v: float, g_v: float, variant: str):
    b = 1.0 / math.sqrt(q_v)
    m_q = min(q_v, 1.0 - q_v)
    Delta_max = g_v * (1.0 - q_v) * (g_v - 1.0)
    if variant == "A":
        delta = Delta_max / 30.0
        check(delta < (1.0 - q_v) / 8.0, f"CandA delta >= (1-q)/8 at q={q_v}, g={g_v}")
        M_d = (1.0 - delta) * (1.0 - q_v - delta) - (2.0 - q_v - 2.0 * delta) * delta
        w = 70.0 * math.sqrt(q_v) * delta / (32.0 * M_d - 35.0 * q_v * delta)
        r = (w / 4.0) * math.sqrt(m_q / delta)
    elif variant == "B":
        delta = 0.5 * min((1.0 - q_v) / 10.0, q_v / 6.0, Delta_max / 36.0)
        M_d = (1.0 - delta) * (1.0 - q_v - 3.0 * delta)
        w = (35.0 / 16.0) * math.sqrt(q_v) * delta / (M_d - (35.0 / 32.0) * q_v * delta)
        r = w
    else:
        raise ValueError(variant)
    y0 = b - 0.5 * w
    y1 = (1.0 - g_v * q_v) * b
    check(w > 0 and r > 0 and y0 > y1 > 0, f"Cand{variant} geom params failed at q={q_v}, g={g_v}")
    return delta, M_d, w, y0, r, b, Delta_max


def eval_f_grad_hess_np(x, y, q_v, delta, w, y0, r):
    u = x / r
    t = (y - y0) / w
    p0, p1, p2 = phi0_np(u)
    e0, e1, e2 = s3_np(t)

    phi = delta * (r**2) * p0
    phi_x = delta * r * p1
    phi_xx = delta * p2

    eta = e0
    eta_y = e1 / w
    eta_yy = e2 / (w**2)

    f = 0.5 * (1.0 - delta) * x**2 + 0.5 * q_v * y**2 - 0.5 * phi * eta
    gx = (1.0 - delta) * x - 0.5 * phi_x * eta
    gy = q_v * y - 0.5 * phi * eta_y
    hxx = (1.0 - delta) - 0.5 * phi_xx * eta
    hxy = -0.5 * phi_x * eta_y
    hyy = q_v - 0.5 * phi * eta_yy

    tr = hxx + hyy
    disc = np.sqrt(np.maximum(0.0, (hxx - hyy) ** 2 + 4.0 * hxy**2))
    lmin = 0.5 * (tr - disc)
    lmax = 0.5 * (tr + disc)
    # Algebraically cancelled exact PL surplus (no q^2 y^2 catastrophic cancellation)
    pl_surplus = (
        (1.0 - delta) * (1.0 - delta - q_v) * x**2
        - (1.0 - delta) * x * phi_x * eta
        + 0.25 * (phi_x * eta) ** 2
        + q_v * phi * eta
        - q_v * y * phi * eta_y
        + 0.25 * (phi * eta_y) ** 2
    )
    return f, gx, gy, lmin, lmax, pl_surplus


cases_3b = []
for q_v in [1e-4, 1e-3, 0.01, 0.1, 0.5, 0.9, 0.99, 1.0 - 1e-3, 1.0 - 1e-4]:
    g_cusp = 2.0 / (1.0 + q_v)
    for frac in [0.001, 0.1, 0.5, 0.99, 1.0]:
        g_v = 1.0 + frac * (g_cusp - 1.0)
        cases_3b.append((q_v, g_v))

rng = np.random.default_rng(20261220)
stats = {"A": {"min_lmin": 1e9, "max_lmax": -1e9, "min_pl": 1e9, "min_f": 1e9, "min_ratio_exc": 1e9},
         "B": {"min_lmin": 1e9, "max_lmax": -1e9, "min_pl": 1e9, "min_f": 1e9, "min_ratio_exc": 1e9}}

for variant in ["A", "B"]:
    for q_v, g_v in cases_3b:
        delta, M_d, w, y0, r, b, Delta_max = make_f_delta(q_v, g_v, variant)

        xs = np.concatenate([
            np.array([0.0]),
            np.geomspace(1e-8 * r, 1e3 * r, 60),
            -np.geomspace(1e-8 * r, 1e3 * r, 60),
            r * np.array([-2.0, -math.sqrt(3), -1.0, -1 / math.sqrt(3), 1 / math.sqrt(3), 1.0, math.sqrt(3), 2.0]),
        ])
        ys = np.concatenate([
            np.array([-10.0 * b, -b, 0.0, y0 - 1e-6 * w, y0 + w + 1e-6 * w, 10.0 * b]),
            np.linspace(y0, y0 + w, 81),
        ])
        XX, YY = np.meshgrid(xs, ys, indexing="ij")
        f, gx, gy, lmin, lmax, pl_s = eval_f_grad_hess_np(XX, YY, q_v, delta, w, y0, r)

        min_lmin = float(np.min(lmin))
        max_lmax = float(np.max(lmax))
        min_pl = float(np.min(pl_s))
        min_f = float(np.min(f))

        stats[variant]["min_lmin"] = min(stats[variant]["min_lmin"], min_lmin)
        stats[variant]["max_lmax"] = max(stats[variant]["max_lmax"], max_lmax)
        stats[variant]["min_pl"] = min(stats[variant]["min_pl"], min_pl)
        stats[variant]["min_f"] = min(stats[variant]["min_f"], min_f)

        check(min_lmin > 0.0, f"Cand{variant} not strictly convex at q={q_v}, g={g_v}: min_lmin={min_lmin}")
        check(max_lmax < 1.0, f"Cand{variant} not 1-smooth at q={q_v}, g={g_v}: max_lmax={max_lmax}")
        check(min_pl >= 0.0, f"Cand{variant} PL violated at q={q_v}, g={g_v}: min_pl={min_pl}")
        check(min_f >= 0.0, f"Cand{variant} f < 0 at q={q_v}, g={g_v}: min_f={min_f}")

        # 60-digit mpmath check of single-step ratio at small a > 0
        qm, gm = mp.mpf(str(q_v)), mp.mpf(str(g_v))
        bm = 1 / mp.sqrt(qm)
        mqm = min(qm, 1 - qm)
        Dmax_m = gm * (1 - qm) * (gm - 1)
        if variant == "A":
            dm = Dmax_m / 30
            Md_m = (1 - dm) * (1 - qm - dm) - (2 - qm - 2 * dm) * dm
            wm = 70 * mp.sqrt(qm) * dm / (32 * Md_m - 35 * qm * dm)
            rm = (wm / 4) * mp.sqrt(mqm / dm)
        else:
            dm = mp.mpf("0.5") * min((1 - qm) / 10, qm / 6, Dmax_m / 36)
            Md_m = (1 - dm) * (1 - qm - 3 * dm)
            wm = (mp.mpf(35) / 16) * mp.sqrt(qm) * dm / (Md_m - (mp.mpf(35) / 32) * qm * dm)
            rm = wm
        y0m = bm - wm / 2
        a_m = min(rm * mp.mpf("1e-6"), mp.mpf("1e-6"))

        def eval_mp(xv, yv):
            uv = xv / rm
            tv = (yv - y0m) / wm
            p0 = uv**2 / (1 + uv**2)
            p1 = 2 * uv / (1 + uv**2) ** 2
            if tv <= 0:
                e0, e1 = mp.mpf(0), mp.mpf(0)
            elif tv >= 1:
                e0, e1 = mp.mpf(1), mp.mpf(0)
            else:
                e0 = tv**4 * (35 - 84 * tv + 70 * tv**2 - 20 * tv**3)
                e1 = 140 * tv**3 * (1 - tv) ** 3
            phi_v = dm * rm**2 * p0
            phix_v = dm * rm * p1
            fv = (1 - dm) * xv**2 / 2 + qm * yv**2 / 2 - phi_v * e0 / 2
            gxv = (1 - dm) * xv - phix_v * e0 / 2
            gyv = qm * yv - phi_v * (e1 / wm) / 2
            return fv, gxv, gyv

        f0m, gx0m, gy0m = eval_mp(a_m, bm)
        x1x, x1y = a_m - gm * gx0m, bm - gm * gy0m
        check(x1y < y0m, f"Cand{variant} x1_y >= y0 at q={q_v}, g={g_v}")
        f1m, _, _ = eval_mp(x1x, x1y)
        ratio = f1m / f0m
        base = (1 - gm * qm) ** 2
        exc_scaled = (ratio - base) / (a_m**2)
        stats[variant]["min_ratio_exc"] = min(stats[variant]["min_ratio_exc"], float(exc_scaled / Dmax_m))
        check(ratio > base, f"Cand{variant} ratio <= (1-gq)^2 at q={q_v}, g={g_v}")
        check(exc_scaled >= mp.mpf("0.499") * Dmax_m, f"Cand{variant} scaled excess < 0.5*Delta_max at q={q_v}, g={g_v}: {exc_scaled/Dmax_m}")

for v in ["A", "B"]:
    print(f"  Cand{v} summary: {stats[v]}")

# Adversarial continuous optimization hunting for ANY PL/Hessian violation in CandA + raw 60-digit mpmath audit at worst point
print("  Running Nelder-Mead adversarial hunt on CandA (with 60-digit raw mpmath audit)...")
for q_v, g_v in [(1e-3, 1.5), (0.5, 4.0 / 3.0), (0.999, 1.0005), (0.01, 2.0 / 1.01), (0.99, 2.0 / 1.99)]:
    delta, M_d, w, y0, r, b, Delta_max = make_f_delta(q_v, g_v, "A")

    def obj_pl(xy):
        xv, yv = xy
        _, _, _, _, _, pl_s = eval_f_grad_hess_np(np.array([xv]), np.array([yv]), q_v, delta, w, y0, r)
        # Scale by Phi_0(x/r) * r^2 (exact leading scale as x -> 0)
        u = xv / r
        denom = (r * r) * (u * u / (1.0 + u * u)) + 1e-300
        return float(pl_s[0]) / denom

    def obj_lmax(xy):
        xv, yv = xy
        _, _, _, _, lmax, _ = eval_f_grad_hess_np(np.array([xv]), np.array([yv]), q_v, delta, w, y0, r)
        return -float(lmax[0])

    def obj_lmin(xy):
        xv, yv = xy
        _, _, _, lmin, _, _ = eval_f_grad_hess_np(np.array([xv]), np.array([yv]), q_v, delta, w, y0, r)
        return float(lmin[0])

    worst_pl = (1e9, None)
    for trial in range(10):
        x_init = r * rng.uniform(-3.0, 3.0)
        y_init = y0 + w * rng.uniform(0.0, 1.0)
        res_pl = opt.minimize(obj_pl, [x_init, y_init], method="Nelder-Mead", options={"xatol": 1e-12, "fatol": 1e-12})
        check(res_pl.fun >= 0.0, f"Adversarial PL hunt found <0 at q={q_v}, g={g_v}: {res_pl.fun} at {res_pl.x}")
        if abs(res_pl.x[0]) > 1e-12 * r:
            check(res_pl.fun > 0.0, f"Adversarial PL hunt found <=0 at x!=0 for q={q_v}, g={g_v}: {res_pl.fun} at {res_pl.x}")
        if res_pl.fun < worst_pl[0]:
            worst_pl = (res_pl.fun, res_pl.x)
        res_lmax = opt.minimize(obj_lmax, [x_init, y_init], method="Nelder-Mead")
        check(-res_lmax.fun < 1.0, f"Adversarial lmax hunt found >=1 at q={q_v}, g={g_v}: {-res_lmax.fun}")
        res_lmin = opt.minimize(obj_lmin, [x_init, y_init], method="Nelder-Mead")
        check(res_lmin.fun > 0.0, f"Adversarial lmin hunt found <=0 at q={q_v}, g={g_v}: {res_lmin.fun}")

    # Direct pairwise 1-smoothness test on 500 random point pairs
    p1x = r * rng.uniform(-5.0, 5.0, 500)
    p1y = y0 + w * rng.uniform(-2.0, 3.0, 500)
    p2x = r * rng.uniform(-5.0, 5.0, 500)
    p2y = y0 + w * rng.uniform(-2.0, 3.0, 500)
    _, gx1, gy1, _, _, _ = eval_f_grad_hess_np(p1x, p1y, q_v, delta, w, y0, r)
    _, gx2, gy2, _, _, _ = eval_f_grad_hess_np(p2x, p2y, q_v, delta, w, y0, r)
    dg = np.hypot(gx1 - gx2, gy1 - gy2)
    dp = np.hypot(p1x - p2x, p1y - p2y)
    check(bool(np.all(dg <= dp + 1e-13 * np.maximum(1.0, dp))), f"Pairwise 1-smoothness failed at q={q_v}, g={g_v}")

    # Raw uncancelled 60-digit mpmath check at worst_pl point!
    xw, yw = mp.mpf(str(worst_pl[1][0])), mp.mpf(str(worst_pl[1][1]))
    qm, gm = mp.mpf(str(q_v)), mp.mpf(str(g_v))
    bm = 1 / mp.sqrt(qm)
    mqm = min(qm, 1 - qm)
    dm = gm * (1 - qm) * (gm - 1) / 30
    Md_m = (1 - dm) * (1 - qm - dm) - (2 - qm - 2 * dm) * dm
    wm = 70 * mp.sqrt(qm) * dm / (32 * Md_m - 35 * qm * dm)
    rm = (wm / 4) * mp.sqrt(mqm / dm)
    y0m = bm - wm / 2
    uv = xw / rm
    tv = (yw - y0m) / wm
    p0 = uv**2 / (1 + uv**2)
    p1 = 2 * uv / (1 + uv**2) ** 2
    e0 = mp.mpf(0) if tv <= 0 else (mp.mpf(1) if tv >= 1 else tv**4 * (35 - 84 * tv + 70 * tv**2 - 20 * tv**3))
    e1 = mp.mpf(0) if (tv <= 0 or tv >= 1) else 140 * tv**3 * (1 - tv) ** 3
    phi_v = dm * rm**2 * p0
    phix_v = dm * rm * p1
    fv = (1 - dm) * xw**2 / 2 + qm * yw**2 / 2 - phi_v * e0 / 2
    gxv = (1 - dm) * xw - phix_v * e0 / 2
    gyv = qm * yw - phi_v * (e1 / wm) / 2
    raw_pl = gxv**2 + gyv**2 - 2 * qm * fv
    check(raw_pl >= 0, f"60-digit RAW PL violated at worst point for q={q_v}, g={g_v}: raw_pl={raw_pl}")

print(f"Section 4 done. Failures so far: {len(FAILURES)}")


# ============================================================================
# 5. STACK A PURE-PYTHON FRACTION ZERO-FLOAT CERTIFICATE (CANDIDATE A)
# ============================================================================
print("=== [5] Pure-Python fractions.Fraction Zero-Float Certificates ===")
exact_cases = [
    (Fraction(1, 4), Fraction(8, 5)),
    (Fraction(1, 4), Fraction(5, 4)),
    (Fraction(4, 9), Fraction(18, 13)),
    (Fraction(9, 16), Fraction(32, 25)),
    (Fraction(1, 100), Fraction(200, 101)),
    (Fraction(81, 100), Fraction(200, 181)),
]

for qF, gF in exact_cases:
    sq_num = math.isqrt(qF.numerator)
    sq_den = math.isqrt(qF.denominator)
    assert sq_num * sq_num == qF.numerator and sq_den * sq_den == qF.denominator
    sqrt_q = Fraction(sq_num, sq_den)
    bF = Fraction(1, 1) / sqrt_q
    mF = min(qF, 1 - qF)
    DmaxF = gF * (1 - qF) * (gF - 1)
    k = 1
    while mF / (k * k) > DmaxF / 30 or mF / (k * k) > (1 - qF) / 8:
        k += 1
    dF = mF / (k * k)
    MdF = (1 - dF) * (1 - qF - dF) - (2 - qF - 2 * dF) * dF
    wF = (70 * sqrt_q * dF) / (32 * MdF - 35 * qF * dF)
    y0F = bF - wF / 2
    rF = (wF / 4) * k

    check(MdF > (1 - qF) / 2, f"Frac MdF bound failed at q={qF}")
    check(32 * MdF - 35 * qF * dF > 8 * (1 - qF), f"Frac denom bound failed at q={qF}")
    y1F = (1 - gF * qF) * bF
    check(y0F > y1F > 0, f"Frac y0 > y1 > 0 failed at q={qF}")

    aF = min(rF / 10000, Fraction(1, 10000))
    uF = aF / rF
    p0F = uF * uF / (1 + uF * uF)
    p1F = 2 * uF / (1 + uF * uF) ** 2
    phiF = dF * rF * rF * p0F
    phixF = dF * rF * p1F
    eta_b = Fraction(1, 2)
    etay_b = Fraction(35, 16) / wF

    f0F = (1 - dF) * aF * aF / 2 + qF * bF * bF / 2 - phiF * eta_b / 2
    gx0F = (1 - dF) * aF - phixF * eta_b / 2
    gy0F = qF * bF - phiF * etay_b / 2
    x1xF = aF - gF * gx0F
    x1yF = bF - gF * gy0F
    check(x1yF < y0F, f"Frac x1y >= y0 at q={qF}, g={gF}")
    f1F = (1 - dF) * x1xF * x1xF / 2 + qF * x1yF * x1yF / 2
    baseF = (1 - gF * qF) ** 2
    check(f0F > 0 and f1F > baseF * f0F, f"Frac exact separation failed at q={qF}, g={gF}")

print(f"Section 5 done ({len(exact_cases)} exact zero-float Fraction witnesses). Failures so far: {len(FAILURES)}")


# ============================================================================
# 6. ADVERSARIAL RANDOM CURVE TEST OF PART (2) UPPER BOUNDS
# ============================================================================
print("=== [6] Adversarial Curve Test of Part (2) ===")
for trial in range(200):
    q_v = float(rng.uniform(0.01, 0.99))
    qt_v = q_v / (1.0 - q_v)
    g_ncvx_v = 0.5 * (1.0 + math.sqrt((9.0 - 7.0 * q_v) / (1.0 + q_v)))
    g_cvx_v = (2.0 * q_v - 1.0 + math.sqrt(1.0 + 4.0 * q_v - 4.0 * q_v**2)) / (2.0 * q_v)
    L_v = float(rng.uniform(0.0, 1.0 / qt_v))
    f0_v = 0.5 + 0.5 * qt_v * L_v**2

    g_n = float(rng.uniform(g_ncvx_v, 2.0 - q_v))
    s_n = 2.0 * g_n * q_v * L_v / ((1.0 + q_v) * g_n + 1.0 - q_v)
    w_norm_sq = s_n**2
    X_max = 0.25 * w_norm_sq - qt_v * L_v * s_n + 0.5 * qt_v * s_n**2
    ub_n = 0.5 * qt_v * (L_v - s_n) ** 2 + 0.5 * (w_norm_sq + 2.0 * (g_n - 1.0) * X_max + (g_n - 1.0) ** 2)
    check(ub_n <= (g_n - 1.0) ** 2 * f0_v + 1e-13, f"Part 2 NCVX curve violation: {ub_n} > {(g_n-1)**2*f0_v}")

    g_c = float(rng.uniform(g_cvx_v, 2.0 - q_v))
    s_c = g_c * q_v * L_v / (1.0 - q_v + g_c * q_v)
    X_max_c = -qt_v * L_v * s_c + 0.5 * qt_v * s_c**2
    ub_c = 0.5 * qt_v * (L_v - s_c) ** 2 + 0.5 * (s_c**2 + 2.0 * (g_c - 1.0) * X_max_c + (g_c - 1.0) ** 2)
    check(ub_c <= (g_c - 1.0) ** 2 * f0_v + 1e-13, f"Part 2 CVX curve violation: {ub_c} > {(g_c-1)**2*f0_v}")

print(f"Section 6 done. Total failures: {len(FAILURES)}, elapsed: {time.time() - t0:.2f}s")
if FAILURES:
    print("FAILURES:")
    for f in FAILURES[:20]:
        print(" -", f)
    sys.exit(1)
else:
    print("ALL ADVERSARIAL CHECKS PASSED (ZERO FAILURES).")
    sys.exit(0)

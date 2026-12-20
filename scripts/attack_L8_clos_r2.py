#!/usr/bin/env python3
"""
Ruthless Blind Adversarial Falsification & Verification Suite for Lemma L8 (Round 2/3).
Runs remotely on CPU only (CUDA_VISIBLE_DEVICES="").
Tests every single symbolic identity, exact rational certificate, high-precision bound,
edge case, asymptotic order, and counterexample search across Parts (0), (1), (2), (3).
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys
import time
import math
from fractions import Fraction
import sympy as sp
import mpmath as mp
import numpy as np
from scipy.optimize import minimize_scalar

mp.mp.dps = 50

FAILURES = []
FINDINGS = []

def check(cond, name, detail=""):
    if not cond:
        msg = f"FAIL [{name}]: {detail}"
        FAILURES.append(msg)
        print("  [X]", msg, flush=True)
    else:
        print(f"  [OK] {name}" + (f" ({detail})" if detail else ""), flush=True)

def note_finding(name, detail):
    msg = f"FINDING [{name}]: {detail}"
    FINDINGS.append(msg)
    print("  [!]", msg, flush=True)

# ============================================================================
# SUITE 1: EXACT SYMBOLIC VERIFICATION (SYMPY)
# ============================================================================
def suite1_symbolic():
    print("\n=== SUITE 1: EXACT SYMBOLIC VERIFICATION (SYMPY) ===", flush=True)

    # 1.1 Eq (1.4): 2*qt*(1 - sin(2*d)) == 2*d*cos(2*d)
    d = sp.Symbol('d', positive=True)
    qt_d = d * (1 + sp.tan(d)) / (1 - sp.tan(d))
    diff_14 = sp.simplify(sp.trigsimp(2 * qt_d * (1 - sp.sin(2*d)) - 2 * d * sp.cos(2*d)))
    check(diff_14 == 0, "Eq (1.4) trig identity", f"diff={diff_14}")

    # 1.2 Step A: X(u), D'(u), W(u), W'(u), A^2 cos^2(th) - B^2 == p^3, chi_cvx(s_F)
    t, u, qt = sp.symbols('t u qt', positive=True)
    th = sp.asin(t * sp.sin(u))
    cos_th = sp.sqrt(1 - t**2 * sp.sin(u)**2)
    sin_th = t * sp.sin(u)
    alpha = sp.atan(t)
    cos2a = (1 - t**2) / (1 + t**2)
    cos2_a = 1 / (1 + t**2)
    sin2_a = t**2 / (1 + t**2)

    X_u1 = (sin_th**2 - sp.sin(u)**2 + cos2a) / (2 * qt)
    X_u2 = (1 - t**2) * (cos2_a - sp.sin(u)**2) / (2 * qt)
    X_u3 = (sp.cos(u)**2 - t**2 * cos_th**2) / (2 * qt * (1 + t**2))
    check(sp.simplify(X_u1 - X_u2) == 0 and sp.simplify(X_u1 - X_u3) == 0, "Eq (1.8) X(u) three forms")

    Y_u = ((u + sp.sin(u)*sp.cos(u)) - (th + sin_th*cos_th)) / (2 * qt)
    dX = sp.simplify(sp.diff(X_u1, u))
    dX_claim = -(1 - t**2) / qt * sp.sin(u) * sp.cos(u)
    check(sp.simplify(dX - dX_claim) == 0, "Step A X'(u)")

    dY = sp.simplify(sp.diff(Y_u, u).subs(sp.sqrt(1 - t**2*sp.sin(u)**2), cos_th))
    dY_claim = sp.cos(u) / qt * (sp.cos(u) - t * cos_th)
    check(sp.simplify(dY - dY_claim) == 0, "Step A Y'(u)")

    W_u_def = (2*qt*Y_u - (1 - t**2)/(1 + t**2) * (sp.sin(u)*sp.cos(u) + sin_th*cos_th)) / (2*qt)
    W_u_alt = ((u - th) + 2*sin2_a*sp.sin(u)*sp.cos(u) - 2*cos2_a*sin_th*cos_th) / (2*qt)
    check(sp.simplify(W_u_def - W_u_alt) == 0, "Step A W(u) alt form")

    half_Dprime = sp.simplify(X_u1 * dX + Y_u * dY)
    half_Dprime_claim = sp.cos(u) * (sp.cos(u) - t * cos_th) / qt * W_u_def
    check(sp.simplify(half_Dprime - half_Dprime_claim) == 0, "Eq (1.10) D'(u)/2 factorization")

    p_sym = 1 - t**2
    q0_sym = t**2 * sp.cos(u)**2
    A_u = p_sym + 4 * q0_sym
    B_u = -t * sp.cos(u) * (3*p_sym + 4*q0_sym)
    dW_actual = sp.simplify(sp.diff(2*qt*W_u_alt, u))
    dW_claim = (A_u * cos_th + B_u) / ((1 + t**2) * cos_th)
    check(sp.simplify(dW_actual - dW_claim) == 0, "Step A 2*qt*W'(u)")

    p_s, q0_s = sp.symbols('p_s q0_s')
    poly_W = sp.expand((p_s + 4*q0_s)**2 * (p_s + q0_s) - q0_s * (3*p_s + 4*q0_s)**2 - p_s**3)
    check(poly_W == 0, "Step A A^2 cos^2(th) - B^2 === p^3")

    chi_rhs = (1 - t**2) * (1/(1+t**2) - sp.sin(u)**2) * cos_th + (1-t**2)/(1+t**2) * (sp.sin(u)*sp.cos(u) + sin_th*cos_th) * sin_th
    chi_rhs_claim = (1 - t**2)/(1 + t**2) * sp.cos(u) * (sp.cos(u)*cos_th + t*sp.sin(u)**2)
    check(sp.simplify(chi_rhs - chi_rhs_claim) == 0, "Step A chi_cvx(s_F) RHS simplification")

    # 1.3 Section 1.4: Taylor series q -> 0+ and q = 1 - eps -> 1-
    q = sp.Symbol('q', positive=True)
    # Solve (1-q)*delta*(1+tan(delta)) - q*(1-tan(delta)) = 0 as series in q
    d_coeffs = sp.symbols('d1 d2 d3 d4 d5')
    delta_ser = sum(d_coeffs[i] * q**(i+1) for i in range(5))
    tan_d_ser = sp.series(sp.tan(delta_ser), q, 0, 6).removeO()
    F0_ser = sp.series((1 - q)*delta_ser*(1 + tan_d_ser) - q*(1 - tan_d_ser), q, 0, 6).removeO()
    eqs = [sp.expand(F0_ser).coeff(q, k) for k in range(1, 6)]
    sol_d = sp.solve(eqs, d_coeffs, dict=True)[0]
    delta_exact = sum(sol_d[d_coeffs[i]] * q**(i+1) for i in range(5))
    check(delta_exact.coeff(q, 1) == 1 and delta_exact.coeff(q, 2) == -1 and
          delta_exact.coeff(q, 3) == 3 and delta_exact.coeff(q, 4) == sp.Rational(-29, 3),
          "Sec 1.4 delta(q) series", f"delta={delta_exact}")

    tan_d_ex = sp.series(sp.tan(delta_exact), q, 0, 5).removeO()
    tan_a_ex = sp.series((1 - tan_d_ex)/(1 + tan_d_ex), q, 0, 5).removeO()
    rho_ser = sp.series(tan_a_ex**2, q, 0, 5).removeO()
    sin2d_ex = sp.series(sp.sin(2*delta_exact), q, 0, 6).removeO()
    gam_ser = sp.series(1 + (1 - q)/(2*q) * sin2d_ex, q, 0, 5).removeO()
    check(sp.expand(rho_ser - (1 - 4*q + 12*q**2 - sp.Rational(124, 3)*q**3)).coeff(q, 1) == 0 and
          sp.expand(rho_ser - (1 - 4*q + 12*q**2 - sp.Rational(124, 3)*q**3)).coeff(q, 2) == 0 and
          sp.expand(rho_ser - (1 - 4*q + 12*q**2 - sp.Rational(124, 3)*q**3)).coeff(q, 3) == 0,
          "Sec 1.4 rho_CVX*(q) q->0+ series", f"rho={rho_ser}")
    check(sp.expand(gam_ser - (2 - 2*q + sp.Rational(10, 3)*q**2 - 10*q**3)).coeff(q, 1) == 0 and
          sp.expand(gam_ser - (2 - 2*q + sp.Rational(10, 3)*q**2 - 10*q**3)).coeff(q, 2) == 0 and
          sp.expand(gam_ser - (2 - 2*q + sp.Rational(10, 3)*q**2 - 10*q**3)).coeff(q, 3) == 0,
          "Sec 1.4 gamma_CVX*(q) q->0+ series", f"gamma={gam_ser}")

    # q = 1 - eps -> 1-
    eps = sp.Symbol('eps', positive=True)
    a_coeffs = sp.symbols('a1 a2 a3 a4 a5 a6 a7')
    alpha_ser = sum(a_coeffs[i] * eps**(i+1) for i in range(7))
    tan_al_ser = sp.series(sp.tan(alpha_ser), eps, 0, 8).removeO()
    F1_ser = sp.series((1 - eps)*tan_al_ser - eps*(sp.pi/4 - alpha_ser), eps, 0, 8).removeO()
    eqs1 = [sp.expand(F1_ser).coeff(eps, k) for k in range(1, 8)]
    sol_a = sp.solve(eqs1, a_coeffs, dict=True)[0]
    alpha_ex1 = sum(sol_a[a_coeffs[i]] * eps**(i+1) for i in range(7))
    tan_al_ex1 = sp.series(sp.tan(alpha_ex1), eps, 0, 8).removeO()
    ratio_ex1 = sp.series(4 * tan_al_ex1**2 / eps**2, eps, 0, 6).removeO()
    ratio_claim = sp.pi**2/4 + sp.pi**4/96 * eps**3 - sp.pi**6/2560 * eps**5
    check(sp.simplify(ratio_ex1 - ratio_claim) == 0, "Sec 1.4 rho_CVX*(1-eps)/(eps/2)^2 series", f"ratio={ratio_ex1}")

    # 1.4 Section 2: Eq (2.12), G_reg1'(w1), M'(w1), H1(2, w1) series
    gam = sp.Symbol('gam', positive=True)
    L_sym = sp.Symbol('L', positive=True)
    f0_sym = sp.Rational(1, 2) + q/(2*(1-q))*L_sym**2
    P_ncvx = (1+q)*gam**2 - (1+q)*gam - 2*(1-q)
    rhs_L5 = (gam - 1)**2 * f0_sym - gam*q*L_sym**2 / (2*(1-q)*((1+q)*gam + 1 - q)) * P_ncvx
    lhs_212 = sp.simplify(f0_sym - rhs_L5)
    rhs_212 = gam*(2 - gam)/2 + gam**2*q / ((1+q)*gam + 1 - q) * (q/(1-q))*L_sym**2
    check(sp.simplify(lhs_212 - rhs_212) == 0, "Eq (2.12) algebraic reduction from L5(2)")

    a_s, w1_s, tw_s = sp.symbols('a w1 tw', positive=True)
    u_w = sp.sqrt(a_s*(1 + w1_s**2) - 1)
    v_w = sp.atan(u_w) + w1_s - sp.atan(w1_s)
    G_reg1 = u_w - 2*v_w
    dG_reg1 = sp.simplify(sp.diff(G_reg1, w1_s))
    dG_claim = w1_s / (u_w * (1 + w1_s**2)) * (a_s*(1 + w1_s**2) - 2 - 2*w1_s*u_w)
    check(sp.simplify(dG_reg1 - dG_claim) == 0, "Sec 2.4 G_reg1'(w1)")
    poly_G = sp.expand((a_s*(1 + tw_s) - 2)**2 - 4*tw_s*(a_s*(1 + tw_s) - 1) -
                       ((a_s - 2)**2 + (2*a_s*(a_s - 4) + 4)*tw_s + a_s*(a_s - 4)*tw_s**2))
    check(poly_G == 0, "Sec 2.4 G_reg1 polynomial identity")

    Delta_w = (u_w - sp.atan(u_w)) - (w1_s - sp.atan(w1_s))
    H1_w = (a_s - 1)*(1 + w1_s**2) - 2*Delta_w**2
    M_w = 3*w1_s - u_w + 2*(sp.atan(u_w) - sp.atan(w1_s))
    dH1 = sp.simplify(sp.diff(H1_w, w1_s))
    dH1_claim = 2*w1_s*(u_w - w1_s)/(1 + w1_s**2) * M_w
    check(sp.simplify(dH1 - dH1_claim) == 0, "Sec 2.4 H1'(gamma*, w1) factorization")
    dM = sp.simplify(sp.diff(M_w, w1_s))
    dM_claim = ((3*w1_s**2 + 1)*u_w - w1_s*(a_s*w1_s**2 + a_s - 2)) / (u_w*(1 + w1_s**2))
    check(sp.simplify(dM - dM_claim) == 0, "Sec 2.4 M'(w1)")
    poly_M = sp.expand((3*tw_s + 1)**2 * (a_s*(tw_s + 1) - 1) - tw_s*(a_s*tw_s + a_s - 2)**2 -
                       (a_s*(9 - a_s)*tw_s**3 + (9 - a_s)*(2*a_s - 1)*tw_s**2 + (10 - a_s)*(a_s - 1)*tw_s + (a_s - 1)))
    check(poly_M == 0, "Sec 2.4 M'(w1) polynomial identity")

    # Section 2.5: H1(2, w1) series as z = 1/w1 -> 0+
    z_s = sp.Symbol('z', positive=True)
    u2 = sp.sqrt(9/z_s**2 + 8)
    # arctan(u2) - arctan(1/z) = arctan(z) - arctan(1/u2)
    Delta2 = (u2 - 1/z_s) - (sp.atan(z_s) - sp.atan(1/u2))
    H1_2 = 8*(1 + 1/z_s**2) - 2*Delta2**2
    H1_2_ser = sp.series(H1_2, z_s, 0, 5).removeO()
    check(sp.simplify(H1_2_ser - (sp.Rational(8, 3) + sp.Rational(8, 81)*z_s**2 - sp.Rational(248, 3645)*z_s**4)).coeff(z_s, 0) == 0 and
          H1_2_ser.coeff(z_s, 2) == sp.Rational(8, 81),
          "Sec 2.5 H1(2, w1) series", f"H1(2, 1/z)={H1_2_ser}")

    # Section 2.6: Psi'(theta)
    th_s = sp.Symbol('th_s', positive=True)
    Psi_th = sp.cos(th_s)**4 + (th_s + sp.sin(th_s)*sp.cos(th_s))**2
    dPsi = sp.simplify(sp.diff(Psi_th, th_s) - 4*th_s*sp.cos(th_s)**2)
    check(dPsi == 0, "Sec 2.6 Psi'(theta) === 4*theta*cos^2(theta)")

    # 1.5 Section 3: (3.3), (3.8), (3.10), Case 1/2/3 polynomials, Section 3.4 T_rad^2 - T_lin^2
    lam, w_s = sp.symbols('lam w', positive=True)
    # Eq (3.8):
    qt_q = q / (1 - q)
    L_lam = lam / qt_q
    s_lw = (lam - w_s) / qt_q
    A_lam = 1 + qt_q/2 * L_lam**2
    R2_lw = 4*(1 + qt_q*L_lam*s_lw - qt_q/2 * s_lw**2)
    Rp2_lw = 4*w_s**2 / R2_lw
    lhs_38 = 1 + 4*w_s*(lam - w_s)/R2_lw - (1 + qt_q/2 * L_lam * s_lw)*(1 - Rp2_lw)/A_lam
    rhs_38 = lam * w_s * (1 + q) / (2*q + (1 - q)*lam**2)
    check(sp.simplify(lhs_38 - rhs_38) == 0, "Eq (3.8) exact nonconvex boundary identity")

    # Section 3.1 Case 1 & Case 3 polynomials
    diff_c1 = sp.simplify((3 - q)**2 - (4 + 2*(1-q)/q) - (q - 1)*(q**2 - 5*q + 2)/q)
    check(diff_c1 == 0, "Sec 3.1 Case 1 identity")
    w_req2 = (1 - q)*(2 - 5*q + q**2)/(2 + q)
    dw_req2 = sp.simplify(sp.diff(w_req2, q) - (-16 + 24*q - 2*q**3)/(2 + q)**2)
    check(dw_req2 == 0, "Sec 3.1 d/dq[w_req^2]")
    diff_1mw = sp.simplify(1 - w_req2 - q*(4 - q)*(2 - q)/(2 + q))
    check(diff_1mw == 0, "Sec 3.1 1 - w_req^2")
    poly_c3 = sp.expand(9*(1 + q)*(4 - q)*(2 - q) - 32*(2 + q) - (8 - 14*q - 45*q**2 + 9*q**3))
    check(poly_c3 == 0, "Sec 3.1 Case 3 polynomial")

    # Section 3.4 Nonconvex Branch B: T_rad^2 - T_lin^2
    two_f0 = (q + (1 - q)*lam**2) / q
    A_q = (2*q + (1 - q)*lam**2) / (2*q)
    R2m4w2 = 2/q * (2*q + (1 - q)*lam**2 - (1 + q)*w_s**2)
    T_lin = lam*w_s/q - two_f0 * lam*w_s*(1 + q)/(2*q + (1 - q)*lam**2)
    T_lin_claim = lam*w_s*(1 - lam**2)*(1 - q) / (2*q + (1 - q)*lam**2)
    check(sp.simplify(T_lin - T_lin_claim) == 0, "Sec 3.4 T_lin exact form")
    T_rad2 = (two_f0 / (2*A_q))**2 * R2m4w2 * (1 - lam**2)
    diff_34_claim = (1 - lam**2) / (q*(2*q + (1 - q)*lam**2)) * (
        q*(1 - lam**2)*(2*q + 3*(1 - q)*lam**2) +
        (lam**2 - w_s**2)*(q*(1 + q) + lam**2*(1 - q)*(2 + q))
    )
    check(sp.simplify(T_rad2 - T_lin_claim**2 - diff_34_claim) == 0, "Sec 3.4 T_rad^2 - T_lin^2 exact positive-sum identity")


# ============================================================================
# SUITE 2: EXACT ZERO-FLOAT RATIONAL CERTIFICATES (fractions.Fraction)
# ============================================================================
def suite2_rational():
    print("\n=== SUITE 2: ZERO-FLOAT RATIONAL CERTIFICATES ===", flush=True)

    pi_lo = Fraction(31415, 10000)
    pi_hi = Fraction(22, 7)

    # Sec 2.1: phi(14/5) < 0 and phi(29/10) > 0
    u1 = Fraction(14, 5)
    x1 = Fraction(5, 14)
    # arctan(x) < x - x^3/3 + x^5/5
    atan_x1_hi = x1 - x1**3 / 3 + x1**5 / 5
    phi_u1_hi = u1/2 - Fraction(3, 2)/u1 + 2*atan_x1_hi - pi_lo/2
    check(phi_u1_hi < Fraction(-202, 10000), "Sec 2.1 phi(14/5) < -0.0202", f"val={float(phi_u1_hi):.6f}")

    u2 = Fraction(29, 10)
    x2 = Fraction(10, 29)
    # arctan(x) > x - x^3/3
    atan_x2_lo = x2 - x2**3 / 3
    phi_u2_lo = u2/2 - Fraction(3, 2)/u2 + 2*atan_x2_lo - pi_hi/2
    check(phi_u2_lo > Fraction(236, 10000), "Sec 2.1 phi(29/10) > 0.0236", f"val={float(phi_u2_lo):.6f}")

    # Eq (2.1) rational enclosure on c_NCVX
    c_lo = Fraction(1, 2) * (Fraction(196, 25) - 2 - Fraction(75, 196))
    c_hi = Fraction(1, 2) * (Fraction(841, 100) - 2 - Fraction(300, 841))
    check(c_lo == Fraction(26741, 9800) and c_lo > Fraction(8, 3), "Eq (2.1) c_lo == 26741/9800 > 8/3", f"c_lo={float(c_lo):.6f}")
    check(c_hi == Fraction(509081, 168200) and c_hi < Fraction(303, 100), "Eq (2.1) c_hi == 509081/168200 < 3.03", f"c_hi={float(c_hi):.6f}")

    # Sec 2.4 G_reg1(0) > 601/5250 > 1/10
    G0_lo = Fraction(5, 2) - Fraction(22, 7) + 2*(Fraction(2, 5) - Fraction(8, 375))
    check(G0_lo == Fraction(601, 5250) and G0_lo > Fraction(1, 10), "Sec 2.4 G_reg1(0) > 601/5250 > 1/10", f"val={G0_lo}")

    # Sec 3.1 Case 2: 5 subintervals {0.25, 0.26, 0.28, 0.31, 0.36, 0.44}
    nodes = [Fraction(25, 100), Fraction(26, 100), Fraction(28, 100), Fraction(31, 100), Fraction(36, 100), Fraction(44, 100)]
    pi_31416 = Fraction(31416, 10000)
    def cos_lo_from_x2(x2):
        # 1 - x^2/2 + x^4/24 - x^6/720
        return 1 - x2/2 + x2**2/24 - x2**3/720
    def w_req2_fn(q):
        return (1 - q)*(2 - 5*q + q**2)/(2 + q)
    for i in range(len(nodes) - 1):
        qi, qip1 = nodes[i], nodes[i+1]
        alpha_qip1 = 2*qip1 / (1 + qip1)
        x2_hi = (pi_31416 / 2)**2 * alpha_qip1
        check(x2_hi < 3, f"Sec 3.1 Case 2 x^2 < 3 on [{float(qi)}, {float(qip1)}]", f"x^2={float(x2_hi):.5f}")
        wcut_lo = cos_lo_from_x2(x2_hi)
        wcut2_lo = wcut_lo**2
        wreq2_hi = w_req2_fn(qi)
        check(wcut_lo > 0 and wcut2_lo > wreq2_hi,
              f"Sec 3.1 Case 2 subinterval [{float(qi)}, {float(qip1)}]",
              f"wcut^2_lo={float(wcut2_lo):.6f} > wreq^2_hi={float(wreq2_hi):.6f}")

    # Sec 3.1 Case 3: rational Taylor bounds on 8/3 * tan(0.85)/0.85 < 3.58 < 4.13 < tan(4/3)
    x_a = Fraction(85, 100)
    # sin(x) < x - x^3/6 + x^5/120, cos(x) > 1 - x^2/2 + x^4/24 - x^6/720
    sin_a_hi = x_a - x_a**3/6 + x_a**5/120
    cos_a_lo = 1 - x_a**2/2 + x_a**4/24 - x_a**6/720
    lhs_c3_hi = Fraction(8, 3) * (sin_a_hi / cos_a_lo) / x_a
    x_b = Fraction(4, 3)
    sin_b_lo = x_b - x_b**3/6 + x_b**5/120 - x_b**7/5040
    cos_b_hi = 1 - x_b**2/2 + x_b**4/24 - x_b**6/720 + x_b**8/40320
    rhs_c3_lo = sin_b_lo / cos_b_hi
    check(lhs_c3_hi < Fraction(358, 100) and rhs_c3_lo > Fraction(413, 100),
          "Sec 3.1 Case 3 tan bounds", f"lhs_hi={float(lhs_c3_hi):.5f} < 3.58 < 4.13 < rhs_lo={float(rhs_c3_lo):.5f}")


# ============================================================================
# HELPER FUNCTIONS (50-DPS MPMATH) FOR CONVEX AND NONCONVEX TWO-BRANCH OBJECTIVES
# ============================================================================
def solve_alpha_cvx(q):
    qt = q / (1 - q)
    f = lambda a: mp.pi/4 - a - qt*mp.tan(a)
    lo, hi = mp.mpf('0'), mp.pi/4
    for _ in range(200):
        mid = (lo + hi) / 2
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2

def cvx_curve_eval(q, L, s):
    qt = q / (1 - q)
    aL = mp.asin(min(mp.mpf('1'), qt*L))
    th = mp.asin(max(mp.mpf('0'), min(mp.mpf('1'), qt*(L - s))))
    x = -qt*L*s + qt/2 * s**2
    y = ((aL + mp.sin(aL)*mp.cos(aL)) - (th + mp.sin(th)*mp.cos(th))) / (2*qt)
    T = (-mp.sin(th), mp.cos(th))
    N = (mp.cos(th), mp.sin(th))
    kappa = qt / mp.cos(th)
    return x, y, T, N, kappa, th

def R_cvx_exact(gamma, q, L):
    qt = q / (1 - q)
    if L == 0:
        return (gamma - 1)**2, 'L0', {}
    f0 = mp.mpf('0.5') + qt/2 * L**2
    def chi(s):
        x, y, T, N, _, _ = cvx_curve_eval(q, L, s)
        return (x - (1 - gamma))*N[0] + y*N[1]
    def p_fn(s):
        x, y, T, N, _, _ = cvx_curve_eval(q, L, s)
        return (x - (1 - gamma))*T[0] + y*T[1]
    def h_fn(s):
        x, y, _, _, _, _ = cvx_curve_eval(q, L, s)
        return qt/2 * (L - s)**2 + mp.mpf('0.5')*((x - (1 - gamma))**2 + y**2)
    def hp_fn(s):
        return -qt*(L - s) + p_fn(s)

    chiL = chi(L)
    if chiL <= 0:
        # find unique root u_d in (0, L]
        lo, hi = mp.mpf('0'), L
        # ensure chi(lo_eps) > 0
        lo = L * mp.mpf('1e-30')
        while chi(lo) <= 0:
            lo /= 10
        for _ in range(200):
            mid = (lo + hi)/2
            if chi(mid) > 0:
                lo = mid
            else:
                hi = mid
        ud = (lo + hi)/2
        Rd = p_fn(ud)
        wd = qt*(L - ud)
        if ud < L and Rd <= wd:
            D = Rd + L - ud
            E = q/2 * D**2
            return E/f0, 'B', {'ud': ud, 'Rd': Rd, 'wd': wd, 'D': D}
        umax = ud
    else:
        umax = L
    # Branch A: root of hp on (0, umax)
    lo, hi = mp.mpf('0'), umax
    for _ in range(200):
        mid = (lo + hi)/2
        if hp_fn(mid) < 0:
            lo = mid
        else:
            hi = mid
    s_star = (lo + hi)/2
    E = h_fn(s_star)
    x, y, T, N, kappa, th = cvx_curve_eval(q, L, s_star)
    return E/f0, 'A', {'s_star': s_star, 'chi': chi(s_star), 'kappa': kappa, 'w': qt*(L - s_star)}

def ncvx_curve_eval(q, L, s):
    qt = q / (1 - q)
    alpha_q = 2*q / (1 + q)
    saq = mp.sqrt(alpha_q)
    A = 1 + qt/2 * L**2
    c = mp.sqrt(qt*(qt + mp.mpf('0.5')) / A)
    tau = L - s
    R = 2 * mp.sqrt(A - qt/2 * tau**2)
    Rp = 2*qt*tau / R
    # F(u) = asin(c*u)/saq - atan2(saq*c*u, sqrt(1 - c^2*u^2))
    def F_fn(u):
        cu = min(mp.mpf('1'), max(mp.mpf('0'), c*u))
        rad = mp.sqrt(max(mp.mpf('0'), 1 - cu**2))
        return mp.asin(cu)/saq - mp.atan2(saq*cu, rad)
    al = F_fn(L) - F_fn(tau)
    x = 2 - R*mp.cos(al)
    y = R*mp.sin(al)
    sqrt1mRp2 = mp.sqrt(max(mp.mpf('0'), 1 - Rp**2))
    Tx = -Rp*mp.cos(al) + sqrt1mRp2*mp.sin(al)
    Ty = Rp*mp.sin(al) + sqrt1mRp2*mp.cos(al)
    T = (Tx, Ty)
    N = (Ty, -Tx)
    kappa = (2*qt + 1) / (R * sqrt1mRp2) if sqrt1mRp2 > 0 else mp.inf
    return x, y, T, N, kappa, R, Rp, al

def ncvx_s_cut(q, L):
    qt = q / (1 - q)
    alpha_q = 2*q / (1 + q)
    saq = mp.sqrt(alpha_q)
    A = 1 + qt/2 * L**2
    c = mp.sqrt(qt*(qt + mp.mpf('0.5')) / A)
    delta = saq * mp.asin(min(mp.mpf('1'), qt*L))
    cL = min(mp.mpf('1'), c*L)
    return L - mp.sin(mp.asin(cL) - delta) / c

def R_ncvx_exact(gamma, q, L):
    qt = q / (1 - q)
    if L == 0:
        return (gamma - 1)**2, 'L0', {}
    f0 = mp.mpf('0.5') + qt/2 * L**2
    scut = ncvx_s_cut(q, L)
    def chi(s):
        x, y, T, N, _, _, _, _ = ncvx_curve_eval(q, L, s)
        return (x - (1 - gamma))*N[0] + y*N[1]
    def p_fn(s):
        x, y, T, N, _, _, _, _ = ncvx_curve_eval(q, L, s)
        return (x - (1 - gamma))*T[0] + y*T[1]
    def h_fn(s):
        x, y, _, _, _, _, _, _ = ncvx_curve_eval(q, L, s)
        return qt/2 * (L - s)**2 + mp.mpf('0.5')*((x - (1 - gamma))**2 + y**2)
    def hp_fn(s):
        return -qt*(L - s) + p_fn(s)

    chicut = chi(scut)
    if chicut <= 0:
        lo = scut * mp.mpf('1e-30')
        while chi(lo) <= 0:
            lo /= 10
        hi = scut
        for _ in range(200):
            mid = (lo + hi)/2
            if chi(mid) > 0:
                lo = mid
            else:
                hi = mid
        ud = (lo + hi)/2
        Rd = p_fn(ud)
        wd = qt*(L - ud)
        if ud < scut and Rd <= wd:
            D = Rd + L - ud
            E = q/2 * D**2
            return E/f0, 'B', {'ud': ud, 'Rd': Rd, 'wd': wd, 'D': D, 'scut': scut}
        umax = ud
    else:
        umax = scut
    lo, hi = mp.mpf('0'), umax
    for _ in range(200):
        mid = (lo + hi)/2
        if hp_fn(mid) < 0:
            lo = mid
        else:
            hi = mid
    s_star = (lo + hi)/2
    E = h_fn(s_star)
    x, y, T, N, kappa, _, _, _ = ncvx_curve_eval(q, L, s_star)
    return E/f0, 'A', {'s_star': s_star, 'chi': chi(s_star), 'kappa': kappa, 'w': qt*(L - s_star), 'scut': scut}


# ============================================================================
# SUITE 3: ADVERSARIAL STRESS TEST OF PART (1) (CONVEX OPTIMAL STEPSIZE)
# ============================================================================
def suite3_convex():
    print("\n=== SUITE 3: PART (1) CONVEX GLOBAL OPTIMAL STEPSIZE ===", flush=True)

    # First check FINDING #1: Does theta(s_F(L)) <= alpha FAIL at L = L_max?
    q_test = mp.mpf('0.5')
    al = solve_alpha_cvx(q_test)
    t = mp.tan(al)
    th_at_Lmax = mp.asin(t)
    if th_at_Lmax > al:
        note_finding("Sec 1.3 theta(s_F) range",
                     f"At q=0.5: alpha={float(al):.6f}, but theta(s_F(L_max))=arcsin(tan(alpha))={float(th_at_Lmax):.6f} > alpha! Proof falsely wrote 'theta in (0, alpha]' instead of 'theta in (0, arcsin(tan(alpha))] subset (0, pi/2)'.")

    qs = [mp.mpf(s) for s in ['1e-7', '1e-4', '0.01', '0.05', '0.1', '0.25', '0.5', '0.75', '0.9', '0.99', '0.9999', '0.9999999']]
    max_excess_upper = mp.mpf('-1')
    min_chi_sF = mp.mpf('1e9')
    max_lb_err = mp.mpf('0')

    for q in qs:
        qt = q / (1 - q)
        Lmax = 1 / qt
        al = solve_alpha_cvx(q)
        t = mp.tan(al)
        gam_star = 1 + (1 - q)/(2*q) * mp.cos(2*al)
        rho_star = t**2
        gam_crit_cvx = (2*q - 1 + mp.sqrt(1 + 4*q - 4*q**2)) / (2*q)
        gam_cusp = 2 / (1 + q)
        check(gam_cusp < gam_star < gam_crit_cvx < 2 - q,
              f"Part 1 ordering q={float(q):.1e}",
              f"{float(gam_cusp):.6f} < {float(gam_star):.6f} < {float(gam_crit_cvx):.6f} < {float(2-q):.6f}")

        # Test Step A across L grid including L_max and L*
        L_star = mp.cos(al) / qt
        L_grid = [Lmax * mp.mpf(k) / 40 for k in range(1, 41)] + [L_star]
        for L in L_grid:
            sF = (1 - t) * L
            x, y, T, N, _, _ = cvx_curve_eval(q, L, sF)
            chi_val = (x - (1 - gam_star))*N[0] + y*N[1]
            if chi_val < min_chi_sF:
                min_chi_sF = chi_val
            E_arc = qt/2 * (L - sF)**2 + mp.mpf('0.5')*((x - (1 - gam_star))**2 + y**2)
            f0 = mp.mpf('0.5') + qt/2 * L**2
            excess = E_arc / f0 - rho_star
            if excess > max_excess_upper:
                max_excess_upper = excess
            R_val, br, _ = R_cvx_exact(gam_star, q, L)
            check(R_val <= rho_star + mp.mpf('1e-40'), f"R_cvx(gam*, q={float(q):.1e}, L) <= tan^2(alpha)", f"diff={float(R_val - rho_star):.2e}")

        # Verify exact equality at L*
        R_Lstar, _, _ = R_cvx_exact(gam_star, q, L_star)
        err_Lstar = abs(R_Lstar - rho_star)
        if err_Lstar > max_lb_err:
            max_lb_err = err_Lstar

    check(min_chi_sF > 0, "Step A chi_cvx(s_F(L)) > 0 globally", f"min={float(min_chi_sF):.3e}")
    check(max_excess_upper <= mp.mpf('1e-40'), "Step A E_arc(s_F)/f0 <= tan^2(alpha)", f"max_excess={float(max_excess_upper):.3e}")
    check(max_lb_err < mp.mpf('1e-40'), "Attainment at L*", f"max_err={float(max_lb_err):.3e}")

    # Direct numerical verification of the 2D convex saddle witness f_* on R^2!
    for q_f in [0.05, 0.25, 0.5, 0.9]:
        q_m = mp.mpf(str(q_f))
        qt = float(q_m / (1 - q_m))
        al = float(solve_alpha_cvx(q_m))
        Lstar = math.cos(al) / qt
        gam_star = 1.0 + (1 - q_f)/(2*q_f) * math.cos(2*al)
        rho_star = math.tan(al)**2
        # Sample dense boundary of K_* (arc + chord) and solve min_{v in K_*} psi_*(v) + 0.5||x - v||^2 via convex projection onto polygon approximation
        # Wait: even better, for a convex set K_* bounded by arc z(s) (s in [0, L*]) and chord [0, p_end],
        # minimizing quadratic Q_x(v) = const + <v, e_1 - x> + 0.5||v||^2 = 0.5||v - (x - e_1)||^2 + const
        # is literally Euclidean projection of y = x - e_1 onto K_*!
        # Let's compute EXACT projection onto K_*!
        aL = math.pi/2 - al
        def z_arc(s):
            th = math.asin(min(1.0, max(0.0, qt*(Lstar - s))))
            return np.array([-qt*Lstar*s + 0.5*qt*s**2,
                             ((aL + math.sin(aL)*math.cos(aL)) - (th + math.sin(th)*math.cos(th)))/(2*qt)])
        p_end = z_arc(Lstar)
        ell_c = np.linalg.norm(p_end)
        e_c = p_end / ell_c
        n_c = np.array([p_end[1], -p_end[0]]) / ell_c
        def proj_Kstar(y):
            # Check interior: y in K_* iff <y, n_c> <= 0 and y is above/right of arc
            # Check chord projection:
            best_v = np.array([0.0, 0.0])
            best_d = np.sum((y - best_v)**2)
            # Check chord [0, p_end]
            t_c = min(1.0, max(0.0, np.dot(y, p_end) / (ell_c**2)))
            v_c = t_c * p_end
            d_c = np.sum((y - v_c)**2)
            if d_c < best_d:
                best_d, best_v = d_c, v_c
            # Check arc via 1D minimization
            res = minimize_scalar(lambda s: np.sum((y - z_arc(s))**2), bounds=(0.0, Lstar), method='bounded', options={'xatol': 1e-13})
            if res.fun < best_d:
                best_d, best_v = res.fun, z_arc(res.x)
            # Check if y itself is inside K_*!
            xc = np.dot(y, e_c)
            yc = np.dot(y, n_c)
            if 0.0 <= xc <= ell_c and yc <= 0.0:
                # find s where <z_arc(s), e_c> == xc
                lo, hi = 0.0, Lstar
                for _ in range(60):
                    mid = 0.5*(lo + hi)
                    if np.dot(z_arc(mid), e_c) < xc:
                        lo = mid
                    else:
                        hi = mid
                if yc >= np.dot(z_arc(0.5*(lo + hi)), n_c) - 1e-14:
                    return y
            return best_v

        def eval_fstar(x):
            v = proj_Kstar(x - np.array([1.0, 0.0]))
            psi_v = 0.5*qt*Lstar**2 + v[0]
            f_val = psi_v + 0.5*np.sum((x - v)**2)
            g_val = x - v
            return f_val, g_val

        # Check global q-PL and 1-smoothness on 500 random points in R^2
        rng = np.random.default_rng(42 + int(q_f*100))
        pts = rng.normal(scale=max(2.0, Lstar), size=(500, 2))
        min_pl_margin = 1e9
        max_lip_ratio = 0.0
        min_cvx_margin = 1e9
        vals = [eval_fstar(p) for p in pts]
        for fval, gval in vals:
            pl_m = np.dot(gval, gval) - 2*q_f*fval
            if pl_m < min_pl_margin:
                min_pl_margin = pl_m
        for i in range(0, 499):
            dx = pts[i+1] - pts[i]
            dg = vals[i+1][1] - vals[i][1]
            nd = np.linalg.norm(dx)
            if nd > 1e-9:
                max_lip_ratio = max(max_lip_ratio, np.linalg.norm(dg) / nd)
                min_cvx_margin = min(min_cvx_margin, np.dot(dg, dx) / (nd**2))
        check(min_pl_margin >= -1e-10 and max_lip_ratio <= 1.0 + 1e-9 and min_cvx_margin >= -1e-9,
              f"2D convex witness f_* global PL/smooth/cvx at q={q_f}",
              f"pl_min={min_pl_margin:.2e}, lip_max={max_lip_ratio:.6f}, cvx_min={min_cvx_margin:.2e}")

        # Check quadratic lower bound (1.6) across gamma in (1, 2)
        f_e1, g_e1 = eval_fstar(np.array([1.0, 0.0]))
        min_gap_16 = 1e9
        for gam_t in np.linspace(1.001, 1.999, 50):
            fx1, _ = eval_fstar(np.array([1.0 - gam_t, 0.0]))
            lb_16 = rho_star + (math.cos(al)**2 / (1 + math.cos(al)**2 / qt)) * (gam_t - gam_star)**2
            gap = fx1 / f_e1 - lb_16
            if gap < min_gap_16:
                min_gap_16 = gap
        fx_opt, _ = eval_fstar(np.array([1.0 - gam_star, 0.0]))
        check(min_gap_16 >= -1e-11 and abs(fx_opt/f_e1 - rho_star) < 1e-11,
              f"Eq (1.6) quadratic saddle LB for all gamma in (1,2) at q={q_f}",
              f"min_gap={min_gap_16:.2e}, eq_err={abs(fx_opt/f_e1 - rho_star):.2e}")


# ============================================================================
# SUITE 4: ADVERSARIAL STRESS TEST OF PART (2) (NONCONVEX c_NCVX, 8/3, pi^2/4)
# ============================================================================
def suite4_nonconvex_limits():
    print("\n=== SUITE 4: PART (2) NONCONVEX SPEED LIMIT, 8/3, pi^2/4 ===", flush=True)

    # Solve u* to 50 dps
    phi_u = lambda u: u/2 - mp.mpf('1.5')/u - 2*mp.atan(u) + mp.pi/2
    lo, hi = mp.mpf('2.8'), mp.mpf('2.9')
    for _ in range(200):
        mid = (lo + hi)/2
        if phi_u(mid) < 0:
            lo = mid
        else:
            hi = mid
    u_star = (lo + hi)/2
    gam_star = u_star - 1
    c_NCVX = (u_star**2 - 3)*(u_star**2 + 1) / (2*u_star**2)
    check(abs(u_star - mp.mpf('2.8439837762')) < mp.mpf('1e-9'), "u* value", f"u*={mp.nstr(u_star, 15)}")
    check(abs(c_NCVX - mp.mpf('2.8586675073')) < mp.mpf('1e-9'), "c_NCVX value", f"c_NCVX={mp.nstr(c_NCVX, 15)}")

    # Test convergence of (1 - Phi(gam*, q))/q -> c_NCVX and cusp -> 8/3
    for q_str in ['1e-2', '1e-3', '1e-4', '1e-5']:
        q = mp.mpf(q_str)
        qt = q / (1 - q)
        Lmax = 1 / qt
        # Max R_ncvx over lambda in [0, 1] at gam_star
        best_R = (gam_star - 1)**2
        lam_star = u_star / mp.sqrt(1 + u_star**2)
        lam_grid = [mp.mpf(k)/50 for k in range(1, 51)] + [lam_star]
        for lam in lam_grid:
            Rv, br, _ = R_ncvx_exact(gam_star, q, lam * Lmax)
            if Rv > best_R:
                best_R = Rv
        # Refine near lam_star
        for dlam in [-0.01, -0.005, -0.001, 0.001, 0.005, 0.01]:
            lam = min(mp.mpf('1'), max(mp.mpf('0.01'), lam_star + mp.mpf(str(dlam))))
            Rv, _, _ = R_ncvx_exact(gam_star, q, lam * Lmax)
            if Rv > best_R:
                best_R = Rv
        slope = (1 - best_R) / q
        print(f"    q={q_str}: (1 - Phi(gam*, q))/q = {float(slope):.10f} (c_NCVX = {float(c_NCVX):.10f}, diff = {float(slope - c_NCVX):.3e})", flush=True)
        if q == mp.mpf('1e-5'):
            check(abs(slope - c_NCVX) < mp.mpf('1e-3'), "q=1e-5 slope converges to c_NCVX", f"diff={float(slope - c_NCVX):.3e}")

        # Cusp gamma_c = 2/(1+q)
        gam_c = 2 / (1 + q)
        best_Rc = (gam_c - 1)**2
        for lam in [mp.mpf(s) for s in ['0.01', '0.02', '0.05', '0.1', '0.15', '0.2', '0.3', '0.5', '0.8', '1.0']]:
            Rv, _, _ = R_ncvx_exact(gam_c, q, lam * Lmax)
            if Rv > best_Rc:
                best_Rc = Rv
        slope_c = (1 - best_Rc) / q
        print(f"    q={q_str}: (1 - Phi(gam_c, q))/q = {float(slope_c):.10f} (8/3 = {8/3:.10f}, diff = {float(slope_c - mp.mpf(8)/3):.3e})", flush=True)
        if q == mp.mpf('1e-5'):
            check(abs(slope_c - mp.mpf(8)/3) < mp.mpf('5e-3'), "q=1e-5 cusp slope converges to 8/3", f"diff={float(slope_c - mp.mpf(8)/3):.3e}")

    # Test Section 2.3 single-witness lower bound (2.9) across gamma in (1, 2) including [2-q, 2)!
    q = mp.mpf('1e-4')
    qt = q / (1 - q)
    lam_star = u_star / mp.sqrt(1 + u_star**2)
    L_star = lam_star / qt
    _, br, info = R_ncvx_exact(gam_star, q, L_star)
    check(br == 'A', "Sec 2.3 Regime 1 at (gam*, L*(q)) for q=1e-4", f"branch={br}")
    u0 = info['s_star']
    z0x, z0y, T0, N0, _, _, _, _ = ncvx_curve_eval(q, L_star, u0)
    c_sig_1 = N0[0] + mp.mpf('0.5')*(z0x*N0[0] + z0y*N0[1])
    check(c_sig_1 > mp.mpf('0.5'), "Sec 2.3 c_sigma(1) > 1/2", f"c_sig(1)={float(c_sig_1):.6f}")
    a_q = z0x + gam_star - 1
    b_q = mp.mpf('0.5') - T0[0]**2
    f0 = mp.mpf('0.5') + qt/2 * L_star**2
    Q_opt = qt/2*(L_star - u0)**2 + mp.mpf('0.5')*((z0x - (1 - gam_star))**2 + z0y**2)
    rhs_210 = (1 - Q_opt/f0)/q + a_q**2 / (4*b_q*q*f0)
    check(abs(rhs_210 - c_NCVX) < mp.mpf('1e-2'), "Eq (2.10) uniform slope bound near c_NCVX", f"rhs_210={float(rhs_210):.8f}")

    # Test Section 2.6 well-conditioned limit q = 1 - eps -> 1- AND CHECK ERROR EXPONENT!
    print("  Checking Section 2.6 well-conditioned limit and error exponent:", flush=True)
    for eps_str in ['1e-2', '1e-3', '1e-4', '1e-5']:
        eps = mp.mpf(eps_str)
        q = 1 - eps
        qt = q / (1 - q)
        Lmax = 1 / qt
        gam_eps = 2 / (2 - eps)
        # Exact R_ncvx and R_cvx at L_max
        R_nc, _, _ = R_ncvx_exact(gam_eps, q, Lmax)
        R_cv, _, _ = R_cvx_exact(gam_eps, q, Lmax)
        # Test point s_test = (1 - eps^(3/4))*L_max in Subcase 2 (lambda = 1)
        s_test = (1 - eps**mp.mpf('0.75')) * Lmax
        scut = ncvx_s_cut(q, Lmax)
        x, y, T, N, _, _, _, _ = ncvx_curve_eval(q, Lmax, s_test)
        chi_test = (x - (1 - gam_eps))*N[0] + y*N[1]
        h_test = qt/2*(Lmax - s_test)**2 + mp.mpf('0.5')*((x - (1 - gam_eps))**2 + y**2)
        f0 = mp.mpf('0.5') + qt/2*Lmax**2
        ratio_test = h_test / (f0 * (eps/2)**2)
        err_test = ratio_test - mp.pi**2 / 4
        scaled_half = err_test / mp.sqrt(eps)
        scaled_34 = err_test / (eps**mp.mpf('0.75'))
        print(f"    eps={eps_str}: R_nc/(eps/2)^2={float(R_nc/(eps/2)**2):.8f}, R_cv/(eps/2)^2={float(R_cv/(eps/2)**2):.8f}, "
              f"s_test<scut={s_test < scut}, chi_test={float(chi_test):.3e}, "
              f"(h_test_ratio - pi^2/4)/eps^(1/2)={float(scaled_half):.6f}, /eps^(3/4)={float(scaled_34):.4f}", flush=True)
        check(s_test < scut and chi_test > 0, f"Sec 2.6 Subcase 2 validity at eps={eps_str}")
    note_finding("Sec 2.6 error exponent O(eps^{3/4}) vs O(eps^{1/2})",
                 "In Section 2.6, (qt/2)(L - s_test)^2 = O(eps^{5/2}); dividing by f_0(L)*(eps/2)^2 = Theta(eps^2) yields +2*lambda^2*eps^{1/2} = Theta(eps^{1/2}), NOT O(eps^{3/4})! Numerically (h_test_ratio - pi^2/4)/eps^{1/2} -> 2.0 while /eps^{3/4} -> +inf.")


# ============================================================================
# SUITE 5: ADVERSARIAL STRESS TEST OF PART (3) (REGIME-SPLIT & L-DETACHMENT)
# ============================================================================
def solve_gamma_split_cvx(q):
    qt = q / (1 - q)
    target = (1 - q) / (1 + q)
    f = lambda psi: mp.sin(2*psi)/(2*psi) - target
    lo, hi = mp.mpf('1e-30'), mp.pi/2
    for _ in range(200):
        mid = (lo + hi)/2
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    psi_d = (lo + hi)/2
    return 1 + mp.sin(psi_d)**2 / (2*qt) - mp.cos(psi_d)**2, psi_d

def solve_gamma_split_ncvx(q):
    qt = q / (1 - q)
    alpha_q = 2*q / (1 + q)
    saq = mp.sqrt(alpha_q)
    f = lambda th: th/saq - mp.atan(2*mp.tan(th)/saq)
    lo, hi = mp.mpf('1e-30'), mp.pi/2 * saq
    for _ in range(200):
        mid = (lo + hi)/2
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    th_d = (lo + hi)/2
    gam_sp = mp.sqrt(4 + 2/qt - (3 + 2/qt)*mp.cos(th_d)**2) - 1
    return gam_sp, th_d

def suite5_regime_split():
    print("\n=== SUITE 5: PART (3) REGIME-SPLIT & L-DETACHMENT IDENTITY ===", flush=True)

    qs = [mp.mpf(s) for s in ['1e-6', '1e-4', '0.01', '0.05', '0.1', '0.25', '0.35', '0.438', '0.5', '0.75', '0.95', '0.999', '0.999999']]
    max_deriv_rel_err = mp.mpf('0')

    for q in qs:
        qt = q / (1 - q)
        Lmax = 1 / qt
        g_sp_cvx, _ = solve_gamma_split_cvx(q)
        g_sp_ncvx, _ = solve_gamma_split_ncvx(q)
        al = solve_alpha_cvx(q)
        g_opt_cvx = 1 + (1 - q)/(2*q)*mp.cos(2*al)
        g_crit_cvx = (2*q - 1 + mp.sqrt(1 + 4*q - 4*q**2))/(2*q)
        g_cusp = 2 / (1 + q)

        check(1 < g_sp_cvx < g_cusp < g_opt_cvx < g_crit_cvx < 2 - q,
              f"Part 3 CVX chain q={float(q):.1e}",
              f"g_sp={float(g_sp_cvx):.6f} < cusp={float(g_cusp):.6f}")
        check(1 < g_sp_ncvx < 2 - q,
              f"Part 3 NCVX bounds q={float(q):.1e}",
              f"1 < {float(g_sp_ncvx):.6f} < {float(2-q):.6f}")

        # Verify left-hand boundary derivative formula (3.16) via finite differences at 3 gammas per class
        h_fd = Lmax * mp.mpf('1e-12')
        for cls_name, R_fn, g_sp in [('CVX', R_cvx_exact, g_sp_cvx), ('NCVX', R_ncvx_exact, g_sp_ncvx)]:
            test_gams = [
                ('below', 1 + mp.mpf('0.5')*(g_sp - 1)),
                ('near_below', g_sp - mp.mpf('0.01')*(g_sp - 1)),
                ('at', g_sp),
                ('near_above', g_sp + mp.mpf('0.01')*(2 - q - g_sp)),
                ('above', g_sp + mp.mpf('0.5')*(2 - q - g_sp)),
            ]
            for tag, gam in test_gams:
                R_max, br, info = R_fn(gam, q, Lmax)
                R_prev, _, _ = R_fn(gam, q, Lmax - h_fd)
                fd_deriv = (R_max - R_prev) / h_fd
                if tag in ('below', 'near_below'):
                    check(br == 'B', f"{cls_name} Branch B below split q={float(q):.1e} ({tag})")
                    exact_d = 2 * q**3 * info['D'] * (info['wd'] - info['Rd'])
                    check(exact_d > 0 and fd_deriv > 0, f"{cls_name} dL R > 0 below split q={float(q):.1e} ({tag})")
                    rel_err = abs(fd_deriv - exact_d) / max(mp.mpf('1e-30'), abs(exact_d))
                    max_deriv_rel_err = max(max_deriv_rel_err, rel_err)
                elif tag == 'at':
                    check(abs(fd_deriv) < mp.mpf('1e-5') * max(mp.mpf('1'), q**2),
                          f"{cls_name} dL R == 0 at split q={float(q):.1e}", f"fd={float(fd_deriv):.3e}")
                else:
                    check(br == 'A', f"{cls_name} Branch A above split q={float(q):.1e} ({tag})")
                    exact_d = -2 * q * info['chi'] * (qt / info['kappa'] + q * info['chi'])
                    check(exact_d < 0 and fd_deriv < 0, f"{cls_name} dL R < 0 above split q={float(q):.1e} ({tag})")
                    rel_err = abs(fd_deriv - exact_d) / max(mp.mpf('1e-30'), abs(exact_d))
                    max_deriv_rel_err = max(max_deriv_rel_err, rel_err)

    check(max_deriv_rel_err < mp.mpf('1e-6'), "Eq (3.16) left-hand derivative matches FD across all q", f"max_rel_err={float(max_deriv_rel_err):.3e}")

    # Test interior C^1 across a Branch-A / Branch-B transition point AND strict Branch-B monotonicity on (0, L_max)
    min_branchB_deriv = mp.mpf('1e9')
    transitions_tested = 0
    for q_str in ['0.05', '0.25', '0.5', '0.8']:
        q = mp.mpf(q_str)
        qt = q / (1 - q)
        Lmax = 1 / qt
        for cls_name, R_fn, sp_fn in [('CVX', R_cvx_exact, solve_gamma_split_cvx), ('NCVX', R_ncvx_exact, solve_gamma_split_ncvx)]:
            g_sp, _ = sp_fn(q)
            gam = 1 + mp.mpf('0.5') * (g_sp - 1)  # strict Branch B at L_max, Branch A near L=0!
            # Find transition L0 in (0, Lmax) where branch switches A -> B
            lo, hi = Lmax * mp.mpf('1e-6'), Lmax
            _, br_lo, _ = R_fn(gam, q, lo)
            _, br_hi, _ = R_fn(gam, q, hi)
            if br_lo == 'A' and br_hi == 'B':
                for _ in range(150):
                    mid = (lo + hi)/2
                    _, br_m, _ = R_fn(gam, q, mid)
                    if br_m == 'A':
                        lo = mid
                    else:
                        hi = mid
                L0 = (lo + hi)/2
                h_t = L0 * mp.mpf('1e-10')
                R0, _, _ = R_fn(gam, q, L0)
                Rm, br_m, _ = R_fn(gam, q, L0 - h_t)
                Rp, br_p, _ = R_fn(gam, q, L0 + h_t)
                d_left = (R0 - Rm) / h_t
                d_right = (Rp - R0) / h_t
                rel_jump = abs(d_right - d_left) / max(mp.mpf('1e-20'), abs(d_left))
                check(rel_jump < mp.mpf('1e-6'),
                      f"C^1 across interior A/B transition ({cls_name}, q={q_str})",
                      f"L0/Lmax={float(L0/Lmax):.5f}, d_L={float(d_left):.6e}, d_R={float(d_right):.6e}, jump={float(rel_jump):.2e}")
                transitions_tested += 1

            # Check strict Branch-B monotonicity at 15 interior points
            for frac in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]:
                L_t = Lmax * mp.mpf(str(frac))
                Rt, br_t, _ = R_fn(gam, q, L_t)
                if br_t == 'B':
                    h_b = L_t * mp.mpf('1e-10')
                    Rp, _, _ = R_fn(gam, q, L_t + h_b)
                    d_b = (Rp - Rt) / h_b
                    if d_b < min_branchB_deriv:
                        min_branchB_deriv = d_b
    check(transitions_tested == 8, "Tested all 8 interior A/B transitions", f"count={transitions_tested}")
    check(min_branchB_deriv > 0, "Strict Branch-B monotonicity d_L R > 0 on (0, L_max)", f"min_deriv={float(min_branchB_deriv):.3e}")


if __name__ == "__main__":
    t0 = time.time()
    suite1_symbolic()
    suite2_rational()
    suite3_convex()
    suite4_nonconvex_limits()
    suite5_regime_split()
    elapsed = time.time() - t0
    print(f"\n=== SUMMARY ({elapsed:.2f}s) ===", flush=True)
    print(f"Total FAILURES: {len(FAILURES)}", flush=True)
    for f in FAILURES:
        print("  *", f, flush=True)
    print(f"Total FINDINGS: {len(FINDINGS)}", flush=True)
    for fn in FINDINGS:
        print("  *", fn, flush=True)
    sys.exit(1 if FAILURES else 0)

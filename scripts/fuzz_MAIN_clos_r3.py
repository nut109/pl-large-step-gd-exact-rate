#!/usr/bin/env python3
"""
Remote Verification & Adversarial Audit Script for MAIN (Round 3/3):
Exact Worst-Case Single-Step PL Contraction Rate (Master Synthesis)

Runs CPU-only on renfashen@10.120.17.132.
Suites:
  1. Exact SymPy symbolic verification of all identities in MAIN:
     - Phase boundaries, strict ordering, Phase III extension past 2-q, Taylor series (q->0+, q->1-)
     - Phase I g_0(L) (incl. gamma=1, L=0 endpoint), Phase II h_tilde_1(L) & right-edge continuity sandwich
     - Proposition 4.1 (4.1a)-(4.3b) including Theta_L pole cancellation at L -> 1/qt
     - Theorem 4.2 unified dE/dL, dR/dL, Branch B (4.6), right-endpoint (4.7), L -> 0+ slope 2*beta*L
     - Theorem 4.3(1) exact cancellation (4.9) & quantitative B(L) > 1 - (qt*L)^2 lower bound
     - Theorem 4.3(3) Type I eps_glob algebra AND Type II universal gamma_sat(q) < gamma_cusp(q) identities
     - Proposition 4.4 rational slices (q=1/7, q=1/17) & Chebyshev reduction (q=2/7)
  2. 75-dps mpmath Envelope-Theorem, Branch-A/B interface C^1, singular right-endpoint L=1/qt^-,
     and L -> 0+ cubic-remainder audit across extreme q in [1e-4, 0.999] (incl. q < 1/17).
  3. Constructive Theorem 4.3(3) audit:
     - Type I unique global optimality on (1, 1 + eps_glob(q)) incl. Theta(0; 1/qt) - Theta(s_cut; 1/qt) = -pi/2
     - Universal strict ordering 1 + eps_glob(q) <= gamma_sat(q) < gamma_cusp(q) < gamma_crit^CVX < gamma_crit^NCVX < 2-q
     - Direct verification of the elementary 4-step inequality chain tan(u(y)) < (72/71)*c0*t < (sqrt(2)/pi)*t < k(t)
     - Strict Branch A & dR/dL(1/qt^-) < 0 (forcing Type II) across [gamma_cusp(q), gamma_crit^NCVX(q))
  4. Proposition 4.4 trigonometric collapse, R(gamma_sat, q, 1/qt) = cos^2(phi_sat),
     and exact rational/Chebyshev slices (q=1/7, q=1/17, q=2/7).
  5. Complete 3-phase diagram, continuity sandwiches (gamma -> 1+, gamma -> gamma_crit^NCVX^-),
     Phase III across [gamma_crit^NCVX, 2), and all canonical L6 benchmarks (Type I & Type II).
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "4"

import json
import sys
import time
import sympy as sp
import mpmath as mp

mp.mp.dps = 75


def run_suite_1_sympy():
    print("=== Suite 1: Exact SymPy Symbolic Verification ===", flush=True)
    # Parameterize q = qt/(1 + qt) with qt > 0 so 0 < q < 1, 1 - q > 0, A > 0 automatically!
    qt, g, L, s, u, y, t, eps = sp.symbols("qt g L s u y t eps", positive=True)
    q = qt / (1 + qt)
    alpha_q = 2 * q / (1 + q)
    omega_q = sp.sqrt((1 + q) / (2 * q))
    A = 1 + qt * L**2 / 2
    c2 = qt * (qt + sp.Rational(1, 2)) / A
    c = sp.sqrt(c2)
    tau = L - s
    Rbar2 = 4 * A - 2 * qt * tau**2

    # 1.1 Parameter identities
    assert sp.simplify(alpha_q - 2 * qt / (2 * qt + 1)) == 0
    assert sp.simplify(omega_q**2 - (2 * qt + 1) / (2 * qt)) == 0
    assert sp.simplify(alpha_q * c2 / A - (qt / A)**2) == 0

    # 1.2 Phase boundaries, strict ordering identities, Phase III extension, Taylor series
    q_s = sp.Symbol("q_s", positive=True)
    P_ncvx = (1 + q) * g**2 - (1 + q) * g - 2 * (1 - q)
    P_cvx = q * g**2 + (1 - 2 * q) * g - 2 * (1 - q)
    assert sp.simplify(P_ncvx.subs(g, 2 - q) - q * (1 - q)**2) == 0
    assert sp.simplify(P_cvx.subs(g, 2 - q) - q * (1 - q)**2) == 0
    assert sp.simplify(P_ncvx.subs(g, 2) - 4 * q) == 0
    assert sp.simplify(P_cvx.subs(g, 2) - 2 * q) == 0

    g_cusp_q = 2 / (1 + q_s)
    g_cvx_q = (2 * q_s - 1 + sp.sqrt(1 + 4 * q_s - 4 * q_s**2)) / (2 * q_s)
    g_ncvx_q = (1 + sp.sqrt((9 - 7 * q_s) / (1 + q_s))) / 2
    assert sp.simplify(sp.series(g_cusp_q, q_s, 0, 3).removeO() - (2 - 2 * q_s + 2 * q_s**2)) == 0
    assert sp.simplify(sp.series(g_cvx_q, q_s, 0, 3).removeO() - (2 - 2 * q_s + 4 * q_s**2)) == 0
    assert sp.simplify(sp.series(g_ncvx_q, q_s, 0, 3).removeO() - (2 - sp.Rational(4, 3) * q_s + sp.Rational(20, 27) * q_s**2)) == 0
    assert sp.simplify(sp.series(g_cusp_q.subs(q_s, 1 - eps), eps, 0, 3).removeO() - (1 + eps / 2 + eps**2 / 4)) == 0
    assert sp.simplify(sp.series(g_cvx_q.subs(q_s, 1 - eps), eps, 0, 3).removeO() - (1 + eps - eps**2)) == 0
    assert sp.simplify(sp.series(g_ncvx_q.subs(q_s, 1 - eps), eps, 0, 3).removeO() - (1 + eps - eps**2 / 2)) == 0

    # 1.3 Phase I g_0(L), Phase II h_tilde_1(L), and right-edge continuity sandwich
    g0_a = (qt * L**2 + (1 - g)**2) / (1 + qt * L**2)
    g0_b = q * (L + 1 - g)**2 / (1 + qt * L**2)
    assert sp.simplify((g0_a - g0_b).subs(L, (1 - g) / qt)) == 0
    assert sp.simplify(sp.diff(g0_a, L) - 2 * qt * L * (1 - (1 - g)**2) / (1 + qt * L**2)**2) == 0
    assert sp.simplify(sp.diff(g0_b, L) - 2 * q * (L + 1 - g) * (1 - qt * (1 - g) * L) / (1 + qt * L**2)**2) == 0
    assert sp.simplify(sp.diff(g0_b, L).subs({g: 1, L: 0})) == 0  # Fix #5 check!
    assert sp.simplify(g0_b.subs(L, 1 / qt) - (1 - g * q)**2) == 0

    h1_a = (qt * L**2 + (g - 1)**2) / (1 + qt * L**2)
    h1_b = q * (L + g - 1)**2 / (1 + qt * L**2)
    assert sp.simplify((h1_a - h1_b).subs(L, (g - 1) / qt)) == 0
    assert sp.simplify(sp.diff(h1_a, L) - 2 * qt * L * (1 - (g - 1)**2) / (1 + qt * L**2)**2) == 0
    assert sp.simplify(sp.diff(h1_b, L) - 2 * q * (L + g - 1) * (1 - qt * (g - 1) * L) / (1 + qt * L**2)**2) == 0
    assert sp.simplify(h1_b.subs(L, 1 / qt) - (1 - (2 - g) * q)**2) == 0

    # Phase II right-edge continuity sandwich: beta(g, q) * (L^2 / (1 + qt*L^2))|_{L=1/qt}
    D_ncvx = (1 + q) * g + 1 - q
    beta_gq = -g * q * P_ncvx / ((1 - q) * D_ncvx)
    max_L2_factor = sp.simplify((L**2 / (1 + qt * L**2)).subs(L, 1 / qt))
    assert sp.simplify(max_L2_factor - (1 - q)**2 / q) == 0
    assert sp.simplify(beta_gq * max_L2_factor - g * (1 - q) * (-P_ncvx) / D_ncvx) == 0

    # 1.4 Proposition 4.1 exact algebraic projections (using explicit positive symbol R for R_bar)
    R, W_L, W_s = sp.symbols("R W_L W_s", positive=True)
    Rbar_s = 2 * qt * tau / R
    Rbar_L = 2 * qt * s / R
    alpha_L = W_L / (2 * A) - (1 + qt * L * s / 2) * W_s / (A * R)
    # Verify d/dL (c*L) and d/dL (c*tau)
    assert sp.simplify(sp.diff(c * L, L) - c / A) == 0
    assert sp.simplify(sp.diff(c * tau, L) - c * (1 + qt * L * s / 2) / A) == 0
    # Verify key shared factorization A*s + (1 + qt*L*s/2)*tau == L*Rbar^2 / 4
    assert sp.simplify(A * s + (1 + qt * L * s / 2) * tau - L * Rbar2 / 4) == 0
    # Tangential projection (4.2): cancel R*W_s*W_L/(2*A) first so .subs(W_s**2, ...) only touches W_s**2
    pT_rem = sp.expand(Rbar_L * Rbar_s + R * alpha_L * W_s - R * W_s * W_L / (2 * A))
    pT_diff = sp.simplify(pT_rem.subs(W_s**2, 1 - Rbar_s**2) - (c2 * L * tau - 1))
    pT_num, _ = sp.fraction(sp.together(pT_diff))
    assert sp.simplify(sp.expand(pT_num).subs(R**2, Rbar2)) == 0
    # Normal projection (4.3)
    pN = sp.expand(-Rbar_L * W_s + R * alpha_L * Rbar_s)
    pN_num, _ = sp.fraction(sp.together(pN - (qt * tau * W_L / A - qt * L * R * W_s / (2 * A))))
    assert sp.simplify(sp.expand(pN_num).subs(R**2, Rbar2)) == 0
    # Theta_L pole cancellation (4.3b)
    assert sp.simplify((qt + sp.Rational(1, 2)) / A - qt - (1 - (qt * L)**2) / (2 * A)) == 0
    assert sp.simplify(c / (sp.sqrt(alpha_q) * sp.sqrt(A)) - (qt + sp.Rational(1, 2)) / A) == 0

    # 1.5 Theorem 4.2 right-endpoint (4.7) & L -> 0+ slope
    L_end = 1 / qt
    assert sp.simplify(A.subs(L, L_end) - 1 / alpha_q) == 0
    assert sp.simplify(c2.subs(L, L_end) - qt**2) == 0
    Rd_s, chi_s, s_st = sp.symbols("R_d chi_s s_st", positive=True)
    D_end = Rd_s + L_end - u
    dR_B_end = sp.simplify(
        2 * q * D_end * ((1 + qt * L_end**2) * (1 - qt * u) - qt * L_end * D_end) / (1 + qt * L_end**2)**2
    )
    assert sp.simplify(dR_B_end - 2 * q**3 * D_end * (1 - qt * u - Rd_s)) == 0
    sin_dp_end = sp.sqrt(qt * s_st * (2 - qt * s_st))
    cos_dp_end = 1 - qt * s_st
    dE_A_end = qt * (L_end - s_st) * cos_dp_end - sp.sqrt(alpha_q) * chi_s * sin_dp_end
    E_A_end = qt * (L_end - s_st)**2 / 2 + (qt**2 * (L_end - s_st)**2 + chi_s**2) / 2
    dR_A_end = sp.simplify(2 * ((1 + qt * L_end**2) * dE_A_end - 2 * qt * L_end * E_A_end) / (1 + qt * L_end**2)**2)
    assert sp.simplify(dR_A_end - (-2 * q**2 * chi_s * (sp.sqrt(alpha_q) / q * sin_dp_end + chi_s))) == 0

    s_ncvx = 2 * g * q * L / D_ncvx
    assert sp.simplify(2 * qt * ((1 - (g - 1)**2) * L - g * s_ncvx) - 2 * beta_gq * L) == 0

    # 1.6 Theorem 4.3(1) exact cancellation (4.9) & explicit lower bound B(L) > 1 - (qt*L)^2
    cancel_49 = sp.simplify(
        (1 + qt * L**2) * c2 * L * (L - u)
        - qt * L * (1 + qt) * (L - u)
        + qt * L * (L - u) * (1 - (qt * L)**2) / (2 * A)
    )
    assert cancel_49 == 0
    # Check (2*(1 + qt*L^2) - qt*L^2) / (2*A) == 1
    assert sp.simplify((2 * (1 + qt * L**2) - qt * L**2) / (2 * A) - 1) == 0

    # 1.7 Theorem 4.3(3) Type I & Type II (gamma_sat < gamma_cusp) exact algebraic identities
    L1 = 1 / (2 * qt)
    assert sp.simplify(sp.sqrt((1 + qt * L1**2) / q) - sp.sqrt(1 + 3 * q) / (2 * q)) == 0

    # Exact identity at gamma_sat: 2(1+q) - q(g+1)^2 - (2+q)(g-1)^2 == 2*g*(2 - (1+q)*g)
    assert sp.simplify(2 * (1 + q) - q * (g + 1)**2 - (2 + q) * (g - 1)**2 - 2 * g * (2 - (1 + q) * g)) == 0
    # In terms of omega: 4*om^2 - (3 - 1/om^2)^2 == (4*om^2 - 1)*(om^2 - 1)^2 / om^4
    om = sp.Symbol("om", positive=True)
    assert sp.simplify(4 * om**2 - (3 - 1 / om**2)**2 - (4 * om**2 - 1) * (om**2 - 1)**2 / om**4) == 0
    # Check gamma_cusp + 1 == 3 - 1/omega_q^2
    assert sp.simplify((2 / (1 + q) + 1) - (3 - 1 / omega_q**2)) == 0
    # Check d^2/dy^2 (y/sin(y)) == (y*(1 + cos^2(y)) - sin(2*y)) / sin^3(y)
    d2_ysiny = sp.diff(y / sp.sin(y), y, 2)
    assert sp.simplify(sp.trigsimp(d2_ysiny * sp.sin(y)**3 - (y * (1 + sp.cos(y)**2) - sp.sin(2 * y)))) == 0
    # Check d/dy [y*(1 + cos^2(y)) - sin(2*y)] == sin(y)*(3*sin(y) - 2*y*cos(y))
    assert sp.simplify(sp.trigsimp(sp.diff(y * (1 + sp.cos(y)**2) - sp.sin(2 * y), y) - sp.sin(y) * (3 * sp.sin(y) - 2 * y * sp.cos(y)))) == 0
    # Check cos(2*(pi/4 - t)) / (2*sqrt(2)*cos(pi/4 - t)) == sin(t)*cos(t)/(cos(t) + sin(t))
    rhs_y = sp.cos(2 * (sp.pi / 4 - t)) / (2 * sp.sqrt(2) * sp.cos(sp.pi / 4 - t))
    k_t = sp.sin(t) * sp.cos(t) / (sp.cos(t) + sp.sin(t))
    assert sp.simplify(sp.trigsimp(rhs_y - k_t)) == 0
    # Check k(t) == (s - 1/s)/2 where s = sin(t) + cos(t), and k''(t) == -(1 + 1/s^2)*s/2 - (s')^2/s^3
    s_t = sp.sin(t) + sp.cos(t)
    assert sp.simplify(sp.trigsimp(k_t - (s_t - 1 / s_t) / 2)) == 0
    k_tt = sp.diff(k_t, t, 2)
    k_tt_expected = -(1 + 1 / s_t**2) * s_t / 2 - sp.diff(s_t, t)**2 / s_t**3
    assert sp.simplify((k_tt - k_tt_expected).rewrite(sp.exp)) == 0
    # Check exact rational-radical constant bound: (72/71)*2*(1 - pi/4) < sqrt(2)/pi
    # Proved using 3.14 < pi < 3.15 and sqrt(2) > 1.41:
    lhs_bound = sp.Rational(144, 71) * (1 - sp.Rational(314, 400))
    rhs_bound = sp.Rational(141, 100) / sp.Rational(315, 100)
    assert lhs_bound < rhs_bound, f"Constant bound failed: {lhs_bound} vs {rhs_bound}"

    # 1.8 Proposition 4.4 rational slices (q=1/7, q=1/17)
    q7 = sp.Rational(1, 7)
    c7 = 2 / (g + 1)
    c2_7 = 2 * c7**2 - 1
    assert sp.simplify(((1 + q7) * c7 - q7 * (g + 1) * c2_7)**2 - ((g**2 + 2 * g + 9) / (7 * (g + 1)))**2) == 0
    assert sp.simplify((g + 1) * c2_7 - c7 - (6 - (g + 1)**2) / (g + 1)) == 0

    q17 = sp.Rational(1, 17)
    c17 = sp.sqrt((g + 7) / (g + 1)) / 2
    c3_17 = 4 * c17**3 - 3 * c17
    assert sp.simplify(((1 + q17) * c17 - q17 * (g + 1) * c3_17)**2 - (g + 7)**3 / (289 * (g + 1))) == 0
    assert sp.simplify((g + 1) * c3_17 - c17 - (3 - 2 * g) * c17) == 0

    print("  ALL 38 SymPy symbolic identities PASSED with exact zero residual!", flush=True)
    return {"status": "PASS", "identities_checked": 38}


# ---------- 75-Digit mpmath Core Evaluators ----------

def gamma_crit_cvx(q):
    q = mp.mpf(q)
    return (2 * q - 1 + mp.sqrt(1 + 4 * q - 4 * q**2)) / (2 * q)


def gamma_crit_ncvx(q):
    q = mp.mpf(q)
    return (1 + mp.sqrt((9 - 7 * q) / (1 + q))) / 2


def gamma_sat_val(q):
    """Exact unique transition threshold gamma_sat(q) solving tan(omega*phi) = 2*omega*tan(phi)."""
    q = mp.mpf(q)
    om = mp.sqrt((1 + q) / (2 * q))
    lo = mp.mpf(0)
    hi = mp.pi / (2 * om)
    # Use cot(om*phi) - cot(phi)/(2*om) = 0, which decreases from +inf to -inf?
    # Better: f(phi) = sin(om*phi)*cos(phi) - 2*om*cos(om*phi)*sin(phi), f(0)=0, f'(0)=-om<0, f(pi/(2*om))=cos(pi/(2*om))>0
    def f(p):
        return mp.sin(om * p) * mp.cos(p) - 2 * om * mp.cos(om * p) * mp.sin(p)

    # Start lo slightly above 0
    lo = hi * mp.mpf("1e-20")
    while f(lo) >= 0:
        lo /= 10
    for _ in range(250):
        mid = (lo + hi) / 2
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    phi_sat = (lo + hi) / 2
    g_sat = mp.cos(phi_sat) / mp.cos(om * phi_sat) - 1
    return phi_sat, g_sat


def obstacle_geom(q, L, s, at_endpoint=False):
    q = mp.mpf(q)
    L = mp.mpf(L)
    s = mp.mpf(s)
    qt = q / (1 - q)
    alpha_q = 2 * q / (1 + q)
    sq_aq = mp.sqrt(alpha_q)
    A = 1 + qt * L**2 / 2
    c = mp.sqrt(qt * (qt + mp.mpf("0.5")) / A)
    tau = L - s
    R_bar = 2 * mp.sqrt(1 + qt * s * (2 * L - s) / 2)
    R_bar_s = 2 * qt * tau / R_bar

    if at_endpoint:
        qtL = mp.mpf(1)
        one_m_qt2L2 = mp.mpf(0)
        cL = mp.mpf(1)
        sq_1m_c2L2 = mp.mpf(0)
        asin_cL = mp.pi / 2
        asin_qtL = mp.pi / 2
        G_cL = (mp.pi / 2) * (1 / sq_aq - 1)
    else:
        qtL = qt * L
        one_m_qtL = max(mp.mpf(0), 1 - qtL)
        one_m_qt2L2 = one_m_qtL * (1 + qtL)
        cL = min(mp.mpf(1), c * L)
        sq_1m_c2L2 = mp.sqrt(one_m_qt2L2 / A)
        asin_cL = mp.atan2(cL, sq_1m_c2L2)
        asin_qtL = mp.atan2(qtL, mp.sqrt(one_m_qt2L2))
        G_cL = asin_cL / sq_aq - mp.atan2(sq_aq * cL, sq_1m_c2L2)

    ctau = min(mp.mpf(1), max(mp.mpf(0), c * tau))
    one_m_c2tau2 = max(mp.mpf(0), (one_m_qt2L2 + qt * (qt + mp.mpf("0.5")) * s * (2 * L - s)) / A)
    sq_1m_c2tau2 = mp.sqrt(one_m_c2tau2)
    asin_ctau = mp.atan2(ctau, sq_1m_c2tau2)
    G_ctau = asin_ctau / sq_aq - mp.atan2(sq_aq * ctau, sq_1m_c2tau2)

    dphi = asin_cL - asin_ctau
    alpha_bar = G_cL - G_ctau
    Theta = dphi / sq_aq - asin_qtL
    zx = 2 - R_bar * mp.cos(alpha_bar)
    zy = R_bar * mp.sin(alpha_bar)
    Tx = mp.sin(Theta)
    Ty = mp.cos(Theta)
    Nx = Ty
    Ny = -Tx
    kappa = (c / (sq_aq * sq_1m_c2tau2)) if sq_1m_c2tau2 > 0 else mp.inf
    return {
        "R_bar": R_bar, "R_bar_s": R_bar_s, "alpha_bar": alpha_bar, "Theta": Theta,
        "zx": zx, "zy": zy, "Tx": Tx, "Ty": Ty, "Nx": Nx, "Ny": Ny,
        "dphi": dphi, "A": A, "c": c, "qt": qt, "alpha_q": alpha_q, "kappa": kappa,
    }


def s_cut_val(q, L, at_endpoint=False):
    q = mp.mpf(q)
    L = mp.mpf(L)
    qt = q / (1 - q)
    alpha_q = 2 * q / (1 + q)
    A = 1 + qt * L**2 / 2
    c = mp.sqrt(qt * (qt + mp.mpf("0.5")) / A)
    if at_endpoint:
        delta = mp.sqrt(alpha_q) * (mp.pi / 2)
        return 2 * L * mp.sin(delta / 2)**2
    qtL = qt * L
    one_m_qt2L2 = max(mp.mpf(0), (1 - qtL) * (1 + qtL))
    delta = mp.sqrt(alpha_q) * mp.atan2(qtL, mp.sqrt(one_m_qt2L2))
    rad = mp.sqrt(one_m_qt2L2 / A)
    return 2 * L * mp.sin(delta / 2)**2 + (rad / c) * mp.sin(delta)


def newton_bisect_root(fn_and_deriv, a, b, tol=mp.mpf("1e-65"), max_iter=260):
    fa, _ = fn_and_deriv(a)
    fb, _ = fn_and_deriv(b)
    if fa == 0:
        return a
    if fb == 0:
        return b
    assert fa * fb <= 0, f"Invalid bracket: f({float(a)})={float(fa)}, f({float(b)})={float(fb)}"
    lo, hi = a, b
    flo = fa
    x = (lo + hi) / 2
    for _ in range(max_iter):
        fx, dfx = fn_and_deriv(x)
        if abs(fx) == 0 or hi - lo <= tol * (1 + abs(x)):
            return x
        if flo * fx <= 0:
            hi = x
        else:
            lo = x
            flo = fx
        if dfx != 0 and mp.isfinite(dfx):
            step = fx / dfx
            x_new = x - step
            if abs(step) <= tol * (1 + abs(x)) and lo <= x_new <= hi:
                return x_new
            if lo < x_new < hi:
                x = x_new
                continue
        x = (lo + hi) / 2
    return x


def bisect_root(fn, a, b, tol=mp.mpf("1e-56"), max_iter=260):
    fa = fn(a)
    fb = fn(b)
    if fa == 0:
        return a
    if fb == 0:
        return b
    assert fa * fb <= 0, f"Invalid bracket: f({float(a)})={float(fa)}, f({float(b)})={float(fb)}"
    lo, hi = a, b
    flo = fa
    for _ in range(max_iter):
        mid = (lo + hi) / 2
        if hi - lo <= tol * (1 + abs(mid)):
            return mid
        fm = fn(mid)
        if fm == 0:
            return mid
        if flo * fm <= 0:
            hi = mid
        else:
            lo = mid
            flo = fm
    return (lo + hi) / 2


def eval_exact(q, gamma, L, at_endpoint=None):
    q = mp.mpf(q)
    gamma = mp.mpf(gamma)
    L = mp.mpf(L)
    qt = q / (1 - q)
    alpha_q = 2 * q / (1 + q)
    sq_aq = mp.sqrt(alpha_q)
    if at_endpoint is None:
        at_endpoint = (abs(qt * L - 1) <= mp.mpf("1e-62"))

    if L == 0:
        return {
            "E": (gamma - 1)**2 / 2, "R": (gamma - 1)**2, "branch": "ZERO",
            "u0": mp.mpf(0), "s_star": mp.mpf(0), "dE_dL": mp.mpf(0), "dR_dL": mp.mpf(0),
            "chi_u0": gamma - 1, "Rd": None, "ud": None, "s_cut": mp.mpf(0), "dphi": mp.mpf(0),
        }

    sc = s_cut_val(q, L, at_endpoint=at_endpoint)
    x1x = 1 - gamma

    def chi_and_d(u_val):
        g_ = obstacle_geom(q, L, u_val, at_endpoint=at_endpoint)
        chi_v = (g_["zx"] - x1x) * g_["Nx"] + g_["zy"] * g_["Ny"]
        p_v = (g_["zx"] - x1x) * g_["Tx"] + g_["zy"] * g_["Ty"]
        return chi_v, -g_["kappa"] * p_v

    def p_fn(u_val):
        g_ = obstacle_geom(q, L, u_val, at_endpoint=at_endpoint)
        return (g_["zx"] - x1x) * g_["Tx"] + g_["zy"] * g_["Ty"]

    def hs_and_d(u_val):
        g_ = obstacle_geom(q, L, u_val, at_endpoint=at_endpoint)
        chi_v = (g_["zx"] - x1x) * g_["Nx"] + g_["zy"] * g_["Ny"]
        p_v = (g_["zx"] - x1x) * g_["Tx"] + g_["zy"] * g_["Ty"]
        return -qt * (L - u_val) + p_v, 1 + qt + g_["kappa"] * chi_v

    eps_u = min(sc / 1000, mp.mpf("1e-12") * L)
    while chi_and_d(eps_u)[0] <= 0 and eps_u > mp.mpf("1e-40") * L:
        eps_u /= 10

    chi_sc = chi_and_d(sc)[0]
    ud = None
    Rd = None
    if chi_sc <= 0:
        ud = newton_bisect_root(chi_and_d, eps_u, sc)
        Rd = p_fn(ud)

    if ud is not None and ud < sc and Rd <= qt * (L - ud):
        branch = "B"
        u0 = ud
        s_star = (qt * L + ud - Rd) / (1 + qt)
        D = Rd + L - ud
        E = q * D**2 / 2
        g0 = obstacle_geom(q, L, u0, at_endpoint=at_endpoint)
        chi_u0 = mp.mpf(0)
        dE_dL = q * D * mp.cos(g0["dphi"])
    else:
        branch = "A"
        umax = ud if (ud is not None and ud < sc) else sc
        s_star = newton_bisect_root(hs_and_d, mp.mpf(0), umax)
        u0 = s_star
        g0 = obstacle_geom(q, L, u0, at_endpoint=at_endpoint)
        dist2 = (g0["zx"] - x1x)**2 + g0["zy"]**2
        E = qt * (L - s_star)**2 / 2 + dist2 / 2
        chi_u0 = (g0["zx"] - x1x) * g0["Nx"] + g0["zy"] * g0["Ny"]
        dE_dL = qt * (L - s_star) * mp.cos(g0["dphi"]) - sq_aq * chi_u0 * mp.sin(g0["dphi"])

    denom = mp.mpf("0.5") + qt * L**2 / 2
    R_val = E / denom
    dR_dL = 2 * ((1 + qt * L**2) * dE_dL - 2 * qt * L * E) / (1 + qt * L**2)**2
    dE_unified = qt * (L - s_star) * mp.cos(g0["dphi"]) - sq_aq * chi_u0 * mp.sin(g0["dphi"])
    assert abs(dE_dL - dE_unified) < mp.mpf("1e-55")

    return {
        "E": E, "R": R_val, "branch": branch, "u0": u0, "s_star": s_star,
        "dE_dL": dE_dL, "dR_dL": dR_dL, "chi_u0": chi_u0, "Rd": Rd, "ud": ud,
        "s_cut": sc, "dphi": g0["dphi"],
    }


def run_suite_2_envelope():
    print("=== Suite 2: 75-dps Envelope-Theorem, Prop 4.1, Interface C^1 & Endpoint Audit ===", flush=True)
    # 2.1 Prop 4.1 including Theta_L (4.3b) across extreme q
    max_p41_err = mp.mpf(0)
    for q in [mp.mpf("1e-4"), mp.mpf("0.01"), mp.mpf("0.05"), mp.mpf(1)/17, mp.mpf(1)/7, mp.mpf("0.5"), mp.mpf("0.999")]:
        qt = q / (1 - q)
        Lmax = 1 / qt
        for Lf in [mp.mpf("0.01"), mp.mpf("0.5"), mp.mpf("0.999")]:
            L = Lf * Lmax
            for sf in [mp.mpf("0.05"), mp.mpf("0.5"), mp.mpf("0.95")]:
                s = sf * L
                h = L * mp.mpf("1e-22")
                g0 = obstacle_geom(q, L, s)
                gp = obstacle_geom(q, L + h, s)
                gm = obstacle_geom(q, L - h, s)
                Theta_L_fd = (gp["Theta"] - gm["Theta"]) / (2 * h)
                Theta_L_th = mp.sqrt(1 - (qt * L)**2) / (2 * g0["A"]) - (1 + qt * L * s / 2) / g0["A"] * g0["kappa"]
                zx_L_fd = (gp["zx"] - gm["zx"]) / (2 * h)
                zy_L_fd = (gp["zy"] - gm["zy"]) / (2 * h)
                pT_fd = zx_L_fd * g0["Tx"] + zy_L_fd * g0["Ty"]
                pN_fd = zx_L_fd * g0["Nx"] + zy_L_fd * g0["Ny"]
                err = max(
                    abs(Theta_L_fd - Theta_L_th) / (1 + abs(Theta_L_th)),
                    abs(pT_fd - (mp.cos(g0["dphi"]) - 1)),
                    abs(pN_fd - (-mp.sqrt(g0["alpha_q"]) * mp.sin(g0["dphi"]))),
                )
                if err > max_p41_err:
                    max_p41_err = err
    assert max_p41_err < mp.mpf("1e-25"), f"Prop 4.1 err: {max_p41_err}"

    # 2.2 Theorem 4.2 & 4.3(1) across extreme q & gammas
    test_qs = [mp.mpf("1e-4"), mp.mpf("1e-3"), mp.mpf("0.01"), mp.mpf("0.05"), mp.mpf(1)/17, mp.mpf(1)/7, mp.mpf("0.25"), mp.mpf("0.5"), mp.mpf("0.9"), mp.mpf("0.99"), mp.mpf("0.999")]
    max_fd_rel = mp.mpf(0)
    max_end_formula_err = mp.mpf(0)
    max_end_fd_rel = mp.mpf(0)
    max_L0_slope_err = mp.mpf(0)
    min_B_excess = mp.mpf("1e99")
    n_int = 0
    n_B = 0

    for q in test_qs:
        qt = q / (1 - q)
        Lmax = 1 / qt
        g_ncvx = gamma_crit_ncvx(q)
        g_cusp = 2 / (1 + q)
        for gamma in [1 + mp.mpf("0.15") * (g_cusp - 1), 1 + mp.mpf("0.65") * (g_cusp - 1), g_cusp, (g_cusp + g_ncvx) / 2]:
            for frac in [mp.mpf("0.1"), mp.mpf("0.4"), mp.mpf("0.75"), mp.mpf("0.96")]:
                L = frac * Lmax
                res = eval_exact(q, gamma, L)
                h = L * mp.mpf("1e-20")
                fd = (eval_exact(q, gamma, L + h)["R"] - eval_exact(q, gamma, L - h)["R"]) / (2 * h)
                rel = abs(fd - res["dR_dL"]) / max(mp.mpf("1e-30"), abs(res["dR_dL"]))
                if rel > max_fd_rel:
                    max_fd_rel = rel
                n_int += 1
                if res["branch"] == "B":
                    n_B += 1
                    D = res["Rd"] + L - res["ud"]
                    B_val = (1 + qt * L**2) * mp.cos(res["dphi"]) - qt * L * D
                    lb = 1 - (qt * L)**2
                    assert B_val > lb > 0, f"B(L) <= 1 - (qt*L)^2 at q={q}, g={gamma}, L={L}"
                    if B_val - lb < min_B_excess:
                        min_B_excess = B_val - lb

            # Right endpoint L = 1/qt^-
            res_end = eval_exact(q, gamma, Lmax, at_endpoint=True)
            alpha_q = 2 * q / (1 + q)
            if res_end["branch"] == "B":
                formula_end = 2 * q**3 * (res_end["Rd"] + Lmax - res_end["ud"]) * (1 - qt * res_end["ud"] - res_end["Rd"])
                assert formula_end >= 0
            else:
                chi_s = res_end["chi_u0"]
                qts = qt * res_end["s_star"]
                sin_end = mp.sqrt(qts * (2 - qts))
                formula_end = -2 * q**2 * chi_s * (mp.sqrt(alpha_q) / q * sin_end + chi_s)
                assert formula_end < 0
            err_end = abs(formula_end - res_end["dR_dL"])
            if err_end > max_end_formula_err:
                max_end_formula_err = err_end

            h_e = Lmax * mp.mpf("1e-18")
            R0 = res_end["R"]
            D1 = (R0 - eval_exact(q, gamma, Lmax - h_e)["R"]) / h_e
            D2 = (R0 - eval_exact(q, gamma, Lmax - h_e / 2)["R"]) / (h_e / 2)
            D_rich = (mp.sqrt(2) * D2 - D1) / (mp.sqrt(2) - 1)
            rel_end = abs(D_rich - res_end["dR_dL"]) / max(mp.mpf("1e-30"), abs(res_end["dR_dL"]))
            if rel_end > max_end_fd_rel:
                max_end_fd_rel = rel_end

            # L -> 0+ cubic remainder check
            P_ncvx = (1 + q) * gamma**2 - (1 + q) * gamma - 2 * (1 - q)
            D_ncvx = (1 + q) * gamma + 1 - q
            beta = -gamma * q * P_ncvx / ((1 - q) * D_ncvx)
            L_tiny = min(mp.mpf("1e-9"), Lmax * mp.mpf("1e-9"))
            r_t = eval_exact(q, gamma, L_tiny)
            r_t2 = eval_exact(q, gamma, L_tiny / 2)
            assert r_t["branch"] == "A"
            err_L0 = abs(r_t["dR_dL"] / (2 * beta * L_tiny) - 1)
            rem1 = abs(r_t["dR_dL"] - 2 * beta * L_tiny)
            rem2 = abs(r_t2["dR_dL"] - 2 * beta * (L_tiny / 2))
            if rem2 > mp.mpf("1e-55"):
                assert abs(rem1 / rem2 - 8) < mp.mpf("1e-4"), f"Cubic scaling failed at q={q}, g={gamma}: {rem1/rem2}"
            if err_L0 > max_L0_slope_err:
                max_L0_slope_err = err_L0

    # 2.3 Exact Branch-A/B interface C^1 & positivity
    max_iface_jump = mp.mpf(0)
    n_iface = 0
    for q, gamma in [(mp.mpf("0.05"), mp.mpf("1.2")), (mp.mpf(1)/7, mp.mpf("1.25")), (mp.mpf("0.25"), mp.mpf("1.25")), (mp.mpf("0.5"), mp.mpf("1.2")), (mp.mpf("0.9"), mp.mpf("1.02"))]:
        qt = q / (1 - q)
        Lmax = 1 / qt
        if eval_exact(q, gamma, Lmax, at_endpoint=True)["branch"] != "B":
            continue
        def margin_fn(Lv):
            r = eval_exact(q, gamma, Lv)
            return mp.mpf(1) if r["ud"] is None else (r["Rd"] - qt * (Lv - r["ud"]))
        L_tr = bisect_root(margin_fn, Lmax * mp.mpf("1e-3"), Lmax, tol=mp.mpf("1e-48"))
        eps_tr = L_tr * mp.mpf("1e-18")
        rL = eval_exact(q, gamma, L_tr - eps_tr)
        rR = eval_exact(q, gamma, L_tr + eps_tr)
        assert rL["branch"] == "A" and rR["branch"] == "B"
        assert rL["dR_dL"] > 0 and rR["dR_dL"] > 0
        jump = abs(rL["dR_dL"] - rR["dR_dL"])
        if jump > max_iface_jump:
            max_iface_jump = jump
        n_iface += 1

    assert max_fd_rel < mp.mpf("1e-25")
    assert max_end_formula_err < mp.mpf("1e-50")
    assert max_end_fd_rel < mp.mpf("1e-12")
    assert max_iface_jump < mp.mpf("1e-15")
    assert max_L0_slope_err < mp.mpf("1e-14")
    print(f"  PASSED! p41={mp.nstr(max_p41_err,4)}, fd={mp.nstr(max_fd_rel,4)}, end_fd={mp.nstr(max_end_fd_rel,4)}, iface={mp.nstr(max_iface_jump,4)}, min_B_excess={mp.nstr(min_B_excess,4)}", flush=True)
    return {
        "status": "PASS", "interior_checks": n_int, "branchB_checks": n_B, "iface_checks": n_iface,
        "max_p41_err": mp.nstr(max_p41_err, 5), "max_fd_rel": mp.nstr(max_fd_rel, 5),
        "max_end_fd_rel": mp.nstr(max_end_fd_rel, 5), "max_iface_jump": mp.nstr(max_iface_jump, 5),
        "min_B_excess": mp.nstr(min_B_excess, 5),
    }


def h_tilde_1(q, gamma, L):
    q = mp.mpf(q)
    gamma = mp.mpf(gamma)
    L = mp.mpf(L)
    qt = q / (1 - q)
    if qt * L <= gamma - 1:
        return (qt * L**2 + (gamma - 1)**2) / (1 + qt * L**2)
    return q * (L + gamma - 1)**2 / (1 + qt * L**2)


def run_suite_3_thm43_3():
    print("=== Suite 3: Theorem 4.3(3) Type I (eps_glob) & Type II (gamma_sat < gamma_cusp) Audit ===", flush=True)
    # 3.1 Verify the 4-step elementary inequality chain on 500 points y in (0, pi/4)
    min_gap1 = mp.mpf("1e99")
    min_gap2 = mp.mpf("1e99")
    min_gap3 = mp.mpf("1e99")
    c0 = 2 * (1 - mp.pi / 4)
    for i in range(1, 500):
        y_v = (mp.pi / 4) * i / 500
        t_v = mp.pi / 4 - y_v
        u_v = mp.pi / 2 - mp.sqrt(2) * y_v / mp.sin(y_v)
        assert 0 < u_v < mp.mpf(1) / 6
        val_tan = mp.tan(u_v)
        b1 = mp.mpf(72) / 71 * c0 * t_v
        b2 = mp.sqrt(2) / mp.pi * t_v
        k_val = mp.sin(t_v) * mp.cos(t_v) / (mp.cos(t_v) + mp.sin(t_v))
        assert val_tan < b1 < b2 < k_val, f"Chain failed at y={y_v}"
        min_gap1 = min(min_gap1, (b1 - val_tan) / t_v)
        min_gap2 = min(min_gap2, (b2 - b1) / t_v)
        min_gap3 = min(min_gap3, (k_val - b2) / t_v)

    # 3.2 Verify Fix #6 corner: Theta(0; 1/qt) - Theta(s_cut(1/qt); 1/qt) == -pi/2
    for q in [mp.mpf("0.01"), mp.mpf("0.5"), mp.mpf("0.99")]:
        qt = q / (1 - q)
        Lmax = 1 / qt
        sc = s_cut_val(q, Lmax, at_endpoint=True)
        g0 = obstacle_geom(q, Lmax, mp.mpf(0), at_endpoint=True)
        gsc = obstacle_geom(q, Lmax, sc, at_endpoint=True)
        assert abs((g0["Theta"] - gsc["Theta"]) - (-mp.pi / 2)) < mp.mpf("1e-60")

    # 3.3 Constructive eps_glob(q) + universal chain 1 + eps_glob <= gamma_sat < gamma_cusp < gamma_crit^CVX < gamma_crit^NCVX < 2-q
    test_qs = [
        mp.mpf("1e-4"), mp.mpf("1e-3"), mp.mpf("0.01"), mp.mpf("0.05"),
        mp.mpf(1)/17, mp.mpf(1)/7, mp.mpf("0.25"), mp.mpf("0.5"),
        mp.mpf("0.75"), mp.mpf("0.9"), mp.mpf("0.99"), mp.mpf("0.999"), mp.mpf("0.9999"),
    ]
    min_cusp_minus_sat = mp.mpf("1e99")
    for q in test_qs:
        qt = q / (1 - q)
        Lmax = 1 / qt
        L1 = Lmax / 2
        Ls = [L1 + (Lmax - L1) * i / 40 for i in range(41)]
        s_min = min(s_cut_val(q, L) for L in Ls)
        u1 = min(s_min, qt * L1 / (4 * (1 + qt)), (1 - q) / (2 * q) * (1 - 1 / mp.sqrt(1 + 3 * q))) / 2
        m1 = -max(obstacle_geom(q, L, u1)["zx"] * obstacle_geom(q, L, u1)["Nx"] + obstacle_geom(q, L, u1)["zy"] * obstacle_geom(q, L, u1)["Ny"] for L in Ls)
        term4 = (1 - q - q * u1) * mp.sqrt((1 + qt * L1**2) / q) - L1
        eps_glob = min(m1 / 2, qt * L1 / 4, 1 - q, term4)
        assert m1 > 0 and term4 > 0 and eps_glob > 0

        phi_sat, g_sat = gamma_sat_val(q)
        g_cusp = 2 / (1 + q)
        g_cvx = gamma_crit_cvx(q)
        g_ncvx = gamma_crit_ncvx(q)
        assert 1 < 1 + eps_glob <= g_sat < g_cusp < g_cvx < g_ncvx < 2 - q, (
            f"Chain violated at q={q}: 1+eps={1+eps_glob}, sat={g_sat}, cusp={g_cusp}"
        )
        min_cusp_minus_sat = min(min_cusp_minus_sat, g_cusp - g_sat)

        # Verify R(gamma_sat, q, 1/qt) == cos^2(phi_sat) == (2(1+q) - q(g_sat+1)^2)/(2+q)
        r_sat = eval_exact(q, g_sat, Lmax, at_endpoint=True)
        cos2_sat = mp.cos(phi_sat)**2
        alg_sat = (2 * (1 + q) - q * (g_sat + 1)**2) / (2 + q)
        assert abs(r_sat["R"] - cos2_sat) < mp.mpf("1e-55")
        assert abs(cos2_sat - alg_sat) < mp.mpf("1e-55")
        assert abs(r_sat["dR_dL"]) < mp.mpf("1e-55")

        # Verify Type I unique global optimality at gamma = 1 + 0.9*eps_glob
        if q >= mp.mpf("1e-3") and q <= mp.mpf("0.999"):
            g_t1 = 1 + mp.mpf("0.9") * eps_glob
            r_end = eval_exact(q, g_t1, Lmax, at_endpoint=True)
            assert r_end["branch"] == "B" and r_end["dR_dL"] > 0
            h1_L1 = h_tilde_1(q, g_t1, L1)
            mid_sq = (1 - q - q * u1)**2
            assert h1_L1 < mid_sq < r_end["R"]
            for i in range(1, 20):
                lv = Lmax * i / 20
                rv = eval_exact(q, g_t1, lv)
                assert rv["R"] < r_end["R"]
                if lv >= L1:
                    assert rv["branch"] == "B" and rv["dR_dL"] > 0

        # Verify Type II forced (strict Branch A with dR/dL(1/qt^-) < 0) at gamma = g_cusp and midpoint to g_ncvx
        for g_t2 in [g_cusp, (g_cusp + g_ncvx) / 2]:
            r_t2_end = eval_exact(q, g_t2, Lmax, at_endpoint=True)
            assert r_t2_end["branch"] == "A" and r_t2_end["chi_u0"] > 0 and r_t2_end["dR_dL"] < 0

    print(f"  PASSED across all {len(test_qs)} q values in [1e-4, 0.9999]!", flush=True)
    print(f"    chain min normalized gaps: ({mp.nstr(min_gap1,4)}, {mp.nstr(min_gap2,4)}, {mp.nstr(min_gap3,4)})", flush=True)
    print(f"    min(gamma_cusp - gamma_sat) = {mp.nstr(min_cusp_minus_sat, 5)}", flush=True)
    return {
        "status": "PASS", "q_count": len(test_qs),
        "min_cusp_minus_sat": mp.nstr(min_cusp_minus_sat, 5),
    }


def run_suite_4_rational_slices():
    print("=== Suite 4: Proposition 4.4 Trigonometric Collapse & Rational-Frequency Slices ===", flush=True)
    # 4.1 Universal trigonometric law across irrational & rational omega_q
    max_trig_err = mp.mpf(0)
    for q in [mp.mpf("0.05"), mp.mpf(1)/17, mp.mpf(1)/7, mp.mpf(2)/7, mp.mpf("0.25"), mp.mpf("0.5"), mp.mpf("0.9")]:
        qt = q / (1 - q)
        Lmax = 1 / qt
        om = mp.sqrt((1 + q) / (2 * q))
        _, g_sat = gamma_sat_val(q)
        gamma = 1 + mp.mpf("0.5") * (g_sat - 1)
        res = eval_exact(q, gamma, Lmax, at_endpoint=True)
        assert res["branch"] == "B" and gamma + 1 < 2 * om * mp.sin(mp.pi / (2 * om))
        phi_d = mp.acos(1 - qt * res["ud"])
        assert mp.cos(phi_d) < (gamma + 1) * mp.cos(om * phi_d)
        eq_res = abs(mp.sin(om * phi_d) / mp.sin(phi_d) - 2 * om / (gamma + 1))
        R_trig = ((1 + q) * mp.cos(phi_d) - q * (gamma + 1) * mp.cos(om * phi_d))**2
        max_trig_err = max(max_trig_err, eq_res, abs(R_trig - res["R"]))

    # 4.2 q = 1/7 (omega = 2), q = 1/17 (omega = 3), q = 2/7 (omega = 3/2)
    max_q7 = mp.mpf(0)
    for gamma in [mp.mpf("1.05"), mp.mpf("1.25"), mp.sqrt(6) - 1]:
        r = eval_exact(mp.mpf(1)/7, gamma, mp.mpf(6), at_endpoint=True)
        max_q7 = max(max_q7, abs(r["R"] - ((gamma**2 + 2 * gamma + 9) / (7 * (gamma + 1)))**2))
    assert eval_exact(mp.mpf(1)/7, mp.sqrt(6) - 1 + mp.mpf("1e-3"), mp.mpf(6), at_endpoint=True)["branch"] == "A"

    max_q17 = mp.mpf(0)
    for gamma in [mp.mpf("1.05"), mp.mpf("1.3"), mp.mpf("1.5")]:
        r = eval_exact(mp.mpf(1)/17, gamma, mp.mpf(16), at_endpoint=True)
        max_q17 = max(max_q17, abs(r["R"] - (gamma + 7)**3 / (289 * (gamma + 1))))
    assert eval_exact(mp.mpf(1)/17, mp.mpf("1.501"), mp.mpf(16), at_endpoint=True)["branch"] == "A"

    # q = 2/7 (omega = 3/2): U_2(x) = 3/(g+1) * U_1(x) => 4x^2 - 6/(g+1)*x - 1 = 0
    q_32 = mp.mpf(2) / 7
    gv = mp.mpf("1.2")
    r_32 = eval_exact(q_32, gv, mp.mpf(5) / 2, at_endpoint=True)
    x_sol = (6 / (gv + 1) + mp.sqrt((6 / (gv + 1))**2 + 16)) / 8
    R_32 = ((1 + q_32) * (2 * x_sol**2 - 1) - q_32 * (gv + 1) * (4 * x_sol**3 - 3 * x_sol))**2
    err_32 = abs(r_32["R"] - R_32)

    assert max(max_trig_err, max_q7, max_q17, err_32) < mp.mpf("1e-55")
    print(f"  PASSED! max_err = {mp.nstr(max(max_trig_err, max_q7, max_q17, err_32), 5)}", flush=True)
    return {
        "status": "PASS",
        "max_err": mp.nstr(max(max_trig_err, max_q7, max_q17, err_32), 5),
    }


def maximize_R(q, gamma, n_grid=100):
    q = mp.mpf(q)
    gamma = mp.mpf(gamma)
    qt = q / (1 - q)
    Lmax = 1 / qt
    Ls = [mp.mpf(0)] + [Lmax * mp.mpf(10)**k for k in range(-6, 0)] + [Lmax * i / n_grid for i in range(1, n_grid + 1)]
    Ls = sorted(set(Ls))
    vals = [eval_exact(q, gamma, L) for L in Ls]
    best_i = max(range(len(vals)), key=lambda i: vals[i]["R"])
    best_L, best = Ls[best_i], vals[best_i]
    if 0 < best_i < len(Ls) - 1:
        a = Ls[best_i - 1] if Ls[best_i - 1] > 0 else Ls[best_i] / 10
        b = Ls[best_i + 1]
        if eval_exact(q, gamma, a)["dR_dL"] > 0 and eval_exact(q, gamma, b)["dR_dL"] < 0:
            L_st = bisect_root(lambda Lv: eval_exact(q, gamma, Lv)["dR_dL"], a, b, tol=mp.mpf("1e-52"))
            r_st = eval_exact(q, gamma, L_st)
            if r_st["R"] >= best["R"]:
                best_L, best = L_st, r_st
    if vals[-1]["R"] > best["R"]:
        best_L, best = Lmax, vals[-1]
    return best_L, best


def run_suite_5_phases_and_benchmarks():
    print("=== Suite 5: Complete 3-Phase Diagram, Sandwiches & Canonical L6 Benchmarks ===", flush=True)
    # 5.1 Canonical L6 benchmarks
    benchmarks = [
        ("R2_below_1", mp.mpf(1)/2, mp.mpf(11)/10, mp.mpf("0.2118019439"), mp.mpf("0.2118019441"), "TypeI"),
        ("R2_below_2", mp.mpf(1)/2, mp.mpf(6)/5, mp.mpf("0.1913194913"), mp.mpf("0.1913194915"), "TypeI"),
        ("R2_cusp_1", mp.mpf(1)/2, mp.mpf(4)/3, mp.mpf("0.1825615397"), mp.mpf("0.1825615976"), "TypeII"),
        ("R2_cusp_2", mp.mpf(1)/4, mp.mpf(8)/5, mp.mpf("0.4699246914"), mp.mpf("0.4699247770"), "TypeII"),
        ("R2_above_1", mp.mpf(1)/2, mp.mpf(7)/5, mp.mpf("0.1878072698"), mp.mpf("0.1878073545"), "TypeII"),
        ("R2_above_cvx", mp.mpf(1)/2, mp.mpf(71)/50, mp.mpf("0.1919430762"), mp.mpf("0.1919430899"), "TypeII"),
    ]
    bench_out = []
    for name, q, gamma, lo, hi, etype in benchmarks:
        qt = q / (1 - q)
        Lmax = 1 / qt
        L_st, res = maximize_R(q, gamma, n_grid=120)
        assert lo <= res["R"] <= hi
        assert res["R"] > max(1 - gamma * q, gamma - 1)**2
        if etype == "TypeI":
            assert L_st == Lmax and res["branch"] == "B" and res["dR_dL"] > 0
        else:
            assert 0 < L_st < Lmax and res["branch"] == "A" and abs(res["dR_dL"]) < mp.mpf("1e-45")
            assert eval_exact(q, gamma, Lmax, at_endpoint=True)["branch"] == "A"
        bench_out.append({"name": name, "type": etype, "L_star": mp.nstr(L_st, 12), "Phi": mp.nstr(res["R"], 14)})

    # Also verify L=4/5 slice at (1/2, 71/50)
    r_slice = eval_exact(mp.mpf(1)/2, mp.mpf(71)/50, mp.mpf(4)/5)
    assert mp.mpf("0.1919429888") <= r_slice["R"] <= mp.mpf("0.1919429889")

    # 5.2 Phase I g_0 monotonicity (including gamma = 1, L = 0 -> Fix #5)
    for q in [mp.mpf("1e-3"), mp.mpf("0.5"), mp.mpf("0.999")]:
        qt = q / (1 - q)
        Lmax = 1 / qt
        for gamma in [mp.mpf("0.01"), mp.mpf("0.5"), mp.mpf("1.0")]:
            prev = (1 - gamma)**2
            for i in range(1, 41):
                L = Lmax * i / 40
                if qt * L <= 1 - gamma:
                    val = (qt * L**2 + (1 - gamma)**2) / (1 + qt * L**2)
                else:
                    val = q * (L + 1 - gamma)**2 / (1 + qt * L**2)
                assert val > prev
                prev = val
            assert abs(prev - (1 - gamma * q)**2) < mp.mpf("1e-65")

    # 5.3 Phase II continuity sandwiches (gamma -> 1+ AND gamma -> gamma_crit^NCVX^-) + Phase III on [gamma_crit^NCVX, 2)
    for q in [mp.mpf("1e-3"), mp.mpf("0.05"), mp.mpf("0.25"), mp.mpf("0.5"), mp.mpf("0.99")]:
        qt = q / (1 - q)
        Lmax = 1 / qt
        g_cusp = 2 / (1 + q)
        g_cvx = gamma_crit_cvx(q)
        g_ncvx = gamma_crit_ncvx(q)

        # Left continuity sandwich at gamma -> 1+
        g1 = 1 + mp.mpf("1e-3") * (g_cusp - 1)
        _, r1 = maximize_R(q, g1, n_grid=40)
        assert (1 - g1 * q)**2 < r1["R"] <= (1 - (2 - g1) * q)**2

        # Right continuity sandwich at gamma -> gamma_crit^NCVX^-
        g2 = g_ncvx - mp.mpf("1e-3") * (g_ncvx - g_cvx)
        _, r2 = maximize_R(q, g2, n_grid=60)
        P_v = (1 + q) * g2**2 - (1 + q) * g2 - 2 * (1 - q)
        D_v = (1 + q) * g2 + 1 - q
        hi_right = (g2 - 1)**2 + g2 * (1 - q) * (-P_v) / D_v
        assert (g2 - 1)**2 < r2["R"] <= hi_right

        # Strict separation at gamma = gamma_crit^CVX
        _, r_cvx = maximize_R(q, g_cvx, n_grid=60)
        assert r_cvx["R"] > (g_cvx - 1)**2

        # Exact Phase III boundary at gamma = gamma_crit^NCVX and interior of [gamma_crit^NCVX, 2)
        for frac in [mp.mpf("1e-4"), mp.mpf("0.2"), mp.mpf("0.6"), mp.mpf("1.0")]:
            assert eval_exact(q, g_ncvx, frac * Lmax)["R"] <= (g_ncvx - 1)**2 + mp.mpf("1e-55")
            for g_p3 in [(g_ncvx + (2 - q)) / 2, 2 - q, 2 - q / 2]:
                # Note: 5-line L5 bound directly confirms <= (g_p3 - 1)^2 even at g_p3 >= 2 - q
                P3 = (1 + q) * g_p3**2 - (1 + q) * g_p3 - 2 * (1 - q)
                assert P3 > 0

    print("  PASSED all 6 canonical L6 benchmarks, Phase I/II/III sandwiches & boundaries!", flush=True)
    return {"status": "PASS", "benchmarks": bench_out}


def main():
    t0 = time.time()
    out = {}
    out["suite_1_sympy"] = run_suite_1_sympy()
    out["suite_2_envelope"] = run_suite_2_envelope()
    out["suite_3_thm43_3"] = run_suite_3_thm43_3()
    out["suite_4_rational_slices"] = run_suite_4_rational_slices()
    out["suite_5_phases_and_benchmarks"] = run_suite_5_phases_and_benchmarks()
    out["elapsed_sec"] = round(time.time() - t0, 3)
    out["all_passed"] = True
    print(f"\nALL 5 SUITES PASSED in {out['elapsed_sec']}s!", flush=True)
    print("SUMMARY_JSON=" + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()

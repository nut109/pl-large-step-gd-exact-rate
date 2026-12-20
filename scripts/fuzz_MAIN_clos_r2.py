#!/usr/bin/env python3
"""
Remote Verification & Adversarial Audit Script for MAIN (Round 2):
Exact Worst-Case Single-Step PL Contraction Rate (Master Synthesis)

Runs CPU-only on renfashen@10.120.17.132.
Suites:
  1. Exact SymPy symbolic verification of all Envelope-Theorem identities,
     Branch B cancellation, singular right-endpoint laws, Type I trigonometric
     collapse, rational-frequency slices (q=1/7, q=1/17), Phase I/II sandwiches,
     Taylor expansions (q -> 0+, q -> 1-), L -> 0+ slope, and Thm 4.3(3) margins.
  2. 55-digit mpmath Envelope-Theorem derivative audit (Branch A, Branch B,
     exact Branch-A/B interface C^1 smoothness & positivity, singular endpoint
     L = 1/qt in both Branch B and Branch A, and L -> 0+ slope) across extreme q
     including wrap-around q < 1/17.
  3. Constructive global maximality audit for Theorem 4.3(3) (Type I on
     (1, 1 + eps_glob(q))) across q in [1e-3, 0.999].
  4. Exact rational-frequency algebraic slices (q = 1/7, omega = 2; q = 1/17,
     omega = 3) and universal Type I trigonometric law across irrational omega.
  5. Global phase diagram, boundary limits (L=0, L=1/qt, q < 1/17, q -> 0+,
     q -> 1-, gamma -> 1+, gamma = gamma_crit^{CVX}, gamma = gamma_crit^{NCVX}),
     and all canonical L6 benchmarks (Type I vs Type II stationary residuals).
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "4"

import json
import math
import sys
import time
import sympy as sp
import mpmath as mp

mp.mp.dps = 75


def run_suite_1_sympy():
    print("=== Suite 1: Exact SymPy Symbolic Verification ===")
    q, g, L, s, u, phi = sp.symbols("q g L s u phi", positive=True)
    qt = q / (1 - q)
    alpha_q = 2 * q / (1 + q)
    A = 1 + qt * L**2 / 2
    c2 = qt * (qt + sp.Rational(1, 2)) / A
    tau = L - s
    Rbar2 = 4 * A - 2 * qt * tau**2
    Rbar = sp.sqrt(Rbar2)
    Rbar_s = 2 * qt * tau / Rbar
    Rbar_L = 2 * qt * s / Rbar
    one_m_Rbs2 = sp.simplify(1 - Rbar_s**2)
    one_m_qt2L2 = 1 - (qt * L)**2

    # 1.1 Check 1 - R_bar_s^2 = 4*A*(1 - c^2*tau^2)/R_bar^2
    diff_1 = sp.simplify(one_m_Rbs2 - 4 * A * (1 - c2 * tau**2) / Rbar2)
    assert diff_1 == 0, f"1 - Rbar_s^2 mismatch: {diff_1}"

    # 1.2 Check d/dL (c*L) = c/A and d/dL (c*(L-s)) = c*(1 + qt*L*s/2)/A
    c = sp.sqrt(c2)
    diff_cL = sp.simplify(sp.diff(c * L, L) - c / A)
    diff_ctau = sp.simplify(sp.diff(c * tau, L) - c * (1 + qt * L * s / 2) / A)
    assert diff_cL == 0 and diff_ctau == 0, f"c derivatives failed: {diff_cL}, {diff_ctau}"

    # 1.3 Check exact projections <z_L, T> and <z_L, N>
    # Use symbols for positive roots to avoid branch ambiguity
    W_L = sp.sqrt(one_m_qt2L2)       # sqrt(1 - (qt*L)^2) = sqrt(A)*sqrt(1 - c^2*L^2)
    W_s = sp.sqrt(one_m_Rbs2)        # sqrt(1 - Rbar_s^2) = 2*sqrt(A)*sqrt(1 - c^2*tau^2)/Rbar
    alpha_L = W_L / (2 * A) - (1 + qt * L * s / 2) * W_s / (A * Rbar)

    zL_T = Rbar_L * Rbar_s + Rbar * alpha_L * W_s
    zL_N = -Rbar_L * W_s + Rbar * alpha_L * Rbar_s

    target_zL_T = Rbar * W_s * W_L / (2 * A) + c2 * L * tau - 1
    target_zL_N = qt * tau * W_L / A - qt * L * Rbar * W_s / (2 * A)

    diff_T = sp.simplify(zL_T - target_zL_T)
    diff_N = sp.simplify(zL_N - target_zL_N)
    assert diff_T == 0, f"<z_L, T> mismatch: {diff_T}"
    assert diff_N == 0, f"<z_L, N> mismatch: {diff_N}"

    # Also verify trigonometric identification with Delta_phi = asin(c*L) - asin(c*tau):
    # sqrt(1 - c^2*L^2) = W_L / sqrt(A), sqrt(1 - c^2*tau^2) = Rbar * W_s / (2*sqrt(A))
    # => cos(Delta_phi) = W_L*Rbar*W_s/(2*A) + c^2*L*tau = 1 + <z_L, T>
    # => -sqrt(alpha_q)*sin(Delta_phi) = sqrt(alpha_q)*(c*tau*W_L/sqrt(A) - c*L*Rbar*W_s/(2*sqrt(A)))
    # Check sqrt(alpha_q)*c/sqrt(A) == qt/A
    diff_aqc = sp.simplify(alpha_q * c2 / A - (qt / A)**2)
    assert diff_aqc == 0, f"sqrt(alpha_q)*c/sqrt(A) mismatch: {diff_aqc}"

    # Check cancellation in d/dL Theta(s; L) at L -> 1/qt
    # d/dL [asin(c*L)/sqrt(alpha_q) - asin(qt*L)] = (c/(sqrt(alpha_q)*A*sqrt(1-c^2*L^2))) - qt/sqrt(1-qt^2*L^2)
    # Using sqrt(1 - c^2*L^2) = sqrt(1 - qt^2*L^2)/sqrt(A):
    # numerator = (c/(sqrt(alpha_q)*sqrt(A)) - qt) = (qt + 1/2)/A - qt = (1 - qt^2*L^2)/(2*A)
    diff_theta_cancel = sp.simplify(
        (qt + sp.Rational(1, 2)) / A - qt - (1 - (qt * L)**2) / (2 * A)
    )
    assert diff_theta_cancel == 0, f"Theta_L cancellation failed: {diff_theta_cancel}"

    # 1.4 Branch B exact cancellation identity (Theorem 4.3(1)):
    # (1 + qt*L^2)*c^2*L*(L-u) - qt*L*(1+qt)*(L-u) == -qt*L*(L-u)*(1 - qt^2*L^2)/(2*A)
    cancel_B = sp.simplify(
        (1 + qt * L**2) * c2 * L * (L - u)
        - qt * L * (1 + qt) * (L - u)
        + qt * L * (L - u) * (1 - (qt * L)**2) / (2 * A)
    )
    assert cancel_B == 0, f"Branch B cancellation failed: {cancel_B}"

    # 1.5 Singular right-endpoint L = 1/qt identities (Branch A & Branch B)
    L_end = 1 / qt
    A_end = sp.simplify(A.subs(L, L_end))
    c2_end = sp.simplify(c2.subs(L, L_end))
    assert sp.simplify(A_end - 1 / alpha_q) == 0, f"A(1/qt) != 1/alpha_q: {A_end}"
    assert sp.simplify(c2_end - qt**2) == 0, f"c(1/qt)^2 != qt^2: {c2_end}"

    # Branch B right-endpoint derivative:
    Rd_sym = sp.symbols("R_d", positive=True)
    D_end = Rd_sym + L_end - u
    cos_end_B = qt * (L_end - u)
    dR_dL_B_end = sp.simplify(
        2 * q * D_end * ((1 + qt * L_end**2) * cos_end_B - qt * L_end * D_end)
        / (1 + qt * L_end**2)**2
    )
    target_B_end = 2 * q**3 * D_end * (1 - qt * u - Rd_sym)
    assert sp.simplify(dR_dL_B_end - target_B_end) == 0, f"Endpoint Branch B failed: {dR_dL_B_end}"

    # Branch A right-endpoint derivative:
    chi_sym = sp.symbols("chi_s", positive=True)
    s_star = sp.symbols("s_star", positive=True)
    cos_end_A = 1 - qt * s_star
    sin_end_A = sp.sqrt(1 - cos_end_A**2)
    dE_dL_A_end = qt * (L_end - s_star) * cos_end_A - sp.sqrt(alpha_q) * chi_sym * sin_end_A
    E_A_end = qt * (L_end - s_star)**2 / 2 + (qt**2 * (L_end - s_star)**2 + chi_sym**2) / 2
    dR_dL_A_end = sp.simplify(
        2 * ((1 + qt * L_end**2) * dE_dL_A_end - 2 * qt * L_end * E_A_end)
        / (1 + qt * L_end**2)**2
    )
    target_A_end = -2 * q**2 * chi_sym * (sp.sqrt(alpha_q) / q * sin_end_A + chi_sym)
    assert sp.simplify(dR_dL_A_end - target_A_end) == 0, f"Endpoint Branch A failed: {dR_dL_A_end}"

    # 1.6 Type I rational-frequency algebraic slices (q = 1/7, omega = 2; q = 1/17, omega = 3)
    # q = 1/7 => omega = 2, cos(phi) = 2/(g+1), cos(2*phi) = 8/(g+1)^2 - 1
    q7 = sp.Rational(1, 7)
    c_phi7 = 2 / (g + 1)
    c_2phi7 = 2 * c_phi7**2 - 1
    R_7 = sp.simplify(((1 + q7) * c_phi7 - q7 * (g + 1) * c_2phi7)**2)
    target_R7 = ((g**2 + 2 * g + 9) / (7 * (g + 1)))**2
    assert sp.simplify(R_7 - target_R7) == 0, f"q=1/7 formula failed: {R_7}"
    # Branch B condition cos(phi) <= (g+1)*cos(2*phi) <=> (g+1)^2 <= 6
    cond7 = sp.simplify((g + 1) * c_2phi7 - c_phi7 - (6 - (g + 1)**2) / (g + 1))
    assert cond7 == 0, f"q=1/7 Branch B cond failed: {cond7}"

    # q = 1/17 => omega = 3, cos(phi) = sqrt((g+7)/(g+1))/2
    q17 = sp.Rational(1, 17)
    c_phi17 = sp.sqrt((g + 7) / (g + 1)) / 2
    c_3phi17 = 4 * c_phi17**3 - 3 * c_phi17
    R_17 = sp.simplify(((1 + q17) * c_phi17 - q17 * (g + 1) * c_3phi17)**2)
    target_R17 = (g + 7)**3 / (289 * (g + 1))
    assert sp.simplify(R_17 - target_R17) == 0, f"q=1/17 formula failed: {R_17}"
    # Branch B condition cos(phi) <= (g+1)*cos(3*phi) <=> 3 - 2*g >= 0
    cond17 = sp.simplify((g + 1) * c_3phi17 - c_phi17 - (3 - 2 * g) * c_phi17)
    assert cond17 == 0, f"q=1/17 Branch B cond failed: {cond17}"

    # 1.7 Phase I & Phase II sandwich upper bounds
    # Phase I: g(L) = q*(L + 1 - gamma)^2 / (1 + qt*L^2)
    g_p1 = q * (L + 1 - g)**2 / (1 + qt * L**2)
    dg_p1 = sp.simplify(sp.diff(g_p1, L) - 2 * q * (L + 1 - g) * (1 - qt * (1 - g) * L) / (1 + qt * L**2)**2)
    assert dg_p1 == 0
    assert sp.simplify(g_p1.subs(L, L_end) - (1 - g * q)**2) == 0
    # Continuity at L = (1 - g)/qt:
    h_p1_left = (qt * L**2 + (1 - g)**2) / (1 + qt * L**2)
    assert sp.simplify(h_p1_left.subs(L, (1 - g) / qt) - g_p1.subs(L, (1 - g) / qt)) == 0

    # Phase II upper sandwich h_tilde_1(L):
    h1_right = q * (L + g - 1)**2 / (1 + qt * L**2)
    dh1_right = sp.simplify(sp.diff(h1_right, L) - 2 * q * (L + g - 1) * (1 - qt * (g - 1) * L) / (1 + qt * L**2)**2)
    assert dh1_right == 0
    assert sp.simplify(h1_right.subs(L, L_end) - (1 - (2 - g) * q)**2) == 0
    h1_left = (qt * L**2 + (g - 1)**2) / (1 + qt * L**2)
    assert sp.simplify(h1_left.subs(L, (g - 1) / qt) - h1_right.subs(L, (g - 1) / qt)) == 0

    # Theorem 4.3(3) L_1 = 1/(2*qt) algebra
    L1 = 1 / (2 * qt)
    rad_L1 = sp.simplify(sp.sqrt((1 + qt * L1**2) / q) - sp.sqrt(1 + 3 * q) / (2 * q))
    assert rad_L1 == 0, f"L1 radical mismatch: {rad_L1}"
    h1_L1_g1 = sp.simplify(h1_right.subs({L: L1, g: 1}) - (1 - q)**2 / (1 + 3 * q))
    assert h1_L1_g1 == 0

    # 1.8 Six Taylor expansions of critical boundaries (q -> 0+ and q -> 1-)
    eps = sp.symbols("eps", positive=True)
    g_cusp = 2 / (1 + q)
    g_cvx = (2 * q - 1 + sp.sqrt(1 + 4 * q - 4 * q**2)) / (2 * q)
    g_ncvx = (1 + sp.sqrt((9 - 7 * q) / (1 + q))) / 2

    s_cusp_0 = sp.series(g_cusp, q, 0, 3).removeO()
    s_cvx_0 = sp.series(g_cvx, q, 0, 3).removeO()
    s_ncvx_0 = sp.series(g_ncvx, q, 0, 3).removeO()
    assert sp.simplify(s_cusp_0 - (2 - 2 * q + 2 * q**2)) == 0
    assert sp.simplify(s_cvx_0 - (2 - 2 * q + 4 * q**2)) == 0
    assert sp.simplify(s_ncvx_0 - (2 - sp.Rational(4, 3) * q + sp.Rational(20, 27) * q**2)) == 0

    s_cusp_1 = sp.series(g_cusp.subs(q, 1 - eps), eps, 0, 3).removeO()
    s_cvx_1 = sp.series(g_cvx.subs(q, 1 - eps), eps, 0, 3).removeO()
    s_ncvx_1 = sp.series(g_ncvx.subs(q, 1 - eps), eps, 0, 3).removeO()
    assert sp.simplify(s_cusp_1 - (1 + eps / 2 + eps**2 / 4)) == 0
    assert sp.simplify(s_cvx_1 - (1 + eps - eps**2)) == 0
    assert sp.simplify(s_ncvx_1 - (1 + eps - eps**2 / 2)) == 0

    # 1.9 L -> 0+ slope verification: dR/dL = 2*beta(g, q)*L + O(L^3)
    P_ncvx = (1 + q) * g**2 - (1 + q) * g - 2 * (1 - q)
    D_ncvx = (1 + q) * g + 1 - q
    beta_gq = -g * q * P_ncvx / ((1 - q) * D_ncvx)
    s_ncvx_coeff = 2 * g * q / D_ncvx
    lead_dR = 2 * qt * (g * (2 - g) - g * s_ncvx_coeff)
    assert sp.simplify(lead_dR - 2 * beta_gq) == 0, f"L->0+ slope mismatch: {lead_dR} vs {2*beta_gq}"

    print("  ALL SymPy symbolic identities PASSED with exact zero residual!")
    return {"status": "PASS", "identities_checked": 22}


# ---------- High-Precision mpmath Core Evaluators ----------

def gamma_crit_cvx(q):
    q = mp.mpf(q)
    return (2 * q - 1 + mp.sqrt(1 + 4 * q - 4 * q**2)) / (2 * q)


def gamma_crit_ncvx(q):
    q = mp.mpf(q)
    return (1 + mp.sqrt((9 - 7 * q) / (1 + q))) / 2


def obstacle_geom(q, L, s, at_endpoint=False):
    """Evaluate R_bar, R_bar_s, alpha_bar, Theta, z_bar, T, N, Delta_phi, kappa at (q, L, s)."""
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
    # Cancellation-free 1 - c^2*tau^2 = (1 - (qt*L)^2 + qt*(qt + 1/2)*s*(2*L - s)) / A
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
        "R_bar": R_bar,
        "R_bar_s": R_bar_s,
        "alpha_bar": alpha_bar,
        "Theta": Theta,
        "zx": zx,
        "zy": zy,
        "Tx": Tx,
        "Ty": Ty,
        "Nx": Nx,
        "Ny": Ny,
        "dphi": dphi,
        "A": A,
        "c": c,
        "qt": qt,
        "alpha_q": alpha_q,
        "kappa": kappa,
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
    assert fa * fb <= 0, f"Bracket invalid: f({float(a)})={float(fa)}, f({float(b)})={float(fb)}"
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
    assert fa * fb <= 0, f"Bisection bracket invalid: f({float(a)})={float(fa)}, f({float(b)})={float(fb)}"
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
    """Exact high-precision evaluation of E_exact, R, branch, u_0, s*, and Envelope dR/dL."""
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
            "E": (gamma - 1)**2 / 2,
            "R": (gamma - 1)**2,
            "branch": "ZERO",
            "u0": mp.mpf(0),
            "s_star": mp.mpf(0),
            "dE_dL": mp.mpf(0),
            "dR_dL": mp.mpf(0),
            "chi_u0": gamma - 1,
            "Rd": None,
            "ud": None,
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

    # Find tiny left point where chi > 0 (needed at L = 1/qt where chi(0) = 0)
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
    # Also compute unified formula to verify agreement
    dE_unified = qt * (L - s_star) * mp.cos(g0["dphi"]) - sq_aq * chi_u0 * mp.sin(g0["dphi"])
    assert abs(dE_dL - dE_unified) < mp.mpf("1e-55"), f"Unified dE mismatch: {abs(dE_dL - dE_unified)}"

    return {
        "E": E,
        "R": R_val,
        "branch": branch,
        "u0": u0,
        "s_star": s_star,
        "dE_dL": dE_dL,
        "dR_dL": dR_dL,
        "chi_u0": chi_u0,
        "Rd": Rd,
        "ud": ud,
        "s_cut": sc,
        "dphi": g0["dphi"],
    }


def run_suite_2_envelope():
    print("=== Suite 2: 55-Digit mpmath Envelope-Theorem & Endpoint Audit ===")
    test_qs = [
        mp.mpf("1e-3"),
        mp.mpf("0.01"),
        mp.mpf("0.05"),   # < 1/17 wrap-around regime
        mp.mpf(1) / 7,
        mp.mpf(1) / 4,
        mp.mpf(1) / 2,
        mp.mpf("0.9"),
        mp.mpf("0.99"),
        mp.mpf("0.999"),
    ]
    max_fd_rel = mp.mpf(0)
    max_iface_jump = mp.mpf(0)
    min_branchB_slope = mp.mpf("1e99")
    max_end_formula_err = mp.mpf(0)
    max_end_fd_rel = mp.mpf(0)
    max_L0_slope_err = mp.mpf(0)
    n_interior_checks = 0
    n_branchB_checks = 0
    n_iface_checks = 0

    for q in test_qs:
        qt = q / (1 - q)
        Lmax = 1 / qt
        g_ncvx = gamma_crit_ncvx(q)
        g_cusp = 2 / (1 + q)
        gammas = [
            1 + mp.mpf("0.15") * (g_cusp - 1),
            1 + mp.mpf("0.65") * (g_cusp - 1),
            g_cusp,
            (g_cusp + g_ncvx) / 2,
        ]
        for gamma in gammas:
            # Interior FD checks across multiple L fractions
            for frac in [mp.mpf("0.1"), mp.mpf("0.35"), mp.mpf("0.65"), mp.mpf("0.9"), mp.mpf("0.98")]:
                L = frac * Lmax
                res = eval_exact(q, gamma, L)
                h = L * mp.mpf("1e-20")
                rp = eval_exact(q, gamma, L + h)["R"]
                rm = eval_exact(q, gamma, L - h)["R"]
                fd = (rp - rm) / (2 * h)
                rel = abs(fd - res["dR_dL"]) / max(mp.mpf("1e-30"), abs(res["dR_dL"]))
                if rel > max_fd_rel:
                    max_fd_rel = rel
                n_interior_checks += 1
                if res["branch"] == "B":
                    n_branchB_checks += 1
                    assert res["dR_dL"] > 0, f"Branch B interior slope <= 0 at q={q}, g={gamma}, L={L}"
                    if res["dR_dL"] < min_branchB_slope:
                        min_branchB_slope = res["dR_dL"]

            # Right-endpoint law (L = 1/qt) check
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

            # One-sided Richardson extrapolation at L = 1/qt
            # Note: since R'(L) has sqrt(1 - qt*L) term, expansion is R(Lmax - h) = R(Lmax) - c1*h + c15*h^(3/2) + c2*h^2
            # Wait: check! In D1(h) = (R(Lmax) - R(Lmax - h))/h = c1 - c15*h^(1/2) - c2*h + ...
            # Richardson eliminating h^(1/2): (sqrt(2)*D1(h/2) - D1(h))/(sqrt(2) - 1) cancels h^(1/2)!
            h_e = Lmax * mp.mpf("1e-18")
            R0 = res_end["R"]
            D_h = (R0 - eval_exact(q, gamma, Lmax - h_e)["R"]) / h_e
            D_h2 = (R0 - eval_exact(q, gamma, Lmax - h_e / 2)["R"]) / (h_e / 2)
            D_rich = (mp.sqrt(2) * D_h2 - D_h) / (mp.sqrt(2) - 1)
            rel_end = abs(D_rich - res_end["dR_dL"]) / max(mp.mpf("1e-30"), abs(res_end["dR_dL"]))
            if rel_end > max_end_fd_rel:
                max_end_fd_rel = rel_end

            # L -> 0+ slope check: dR/dL / (2*beta*L) -> 1
            P_ncvx = (1 + q) * gamma**2 - (1 + q) * gamma - 2 * (1 - q)
            D_ncvx = (1 + q) * gamma + 1 - q
            beta = -gamma * q * P_ncvx / ((1 - q) * D_ncvx)
            L_tiny = Lmax * mp.mpf("1e-9")
            res_tiny = eval_exact(q, gamma, L_tiny)
            assert res_tiny["branch"] == "A"
            slope_ratio = res_tiny["dR_dL"] / (2 * beta * L_tiny)
            err_L0 = abs(slope_ratio - 1)
            if err_L0 > max_L0_slope_err:
                max_L0_slope_err = err_L0

    # Exact Branch-A/B interface checks
    iface_cases = [
        (mp.mpf("0.05"), mp.mpf("1.2")),
        (mp.mpf(1) / 7, mp.mpf("1.25")),
        (mp.mpf(1) / 4, mp.mpf("1.25")),
        (mp.mpf(1) / 2, mp.mpf("1.15")),
        (mp.mpf(1) / 2, mp.mpf("1.2")),
        (mp.mpf("0.9"), mp.mpf("1.02")),
    ]
    for q, gamma in iface_cases:
        qt = q / (1 - q)
        Lmax = 1 / qt
        res_end = eval_exact(q, gamma, Lmax)
        if res_end["branch"] != "B":
            continue
        # Find exact transition L_trans where Rd - qt*(L - ud) = 0
        # For small L it's Branch A; at Lmax it's Branch B
        def margin_fn(L_val):
            r = eval_exact(q, gamma, L_val)
            if r["ud"] is None:
                return mp.mpf(1)
            return r["Rd"] - qt * (L_val - r["ud"])

        lo = Lmax * mp.mpf("1e-3")
        hi = Lmax
        assert margin_fn(lo) > 0 and margin_fn(hi) < 0
        L_tr = bisect_root(margin_fn, lo, hi, tol=mp.mpf("1e-45"))
        eps_tr = L_tr * mp.mpf("1e-18")
        rL = eval_exact(q, gamma, L_tr - eps_tr)
        rR = eval_exact(q, gamma, L_tr + eps_tr)
        assert rL["branch"] == "A" and rR["branch"] == "B"
        jump = abs(rL["dR_dL"] - rR["dR_dL"])
        if jump > max_iface_jump:
            max_iface_jump = jump
        assert rL["dR_dL"] > 0 and rR["dR_dL"] > 0
        n_iface_checks += 1

    assert max_fd_rel < mp.mpf("1e-25"), f"FD rel err too big: {max_fd_rel}"
    assert max_end_formula_err < mp.mpf("1e-50"), f"Endpoint formula err: {max_end_formula_err}"
    assert max_end_fd_rel < mp.mpf("1e-12"), f"Endpoint FD rel err: {max_end_fd_rel}"
    assert max_iface_jump < mp.mpf("1e-15"), f"Interface jump too big: {max_iface_jump}"
    assert max_L0_slope_err < mp.mpf("1e-14"), f"L->0 slope err too big: {max_L0_slope_err}"
    print(f"  PASSED ({n_interior_checks} interior, {n_branchB_checks} Branch-B, {n_iface_checks} interfaces):")
    print(f"    max_fd_rel = {mp.nstr(max_fd_rel, 6)}")
    print(f"    max_end_formula_err = {mp.nstr(max_end_formula_err, 6)}")
    print(f"    max_end_fd_rel = {mp.nstr(max_end_fd_rel, 6)}")
    print(f"    max_iface_jump = {mp.nstr(max_iface_jump, 6)}")
    print(f"    min_branchB_slope = {mp.nstr(min_branchB_slope, 6)}")
    print(f"    max_L0_slope_err = {mp.nstr(max_L0_slope_err, 6)}")
    return {
        "status": "PASS",
        "interior_checks": n_interior_checks,
        "branchB_checks": n_branchB_checks,
        "iface_checks": n_iface_checks,
        "max_fd_rel": mp.nstr(max_fd_rel, 6),
        "max_end_formula_err": mp.nstr(max_end_formula_err, 6),
        "max_end_fd_rel": mp.nstr(max_end_fd_rel, 6),
        "max_iface_jump": mp.nstr(max_iface_jump, 6),
        "min_branchB_slope": mp.nstr(min_branchB_slope, 6),
        "max_L0_slope_err": mp.nstr(max_L0_slope_err, 6),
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
    print("=== Suite 3: Constructive Global Maximality for Theorem 4.3(3) (Fix [1]) ===")
    test_qs = [
        mp.mpf("1e-3"),
        mp.mpf("0.01"),
        mp.mpf("0.05"),
        mp.mpf(1) / 17,
        mp.mpf(1) / 7,
        mp.mpf(1) / 4,
        mp.mpf(1) / 2,
        mp.mpf("0.75"),
        mp.mpf("0.9"),
        mp.mpf("0.99"),
        mp.mpf("0.999"),
    ]
    rows = []
    for q in test_qs:
        qt = q / (1 - q)
        Lmax = 1 / qt
        L1 = Lmax / 2
        # Sample s_cut on [L1, Lmax] to get s_min (note s_cut(L) is monotonic, check grid of 40 pts)
        Ls_grid = [L1 + (Lmax - L1) * i / 40 for i in range(41)]
        s_min = min(s_cut_val(q, L) for L in Ls_grid)
        bound_u1 = min(
            s_min,
            qt * L1 / (4 * (1 + qt)),
            ((1 - q) / (2 * q)) * (1 - 1 / mp.sqrt(1 + 3 * q)),
        )
        u1 = bound_u1 / 2
        assert u1 > 0

        # Compute m1 = -max_{L in [L1, Lmax]} chi(u1; L; gamma=1)
        def chi_g1(L_val):
            g_ = obstacle_geom(q, L_val, u1)
            return g_["zx"] * g_["Nx"] + g_["zy"] * g_["Ny"]

        chi_vals = [chi_g1(L) for L in Ls_grid]
        max_chi_g1 = max(chi_vals)
        assert max_chi_g1 < 0, f"chi(u1; L; 1) not negative at q={q}: {max_chi_g1}"
        m1 = -max_chi_g1

        fourth_term = (1 - q - q * u1) * mp.sqrt((1 + qt * L1**2) / q) - L1
        assert fourth_term > 0
        eps_glob = min(m1 / 2, qt * L1 / 4, 1 - q, fourth_term)
        assert eps_glob > 0

        g_ncvx = gamma_crit_ncvx(q)
        for mult in [mp.mpf("0.1"), mp.mpf("0.5"), mp.mpf("0.95")]:
            gamma = 1 + mult * eps_glob
            assert gamma < 2 - q and gamma < g_ncvx, f"gamma not in Phase II at q={q}"
            res_end = eval_exact(q, gamma, Lmax)
            assert res_end["branch"] == "B" and res_end["ud"] < u1 and res_end["dR_dL"] > 0

            # Check Half (a): every L in [L1, Lmax] in strict Branch B with dR/dL > 0
            for i in range(1, 21):
                L = L1 + (Lmax - L1) * i / 20
                r = eval_exact(q, gamma, L)
                assert r["branch"] == "B", f"Not Branch B at q={q}, L={L}"
                assert r["ud"] < u1, f"u_d >= u1 at q={q}, L={L}"
                assert r["Rd"] < qt * (L - r["ud"])
                assert r["dR_dL"] > 0
                if i < 20:
                    assert r["R"] < res_end["R"]

            # Check Half (b): R(L) <= h_tilde_1(L1) < (1 - q - q*u1)^2 < R(Lmax) on [0, L1]
            h1_L1 = h_tilde_1(q, gamma, L1)
            mid_sq = (1 - q - q * u1)**2
            assert h1_L1 < mid_sq < res_end["R"], (
                f"Sandwich failed at q={q}, g={gamma}: h1={float(h1_L1)}, mid={float(mid_sq)}, Rend={float(res_end['R'])}"
            )
            for i in range(0, 21):
                L = L1 * i / 20
                r = eval_exact(q, gamma, L)
                assert r["R"] <= h_tilde_1(q, gamma, L) + mp.mpf("1e-50")
                assert r["R"] <= h1_L1 + mp.mpf("1e-50")
                assert r["R"] < res_end["R"]

        rows.append((float(q), float(u1), float(m1), float(eps_glob)))
    print(f"  PASSED across all {len(test_qs)} q values in [1e-3, 0.999]!")
    return {"status": "PASS", "q_count": len(test_qs), "sample": rows[:4] + rows[-2:]}


def run_suite_4_rational_slices():
    print("=== Suite 4: Exact Rational-Frequency Slices (q=1/7, q=1/17) & Universal Trig Law ===")
    # 4.1 Universal trigonometric law at L = 1/qt across rational and irrational omega_q
    max_trig_err = mp.mpf(0)
    for q in [mp.mpf("0.05"), mp.mpf(1) / 17, mp.mpf(1) / 7, mp.mpf(1) / 4, mp.mpf(1) / 2, mp.mpf("0.9")]:
        qt = q / (1 - q)
        Lmax = 1 / qt
        omega = mp.sqrt((1 + q) / (2 * q))
        gamma = 1 + mp.mpf("0.1") * (2 / (1 + q) - 1)
        res = eval_exact(q, gamma, Lmax)
        assert res["branch"] == "B"
        phi_d = mp.acos(1 - qt * res["ud"])
        # Check sin(omega*phi)/sin(phi) = 2*omega/(gamma+1)
        eq_res = abs(mp.sin(omega * phi_d) / mp.sin(phi_d) - 2 * omega / (gamma + 1))
        Rd_trig = -(gamma + 1) * mp.cos(omega * phi_d) + 2 * mp.cos(phi_d)
        R_trig = ((1 + q) * mp.cos(phi_d) - q * (gamma + 1) * mp.cos(omega * phi_d))**2
        err = max(eq_res, abs(Rd_trig - res["Rd"]), abs(R_trig - res["R"]))
        if err > max_trig_err:
            max_trig_err = err
    assert max_trig_err < mp.mpf("1e-50"), f"Trig law error: {max_trig_err}"

    # 4.2 q = 1/7 (omega = 2, L = 6), gamma in (1, sqrt(6) - 1]
    q7 = mp.mpf(1) / 7
    g_sat7 = mp.sqrt(6) - 1
    max_err_7 = mp.mpf(0)
    for gamma in [mp.mpf("1.02"), mp.mpf("1.1"), mp.mpf("1.2"), mp.mpf("1.35"), g_sat7 - mp.mpf("1e-6"), g_sat7]:
        res = eval_exact(q7, gamma, mp.mpf(6), at_endpoint=True)
        if gamma < g_sat7:
            assert res["branch"] == "B" and res["dR_dL"] > 0
        else:
            assert abs(res["dR_dL"]) < mp.mpf("1e-60")
        rat_val = ((gamma**2 + 2 * gamma + 9) / (7 * (gamma + 1)))**2
        err = abs(res["R"] - rat_val)
        if err > max_err_7:
            max_err_7 = err
        # Check dense scan over L in [0, 6] confirms L = 6 is global max
        for j in range(0, 60):
            L = mp.mpf(6) * j / 60
            assert eval_exact(q7, gamma, L)["R"] < res["R"]
    # Just above sqrt(6) - 1 -> switches to strict Branch A at L = 6 with dR/dL(6-) < 0
    res7_above = eval_exact(q7, g_sat7 + mp.mpf("0.01"), mp.mpf(6), at_endpoint=True)
    assert res7_above["branch"] == "A" and res7_above["dR_dL"] < 0

    # 4.3 q = 1/17 (omega = 3, L = 16), gamma in (1, 3/2]
    q17 = mp.mpf(1) / 17
    g_sat17 = mp.mpf("1.5")
    max_err_17 = mp.mpf(0)
    for gamma in [mp.mpf("1.02"), mp.mpf("1.15"), mp.mpf("1.3"), mp.mpf("1.45"), g_sat17 - mp.mpf("1e-6"), g_sat17]:
        res = eval_exact(q17, gamma, mp.mpf(16), at_endpoint=True)
        if gamma < g_sat17:
            assert res["branch"] == "B" and res["dR_dL"] > 0
        else:
            assert abs(res["dR_dL"]) < mp.mpf("1e-60")
        rat_val = (gamma + 7)**3 / (289 * (gamma + 1))
        err = abs(res["R"] - rat_val)
        if err > max_err_17:
            max_err_17 = err
        for j in range(0, 60):
            L = mp.mpf(16) * j / 60
            assert eval_exact(q17, gamma, L)["R"] < res["R"]
    res17_above = eval_exact(q17, g_sat17 + mp.mpf("0.01"), mp.mpf(16), at_endpoint=True)
    assert res17_above["branch"] == "A" and res17_above["dR_dL"] < 0

    assert max_err_7 < mp.mpf("1e-50") and max_err_17 < mp.mpf("1e-50")
    print(f"  PASSED! max_trig_err={mp.nstr(max_trig_err, 6)}, max_err_q1/7={mp.nstr(max_err_7, 6)}, max_err_q1/17={mp.nstr(max_err_17, 6)}")
    return {
        "status": "PASS",
        "max_trig_err": mp.nstr(max_trig_err, 6),
        "max_err_q1_7": mp.nstr(max_err_7, 6),
        "max_err_q1_17": mp.nstr(max_err_17, 6),
    }


def maximize_R(q, gamma, n_grid=80):
    """High-precision global maximization of R(gamma, q, L) on [0, 1/qt]."""
    q = mp.mpf(q)
    gamma = mp.mpf(gamma)
    qt = q / (1 - q)
    Lmax = 1 / qt

    # Sample log + linear grid
    Ls = [mp.mpf(0)]
    for k in range(-6, 0):
        Ls.append(Lmax * mp.mpf(10)**k)
    for i in range(1, n_grid + 1):
        Ls.append(Lmax * i / n_grid)
    Ls = sorted(set(Ls))

    vals = [eval_exact(q, gamma, L) for L in Ls]
    best_idx = max(range(len(vals)), key=lambda i: vals[i]["R"])
    best = vals[best_idx]
    best_L = Ls[best_idx]

    # Refine if interior stationary point exists
    if 0 < best_idx < len(Ls) - 1:
        a = Ls[best_idx - 1]
        b = Ls[best_idx + 1]
        if a == 0:
            a = Ls[best_idx] / 10
        fa = eval_exact(q, gamma, a)["dR_dL"]
        fb = eval_exact(q, gamma, b)["dR_dL"]
        if fa > 0 and fb < 0:
            L_star = bisect_root(lambda L_: eval_exact(q, gamma, L_)["dR_dL"], a, b, tol=mp.mpf("1e-52"))
            res_star = eval_exact(q, gamma, L_star)
            if res_star["R"] >= best["R"]:
                best = res_star
                best_L = L_star
    # Also check endpoint Lmax explicitly
    res_end = vals[-1]
    if res_end["R"] > best["R"]:
        best = res_end
        best_L = Lmax
    return best_L, best


def run_suite_5_benchmarks_and_phases():
    print("=== Suite 5: Canonical L6 Benchmarks, Phase Boundaries & Extreme Corner Cases ===")
    # 5.1 Canonical L6 benchmarks
    benchmarks = [
        ("R2_below_1", mp.mpf(1) / 2, mp.mpf(11) / 10, mp.mpf("0.2118019439"), mp.mpf("0.2118019441"), "TypeI"),
        ("R2_below_2", mp.mpf(1) / 2, mp.mpf(6) / 5, mp.mpf("0.1913194913"), mp.mpf("0.1913194915"), "TypeI"),
        ("R2_cusp_1", mp.mpf(1) / 2, mp.mpf(4) / 3, mp.mpf("0.1825615397"), mp.mpf("0.1825615976"), "TypeII"),
        ("R2_cusp_2", mp.mpf(1) / 4, mp.mpf(8) / 5, mp.mpf("0.4699246914"), mp.mpf("0.4699247770"), "TypeII"),
        ("R2_above_1", mp.mpf(1) / 2, mp.mpf(7) / 5, mp.mpf("0.1878072698"), mp.mpf("0.1878073545"), "TypeII"),
        ("R2_above_cvx", mp.mpf(1) / 2, mp.mpf(71) / 50, mp.mpf("0.1919430762"), mp.mpf("0.1919430899"), "TypeII"),
    ]
    bench_out = []
    for name, q, gamma, lo, hi, expected_type in benchmarks:
        qt = q / (1 - q)
        Lmax = 1 / qt
        L_star, res = maximize_R(q, gamma, n_grid=120)
        assert lo <= res["R"] <= hi, f"Benchmark {name} outside L6 bracket: {float(res['R'])}"
        quad_1d = max(1 - gamma * q, gamma - 1)**2
        assert res["R"] > quad_1d
        if expected_type == "TypeI":
            assert L_star == Lmax and res["branch"] == "B" and res["dR_dL"] > 0
            stat_res = mp.mpf(0)
        else:
            assert 0 < L_star < Lmax and res["branch"] == "A"
            # Verify Type II coupled stationary system residual
            g0 = obstacle_geom(q, L_star, res["s_star"])
            x1x = 1 - gamma
            p_val = (g0["zx"] - x1x) * g0["Tx"] + g0["zy"] * g0["Ty"]
            hs_res = abs(-qt * (L_star - res["s_star"]) + p_val)
            dR_res = abs(res["dR_dL"])
            stat_res = max(hs_res, dR_res)
            assert stat_res < mp.mpf("1e-45"), f"Type II residual too big at {name}: {stat_res}"
            # Also confirm right endpoint is strict Branch A with dR/dL < 0
            res_end = eval_exact(q, gamma, Lmax)
            assert res_end["branch"] == "A" and res_end["dR_dL"] < 0
        bench_out.append({
            "name": name,
            "type": expected_type,
            "L_star": mp.nstr(L_star, 12),
            "Phi": mp.nstr(res["R"], 14),
            "stat_res": mp.nstr(stat_res, 4),
        })

    # 5.2 Boundary & extreme checks across q in [1e-3, 0.999]
    boundary_qs = [mp.mpf("1e-3"), mp.mpf("0.01"), mp.mpf("0.05"), mp.mpf("0.25"), mp.mpf("0.5"), mp.mpf("0.9"), mp.mpf("0.99"), mp.mpf("0.999")]
    min_cvx_sep = mp.mpf("1e99")
    max_ncvx_excess = mp.mpf(0)
    min_sandwich_margin = mp.mpf("1e99")
    for q in boundary_qs:
        g_cusp = 2 / (1 + q)
        g_cvx = gamma_crit_cvx(q)
        g_ncvx = gamma_crit_ncvx(q)
        assert 1 < g_cusp < g_cvx < g_ncvx < 2 - q

        # (a) gamma -> 1+ sandwich check
        g_near1 = 1 + mp.mpf("1e-3") * (g_cusp - 1)
        _, r_near1 = maximize_R(q, g_near1, n_grid=40)
        lo_sw = (1 - g_near1 * q)**2
        hi_sw = (1 - (2 - g_near1) * q)**2
        assert lo_sw < r_near1["R"] <= hi_sw, f"gamma->1+ sandwich failed at q={q}"
        if hi_sw - r_near1["R"] < min_sandwich_margin:
            min_sandwich_margin = hi_sw - r_near1["R"]

        # (b) gamma = gamma_crit^{CVX}(q): strict separation Phi > (g_cvx - 1)^2 = rho_PL^{cvx}
        L_cvx, r_cvx = maximize_R(q, g_cvx, n_grid=60)
        sep_cvx = r_cvx["R"] - (g_cvx - 1)**2
        assert sep_cvx > 0 and L_cvx > 0, f"CVX separation failed at q={q}"
        if sep_cvx < min_cvx_sep:
            min_cvx_sep = sep_cvx

        # (c) gamma = gamma_crit^{NCVX}(q): exact Phase III boundary Phi = (g_ncvx - 1)^2
        qt = q / (1 - q)
        Lmax = 1 / qt
        for frac in [mp.mpf("1e-4"), mp.mpf("0.05"), mp.mpf("0.2"), mp.mpf("0.5"), mp.mpf("0.8"), mp.mpf("1.0")]:
            r_nc = eval_exact(q, g_ncvx, frac * Lmax)
            excess = r_nc["R"] - (g_ncvx - 1)**2
            if excess > max_ncvx_excess:
                max_ncvx_excess = excess
            assert excess <= mp.mpf("1e-50"), f"Excess > 0 at gamma_crit_NCVX, q={q}, frac={frac}: {excess}"

        # (d) Strictly inside Phase III: gamma = (g_ncvx + (2 - q))/2
        g_p3 = (g_ncvx + (2 - q)) / 2
        for frac in [mp.mpf("0.1"), mp.mpf("0.5"), mp.mpf("1.0")]:
            r_p3 = eval_exact(q, g_p3, frac * Lmax)
            assert r_p3["R"] < (g_p3 - 1)**2

    print("  PASSED all 6 canonical L6 benchmarks and all extreme boundary checks!")
    print(f"    min_cvx_sep (at gamma_crit^CVX across q in [1e-3, 0.999]) = {mp.nstr(min_cvx_sep, 6)}")
    print(f"    max_ncvx_excess (at gamma_crit^NCVX) = {mp.nstr(max_ncvx_excess, 6)}")
    print(f"    min_sandwich_margin (near gamma -> 1+) = {mp.nstr(min_sandwich_margin, 6)}")
    return {
        "status": "PASS",
        "benchmarks": bench_out,
        "min_cvx_sep": mp.nstr(min_cvx_sep, 6),
        "max_ncvx_excess": mp.nstr(max_ncvx_excess, 6),
        "min_sandwich_margin": mp.nstr(min_sandwich_margin, 6),
    }


def main():
    t0 = time.time()
    out = {}
    out["suite_1_sympy"] = run_suite_1_sympy()
    out["suite_2_envelope"] = run_suite_2_envelope()
    out["suite_3_thm43_3"] = run_suite_3_thm43_3()
    out["suite_4_rational_slices"] = run_suite_4_rational_slices()
    out["suite_5_benchmarks_and_phases"] = run_suite_5_benchmarks_and_phases()
    out["elapsed_sec"] = round(time.time() - t0, 3)
    out["all_passed"] = True
    print(f"\nALL 5 SUITES PASSED in {out['elapsed_sec']}s!")
    print("SUMMARY_JSON=" + json.dumps(out))


if __name__ == "__main__":
    main()

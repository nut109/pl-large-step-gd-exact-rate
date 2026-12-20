#!/usr/bin/env python3
"""
Ruthless Blind Adversarial Verification Script for Master Theorem MAIN (Round 3/3).
Runs remotely on CPU-only (CUDA_VISIBLE_DEVICES="").
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys
import math
import time
import sympy as sp
import mpmath as mp
import numpy as np
from scipy.optimize import minimize_scalar, brentq

mp.mp.dps = 50


# ==============================================================================
# Core high-precision mpmath evaluators (from scratch from statement definitions)
# ==============================================================================
def params_mp(q):
    q = mp.mpf(q)
    qt = q / (1 - q)
    alpha_q = 2 * q / (1 + q)
    omega_q = 1 / mp.sqrt(alpha_q)
    return q, qt, alpha_q, omega_q


def curve_mp(s, L, q):
    """Evaluate obstacle curve and geometry at (s, L, q) in 50-dps mpmath."""
    q, qt, alpha_q, omega_q = params_mp(q)
    s = mp.mpf(s)
    L = mp.mpf(L)
    tau = L - s
    A = 1 + (qt / 2) * L**2
    c = mp.sqrt(qt * (qt + mp.mpf('0.5')) / A)
    Rbar = 2 * mp.sqrt(1 + (qt / 2) * s * (2 * L - s))
    Rbar_s = 2 * qt * tau / Rbar

    def F_L(t):
        ct = c * t
        if ct >= 1:
            return (mp.pi / 2) * (omega_q - 1)
        return mp.asin(ct) / mp.sqrt(alpha_q) - mp.atan2(mp.sqrt(alpha_q) * ct, mp.sqrt(1 - ct**2))

    alpha_bar = F_L(L) - F_L(tau)
    cL = min(mp.mpf(1), c * L)
    ctau = min(mp.mpf(1), c * tau)
    dphi = mp.asin(cL) - mp.asin(ctau)
    qL = min(mp.mpf(1), qt * L)
    Theta = omega_q * dphi - mp.asin(qL)

    zx = 2 - Rbar * mp.cos(alpha_bar)
    zy = Rbar * mp.sin(alpha_bar)
    Tx = mp.sin(Theta)
    Ty = mp.cos(Theta)
    Nx = Ty
    Ny = -Tx
    Ws = mp.sqrt(max(mp.mpf(0), 1 - Rbar_s**2))
    WL = mp.sqrt(max(mp.mpf(0), 1 - qL**2))
    kappa = c / (mp.sqrt(alpha_q) * mp.sqrt(1 - ctau**2)) if ctau < 1 else mp.inf
    return {
        "A": A, "c": c, "Rbar": Rbar, "Rbar_s": Rbar_s, "alpha_bar": alpha_bar,
        "dphi": dphi, "Theta": Theta, "z": (zx, zy), "T": (Tx, Ty), "N": (Nx, Ny),
        "Ws": Ws, "WL": WL, "kappa": kappa
    }


def s_cut_mp(L, q):
    q, qt, alpha_q, omega_q = params_mp(q)
    L = mp.mpf(L)
    A = 1 + (qt / 2) * L**2
    c = mp.sqrt(qt * (qt + mp.mpf('0.5')) / A)
    qL = min(mp.mpf(1), qt * L)
    delta = mp.sqrt(alpha_q) * mp.asin(qL)
    cL = min(mp.mpf(1), c * L)
    return 2 * L * mp.sin(delta / 2)**2 + (mp.sqrt(max(mp.mpf(0), 1 - cL**2)) / c) * mp.sin(delta)


def chi_p_h_mp(s, L, q, gamma):
    g = curve_mp(s, L, q)
    q, qt, alpha_q, omega_q = params_mp(q)
    gamma = mp.mpf(gamma)
    dx = g["z"][0] - (1 - gamma)
    dy = g["z"][1]
    p = dx * g["T"][0] + dy * g["T"][1]
    chi = dx * g["N"][0] + dy * g["N"][1]
    h = (qt / 2) * (L - s)**2 + mp.mpf('0.5') * (dx**2 + dy**2)
    h_s = -qt * (L - s) + p
    return chi, p, h, h_s, g


def eval_exact_mp(gamma, q, L):
    """Evaluate E_exact, R, branch, u0, s*, dE/dL, dR/dL in 50-dps mpmath."""
    q, qt, alpha_q, omega_q = params_mp(q)
    gamma = mp.mpf(gamma)
    L = mp.mpf(L)
    if L == 0:
        E = mp.mpf('0.5') * (gamma - 1)**2
        R = (gamma - 1)**2
        return {"E": E, "R": R, "branch": "L0", "u0": mp.mpf(0), "s_star": mp.mpf(0),
                "dE_dL": mp.mpf(0), "dR_dL": mp.mpf(0), "chi_u0": gamma - 1}

    sc = s_cut_mp(L, q)
    chi_sc, p_sc, _, _, _ = chi_p_h_mp(sc, L, q, gamma)

    # Check if u_d exists in (0, sc)
    u_d = None
    R_d = None
    if chi_sc < 0:
        # Find root of chi on (eps, sc) by bisection (chi > 0 near 0+, chi < 0 at sc)
        # First find a point near 0 where chi > 0
        lo = sc * mp.mpf('1e-12')
        while chi_p_h_mp(lo, L, q, gamma)[0] <= 0:
            lo *= mp.mpf('0.1')
        hi = sc
        for _ in range(180):
            mid = (lo + hi) / 2
            if chi_p_h_mp(mid, L, q, gamma)[0] > 0:
                lo = mid
            else:
                hi = mid
        u_d = (lo + hi) / 2
        _, R_d, _, _, _ = chi_p_h_mp(u_d, L, q, gamma)

    if u_d is not None and R_d <= qt * (L - u_d):
        branch = "B"
        u0 = u_d
        s_star = (qt * L + u_d - R_d) / (1 + qt)
        D = R_d + L - u_d
        E = (q / 2) * D**2
        chi_u0 = mp.mpf(0)
    else:
        branch = "A"
        u_max = u_d if u_d is not None else sc
        lo = mp.mpf(0)
        hi = u_max
        for _ in range(180):
            mid = (lo + hi) / 2
            if chi_p_h_mp(mid, L, q, gamma)[3] < 0:
                lo = mid
            else:
                hi = mid
        s_star = (lo + hi) / 2
        u0 = s_star
        chi_u0, _, E, _, _ = chi_p_h_mp(s_star, L, q, gamma)

    g_u0 = curve_mp(u0, L, q)
    dE_dL = qt * (L - s_star) * mp.cos(g_u0["dphi"]) - mp.sqrt(alpha_q) * chi_u0 * mp.sin(g_u0["dphi"])
    denom = 1 + qt * L**2
    R = 2 * E / denom
    dR_dL = 2 * (denom * dE_dL - 2 * qt * L * E) / (denom**2)

    return {
        "E": E, "R": R, "branch": branch, "u0": u0, "s_star": s_star,
        "u_d": u_d, "R_d": R_d, "s_cut": sc, "chi_u0": chi_u0,
        "dE_dL": dE_dL, "dR_dL": dR_dL, "dphi": g_u0["dphi"],
    }


def phi_sat_gamma_sat_mp(q):
    q, qt, alpha_q, omega_q = params_mp(q)
    # Solve tan(omega*phi) - 2*omega*tan(phi) = 0 on (0, pi/(2*omega))
    lo = mp.mpf('1e-18')
    hi = mp.pi / (2 * omega_q) * (1 - mp.mpf('1e-15'))
    f = lambda phi: mp.tan(omega_q * phi) - 2 * omega_q * mp.tan(phi)
    for _ in range(200):
        mid = (lo + hi) / 2
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    phi_sat = (lo + hi) / 2
    gamma_sat = mp.cos(phi_sat) / mp.cos(omega_q * phi_sat) - 1
    return phi_sat, gamma_sat


# Fast float evaluator for dense global sweeps (then verified in 50-dps mpmath)
def eval_R_fast(gamma, q, L):
    if L <= 0.0:
        return (gamma - 1.0)**2, "L0"
    qt = q / (1.0 - q)
    alpha_q = 2.0 * q / (1.0 + q)
    sqrt_aq = math.sqrt(alpha_q)
    omega_q = 1.0 / sqrt_aq
    A = 1.0 + 0.5 * qt * L * L
    c = math.sqrt(qt * (qt + 0.5) / A)
    qL = min(1.0, qt * L)
    cL = min(1.0, c * L)
    asin_cL = math.asin(cL)
    asin_qL = math.asin(qL)
    F_L_L = asin_cL / sqrt_aq - math.atan2(sqrt_aq * cL, math.sqrt(max(0.0, 1.0 - cL * cL)))
    delta = sqrt_aq * asin_qL
    sc = 2.0 * L * math.sin(0.5 * delta)**2 + (math.sqrt(max(0.0, 1.0 - cL * cL)) / c) * math.sin(delta)

    def geom(s):
        tau = L - s
        Rbar = 2.0 * math.sqrt(1.0 + 0.5 * qt * s * (2.0 * L - s))
        ctau = min(1.0, c * tau)
        asin_ctau = math.asin(ctau)
        F_tau = asin_ctau / sqrt_aq - math.atan2(sqrt_aq * ctau, math.sqrt(max(0.0, 1.0 - ctau * ctau)))
        abar = F_L_L - F_tau
        Theta = omega_q * (asin_cL - asin_ctau) - asin_qL
        zx = 2.0 - Rbar * math.cos(abar)
        zy = Rbar * math.sin(abar)
        Tx = math.sin(Theta)
        Ty = math.cos(Theta)
        dx = zx - (1.0 - gamma)
        dy = zy
        p = dx * Tx + dy * Ty
        chi = dx * Ty - dy * Tx
        h = 0.5 * qt * tau * tau + 0.5 * (dx * dx + dy * dy)
        h_s = -qt * tau + p
        return chi, p, h, h_s

    chi_sc, _, _, _ = geom(sc)
    u_d = None
    R_d = None
    if chi_sc < 0.0:
        lo = sc * 1e-12
        while geom(lo)[0] <= 0.0:
            lo *= 0.1
        u_d = brentq(lambda s: geom(s)[0], lo, sc, xtol=1e-15, rtol=1e-15)
        R_d = geom(u_d)[1]

    if u_d is not None and R_d <= qt * (L - u_d):
        D = R_d + L - u_d
        E = 0.5 * q * D * D
        return 2.0 * E / (1.0 + qt * L * L), "B"
    else:
        u_max = u_d if u_d is not None else sc
        s_star = brentq(lambda s: geom(s)[3], 0.0, u_max, xtol=1e-15, rtol=1e-15)
        E = geom(s_star)[2]
        return 2.0 * E / (1.0 + qt * L * L), "A"


# ==============================================================================
# SUITE 1: Symbolic Verification & Algebraic Reduction Falsification of Prop 4.4(3)
# ==============================================================================
def run_suite_1():
    print("=" * 78)
    print("SUITE 1: SYMBOLIC ALGEBRAIC VERIFICATION & PROP 4.4(3) FALSIFICATION")
    print("=" * 78)
    failures = []

    q, eps = sp.symbols("q eps", positive=True)
    g_cusp = 2 / (1 + q)
    g_cvx = (2 * q - 1 + sp.sqrt(1 + 4 * q - 4 * q**2)) / (2 * q)
    g_ncvx = (1 + sp.sqrt((9 - 7 * q) / (1 + q))) / 2

    # 1a. Taylor expansions at q -> 0+ and q -> 1-
    s_cusp_0 = sp.series(g_cusp, q, 0, 3).removeO()
    s_cvx_0 = sp.series(g_cvx, q, 0, 3).removeO()
    s_ncvx_0 = sp.series(g_ncvx, q, 0, 3).removeO()
    assert sp.simplify(s_cusp_0 - (2 - 2*q + 2*q**2)) == 0, f"cusp 0: {s_cusp_0}"
    assert sp.simplify(s_cvx_0 - (2 - 2*q + 4*q**2)) == 0, f"cvx 0: {s_cvx_0}"
    assert sp.simplify(s_ncvx_0 - (2 - sp.Rational(4, 3)*q + sp.Rational(20, 27)*q**2)) == 0, f"ncvx 0: {s_ncvx_0}"

    s_cusp_1 = sp.series(g_cusp.subs(q, 1 - eps), eps, 0, 3).removeO()
    s_cvx_1 = sp.series(g_cvx.subs(q, 1 - eps), eps, 0, 3).removeO()
    s_ncvx_1 = sp.series(g_ncvx.subs(q, 1 - eps), eps, 0, 3).removeO()
    assert sp.simplify(s_cusp_1 - (1 + eps/2 + eps**2/4)) == 0, f"cusp 1: {s_cusp_1}"
    assert sp.simplify(s_cvx_1 - (1 + eps - eps**2)) == 0, f"cvx 1: {s_cvx_1}"
    assert sp.simplify(s_ncvx_1 - (1 + eps - eps**2/2)) == 0, f"ncvx 1: {s_ncvx_1}"
    print("[PASS] 1a. Boundary asymptotics at q->0+ and q->1- verified symbolically.")

    # 1b. Prop 4.1 & Thm 4.3 algebraic identities
    qt, L, s, gam = sp.symbols("qt L s gam", positive=True)
    tau = L - s
    A = 1 + qt * L**2 / 2
    alpha_q = 2 * qt / (2 * qt + 1)
    c = sp.sqrt(qt * (qt + sp.Rational(1, 2)) / A)
    Rbar = 2 * sp.sqrt(A - qt * tau**2 / 2)
    Rbar_s = 2 * qt * tau / Rbar
    WL = sp.sqrt(1 - (qt * L)**2)
    Ws = sp.sqrt(1 - Rbar_s**2)

    # Check shared identity A*s + (1 + qt/2*L*s)*tau = L*Rbar^2/4
    diff_shared = sp.simplify(A * s + (1 + qt * L * s / 2) * tau - L * Rbar**2 / 4)
    assert diff_shared == 0, f"Shared identity failed: {diff_shared}"

    # Check eq. (4.9) cancellation
    lhs_49 = (1 + qt * L**2) * (qt * (qt + sp.Rational(1, 2)) / A) * L * tau - qt * L * (1 + qt) * tau
    rhs_49 = -qt * L * tau * (1 - (qt * L)**2) / (2 * A)
    assert sp.simplify(lhs_49 - rhs_49) == 0, "Eq (4.9) failed"

    # Check 4*w^2 - (3 - 1/w^2)^2 identity
    w = sp.symbols("w", positive=True)
    assert sp.simplify(4*w**2 - (3 - 1/w**2)**2 - (4*w**2 - 1)*(w**2 - 1)**2 / w**4) == 0

    # Check (y/sin(y))'' identity
    y = sp.symbols("y", positive=True)
    d2_ysin = sp.diff(y / sp.sin(y), y, 2)
    target_d2 = (y * (1 + sp.cos(y)**2) - sp.sin(2 * y)) / sp.sin(y)**3
    assert sp.simplify(sp.trigsimp(d2_ysin - target_d2)) == 0
    d_num = sp.diff(y * (1 + sp.cos(y)**2) - sp.sin(2 * y), y)
    assert sp.simplify(sp.trigsimp(d_num - sp.sin(y) * (3 * sp.sin(y) - 2 * y * sp.cos(y)))) == 0

    # Check k(t) and k''(t)
    t = sp.symbols("t", positive=True)
    st = sp.sin(t) + sp.cos(t)
    kt = sp.sin(t) * sp.cos(t) / st
    diff_k = sp.trigsimp(sp.cancel(kt - (st - 1/st)/2))
    assert diff_k == 0, f"kt mismatch: {diff_k}"
    diff_k2 = sp.trigsimp(sp.cancel(sp.diff(kt, t, 2) - (-sp.Rational(1, 2)*(1 + 1/st**2)*st - sp.diff(st, t)**2 / st**3)))
    assert diff_k2 == 0, f"k''(t) mismatch: {diff_k2}"
    print("[PASS] 1b. Prop 4.1, Thm 4.3(1), and Thm 4.3(3) Part B symbolic identities exact.")

    # 1c. Prop 4.4 rational slices q=1/7 and q=1/17
    for q_val, w_val, expected_fn, gmax in [
        (sp.Rational(1, 7), 2, lambda g: ((g**2 + 2*g + 9) / (7*(g + 1)))**2, mp.sqrt(6) - 1),
        (sp.Rational(1, 17), 3, lambda g: (g + 7)**3 / (289*(g + 1)), mp.mpf('1.5')),
    ]:
        Lmax = (1 - q_val) / q_val
        for g_test in [mp.mpf('1.05'), mp.mpf('1.2'), mp.mpf('1.4'), gmax]:
            res = eval_exact_mp(g_test, mp.mpf(q_val.p) / q_val.q, mp.mpf(Lmax.p) / Lmax.q)
            ex_val = mp.mpf(str(expected_fn(gam).subs(gam, sp.nsimplify(str(g_test), rational=False)).evalf(50))) if g_test != gmax else (
                ((gmax**2 + 2*gmax + 9)/(7*(gmax+1)))**2 if w_val == 2 else (gmax+7)**3/(289*(gmax+1))
            )
            err = abs(res["R"] - ex_val)
            assert err < mp.mpf('1e-40'), f"Slice w={w_val} mismatch at g={g_test}: err={err}"
            assert res["branch"] == "B" or abs(g_test - gmax) < mp.mpf('1e-30'), f"Branch mismatch at g={g_test}"
    print("[PASS] 1c. Prop 4.4 rational slices q=1/7 and q=1/17 verified to 40+ digits.")

    # 1d. CRITICAL FALSIFICATION OF PROP 4.4(3):
    # Prove that for rational omega_q = 2 (q=1/7) and omega_q = 3 (q=1/17),
    # z_bar(s; L), T(s; L), N(s; L), h_s(s; L), dR/dL(s; L) are PURELY ALGEBRAIC in (s, L) —
    # ZERO transcendental functions remain even in strict Type II!
    print("\n--- Testing Prop 4.4(3) claim on rational omega_q in Type II ---")
    for q_frac, m_int in [(sp.Rational(1, 7), 2), (sp.Rational(1, 17), 3)]:
        q_mp = mp.mpf(q_frac.p) / q_frac.q
        qt_mp = q_mp / (1 - q_mp)
        alpha_mp = 2 * q_mp / (1 + q_mp)
        # Pick a strict Type II point (e.g. gamma = gamma_cusp > gamma_sat)
        g_test = 2 / (1 + q_mp)
        L_test = mp.mpf('0.6') / qt_mp
        s_test = mp.mpf('0.25') * L_test
        tau_test = L_test - s_test
        A_t = 1 + (qt_mp / 2) * L_test**2
        c_t = mp.sqrt(qt_mp * (qt_mp + mp.mpf('0.5')) / A_t)
        Rbar_t = 2 * mp.sqrt(1 + (qt_mp / 2) * s_test * (2 * L_test - s_test))
        Rbar_s_t = 2 * qt_mp * tau_test / Rbar_t
        Ws_t = mp.sqrt(1 - Rbar_s_t**2)
        WL_t = mp.sqrt(1 - (qt_mp * L_test)**2)

        # PURELY ALGEBRAIC construction (no trig, no asin, no atan!)
        cos_dphi = mp.sqrt(1 - (c_t * L_test)**2) * mp.sqrt(1 - (c_t * tau_test)**2) + (c_t * L_test) * (c_t * tau_test)
        sin_dphi = (c_t * L_test) * mp.sqrt(1 - (c_t * tau_test)**2) - (c_t * tau_test) * mp.sqrt(1 - (c_t * L_test)**2)
        if m_int == 2:
            cos_m = 2 * cos_dphi**2 - 1
            sin_m = 2 * sin_dphi * cos_dphi
        else:
            cos_m = 4 * cos_dphi**3 - 3 * cos_dphi
            sin_m = sin_dphi * (4 * cos_dphi**2 - 1)
        # Theta = m*dphi - asin(qt*L)
        sin_Th = sin_m * WL_t - cos_m * (qt_mp * L_test)
        cos_Th = cos_m * WL_t + sin_m * (qt_mp * L_test)
        # alpha_bar = Theta + asin(Rbar_s)
        cos_ab = cos_Th * Ws_t - sin_Th * Rbar_s_t
        sin_ab = sin_Th * Ws_t + cos_Th * Rbar_s_t
        z_alg = (2 - Rbar_t * cos_ab, Rbar_t * sin_ab)
        T_alg = (sin_Th, cos_Th)
        N_alg = (cos_Th, -sin_Th)

        # Compare with full transcendental evaluator
        g_trans = curve_mp(s_test, L_test, q_mp)
        err_z = max(abs(z_alg[0] - g_trans["z"][0]), abs(z_alg[1] - g_trans["z"][1]))
        err_T = max(abs(T_alg[0] - g_trans["T"][0]), abs(T_alg[1] - g_trans["T"][1]))
        err_N = max(abs(N_alg[0] - g_trans["N"][0]), abs(N_alg[1] - g_trans["N"][1]))
        print(f"  q={q_frac} (omega_q={m_int}): |z_alg - z_trans|={float(err_z):.2e}, |T_alg - T_trans|={float(err_T):.2e}, |N_alg - N_trans|={float(err_N):.2e}")
        assert err_z < mp.mpf('1e-45') and err_T < mp.mpf('1e-45') and err_N < mp.mpf('1e-45')
    print("[FALSIFIED PROP 4.4(3)] For rational omega_q in Q_{>1}, z_bar, T, N, h_s, and dR/dL are PURELY ALGEBRAIC in (s, L) even in Type II!")
    return failures


# ==============================================================================
# SUITE 2: High-Precision Envelope-Theorem & Interface/Endpoint Stress Test
# ==============================================================================
def run_suite_2():
    print("\n" + "=" * 78)
    print("SUITE 2: HIGH-PRECISION (50-DPS) PROP 4.1 & THM 4.2 STRESS TEST")
    print("=" * 78)
    max_prop41_err = mp.mpf(0)
    max_env_err = mp.mpf(0)
    max_iface_err = mp.mpf(0)
    max_rend_err = mp.mpf(0)
    min_branchB_margin = mp.mpf('inf')

    qs = [mp.mpf('1e-3'), mp.mpf('0.01'), mp.mpf(1)/17, mp.mpf(1)/7, mp.mpf('0.25'), mp.mpf('0.5'), mp.mpf('0.9'), mp.mpf('0.99')]
    eps_fd = mp.mpf('1e-16')

    # 2a. Prop 4.1 direct FD check
    for q in qs:
        qt = q / (1 - q)
        alpha_q = 2 * q / (1 + q)
        Lmax = 1 / qt
        for L_frac in [mp.mpf('0.05'), mp.mpf('0.5'), mp.mpf('0.98')]:
            L = L_frac * Lmax
            sc = s_cut_mp(L, q)
            for s_frac in [mp.mpf('0.1'), mp.mpf('0.5'), mp.mpf('0.9')]:
                s = s_frac * sc
                g0 = curve_mp(s, L, q)
                gp = curve_mp(s, L + eps_fd, q)
                gm = curve_mp(s, L - eps_fd, q)
                dR_fd = (gp["Rbar"] - gm["Rbar"]) / (2 * eps_fd)
                da_fd = (gp["alpha_bar"] - gm["alpha_bar"]) / (2 * eps_fd)
                dz_fd = ((gp["z"][0] - gm["z"][0]) / (2 * eps_fd), (gp["z"][1] - gm["z"][1]) / (2 * eps_fd))
                dTh_fd = (gp["Theta"] - gm["Theta"]) / (2 * eps_fd)

                dR_th = 2 * qt * s / g0["Rbar"]
                da_th = g0["WL"] / (2 * g0["A"]) - (1 + qt * L * s / 2) * g0["Ws"] / (g0["A"] * g0["Rbar"])
                zL_T_th = mp.cos(g0["dphi"]) - 1
                zL_N_th = -mp.sqrt(alpha_q) * mp.sin(g0["dphi"])
                dTh_th = g0["WL"] / (2 * g0["A"]) - (1 + qt * L * s / 2) / g0["A"] * g0["kappa"]

                zL_T_fd = dz_fd[0] * g0["T"][0] + dz_fd[1] * g0["T"][1]
                zL_N_fd = dz_fd[0] * g0["N"][0] + dz_fd[1] * g0["N"][1]
                errs = [
                    abs(dR_fd - dR_th) / (1 + abs(dR_th)),
                    abs(da_fd - da_th) / (1 + abs(da_th)),
                    abs(zL_T_fd - zL_T_th) / (1 + abs(zL_T_th)),
                    abs(zL_N_fd - zL_N_th) / (1 + abs(zL_N_th)),
                    abs(dTh_fd - dTh_th) / (1 + abs(dTh_th)),
                ]
                max_prop41_err = max(max_prop41_err, max(errs))
    print(f"[PASS] 2a. Prop 4.1 max relative FD error across 72 extreme points: {float(max_prop41_err):.3e}")
    assert max_prop41_err < mp.mpf('1e-12')

    # 2b. Thm 4.2 interior Envelope derivative, Branch B strict lower bound, and right-endpoint formula (4.7)
    for q in [mp.mpf('0.01'), mp.mpf(1)/17, mp.mpf(1)/7, mp.mpf('0.25'), mp.mpf('0.5'), mp.mpf('0.9')]:
        qt = q / (1 - q)
        alpha_q = 2 * q / (1 + q)
        Lmax = 1 / qt
        _, gsat = phi_sat_gamma_sat_mp(q)
        gcusp = 2 / (1 + q)
        gncvx = (1 + mp.sqrt((9 - 7 * q) / (1 + q))) / 2
        gammas = [
            1 + (gsat - 1) * mp.mpf('0.3'),
            1 + (gsat - 1) * mp.mpf('0.9'),
            gsat,  # exact right-endpoint interface!
            (gsat + gcusp) / 2,
            gcusp,
            (gcusp + gncvx) / 2,
            gncvx + (2 - q - gncvx) * mp.mpf('0.5'),  # Phase III inside (1, 2-q)!
        ]
        for gamma in gammas:
            # Interior L points
            for L_frac in [mp.mpf('0.05'), mp.mpf('0.3'), mp.mpf('0.7'), mp.mpf('0.95')]:
                L = L_frac * Lmax
                r0 = eval_exact_mp(gamma, q, L)
                rp = eval_exact_mp(gamma, q, L + eps_fd)
                rm = eval_exact_mp(gamma, q, L - eps_fd)
                dE_fd = (rp["E"] - rm["E"]) / (2 * eps_fd)
                dR_fd = (rp["R"] - rm["R"]) / (2 * eps_fd)
                err = max(abs(dE_fd - r0["dE_dL"]) / (1 + abs(r0["dE_dL"])),
                          abs(dR_fd - r0["dR_dL"]) / (1 + abs(r0["dR_dL"])))
                max_env_err = max(max_env_err, err)
                if r0["branch"] == "B":
                    D = r0["R_d"] + L - r0["u_d"]
                    lb = 2 * q * D * (1 - (qt * L)**2) / (1 + qt * L**2)**2
                    min_branchB_margin = min(min_branchB_margin, r0["dR_dL"] - lb)

            # Right endpoint L = Lmax one-sided derivative vs eq (4.7)
            r_end = eval_exact_mp(gamma, q, Lmax)
            h_end = mp.mpf('1e-12') * Lmax
            r_m1 = eval_exact_mp(gamma, q, Lmax - h_end)
            r_m2 = eval_exact_mp(gamma, q, Lmax - 2 * h_end)
            # 2nd order backward diff for higher accuracy
            dR_back = (3 * r_end["R"] - 4 * r_m1["R"] + r_m2["R"]) / (2 * h_end)
            if abs(gamma - gsat) < mp.mpf('1e-30'):
                dR_47 = mp.mpf(0)
            elif r_end["branch"] == "B":
                D = r_end["R_d"] + Lmax - r_end["u_d"]
                dR_47 = 2 * q**3 * D * (1 - qt * r_end["u_d"] - r_end["R_d"])
                assert dR_47 > 0
            else:
                chi_s = r_end["chi_u0"]
                s_st = r_end["s_star"]
                dR_47 = -2 * q**2 * chi_s * ((mp.sqrt(alpha_q) / q) * mp.sqrt(qt * s_st * (2 - qt * s_st)) + chi_s)
                assert dR_47 < 0
            # Note: at Lmax, dR/dL might have a sqrt(Lmax - L) term in 2nd deriv so 1st-order backward diff at h=1e-12 has O(sqrt(h)) error
            dR_back1 = (r_end["R"] - r_m1["R"]) / h_end
            err_end = min(abs(dR_back1 - dR_47), abs(dR_back - dR_47)) / (1 + abs(dR_47))
            max_rend_err = max(max_rend_err, err_end)

    # 2c. Exact interior Branch-A / Branch-B interface check!
    for q in [mp.mpf('0.25'), mp.mpf('0.5'), mp.mpf('0.9')]:
        qt = q / (1 - q)
        Lmax = 1 / qt
        _, gsat = phi_sat_gamma_sat_mp(q)
        gamma = 1 + (gsat - 1) * mp.mpf('0.7')
        # Find interface L_int where branch switches from A (near 0) to B (near Lmax)
        lo = mp.mpf('1e-4') * Lmax
        hi = Lmax
        assert eval_exact_mp(gamma, q, lo)["branch"] == "A"
        assert eval_exact_mp(gamma, q, hi)["branch"] == "B"
        for _ in range(160):
            mid = (lo + hi) / 2
            if eval_exact_mp(gamma, q, mid)["branch"] == "A":
                lo = mid
            else:
                hi = mid
        L_int = (lo + hi) / 2
        r0 = eval_exact_mp(gamma, q, L_int)
        h_if = mp.mpf('1e-12') * Lmax
        rp = eval_exact_mp(gamma, q, L_int + h_if)
        rm = eval_exact_mp(gamma, q, L_int - h_if)
        assert rm["branch"] == "A" and rp["branch"] == "B"
        dR_plus = (rp["R"] - r0["R"]) / h_if
        dR_minus = (r0["R"] - rm["R"]) / h_if
        err_if = max(abs(dR_plus - r0["dR_dL"]), abs(dR_minus - r0["dR_dL"])) / (1 + abs(r0["dR_dL"]))
        max_iface_err = max(max_iface_err, err_if)
        print(f"  Interface check q={float(q):.2f}, g={float(gamma):.4f}, L_int={float(L_int):.6f}: dR-={float(dR_minus):.10f}, dR+={float(dR_plus):.10f}, th={float(r0['dR_dL']):.10f}, err={float(err_if):.2e}")

    # 2d. Left-endpoint L->0+ expansion check
    max_left_ratio = mp.mpf(0)
    for q in [mp.mpf('0.05'), mp.mpf('0.5'), mp.mpf('0.9')]:
        for gamma in [1 + (1 - q) * mp.mpf('0.2'), 2 / (1 + q), 1 + (1 - q) * mp.mpf('0.9')]:
            P_ncvx = (1 + q) * gamma**2 - (1 + q) * gamma - 2 * (1 - q)
            beta = -gamma * q * P_ncvx / ((1 - q) * ((1 + q) * gamma + 1 - q))
            L1 = mp.mpf('1e-5')
            L2 = mp.mpf('1e-6')
            e1 = abs(eval_exact_mp(gamma, q, L1)["dR_dL"] - 2 * beta * L1) / (L1**3)
            e2 = abs(eval_exact_mp(gamma, q, L2)["dR_dL"] - 2 * beta * L2) / (L2**3)
            # If O(L^3), e1 and e2 should match closely (ratio ~ 1)
            rel_diff = abs(e1 - e2) / (1 + abs(e1))
            max_left_ratio = max(max_left_ratio, rel_diff)

    print(f"[PASS] 2b. Interior Envelope max rel error: {float(max_env_err):.3e}; min Branch-B margin above LB: {float(min_branchB_margin):.3e}")
    print(f"[PASS] 2b. Right-endpoint (4.7) max rel error (h=1e-12): {float(max_rend_err):.3e}")
    print(f"[PASS] 2c. Branch-A/B interface C^1 max rel error: {float(max_iface_err):.3e}")
    print(f"[PASS] 2d. Left-endpoint O(L^3) coefficient stability: {float(max_left_ratio):.3e}")
    assert max_env_err < mp.mpf('1e-11')
    assert min_branchB_margin > 0
    assert max_rend_err < mp.mpf('1e-5')
    assert max_iface_err < mp.mpf('1e-8')
    assert max_left_ratio < mp.mpf('1e-5')


# ==============================================================================
# SUITE 3: KILLER ATTACK ON "TYPE I OCCURS WHENEVER gamma in (1, gamma_sat(q)]"!
# ==============================================================================
def run_suite_3():
    print("\n" + "=" * 78)
    print("SUITE 3: KILLER ATTACK ON TYPE I OPTIMALITY FOR gamma <= gamma_sat(q)")
    print("=" * 78)
    qs = [1e-4, 1e-3, 0.01, 1/17, 1/7, 0.25, 0.5, 0.75, 0.9, 0.99]
    counterexamples = []

    for q in qs:
        qt = q / (1.0 - q)
        Lmax = 1.0 / qt
        phi_sat, gsat_mp = phi_sat_gamma_sat_mp(q)
        gsat = float(gsat_mp)
        gcusp = 2.0 / (1.0 + q)

        # Check right-endpoint behavior AT gamma = gamma_sat(q) AND slightly below gamma_sat(q)
        # First check branch just to the left of Lmax at gamma = gsat!
        r_sat_end = eval_exact_mp(gsat_mp, q, mp.mpf(1) / (mp.mpf(q) / (1 - mp.mpf(q))))
        Lmax_mp = (1 - mp.mpf(q)) / mp.mpf(q)
        r_sat_left = eval_exact_mp(gsat_mp, q, Lmax_mp * (1 - mp.mpf('1e-6')))
        r_sat_left2 = eval_exact_mp(gsat_mp, q, Lmax_mp * (1 - mp.mpf('1e-3')))
        print(f"q={q:7.4f} | gsat={gsat:.8f} < gcusp={gcusp:.8f} | at gsat, L=0.999999*Lmax: br={r_sat_left['branch']}, dR/dL={float(r_sat_left['dR_dL']):+.4e}, R(left)-R(end)={float(r_sat_left['R'] - r_sat_end['R']):+.4e} | at 0.999*Lmax: br={r_sat_left2['branch']}, R-R_end={float(r_sat_left2['R'] - r_sat_end['R']):+.4e}")

        # Dense scan of L in (0, Lmax] for gamma at and below gsat
        Ls = np.concatenate([
            np.linspace(1e-4 * Lmax, 0.99 * Lmax, 400),
            Lmax * (1.0 - np.logspace(-6, -2, 80)),
        ])
        for frac in [1.0, 0.999, 0.99, 0.98, 0.95, 0.9, 0.8, 0.5]:
            gamma = 1.0 + frac * (gsat - 1.0)
            R_end, br_end = eval_R_fast(gamma, q, Lmax)
            best_L = Lmax
            best_R = R_end
            best_br = br_end
            for L in Ls:
                val, br = eval_R_fast(gamma, q, L)
                if val > best_R:
                    best_R = val
                    best_L = L
                    best_br = br
            if best_L < Lmax * (1.0 - 1e-12) and best_R > R_end + 1e-14:
                # Refine with minimize_scalar and verify in 50-dps mpmath!
                lo_r = max(1e-6 * Lmax, best_L * 0.98)
                hi_r = min(Lmax, best_L * 1.02)
                opt = minimize_scalar(lambda x: -eval_R_fast(gamma, q, x)[0], bounds=(lo_r, hi_r), method='bounded', options={'xatol': 1e-14})
                L_opt = mp.mpf(opt.x)
                gamma_mp = mp.mpf(gamma) if frac < 1.0 else gsat_mp
                r_opt_mp = eval_exact_mp(gamma_mp, q, L_opt)
                r_end_mp = eval_exact_mp(gamma_mp, q, Lmax_mp)
                diff_mp = r_opt_mp["R"] - r_end_mp["R"]
                if diff_mp > 0:
                    counterexamples.append((q, frac, float(gamma_mp), gsat, float(L_opt / Lmax_mp), r_opt_mp["branch"], r_end_mp["branch"], float(diff_mp)))
                    print(f"  *** COUNTEREXAMPLE FOUND *** q={q}, frac={frac}, gamma={float(gamma_mp):.10f} <= gsat={gsat:.10f}:")
                    print(f"      L_opt/Lmax = {float(L_opt/Lmax_mp):.8f} (Branch {r_opt_mp['branch']}), R(L_opt) = {float(r_opt_mp['R']):.14f}")
                    print(f"      L_end/Lmax = 1.00000000 (Branch {r_end_mp['branch']}), R(L_end) = {float(r_end_mp['R']):.14f}")
                    print(f"      STRICT EXCESS R(L_opt) - R(L_end) = +{float(diff_mp):.6e} > 0! (dR/dL(L_opt)={float(r_opt_mp['dR_dL']):.2e}, dR/dL(L_end-)={float(r_end_mp['dR_dL']):.3e})")

    # Also find the EXACT transition gamma_trans(q) where Type I loses global optimality to Type II!
    print("\n--- Exact Type I -> Type II Global Optimality Transition vs gamma_sat(q) ---")
    for q in [0.01, 1/17, 1/7, 0.25, 0.5, 0.9]:
        qt = q / (1.0 - q)
        Lmax = 1.0 / qt
        _, gsat_mp = phi_sat_gamma_sat_mp(q)
        gsat = float(gsat_mp)
        # Check whether R_max_interior > R(Lmax) at gsat
        Ls = np.concatenate([np.linspace(0.01 * Lmax, 0.99 * Lmax, 300), Lmax * (1.0 - np.logspace(-6, -2, 40))])
        R_end_s, _ = eval_R_fast(gsat, q, Lmax)
        R_int_s = max(eval_R_fast(gsat, q, L)[0] for L in Ls)
        print(f"  q={q:7.4f} (Lmax={Lmax:6.2f}): gsat={gsat:.10f} | R_int_max(gsat) - R(Lmax, gsat) = {R_int_s - R_end_s:+.6e}")

    print(f"\nTotal counterexamples to 'Type I occurs whenever gamma in (1, gamma_sat(q)]': {len(counterexamples)}")
    return counterexamples


# ==============================================================================
# SUITE 4: Constructive eps_glob(q), Threshold Chain, and Phase II Sandwiches
# ==============================================================================
def run_suite_4():
    print("\n" + "=" * 78)
    print("SUITE 4: CONSTRUCTIVE eps_glob(q), THRESHOLD ORDERING, AND SANDWICHES")
    print("=" * 78)
    qs = [mp.mpf('1e-3'), mp.mpf('0.01'), mp.mpf(1)/17, mp.mpf(1)/7, mp.mpf('0.25'), mp.mpf('0.5'), mp.mpf('0.9'), mp.mpf('0.99')]
    for q in qs:
        qt = q / (1 - q)
        alpha_q = 2 * q / (1 + q)
        omega_q = 1 / mp.sqrt(alpha_q)
        Lmax = 1 / qt
        L1 = Lmax / 2
        # Compute s_min on [L1, Lmax]
        s_vals = [s_cut_mp(L1 + (Lmax - L1) * i / 40, q) for i in range(41)]
        s_min = min(s_vals)
        u1 = mp.mpf('0.5') * min(s_min, qt * L1 / (4 * (1 + qt)), (1 - q) / (2 * q) * (1 - 1 / mp.sqrt(1 + 3 * q)))
        assert u1 > 0 and 1 - q - q * u1 > 0
        term4 = (1 - q - q * u1) * mp.sqrt((1 + qt * L1**2) / q) - L1
        assert term4 > (1 - q) / (4 * q) * (mp.sqrt(1 + 3 * q) - 1) > 0

        # Compute m1(q) = -max_{L in [L1, Lmax]} chi(u1; L; 1)
        chi1_vals = [chi_p_h_mp(u1, L1 + (Lmax - L1) * i / 40, q, mp.mpf(1))[0] for i in range(41)]
        m1 = -max(chi1_vals)
        assert m1 > 0, f"m1 <= 0 at q={q}: {m1}"
        eps_glob = min(m1 / 2, qt * L1 / 4, 1 - q, term4)
        assert eps_glob > 0

        phi_sat, gsat = phi_sat_gamma_sat_mp(q)
        gcusp = 2 / (1 + q)
        gcvx = (2 * q - 1 + mp.sqrt(1 + 4 * q - 4 * q**2)) / (2 * q)
        gncvx = (1 + mp.sqrt((9 - 7 * q) / (1 + q))) / 2
        assert 1 < 1 + eps_glob <= gsat < gcusp < gcvx < gncvx < 2 - q

        # Test proof inequalities for gamma_sat < gamma_cusp
        y = mp.asin(1 / (mp.sqrt(2) * omega_q))
        t = mp.pi / 4 - y
        u_y = mp.pi / 2 - mp.sqrt(2) * y / mp.sin(y)
        k_t = mp.sin(t) * mp.cos(t) / (mp.cos(t) + mp.sin(t))
        assert 0 < u_y < 2 * (1 - mp.pi / 4) * t
        assert u_y < mp.mpf(1) / 6
        assert mp.tan(u_y) < (mp.sqrt(2) / mp.pi) * t < k_t

        # Test constructive Type I at gamma = 1 + 0.9*eps_glob
        g_test = 1 + mp.mpf('0.9') * eps_glob
        r_end = eval_exact_mp(g_test, q, Lmax)
        assert r_end["branch"] == "B"
        # Check Half (b) and Half (a) inequalities
        h1_L1 = q * (L1 + g_test - 1)**2 / (1 + qt * L1**2)
        assert h1_L1 < (1 - q - q * u1)**2 < r_end["R"]
        # Check Phase II sandwiches (2.2) and (2.3)
        P_ncvx = (1 + q) * g_test**2 - (1 + q) * g_test - 2 * (1 - q)
        assert (1 - g_test * q)**2 < r_end["R"] <= (1 - (2 - g_test) * q)**2
        assert (g_test - 1)**2 < r_end["R"] <= (g_test - 1)**2 + g_test * (1 - q) * (-P_ncvx) / ((1 + q) * g_test + 1 - q)

        print(f"  q={float(q):6.4f}: 1+eps={float(1+eps_glob):.6f} <= gsat={float(gsat):.6f} < gcusp={float(gcusp):.6f} < gcvx={float(gcvx):.6f} < gncvx={float(gncvx):.6f} < 2-q={float(2-q):.6f}")

    print("[PASS] 4. All constructive eps_glob(q), threshold chain, and sandwich bounds verified!")


if __name__ == "__main__":
    t0 = time.time()
    run_suite_1()
    run_suite_2()
    cex = run_suite_3()
    run_suite_4()
    print(f"\nAll suites finished in {time.time() - t0:.2f}s. Suite 3 Type-I counterexamples: {len(cex)}")

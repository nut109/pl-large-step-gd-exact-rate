#!/usr/bin/env python3
"""
Comprehensive Adversarial Verification & Fuzz Suite for Lemma L7:
  Exact Characterization of the Convex q-PL Subclass F_q^{PL,cvx}(R^d).

Executes strictly on remote CPU (<= 12 workers, CUDA_VISIBLE_DEVICES="").
Tests ALL 4 parts of Lemma L7:
  Suite 1: SymPy exact symbolic verification of all geometric, Frenet, potential,
           PL-margin, chord-normal, minimax, and O(L^6) expansion identities.
  Suite 2: 50-dps mpmath corner/boundary audit of Part 1 (exact curve, chi_cvx root
           uniqueness, Branch A vs Branch B, 0 < u_0 <= s* < L, exact L = 1/qt,
           and minimax representation E_exact^{cvx} = max_u min_s G_tilde).
  Suite 3: Part 2 verification — 50-dps Eikonal C^1 seam gradient across negative
           x-axis & ray seam (incl. L = 1/qt), 1D IBP inequality & Omega^{cvx}
           containment on adversarial d = 1, 2, 3, 5 curves, and S^{cvx}(s*)
           four-arc boundary + interior distance maximization.
  Suite 4: Part 3 continuous zero-artifact audit of the unified d = 2 convex
           extremizer f_{q, L, u_0}^{cvx} across Branch A, Branch B, exact L = 1/qt,
           and extreme q: all 6 strata, global co-coercivity (convexity + 1-smoothness),
           inf f = 0, global q-PL (grid + Nelder-Mead), and exact attainment.
  Suite 5: Part 4 non-asymptotic two-sided sandwich, O(L^4) remainder constant,
           global strict separation on (1, gamma_crit^{CVX}(q)), and exact collapse
           to (gamma - 1)^2 on [gamma_crit^{CVX}(q), 2 - q).
  Suite 6: Adversarial d = 2, 3, 4 convex Moreau envelope tests verifying no convex
           q-PL function violates the all-d upper bound Phi^{CVX}(gamma, q).
  Suite 7: Continuity of R^{CVX}(gamma, q, L) across the Branch A/B transition,
           at L = 1/qt, and as L -> 0+.
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import brentq, minimize, minimize_scalar
import sympy as sp
import mpmath as mp

MAX_WORKERS = min(10, os.cpu_count() or 4)


# =============================================================================
# CORE EXACT CONVEX EVALUATORS (FLOAT64 & ARBITRARY-PRECISION MPMATH)
# =============================================================================

def gamma_crit_cvx(q):
    return (2.0 * q - 1.0 + math.sqrt(1.0 + 4.0 * q - 4.0 * q * q)) / (2.0 * q)


def cvx_curve_s(s, L, qt):
    """Exact (x_bar, y_bar, alpha, T, N, kappa) at s in [0, L]."""
    uL = min(1.0, qt * L)
    u = max(0.0, min(1.0, qt * (L - s)))
    aL = math.asin(uL)
    a = math.asin(u)
    sL, cL = uL, math.sqrt(max(0.0, 1.0 - uL * uL))
    sa, ca = u, math.sqrt(max(0.0, 1.0 - u * u))
    xb = -qt * L * s + 0.5 * qt * s * s
    yb = ((aL + sL * cL) - (a + sa * ca)) / (2.0 * qt)
    T = (-sa, ca)
    N = (ca, sa)
    kappa = (qt / ca) if ca > 0.0 else float("inf")
    return xb, yb, a, T, N, kappa


def eval_E_exact_cvx(gamma, q, L):
    """Evaluate exact two-branch E_exact^{cvx}(gamma, q, L) from Part 1."""
    qt = q / (1.0 - q)
    f0 = 0.5 + 0.5 * qt * L * L
    if L <= 0.0:
        return {
            "E": 0.5 * (gamma - 1.0) ** 2,
            "R": (gamma - 1.0) ** 2,
            "branch": "L0",
            "u_0": 0.0,
            "s_star": 0.0,
            "u_d": None,
            "R_d": None,
            "chi_L": gamma - 1.0,
        }

    def chi_fn(s):
        xb, yb, _, _, N, _ = cvx_curve_s(s, L, qt)
        return (xb + gamma - 1.0) * N[0] + yb * N[1]

    def p_fn(s):
        xb, yb, _, T, _, _ = cvx_curve_s(s, L, qt)
        return (xb + gamma - 1.0) * T[0] + yb * T[1]

    def h_fn(s):
        xb, yb, _, _, _, _ = cvx_curve_s(s, L, qt)
        return 0.5 * qt * (L - s) ** 2 + 0.5 * ((xb + gamma - 1.0) ** 2 + yb * yb)

    def hp_fn(s):
        return -qt * (L - s) + p_fn(s)

    chi_L = gamma - 1.0 - 0.5 * qt * L * L
    u_d = None
    R_d = None
    if chi_L < 0.0:
        # Find positive point near 0 where chi > 0 (needed when L = 1/qt where chi(0) = 0)
        lo = min(1e-12 * L, 0.5 * L)
        while lo > 0.0 and chi_fn(lo) <= 0.0:
            lo *= 0.1
        if chi_fn(lo) <= 0.0:
            # Extremely tiny gamma - 1; find first positive point
            lo = 1e-15 * L
        u_d = brentq(chi_fn, lo, L, xtol=1e-15, rtol=1e-15)
        R_d = p_fn(u_d)
        if R_d <= qt * (L - u_d):
            u_0 = u_d
            s_star = (qt * L + u_d - R_d) / (1.0 + qt)
            E = 0.5 * q * (R_d + L - u_d) ** 2
            return {
                "E": E,
                "R": E / f0,
                "branch": "Branch_B_ArcPlusRay",
                "u_0": u_0,
                "s_star": s_star,
                "u_d": u_d,
                "R_d": R_d,
                "chi_L": chi_L,
            }
        u_max = u_d
    else:
        u_max = L

    # Branch A: unique root of h_cvx'(s) = 0 on (0, u_max)
    s_star = brentq(hp_fn, 0.0, u_max, xtol=1e-15, rtol=1e-15)
    u_0 = s_star
    E = h_fn(s_star)
    return {
        "E": E,
        "R": E / f0,
        "branch": "Branch_A_PureArc",
        "u_0": u_0,
        "s_star": s_star,
        "u_d": u_d,
        "R_d": R_d,
        "chi_L": chi_L,
    }


def eval_Phi_cvx(gamma, q):
    qt = q / (1.0 - q)
    Lmax = 1.0 / qt
    Ls = np.unique(np.concatenate([
        np.linspace(0.0, Lmax, 120),
        Lmax * np.logspace(-6, 0, 50),
    ]))
    vals = [eval_E_exact_cvx(gamma, q, float(Lv))["R"] for Lv in Ls]
    idx = int(np.argmax(vals))
    lo = float(Ls[max(0, idx - 1)])
    hi = float(Ls[min(len(Ls) - 1, idx + 1)])
    res = minimize_scalar(
        lambda Lv: -eval_E_exact_cvx(gamma, q, Lv)["R"],
        bounds=(lo, hi),
        method="bounded",
        options={"xatol": 1e-14},
    )
    best_L, best_R = float(res.x), -float(res.fun)
    for Le in (0.0, Lmax):
        Re = eval_E_exact_cvx(gamma, q, Le)["R"]
        if Re > best_R:
            best_L, best_R = Le, Re
    out = eval_E_exact_cvx(gamma, q, best_L)
    out["L_star"] = best_L
    out["L_frac"] = best_L * qt
    return out


# =============================================================================
# SUITE 1: SYMPY EXACT SYMBOLIC IDENTITIES
# =============================================================================

def run_suite1_sympy():
    print("\n" + "=" * 88, flush=True)
    print("[SUITE 1] SYMPY EXACT SYMBOLIC IDENTITIES (PARTS 1–4)", flush=True)
    print("=" * 88, flush=True)

    q, g, L, s, u, t, sig = sp.symbols("q g L s u t sig", positive=True)
    qt = q / (1 - q)
    s_star = sp.Symbol("s_star", positive=True)
    a, aL, a0, ac = sp.symbols("a aL a0 ac", real=True)

    # 1.1 Curve identities & Frenet frame
    # alpha(s) = asin(qt*(L - s)), cos(alpha) = sqrt(1 - qt^2*(L - s)^2)
    sin_a = qt * (L - s)
    cos_a = sp.sqrt(1 - sin_a**2)
    x_bar = -qt * L * s + sp.Rational(1, 2) * qt * s**2
    x_bar_alt = (sin_a**2 - (qt * L)**2) / (2 * qt)
    assert sp.simplify(x_bar - x_bar_alt) == 0, "x_bar identity failed"

    # Derivative of y_bar = (1/(2*qt))*[(aL + sin aL cos aL) - (a + sin a cos a)]
    J_a = a + sp.sin(a) * sp.cos(a)
    dJ_da = sp.trigsimp(sp.diff(J_a, a))
    assert sp.trigsimp(dJ_da - 2 * sp.cos(a)**2) == 0, "J'(a) identity failed"
    # da/ds = -qt / cos(a) => dy_bar/ds = -(1/(2*qt))*2*cos(a)^2*(-qt/cos(a)) = cos(a)
    dy_ds = sp.simplify(-(1 / (2 * qt)) * (2 * cos_a**2) * (-qt / cos_a))
    assert sp.simplify(dy_ds - cos_a) == 0, "dy_bar/ds identity failed"

    Tx, Ty = -sin_a, cos_a
    Nx, Ny = cos_a, sin_a
    assert sp.simplify(Tx**2 + Ty**2 - 1) == 0
    assert sp.simplify(Nx * Ty - Ny * Tx - 1) == 0  # det[N, T] = +1
    kappa = qt / cos_a
    assert sp.simplify(sp.diff(Tx, s) - kappa * Nx) == 0
    assert sp.simplify(sp.diff(Ty, s) - kappa * Ny) == 0
    assert sp.simplify(sp.diff(Nx, s) + kappa * Tx) == 0
    assert sp.simplify(sp.diff(Ny, s) + kappa * Ty) == 0

    # 1.2 Exact involute x-coordinate identity: p_1(u) = x_bar(s*) - (qt/2)*(s* - u)^2
    x_u = -qt * L * u + sp.Rational(1, 2) * qt * u**2
    x_sstar = -qt * L * s_star + sp.Rational(1, 2) * qt * s_star**2
    p1_u = x_u + (s_star - u) * (-qt * (L - u))
    assert sp.simplify(p1_u - (x_sstar - sp.Rational(1, 2) * qt * (s_star - u)**2)) == 0

    # 1.3 Concave linearization exact difference of squares
    v, v0 = sp.symbols("v v0", real=True)
    assert sp.expand((1 - v * v0)**2 - (1 - v**2) * (1 - v0**2) - (v - v0)**2) == 0

    # 1.4 Branch B energy identity: (qt/2)*(L - s*)^2 + (1/2)*(R_d + s* - u_d)^2 === (q/2)*(R_d + L - u_d)^2
    Rd, ud = sp.symbols("Rd ud", positive=True)
    s_b = (qt * L + ud - Rd) / (1 + qt)
    E_b = sp.Rational(1, 2) * qt * (L - s_b)**2 + sp.Rational(1, 2) * (Rd + s_b - ud)**2
    assert sp.simplify(E_b - sp.Rational(1, 2) * q * (Rd + L - ud)**2) == 0

    # 1.5 Part 3 convex potential & PL margin exact t-cancellation
    # v = z0 + t*T0 + sig*N0 with z0_1 = -(qt/2)*L^2 + (qt/2)*(L - u0)^2, T0_1 = -qt*(L - u0) = -sin(a0), N0_1 = cos(a0)
    u0 = sp.Symbol("u0", positive=True)
    sa0 = qt * (L - u0)
    ca0 = sp.sqrt(1 - sa0**2)
    z0_1 = -sp.Rational(1, 2) * qt * L**2 + sp.Rational(1, 2) * qt * (L - u0)**2
    v1_t_sig = z0_1 + t * (-sa0) + sig * ca0
    psi_plus = sp.Rational(1, 2) * qt * L**2 + v1_t_sig + sp.Rational(1, 2) * qt * t**2
    psi_expected = sp.Rational(1, 2) * qt * (L - u0 - t)**2 + sig * ca0
    assert sp.simplify(psi_plus - psi_expected) == 0

    # Smooth gradient g0(v) = e1 + qt*t*T0 = -qt*(L - u0 - t)*T0 + ca0*N0
    g0_norm2 = (qt * (L - u0 - t))**2 + ca0**2
    M_plus = sp.simplify(g0_norm2 - 2 * qt * psi_plus)
    M_v0 = sp.simplify(1 - 2 * qt * (sp.Rational(1, 2) * qt * (L - u0)**2 + sig * ca0))
    assert sp.simplify(M_plus - (ca0**2 - 2 * qt * sig * ca0)) == 0
    assert sp.simplify(M_plus - M_v0) == 0

    # 1.6 Chord normal identity: sin(ac - a)*e_c - cos(ac - a)*n_c === -N(a)
    ec_x, ec_y = -sp.sin(ac), sp.cos(ac)
    nc_x, nc_y = sp.cos(ac), sp.sin(ac)
    g1_num_x = sp.trigsimp(sp.sin(ac - a) * ec_x - sp.cos(ac - a) * nc_x)
    g1_num_y = sp.trigsimp(sp.sin(ac - a) * ec_y - sp.cos(ac - a) * nc_y)
    assert sp.trigsimp(g1_num_x + sp.cos(a)) == 0
    assert sp.trigsimp(g1_num_y + sp.sin(a)) == 0

    # 1.7 Part 4 exact Q_cvx(s) completion of square & O(L^6) symbolic expansion
    P_cvx = q * g**2 + (1 - 2 * q) * g - 2 * (1 - q)
    Q_cvx_s = (
        sp.Rational(1, 2) * qt * (L - s)**2
        + sp.Rational(1, 2) * (s**2 + 2 * (g - 1) * (-qt * L * s + sp.Rational(1, 2) * qt * s**2) + (g - 1)**2)
    )
    f0_L = sp.Rational(1, 2) + sp.Rational(1, 2) * qt * L**2
    s_cvx = g * q * L / (1 - q + g * q)
    Q_min = sp.simplify(Q_cvx_s.subs(s, s_cvx) - (g - 1)**2 * f0_L)
    expected_Q_min = -g * q * P_cvx * L**2 / (2 * (1 - q) * (1 - q + g * q))
    assert sp.simplify(Q_min - expected_Q_min) == 0

    # Exact O(L^6) expansion of R^{CVX}(gamma, q, L) via series of asin(u)+u*sqrt(1-u^2)
    eps, z = sp.symbols("eps z", positive=True)
    qt_s = sp.Symbol("qt_s", positive=True)
    def apsc(uu):
        return 2 * uu - sp.Rational(1, 3) * uu**3 - sp.Rational(1, 20) * uu**5 - sp.Rational(1, 56) * uu**7
    uL_s = eps
    u_s = z * eps
    phi_e = (u_s**2 - uL_s**2) / (2 * qt_s)
    y_e = (apsc(uL_s) - apsc(u_s)) / (2 * qt_s)
    E_ser = sp.Poly(sp.expand(u_s**2 / (2 * qt_s) + sp.Rational(1, 2) * (phi_e + g - 1)**2 + sp.Rational(1, 2) * y_e**2), eps)
    E0, A2, A4 = E_ser.nth(0), E_ser.nth(2), E_ser.nth(4)
    z0_sol = sp.cancel(sp.solve(sp.diff(A2, z), z)[0])
    E2 = sp.cancel(A2.subs(z, z0_sol))
    r0 = sp.cancel(2 * E0)
    r2 = sp.cancel(2 * E2 - r0 / qt_s)
    c2_exact = sp.simplify((qt_s**2 * r2).subs(qt_s, q / (1 - q)))
    c2_expected = -g * q * P_cvx / ((1 - q) * (1 - q + g * q))
    assert sp.simplify(c2_exact - c2_expected) == 0

    print("  ALL 7 symbolic assertion groups PASSED identically (zero residuals).", flush=True)
    return {"passed": True, "c2_exact": str(sp.factor(c2_exact))}


# =============================================================================
# SUITE 2: 50-DPS MPMATH PART 1 GEOMETRY, ENDPOINT L=1/qt, AND MINIMAX
# =============================================================================

def _suite2_worker(q_str):
    mp.mp.dps = 50
    qm = mp.mpf(q_str)
    qtm = qm / (1 - qm)
    Lmax = 1 / qtm
    g_cusp = 2 / (1 + qm)
    g_crit = (2 * qm - 1 + mp.sqrt(1 + 4 * qm - 4 * qm * qm)) / (2 * qm)
    g_hi = 2 - qm

    gammas = [
        1 + (g_cusp - 1) * mp.mpf("0.01"),
        1 + (g_cusp - 1) * mp.mpf("0.5"),
        g_cusp,
        (g_cusp + g_crit) / 2,
        g_crit - mp.mpf("1e-5"),
        g_crit,
        g_crit + mp.mpf("1e-5"),
        (g_crit + g_hi) / 2,
        g_hi - (g_hi - 1) * mp.mpf("0.01"),
    ]
    L_fracs = [mp.mpf("1e-5"), mp.mpf("0.05"), mp.mpf("0.35"), mp.mpf("0.75"), mp.mpf("0.999"), mp.mpf("1")]

    def curve_mp(s, L):
        uL = min(mp.mpf(1), qtm * L)
        u = max(mp.mpf(0), min(mp.mpf(1), qtm * (L - s)))
        aL = mp.asin(uL)
        a = mp.asin(u)
        cL = mp.sqrt(max(mp.mpf(0), 1 - uL * uL))
        ca = mp.sqrt(max(mp.mpf(0), 1 - u * u))
        xb = -qtm * L * s + mp.mpf("0.5") * qtm * s * s
        yb = ((aL + uL * cL) - (a + u * ca)) / (2 * qtm)
        return xb, yb, a, (-u, ca), (ca, u)

    n_cases = 0
    n_branch_a = 0
    n_branch_b = 0
    max_minimax_err = mp.mpf(0)
    max_upper_viol = mp.mpf(-1e9)
    min_margin_s_lt_L = mp.mpf(1e9)
    min_u0_pos = mp.mpf(1e9)

    for gm in gammas:
        for lf in L_fracs:
            L = lf * Lmax
            n_cases += 1

            def chi_m(s):
                xb, yb, _, _, N = curve_mp(s, L)
                return (xb + gm - 1) * N[0] + yb * N[1]

            def p_m(s):
                xb, yb, _, T, _ = curve_mp(s, L)
                return (xb + gm - 1) * T[0] + yb * T[1]

            def h_m(s):
                xb, yb, _, _, _ = curve_mp(s, L)
                return mp.mpf("0.5") * qtm * (L - s) ** 2 + mp.mpf("0.5") * ((xb + gm - 1) ** 2 + yb * yb)

            def hp_m(s):
                return -qtm * (L - s) + p_m(s)

            # Check chi(L) exact formula
            chi_L = chi_m(L)
            chi_L_exact = gm - 1 - mp.mpf("0.5") * qtm * L * L
            assert abs(chi_L - chi_L_exact) < mp.mpf("1e-42"), f"chi_L mismatch: {chi_L - chi_L_exact}"

            # Check h'(0) < 0 and h'(L) > 0
            assert hp_m(mp.mpf(0)) < 0
            assert hp_m(L) > 0

            if chi_L < 0:
                # Find lo > 0 with chi(lo) > 0
                lo = L * mp.mpf("1e-12")
                while chi_m(lo) <= 0:
                    lo *= mp.mpf("0.01")
                hi = L
                for _ in range(170):
                    mid = (lo + hi) / 2
                    if chi_m(mid) > 0:
                        lo = mid
                    else:
                        hi = mid
                u_d = (lo + hi) / 2
                R_d = p_m(u_d)
                assert R_d > 0, "R_d must be > 0"
                # Verify monotonicity: chi > 0 at u_d/2, chi < 0 at (u_d+L)/2
                assert chi_m(u_d / 2) > 0
                assert chi_m((u_d + L) / 2) < 0
                if R_d <= qtm * (L - u_d):
                    n_branch_b += 1
                    u_0 = u_d
                    s_star = (qtm * L + u_d - R_d) / (1 + qtm)
                    E = mp.mpf("0.5") * qm * (R_d + L - u_d) ** 2
                    E_alt = mp.mpf("0.5") * qtm * (L - s_star) ** 2 + mp.mpf("0.5") * (R_d + s_star - u_d) ** 2
                    assert abs(E - E_alt) < mp.mpf("1e-42")
                else:
                    n_branch_a += 1
                    lo, hi = mp.mpf(0), u_d
                    for _ in range(170):
                        mid = (lo + hi) / 2
                        if hp_m(mid) < 0:
                            lo = mid
                        else:
                            hi = mid
                    s_star = (lo + hi) / 2
                    u_0 = s_star
                    E = h_m(s_star)
            else:
                n_branch_a += 1
                lo, hi = mp.mpf(0), L
                for _ in range(170):
                    mid = (lo + hi) / 2
                    if hp_m(mid) < 0:
                        lo = mid
                    else:
                        hi = mid
                s_star = (lo + hi) / 2
                u_0 = s_star
                E = h_m(s_star)

            # Strict ordering 0 < u_0 <= s* < L
            assert u_0 > 0 and s_star >= u_0 - mp.mpf("1e-40") and s_star < L
            min_u0_pos = min(min_u0_pos, u_0 / L)
            min_margin_s_lt_L = min(min_margin_s_lt_L, (L - s_star) / L)

            # Compute true r_1 in Branch B (where hp_m(u_0) < 0 < hp_m(L)) to evaluate exact min_{s in [0, u]} h_m(s)
            r_1 = None
            if hp_m(u_0) < -mp.mpf("1e-40"):
                # Find first root r_1 of hp_m on (u_0, L)
                grid_r = [u_0 + (L - u_0) * k / 200 for k in range(201)]
                for k in range(200):
                    if hp_m(grid_r[k]) < 0 and hp_m(grid_r[k + 1]) >= 0:
                        lo_r, hi_r = grid_r[k], grid_r[k + 1]
                        for _ in range(170):
                            mid_r = (lo_r + hi_r) / 2
                            if hp_m(mid_r) < 0:
                                lo_r = mid_r
                            else:
                                hi_r = mid_r
                        r_1 = (lo_r + hi_r) / 2
                        break
                assert r_1 is not None and u_0 < r_1 < L, "Branch B must have r_1 in (u_0, L)"
                assert h_m(r_1) < E, "h(r_1) must be < E in Branch B"

            # Verify exact minimax Phi_L(u) = min_{s in [0, L]} G_tilde_L(u, s) <= E for sampled u in [0, L]
            def Phi_u(u_val):
                xb, yb, _, T, _ = curve_mp(u_val, L)
                # Best s on [u_val, L] (exact quadratic)
                hp_u = -qtm * (L - u_val) + (xb + gm - 1) * T[0] + yb * T[1]
                s_opt = u_val - hp_u / (1 + qtm)
                s_opt = max(u_val, min(L, s_opt))
                dx = xb + (s_opt - u_val) * T[0] + gm - 1
                dy = yb + (s_opt - u_val) * T[1]
                v_best = mp.mpf("0.5") * qtm * (L - s_opt) ** 2 + mp.mpf("0.5") * (dx * dx + dy * dy)
                # Best s on [0, u_val]: check u_0 (Branch A), r_1 (Branch B), and endpoints
                v_best = min(v_best, h_m(u_val))
                if r_1 is None and u_0 <= u_val:
                    v_best = min(v_best, h_m(u_0))
                if r_1 is not None and r_1 <= u_val:
                    v_best = min(v_best, h_m(r_1))
                return v_best

            phi_u0 = Phi_u(u_0)
            max_minimax_err = max(max_minimax_err, abs(phi_u0 - E))
            sample_us = [mp.mpf(0), mp.mpf("0.25") * L, mp.mpf("0.5") * L, mp.mpf("0.75") * L, L]
            if r_1 is not None:
                sample_us.extend([mp.mpf("0.5") * (u_0 + r_1), r_1, mp.mpf("0.5") * (r_1 + L)])
            for dv in [mp.mpf("-1e-4"), mp.mpf("1e-4")]:
                sample_us.append(max(mp.mpf(0), min(L, u_0 + dv * L)))
            for uv in sample_us:
                max_upper_viol = max(max_upper_viol, Phi_u(uv) - E)

    return {
        "q": float(qm),
        "n_cases": n_cases,
        "n_branch_a": n_branch_a,
        "n_branch_b": n_branch_b,
        "max_minimax_err": float(max_minimax_err),
        "max_upper_viol": float(max_upper_viol),
        "min_u0_over_L": float(min_u0_pos),
        "min_L_minus_sstar_over_L": float(min_margin_s_lt_L),
    }


def run_suite2_mpmath_part1():
    print("\n" + "=" * 88, flush=True)
    print("[SUITE 2] 50-DPS MPMATH PART 1 GEOMETRY, EXACT L=1/qt, AND MINIMAX AUDIT", flush=True)
    print("=" * 88, flush=True)
    q_strs = ["0.0001", "0.01", "0.1", "0.25", "0.5", "0.75", "0.9", "0.99", "0.9999"]
    with ProcessPoolExecutor(max_workers=min(MAX_WORKERS, len(q_strs))) as ex:
        rows = list(ex.map(_suite2_worker, q_strs))
    all_ok = True
    for r in rows:
        ok = (r["max_minimax_err"] < 1e-40 and r["max_upper_viol"] <= 1e-40 and r["min_u0_over_L"] > 0 and r["min_L_minus_sstar_over_L"] > 0)
        all_ok = all_ok and ok
        print(
            f"  q={r['q']:<7g} cases={r['n_cases']} (A={r['n_branch_a']:2d}, B={r['n_branch_b']:2d}) "
            f"minimax_err={r['max_minimax_err']:.2e} max_u_viol={r['max_upper_viol']:+.2e} "
            f"min(L-s*)/L={r['min_L_minus_sstar_over_L']:.2e}",
            flush=True,
        )
    assert all_ok, "Suite 2 failed!"
    return {"passed": all_ok, "rows": rows}


# =============================================================================
# SUITE 3: PART 2 EIKONAL C^1 SEAM, 1D-IBP ON ADVERSARIAL CURVES, S^{cvx}(s*)
# =============================================================================

def eval_T_arr_cvx_mp(x, y, L, s_star, qtm):
    """50-dps exact evaluation of reflected Eikonal arrival time T_tilde_arr^{cvx}(x, y)."""
    ya = abs(y)
    uL = min(mp.mpf(1), qtm * L)
    aL = mp.asin(uL)
    cL = mp.sqrt(max(mp.mpf(0), 1 - uL * uL))

    def curve_m(u):
        # Cancellation-free computation even for tiny u at L = 1/qt!
        du = qtm * u
        uu = max(mp.mpf(0), min(mp.mpf(1), uL - du))
        ca2 = max(mp.mpf(0), (1 - uL * uL) + du * (2 * uL - du))
        ca = mp.sqrt(ca2)
        a = mp.atan2(uu, ca)
        xb = -uL * u + mp.mpf("0.5") * qtm * u * u
        yb = ((aL + uL * cL) - (a + uu * ca)) / (2 * qtm)
        return xb, yb, uu, ca

    # Check Omega_I: x <= -ya * tan(aL) (for L < 1/qt); or ya == 0 & x <= 0
    if ya == 0:
        assert x <= 0
        return -x, mp.mpf(-1), mp.mpf(0)
    if cL > 0 and x <= -ya * (uL / cL):
        r = mp.hypot(x, y)
        return r, x / r, y / r

    # Otherwise in Omega_II: solve x(u; ya) = xb(u) - (ya - yb(u)) * (uu / ca) == x
    _, ys, _, _ = curve_m(s_star)
    if ya <= ys:
        # Find u_max(ya) = y_bar^{-1}(ya)
        lo, hi = mp.mpf(0), s_star
        for _ in range(170):
            mid = (lo + hi) / 2
            if curve_m(mid)[1] < ya:
                lo = mid
            else:
                hi = mid
        u_max = (lo + hi) / 2
    else:
        u_max = s_star

    def x_slice(u):
        xb, yb, uu, ca = curve_m(u)
        return xb - (ya - yb) * (uu / ca)

    if cL == 0:
        lo = min(u_max * mp.mpf("0.5"), (ya / (abs(x) + 1)) ** 2 / (2 * qtm) * mp.mpf("0.1"))
        if lo <= 0:
            lo = mp.mpf("1e-60") * L
        while x_slice(lo) > x:
            lo *= mp.mpf("0.01")
    else:
        lo = mp.mpf(0)
    hi = u_max
    for _ in range(260):
        mid = (lo + hi) / 2
        if x_slice(mid) < x:
            lo = mid
        else:
            hi = mid
    u_sol = (lo + hi) / 2
    xb, yb, uu, ca = curve_m(u_sol)
    lam = (ya - yb) / ca
    T_val = u_sol + lam
    gx = -uu
    gy = ca if y >= 0 else -ca
    return T_val, gx, gy


def run_suite3_part2():
    print("\n" + "=" * 88, flush=True)
    print("[SUITE 3] PART 2: 80-DPS EIKONAL C^1 SEAM, 1D-IBP ADVERSARIAL CURVES & S^{cvx}(s*)", flush=True)
    print("=" * 88, flush=True)

    # 3A: 80-dps Eikonal C^1 seam check (both L < 1/qt ray seam AND exact L = 1/qt negative x-axis!)
    mp.mp.dps = 80
    max_eik_err = mp.mpf(0)
    max_grad_norm_err = mp.mpf(0)
    h_step = mp.mpf("1e-20")
    for q_str, g_str, lf_str in [("0.5", "1.15", "0.7"), ("0.5", "1.15", "1.0"), ("0.25", "1.4", "1.0"), ("0.75", "1.05", "0.5")]:
        qm = mp.mpf(q_str)
        qtm = qm / (1 - qm)
        L = mp.mpf(lf_str) / qtm
        info = eval_E_exact_cvx(float(g_str), float(q_str), float(L))
        s_star = mp.mpf(str(info["s_star"]))
        uL = min(mp.mpf(1), qtm * L)
        cL = mp.sqrt(max(mp.mpf(0), 1 - uL * uL))
        # Points right ON the seam!
        lam_test = mp.mpf("0.35") * s_star
        p0x = -lam_test * uL
        p0y = lam_test * cL
        T0, gx, gy = eval_T_arr_cvx_mp(p0x, p0y, L, s_star, qtm)
        max_grad_norm_err = max(max_grad_norm_err, abs(gx * gx + gy * gy - 1))
        # Test directional derivatives in 8 exact directions across the seam!
        inv_s2 = 1 / mp.sqrt(2)
        dirs = [
            (mp.mpf(1), mp.mpf(0)), (mp.mpf(-1), mp.mpf(0)),
            (mp.mpf(0), mp.mpf(1)), (mp.mpf(0), mp.mpf(-1)),
            (inv_s2, inv_s2), (-inv_s2, inv_s2), (-inv_s2, -inv_s2), (inv_s2, -inv_s2),
        ]
        for dx, dy in dirs:
            Tp, _, _ = eval_T_arr_cvx_mp(p0x + h_step * dx, p0y + h_step * dy, L, s_star, qtm)
            d_num = (Tp - T0) / h_step
            d_ex = gx * dx + gy * dy
            max_eik_err = max(max_eik_err, abs(d_num - d_ex))

    print(f"  [3A] 50-dps Eikonal C^1 seam check (incl. exact L=1/qt): max_dir_err={float(max_eik_err):.2e}, grad_norm_err={float(max_grad_norm_err):.2e}", flush=True)
    assert max_eik_err < mp.mpf("1e-12") and max_grad_norm_err < mp.mpf("1e-45")

    # 3B: 1D-IBP inequality, Omega^{cvx} containment, arrival time, and distance bound on 2000 adversarial d=1,2,3,5 curves
    rng = np.random.default_rng(202607)
    max_ibp_viol = -1e9
    max_omega_viol = -1e9
    max_dist_viol = -1e9
    n_curves = 0

    test_params = [
        (0.5, 1.12, 1.0),   # Branch B, exact L = 1/qt
        (0.5, 1.3333, 1.0), # Branch A, exact L = 1/qt
        (0.25, 1.25, 0.85), # Branch B, L < 1/qt
        (0.75, 1.08, 0.95), # Branch A/B near edge
        (0.10, 1.50, 1.0),  # Small q, exact L = 1/qt
    ]
    for qv, gv, lf in test_params:
        qt = qv / (1.0 - qv)
        L = lf / qt
        info = eval_E_exact_cvx(gv, qv, L)
        s_star = info["s_star"]
        E_ex = info["E"]
        N_steps = 400
        ts = np.linspace(0.0, s_star, N_steps + 1)
        dt = s_star / N_steps

        # Precompute bar curve on ts
        xb_arr = np.array([cvx_curve_s(float(t), L, qt)[0] for t in ts])
        yb_arr = np.array([cvx_curve_s(float(t), L, qt)[1] for t in ts])
        a_arr = np.array([cvx_curve_s(float(t), L, qt)[2] for t in ts])

        for dim in (1, 2, 3, 5):
            for trial in range(40):
                n_curves += 1
                z = np.zeros((N_steps + 1, dim))
                # Generate adversarial 1-Lipschitz trajectory satisfying z_1(t) <= x_bar(t)
                mode = trial % 4
                for i in range(N_steps):
                    # Exact continuous-time admissibility on ALL t in [t_i, t_{i+1}]:
                    # z_1(t_i) + tau * vx <= x_bar(t_i + tau) = x_bar(t_i) + x_bar'(t_i)*tau + (qt/2)*tau^2
                    # iff vx - x_bar'(t_i) <= min_{tau in (0, dt]} (Delta_i/tau + (qt/2)*tau)
                    Delta_i = max(0.0, xb_arr[i] - z[i, 0])
                    xb_prime_i = -qt * (L - ts[i])
                    if 2.0 * Delta_i <= qt * dt * dt:
                        c_max = math.sqrt(2.0 * qt * Delta_i)
                    else:
                        c_max = Delta_i / dt + 0.5 * qt * dt
                    vx_max = min(1.0, xb_prime_i + c_max)
                    req_dx = vx_max * dt
                    if mode == 0:
                        # Hug obstacle as tightly as continuous-time admissibility allows
                        dx = req_dx
                    elif mode == 1:
                        # Push extra far left early, then hug back toward obstacle
                        dx = min(req_dx, req_dx - (0.3 * dt if i < N_steps // 2 else 0.0))
                    elif mode == 2:
                        # Random valid step
                        dx = rng.uniform(-dt, req_dx)
                    else:
                        # Sharp detachment switch
                        if i < int(0.4 * N_steps):
                            dx = req_dx
                        else:
                            dx = min(req_dx, -dt * rng.uniform(0.3, 1.0))
                    dx = max(-dt, min(req_dx, dx))
                    rem = math.sqrt(max(0.0, dt * dt - dx * dx))
                    z[i + 1, 0] = z[i, 0] + dx
                    if dim > 1:
                        if mode in (0, 1):
                            # Push along constant direction e_2 to maximize ||z_perp||
                            z[i + 1, 1:] = z[i, 1:]
                            z[i + 1, 1] += rem
                        else:
                            vdir = rng.normal(size=dim - 1)
                            nv = float(np.linalg.norm(vdir))
                            if nv > 1e-12:
                                z[i + 1, 1:] = z[i, 1:] + rem * (vdir / nv)
                            else:
                                z[i + 1, 1:] = z[i, 1:]

                w1 = z[:, 0]
                w2 = np.linalg.norm(z[:, 1:], axis=1) if dim > 1 else np.zeros_like(w1)

                # Check 1D-IBP inequality on i >= 1
                h_arr = xb_arr - w1
                rhs = yb_arr[1:] - np.tan(a_arr[1:]) * h_arr[1:]
                ibp_viol = float(np.max(w2[1:] - rhs))
                max_ibp_viol = max(max_ibp_viol, ibp_viol)

                # Check Omega^{cvx} containment: w2 <= yb(s*) and w1 <= x_bar(y_bar^{-1}(w2))
                for i in range(1, N_steps + 1):
                    yi = float(w2[i])
                    if yi <= yb_arr[-1] + 1e-12:
                        u_inv = float(np.interp(min(yi, yb_arr[-1]), yb_arr, ts))
                        x_gam = cvx_curve_s(u_inv, L, qt)[0]
                    else:
                        x_gam = xb_arr[-1] - math.tan(a_arr[-1]) * (yi - yb_arr[-1])
                    max_omega_viol = max(max_omega_viol, float(w1[i]) - x_gam)

                # Check final objective bound at s*
                E_curve = 0.5 * qt * (L - s_star) ** 2 + 0.5 * ((w1[-1] + gv - 1.0) ** 2 + w2[-1] ** 2)
                max_dist_viol = max(max_dist_viol, E_curve - E_ex)

    print(
        f"  [3B] {n_curves} adversarial d=1,2,3,5 curves: max_ibp_viol={max_ibp_viol:+.2e}, "
        f"max_omega_viol={max_omega_viol:+.2e}, max_E_viol={max_dist_viol:+.2e}",
        flush=True,
    )
    assert max_ibp_viol <= 1e-9 and max_omega_viol <= 1e-7 and max_dist_viol <= 1e-9

    # 3C: Exhaustive 4-arc boundary & interior check of S^{cvx}(s*)
    max_S_viol = -1e9
    for qv, gv, lf in test_params:
        qt = qv / (1.0 - qv)
        L = lf / qt
        info = eval_E_exact_cvx(gv, qv, L)
        s_star = info["s_star"]
        u_0 = info["u_0"]
        xb_s, yb_s, _, _, _, _ = cvx_curve_s(s_star, L, qt)
        xb_0, yb_0, _, T0, _, _ = cvx_curve_s(u_0, L, qt)
        p_u0_x = xb_0 + (s_star - u_0) * T0[0]
        p_u0_y = yb_0 + (s_star - u_0) * T0[1]
        R_targ2 = (p_u0_x + gv - 1.0) ** 2 + p_u0_y ** 2

        # 1. Involute front p(u)
        for uv in np.linspace(0.0, s_star, 500):
            xu, yu, _, Tu, _, _ = cvx_curve_s(float(uv), L, qt)
            px = xu + (s_star - uv) * Tu[0]
            py = yu + (s_star - uv) * Tu[1]
            # Check exact p1(u) identity
            assert abs(px - (xb_s - 0.5 * qt * (s_star - uv) ** 2)) < 1e-13
            max_S_viol = max(max_S_viol, ((px + gv - 1.0) ** 2 + py ** 2) - R_targ2)
        # 2. Circular cap
        aL = math.asin(min(1.0, qt * L))
        th0 = 0.5 * math.pi + aL
        for th in np.linspace(th0, math.pi, 200):
            px, py = s_star * math.cos(th), s_star * math.sin(th)
            max_S_viol = max(max_S_viol, ((px + gv - 1.0) ** 2 + py ** 2) - R_targ2)
        # 3. Vertical segment
        for yy in np.linspace(0.0, yb_s, 200):
            max_S_viol = max(max_S_viol, ((xb_s + gv - 1.0) ** 2 + yy ** 2) - R_targ2)
        # 4. x-axis segment
        for xx in np.linspace(-s_star, xb_s, 200):
            max_S_viol = max(max_S_viol, (xx + gv - 1.0) ** 2 - R_targ2)

    print(f"  [3C] S^{{cvx}}(s*) 4-arc boundary check: max_dist2_excess={max_S_viol:+.2e}", flush=True)
    assert max_S_viol <= 1e-12
    return {
        "passed": True,
        "max_eik_err": float(max_eik_err),
        "max_ibp_viol": max_ibp_viol,
        "max_omega_viol": max_omega_viol,
        "max_dist_viol": max_dist_viol,
        "max_S_viol": max_S_viol,
    }


# =============================================================================
# SUITE 4: PART 3 UNIFIED d=2 CONVEX EXTREMIZER CONTINUOUS AUDIT
# =============================================================================

def _audit_single_extremizer(task):
    q, gamma, L_override = task
    qt = q / (1.0 - q)
    if L_override is None:
        info = eval_Phi_cvx(gamma, q)
        L = info["L_star"]
    else:
        L = L_override
        info = eval_E_exact_cvx(gamma, q, L)

    if L <= 1e-13:
        return {
            "q": q, "gamma": gamma, "L_frac": 0.0, "branch": "L0",
            "angle_order_ok": True, "wedge_margin": 1.0, "chord_dot_min": 1.0,
            "corner_sin": 1.0, "min_f_exact": 0.0, "min_f_grid": 0.0,
            "q_nm_min": 1.0, "lip_max": 1.0, "min_cocoercive": 0.0,
            "E_gap": 0.0, "f0_gap": 0.0, "ALL_VALID": True,
        }

    u_0 = info["u_0"]
    s_star = info["s_star"]
    psi0 = 0.5 * qt * L * L
    aL = math.asin(min(1.0, qt * L))
    sL, cL = math.sin(aL), math.cos(aL)
    z0x, z0y, a0, T0_t, N0_t, _ = cvx_curve_s(u_0, L, qt)
    z0 = np.array([z0x, z0y])
    T0 = np.array(T0_t)
    N0 = np.array(N0_t)
    ray_len = L - u_0
    p_end = z0 + ray_len * T0
    ell_c = float(np.linalg.norm(p_end))
    e_c = p_end / ell_c
    n_c = np.array([p_end[1] / ell_c, -p_end[0] / ell_c])
    a_c = math.atan2(-p_end[0], p_end[1])

    # Check strict angle ordering 0 < a0 < a_c < aL <= pi/2
    angle_order_ok = (0.0 < a0 < a_c < aL <= 0.5 * math.pi + 1e-15)
    corner_sin = math.sin(aL - a_c)

    # Arc LUT on a in [a0, aL]
    a_lut = np.linspace(a0, aL, 500)
    sa_lut, ca_lut = np.sin(a_lut), np.cos(a_lut)
    xa_lut = (sa_lut**2 - sL**2) / (2.0 * qt)
    ya_lut = ((aL + sL * cL) - (a_lut + sa_lut * ca_lut)) / (2.0 * qt)
    # Outward normal on arc is -N(a) = (-cos(a), -sin(a))
    nux_lut, nuy_lut = -ca_lut, -sa_lut

    # Analytical strata checks along closing chord
    lams = np.linspace(0.0, 1.0, 500)
    vc = np.outer(lams, p_end)
    ts_c = (vc - z0[None, :]) @ T0
    sigs_c = (vc - z0[None, :]) @ N0
    max_sig_wedge = float(np.max(sigs_c[ts_c >= -1e-12])) if np.any(ts_c >= -1e-12) else 0.0
    wedge_margin = math.cos(a0) - 2.0 * qt * max_sig_wedge
    chord_dot_min = float(np.min(n_c[0] + qt * np.maximum(0.0, ts_c) * float(np.dot(T0, n_c))))

    # Check nonnegativity of psi on K (sample interior + boundary)
    psi_pend = psi0 + p_end[0] + 0.5 * qt * (max(0.0, float(np.dot(p_end - z0, T0)))) ** 2

    def J_val(vx, vy, xx, yy):
        # Cancellation-free evaluation via Part 3's exact nonnegative (t, sigma) decomposition!
        t_v = (vx - z0[0]) * T0[0] + (vy - z0[1]) * T0[1]
        sig_v = (vx - z0[0]) * N0[0] + (vy - z0[1]) * N0[1]
        if t_v >= 0.0:
            psi_v = 0.5 * qt * (ray_len - t_v) ** 2 + sig_v * math.cos(a0)
        else:
            psi_v = 0.5 * qt * ray_len * ray_len - qt * ray_len * t_v + sig_v * math.cos(a0)
        return psi_v + 0.5 * ((xx - vx) ** 2 + (yy - vy) ** 2)

    def in_K(vx, vy):
        # Exact zero-LUT membership in K_{u_0}^{cvx}!
        if vx * n_c[0] + vy * n_c[1] > 1e-14:
            return False
        if (vx - z0[0]) * (-N0[0]) + (vy - z0[1]) * (-N0[1]) > 1e-14:
            return False
        if vx > 1e-14 or vy < -1e-14:
            return False
        if vx >= z0[0]:
            arg2 = sL * sL + 2.0 * qt * min(0.0, vx)
            if arg2 < 0.0:
                return False
            sa = math.sqrt(min(1.0, arg2))
            ca = math.sqrt(max(0.0, 1.0 - sa * sa))
            av = math.asin(sa)
            y_arc = ((aL + sL * cL) - (av + sa * ca)) / (2.0 * qt)
            if vy < y_arc - 1e-14:
                return False
        return True

    def eval_f_single(xx, yy):
        px, py = xx - 1.0, yy
        # 1. Unconstrained minimizer on R^2
        t_p = (px - z0[0]) * T0[0] + (py - z0[1]) * T0[1]
        if t_p <= 0.0:
            vxu, vyu = px, py
        else:
            s_p = (px - z0[0]) * N0[0] + (py - z0[1]) * N0[1]
            t_u = t_p / (1.0 + qt)
            vxu = z0[0] + t_u * T0[0] + s_p * N0[0]
            vyu = z0[1] + t_u * T0[1] + s_p * N0[1]
        if in_K(vxu, vyu):
            return J_val(vxu, vyu, xx, yy), xx - vxu, yy - vyu

        # 2. Boundary piece 1: smooth arc a in [a0, aL] (where t <= 0!)
        d2a = (px - xa_lut) ** 2 + (py - ya_lut) ** 2
        ia = int(np.argmin(d2a))
        def deriv_arc(av):
            sa, ca = math.sin(av), math.cos(av)
            xa = (sa * sa - sL * sL) / (2.0 * qt)
            ya = ((aL + sL * cL) - (av + sa * ca)) / (2.0 * qt)
            return (xa - px) * sa - (ya - py) * ca
        lo_idx = max(0, ia - 1)
        hi_idx = min(len(a_lut) - 1, ia + 1)
        flo, fhi = deriv_arc(float(a_lut[lo_idx])), deriv_arc(float(a_lut[hi_idx]))
        if flo * fhi <= 0.0:
            a_root = brentq(deriv_arc, float(a_lut[lo_idx]), float(a_lut[hi_idx]), xtol=1e-15, rtol=1e-15)
            a_cands = [a_root, float(a_lut[0]), float(a_lut[-1])]
        else:
            a_cands = [float(a_lut[0]), float(a_lut[-1]), float(a_lut[ia])]
        f1b = float("inf")
        v1x, v1y = 0.0, 0.0
        for ac in a_cands:
            sa_o, ca_o = math.sin(ac), math.cos(ac)
            cx = (sa_o * sa_o - sL * sL) / (2.0 * qt)
            cy = ((aL + sL * cL) - (ac + sa_o * ca_o)) / (2.0 * qt)
            fc = J_val(cx, cy, xx, yy)
            if fc < f1b:
                f1b, v1x, v1y = fc, cx, cy

        # 3. Boundary piece 2: tangent segment [z0, p_end]
        t_r = max(0.0, min(ray_len, t_p / (1.0 + qt)))
        v2x, v2y = z0[0] + t_r * T0[0], z0[1] + t_r * T0[1]
        f2b = J_val(v2x, v2y, xx, yy)

        # 4. Boundary piece 3: closing chord [0, p_end]
        z2 = ell_c * ell_c
        p_dot_z = px * p_end[0] + py * p_end[1]
        cand_lams = [0.0, 1.0]
        lam_f = p_dot_z / z2
        if 0.0 < lam_f < 1.0:
            cand_lams.append(lam_f)
        z_dot_T = float(np.dot(p_end, T0))
        z0_dot_T = float(np.dot(z0, T0))
        if abs(z_dot_T) > 1e-14:
            lam_sp = z0_dot_T / z_dot_T
            if 0.0 < lam_sp < 1.0:
                cand_lams.append(lam_sp)
        A_w = z2 + qt * z_dot_T * z_dot_T
        B_w = -p_dot_z - qt * z0_dot_T * z_dot_T
        lam_w = -B_w / A_w
        if 0.0 < lam_w < 1.0:
            cand_lams.append(lam_w)
        f3b = float("inf")
        v3x, v3y = 0.0, 0.0
        for lm in cand_lams:
            vx_c, vy_c = lm * p_end[0], lm * p_end[1]
            fc = J_val(vx_c, vy_c, xx, yy)
            if fc < f3b:
                f3b, v3x, v3y = fc, vx_c, vy_c

        if f1b <= f2b and f1b <= f3b:
            return f1b, xx - v1x, yy - v1y
        elif f2b <= f3b:
            return f2b, xx - v2x, yy - v2y
        else:
            return f3b, xx - v3x, yy - v3y

    # Attainment at x0 = (1, 0) and x1 = (1 - gamma, 0)
    f0_v, gx0, gy0 = eval_f_single(1.0, 0.0)
    f0_gap = abs(f0_v - (0.5 + psi0)) + abs(gx0 - 1.0) + abs(gy0)
    f1_v, _, _ = eval_f_single(1.0 - gamma, 0.0)
    E_gap = abs(f1_v - info["E"])
    f_min_exact, _, _ = eval_f_single(float(p_end[0]), float(p_end[1]))

    # 81x81 grid + Nelder-Mead global q-PL & co-coercivity audit
    x_lo = min(float(np.min(xa_lut)), float(p_end[0]), 1.0 - gamma) - 2.0
    x_hi = max(1.0, float(p_end[0])) + 2.0
    y_lo = -2.0
    y_hi = max(float(np.max(ya_lut)), float(p_end[1])) + 2.0
    gxa = np.linspace(x_lo, x_hi, 81)
    gya = np.linspace(y_lo, y_hi, 81)
    min_f_grid = 1e9
    q_grid_min = 1.0
    worst_pts = []
    pts_x = np.empty((81 * 81, 2), dtype=np.float64)
    pts_g = np.empty((81 * 81, 2), dtype=np.float64)
    k = 0
    for xv in gxa:
        for yv in gya:
            fv, gxv, gyv = eval_f_single(float(xv), float(yv))
            pts_x[k, 0], pts_x[k, 1] = xv, yv
            pts_g[k, 0], pts_g[k, 1] = gxv, gyv
            k += 1
            if fv < min_f_grid:
                min_f_grid = fv
            if fv > 1e-9:
                qv = (gxv * gxv + gyv * gyv) / (2.0 * fv)
                if qv < q_grid_min:
                    q_grid_min = qv
                if qv < q + 0.03:
                    worst_pts.append((qv, xv, yv))

    worst_pts.sort(key=lambda item: item[0])
    q_nm_min = q_grid_min
    min_pl_resid = 1e9
    def q_obj(pt):
        fv, gxv, gyv = eval_f_single(float(pt[0]), float(pt[1]))
        if fv <= 1e-9:
            return 1.0
        return (gxv * gxv + gyv * gyv) / (2.0 * fv)
    def pl_resid_obj(pt):
        fv, gxv, gyv = eval_f_single(float(pt[0]), float(pt[1]))
        return (gxv * gxv + gyv * gyv) - 2.0 * q * fv
    q_nm_pt = None
    for _, xw, yw in worst_pts[:10]:
        res = minimize(q_obj, np.array([xw, yw]), method="Nelder-Mead", options={"xatol": 1e-11, "fatol": 1e-13, "maxiter": 250})
        if res.fun < q_nm_min:
            q_nm_min = float(res.fun)
            q_nm_pt = (float(res.x[0]), float(res.x[1]))
        res2 = minimize(pl_resid_obj, np.array([xw, yw]), method="Nelder-Mead", options={"xatol": 1e-11, "fatol": 1e-13, "maxiter": 250})
        if res2.fun < min_pl_resid:
            min_pl_resid = float(res2.fun)
    if q_nm_min < q - 1e-10 and q_nm_pt is not None:
        fv_d, gxv_d, gyv_d = eval_f_single(q_nm_pt[0], q_nm_pt[1])
        vx_d, vy_d = q_nm_pt[0] - gxv_d, q_nm_pt[1] - gyv_d
        px_d, py_d = q_nm_pt[0] - 1.0, q_nm_pt[1]
        sa_chk = math.sqrt(max(0.0, sL * sL + 2.0 * qt * vx_d))
        ca_chk = math.sqrt(max(0.0, 1.0 - sa_chk * sa_chk))
        a_chk = math.asin(sa_chk)
        y_chk = ((aL + sL * cL) - (a_chk + sa_chk * ca_chk)) / (2.0 * qt)
        dot_T = (vx_d - px_d) * sa_chk - (vy_d - py_d) * ca_chk
        d2a_d = (px_d - xa_lut) ** 2 + (py_d - ya_lut) ** 2
        ia_d = int(np.argmin(d2a_d))
        print(
            f"    [DIAG q={q} g={gamma}] L={L:.16f} pt={q_nm_pt} v=({vx_d:.12f},{vy_d:.12f}) "
            f"y_chk={y_chk:.12f} dy_arc={vy_d-y_chk:.3e} dot_T={dot_T:.3e} "
            f"ia={ia_d} a_lut[ia]={a_lut[ia_d]:.8f} a_chk={a_chk:.8f} pl_res={gxv_d**2+gyv_d**2-2*q*fv_d:.3e}",
            flush=True,
        )
    # Also check PL residual right around p_end
    for dx_e, dy_e in [(1e-5, 0.0), (-1e-5, 0.0), (0.0, 1e-5), (0.0, -1e-5), (1e-8, 1e-8)]:
        min_pl_resid = min(min_pl_resid, pl_resid_obj([float(p_end[0]) + dx_e, float(p_end[1]) + dy_e]))

    rng = np.random.default_rng(777)
    i1 = rng.integers(0, len(pts_x), size=15000)
    i2 = rng.integers(0, len(pts_x), size=15000)
    dx = pts_x[i1] - pts_x[i2]
    dg = pts_g[i1] - pts_g[i2]
    dx2 = np.sum(dx * dx, axis=1)
    dg2 = np.sum(dg * dg, axis=1)
    dot = np.sum(dx * dg, axis=1)
    vp = dx2 > 1e-12
    lip_max = float(np.max(np.sqrt(dg2[vp] / dx2[vp])))
    min_cocoercive = float(np.min((dot[vp] - dg2[vp]) / dx2[vp]))

    all_valid = bool(
        angle_order_ok
        and abs(psi_pend) <= 1e-12
        and wedge_margin >= -1e-12
        and chord_dot_min > 0.0
        and corner_sin > 0.0
        and abs(f_min_exact) <= 1e-12
        and min_f_grid >= -1e-12
        and q_nm_min >= q - 1e-10
        and min_pl_resid >= -1e-12
        and lip_max <= 1.0 + 1e-9
        and min_cocoercive >= -1e-9
        and f0_gap <= 1e-11
        and E_gap <= 1e-11
    )
    return {
        "q": q, "gamma": gamma, "L_frac": L * qt, "branch": info["branch"],
        "angle_order_ok": angle_order_ok, "wedge_margin": wedge_margin,
        "chord_dot_min": chord_dot_min, "corner_sin": corner_sin,
        "min_f_exact": f_min_exact, "min_f_grid": min_f_grid,
        "q_nm_min": q_nm_min, "lip_max": lip_max, "min_cocoercive": min_cocoercive,
        "E_gap": E_gap, "f0_gap": f0_gap, "ALL_VALID": all_valid,
    }


def run_suite4_extremizer_audit():
    print("\n" + "=" * 88, flush=True)
    print("[SUITE 4] PART 3: UNIFIED d=2 CONVEX EXTREMIZER CONTINUOUS GLOBAL AXIOM AUDIT", flush=True)
    print("=" * 88, flush=True)
    # Test optimal L* AND forced L = 1/qt AND forced interior L in both Branch A and Branch B!
    tasks = [
        # Branch B optimal (L* = 1/qt and L* < 1/qt)
        (0.50, 1.05, None),
        (0.50, 1.12, None),
        (0.50, 1.22, None),
        (0.25, 1.15, None),
        (0.25, 1.35, None),
        (0.75, 1.04, None),
        (0.90, 1.02, None),
        (0.10, 1.40, None),
        # Branch A optimal (cusp, above cusp, near gamma_crit)
        (0.50, 4.0 / 3.0, None),
        (0.50, 1.38, None),
        (0.50, 1.4135, None),
        (0.25, 1.60, None),
        (0.75, 1.15, None),
        (0.10, 1.75, None),
        (0.90, 1.05, None),
        # Forced arbitrary L in (0, 1/qt] covering exact L = 1/qt in Branch A and interior L in Branch B
        (0.50, 1.38, 1.0),       # Branch A at exact L = 1/qt
        (0.50, 1.12, 0.7),       # Branch B at L < 1/qt
        (0.50, 1.45, 1.0),       # Above gamma_crit, Branch A at exact L = 1/qt (still valid f!)
        (0.25, 1.50, 3.0),       # Branch A/B at exact L = 1/qt = 3
        (0.75, 1.06, 1.0 / 3.0), # Exact L = 1/qt = 1/3
    ]
    with ProcessPoolExecutor(max_workers=min(MAX_WORKERS, len(tasks))) as ex:
        rows = list(ex.map(_audit_single_extremizer, tasks))
    all_ok = True
    for r in rows:
        all_ok = all_ok and r["ALL_VALID"]
        print(
            f"  q={r['q']:.2f} g={r['gamma']:.4f} L/Lmax={r['L_frac']:.4f} [{r['branch']:<19s}] "
            f"wedge={r['wedge_margin']:+.2e} q_min-q={r['q_nm_min']-r['q']:+.2e} "
            f"coco={r['min_cocoercive']:+.2e} E_gap={r['E_gap']:.2e} OK={r['ALL_VALID']}",
            flush=True,
        )
    assert all_ok, "Suite 4 failed!"
    return {"passed": all_ok, "n_tested": len(rows), "rows": rows}


# =============================================================================
# SUITE 5: PART 4 NON-ASYMPTOTIC SANDWICH & GLOBAL STRICT SEPARATION
# =============================================================================

def run_suite5_part4():
    print("\n" + "=" * 88, flush=True)
    print("[SUITE 5] PART 4: NON-ASYMPTOTIC TWO-SIDED SANDWICH & GLOBAL STRICT SEPARATION", flush=True)
    print("=" * 88, flush=True)

    qs = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
    max_lb_viol = -1e9
    max_ub_viol = -1e9
    max_rem_ratio = 0.0
    n_sandwich = 0

    for q in qs:
        qt = q / (1.0 - q)
        Lmax = 1.0 / qt
        gc = gamma_crit_cvx(q)
        gammas = np.linspace(1.0 + 0.02 * (1.0 - q), 2.0 - q - 0.02 * (1.0 - q), 15)
        Ls = Lmax * np.concatenate([np.logspace(-4, -1, 10), np.linspace(0.15, 1.0, 12)])
        for g in gammas:
            P_cvx = q * g * g + (1.0 - 2.0 * q) * g - 2.0 * (1.0 - q)
            beta = -g * q * P_cvx / ((1.0 - q) * (1.0 - q + g * q))
            C_rem = abs(beta) * qt + 2.0 * qt * qt
            for L in Ls:
                n_sandwich += 1
                R = eval_E_exact_cvx(float(g), q, float(L))["R"]
                lb = (g - 1.0) ** 2 + (beta * L * L - 2.0 * qt * qt * L ** 4) / (1.0 + qt * L * L)
                ub = (g - 1.0) ** 2 + (beta * L * L) / (1.0 + qt * L * L)
                max_lb_viol = max(max_lb_viol, lb - R)
                max_ub_viol = max(max_ub_viol, R - ub)
                rem = abs(R - ((g - 1.0) ** 2 + beta * L * L))
                if L > 1e-4:
                    max_rem_ratio = max(max_rem_ratio, rem / (C_rem * L ** 4))

    print(
        f"  [5A] Non-asymptotic sandwich ({n_sandwich} triples): "
        f"max_lb_viol={max_lb_viol:+.2e}, max_ub_viol={max_ub_viol:+.2e}, max_rem/(C*L^4)={max_rem_ratio:.4f}",
        flush=True,
    )
    assert max_lb_viol <= 1e-12 and max_ub_viol <= 1e-12 and max_rem_ratio <= 1.0 + 1e-9

    # 5B: Global strict separation on (1, gamma_crit^{CVX}(q)) and collapse on [gamma_crit^{CVX}(q), 2-q)
    min_sep_strict = 1e9
    max_above_crit_excess = -1e9
    for q in [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]:
        gc = gamma_crit_cvx(q)
        g_cusp = 2.0 / (1.0 + q)
        # Sample strictly inside (1, gc): near 1+, below cusp, at cusp, above cusp, near gc-
        below_gs = [
            1.0 + 0.05 * (g_cusp - 1.0),
            0.5 * (1.0 + g_cusp),
            g_cusp,
            0.5 * (g_cusp + gc),
            gc - 0.002 * (gc - g_cusp),
        ]
        for g in below_gs:
            phi_v = eval_Phi_cvx(g, q)["R"]
            base_1d = max(1.0 - g * q, g - 1.0) ** 2
            sep = phi_v - base_1d
            min_sep_strict = min(min_sep_strict, sep)
            assert sep > 0.0, f"Strict separation failed at q={q}, g={g}: sep={sep}"

        # Sample on [gc, 2 - q)
        above_gs = [gc, gc + 0.01 * (2.0 - q - gc), 0.5 * (gc + 2.0 - q), 2.0 - q - 0.01 * (1.0 - q)]
        for g in above_gs:
            phi_v = eval_Phi_cvx(g, q)["R"]
            ex = phi_v - (g - 1.0) ** 2
            max_above_crit_excess = max(max_above_crit_excess, ex)
            assert abs(ex) <= 1e-12, f"Collapse failed at q={q}, g={g}: ex={ex}"

    print(
        f"  [5B] Global separation & collapse: min_strict_sep={min_sep_strict:+.3e} > 0, "
        f"max_above_crit_excess={max_above_crit_excess:+.3e}",
        flush=True,
    )
    return {
        "passed": True,
        "n_sandwich": n_sandwich,
        "max_lb_viol": max_lb_viol,
        "max_ub_viol": max_ub_viol,
        "max_rem_ratio": max_rem_ratio,
        "min_sep_strict": min_sep_strict,
        "max_above_crit_excess": max_above_crit_excess,
    }


# =============================================================================
# SUITE 6: ADVERSARIAL d = 2, 3, 4 CONVEX MOREAU ENVELOPE ATTACKS
# =============================================================================

def run_suite6_high_d_attack():
    print("\n" + "=" * 88, flush=True)
    print("[SUITE 6] ADVERSARIAL d = 2, 3, 4 CONVEX q-PL FUNCTIONS vs ALL-d UPPER BOUND Phi^{CVX}", flush=True)
    print("=" * 88, flush=True)

    # Construct valid convex q-PL functions in d = 2, 3, 4 via finite-point convex potentials:
    #   psi(v) = min { sum_i lam_i P_i : v = sum_i lam_i V_i, lam >= 0, sum lam_i = 1 }
    # Wait: by convex hull of epigraph of {(V_i, P_i)} with V_0 = 0, P_0 = 0, and chain
    #   P_k - P_{k-1} >= sqrt(2*qt*P_k) * ||V_k - V_{k-1}||_2  (k = 1..M),
    # ANY convex combination v = sum lam_i V_i has a descent direction toward V_{i-1} giving global qt-PL!
    # Wait: let's verify that carefully!
    # At any v = sum lam_i V_i with g in partial psi(v), for every i: P_i - psi(v) >= <g, V_i - v>.
    # Better yet: let's verify the discrete PL chain theorem directly!
    # If V_0 = 0, P_0 = 0, and for every k >= 1 there exists j < k with (P_k - P_j) >= sqrt(2*qt*P_k)*||V_k - V_j||_2:
    # Wait — for ANY g in R^d with h(g) := max_k (<V_k, g> - P_k):
    # Suppose g attains max at k* (i.e. <V_{k*}, g> - P_{k*} = h(g)).
    # Then for EVERY j, <V_j, g> - P_j <= <V_{k*}, g> - P_{k*} => <V_{k*} - V_j, g> >= P_{k*} - P_j!
    # By Cauchy-Schwarz, ||g||_2 >= (P_{k*} - P_j) / ||V_{k*} - V_j||_2 >= sqrt(2*qt*P_{k*})!!
    # AND for ANY v in partial h(g), v = sum_{k in A(g)} lam_k V_k and psi(v) = sum_{k in A(g)} lam_k P_k,
    # where A(g) = argmax_k (<V_k, g> - P_k). Since ||g||_2^2 >= 2*qt*P_k for EVERY k in A(g),
    # taking the convex combination gives ||g||_2^2 >= 2*qt * sum lam_k P_k = 2*qt * psi(v)!!
    # THAT PROVES 100% RIGOROUSLY THAT EVERY SUCH TREE/CHAIN IN ANY DIMENSION d >= 1 IS GLOBALLY IN F_q^{PL,cvx}(R^d)!!

    rng = np.random.default_rng(202699)
    max_excess_over_Phi = -1e9
    n_attacks = 0

    for q, gamma in [(0.5, 1.15), (0.5, 4.0 / 3.0), (0.5, 1.40), (0.5, 1.45), (0.25, 1.35), (0.25, 1.60), (0.75, 1.05)]:
        qt = q / (1.0 - q)
        phi_ub = eval_Phi_cvx(gamma, q)["R"]
        for dim in (2, 3, 4):
            for trial in range(45):
                n_attacks += 1
                M = 35
                V = np.zeros((M + 1, dim))
                P = np.zeros(M + 1)
                # Build random tree / spiral / multi-branch 3D/4D point cloud satisfying exact tree PL recurrence!
                branch_mode = trial % 3
                for k in range(1, M + 1):
                    if branch_mode == 0:
                        parent = k - 1  # single 3D/4D spiral chain
                    elif branch_mode == 1:
                        parent = max(0, k - 1 - int(rng.integers(0, min(4, k))))  # branching tree
                    else:
                        parent = (k - 1) // 2  # binary tree
                    step = rng.normal(size=dim)
                    # Bias x_1 upward to create strong gradient at tip
                    step[0] += rng.uniform(0.1, 1.5)
                    step = step / (np.linalg.norm(step) + 1e-12) * rng.uniform(0.02, 0.15)
                    V[k] = V[parent] + step
                    ds = float(np.linalg.norm(step))
                    # Solve P_k - P_parent = sqrt(2*qt*P_k) * ds => sqrt(P_k) = sqrt(qt/2)*ds + sqrt((qt/2)*ds^2 + P_parent)
                    s_next = math.sqrt(0.5 * qt) * ds + math.sqrt(0.5 * qt * ds * ds + P[parent])
                    P[k] = s_next * s_next

                # Pick arbitrary random gradient g0 in R^d (and/or biased along e_1),
                # and set k_start = argmax_j (<V_j, g0> - P_j): this AUTOMATICALLY guarantees
                # g0 in partial psi(V[k_start]) for EVERY g0 in R^d!
                g0 = rng.normal(size=dim) * rng.uniform(0.2, 3.0)
                if trial % 2 == 0:
                    g0[0] += rng.uniform(0.5, 4.0)
                h_vals = V @ g0 - P
                k_start = int(np.argmax(h_vals))
                if P[k_start] + 0.5 * float(np.dot(g0, g0)) <= 1e-10:
                    continue
                assert h_vals[k_start] >= float(np.max(h_vals)) - 1e-12

                x0 = V[k_start] + g0
                f0 = P[k_start] + 0.5 * float(np.dot(g0, g0))
                x1 = x0 - gamma * g0

                # Exact dual evaluation: f(x1) = max_g (<x1, g> - 0.5*||g||^2 - max_j (<V_j, g> - P_j))
                # Equivalently primal: f(x1) = min_{lam in Delta} ( sum lam_j P_j + 0.5*||x1 - sum lam_j V_j||^2 )
                # Solve via projected gradient / L-BFGS-B on dual or primal simplex (use exact dual Nelder-Mead + primal upper!)
                # Wait: primal gives an UPPER bound, dual gives a LOWER bound! For attacking Phi_ub, dual lower bound
                # is ALREADY exact if maximized, and we can optimize dual accurately via Powell/BFGS!
                def neg_dual(g_vec):
                    return -(float(np.dot(x1, g_vec)) - 0.5 * float(np.dot(g_vec, g_vec)) - float(np.max(V @ g_vec - P)))
                best_f1 = -1e18
                for g_init in (np.zeros(dim), g0 * (1.0 - gamma), x1 - V[0], x1 - V[k_start]):
                    res = minimize(neg_dual, g_init, method="Powell", options={"xtol": 1e-11, "ftol": 1e-13, "maxiter": 600})
                    if -res.fun > best_f1:
                        best_f1 = -float(res.fun)
                ratio = best_f1 / f0
                max_excess_over_Phi = max(max_excess_over_Phi, ratio - phi_ub)

    print(
        f"  {n_attacks} adversarial d=2,3,4 convex q-PL attacks: max(ratio - Phi^{{CVX}}) = {max_excess_over_Phi:+.4e}",
        flush=True,
    )
    assert max_excess_over_Phi <= 1e-9, f"Attack exceeded Phi^CVX: {max_excess_over_Phi}"
    return {"passed": True, "n_attacks": n_attacks, "max_excess": max_excess_over_Phi}


# =============================================================================
# SUITE 7: CONTINUITY OF R^{CVX}(gamma, q, L) ACROSS BRANCH TRANSITION & ENDPOINTS
# =============================================================================

def run_suite7_continuity():
    print("\n" + "=" * 88, flush=True)
    print("[SUITE 7] CONTINUITY OF R^{CVX}(gamma, q, L) ACROSS BRANCH A/B, L->0+, AND L=1/qt", flush=True)
    print("=" * 88, flush=True)
    max_jump = 0.0
    max_L0_err = 0.0
    n_transitions = 0

    for q, gamma in [(0.5, 1.12), (0.5, 1.25), (0.25, 1.30), (0.75, 1.05), (0.10, 1.50)]:
        qt = q / (1.0 - q)
        Lmax = 1.0 / qt
        # Dense scan to find Branch A <-> Branch B transition
        Ls = np.linspace(1e-7 * Lmax, Lmax, 400)
        infos = [eval_E_exact_cvx(gamma, q, float(Lv)) for Lv in Ls]
        # Check L -> 0+ limit
        R_tiny = eval_E_exact_cvx(gamma, q, 1e-7 * Lmax)["R"]
        max_L0_err = max(max_L0_err, abs(R_tiny - (gamma - 1.0) ** 2))
        # Check continuity at every step and zoom into branch transitions
        for i in range(len(Ls) - 1):
            if infos[i]["branch"] != infos[i + 1]["branch"]:
                n_transitions += 1
                # Bisect exact transition L_tr
                lo, hi = float(Ls[i]), float(Ls[i + 1])
                b_lo = infos[i]["branch"]
                for _ in range(45):
                    mid = 0.5 * (lo + hi)
                    if eval_E_exact_cvx(gamma, q, mid)["branch"] == b_lo:
                        lo = mid
                    else:
                        hi = mid
                R_lo = eval_E_exact_cvx(gamma, q, lo)["R"]
                R_hi = eval_E_exact_cvx(gamma, q, hi)["R"]
                jump = abs(R_hi - R_lo)
                max_jump = max(max_jump, jump)
        # Check left continuity at exact L = 1/qt
        R_end = eval_E_exact_cvx(gamma, q, Lmax)["R"]
        R_near = eval_E_exact_cvx(gamma, q, Lmax * (1.0 - 1e-10))["R"]
        max_jump = max(max_jump, abs(R_end - R_near))

    print(
        f"  Transitions checked: {n_transitions}, max_transition/endpoint_jump={max_jump:.2e}, "
        f"max_L0_err={max_L0_err:.2e}",
        flush=True,
    )
    assert n_transitions >= 3 and max_jump <= 1e-8 and max_L0_err <= 1e-9
    return {"passed": True, "n_transitions": n_transitions, "max_jump": max_jump, "max_L0_err": max_L0_err}


if __name__ == "__main__":
    t0 = time.time()
    results = {}
    results["suite1"] = run_suite1_sympy()
    results["suite2"] = run_suite2_mpmath_part1()
    results["suite3"] = run_suite3_part2()
    results["suite4"] = run_suite4_extremizer_audit()
    results["suite5"] = run_suite5_part4()
    results["suite6"] = run_suite6_high_d_attack()
    results["suite7"] = run_suite7_continuity()
    elapsed = time.time() - t0
    print("\n" + "=" * 88, flush=True)
    print(f"ALL 7 SUITES PASSED SUCCESSFULLY IN {elapsed:.2f}s!", flush=True)
    print("=" * 88, flush=True)

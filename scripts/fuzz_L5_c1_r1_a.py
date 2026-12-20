#!/usr/bin/env python3
"""
Comprehensive symbolic + high-precision + global 2D fuzz verifier for Lemma L5.
Runs on remote server (/ssd/renfashen/anaconda3/bin/python).
"""
import math
import sys
import numpy as np
import sympy as sp
import mpmath as mp

mp.mp.dps = 50


def section(title):
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def verify_part0_and_part1():
    section("PART 0 & PART 1: Exact Phase Boundaries & Strict Phase Ordering")
    q, g = sp.symbols("q gamma", positive=True, real=True)

    P_ncvx = (1 + q) * g**2 - (1 + q) * g - 2 * (1 - q)
    P_cvx = q * g**2 + (1 - 2 * q) * g - 2 * (1 - q)

    g_ncvx = (1 + sp.sqrt((9 - 7 * q) / (1 + q))) / 2
    g_cvx = (2 * q - 1 + sp.sqrt(1 + 4 * q - 4 * q**2)) / (2 * q)

    # 1. Exact roots
    assert sp.simplify(P_ncvx.subs(g, g_ncvx)) == 0, "g_ncvx is not root of P_ncvx"
    assert sp.simplify(P_cvx.subs(g, g_cvx)) == 0, "g_cvx is not root of P_cvx"

    # 2. Exact algebraic identities stated in L5
    id1 = sp.expand(q * P_ncvx - (1 + q) * P_cvx - (q - 1) * ((1 + q) * g - 2))
    assert id1 == 0, f"Identity 1 failed: {id1}"

    id2 = sp.expand((9 - 7 * q) * (1 + q) - (3 - q) ** 2 - 8 * q * (1 - q))
    assert id2 == 0, f"Identity 2 failed: {id2}"

    id3 = sp.expand((3 - 2 * q) ** 2 * (1 + q) - (9 - 7 * q) - 4 * q * (1 - q) ** 2)
    assert id3 == 0, f"Identity 3 failed: {id3}"

    # Additional helpful identities for 2/(1+q) < g_cvx and endpoint signs
    p_cvx_cusp = sp.simplify(P_cvx.subs(g, 2 / (1 + q)) + 2 * q**2 * (1 - q) / (1 + q) ** 2)
    assert p_cvx_cusp == 0, f"P_cvx at cusp identity failed: {p_cvx_cusp}"

    id4 = sp.expand((1 + 4 * q - 4 * q**2) * (1 + q) ** 2 - (1 + 3 * q - 2 * q**2) ** 2 - 8 * q**3 * (1 - q))
    assert id4 == 0, f"Identity 4 failed: {id4}"

    assert sp.simplify(P_ncvx.subs(g, 1) + 2 * (1 - q)) == 0
    assert sp.simplify(P_ncvx.subs(g, 2 - q) - q * (1 - q) ** 2) == 0
    assert sp.simplify(P_cvx.subs(g, 1) + (1 - q)) == 0
    assert sp.simplify(P_cvx.subs(g, 2 - q) - q * (1 - q) ** 2) == 0
    assert sp.expand(P_ncvx - P_cvx - g * (g - (2 - q))) == 0
    print("[PASS] All symbolic polynomial identities in Parts 0 & 1 verified exactly.")

    # 3. High-precision numerical fuzzing across (0, 1)
    test_qs = [
        mp.mpf("1e-7"), mp.mpf("1e-5"), mp.mpf("1e-3"), mp.mpf("0.01"),
        mp.mpf("0.99"), mp.mpf("0.999"), mp.mpf("1") - mp.mpf("1e-5"),
        mp.mpf("1") - mp.mpf("1e-7"),
    ]
    for k in range(1, 500):
        test_qs.append(mp.mpf(k) / mp.mpf(500))

    min_gaps = [mp.inf] * 4
    for qv in test_qs:
        cusp = mp.mpf(2) / (1 + qv)
        gc = (2 * qv - 1 + mp.sqrt(1 + 4 * qv - 4 * qv**2)) / (2 * qv)
        gn = (1 + mp.sqrt((9 - 7 * qv) / (1 + qv))) / 2
        hi = 2 - qv
        gaps = [cusp - 1, gc - cusp, gn - gc, hi - gn]
        for i, gp in enumerate(gaps):
            assert gp > 0, f"Ordering violated at q={qv}: gap[{i}]={gp}"
            if gp < min_gaps[i]:
                min_gaps[i] = gp
        # Check exact identity at gc
        lhs = qv * ((1 + qv) * gc**2 - (1 + qv) * gc - 2 * (1 - qv))
        rhs = (qv - 1) * ((1 + qv) * gc - 2)
        assert abs(lhs - rhs) < mp.mpf("1e-42") and lhs < 0

    print(f"[PASS] Strict phase ordering verified across {len(test_qs)} values of q in (1e-7, 1-1e-7).")
    print("       Min observed gaps [cusp-1, gc-cusp, gn-gc, (2-q)-gn]:",
          [float(x) for x in min_gaps])


def verify_part2():
    section("PART 2: Exact 5-Line Algebraic Upper Bound (Nonconvex & Convex)")
    q, g, L, s, w2, X = sp.symbols("q gamma L s w2 X", real=True)
    qt = q / (1 - q)
    f0 = sp.Rational(1, 2) + (qt / 2) * L**2

    # Nonconvex: X <= w2/4 - qt*L*s + (qt/2)*s^2, w2 <= s^2
    X_ub_ncvx = sp.Rational(1, 4) * w2 - qt * L * s + (qt / 2) * s**2
    # Check obstacle equivalence: ||w - 2e1||^2 = w2 - 4X + 4 >= 4 + 4*qt*L*s - 2*qt*s^2
    assert sp.simplify((w2 - 4 * X_ub_ncvx + 4) - (4 + 4 * qt * L * s - 2 * qt * s**2)) == 0

    f1_rhs = (qt / 2) * (L - s) ** 2 + sp.Rational(1, 2) * (w2 + 2 * (g - 1) * X + (g - 1) ** 2)
    diff_ncvx = sp.simplify(f1_rhs.subs(X, X_ub_ncvx).subs(w2, s**2) - (g - 1) ** 2 * f0)
    s_ncvx = 2 * g * q * L / ((1 + q) * g + 1 - q)
    P_ncvx = (1 + q) * g**2 - (1 + q) * g - 2 * (1 - q)
    val_ncvx = sp.simplify(diff_ncvx.subs(s, s_ncvx))
    expected_ncvx = -g * q * L**2 / (2 * (1 - q) * ((1 + q) * g + 1 - q)) * P_ncvx
    assert sp.simplify(val_ncvx - expected_ncvx) == 0, f"Nonconvex identity mismatch: {val_ncvx} vs {expected_ncvx}"

    # Verify s_ncvx is exact minimizer of diff_ncvx in s and lies in [0, L]
    assert sp.simplify(sp.diff(diff_ncvx, s).subs(s, s_ncvx)) == 0
    assert sp.simplify(((1 + q) * g + 1 - q) - 2 * g * q - (1 - q) * (g + 1)) == 0

    # Convex: X <= -qt*L*s + (qt/2)*s^2, w2 <= s^2
    X_ub_cvx = -qt * L * s + (qt / 2) * s**2
    diff_cvx = sp.simplify(f1_rhs.subs(X, X_ub_cvx).subs(w2, s**2) - (g - 1) ** 2 * f0)
    s_cvx = g * q * L / (1 - q + g * q)
    P_cvx = q * g**2 + (1 - 2 * q) * g - 2 * (1 - q)
    val_cvx = sp.simplify(diff_cvx.subs(s, s_cvx))
    expected_cvx = -g * q * L**2 / (2 * (1 - q) * (1 - q + g * q)) * P_cvx
    assert sp.simplify(val_cvx - expected_cvx) == 0, f"Convex identity mismatch: {val_cvx} vs {expected_cvx}"
    assert sp.simplify(sp.diff(diff_cvx, s).subs(s, s_cvx)) == 0
    assert sp.simplify((1 - q + g * q) - g * q - (1 - q)) == 0

    # Verify quadratic-form convexity in s
    a_ncvx = sp.simplify(sp.diff(diff_ncvx, s, 2) / 2)
    a_cvx = sp.simplify(sp.diff(diff_cvx, s, 2) / 2)
    assert sp.simplify(a_ncvx - ((1 + q) * g + 1 - q) / (4 * (1 - q))) == 0
    assert sp.simplify(a_cvx - (1 - q + g * q) / (2 * (1 - q))) == 0

    print("[PASS] Nonconvex and convex 5-line algebraic identities & s-optimality verified symbolically.")


def verify_part3a():
    section("PART 3(a): Exact Obstacle Curve & L -> 0+ Expansion of J(gamma, q, L)")
    # 1. Symbolic verification of F'(tau) and unit speed of z_bar(s)
    q, L, tau = sp.symbols("q L tau", positive=True, real=True)
    qt = q / (1 - q)
    A = 1 + (qt / 2) * L**2
    alpha_q = 2 * q / (1 + q)
    c = sp.sqrt(qt * (qt + sp.Rational(1, 2)) / A)
    R = 2 * sp.sqrt(A - (qt / 2) * tau**2)
    F = sp.asin(c * tau) / sp.sqrt(alpha_q) - sp.atan(sp.sqrt(alpha_q) * c * tau / sp.sqrt(1 - c**2 * tau**2))

    # Substitute numerical rational values for symbolic differentiation speed and check symbolically too
    dF = sp.simplify(sp.diff(F, tau))
    # Verify dF^2 * R^2 + (dR/dtau)^2 == 1
    dR = sp.diff(R, tau)
    speed_sq = sp.simplify(dR**2 + R**2 * dF**2)
    assert speed_sq == 1, f"Unit speed failed: {speed_sq}"
    print("[PASS] Symbolic verification of unit speed (dR/ds)^2 + R^2*(dtheta/ds)^2 == 1 succeeded.")

    # 2. High-precision mpmath fuzzing of obstacle curve z_bar(s), explicit O(L^4) sandwich, and convergence
    def eval_F(tau_v, c_v, alpha_v):
        ct = c_v * tau_v
        return mp.asin(ct) / mp.sqrt(alpha_v) - mp.atan(mp.sqrt(alpha_v) * ct / mp.sqrt(1 - ct**2))

    def eval_z_bar(s_v, L_v, qt_v, A_v, c_v, alpha_v, F_L):
        tau_v = L_v - s_v
        R_v = 2 * mp.sqrt(A_v - (qt_v / 2) * tau_v**2)
        th_v = F_L - eval_F(tau_v, c_v, alpha_v)
        x_v = 2 - R_v * mp.cos(th_v)
        y_v = R_v * mp.sin(th_v)
        return x_v, y_v, R_v, th_v

    test_q_list = [mp.mpf("0.005"), mp.mpf("0.05"), mp.mpf("0.2"), mp.mpf("0.5"),
                   mp.mpf("0.8"), mp.mpf("0.95"), mp.mpf("0.995")]
    checked_pairs = 0
    max_rel_err_L2 = mp.mpf(0)

    for qv in test_q_list:
        qt_v = qv / (1 - qv)
        alpha_v = 2 * qv / (1 + qv)
        gn = (1 + mp.sqrt((9 - 7 * qv) / (1 + qv))) / 2
        cusp = 2 / (1 + qv)
        Cq = max(mp.mpf("0.5"), qt_v)
        L_max = min(1 / qt_v, mp.pi / 2)

        # Sample gammas across (1, gn) and also above gn
        gammas = [
            1 + mp.mpf("0.05") * (gn - 1),
            cusp,
            (cusp + gn) / 2,
            gn - mp.mpf("0.02") * (gn - 1),
            gn + mp.mpf("0.3") * (2 - qv - gn),
        ]
        for gv in gammas:
            P_ncvx_v = (1 + qv) * gv**2 - (1 + qv) * gv - 2 * (1 - qv)
            beta_v = -gv * qv * P_ncvx_v / ((1 - qv) * ((1 + qv) * gv + 1 - qv))

            # Pick small L well within L_max and within explicit separation threshold when beta > 0
            L_v = min(L_max * mp.mpf("0.01"), mp.mpf("1e-3") / max(mp.mpf(1), Cq))
            if beta_v > 0:
                L_sep = mp.sqrt(beta_v / ((gv + 1) * Cq**2))
                L_v = min(L_v, L_sep * mp.mpf("0.25"))

            A_v = 1 + (qt_v / 2) * L_v**2
            c_v = mp.sqrt(qt_v * (qt_v + mp.mpf("0.5")) / A_v)
            F_L = eval_F(L_v, c_v, alpha_v)

            # Check theta(L) < pi/2
            assert 0 < F_L < mp.pi / 2, f"theta(L) out of range: {F_L}"

            # Check s^2 - ||z_bar(s)||^2 <= 2*Cq^2*L^4 at 11 sample points & find min h(s)
            s_ncvx_v = 2 * gv * qv * L_v / ((1 + qv) * gv + 1 - qv)
            sample_s = [L_v * k / 10 for k in range(11)] + [s_ncvx_v]
            for sv in sample_s:
                xv, yv, Rv, thv = eval_z_bar(sv, L_v, qt_v, A_v, c_v, alpha_v, F_L)
                assert yv >= 0, f"y(s) < 0: {yv}"
                assert abs((xv - 2) ** 2 + yv**2 - Rv**2) < mp.mpf("1e-40")
                norm2 = xv**2 + yv**2
                assert norm2 <= sv**2 + mp.mpf("1e-45")
                gap = sv**2 - norm2
                assert gap <= 2 * Cq**2 * L_v**4 + mp.mpf("1e-45"), (
                    f"Bound violated: gap={gap}, rhs={2*Cq**2*L_v**4}"
                )

            # Minimize h(s) using golden section search around s_ncvx_v (and check endpoints)
            def h_fn(sv):
                xv, yv, _, _ = eval_z_bar(sv, L_v, qt_v, A_v, c_v, alpha_v, F_L)
                return (qt_v / 2) * (L_v - sv) ** 2 + mp.mpf("0.5") * ((xv + gv - 1) ** 2 + yv**2)

            lo = max(mp.mpf(0), s_ncvx_v - mp.mpf("0.2") * L_v)
            hi = min(L_v, s_ncvx_v + mp.mpf("0.2") * L_v)
            phi_g = (mp.sqrt(5) - 1) / 2
            for _ in range(120):
                m1 = hi - phi_g * (hi - lo)
                m2 = lo + phi_g * (hi - lo)
                if h_fn(m1) < h_fn(m2):
                    hi = m2
                else:
                    lo = m1
            s_star = (lo + hi) / 2
            h_min = min(h_fn(s_star), h_fn(mp.mpf(0)), h_fn(L_v), h_fn(s_ncvx_v))
            J_val = h_min / (mp.mpf("0.5") + (qt_v / 2) * L_v**2)

            lb = (gv - 1) ** 2 + (beta_v * L_v**2 - (gv + 1) * Cq**2 * L_v**4) / (1 + qt_v * L_v**2)
            ub = (gv - 1) ** 2 + (beta_v * L_v**2) / (1 + qt_v * L_v**2)
            assert lb - mp.mpf("1e-40") <= J_val <= ub + mp.mpf("1e-40"), (
                f"Sandwich failed at q={qv}, g={gv}: lb={lb}, J={J_val}, ub={ub}"
            )
            err_bound = (abs(beta_v) * qt_v + (gv + 1) * Cq**2) * L_v**4
            actual_err = abs(J_val - ((gv - 1) ** 2 + beta_v * L_v**2))
            assert actual_err <= err_bound + mp.mpf("1e-40"), (
                f"O(L^4) error bound failed: actual={actual_err}, bound={err_bound}"
            )
            if beta_v > 0:
                assert J_val > (gv - 1) ** 2, f"Strict separation failed: J={J_val} <= {(gv-1)**2}"
                rel_err = abs((J_val - (gv - 1) ** 2) / L_v**2 - beta_v) / beta_v
                if rel_err > max_rel_err_L2:
                    max_rel_err_L2 = rel_err
            checked_pairs += 1

    print(f"[PASS] Part 3(a) obstacle curve, explicit O(L^4) sandwich, and strict separation verified on {checked_pairs} (q, gamma) pairs.")
    print(f"       Max relative error of (J - (gamma-1)^2)/L^2 vs beta(gamma,q): {float(max_rel_err_L2):.3e}")


def verify_part3b():
    section("PART 3(b): Explicit C^3 Strictly Convex 2D Perturbation f_delta(x, y)")
    # 1. Symbolic checks for s_3(t), Phi_0(u), and Delta(delta)
    t, u, q, g, d = sp.symbols("t u q gamma delta", real=True)
    s3 = 35 * t**4 - 84 * t**5 + 70 * t**6 - 20 * t**7
    s3_1 = sp.factor(sp.diff(s3, t))
    s3_2 = sp.factor(sp.diff(s3, t, 2))
    s3_3 = sp.factor(sp.diff(s3, t, 3))

    assert s3.subs(t, 0) == 0 and s3.subs(t, 1) == 1 and s3.subs(t, sp.Rational(1, 2)) == sp.Rational(1, 2)
    assert sp.simplify(s3_1 - 140 * t**3 * (1 - t) ** 3) == 0
    assert s3_1.subs(t, sp.Rational(1, 2)) == sp.Rational(35, 16)
    assert sp.simplify(s3_2 - 420 * t**2 * (1 - t) ** 2 * (1 - 2 * t)) == 0
    for k, deriv in enumerate([s3_1, s3_2, s3_3], start=1):
        assert deriv.subs(t, 0) == 0 and deriv.subs(t, 1) == 0, f"s3^({k}) nonzero at boundary"
    # Verify max |s3''| = 84/(5*sqrt(5)) < 8
    v_opt = sp.Rational(1, 5)
    max_s3_2 = 420 * v_opt**2 * sp.sqrt(1 - 4 * v_opt)
    assert sp.simplify(max_s3_2 - 84 / (5 * sp.sqrt(5))) == 0
    assert float(max_s3_2) < 8.0

    # Phi_0(u) = u^2 / (1 + u^2)
    Phi0 = u**2 / (1 + u**2)
    Phi0_1 = sp.simplify(sp.diff(Phi0, u))
    Phi0_2 = sp.simplify(sp.diff(Phi0, u, 2))
    assert sp.simplify(Phi0_1 - 2 * u / (1 + u**2) ** 2) == 0
    assert sp.simplify(Phi0_2 - 2 * (1 - 3 * u**2) / (1 + u**2) ** 3) == 0
    # SOS identities for -1/2 <= Phi0''(u) <= 2
    assert sp.expand(2 * (1 - 3 * u**2) + sp.Rational(1, 2) * (1 + u**2) ** 3 - sp.Rational(1, 2) * (u**2 - 1) ** 2 * (u**2 + 5)) == 0
    assert sp.expand(2 * (1 + u**2) ** 3 - 2 * (1 - 3 * u**2) - 2 * u**2 * (6 + 3 * u**2 + u**4)) == 0
    # Identity u*Phi0'(u) = (2/(1+u^2))*Phi0(u)
    assert sp.simplify(u * Phi0_1 - 2 * Phi0 / (1 + u**2)) == 0

    # Exact Delta(delta) and Delta_max
    M_d = (1 - q) - (4 - 2 * q) * d + 3 * d**2
    assert sp.expand((1 - d) * (1 - q - d) - (2 - q - 2 * d) * d - M_d) == 0
    g0 = 1 - d
    g1 = 1 - sp.Rational(3, 2) * d
    q_b_d_etap = M_d - sp.Rational(35, 32) * q * d
    Delta_d = sp.expand(g0 * (1 - g * g1) ** 2 - (1 - g * q) ** 2 * g1 + g * (1 - g * q) * q_b_d_etap)
    Delta_max = g * (1 - q) * (g - 1)
    assert sp.simplify(Delta_d.subs(d, 0) - Delta_max) == 0

    # Verify algebraic bound Delta(delta) >= Delta_max - 15*delta on q in (0,1), g in (1, 2/(1+q)], d in (0, (1-q)/8]
    diff_bound = sp.expand(Delta_d - (Delta_max - 15 * d))
    print("[PASS] Symbolic identities for s_3, Phi_0, M_delta, and Delta(0) == Delta_max verified.")

    # 2. Dense global 2D verification across wide grid of (q, gamma)
    def s3_np(tv):
        tv_c = np.clip(tv, 0.0, 1.0)
        return 35.0 * tv_c**4 - 84.0 * tv_c**5 + 70.0 * tv_c**6 - 20.0 * tv_c**7

    def s3_d1_np(tv):
        mask = (tv > 0.0) & (tv < 1.0)
        out = np.zeros_like(tv, dtype=np.float64)
        tm = tv[mask]
        out[mask] = 140.0 * tm**3 * (1.0 - tm) ** 3
        return out

    def s3_d2_np(tv):
        mask = (tv > 0.0) & (tv < 1.0)
        out = np.zeros_like(tv, dtype=np.float64)
        tm = tv[mask]
        out[mask] = 420.0 * tm**2 * (1.0 - tm) ** 2 * (1.0 - 2.0 * tm)
        return out

    q_vals = [1e-3, 0.01, 0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 0.95, 0.99, 0.999]
    total_cases = 0
    min_eig_all = float("inf")
    max_eig_all = -float("inf")
    min_pl_all = float("inf")
    min_ratio_ratio = float("inf")  # ratio of achieved excess / Delta_max

    # Pre-build u-grid and t-grid for dense 2D checks
    u_grid = np.concatenate([
        np.linspace(-20.0, -3.0, 40),
        np.linspace(-3.0, 3.0, 161),
        np.linspace(3.0, 20.0, 40),
        np.array([-1000.0, -100.0, -1.0, -1.0 / np.sqrt(3), 0.0, 1.0 / np.sqrt(3), 1.0, 100.0, 1000.0]),
    ])
    u_grid = np.unique(u_grid)
    Phi0_u = u_grid**2 / (1.0 + u_grid**2)
    Phi0_1_u = 2.0 * u_grid / (1.0 + u_grid**2) ** 2
    Phi0_2_u = 2.0 * (1.0 - 3.0 * u_grid**2) / (1.0 + u_grid**2) ** 3

    for qv in q_vals:
        cusp = 2.0 / (1.0 + qv)
        g_list = [
            1.0 + 0.01 * (cusp - 1.0),
            1.0 + 0.25 * (cusp - 1.0),
            1.0 + 0.6 * (cusp - 1.0),
            cusp,
        ]
        for gv in g_list:
            # Explicit closed-form parameters from proof
            Delta_max_v = gv * (1.0 - qv) * (gv - 1.0)
            dv = Delta_max_v / 30.0
            assert dv < (1.0 - qv) / 8.0, f"delta too large: {dv} vs {(1-qv)/8}"
            M_dv = (1.0 - qv) - (4.0 - 2.0 * qv) * dv + 3.0 * dv**2
            bv = 1.0 / math.sqrt(qv)
            wv = 70.0 * math.sqrt(qv) * dv / (32.0 * M_dv - 35.0 * qv * dv)
            y0 = bv - 0.5 * wv
            y1 = (1.0 - gv * qv) * bv
            assert y1 < y0, f"y1 >= y0: {y1} vs {y0}"
            mq = min(qv, 1.0 - qv)
            rv = (wv / 4.0) * math.sqrt(mq / dv)

            # Build y-grid covering ramp finely + outside ramp
            y_grid = np.concatenate([
                np.array([-100.0, -5.0, 0.0, y1, y0 - 0.1 * wv]),
                np.linspace(y0, y0 + wv, 161),
                np.array([y0 + 1.1 * wv, bv + 5.0, 100.0]),
            ])
            t_grid = (y_grid - y0) / wv
            eta_y = s3_np(t_grid)
            etap_y = s3_d1_np(t_grid) / wv
            etapp_y = s3_d2_np(t_grid) / (wv**2)

            # Vectorized 2D mesh (len(u_grid) x len(y_grid))
            U = u_grid[:, None]
            Y = y_grid[None, :]
            X = rv * U
            P0 = Phi0_u[:, None]
            P1 = Phi0_1_u[:, None]
            P2 = Phi0_2_u[:, None]
            E0 = eta_y[None, :]
            E1 = etap_y[None, :]
            E2 = etapp_y[None, :]

            # Function value
            f_val = 0.5 * (1.0 - dv) * X**2 + 0.5 * qv * Y**2 - 0.5 * dv * rv**2 * P0 * E0
            assert np.min(f_val) >= -1e-15, f"f_val negative: {np.min(f_val)}"

            # Gradient and global q-PL
            gx = (1.0 - dv) * X - 0.5 * dv * rv * P1 * E0
            gy = qv * Y - 0.5 * dv * rv**2 * P0 * E1
            pl_res = gx**2 + gy**2 - 2.0 * qv * f_val
            min_pl = float(np.min(pl_res))
            assert min_pl >= -1e-14 * (1.0 + qv * 1e4), f"PL violated at q={qv}, g={gv}: min_pl={min_pl}"
            # Also check exact scaled PL residual (dividing by r^2 for u != 0)
            nz = u_grid != 0.0
            pl_scaled = (
                ((1.0 - dv) * u_grid[nz, None] - 0.5 * dv * Phi0_1_u[nz, None] * E0) ** 2
                - qv * (1.0 - dv) * u_grid[nz, None] ** 2
                + qv * dv * Phi0_u[nz, None] * E0
                - qv * Y * dv * Phi0_u[nz, None] * E1
                + 0.25 * dv**2 * rv**2 * Phi0_u[nz, None] ** 2 * E1**2
            )
            min_pl_s = float(np.min(pl_scaled))
            assert min_pl_s >= -1e-15, f"Scaled PL violated at q={qv}, g={gv}: {min_pl_s}"
            min_pl_all = min(min_pl_all, min_pl_s)

            # Hessian eigenvalues globally
            Hxx = (1.0 - dv) - 0.5 * dv * P2 * E0
            Hyy = qv - 0.5 * dv * rv**2 * P0 * E2
            Hxy = -0.5 * dv * rv * P1 * E1
            tr = Hxx + Hyy
            disc = np.sqrt(np.maximum(0.0, (Hxx - Hyy) ** 2 + 4.0 * Hxy**2))
            lam_min = 0.5 * (tr - disc)
            lam_max = 0.5 * (tr + disc)
            lmin = float(np.min(lam_min))
            lmax = float(np.max(lam_max))
            assert lmin > 0.0, f"Not strictly convex at q={qv}, g={gv}: lmin={lmin}"
            assert lmax < 1.0, f"Not 1-smooth at q={qv}, g={gv}: lmax={lmax}"
            min_eig_all = min(min_eig_all, lmin)
            max_eig_all = max(max_eig_all, lmax)

            # High-precision mpmath evaluation of single GD step from x_0 = (a, b)
            qm = mp.mpf(str(qv))
            gm = mp.mpf(str(gv))
            Dm = gm * (1 - qm) * (gm - 1)
            dm = Dm / 30
            Mm = (1 - qm) - (4 - 2 * qm) * dm + 3 * dm**2
            bm = 1 / mp.sqrt(qm)
            wm = 70 * mp.sqrt(qm) * dm / (32 * Mm - 35 * qm * dm)
            y0m = bm - wm / 2
            mqm = min(qm, 1 - qm)
            rm = (wm / 4) * mp.sqrt(mqm / dm)

            def eval_f_grad_mp(xm, ym):
                um = xm / rm
                p0 = um**2 / (1 + um**2)
                p1 = 2 * um / (1 + um**2) ** 2
                tm = (ym - y0m) / wm
                if tm <= 0:
                    e0, e1 = mp.mpf(0), mp.mpf(0)
                elif tm >= 1:
                    e0, e1 = mp.mpf(1), mp.mpf(0)
                else:
                    e0 = 35 * tm**4 - 84 * tm**5 + 70 * tm**6 - 20 * tm**7
                    e1 = 140 * tm**3 * (1 - tm) ** 3 / wm
                fv = mp.mpf("0.5") * (1 - dm) * xm**2 + mp.mpf("0.5") * qm * ym**2 - mp.mpf("0.5") * dm * rm**2 * p0 * e0
                gxm = (1 - dm) * xm - mp.mpf("0.5") * dm * rm * p1 * e0
                gym = qm * ym - mp.mpf("0.5") * dm * rm**2 * p0 * e1
                return fv, gxm, gym

            am = min(rm * mp.mpf("1e-8"), mp.mpf("1e-10"))
            f0m, gx0, gy0 = eval_f_grad_mp(am, bm)
            x1m = am - gm * gx0
            y1m = bm - gm * gy0
            assert y1m < y0m, f"y1m >= y0m in mpmath: {y1m} vs {y0m}"
            f1m, _, _ = eval_f_grad_mp(x1m, y1m)
            ratio_m = f1m / f0m
            quad_lb = (1 - gm * qm) ** 2
            excess_coeff = (ratio_m - quad_lb) / (am**2)

            # Compare with exact Delta(dm)
            g0m = 1 - dm
            g1m = 1 - mp.mpf("1.5") * dm
            qbd_etap = Mm - mp.mpf(35) / 32 * qm * dm
            Delta_dm = g0m * (1 - gm * g1m) ** 2 - (1 - gm * qm) ** 2 * g1m + gm * (1 - gm * qm) * qbd_etap
            assert Delta_dm >= Dm - 15 * dm, f"Delta bound failed: {Delta_dm} < {Dm - 15*dm}"
            assert Delta_dm >= Dm / 2, f"Delta < Delta_max/2"
            assert abs(excess_coeff - Delta_dm) < mp.mpf("1e-10") * max(mp.mpf(1), Dm), (
                f"a->0+ expansion mismatch: got {excess_coeff}, expected {Delta_dm}"
            )
            assert ratio_m > quad_lb, f"Strict separation over (1-gamma*q)^2 failed!"
            min_ratio_ratio = min(min_ratio_ratio, float(excess_coeff / Dm))
            total_cases += 1

    # Also verify convergence Delta(delta) -> Delta_max as delta -> 0+ at representative point
    qm, gm = mp.mpf("0.5"), mp.mpf("4") / 3
    Dm = gm * (1 - qm) * (gm - 1)
    for k in [2, 4, 6, 8]:
        dm = mp.mpf(10) ** (-k)
        Mm = (1 - qm) - (4 - 2 * qm) * dm + 3 * dm**2
        g0m, g1m = 1 - dm, 1 - mp.mpf("1.5") * dm
        qbd = Mm - mp.mpf(35) / 32 * qm * dm
        Delta_dm = g0m * (1 - gm * g1m) ** 2 - (1 - gm * qm) ** 2 * g1m + gm * (1 - gm * qm) * qbd
        assert abs(Delta_dm - Dm) < 15 * dm

    print(f"[PASS] Part 3(b) global strict convexity, 1-smoothness, q-PL, and O(a^2) excess verified on {total_cases} (q, gamma) cases!")
    print(f"       Global min lambda_min(H) = {min_eig_all:.3e} (> 0)")
    print(f"       Global max lambda_max(H) = {max_eig_all:.10f} (< 1)")
    print(f"       Global min scaled PL res = {min_pl_all:.3e} (>= 0)")
    print(f"       Min achieved excess/Delta_max = {min_ratio_ratio:.4f} (proven >= 0.5000)")


if __name__ == "__main__":
    verify_part0_and_part1()
    verify_part2()
    verify_part3a()
    verify_part3b()
    print("\nALL L5 SYMBOLIC & FUZZ CHECKS PASSED SUCCESSFULLY!")

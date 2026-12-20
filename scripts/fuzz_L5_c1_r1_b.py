#!/usr/bin/env python3
"""Comprehensive symbolic (SymPy) and high-precision numeric (mpmath/numpy/scipy)
fuzz verification for Blueprint Lemma L5 (Exact Phase Boundaries and Global Separation).
"""
import math
import time
import numpy as np
import sympy as sp
import mpmath as mp

mp.mp.dps = 50


def banner(title):
    print("\n" + "=" * 72, flush=True)
    print(f"TEST: {title}", flush=True)
    print("=" * 72, flush=True)


def poly_trunc(expr, var, order):
    """Expand a polynomial expression in `var` and drop terms of degree >= order."""
    p = sp.Poly(sp.expand(expr), var)
    return sum(c * var**k for (k,), c in p.terms() if k < order)


def test_part1():
    t0 = time.time()
    banner("Part (1): Exact Roots, Polynomial Identities, and Strict Phase Ordering")
    q, g = sp.symbols("q gamma", real=True, positive=True)
    P_ncvx = (1 + q) * g**2 - (1 + q) * g - 2 * (1 - q)
    P_cvx = q * g**2 + (1 - 2 * q) * g - 2 * (1 - q)

    g_ncvx = (1 + sp.sqrt((9 - 7 * q) / (1 + q))) / 2
    g_cvx = (2 * q - 1 + sp.sqrt(1 + 4 * q - 4 * q**2)) / (2 * q)

    # 1. Exact root verification
    assert sp.simplify(P_ncvx.subs(g, g_ncvx)) == 0
    assert sp.simplify(P_cvx.subs(g, g_cvx)) == 0

    # 2. Exact algebraic identities cited in L5
    assert sp.simplify(q * P_ncvx - (1 + q) * P_cvx - (q - 1) * ((1 + q) * g - 2)) == 0
    assert sp.simplify((9 - 7 * q) * (1 + q) - (3 - q)**2 - 8 * q * (1 - q)) == 0
    assert sp.simplify((3 - 2 * q)**2 * (1 + q) - (9 - 7 * q) - 4 * q * (1 - q)**2) == 0
    assert sp.simplify(P_cvx.subs(g, 2 / (1 + q)) + 2 * q**2 * (1 - q) / (1 + q)**2) == 0
    assert sp.simplify(P_ncvx.subs(g, 2 - q) - q * (1 - q)**2) == 0
    assert sp.simplify((1 + 4 * q - 4 * q**2) * (1 + q)**2 - (1 + 3 * q - 2 * q**2)**2 - 8 * q**3 * (1 - q)) == 0

    # 3. High-precision mpmath fuzz across (0, 1)
    qs = [mp.mpf("1e-7"), mp.mpf("1e-5"), mp.mpf("1e-3"), mp.mpf("0.01"),
          mp.mpf("0.1"), mp.mpf("0.25"), mp.mpf("0.5"), mp.mpf("0.75"),
          mp.mpf("0.9"), mp.mpf("0.99"), mp.mpf("1") - mp.mpf("1e-5"),
          mp.mpf("1") - mp.mpf("1e-7")]
    rng = np.random.default_rng(42)
    for u in rng.uniform(1e-6, 1 - 1e-6, size=300):
        qs.append(mp.mpf(str(u)))

    min_gap1, min_gap2, min_gap3 = mp.inf, mp.inf, mp.inf
    for qv in qs:
        g_cusp = 2 / (1 + qv)
        g_c = (2 * qv - 1 + mp.sqrt(1 + 4 * qv - 4 * qv**2)) / (2 * qv)
        g_n = (1 + mp.sqrt((9 - 7 * qv) / (1 + qv))) / 2
        g_hi = 2 - qv
        assert 1 < g_cusp < g_c < g_n < g_hi
        g_c_neg = (2 * qv - 1 - mp.sqrt(1 + 4 * qv - 4 * qv**2)) / (2 * qv)
        g_n_neg = (1 - mp.sqrt((9 - 7 * qv) / (1 + qv))) / 2
        assert g_c_neg < 0 and g_n_neg < 0
        lhs = qv * ((1 + qv) * g_c**2 - (1 + qv) * g_c - 2 * (1 - qv))
        rhs = (qv - 1) * ((1 + qv) * g_c - 2)
        assert abs(lhs - rhs) < mp.mpf("1e-40") and lhs < 0
        min_gap1 = min(min_gap1, g_c - g_cusp)
        min_gap2 = min(min_gap2, g_n - g_c)
        min_gap3 = min(min_gap3, g_hi - g_n)

    print(f"PASS Part (1) in {time.time()-t0:.2f}s: All 6 symbolic identities exact; {len(qs)} mpmath points strictly ordered.", flush=True)
    print(f"  Min gaps: (cvx-cusp)={float(min_gap1):.3e}, (ncvx-cvx)={float(min_gap2):.3e}, (2-q - ncvx)={float(min_gap3):.3e}", flush=True)


def test_part2():
    t0 = time.time()
    banner("Part (2): Exact 5-Line Algebraic Upper Bound (Nonconvex & Convex)")
    q, g, L, s, w2 = sp.symbols("q gamma L s w2", real=True, positive=True)
    qt = q / (1 - q)
    P_ncvx = (1 + q) * g**2 - (1 + q) * g - 2 * (1 - q)
    P_cvx = q * g**2 + (1 - 2 * q) * g - 2 * (1 - q)
    f0 = sp.Rational(1, 2) + qt / 2 * L**2

    # Nonconvex 5-line derivation
    X_ub_ncvx = sp.Rational(1, 4) * w2 - qt * L * s + qt / 2 * s**2
    rhs_ncvx = qt / 2 * (L - s)**2 + sp.Rational(1, 2) * (w2 + 2 * (g - 1) * X_ub_ncvx + (g - 1)**2)
    diff_ncvx = sp.simplify(rhs_ncvx.subs(w2, s**2) - (g - 1)**2 * f0)
    s_opt_ncvx = 2 * g * q * L / ((1 + q) * g + 1 - q)
    assert sp.simplify(sp.diff(diff_ncvx, s).subs(s, s_opt_ncvx)) == 0
    val_ncvx = sp.simplify(diff_ncvx.subs(s, s_opt_ncvx))
    target_ncvx = -g * q * L**2 / (2 * (1 - q) * ((1 + q) * g + 1 - q)) * P_ncvx
    assert sp.simplify(val_ncvx - target_ncvx) == 0
    assert sp.simplify(1 - s_opt_ncvx / L - (1 - q) * (g + 1) / ((1 + q) * g + 1 - q)) == 0

    # Convex 5-line derivation
    X_ub_cvx = -qt * L * s + qt / 2 * s**2
    rhs_cvx = qt / 2 * (L - s)**2 + sp.Rational(1, 2) * (w2 + 2 * (g - 1) * X_ub_cvx + (g - 1)**2)
    diff_cvx = sp.simplify(rhs_cvx.subs(w2, s**2) - (g - 1)**2 * f0)
    s_opt_cvx = g * q * L / (1 - q + g * q)
    assert sp.simplify(sp.diff(diff_cvx, s).subs(s, s_opt_cvx)) == 0
    val_cvx = sp.simplify(diff_cvx.subs(s, s_opt_cvx))
    target_cvx = -g * q * L**2 / (2 * (1 - q) * (1 - q + g * q)) * P_cvx
    assert sp.simplify(val_cvx - target_cvx) == 0
    assert sp.simplify(1 - s_opt_cvx / L - (1 - q) / (1 - q + g * q)) == 0

    # Random curve fuzzing
    rng = np.random.default_rng(123)
    checked_ncvx, checked_cvx = 0, 0
    for _ in range(500):
        qv = float(rng.uniform(0.02, 0.98))
        qtv = qv / (1.0 - qv)
        g_n = (1.0 + math.sqrt((9.0 - 7.0 * qv) / (1.0 + qv))) / 2.0
        g_c = (2.0 * qv - 1.0 + math.sqrt(1.0 + 4.0 * qv - 4.0 * qv**2)) / (2.0 * qv)
        Lv = float(rng.uniform(0.0, 1.0 / qtv))
        f0v = 0.5 + 0.5 * qtv * Lv**2

        gv = float(rng.uniform(g_n, 2.0 - qv))
        sv = 2.0 * gv * qv * Lv / ((1.0 + qv) * gv + 1.0 - qv)
        r = float(rng.uniform(0.0, sv)) if sv > 0 else 0.0
        Xmax = 0.25 * r**2 - qtv * Lv * sv + 0.5 * qtv * sv**2
        if -r <= Xmax:
            Xv = float(rng.uniform(-r, min(r, Xmax)))
            ub = 0.5 * qtv * (Lv - sv)**2 + 0.5 * (r**2 + 2.0 * (gv - 1.0) * Xv + (gv - 1.0)**2)
            assert ub <= (gv - 1.0)**2 * f0v + 1e-13
            checked_ncvx += 1

        gv_c = float(rng.uniform(g_c, 2.0 - qv))
        sv_c = gv_c * qv * Lv / (1.0 - qv + gv_c * qv)
        r_c = float(rng.uniform(0.0, sv_c)) if sv_c > 0 else 0.0
        Xmax_c = -qtv * Lv * sv_c + 0.5 * qtv * sv_c**2
        if -r_c <= Xmax_c:
            Xv_c = float(rng.uniform(-r_c, min(r_c, Xmax_c)))
            ub_c = 0.5 * qtv * (Lv - sv_c)**2 + 0.5 * (r_c**2 + 2.0 * (gv_c - 1.0) * Xv_c + (gv_c - 1.0)**2)
            assert ub_c <= (gv_c - 1.0)**2 * f0v + 1e-13
            checked_cvx += 1

    print(f"PASS Part (2) in {time.time()-t0:.2f}s: Exact symbolic identities verified; {checked_ncvx} nonconvex & {checked_cvx} convex tests passed.", flush=True)


def test_part3a():
    t0 = time.time()
    banner("Part (3a): Exact L -> 0+ Expansion of E_exact(gamma, q, L) and J(gamma, q, L)")
    q, g, L, t, tau, A_s, qt_s = sp.symbols("q gamma L t tau A qt", real=True, positive=True)
    qt = q / (1 - q)
    P_ncvx = (1 + q) * g**2 - (1 + q) * g - 2 * (1 - q)

    # 1. Verify exact derivative identity: d/dtau [F(tau) - beta(tau)] = sqrt(A*(1 - c^2*tau^2)) / (2*(A - (qt/2)*tau^2))
    aq_s = 2 * qt_s / (2 * qt_s + 1)
    c_s = sp.sqrt(qt_s * (qt_s + sp.Rational(1, 2)) / A_s)
    F_expr = sp.asin(c_s * tau) / sp.sqrt(aq_s)
    beta_expr = sp.atan(sp.sqrt(aq_s) * c_s * tau / sp.sqrt(1 - c_s**2 * tau**2))
    d_psi = sp.simplify(sp.diff(F_expr - beta_expr, tau))
    phi_p_formula = sp.sqrt(A_s * (1 - c_s**2 * tau**2)) / (2 * (A_s - qt_s / 2 * tau**2))
    assert sp.simplify(d_psi**2 - phi_p_formula**2) == 0, f"Derivative identity failed: {d_psi} vs {phi_p_formula}"

    # 2. Fast exact Taylor series in L up to O(L^6) via ODE for phi(tL) and polynomial truncation!
    # d/dt phi(tL) = L * phi'(tL) = L * sqrt(1 + qt*L^2*(t - t^2/2) - qt^2*L^2*(1-t)^2) / (2*(1 + qt*L^2*(t - t^2/2)))
    # Wait: verify numerator: A*(1 - c^2*tau^2) = A - qt*(qt + 1/2)*tau^2 = 1 + qt/2*L^2 - qt/2*tau^2 - qt^2*tau^2
    # = 1 + qt*L^2*(t - t^2/2) - qt^2*L^2*(1-t)^2.
    u_expr = qt_s * (t - t**2 / 2)
    v_expr = u_expr - qt_s**2 * (1 - t)**2
    # Expand sqrt(1 + v*L^2) / (2*(1 + u*L^2)) up to L^4 (so L * (...) is up to L^5, i.e., O(L^6)!)
    eps = sp.Symbol("eps", real=True)
    dphi_dt_ser = sp.series(sp.sqrt(1 + v_expr * eps) / (2 * (1 + u_expr * eps)), eps, 0, 3).removeO()
    dphi_dt_L = sp.expand(L * dphi_dt_ser.subs(eps, L**2))
    phi_ser = sp.integrate(dphi_dt_L, (t, 0, t))  # exact up to O(L^7)!

    # R_bar(tL) = 2 * sqrt(1 + u_expr * L^2) up to O(L^6)
    R_ser = sp.expand(2 * sp.series(sp.sqrt(1 + u_expr * eps), eps, 0, 3).removeO().subs(eps, L**2))

    # cos(phi) and sin(phi) truncated to O(L^6)
    cos_phi = poly_trunc(1 - phi_ser**2 / 2 + phi_ser**4 / 24, L, 6)
    sin_phi = poly_trunc(phi_ser - phi_ser**3 / 6 + phi_ser**5 / 120, L, 6)

    zx_ser = poly_trunc(2 - R_ser * cos_phi, L, 6)
    zy_ser = poly_trunc(R_ser * sin_phi, L, 6)

    # Verify exact parity
    for k in [0, 1, 3, 5]:
        assert sp.simplify(sp.Poly(zx_ser, L).nth(k)) == 0
    for k in [0, 2, 4]:
        assert sp.simplify(sp.Poly(zy_ser, L).nth(k)) == 0

    # Work in pure polynomial ring over qt_s first (1000x faster than rational simplify)
    p_zx = sp.Poly(zx_ser, L)
    p_zy = sp.Poly(zy_ser, L)
    print("  z_x(tL) L^2 coeff:", sp.factor(sp.cancel(p_zx.nth(2).subs(qt_s, qt))), flush=True)
    print("  z_y(tL) L^1 coeff:", sp.factor(p_zy.nth(1)), flush=True)

    # Objective g_on(tL) up to O(L^6) as polynomial in L, qt_s, g, t
    g_on_ser = poly_trunc(
        qt_s / 2 * (1 - t)**2 * L**2 + sp.Rational(1, 2) * ((zx_ser + g - 1)**2 + zy_ser**2),
        L, 6,
    )
    p_gon = sp.Poly(g_on_ser, L)
    c0 = sp.expand(p_gon.nth(0))
    c1 = sp.expand(p_gon.nth(1))
    c2 = sp.expand(p_gon.nth(2))
    c3 = sp.expand(p_gon.nth(3))
    c4 = sp.expand(p_gon.nth(4))
    assert sp.expand(c0 - (g - 1)**2 / 2) == 0 and c1 == 0 and c3 == 0

    t0_sol_qt = sp.cancel(sp.solve(sp.diff(c2, t), t)[0])
    t0_expected = 2 * g * q / ((1 + q) * g + 1 - q)
    assert sp.cancel(t0_sol_qt.subs(qt_s, qt) - t0_expected) == 0

    # Verify t2 does not affect O(L^4) term
    t2_sym = sp.Symbol("t2", real=True)
    E_ser_t2 = poly_trunc(c0 + c2.subs(t, t0_sol_qt + t2_sym * L**2) * L**2 + c4.subs(t, t0_sol_qt) * L**4, L, 6)
    assert sp.cancel(sp.diff(E_ser_t2, t2_sym)) == 0

    E0 = c0
    E2 = sp.cancel(c2.subs(t, t0_sol_qt))
    E4 = sp.cancel(c4.subs(t, t0_sol_qt))

    # J = E / (1/2 + qt/2 * L^2) = 2 * E * (1 - qt*L^2 + qt^2*L^4 + O(L^6))
    J0 = sp.cancel(2 * E0)
    J2 = sp.cancel((2 * (E2 - qt_s * E0)).subs(qt_s, qt))
    J4 = sp.cancel((2 * (E4 - qt_s * E2 + qt_s**2 * E0)).subs(qt_s, qt))

    J2_expected = -g * q * P_ncvx / ((1 - q) * ((1 + q) * g + 1 - q))
    assert sp.expand(J0 - (g - 1)**2) == 0
    assert sp.cancel(J2 - J2_expected) == 0
    print(f"  Exact J2 = {J2_expected} verified symbolically!", flush=True)

    # Sanity check: at gamma = gamma_crit^NCVX(q), J2 = 0 and J4 < 0
    f_J4 = sp.lambdify((q, g), J4, "mpmath")
    for q_test in [mp.mpf("0.1"), mp.mpf("0.3"), mp.mpf("0.5"), mp.mpf("0.7"), mp.mpf("0.9")]:
        g_test = (1 + mp.sqrt((9 - 7 * q_test) / (1 + q_test))) / 2
        j4_val = float(f_J4(q_test, g_test))
        assert j4_val < 0, f"Expected J4 < 0 at gamma_crit for q={q_test}, got {j4_val}"
    print("  Sanity check PASSED: J4 < 0 at gamma_crit^{NCVX}(q) across all test q.", flush=True)

    # 3. High-precision mpmath verification of exact involute curve J(gamma, q, L)
    def exact_J_small_L(qv, gv, Lv):
        qtv = qv / (1 - qv)
        Av = 1 + qtv / 2 * Lv**2
        aqv = 2 * qv / (1 + qv)
        cv = mp.sqrt(qtv * (qtv + mp.mpf("0.5")) / Av)
        FL = mp.asin(cv * Lv) / mp.sqrt(aqv)
        bL = mp.atan(mp.sqrt(aqv) * cv * Lv / mp.sqrt(1 - (cv * Lv)**2))

        def eval_pt(sv):
            tauv = Lv - sv
            Rv = 2 * mp.sqrt(Av - qtv / 2 * tauv**2)
            Ft = mp.asin(cv * tauv) / mp.sqrt(aqv)
            bt = mp.atan(mp.sqrt(aqv) * cv * tauv / mp.sqrt(1 - (cv * tauv)**2))
            phiv = (FL - bL) - (Ft - bt)
            Thv = phiv - bt
            zxv = 2 - Rv * mp.cos(phiv)
            zyv = Rv * mp.sin(phiv)
            Txv, Tyv = mp.sin(Thv), mp.cos(Thv)
            Nxv, Nyv = mp.cos(Thv), -mp.sin(Thv)
            val = qtv / 2 * tauv**2 + mp.mpf("0.5") * ((zxv + gv - 1)**2 + zyv**2)
            dval = -qtv * tauv + (zxv + gv - 1) * Txv + zyv * Tyv
            ndot = (zxv + gv - 1) * Nxv + zyv * Nyv
            return val, dval, ndot

        lo, hi = mp.mpf("0"), Lv
        _, dlo, _ = eval_pt(lo)
        _, dhi, _ = eval_pt(hi)
        assert dlo < 0 and dhi > 0
        for _ in range(160):
            mid = (lo + hi) / 2
            _, dm, _ = eval_pt(mid)
            if dm < 0:
                lo = mid
            else:
                hi = mid
        s_star = (lo + hi) / 2
        val_star, _, _ = eval_pt(s_star)
        for k in range(11):
            _, _, nd = eval_pt(Lv * k / 10)
            assert nd > 0
        return val_star / (mp.mpf("0.5") + qtv / 2 * Lv**2)

    rng = np.random.default_rng(777)
    max_rel_err = mp.mpf("0")
    for _ in range(60):
        qv = mp.mpf(str(rng.uniform(0.02, 0.98)))
        g_n = (1 + mp.sqrt((9 - 7 * qv) / (1 + qv))) / 2
        gv = mp.mpf(str(rng.uniform(1.0 + 1e-3, float(g_n) - 1e-3)))
        Lv = mp.mpf("1e-5")
        Jv = exact_J_small_L(qv, gv, Lv)
        P_val = (1 + qv) * gv**2 - (1 + qv) * gv - 2 * (1 - qv)
        J2_val = -gv * qv * P_val / ((1 - qv) * ((1 + qv) * gv + 1 - qv))
        assert J2_val > 0 and Jv > (gv - 1)**2
        emp_J2 = (Jv - (gv - 1)**2) / Lv**2
        rel_err = abs(emp_J2 - J2_val) / J2_val
        max_rel_err = max(max_rel_err, rel_err)

    assert max_rel_err < mp.mpf("1e-7")
    print(f"PASS Part (3a) in {time.time()-t0:.2f}s: Exact O(L^4) expansion verified; 60 mpmath pairs matched J2 with max_rel_err={float(max_rel_err):.3e}.", flush=True)


def test_part3b():
    t0 = time.time()
    banner("Part (3b): Explicit C^3 Strictly Convex 2D Perturbation f_delta(x, y)")
    t, u = sp.symbols("t u", real=True)
    s3 = 35 * t**4 - 84 * t**5 + 70 * t**6 - 20 * t**7
    s3_p = sp.diff(s3, t)
    s3_pp = sp.diff(s3_p, t)
    s3_ppp = sp.diff(s3_pp, t)

    assert s3.subs(t, 0) == 0 and s3.subs(t, 1) == 1
    assert s3.subs(t, sp.Rational(1, 2)) == sp.Rational(1, 2)
    for deriv in [s3_p, s3_pp, s3_ppp]:
        assert deriv.subs(t, 0) == 0 and deriv.subs(t, 1) == 0
    assert sp.simplify(s3_p - 140 * t**3 * (1 - t)**3) == 0
    assert sp.simplify(s3_pp - 420 * t**2 * (1 - t)**2 * (1 - 2 * t)) == 0
    assert s3_p.subs(t, sp.Rational(1, 2)) == sp.Rational(35, 16)
    assert s3_pp.subs(t, sp.Rational(1, 2)) == 0
    crit_s3pp = sp.solve(s3_ppp, t)
    max_s3pp = max(abs(s3_pp.subs(t, r)) for r in crit_s3pp if r.is_real and 0 <= r <= 1)
    assert sp.simplify(max_s3pp - 84 * sp.sqrt(5) / 25) == 0
    assert float(max_s3pp) < 8.0

    # phi(u) = u^2 / (1 + u^2)
    phi = u**2 / (1 + u**2)
    phi_p = sp.simplify(sp.diff(phi, u))
    phi_pp = sp.simplify(sp.diff(phi_p, u))
    phi_ppp = sp.simplify(sp.diff(phi_pp, u))
    assert sp.simplify(phi_p - 2 * u / (1 + u**2)**2) == 0
    assert sp.simplify(phi_pp - 2 * (1 - 3 * u**2) / (1 + u**2)**3) == 0
    assert sp.simplify(phi_ppp - 24 * u * (u**2 - 1) / (1 + u**2)**4) == 0
    assert phi_pp.subs(u, 0) == 2 and phi_pp.subs(u, 1) == -sp.Rational(1, 2)
    assert sp.simplify(phi_p.subs(u, 1 / sp.sqrt(3)) - 3 * sp.sqrt(3) / 8) == 0
    assert float(sp.Rational(1, 2) * (3 * sp.sqrt(3) / 8) * sp.Rational(35, 16)) < 1.0

    # Fast exact symbolic Taylor expansion in `a` using a placeholder symbol `K` for q*b*d*eta'(b)
    q, g, d, a, W, K = sp.symbols("q gamma delta a W K", real=True, positive=True)
    b = 1 / sp.sqrt(q)
    M_d = (1 - d) * (1 - q - 3 * d)
    w_d = sp.Rational(35, 16) * sp.sqrt(q) * d / (M_d - sp.Rational(35, 32) * q * d)

    # Check exact PL bracket vanishes
    pl_bracket = sp.simplify((1 - d) * (1 - d - q) - 2 * (1 - d) * d - q * (b + w_d / 2) * d * sp.Rational(35, 16) / w_d)
    assert pl_bracket == 0

    # Expand ratio in a up to O(a^4) cleanly using placeholder eta_p = K / (q*b*d)
    phi_a = d * a**2 / (1 + (a / W)**2)
    phi_p_a = sp.diff(phi_a, a)
    eta_b = sp.Rational(1, 2)
    eta_p_b = K / (q * b * d)

    f_x0 = (1 - d) / 2 * a**2 + sp.Rational(1, 2) - sp.Rational(1, 2) * phi_a * eta_b
    gx0 = (1 - d) * a - sp.Rational(1, 2) * phi_p_a * eta_b
    gy0 = q * b - sp.Rational(1, 2) * phi_a * eta_p_b
    x1 = a - g * gx0
    y1 = b - g * gy0
    f_x1 = (1 - d) / 2 * x1**2 + q / 2 * y1**2

    # Note y1 = (1 - g*q)*b + g*K/(2*q*b) * a^2 + O(a^4) -> q/2*y1^2 = 1/2*(1-g*q)^2 + 1/2*g*(1-g*q)*K*a^2 + O(a^4)
    ratio_ser = sp.series(f_x1 / f_x0, a, 0, 4).removeO()
    assert sp.simplify(ratio_ser.coeff(a, 0) - (1 - g * q)**2) == 0
    assert sp.simplify(ratio_ser.coeff(a, 1)) == 0
    assert sp.simplify(ratio_ser.coeff(a, 3)) == 0
    r2_K = sp.simplify(ratio_ser.coeff(a, 2))
    # Substitute K = M_d - 35/32*q*d = q*b*d*35/(16*w_d)
    K_expr = sp.simplify(q * b * d * sp.Rational(35, 16) / w_d)
    assert sp.simplify(K_expr - (M_d - sp.Rational(35, 32) * q * d)) == 0
    Delta_d = sp.expand(r2_K.subs(K, K_expr))
    Delta_max = sp.simplify(Delta_d.subs(d, 0))
    assert sp.simplify(Delta_max - g * (1 - q) * (g - 1)) == 0

    Delta_poly = sp.Poly(Delta_d, d)
    c_d0, c_d1, c_d2, c_d3 = reversed(Delta_poly.all_coeffs())
    print("  Exact Delta(delta) = c0 + c1*d + c2*d^2 + c3*d^3:", flush=True)
    print(f"    c0 = {sp.factor(c_d0)}", flush=True)
    print(f"    c1 = {sp.simplify(c_d1)}", flush=True)
    print(f"    c2 = {sp.simplify(c_d2)}", flush=True)
    print(f"    c3 = {sp.simplify(c_d3)}", flush=True)

    # Check uniform analytic bound on |Delta(d) - Delta_max| / d for q in (0,1), g in (1, 2/(1+q)], d <= 0.1
    f_c1 = sp.lambdify((q, g), c_d1, "numpy")
    f_c2 = sp.lambdify((q, g), c_d2, "numpy")
    f_c3 = sp.lambdify((q, g), c_d3, "numpy")
    max_slope_bound = 0.0
    for qv in np.linspace(1e-4, 1 - 1e-4, 200):
        for gv in np.linspace(1.0, 2.0 / (1.0 + qv), 100):
            bound = abs(f_c1(qv, gv)) + 0.1 * abs(f_c2(qv, gv)) + 0.01 * abs(f_c3(qv, gv))
            max_slope_bound = max(max_slope_bound, bound)
    print(f"  Max |Delta(d)-Delta_max|/d over q in (0,1), g in (1,2/(1+q)], d<=0.1: {max_slope_bound:.4f}", flush=True)
    assert max_slope_bound < 20.0

    # Concrete end-to-end global verification across 35 (q, gamma) pairs on R^2
    def s3_np(t_arr):
        tc = np.clip(t_arr, 0.0, 1.0)
        return tc**4 * (35.0 - 84.0 * tc + 70.0 * tc**2 - 20.0 * tc**3)

    def s3p_np(t_arr):
        m = (t_arr > 0.0) & (t_arr < 1.0)
        out = np.zeros_like(t_arr, dtype=np.float64)
        tm = t_arr[m]
        out[m] = 140.0 * tm**3 * (1.0 - tm)**3
        return out

    def s3pp_np(t_arr):
        m = (t_arr > 0.0) & (t_arr < 1.0)
        out = np.zeros_like(t_arr, dtype=np.float64)
        tm = t_arr[m]
        out[m] = 420.0 * tm**2 * (1.0 - tm)**2 * (1.0 - 2.0 * tm)
        return out

    def eval_f_and_checks(x, y, qv, dv, wv, bv):
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        u_arr = x / wv
        u2 = u_arr**2
        denom = 1.0 + u2
        phi_v = dv * wv**2 * (u2 / denom)
        phip_v = dv * wv * (2.0 * u_arr / denom**2)
        phipp_v = dv * (2.0 * (1.0 - 3.0 * u2) / denom**3)

        t_arr = (y - (bv - 0.5 * wv)) / wv
        eta_v = s3_np(t_arr)
        etap_v = s3p_np(t_arr) / wv
        etapp_v = s3pp_np(t_arr) / (wv**2)

        f_val = 0.5 * (1.0 - dv) * x**2 + 0.5 * qv * y**2 - 0.5 * phi_v * eta_v
        gx = (1.0 - dv) * x - 0.5 * phip_v * eta_v
        gy = qv * y - 0.5 * phi_v * etap_v
        pl_surplus = gx**2 + gy**2 - 2.0 * qv * f_val

        Hxx = (1.0 - dv) - 0.5 * phipp_v * eta_v
        Hxy = -0.5 * phip_v * etap_v
        Hyy = qv - 0.5 * phi_v * etapp_v

        tr = Hxx + Hyy
        disc = np.sqrt(np.maximum(0.0, (Hxx - Hyy)**2 + 4.0 * Hxy**2))
        lmin = 0.5 * (tr - disc)
        lmax = 0.5 * (tr + disc)
        return f_val, gx, gy, pl_surplus, lmin, lmax

    test_pairs = []
    for qv in [0.01, 0.05, 0.2, 0.5, 0.8, 0.95, 0.99]:
        g_cusp = 2.0 / (1.0 + qv)
        for frac in [0.01, 0.25, 0.5, 0.9, 1.0]:
            gv = 1.0 + frac * (g_cusp - 1.0)
            test_pairs.append((qv, gv))

    worst_lmin, worst_lmax, worst_pl, worst_fmin = float("inf"), 0.0, float("inf"), float("inf")
    min_ratio_excess = float("inf")

    for qv, gv in test_pairs:
        bv = 1.0 / math.sqrt(qv)
        Dmax = gv * (1.0 - qv) * (gv - 1.0)
        dv = min((1.0 - qv) / 10.0, qv / 10.0, Dmax / 40.0)
        Md = (1.0 - dv) * (1.0 - qv - 3.0 * dv)
        wv = (35.0 / 16.0) * math.sqrt(qv) * dv / (Md - (35.0 / 32.0) * qv * dv)
        assert 0.0 < wv < 2.0 * gv * math.sqrt(qv)

        xs = np.concatenate([
            np.linspace(-3.0 * wv, 3.0 * wv, 81),
            np.geomspace(3.0 * wv, 100.0 * wv, 20),
            -np.geomspace(3.0 * wv, 100.0 * wv, 20),
        ])
        ys = np.concatenate([
            np.linspace(bv - 0.6 * wv, bv + 0.6 * wv, 81),
            np.array([0.0, (1.0 - gv * qv) * bv, bv + 10.0 * wv, -10.0]),
        ])
        XX, YY = np.meshgrid(xs, ys, indexing="ij")
        fv, _, _, pl_s, lmin, lmax = eval_f_and_checks(XX, YY, qv, dv, wv, bv)

        worst_lmin = min(worst_lmin, float(np.min(lmin)))
        worst_lmax = max(worst_lmax, float(np.max(lmax)))
        worst_pl = min(worst_pl, float(np.min(pl_s)))
        worst_fmin = min(worst_fmin, float(np.min(fv)))

        assert np.min(lmin) > 0.0
        assert np.max(lmax) <= 1.0 - 1e-15
        assert np.min(pl_s) >= -1e-15
        assert np.min(fv) >= 0.0

        # Direct mpmath evaluation at concrete small a (avoids float64 cancellation when Dmax is tiny)
        qmp, gmp, dmp, wmp, bmp = map(mp.mpf, [qv, gv, dv, wv, bv])
        amp = wmp * mp.mpf("1e-5")
        u_mp = amp / wmp
        phi_mp = dmp * amp**2 / (1 + u_mp**2)
        phip_mp = dmp * wmp * 2 * u_mp / (1 + u_mp**2)**2
        f0_mp = (1 - dmp) / 2 * amp**2 + qmp / 2 * bmp**2 - mp.mpf("0.5") * phi_mp * mp.mpf("0.5")
        gx0_mp = (1 - dmp) * amp - mp.mpf("0.5") * phip_mp * mp.mpf("0.5")
        gy0_mp = qmp * bmp - mp.mpf("0.5") * phi_mp * (mp.mpf(35) / (16 * wmp))
        x1_mp = amp - gmp * gx0_mp
        y1_mp = bmp - gmp * gy0_mp
        assert y1_mp < bmp - wmp / 2
        f1_mp = (1 - dmp) / 2 * x1_mp**2 + qmp / 2 * y1_mp**2
        ratio_mp = f1_mp / f0_mp
        baseline_mp = (1 - gmp * qmp)**2
        assert ratio_mp > baseline_mp
        excess_coeff = float((ratio_mp - baseline_mp) / amp**2)
        assert excess_coeff > 0.45 * Dmax
        min_ratio_excess = min(min_ratio_excess, excess_coeff / Dmax)

    # Check convergence excess_coeff -> Delta_max as delta -> 0+
    qv, gv = 0.5, 4.0 / 3.0
    bv = 1.0 / math.sqrt(qv)
    Dmax = gv * (1.0 - qv) * (gv - 1.0)
    for dv in [1e-3, 1e-4, 1e-5, 1e-6]:
        Md = (1.0 - dv) * (1.0 - qv - 3.0 * dv)
        wv = (35.0 / 16.0) * math.sqrt(qv) * dv / (Md - (35.0 / 32.0) * qv * dv)
        qmp, gmp, dmp, wmp, bmp = map(mp.mpf, [qv, gv, dv, wv, bv])
        amp = wmp * mp.mpf("1e-8")
        u_mp = amp / wmp
        phi_mp = dmp * amp**2 / (1 + u_mp**2)
        phip_mp = dmp * wmp * 2 * u_mp / (1 + u_mp**2)**2
        f0_mp = (1 - dmp) / 2 * amp**2 + qmp / 2 * bmp**2 - mp.mpf("0.5") * phi_mp * mp.mpf("0.5")
        gx0_mp = (1 - dmp) * amp - mp.mpf("0.5") * phip_mp * mp.mpf("0.5")
        gy0_mp = qmp * bmp - mp.mpf("0.5") * phi_mp * (mp.mpf(35) / (16 * wmp))
        x1_mp = amp - gmp * gx0_mp
        y1_mp = bmp - gmp * gy0_mp
        assert y1_mp < bmp - wmp / 2
        f1_mp = (1 - dmp) / 2 * x1_mp**2 + qmp / 2 * y1_mp**2
        emp_D = (f1_mp / f0_mp - (1 - gmp * qmp)**2) / amp**2
        err = abs(emp_D - mp.mpf(Dmax))
        print(f"  delta={dv:.0e}: emp_Delta={float(emp_D):.10f}, Delta_max={Dmax:.10f}, |diff|={float(err):.3e}", flush=True)
        assert err < 20 * dv

    print(f"PASS Part (3b) in {time.time()-t0:.2f}s: {len(test_pairs)} (q, gamma) pairs passed all global checks!", flush=True)
    print(f"  Extremes: min(lmin)={worst_lmin:.3e}, max(lmax)={worst_lmax:.12f}, min(PL)={worst_pl:.3e}, min(f)={worst_fmin:.3e}, min(excess/Dmax)={min_ratio_excess:.4f}", flush=True)


if __name__ == "__main__":
    test_part1()
    test_part2()
    test_part3a()
    test_part3b()
    print("\nALL L5 FUZZ & SYMBOLIC CHECKS PASSED SUCCESSFULLY!", flush=True)

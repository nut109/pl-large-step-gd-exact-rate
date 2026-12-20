#!/usr/bin/env python3
"""
Comprehensive symbolic (SymPy), exact rational (fractions.Fraction), and
high-precision numerical (mpmath) verification of EVERY formula, derivative,
identity, rational bracket, series expansion, and boundary derivative in
Lemma L8 (Parts 1, 2, and 3), including all surgical fixes.
"""

from fractions import Fraction
import sys
import sympy as sp
import mpmath as mp

mp.mp.dps = 65


def assert_zero(expr, label):
    res = sp.cancel(sp.together(expr))
    if res != 0:
        res = sp.simplify(sp.expand(res))
    if res != 0:
        res = sp.simplify(sp.expand_trig(res))
    if res != 0:
        res = sp.trigsimp(res)
    if res != 0:
        raise AssertionError(f"NONZERO RESIDUAL [{label}]: {res}")
    print(f"[PASS-SYMPY] {label}", flush=True)


def check_part1():
    print("=== PART 1: EXACT GLOBAL OPTIMAL CONSTANT STEPSIZE (CONVEX) ===")
    delta, alpha, qt, q = sp.symbols("delta alpha qt q", positive=True)

    # 1.1: Eq. (1.3)
    qt_sub = delta * (1 + sp.tan(delta)) / (1 - sp.tan(delta))
    gamma_star = 1 + sp.sin(2 * delta) / (2 * qt_sub)
    gamma_c = 1 + sp.Rational(1, 1) / (1 + 2 * qt_sub)
    rhs_13 = sp.cos(2 * delta) * (sp.tan(2 * delta) - 2 * delta) / (
        2 * qt_sub * (1 + 2 * qt_sub)
    )
    assert_zero(
        (gamma_star - gamma_c - rhs_13).rewrite(sp.tan),
        "Sec 1.1 Eq (1.3): gamma_CVX* - 2/(1+q)",
    )

    # Check intermediate identity 2*qt*(1 - sin(2*delta)) = 2*delta*cos(2*delta)
    assert_zero(
        (2 * qt_sub * (1 - sp.sin(2 * delta)) - 2 * delta * sp.cos(2 * delta)).rewrite(sp.tan),
        "Sec 1.1 intermediate: 2*qt*(1 - sin(2*delta)) = 2*delta*cos(2*delta)",
    )

    # 1.2: Convex obstacle curve & saddle quadratic expansion
    L, s, gamma, tau, sigma = sp.symbols("L s gamma tau sigma", real=True)
    # Check derivatives of z_bar_cvx
    theta_s = sp.asin(qt * (L - s))
    alpha_L = sp.asin(qt * L)
    x_cvx = -qt * L * s + qt * s**2 / 2
    y_cvx = (
        (alpha_L + sp.sin(alpha_L) * sp.cos(alpha_L))
        - (theta_s + sp.sin(theta_s) * sp.cos(theta_s))
    ) / (2 * qt)
    assert_zero(sp.diff(x_cvx, s) + sp.sin(theta_s), "Preamble: x_cvx' = -sin(theta)")
    # Simplify y_cvx' directly
    assert_zero(
        sp.diff(y_cvx, s) - sp.sqrt(1 - qt**2 * (L - s) ** 2),
        "Preamble: y_cvx' = cos(theta)",
    )

    # Chord-coordinate check & graph convexity zeta''(x_c) = kappa / (x_c')^3
    # Let T = (-sin(th), cos(th)), N = (cos(th), sin(th)), e_c = (ec1, ec2), n_c = (ec2, -ec1)
    th, ec1, ec2, kap = sp.symbols("th ec1 ec2 kap", real=True)
    T = sp.Matrix([-sp.sin(th), sp.cos(th)])
    N = sp.Matrix([sp.cos(th), sp.sin(th)])
    ec = sp.Matrix([ec1, ec2])
    nc = sp.Matrix([ec2, -ec1])  # unit normal when ec1^2 + ec2^2 = 1
    xc_p = T.dot(ec)
    gc_p = T.dot(nc)
    xc_pp = kap * N.dot(ec)
    gc_pp = kap * N.dot(nc)
    zeta_pp_num = sp.simplify(gc_pp * xc_p - gc_p * xc_pp)
    assert_zero(
        zeta_pp_num - kap * (ec1**2 + ec2**2),
        "Sec 1.2: chord graph convexity zeta''(x_c) = kappa/(x_c')^3",
    )

    # Corner normal-cone identity <n_c, -T(0)> = <p_end, N(0)>/||p_end||
    xend, yend = sp.symbols("xend yend", real=True)
    p_end = sp.Matrix([xend, yend])
    nc_un = sp.Matrix([yend, -xend])
    assert_zero(
        nc_un.dot(-T) - p_end.dot(N),
        "Sec 1.2: <n_c, -T_cvx(0)> = <p_end, N_cvx(0)>/||p_end||",
    )

    # Saddle coordinates (1.5) and exact quadratic expansion of Q_gamma(v)
    al = sp.symbols("al", positive=True)
    qt_al = (sp.pi / 4 - al) / sp.tan(al)
    gs_al = 1 + sp.cos(2 * al) / (2 * qt_al)
    L_star = sp.cos(al) / qt_al
    s_star = (sp.cos(al) - sp.sin(al)) / qt_al
    v1_star = -qt_al * L_star * s_star + qt_al * s_star**2 / 2
    v2_star = ((sp.pi / 2 - al + sp.sin(al) * sp.cos(al)) - (al + sp.sin(al) * sp.cos(al))) / (2 * qt_al)
    assert_zero(v1_star + (gs_al - 1), "Sec 1.2 Eq (1.5): v_{*,1} = -(gamma_* - 1)")
    assert_zero(v2_star - sp.tan(al), "Sec 1.2 Eq (1.5): v_{*,2} = tan(alpha)")

    # Q_gamma(v) expansion around v_*
    T_s = sp.Matrix([-sp.sin(al), sp.cos(al)])
    N_s = sp.Matrix([sp.cos(al), sp.sin(al)])
    v_star = sp.Matrix([1 - gs_al, sp.tan(al)])
    v = v_star + tau * T_s + sigma * N_s
    x1_g = sp.Matrix([1 - gamma, 0])
    Q_g = qt_al * L_star**2 / 2 + v[0] + sp.Rational(1, 2) * (v - x1_g).dot(v - x1_g)
    Q_gs_vstar = sp.tan(al) ** 2 * (sp.Rational(1, 2) + sp.cos(al) ** 2 / (2 * qt_al))
    Q_g_expanded = (
        Q_gs_vstar
        + sp.Rational(1, 2) * (tau - (gamma - gs_al) * sp.sin(al)) ** 2
        + sp.Rational(1, 2) * (gamma - gs_al) ** 2 * sp.cos(al) ** 2
        + sp.Rational(1, 2) * sigma**2
        + sigma * sp.cos(al) * (1 / sp.cos(al) ** 2 + gamma - gs_al)
    )
    assert_zero(Q_g - Q_g_expanded, "Sec 1.2: exact quadratic expansion of Q_gamma(v)")

    # 1.3: Step A identities (X(u), D'(u), W'(u), A^2 cos^2(theta) - B^2 = (1 - t^2)^3, chi(s_F))
    t, u = sp.symbols("t u", positive=True)
    # Use c_u = cos(u), s_u = sin(u), c_th = sqrt(1 - t^2 s_u^2)
    # Express everything in terms of u, t, with theta = asin(t*sin(u))
    th_u = sp.asin(t * sp.sin(u))
    cth = sp.sqrt(1 - t**2 * sp.sin(u) ** 2)
    X_1 = (1 - t**2) / (2 * qt) * (1 / (1 + t**2) - sp.sin(u) ** 2)
    X_2 = (sp.cos(u) ** 2 - t**2 * cth**2) / (2 * qt * (1 + t**2))
    assert_zero(X_1 - X_2, "Sec 1.3 Eq (1.9): two forms of X(u)")

    Y_u = ((u + sp.sin(u) * sp.cos(u)) - (th_u + t * sp.sin(u) * cth)) / (2 * qt)
    D_u = sp.Rational(1, 2) * (X_1**2 + Y_u**2 - t**2)
    W_u = Y_u - (1 - t**2) / (2 * qt * (1 + t**2)) * (
        sp.sin(u) * sp.cos(u) + t * sp.sin(u) * cth
    )
    # Check D'(u) = cos(u)*(cos(u) - t*cos(theta))/qt * W(u)
    D_prime = sp.diff(D_u, u)
    D_prime_claimed = sp.cos(u) * (sp.cos(u) - t * cth) / qt * W_u
    assert_zero(D_prime - D_prime_claimed, "Sec 1.3: D'(u) factorization")

    # Check 2*qt*W(u) simplified form
    W_2qt_claimed = (
        (u - th_u)
        + 2 * t**2 / (1 + t**2) * sp.sin(u) * sp.cos(u)
        - 2 / (1 + t**2) * t * sp.sin(u) * cth
    )
    assert_zero(2 * qt * W_u - W_2qt_claimed, "Sec 1.3: 2*qt*W(u) form")

    # Check 2*qt*W'(u) = (A*cos(theta) + B)/((1 + t^2)*cos(theta))
    A_poly = (1 - t**2) + 4 * t**2 * sp.cos(u) ** 2
    B_poly = -t * sp.cos(u) * (3 * (1 - t**2) + 4 * t**2 * sp.cos(u) ** 2)
    assert_zero(
        sp.diff(2 * qt * W_u, u) - (A_poly * cth + B_poly) / ((1 + t**2) * cth),
        "Sec 1.3: 2*qt*W'(u) = (A*cos(theta) + B)/((1+t^2)*cos(theta))",
    )

    # Check A^2*cos^2(theta) - B^2 === (1 - t^2)^3
    p_s, q0_s = sp.symbols("p_s q0_s", positive=True)
    assert_zero(
        (p_s + 4 * q0_s) ** 2 * (p_s + q0_s) - q0_s * (3 * p_s + 4 * q0_s) ** 2 - p_s**3,
        "Sec 1.3: polynomial identity A^2*cos^2(theta) - B^2 = (1 - t^2)^3",
    )
    assert_zero(
        A_poly**2 * cth**2 - B_poly**2 - (1 - t**2) ** 3,
        "Sec 1.3: trigonometric identity A^2*cos^2(theta) - B^2 = (1 - t^2)^3",
    )

    # Check Eq. (1.11): lower bound on 2*qt*chi_cvx(s_F)
    lb_111_lhs = (1 - t**2) * (1 / (1 + t**2) - sp.sin(u) ** 2) * cth + (
        1 - t**2
    ) / (1 + t**2) * (sp.sin(u) * sp.cos(u) + t * sp.sin(u) * cth) * (t * sp.sin(u))
    lb_111_rhs = (
        (1 - t**2) / (1 + t**2) * sp.cos(u) * (sp.cos(u) * cth + t * sp.sin(u) ** 2)
    )
    assert_zero(lb_111_lhs - lb_111_rhs, "Sec 1.3 Eq (1.11): chi_cvx(s_F) > 0")

    # 1.4: Asymptotics (q -> 0+ and q = 1 - eps -> 1-)
    # Solve (1 - q)*d*(1 + tan(d)) - q*(1 - tan(d)) = 0 order-by-order in q
    q_s = sp.Symbol("q_s")
    d_exact = sp.Integer(0)
    d_coeffs_found = []
    for k in range(1, 5):
        ck = sp.Symbol(f"d_{k}")
        cand = d_exact + ck * q_s**k
        eq_k = sp.series(
            (1 - q_s) * cand * (1 + sp.tan(cand)) - q_s * (1 - sp.tan(cand)),
            q_s,
            0,
            k + 1,
        ).removeO()
        val = sp.solve(sp.expand(eq_k).coeff(q_s, k), ck)[0]
        d_coeffs_found.append(val)
        d_exact = d_exact + val * q_s**k
    assert d_coeffs_found == [1, -1, 3, -sp.Rational(29, 3)], f"Unexpected d_k: {d_coeffs_found}"
    print("[PASS-SYMPY] Sec 1.4: delta(q) series = q - q^2 + 3*q^3 - (29/3)*q^4 + O(q^5)", flush=True)
    tan_d_exact = sp.series(sp.tan(d_exact), q_s, 0, 5).removeO()
    assert_zero(
        tan_d_exact - (q_s - q_s**2 + sp.Rational(10, 3) * q_s**3 - sp.Rational(32, 3) * q_s**4),
        "Sec 1.4: tan(delta) series",
    )
    tan_a_exact = sp.series((1 - tan_d_exact) / (1 + tan_d_exact), q_s, 0, 4).removeO()
    assert_zero(
        tan_a_exact - (1 - 2 * q_s + 4 * q_s**2 - sp.Rational(38, 3) * q_s**3),
        "Sec 1.4: tan(alpha) series",
    )
    rho_ser = sp.series(tan_a_exact**2, q_s, 0, 4).removeO()
    assert_zero(
        rho_ser - (1 - 4 * q_s + 12 * q_s**2 - sp.Rational(124, 3) * q_s**3),
        "Sec 1.4: rho_CVX*(q) series",
    )
    gamma_ser = sp.series(1 + (1 - q_s) / (2 * q_s) * sp.sin(2 * d_exact), q_s, 0, 4).removeO()
    assert_zero(
        gamma_ser - (2 - 2 * q_s + sp.Rational(10, 3) * q_s**2 - 10 * q_s**3),
        "Sec 1.4: gamma_CVX*(q) series",
    )

    # Well-conditioned q = 1 - eps -> 1- (order-by-order linear solve)
    eps = sp.Symbol("eps")
    t_wc = sp.Integer(0)
    for k in range(1, 8):
        ck = sp.Symbol(f"c_{k}")
        cand = t_wc + ck * eps**k
        eq_k = sp.series(
            cand - (sp.pi / 4) * eps - eps * (cand - sp.atan(cand)), eps, 0, k + 1
        ).removeO()
        val = sp.solve(sp.expand(eq_k).coeff(eps, k), ck)[0]
        t_wc = t_wc + val * eps**k
    t_wc_claimed = (
        (sp.pi / 4) * eps
        + (sp.pi**3 / 192) * eps**4
        - (sp.pi**5 / 5120) * eps**6
    )
    assert_zero(
        sp.series(t_wc - t_wc_claimed, eps, 0, 7).removeO(),
        "Sec 1.4: tan(alpha) as q = 1 - eps -> 1-",
    )
    ratio_wc = sp.series(4 * t_wc**2 / eps**2, eps, 0, 6).removeO()
    ratio_wc_claimed = (
        sp.pi**2 / 4 + (sp.pi**4 / 96) * eps**3 - (sp.pi**6 / 2560) * eps**5
    )
    assert_zero(ratio_wc - ratio_wc_claimed, "Sec 1.4: rho_CVX*(1-eps)/(eps/2)^2 series")


def check_part2():
    print("\n=== PART 2: UNIVERSAL NONCONVEX SPEED LIMIT, 8/3 CUSP, pi^2/4 LIMIT ===")
    u = sp.symbols("u", positive=True)
    phi = u / 2 - 3 / (2 * u) - 2 * sp.atan(u) + sp.pi / 2
    assert_zero(
        sp.diff(phi, u) - (u**4 + 3) / (2 * u**2 * (1 + u**2)),
        "Sec 2.1: phi'(u)",
    )

    # Exact Fraction rational brackets (zero floats!)
    x_lo = Fraction(5, 14)
    phi_14_5_ub = (
        Fraction(7, 5)
        - Fraction(15, 28)
        + 2 * (x_lo - x_lo**3 / 3 + x_lo**5 / 5)
        - Fraction(31415, 20000)
    )
    assert phi_14_5_ub == Fraction(-4078793, 201684000) and phi_14_5_ub < 0
    print(f"[PASS-EXACT] Sec 2.1: phi(14/5) < {phi_14_5_ub} < 0")

    x_hi = Fraction(10, 29)
    phi_29_10_lb = (
        Fraction(29, 20)
        - Fraction(15, 29)
        + 2 * (x_hi - x_hi**3 / 3)
        - Fraction(11, 7)
    )
    assert phi_29_10_lb == Fraction(242261, 10243380) and phi_29_10_lb > 0
    print(f"[PASS-EXACT] Sec 2.1: phi(29/10) > {phi_29_10_lb} > 0")

    a_lo = Fraction(14, 5) ** 2
    a_hi = Fraction(29, 10) ** 2
    c_lo = (a_lo - 2 - Fraction(3, 1) / a_lo) / 2
    c_hi = (a_hi - 2 - Fraction(3, 1) / a_hi) / 2
    assert c_lo == Fraction(26741, 9800) and c_lo > Fraction(8, 3)
    assert c_hi == Fraction(509081, 168200) and c_hi < Fraction(303, 100) < Fraction(7, 2) < 4
    print(f"[PASS-EXACT] Sec 2.1 Eq (2.1): 8/3 < {c_lo} < c_NCVX < {c_hi} < 303/100 < 7/2 < 4")

    # 2.2: Exact limiting algebra (2.4)-(2.7)
    lam, w1, s, gam, qt, v = sp.symbols("lam w1 s gam qt v", positive=True)
    # P_q(s) check
    L_q = lam / qt
    Rq = 2 * sp.sqrt(1 + lam * s - qt * s**2 / 2)
    Rq_p = sp.diff(Rq, s)
    Pq = 1 - lam**2 + lam * s + 2 * lam * qt * s - qt * (sp.Rational(1, 2) + qt) * s**2
    assert_zero(
        (1 - Rq_p**2) - Pq / (1 + lam * s - qt * s**2 / 2),
        "Sec 2.2: 1 - R_bar_q'(s)^2 = P_q(s)/(1 + lam*s - qt*s^2/2)",
    )

    # Eq. (2.6): f_0(L(q)) - h_q(s)
    al_s = sp.symbols("al_s", real=True)
    f0_q = sp.Rational(1, 2) + lam**2 / (2 * qt)
    hq_s = qt / 2 * (L_q - s) ** 2 + sp.Rational(1, 2) * (
        (1 + gam) ** 2 - 2 * (1 + gam) * Rq * sp.cos(al_s) + Rq**2
    )
    rhs_26 = (
        (1 + gam) * Rq * sp.cos(al_s)
        - sp.Rational(1, 2) * (1 + gam) ** 2
        - sp.Rational(3, 2)
        - lam * s
        + qt * s**2 / 2
    )
    assert_zero((f0_q - hq_s) - rhs_26, "Sec 2.2 Eq (2.6): f_0(L(q)) - h_q(s)")

    # Eq. (2.7): H_1(gamma, w_1)
    u_s, vs = sp.symbols("u_s vs", positive=True)
    # (1 + gam)^2*(1 + w1^2) = 1 + u_s^2, lam^2 = 1/(1 + w1^2)
    lim_num = (
        2 * lam**2 * (1 + u_s * vs)
        - sp.Rational(1, 2) * (1 + u_s**2) * lam**2
        - sp.Rational(3, 2)
        - lam**2 * (vs**2 - w1**2)
    ).subs(lam**2, 1 / (1 + w1**2))
    H1_a = (u_s**2 - w1**2) - 2 * (u_s - vs) ** 2
    assert_zero(lim_num / (sp.Rational(1, 2) / (1 + w1**2)) - H1_a, "Sec 2.2 Eq (2.7): H_1")

    # 2.3: Eq. (2.8) & (2.9)
    ustar = sp.symbols("ustar", positive=True)
    # Substitute -2*atan(ustar) + pi/2 = 3/(2*ustar) - ustar/2
    Delta_s = ustar - 1 / ustar + (3 / (2 * ustar) - ustar / 2)
    assert_zero(Delta_s - (1 + ustar**2) / (2 * ustar), "Sec 2.3: Delta*")
    v_s = ustar - Delta_s
    assert_zero(v_s - (ustar**2 - 1) / (2 * ustar), "Sec 2.3: v*")
    H1_star = (ustar**2 - 1 / ustar**2) - 2 * Delta_s**2
    c_ncvx_sym = (ustar**2 - 3) * (ustar**2 + 1) / (2 * ustar**2)
    assert_zero(H1_star - c_ncvx_sym, "Sec 2.3: H_1(gamma*, 1/u*) = c_NCVX")
    lam_s = ustar / sp.sqrt(1 + ustar**2)
    assert_zero(
        2 * lam_s**2 / ustar * (1 + ustar * v_s) - ustar,
        "Sec 2.3 Eq (2.8): R_0*cos(alpha_0) = u*",
    )
    # c_{sigma, 1} limit
    c_sig_lim = sp.sqrt(1 + ustar**2) / 2 + (2 - ustar) * ustar / sp.sqrt(1 + ustar**2)
    assert_zero(
        c_sig_lim - (5 - (ustar - 2) ** 2) / (2 * sp.sqrt(1 + ustar**2)),
        "Sec 2.3: lim c_{sigma, 1}",
    )

    # 2.4: Eq. (2.13), G_reg1, (2.14), M(w_1), M'(w_1)
    q_p = sp.symbols("q_p", positive=True)
    qt_p = q_p / (1 - q_p)
    L_p = sp.symbols("L_p", positive=True)
    f0_p = sp.Rational(1, 2) + qt_p * L_p**2 / 2
    D_ncvx = (1 + q_p) * gam + 1 - q_p
    P_ncvx = (1 + q_p) * gam**2 - (1 + q_p) * gam - 2 * (1 - q_p)
    lhs_213 = (1 - (gam - 1) ** 2) * f0_p + gam * q_p * L_p**2 / (
        2 * (1 - q_p) * D_ncvx
    ) * P_ncvx
    rhs_213 = gam * (2 - gam) / 2 + gam**2 * q_p / D_ncvx * qt_p * L_p**2
    assert_zero(lhs_213 - rhs_213, "Sec 2.4 Eq (2.13): L5 algebraic reduction")

    # Rational check G_reg1(0) > 601/5250 > 1/10
    g0_lb = Fraction(5, 2) - Fraction(22, 7) + 2 * (Fraction(2, 5) - Fraction(8, 375))
    assert g0_lb == Fraction(601, 5250) and g0_lb > Fraction(1, 10)
    print(f"[PASS-EXACT] Sec 2.4: G_reg1(0) > {g0_lb} > 1/10")

    # G_reg1'(w_1) and Eq (2.14)
    a_sym, tw = sp.symbols("a_sym tw", positive=True)
    u_w = sp.sqrt(a_sym * (1 + w1**2) - 1)
    G_reg1 = u_w - 2 * (sp.atan(u_w) + w1 - sp.atan(w1))
    G_reg1_p_claimed = w1 / ((1 + w1**2) * u_w) * (
        (a_sym * (1 + w1**2) - 2) - 2 * w1 * u_w
    )
    assert_zero(sp.diff(G_reg1, w1) - G_reg1_p_claimed, "Sec 2.4: G_reg1'(w_1)")

    assert_zero(
        (a_sym * (1 + tw) - 2) ** 2
        - 4 * tw * (a_sym * (1 + tw) - 1)
        - ((a_sym - 2) ** 2 + (2 * a_sym * (a_sym - 4) + 4) * tw + a_sym * (a_sym - 4) * tw**2),
        "Sec 2.4 Eq (2.14): positivity identity for G_reg1'",
    )

    # dH_1/dw_1 and M'(w_1)
    Delta_w = (u_w - sp.atan(u_w)) - (w1 - sp.atan(w1))
    assert_zero(
        sp.diff(Delta_w, w1) - w1 * (u_w - w1) / (1 + w1**2),
        "Sec 2.4: dDelta/dw_1",
    )
    H1_w = (a_sym - 1) * (1 + w1**2) - 2 * Delta_w**2
    M_w = 3 * w1 - u_w + 2 * (sp.atan(u_w) - sp.atan(w1))
    assert_zero(
        sp.diff(H1_w, w1) - 2 * w1 * (u_w - w1) / (1 + w1**2) * M_w,
        "Sec 2.4: dH_1/dw_1 factorization",
    )
    M_p_claimed = ((3 * w1**2 + 1) * u_w - w1 * (a_sym * (1 + w1**2) - 2)) / (
        (1 + w1**2) * u_w
    )
    assert_zero(sp.diff(M_w, w1) - M_p_claimed, "Sec 2.4: M'(w_1)")

    assert_zero(
        (3 * tw + 1) ** 2 * (a_sym * (tw + 1) - 1)
        - tw * (a_sym * tw + a_sym - 2) ** 2
        - (
            a_sym * (9 - a_sym) * tw**3
            + (9 - a_sym) * (2 * a_sym - 1) * tw**2
            + (10 - a_sym) * (a_sym - 1) * tw
            + (a_sym - 1)
        ),
        "Sec 2.4: positivity identity for M'(w_1)",
    )

    # 2.5: Cusp limit 8/3
    z = sp.symbols("z", positive=True)
    u_z = sp.sqrt(9 / z**2 + 8)
    assert_zero(
        sp.series(u_z - (3 / z + sp.Rational(4, 3) * z - sp.Rational(8, 27) * z**3), z, 0, 5).removeO(),
        "Sec 2.5: u(2, 1/z) series",
    )
    atan_diff = sp.atan(z) - sp.atan(1 / u_z)
    assert_zero(
        sp.series(atan_diff - (sp.Rational(2, 3) * z - sp.Rational(14, 81) * z**3), z, 0, 5).removeO(),
        "Sec 2.5: atan(u) - atan(w_1) series",
    )
    Delta_2 = u_z - 1 / z - atan_diff
    assert_zero(
        sp.series(Delta_2 - (2 / z + sp.Rational(2, 3) * z - sp.Rational(10, 81) * z**3), z, 0, 5).removeO(),
        "Sec 2.5: Delta(2, 1/z) series",
    )
    H1_2 = 8 * (1 + 1 / z**2) - 2 * Delta_2**2
    assert_zero(
        sp.series(H1_2 - (sp.Rational(8, 3) + sp.Rational(8, 81) * z**2), z, 0, 4).removeO(),
        "Sec 2.5: H_1(2, 1/z) = 8/3 + (8/81)*z^2 + O(z^4)",
    )

    # 2.6: Well-conditioned limit Psi'(theta) = 4*theta*cos^2(theta)
    th = sp.symbols("th", positive=True)
    Psi = sp.cos(th) ** 4 + (th + sp.sin(th) * sp.cos(th)) ** 2
    assert_zero(sp.diff(Psi, th) - 4 * th * sp.cos(th) ** 2, "Sec 2.6 Eq (2.16): Psi'(theta)")
    assert_zero(Psi.subs(th, sp.pi / 2) - sp.pi**2 / 4, "Sec 2.6: Psi(pi/2) = pi^2/4")


def check_part3():
    print("\n=== PART 3: EXACT REGIME-SPLIT & L-DETACHMENT IDENTITY (ALL FIXES!) ===")

    # 3.1 Item 1: Convex split threshold
    psi = sp.symbols("psi", positive=True)
    # 2*qt = (psi - sin(psi)*cos(psi)) / (sin(psi)*cos(psi))
    two_qt = (psi - sp.sin(psi) * sp.cos(psi)) / (sp.sin(psi) * sp.cos(psi))
    g_split_1 = 1 + sp.sin(psi) ** 2 / two_qt - sp.cos(psi) ** 2
    g_split_2 = 1 + sp.cos(psi) * (sp.sin(psi) - psi * sp.cos(psi)) / (
        psi - sp.sin(psi) * sp.cos(psi)
    )
    assert_zero(g_split_1 - g_split_2, "Sec 3.1 Eq (3.2): two forms of gamma_split^{CVX}")

    g_c_psi = 1 + sp.sin(psi) * sp.cos(psi) / psi
    diff_cvx_claimed = (
        sp.cos(psi) ** 2
        * (psi**2 - sp.sin(psi) ** 2)
        / (psi * (psi - sp.sin(psi) * sp.cos(psi)))
    )
    assert_zero(
        (g_c_psi - g_split_2) - diff_cvx_claimed,
        "Sec 3.1: 2/(1+q) - gamma_split^{CVX}",
    )

    # 3.1 Item 2: Nonconvex split threshold — CRITICAL SURGICAL FIXES!
    sq, vt = sp.symbols("sq vt", positive=True)
    h_sp = vt / sq - sp.atan(2 * sp.tan(vt) / sq)
    h_sp_p_exact = sp.diff(h_sp, vt)
    # Fixed derivative formula from required_fixes.json!
    h_sp_p_claimed = (2 * (2 - sq**2) * sp.tan(vt) ** 2 - sq**2) / (
        sq * (sq**2 + 4 * sp.tan(vt) ** 2)
    )
    assert_zero(
        (h_sp_p_exact - h_sp_p_claimed).rewrite(sp.tan),
        "Sec 3.1 FIX #1: EXACT h_sp'(vartheta)",
    )

    # Check turning point location: tan(vt_min) < sq/sqrt(2) < (pi/2)*sq < tan(vt_cut)
    for sq_val in [mp.mpf("0.01"), mp.mpf("0.1"), mp.mpf("0.5"), mp.mpf("0.9"), mp.mpf("0.999")]:
        t_min = sq_val / mp.sqrt(2 * (2 - sq_val**2))
        t_cut = mp.tan(mp.pi * sq_val / 2)
        assert t_min < sq_val / mp.sqrt(2) < (mp.pi / 2) * sq_val < t_cut
        # Verify sign change at t_min
        vt_min = mp.atan(t_min)
        h_p = lambda x: (2 * (2 - sq_val**2) * mp.tan(x) ** 2 - sq_val**2) / (
            sq_val * (sq_val**2 + 4 * mp.tan(x) ** 2)
        )
        assert h_p(vt_min * mp.mpf("0.5")) < 0
        assert abs(h_p(vt_min)) < mp.mpf("1e-45")
        assert h_p((vt_min + mp.pi * sq_val / 2) / 2) > 0
    print("[PASS-MPMATH] Sec 3.1 FIX #1: turning point & sign structure of h_sp' verified across s_q in (0, 1)")

    # Check tan^2(vt_targ) - tan^2(vt_1)
    s = sp.symbols("s", positive=True)
    # Assume 0 < s < 1
    tan2_vt1 = 3 * s**2 / (4 * (1 - s**2))
    tan2_vt_targ = s**2 * (2 - s**2) / (1 - s**2) ** 2
    assert_zero(
        (tan2_vt_targ - tan2_vt1) - s**2 * (5 - s**2) / (4 * (1 - s**2) ** 2),
        "Sec 3.1: tan^2(vt_targ) - tan^2(vt_1)",
    )

    # Check d^2/ds^2 arccos(1 - s^2) = 2*s / (2 - s^2)^(3/2) for s in (0, 1)
    # Substitute s = sin(phi_s) or use explicit simplification on (0, 1)
    u_sub = sp.symbols("u_sub", positive=True)  # represents sqrt(1 - (1 - s^2)^2) = s*sqrt(2 - s^2)
    d2_acos = sp.diff(sp.acos(1 - s**2), s, 2)
    # Since s in (0, 1), sqrt(1 - (1 - s^2)^2) = s*sqrt(2 - s^2)
    d2_acos_simp = sp.simplify(d2_acos.subs(sp.sqrt(1 - (1 - s**2) ** 2), s * sp.sqrt(2 - s**2)))
    assert_zero(
        d2_acos_simp - 2 * s / (2 - s**2) ** sp.Rational(3, 2),
        "Sec 3.1: d^2/ds^2 arccos(1 - s^2)",
    )

    # Check F_1''(s) and F_2''(s) (FIX #2!)
    F1 = sp.atan(sp.sqrt(3) * s / (2 * sp.sqrt(1 - s**2))) - s * sp.atan(
        sp.sqrt(3) / sp.sqrt(1 - s**2)
    )
    F1_pp_claimed = 3 * sp.sqrt(3) * s**3 / ((1 - s**2) ** sp.Rational(3, 2) * (4 - s**2) ** 2)
    assert_zero(sp.diff(F1, s, 2) - F1_pp_claimed, "Sec 3.1: F_1''(s)")

    F2 = sp.acos(1 - s**2) - s * sp.atan(2 * sp.sqrt(2 - s**2) / (1 - s**2))
    F2_pp = sp.diff(F2, s, 2).subs(sp.sqrt(1 - (1 - s**2) ** 2), s * sp.sqrt(2 - s**2))
    F2_pp_claimed = -2 * s * (9 - 2 * s**2 - s**4) / (
        (2 - s**2) ** sp.Rational(3, 2) * (3 - s**2) ** 2
    )
    assert_zero(F2_pp - F2_pp_claimed, "Sec 3.1 FIX #2: EXACT F_2''(s)")

    # Check algebraic identity for gamma_split^{NCVX} < 2/(1 + q)
    q_s, w_s = sp.symbols("q_s w_s", positive=True)
    qt_s = q_s / (1 - q_s)
    assert_zero(
        (2 + w_s) ** 2
        - (4 + 2 / qt_s - (3 + 2 / qt_s) * w_s**2)
        - 2 * (w_s + 1) / q_s * ((1 + q_s) * w_s - (1 - q_s)),
        "Sec 3.1: algebraic identity for gamma_split^{NCVX} < 2/(1+q)",
    )

    # 3.2: Nonconvex L-variations Eq (3.8), (3.9), (3.10)
    lam, w = sp.symbols("lam w", positive=True)
    # Express everything in terms of q_s, lam, w (with L = lam/qt_s, s = (lam - w)/qt_s)
    L_sym = lam / qt_s
    s_sym = (lam - w) / qt_s
    A_sym = 1 + qt_s * L_sym**2 / 2
    R2_sym = 4 + 2 * (lam**2 - w**2) / qt_s
    R2_m_4w2 = R2_sym - 4 * w**2
    assert_zero(
        R2_m_4w2 - 2 / q_s * (2 * q_s + (1 - q_s) * lam**2 - (1 + q_s) * w**2),
        "Sec 3.2: R_bar^2 - 4*w^2",
    )
    underbrace_lhs = (
        1
        + 4 * w * (lam - w) / R2_sym
        - (1 + qt_s * L_sym * s_sym / 2) / A_sym * R2_m_4w2 / R2_sym
    )
    underbrace_rhs = lam * w * (1 + q_s) / (2 * q_s + (1 - q_s) * lam**2)
    assert_zero(
        underbrace_lhs - underbrace_rhs,
        "Sec 3.2 Eq (3.8): underbrace identity",
    )
    # Check Eq (3.9) at lam = 1
    assert_zero(underbrace_rhs.subs(lam, 1) - w, "Sec 3.2 Eq (3.9): boundary tangent variation = w")

    # Check Eq (3.10) at lam = 1
    # <N, d_L^- z_bar> = -sqrt(1 - R'^2)/R * [2(1 - w) + 2*w*(2*qt + 1 - w)/(2*qt + 1)]
    # Compare with -qt * R * sqrt(1 - R'^2) / (2*qt + 1)
    R2_Lmax = R2_sym.subs(lam, 1)
    bracket_310 = 2 * (1 - w) + 2 * w * (2 * qt_s + 1 - w) / (2 * qt_s + 1)
    assert_zero(
        bracket_310 - qt_s * R2_Lmax / (2 * qt_s + 1),
        "Sec 3.2 Eq (3.10): boundary normal variation = -qt/kappa",
    )

    # 3.3: Eq (3.12) and (3.15)
    chi_s, kap_s, Rd_s = sp.symbols("chi_s kap_s Rd_s", positive=True)
    EA = w**2 / (2 * q_s) + chi_s**2 / 2
    EA_p = w**2 - qt_s * chi_s / kap_s
    f0_max = 1 / (2 * q_s)
    RA_p = (EA_p * f0_max - EA * 1) / f0_max**2
    assert_zero(
        RA_p - (-2 * q_s * chi_s * (qt_s / kap_s + q_s * chi_s)),
        "Sec 3.3 Eq (3.12): R_A'(L_max^-)",
    )
    D_s = Rd_s + w / qt_s
    RB_p = (q_s * D_s / (2 * f0_max**2)) * (2 * f0_max * w - D_s)
    assert_zero(RB_p - 2 * q_s**3 * D_s * (w - Rd_s), "Sec 3.3 Eq (3.15): R_B'(L_max^-)")

    # 3.4: Strict Branch-B monotonicity M_ray^{CVX} and M_ray^{NCVX}
    # Convex
    f0_2_cvx = 1 + lam**2 / qt_s
    s1, s2 = sp.symbols("s1 s2", positive=True)  # s1 = sqrt(1 - lam^2), s2 = sqrt(1 - w^2)
    M_ray_cvx = f0_2_cvx * (lam * w + s1 * s2) - w * lam * (1 + 1 / qt_s)
    M_ray_cvx_claimed = s1 / qt_s * ((qt_s + lam**2) * s2 - lam * w * s1)
    assert_zero(
        (M_ray_cvx - M_ray_cvx_claimed).subs(s1**2, 1 - lam**2),
        "Sec 3.4: M_ray^{CVX}(lam, w)",
    )

    # Nonconvex: T_lin and T_rad^2 - T_lin^2
    f0_2_ncvx = (q_s + (1 - q_s) * lam**2) / q_s
    M_lin = f0_2_ncvx * underbrace_rhs - w * lam / q_s
    T_lin = lam * w * (1 - lam**2) * (1 - q_s) / (2 * q_s + (1 - q_s) * lam**2)
    assert_zero(M_lin + T_lin, "Sec 3.4: Nonconvex T_lin identity")

    T_rad_sq = f0_2_ncvx**2 * R2_m_4w2 * (1 - lam**2) / (4 * A_sym**2)
    diff_sq_claimed = (
        (1 - lam**2)
        / (q_s * (2 * q_s + (1 - q_s) * lam**2))
        * (
            q_s * (1 - lam**2) * (2 * q_s + 3 * (1 - q_s) * lam**2)
            + (lam**2 - w**2) * (q_s * (1 + q_s) + lam**2 * (1 - q_s) * (2 + q_s))
        )
    )
    assert_zero(
        T_rad_sq - T_lin**2 - diff_sq_claimed,
        "Sec 3.4: EXACT positive-sum identity for T_rad^2 - T_lin^2",
    )


def check_numerical_boundary_derivatives():
    print("\n=== HIGH-PRECISION NUMERICAL VERIFICATION OF BOUNDARY DERIVATIVES & ORDERING ===")
    # Check both Convex and Nonconvex ordering (3.3), (3.6) and boundary derivative (3.16)
    def solve_alpha_cvx(q_val):
        qt = q_val / (1 - q_val)
        return mp.findroot(lambda a: mp.pi / 4 - a - qt * mp.tan(a), mp.mpf("0.4"))

    def solve_psi_d_cvx(q_val):
        rhs = (1 - q_val) / (1 + q_val)
        return mp.findroot(lambda p: mp.sin(2 * p) / (2 * p) - rhs, mp.mpf("0.8"))

    def solve_theta_d_ncvx(q_val):
        sq = mp.sqrt(2 * q_val / (1 + q_val))
        vt_cut = mp.pi * sq / 2
        vt_min = mp.atan(sq / mp.sqrt(2 * (2 - sq**2)))
        return mp.findroot(
            lambda t: t / sq - mp.atan(2 * mp.tan(t) / sq),
            (vt_min + vt_cut) / 2,
        )

    def eval_R_cvx(gamma, q_val, L):
        qt = q_val / (1 - q_val)
        f0 = mp.mpf("0.5") + qt * L**2 / 2
        if L == 0:
            return (gamma - 1) ** 2, "0", None
        alpha_L = mp.asin(qt * L)

        def geom(s):
            th = mp.asin(qt * (L - s))
            x = -qt * L * s + qt * s**2 / 2
            y = ((alpha_L + mp.sin(alpha_L) * mp.cos(alpha_L)) - (th + mp.sin(th) * mp.cos(th))) / (2 * qt)
            Tx, Ty = -mp.sin(th), mp.cos(th)
            Nx, Ny = mp.cos(th), mp.sin(th)
            dx, dy = x + gamma - 1, y
            p = dx * Tx + dy * Ty
            chi = dx * Nx + dy * Ny
            h = qt * (L - s) ** 2 / 2 + (dx**2 + dy**2) / 2
            hp = -qt * (L - s) + p
            kap = qt / mp.cos(th)
            return x, y, p, chi, h, hp, kap

        chi_L = geom(L)[3]
        u_d = None
        if chi_L < 0:
            # Find unique root of chi in (0, L)
            lo, hi = mp.mpf("1e-30") * L, L
            for _ in range(220):
                mid = (lo + hi) / 2
                if geom(mid)[3] > 0:
                    lo = mid
                else:
                    hi = mid
            u_d = (lo + hi) / 2
        if u_d is not None:
            _, _, Rd, _, _, _, _ = geom(u_d)
            w_d = qt * (L - u_d)
            if Rd <= w_d:
                D = Rd + L - u_d
                E = q_val * D**2 / 2
                return E / f0, "B", (D, w_d, Rd)
            umax = u_d
        else:
            umax = L
        # Branch A: root of hp in (0, umax)
        lo, hi = mp.mpf("1e-30") * L, umax
        for _ in range(220):
            mid = (lo + hi) / 2
            if geom(mid)[5] < 0:
                lo = mid
            else:
                hi = mid
        s_star = (lo + hi) / 2
        _, _, _, chi_s, h_s, _, kap_s = geom(s_star)
        return h_s / f0, "A", (chi_s, kap_s)

    def eval_R_ncvx(gamma, q_val, L):
        qt = q_val / (1 - q_val)
        f0 = mp.mpf("0.5") + qt * L**2 / 2
        if L == 0:
            return (gamma - 1) ** 2, "0", None
        aq = 2 * q_val / (1 + q_val)
        sq = mp.sqrt(aq)
        A = 1 + qt * L**2 / 2
        c = mp.sqrt(qt * (qt + mp.mpf("0.5")) / A)

        def G0(u):
            return mp.asin(u) / sq - mp.atan2(sq * u, mp.sqrt(max(mp.mpf(0), 1 - u**2)))

        FL = G0(min(mp.mpf(1), c * L))
        phi0 = mp.asin(min(mp.mpf(1), c * L))
        thL = mp.asin(min(mp.mpf(1), qt * L))
        s_cut = L - mp.sin(phi0 - sq * thL) / c

        def geom(s):
            tau = L - s
            R = 2 * mp.sqrt(A - qt * tau**2 / 2)
            Rp = 2 * qt * tau / R
            al = FL - G0(c * tau)
            x = 2 - R * mp.cos(al)
            y = R * mp.sin(al)
            Th = al - mp.asin(Rp)
            Tx, Ty = mp.sin(Th), mp.cos(Th)
            Nx, Ny = mp.cos(Th), -mp.sin(Th)
            dx, dy = x + gamma - 1, y
            p = dx * Tx + dy * Ty
            chi = dx * Nx + dy * Ny
            h = qt * tau**2 / 2 + (dx**2 + dy**2) / 2
            hp = -qt * tau + p
            kap = (2 * qt + 1) / (R * mp.sqrt(1 - Rp**2))
            return x, y, p, chi, h, hp, kap

        chi_cut = geom(s_cut)[3]
        u_d = None
        if chi_cut < 0:
            lo, hi = mp.mpf("1e-30") * s_cut, s_cut
            for _ in range(220):
                mid = (lo + hi) / 2
                if geom(mid)[3] > 0:
                    lo = mid
                else:
                    hi = mid
            u_d = (lo + hi) / 2
        if u_d is not None:
            _, _, Rd, _, _, _, _ = geom(u_d)
            w_d = qt * (L - u_d)
            if Rd <= w_d:
                D = Rd + L - u_d
                E = q_val * D**2 / 2
                return E / f0, "B", (D, w_d, Rd)
            umax = u_d
        else:
            umax = s_cut
        lo, hi = mp.mpf("1e-30") * umax, umax
        for _ in range(220):
            mid = (lo + hi) / 2
            if geom(mid)[5] < 0:
                lo = mid
            else:
                hi = mid
        s_star = (lo + hi) / 2
        _, _, _, chi_s, h_s, _, kap_s = geom(s_star)
        return h_s / f0, "A", (chi_s, kap_s)

    for q_str in ["0.05", "0.25", "0.5", "0.75", "0.95"]:
        q_val = mp.mpf(q_str)
        qt = q_val / (1 - q_val)
        Lmax = 1 / qt
        gc = 2 / (1 + q_val)
        g_crit_cvx = (2 * q_val - 1 + mp.sqrt(1 + 4 * q_val - 4 * q_val**2)) / (2 * q_val)
        g_crit_ncvx = (1 + mp.sqrt((9 - 7 * q_val) / (1 + q_val))) / 2

        al = solve_alpha_cvx(q_val)
        g_cvx_star = 1 + mp.cos(2 * al) / (2 * qt)
        psi_d = solve_psi_d_cvx(q_val)
        g_split_cvx = 1 + mp.sin(psi_d) ** 2 / (2 * qt) - mp.cos(psi_d) ** 2
        th_d = solve_theta_d_ncvx(q_val)
        g_split_ncvx = mp.sqrt(4 + 2 / qt - (3 + 2 / qt) * mp.cos(th_d) ** 2) - 1

        # Verify strict orderings (3.3) and (3.6)
        assert 1 < g_split_cvx < gc < g_cvx_star < g_crit_cvx < 2 - q_val
        assert 1 < g_split_ncvx < gc < g_crit_ncvx < 2 - q_val

        # Verify boundary derivative formula (3.16) in all 3 regimes for BOTH classes
        # Note R is C^{1,1/2} at L = L_max (due to sqrt(1 - lambda^2) ~ sqrt(L_max - L)),
        # so one-sided FD error is O(sqrt(h_fd)); at h_fd = 1e-30*Lmax (with 50-digit mpmath)
        # we get < 1e-13 directly, and sqrt(h)-Richardson cancels the sqrt(h) term to < 1e-22!
        h_fd = mp.mpf("1e-30") * Lmax
        for cls_name, eval_fn, g_sp in [
            ("CVX", eval_R_cvx, g_split_cvx),
            ("NCVX", eval_R_ncvx, g_split_ncvx),
        ]:
            tests = [
                ("B", (1 + g_sp) / 2),
                ("SPLIT", g_sp),
                ("A", (g_sp + (2 - q_val)) / 2),
            ]
            for expected_reg, gam in tests:
                R0, reg, info = eval_fn(gam, q_val, Lmax)
                Rm1, _, _ = eval_fn(gam, q_val, Lmax - h_fd)
                Rm4, _, _ = eval_fn(gam, q_val, Lmax - 4 * h_fd)
                # R(Lmax - h) = R0 - R'*h + c*h^(3/2) + O(h^2)
                # D(h) = (R0 - R(Lmax - h))/h = R' - c*sqrt(h) + O(h)
                # 2*D(h) - D(4h) = R' + O(h)
                D1 = (R0 - Rm1) / h_fd
                D4 = (R0 - Rm4) / (4 * h_fd)
                dR_fd = 2 * D1 - D4
                if expected_reg == "B":
                    assert reg == "B"
                    D, w_d, Rd = info
                    dR_formula = 2 * q_val**3 * D * (w_d - Rd)
                    assert dR_formula > 0
                elif expected_reg == "SPLIT":
                    dR_formula = mp.mpf(0)
                else:
                    assert reg == "A"
                    chi_s, kap_s = info
                    dR_formula = -2 * q_val * chi_s * (qt / kap_s + q_val * chi_s)
                    assert dR_formula < 0
                err = abs(dR_fd - dR_formula)
                tol = mp.mpf("1e-18") * (1 + abs(dR_formula))
                assert err < tol, f"{cls_name} q={q_str} {expected_reg}: err={err}"

            # Also verify L -> 0+ continuity & Branch-B exclusion for L < (1 - q)*(gamma - 1)
            gam_b = (1 + g_sp) / 2
            L_small = mp.mpf("0.1") * min(Lmax, (1 - q_val) * (gam_b - 1))
            R_small, reg_small, _ = eval_fn(gam_b, q_val, L_small)
            assert reg_small == "A", f"Expected Branch A for small L, got {reg_small}"
            L_tiny = mp.mpf("1e-12") * Lmax
            R_tiny, reg_tiny, _ = eval_fn(gam_b, q_val, L_tiny)
            assert reg_tiny == "A"
            assert abs(R_tiny - (gam_b - 1) ** 2) < mp.mpf("1e-20")

            # Also find interior A/B transition L_0 in (0, Lmax) for gam_b (Branch A at small L, Branch B at Lmax)
            # and verify C^1 continuity of R'(L) across L_0!
            lo_L, hi_L = L_small, Lmax
            for _ in range(140):
                mid_L = (lo_L + hi_L) / 2
                _, r_mid, _ = eval_fn(gam_b, q_val, mid_L)
                if r_mid == "A":
                    lo_L = mid_L
                else:
                    hi_L = mid_L
            L0 = (lo_L + hi_L) / 2
            dh = mp.mpf("1e-16") * Lmax
            Ra_1, reg_a, _ = eval_fn(gam_b, q_val, L0 - dh)
            Ra_2, _, _ = eval_fn(gam_b, q_val, L0 - 2 * dh)
            Rb_1, reg_b, _ = eval_fn(gam_b, q_val, L0 + dh)
            Rb_2, _, _ = eval_fn(gam_b, q_val, L0 + 2 * dh)
            assert reg_a == "A" and reg_b == "B"
            dR_left = (Ra_1 - Ra_2) / dh
            dR_right = (Rb_2 - Rb_1) / dh
            assert abs(dR_left - dR_right) < mp.mpf("1e-12") * (1 + abs(dR_left))
            assert dR_right > 0  # Sec 3.4: strict Branch-B monotonicity!
    print("[PASS-MPMATH] Sec 3.1/3.3/3.4: orderings, boundary derivative (3.16) to <1e-18, L->0+ continuity, and interior A/B C^1 smoothness verified!", flush=True)

    # Also verify Part 1.3 upper bound E_arc(L, s_F(L))/f_0(L) <= tan^2(alpha) numerically
    for q_str in ["0.01", "0.2", "0.5", "0.8", "0.99"]:
        q_val = mp.mpf(q_str)
        qt = q_val / (1 - q_val)
        Lmax = 1 / qt
        al = solve_alpha_cvx(q_val)
        t = mp.tan(al)
        g_star = 1 + mp.cos(2 * al) / (2 * qt)
        L_star = mp.cos(al) / qt
        for frac in ["0.05", "0.3", "0.7", "1.0"]:
            L = mp.mpf(frac) * Lmax
            sF = (1 - t) * L
            alL = mp.asin(min(mp.mpf(1), qt * L))
            thF = mp.asin(qt * (L - sF))
            xF = -qt * L * sF + qt * sF**2 / 2
            yF = ((alL + mp.sin(alL) * mp.cos(alL)) - (thF + mp.sin(thF) * mp.cos(thF))) / (2 * qt)
            Earc = qt * (L - sF) ** 2 / 2 + ((xF + g_star - 1) ** 2 + yF**2) / 2
            f0 = mp.mpf("0.5") + qt * L**2 / 2
            assert Earc / f0 <= t**2 + mp.mpf("1e-40")
            chiF = (xF + g_star - 1) * mp.cos(thF) + yF * mp.sin(thF)
            assert chiF > 0
        # Equality at L = L*
        sF = (1 - t) * L_star
        alL = mp.asin(qt * L_star)
        thF = mp.asin(qt * (L_star - sF))
        xF = -qt * L_star * sF + qt * sF**2 / 2
        yF = ((alL + mp.sin(alL) * mp.cos(alL)) - (thF + mp.sin(thF) * mp.cos(thF))) / (2 * qt)
        Earc = qt * (L_star - sF) ** 2 / 2 + ((xF + g_star - 1) ** 2 + yF**2) / 2
        f0 = mp.mpf("0.5") + qt * L_star**2 / 2
        assert abs(Earc / f0 - t**2) < mp.mpf("1e-45")
    print("[PASS-MPMATH] Part 1.3: E_arc(L, s_F(L))/f_0(L) <= tan^2(alpha) & chi_cvx(s_F) > 0 verified to 45 digits!")


if __name__ == "__main__":
    check_part1()
    check_part2()
    check_part3()
    check_numerical_boundary_derivatives()
    print("\nALL L8 SYMBOLIC, EXACT RATIONAL, AND HIGH-PRECISION CHECKS PASSED WITH ZERO RESIDUAL!")

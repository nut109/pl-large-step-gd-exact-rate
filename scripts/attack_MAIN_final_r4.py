#!/usr/bin/env python3
"""
Fresh Blind Adversarial Verification Script for Master Theorem MAIN.
Runs remotely (CPU-only) on renfashen@10.120.17.132.
Independently checks ALL symbolic identities, derivatives, limits, inequalities,
branch interfaces, endpoint expansions, Chebyshev reductions, and quoted benchmarks.
"""

import sys
import math
import traceback
from fractions import Fraction
import sympy as sp
import mpmath as mp

mp.mp.dps = 50  # 50 decimal digits precision

FAILURES = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f" :: {detail}" if detail else ""))
    if not cond:
        FAILURES.append((name, detail))


# ==============================================================================
# PART 1: EXACT SYMBOLIC VERIFICATION (SymPy)
# ==============================================================================
def run_symbolic_checks():
    print("\n" + "=" * 72)
    print("PART 1: EXACT SYMBOLIC VERIFICATION (SymPy)")
    print("=" * 72)

    q, g, L, s, eps = sp.symbols("q gamma L s eps", positive=True)
    qt = q / (1 - q)
    alpha_q = 2 * q / (1 + q)
    omega_q = sp.sqrt((1 + q) / (2 * q))

    # Section 0 identities
    check("S0: 1+qt == 1/(1-q)", sp.simplify(1 + qt - 1 / (1 - q)) == 0)
    check("S0: qt/(1+qt) == q", sp.simplify(qt / (1 + qt) - q) == 0)
    check("S0: alpha_q == 2*qt/(2*qt+1)", sp.simplify(alpha_q - 2 * qt / (2 * qt + 1)) == 0)
    check("S0: 1-alpha_q == 1/(2*qt+1)", sp.simplify((1 - alpha_q) - 1 / (2 * qt + 1)) == 0)
    check("S0: omega_q^2 == (2*qt+1)/(2*qt)", sp.simplify(omega_q**2 - (2 * qt + 1) / (2 * qt)) == 0)

    A = 1 + qt * L**2 / 2
    c = sp.sqrt(qt * (qt + sp.Rational(1, 2)) / A)
    tau = L - s
    R_bar_sq = 4 * (A - qt * tau**2 / 2)
    check("S0: R_bar^2 alt form", sp.simplify(R_bar_sq - (4 + 2 * qt * s * (2 * L - s))) == 0)
    check("S0: 1 - c^2*L^2 == (1 - (qt*L)^2)/A", sp.simplify(1 - c**2 * L**2 - (1 - (qt * L) ** 2) / A) == 0)
    check("S0: sqrt(alpha_q)*c == qt/sqrt(A)", sp.simplify((sp.sqrt(alpha_q) * c) ** 2 - qt**2 / A) == 0)
    check(
        "S0: c*(1-alpha_q)/sqrt(alpha_q) == 1/(2*sqrt(A))",
        sp.simplify((c * (1 - alpha_q) / sp.sqrt(alpha_q)) ** 2 - 1 / (4 * A)) == 0,
    )
    R_s_sq = 4 * qt**2 * tau**2 / R_bar_sq
    check(
        "S0: 1 - R_s^2 == 4*A*(1 - c^2*tau^2)/R_bar^2",
        sp.simplify((1 - R_s_sq) - 4 * A * (1 - c**2 * tau**2) / R_bar_sq) == 0,
    )

    # Section 2.1: Critical boundaries & asymptotics
    P_ncvx = (1 + q) * g**2 - (1 + q) * g - 2 * (1 - q)
    P_cvx = q * g**2 + (1 - 2 * q) * g - 2 * (1 - q)
    g_cusp = 2 / (1 + q)
    g_cvx = (2 * q - 1 + sp.sqrt(1 + 4 * q - 4 * q**2)) / (2 * q)
    g_ncvx = (1 + sp.sqrt((9 - 7 * q) / (1 + q))) / 2

    check("S2.1: P_ncvx(g_ncvx)==0", sp.simplify(P_ncvx.subs(g, g_ncvx)) == 0)
    check("S2.1: P_cvx(g_cvx)==0", sp.simplify(P_cvx.subs(g, g_cvx)) == 0)
    check("S2.1: P_ncvx(2-q) == q*(1-q)^2", sp.simplify(P_ncvx.subs(g, 2 - q) - q * (1 - q) ** 2) == 0)
    check("S2.1: P_cvx(2-q) == q*(1-q)^2", sp.simplify(P_cvx.subs(g, 2 - q) - q * (1 - q) ** 2) == 0)
    check("S2.1: P_ncvx(2) == 4*q", sp.simplify(P_ncvx.subs(g, 2) - 4 * q) == 0)
    check("S2.1: P_cvx(2) == 2*q", sp.simplify(P_cvx.subs(g, 2) - 2 * q) == 0)

    # Taylor expansions as q -> 0+
    s_cusp_0 = sp.series(g_cusp, q, 0, 3).removeO()
    s_cvx_0 = sp.series(g_cvx, q, 0, 3).removeO()
    s_ncvx_0 = sp.series(g_ncvx, q, 0, 3).removeO()
    check("S2.1: g_cusp(q->0)", sp.simplify(s_cusp_0 - (2 - 2 * q + 2 * q**2)) == 0, str(s_cusp_0))
    check("S2.1: g_cvx(q->0)", sp.simplify(s_cvx_0 - (2 - 2 * q + 4 * q**2)) == 0, str(s_cvx_0))
    check(
        "S2.1: g_ncvx(q->0)",
        sp.simplify(s_ncvx_0 - (2 - sp.Rational(4, 3) * q + sp.Rational(20, 27) * q**2)) == 0,
        str(s_ncvx_0),
    )

    # Taylor expansions as q = 1 - eps -> 1-
    s_cusp_1 = sp.series(g_cusp.subs(q, 1 - eps), eps, 0, 3).removeO()
    s_cvx_1 = sp.series(g_cvx.subs(q, 1 - eps), eps, 0, 3).removeO()
    s_ncvx_1 = sp.series(g_ncvx.subs(q, 1 - eps), eps, 0, 3).removeO()
    check(
        "S2.1: g_cusp(1-eps)",
        sp.simplify(s_cusp_1 - (1 + eps / 2 + eps**2 / 4)) == 0,
        str(s_cusp_1),
    )
    check(
        "S2.1: g_cvx(1-eps)",
        sp.simplify(s_cvx_1 - (1 + eps - eps**2)) == 0,
        str(s_cvx_1),
    )
    check(
        "S2.1: g_ncvx(1-eps)",
        sp.simplify(s_ncvx_1 - (1 + eps - eps**2 / 2)) == 0,
        str(s_ncvx_1),
    )

    # Section 2.2 & 2.3: g_0, h_1 derivatives & endpoint values
    g0_1 = (qt * L**2 + (1 - g) ** 2) / (1 + qt * L**2)
    g0_2 = q * (L + 1 - g) ** 2 / (1 + qt * L**2)
    check(
        "S2.2: g0 join continuity",
        sp.simplify((g0_1 - g0_2).subs(L, (1 - g) / qt)) == 0,
    )
    check(
        "S2.2: g0_1'",
        sp.simplify(sp.diff(g0_1, L) - 2 * qt * L * (1 - (1 - g) ** 2) / (1 + qt * L**2) ** 2) == 0,
    )
    check(
        "S2.2: g0_2'",
        sp.simplify(sp.diff(g0_2, L) - 2 * q * (L + 1 - g) * (1 - qt * (1 - g) * L) / (1 + qt * L**2) ** 2) == 0,
    )
    check(
        "S2.2: g0(1/qt) == (1-g*q)^2",
        sp.simplify(g0_2.subs(L, 1 / qt) - (1 - g * q) ** 2) == 0,
    )

    h1_2 = q * (L + g - 1) ** 2 / (1 + qt * L**2)
    check(
        "S2.3: h1(1/qt) == (1-(2-g)*q)^2",
        sp.simplify(h1_2.subs(L, 1 / qt) - (1 - (2 - g) * q) ** 2) == 0,
    )

    # Section 2.3 & 2.4: beta(gamma, q) & 5-line elimination
    beta = -g * q * P_ncvx / ((1 - q) * ((1 + q) * g + 1 - q))
    check(
        "S2.3: beta*(1/qt)^2/(1+1/qt)",
        sp.simplify(beta * (1 / qt) ** 2 / (1 + 1 / qt) - g * (1 - q) * (-P_ncvx) / ((1 + q) * g + 1 - q)) == 0,
    )

    # Direct check of 5-line algebraic elimination (ncvx & cvx)
    s_ncvx = 2 * g * q * L / ((1 + q) * g + 1 - q)
    s_cvx = g * q * L / (1 - q + g * q)
    expr_ncvx = (
        qt / 2 * (L - s) ** 2
        - qt / 2 * (g - 1) ** 2 * L**2
        + s**2 / 2
        + (g - 1) * (s**2 / 4 - qt * L * s + qt * s**2 / 2)
    )
    check(
        "S2.4: ncvx 5-line elimination",
        sp.simplify(
            expr_ncvx.subs(s, s_ncvx) + g * q * L**2 * P_ncvx / (2 * (1 - q) * ((1 + q) * g + 1 - q))
        )
        == 0,
    )
    expr_cvx = (
        qt / 2 * (L - s) ** 2
        - qt / 2 * (g - 1) ** 2 * L**2
        + s**2 / 2
        + (g - 1) * (-qt * L * s + qt * s**2 / 2)
    )
    check(
        "S2.4: cvx 5-line elimination",
        sp.simplify(expr_cvx.subs(s, s_cvx) + g * q * L**2 * P_cvx / (2 * (1 - q) * (1 - q + g * q))) == 0,
    )

    # Proposition 4.1: Direct symbolic differentiation
    # Use qt as positive symbol directly for cleaner algebraic simplification
    qt_s, L_s, s_s = sp.symbols("qt_s L_s s_s", positive=True)
    A_s = 1 + qt_s * L_s**2 / 2
    c_s = sp.sqrt(qt_s * (qt_s + sp.Rational(1, 2)) / A_s)
    al_s = 2 * qt_s / (2 * qt_s + 1)
    tau_s = L_s - s_s
    R_s_expr = 2 * sp.sqrt(A_s - qt_s * tau_s**2 / 2)
    check(
        "P4.1: dR_bar/dL",
        sp.simplify(sp.diff(R_s_expr, L_s) - 2 * qt_s * s_s / R_s_expr) == 0,
    )
    check(
        "P4.1: d(c*L)/dL == c/A",
        sp.simplify(sp.diff(c_s * L_s, L_s) - c_s / A_s) == 0,
    )
    check(
        "P4.1: d(c*(L-s))/dL == c*(1+qt*L*s/2)/A",
        sp.simplify(sp.diff(c_s * tau_s, L_s) - c_s * (1 + qt_s * L_s * s_s / 2) / A_s) == 0,
    )
    # Shared identity
    check(
        "P4.1: shared identity A*s + (1+qt*L*s/2)*tau == L*R_bar^2/4",
        sp.simplify(A_s * s_s + (1 + qt_s * L_s * s_s / 2) * tau_s - L_s * R_s_expr**2 / 4) == 0,
    )

    # Theorem 4.3(1): Cancellation (4.9)
    u_d = sp.symbols("u_d", positive=True)
    lhs_49 = (1 + qt_s * L_s**2) * c_s**2 * L_s * (L_s - u_d) - qt_s * L_s * (1 + qt_s) * (L_s - u_d)
    rhs_49 = -qt_s * L_s * (L_s - u_d) * (1 - (qt_s * L_s) ** 2) / (2 * A_s)
    check("T4.3(1): eq (4.9) cancellation", sp.simplify(lhs_49 - rhs_49) == 0)

    # Theorem 4.3(3) Part B algebraic identities
    w = sp.symbols("omega", positive=True)
    check(
        "T4.3(3)B: 4*w^2 - (3 - 1/w^2)^2 identity",
        sp.simplify(4 * w**2 - (3 - 1 / w**2) ** 2 - (4 * w**2 - 1) * (w**2 - 1) ** 2 / w**4) == 0,
    )
    y = sp.symbols("y", positive=True)
    t_var = sp.pi / 4 - y
    k_expr = sp.cos(2 * y) / (2 * sp.sqrt(2) * sp.cos(y))
    k_t = sp.sin(t_var) * sp.cos(t_var) / (sp.cos(t_var) + sp.sin(t_var))
    check("T4.3(3)B: k(t) trigonometric identity", sp.simplify(sp.trigsimp(k_expr - k_t)) == 0)
    f_y = y / sp.sin(y)
    f_yy = sp.diff(f_y, y, 2)
    check(
        "T4.3(3)B: (y/sin y)'' formula",
        sp.simplify(sp.trigsimp(f_yy - (y * (1 + sp.cos(y) ** 2) - sp.sin(2 * y)) / sp.sin(y) ** 3)) == 0,
    )
    num_yy = y * (1 + sp.cos(y) ** 2) - sp.sin(2 * y)
    check(
        "T4.3(3)B: d/dy(numerator of (y/sin y)'')",
        sp.simplify(sp.trigsimp(sp.diff(num_yy, y) - sp.sin(y) * (3 * sp.sin(y) - 2 * y * sp.cos(y)))) == 0,
    )
    check(
        "T4.3(3)B: tangent slope of sqrt(2)*y/sin(y) at pi/4",
        sp.simplify(sp.diff(sp.sqrt(2) * f_y, y).subs(y, sp.pi / 4) - 2 * (1 - sp.pi / 4)) == 0,
    )
    t_s = sp.symbols("t_s", positive=True)
    s_t = sp.sin(t_s) + sp.cos(t_s)
    k_s = sp.sin(t_s) * sp.cos(t_s) / s_t
    check("T4.3(3)B: k(t) == (s(t)-1/s(t))/2", sp.simplify(sp.trigsimp(k_s - (s_t - 1 / s_t) / 2)) == 0)
    k_diff_raw = sp.diff(k_s, t_s, 2) - (-sp.Rational(1, 2) * (1 + 1 / s_t**2) * s_t - sp.diff(s_t, t_s) ** 2 / s_t**3)
    # Substitute S = sin(t), C = cos(t) and reduce numerator mod (S^2 + C^2 - 1)
    S, C = sp.symbols("S C")
    num_k, den_k = sp.fraction(sp.together(k_diff_raw.subs({sp.sin(t_s): S, sp.cos(t_s): C})))
    _, rem_k = sp.div(sp.Poly(sp.expand(num_k), S, C), sp.Poly(S**2 + C**2 - 1, S, C))
    check(
        "T4.3(3)B: k''(t) formula (exact algebraic mod S^2+C^2=1)",
        rem_k.as_expr() == 0,
        f"rem={rem_k.as_expr()}",
    )
    check(
        "T4.3(3)B: exact rational inequality 774/1775 < 47/105",
        Fraction(144, 71) * (1 - Fraction(314, 400)) == Fraction(774, 1775)
        and Fraction(774, 1775) < Fraction(47, 105)
        and Fraction(141, 315) == Fraction(47, 105),
    )

    # Proposition 4.4: q=1/7 and q=1/17 closed forms
    # q = 1/7 (omega=2)
    c1 = 2 / (g + 1)
    c2 = 2 * c1**2 - 1
    r_1_7 = ((1 + sp.Rational(1, 7)) * c1 - sp.Rational(1, 7) * (g + 1) * c2) ** 2
    check(
        "P4.4: R(g, 1/7, 6) formula (4.13)",
        sp.simplify(r_1_7 - ((g**2 + 2 * g + 9) / (7 * (g + 1))) ** 2) == 0,
    )
    # q = 1/17 (omega=3)
    x3 = sp.sqrt((g + 7) / (g + 1)) / 2
    c3 = 4 * x3**3 - 3 * x3
    r_1_17 = ((1 + sp.Rational(1, 17)) * x3 - sp.Rational(1, 17) * (g + 1) * c3) ** 2
    check(
        "P4.4: R(g, 1/17, 16) formula (4.14)",
        sp.simplify(r_1_17 - (g + 7) ** 3 / (289 * (g + 1))) == 0,
    )

    # Theorem 4.2 Step 3: Symbolic check of left-endpoint coefficient
    s_ncvx_coeff = 2 * g * q / ((1 + q) * g + 1 - q)
    deriv_coeff = 2 * qt * ((1 - (g - 1) ** 2) - g * s_ncvx_coeff)
    check(
        "T4.2 Step 3: 2*qt*((1-(g-1)^2) - g*s_ncvx/L) == 2*beta",
        sp.simplify(deriv_coeff - 2 * beta) == 0,
    )


# ==============================================================================
# PART 2: HIGH-PRECISION MPMATH ENGINE FOR L2 / E_exact / R
# ==============================================================================
def make_params(q):
    q = mp.mpf(q)
    qt = q / (1 - q)
    alpha_q = 2 * q / (1 + q)
    omega_q = 1 / mp.sqrt(alpha_q)
    return q, qt, alpha_q, omega_q


def curve_state(s, L, q):
    """Return dictionary of all L2 curve quantities at (s, L) with 50-digit precision."""
    q, qt, alpha_q, omega_q = make_params(q)
    s = mp.mpf(s)
    L = mp.mpf(L)
    tau = L - s
    A = 1 + (qt / 2) * L**2
    c = mp.sqrt(qt * (qt + mp.mpf("0.5")) / A)
    R_bar = 2 * mp.sqrt(A - (qt / 2) * tau**2)
    R_s = 2 * qt * tau / R_bar

    def F_L(t):
        ct = c * t
        ct_clamped = min(ct, mp.mpf(1))
        rad = mp.sqrt(max(mp.mpf(0), 1 - ct_clamped**2))
        return mp.asin(ct_clamped) / mp.sqrt(alpha_q) - mp.atan2(mp.sqrt(alpha_q) * ct_clamped, rad)

    alpha_bar = F_L(L) - F_L(tau)
    cL = min(c * L, mp.mpf(1))
    ctau = min(c * tau, mp.mpf(1))
    dphi = mp.asin(cL) - mp.asin(ctau)
    qtL = min(qt * L, mp.mpf(1))
    Theta = omega_q * dphi - mp.asin(qtL)
    x_bar = 2 - R_bar * mp.cos(alpha_bar)
    y_bar = R_bar * mp.sin(alpha_bar)
    Tx = mp.sin(Theta)
    Ty = mp.cos(Theta)
    Nx = mp.cos(Theta)
    Ny = -mp.sin(Theta)
    W_s = mp.sqrt(max(mp.mpf(0), 1 - R_s**2))
    W_L = mp.sqrt(max(mp.mpf(0), 1 - qtL**2))
    kappa = c / (mp.sqrt(alpha_q) * mp.sqrt(1 - ctau**2)) if ctau < 1 else mp.inf
    return dict(
        A=A, c=c, R_bar=R_bar, R_s=R_s, alpha_bar=alpha_bar, dphi=dphi,
        Theta=Theta, x=x_bar, y=y_bar, Tx=Tx, Ty=Ty, Nx=Nx, Ny=Ny,
        W_s=W_s, W_L=W_L, kappa=kappa, tau=tau,
    )


def s_cut_exact(L, q):
    q, qt, alpha_q, omega_q = make_params(q)
    L = mp.mpf(L)
    if L == 0:
        return mp.mpf(0)
    A = 1 + (qt / 2) * L**2
    c = mp.sqrt(qt * (qt + mp.mpf("0.5")) / A)
    qtL = min(qt * L, mp.mpf(1))
    delta = mp.sqrt(alpha_q) * mp.asin(qtL)
    cL = min(c * L, mp.mpf(1))
    return 2 * L * mp.sin(delta / 2) ** 2 + mp.sqrt(max(mp.mpf(0), 1 - cL**2)) / c * mp.sin(delta)


def chi_p_hs(s, L, gamma, q):
    st = curve_state(s, L, q)
    gamma = mp.mpf(gamma)
    q, qt, alpha_q, omega_q = make_params(q)
    dx = st["x"] - (1 - gamma)
    dy = st["y"]
    chi = dx * st["Nx"] + dy * st["Ny"]
    p = dx * st["Tx"] + dy * st["Ty"]
    hs = -qt * (L - s) + p
    h = (qt / 2) * (L - s) ** 2 + mp.mpf("0.5") * (dx**2 + dy**2)
    return chi, p, hs, h, st


def eval_exact(gamma, q, L):
    """Evaluate E_exact, R, branch, u_0, s_star, u_d, R_d, s_cut at (gamma, q, L)."""
    gamma = mp.mpf(gamma)
    q_m, qt, alpha_q, omega_q = make_params(q)
    L = mp.mpf(L)
    if L == 0:
        E = mp.mpf("0.5") * (gamma - 1) ** 2
        return dict(E=E, R=(gamma - 1) ** 2, branch="ZERO", u_0=mp.mpf(0), s_star=mp.mpf(0), u_d=None, R_d=None, s_cut=mp.mpf(0))

    sc = s_cut_exact(L, q_m)
    chi_sc, p_sc, _, _, _ = chi_p_hs(sc, L, gamma, q_m)

    # Determine if u_d exists in (0, sc]
    u_d = None
    R_d = None
    if chi_sc <= 0:
        # Find root of chi on (0, sc]; careful at L = 1/qt where chi(0) = 0 and chi > 0 on (0, delta1]
        if chi_sc == 0:
            u_d = sc
        else:
            # Find a left bracket where chi > 0
            a = sc * mp.mpf("1e-12")
            while a > mp.mpf("1e-45"):
                c_a, _, _, _, _ = chi_p_hs(a, L, gamma, q_m)
                if c_a > 0:
                    break
                a /= 10
            # Bisection for 100% reliability (no overshoot)
            lo, hi = a, sc
            tol = mp.mpf("1e-44") * max(mp.mpf(1), sc)
            for _ in range(180):
                mid = (lo + hi) / 2
                if hi - lo <= tol:
                    break
                c_m, _, _, _, _ = chi_p_hs(mid, L, gamma, q_m)
                if c_m > 0:
                    lo = mid
                else:
                    hi = mid
            u_d = (lo + hi) / 2
        _, p_ud, _, _, st_ud = chi_p_hs(u_d, L, gamma, q_m)
        R_d = mp.hypot(st_ud["x"] - (1 - gamma), st_ud["y"])

    # Branch decision
    if u_d is not None and u_d < sc and R_d <= qt * (L - u_d):
        branch = "B"
        u_0 = u_d
        s_star = (qt * L + u_d - R_d) / (1 + qt)
        D = R_d + L - u_d
        E = (q_m / 2) * D**2
        chi_u0 = mp.mpf(0)
        st_u0 = curve_state(u_0, L, q_m)
    else:
        branch = "A"
        u_max = u_d if u_d is not None else sc
        # Root of h_s on (0, u_max): h_s(0) < 0, h_s(u_max) > 0, strictly increasing
        lo, hi = mp.mpf(0), u_max
        tol = mp.mpf("1e-44") * max(mp.mpf(1), u_max)
        for _ in range(180):
            mid = (lo + hi) / 2
            if hi - lo <= tol:
                break
            _, _, hs_m, _, _ = chi_p_hs(mid, L, gamma, q_m)
            if hs_m < 0:
                lo = mid
            else:
                hi = mid
        s_star = (lo + hi) / 2
        u_0 = s_star
        chi_u0, _, _, E, st_u0 = chi_p_hs(s_star, L, gamma, q_m)

    denom = mp.mpf("0.5") + (qt / 2) * L**2
    R_val = E / denom
    dE_dL = qt * (L - s_star) * mp.cos(st_u0["dphi"]) - mp.sqrt(alpha_q) * chi_u0 * mp.sin(st_u0["dphi"])
    dR_dL = 2 * ((1 + qt * L**2) * dE_dL - 2 * qt * L * E) / (1 + qt * L**2) ** 2
    return dict(
        E=E, R=R_val, branch=branch, u_0=u_0, s_star=s_star, u_d=u_d, R_d=R_d,
        s_cut=sc, chi_u0=chi_u0, dE_dL=dE_dL, dR_dL=dR_dL, st_u0=st_u0,
    )


def solve_phi_sat(q):
    q_m, qt, alpha_q, omega_q = make_params(q)
    lo, hi = mp.mpf("1e-30"), mp.pi / (2 * omega_q) - mp.mpf("1e-30")
    for _ in range(180):
        mid = (lo + hi) / 2
        if mp.tan(omega_q * mid) / mp.tan(mid) < 2 * omega_q:
            lo = mid
        else:
            hi = mid
    phi_sat = (lo + hi) / 2
    gamma_sat = mp.cos(phi_sat) / mp.cos(omega_q * phi_sat) - 1
    return phi_sat, gamma_sat


def solve_phi_d(gamma, q):
    q_m, qt, alpha_q, omega_q = make_params(q)
    gamma = mp.mpf(gamma)
    target = 2 * omega_q / (gamma + 1)
    lo, hi = mp.mpf("1e-30"), mp.pi / (2 * omega_q) - mp.mpf("1e-30")
    # F_omega is strictly decreasing
    for _ in range(180):
        mid = (lo + hi) / 2
        if mp.sin(omega_q * mid) / mp.sin(mid) > target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# ==============================================================================
# PART 2 TESTS: GEOMETRY, PROP 4.1, THM 4.2, INTERFACES, ENDPOINTS
# ==============================================================================
def run_prop41_thm42_checks():
    print("\n" + "=" * 72)
    print("PART 2: PROP 4.1, THM 4.2, BRANCH BOUNDS & INTERFACES (50-digit mpmath)")
    print("=" * 72)

    # 2A: Check Prop 4.1 formulas against central finite differences
    max_err_41 = mp.mpf(0)
    h = mp.mpf("1e-18")
    for q_str in ["0.01", "1/7", "0.25", "0.5", "0.9", "0.99"]:
        q_m = mp.mpf(Fraction(q_str).numerator) / Fraction(q_str).denominator if "/" in q_str else mp.mpf(q_str)
        _, qt, alpha_q, _ = make_params(q_m)
        Lmax = 1 / qt
        for l_frac in [mp.mpf("0.1"), mp.mpf("0.5"), mp.mpf("0.9"), mp.mpf("0.99")]:
            L = l_frac * Lmax
            sc = s_cut_exact(L, q_m)
            # Also check s_cut formula solves Theta == 0 and y_bar(s_cut) == 2*qt*(L - s_cut)
            st_sc = curve_state(sc, L, q_m)
            err_th = abs(st_sc["Theta"])
            err_y = abs(st_sc["y"] - 2 * qt * (L - sc))
            if err_th > 1e-40 or err_y > 1e-40:
                check(f"s_cut check q={q_str} L/Lmax={l_frac}", False, f"err_th={err_th}, err_y={err_y}")
            for s_frac in [mp.mpf("0.2"), mp.mpf("0.7")]:
                s = s_frac * sc
                st0 = curve_state(s, L, q_m)
                stp = curve_state(s, L + h, q_m)
                stm = curve_state(s, L - h, q_m)
                dR_fd = (stp["R_bar"] - stm["R_bar"]) / (2 * h)
                da_fd = (stp["alpha_bar"] - stm["alpha_bar"]) / (2 * h)
                dx_fd = (stp["x"] - stm["x"]) / (2 * h)
                dy_fd = (stp["y"] - stm["y"]) / (2 * h)
                dTh_fd = (stp["Theta"] - stm["Theta"]) / (2 * h)

                dR_ex = 2 * qt * s / st0["R_bar"]
                da_ex = st0["W_L"] / (2 * st0["A"]) - (1 + qt * L * s / 2) * st0["W_s"] / (st0["A"] * st0["R_bar"])
                zL_T_ex = mp.cos(st0["dphi"]) - 1
                zL_N_ex = -mp.sqrt(alpha_q) * mp.sin(st0["dphi"])
                dTh_ex = st0["W_L"] / (2 * st0["A"]) - (1 + qt * L * s / 2) / st0["A"] * st0["kappa"]

                zL_T_fd = dx_fd * st0["Tx"] + dy_fd * st0["Ty"]
                zL_N_fd = dx_fd * st0["Nx"] + dy_fd * st0["Ny"]
                err = max(abs(dR_fd - dR_ex), abs(da_fd - da_ex), abs(zL_T_fd - zL_T_ex), abs(zL_N_fd - zL_N_ex), abs(dTh_fd - dTh_ex))
                if err > max_err_41:
                    max_err_41 = err
    check("Prop 4.1 (4.1)-(4.3b) vs 50-digit FD (48 points)", max_err_41 < mp.mpf("1e-28"), f"max_err={mp.nstr(max_err_41, 6)}")

    # 2B: Adversarial sweep checking 0 < u_0 <= s* < s_cut < L EVERYWHERE (especially Branch B!)
    min_margin_sc = mp.mpf("1e9")
    worst_pt = None
    branch_B_count = 0
    branch_A_count = 0
    min_branchB_margin = mp.mpf("1e9")
    for q_f in [0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 0.999]:
        q_m = mp.mpf(str(q_f))
        _, qt, _, _ = make_params(q_m)
        Lmax = 1 / qt
        _, g_sat = solve_phi_sat(q_m)
        g_list = [
            1 + (g_sat - 1) * mp.mpf("0.001"),
            1 + (g_sat - 1) * mp.mpf("0.1"),
            1 + (g_sat - 1) * mp.mpf("0.5"),
            1 + (g_sat - 1) * mp.mpf("0.99"),
            g_sat,
            g_sat + (2 - q_m - g_sat) * mp.mpf("0.3"),
            g_sat + (2 - q_m - g_sat) * mp.mpf("0.9"),
        ]
        for g_m in g_list:
            for lf in [0.01, 0.2, 0.5, 0.8, 0.95, 0.999, 1.0]:
                L = mp.mpf(str(lf)) * Lmax
                res = eval_exact(g_m, q_m, L)
                margin = (res["s_cut"] - res["s_star"]) / res["s_cut"]
                if margin < min_margin_sc:
                    min_margin_sc = margin
                    worst_pt = (q_f, float(g_m), lf, res["branch"])
                if not (0 < res["u_0"] <= res["s_star"] + mp.mpf("1e-40") and res["s_star"] < res["s_cut"] < L):
                    check(f"Order violation at q={q_f}, g={float(g_m)}, lf={lf}", False, str(res))
                if res["branch"] == "B":
                    branch_B_count += 1
                    if L < Lmax:
                        D = res["R_d"] + L - res["u_d"]
                        lb = 2 * q_m * D * (1 - (qt * L) ** 2) / (1 + qt * L**2) ** 2
                        diff_lb = res["dR_dL"] - lb
                        if diff_lb < min_branchB_margin:
                            min_branchB_margin = diff_lb
                        if diff_lb <= 0:
                            check("T4.3(1) Branch B lower bound violation", False, f"q={q_f}, g={float(g_m)}, lf={lf}, diff={diff_lb}")
                else:
                    branch_A_count += 1
    check(
        f"Global order 0 < u_0 <= s* < s_cut < L (A:{branch_A_count}, B:{branch_B_count})",
        min_margin_sc > 0,
        f"min relative (s_cut-s*)/s_cut = {mp.nstr(min_margin_sc, 6)} at {worst_pt}",
    )
    check(
        f"T4.3(1) strict Branch-B derivative lower bound ({branch_B_count} Branch-B pts)",
        min_branchB_margin > 0,
        f"min (dR/dL - LB) = {mp.nstr(min_branchB_margin, 6)}",
    )

    # 2C: Theorem 4.2 (4.4)-(4.6) FD check across strict A, strict B, AND exact interior interface!
    max_err_42 = mp.mpf(0)
    h = mp.mpf("1e-16")
    for q_m, g_m in [(mp.mpf("0.5"), mp.mpf("1.1")), (mp.mpf("0.5"), mp.mpf("1.33333333333333333333")), (mp.mpf("0.25"), mp.mpf("1.3")), (mp.mpf("1") / 7, mp.mpf("1.3"))]:
        _, qt, _, _ = make_params(q_m)
        Lmax = 1 / qt
        for lf in [mp.mpf("0.1"), mp.mpf("0.4"), mp.mpf("0.7"), mp.mpf("0.95")]:
            L = lf * Lmax
            r0 = eval_exact(g_m, q_m, L)
            rp = eval_exact(g_m, q_m, L + h)
            rm = eval_exact(g_m, q_m, L - h)
            dE_fd = (rp["E"] - rm["E"]) / (2 * h)
            dR_fd = (rp["R"] - rm["R"]) / (2 * h)
            err = max(abs(dE_fd - r0["dE_dL"]), abs(dR_fd - r0["dR_dL"]))
            if err > max_err_42:
                max_err_42 = err
    check("T4.2 (4.4)-(4.6) interior FD check (A and B)", max_err_42 < mp.mpf("1e-24"), f"max_err={mp.nstr(max_err_42, 6)}")

    # Find an exact interior Branch-A/Branch-B interface L_int in (0, 1/qt) and test C^1 across it!
    q_m = mp.mpf("0.5")
    g_m = mp.mpf("1.15")  # at q=0.5, gamma_sat ~ 1.246, so small L is A and L=1/qt is B!
    lo, hi = mp.mpf("0.05"), mp.mpf("0.99")
    for _ in range(180):
        mid = (lo + hi) / 2
        rm = eval_exact(g_m, q_m, mid)
        if rm["branch"] == "A":
            lo = mid
        else:
            hi = mid
    L_int = (lo + hi) / 2
    r_int = eval_exact(g_m, q_m, L_int)
    h_if = mp.mpf("1e-14")
    r_left = eval_exact(g_m, q_m, L_int - h_if)
    r_right = eval_exact(g_m, q_m, L_int + h_if)
    dR_left_fd = (r_int["R"] - r_left["R"]) / h_if
    dR_right_fd = (r_right["R"] - r_int["R"]) / h_if
    err_if = max(abs(dR_left_fd - r_int["dR_dL"]), abs(dR_right_fd - r_int["dR_dL"]))
    check(
        f"T4.2 Case 3 C^1 across interior A/B interface (L_int={mp.nstr(L_int, 10)}, L-:{r_left['branch']}, L+:{r_right['branch']})",
        r_left["branch"] == "A" and r_right["branch"] == "B" and err_if < mp.mpf("1e-10"),
        f"err_left={mp.nstr(abs(dR_left_fd - r_int['dR_dL']), 4)}, err_right={mp.nstr(abs(dR_right_fd - r_int['dR_dL']), 4)}, dR/dL={mp.nstr(r_int['dR_dL'], 8)}",
    )

    # 2D: Theorem 4.2 (4.7) Right-endpoint left-hand derivative in all 3 regimes: < gamma_sat, == gamma_sat, > gamma_sat
    max_err_47 = mp.mpf(0)
    h_ep = mp.mpf("1e-15")
    for q_m in [mp.mpf("0.25"), mp.mpf("0.5"), mp.mpf("0.8")]:
        _, qt, alpha_q, _ = make_params(q_m)
        Lmax = 1 / qt
        _, g_sat = solve_phi_sat(q_m)
        for label, g_m in [("strict_B", (1 + g_sat) / 2), ("interface", g_sat), ("strict_A", (g_sat + 2 - q_m) / 2)]:
            r_end = eval_exact(g_m, q_m, Lmax)
            r_prev = eval_exact(g_m, q_m, Lmax - h_ep)
            # Also check with h_ep/10 to verify convergence (O(h) or O(sqrt(h))? Wait: let's check!)
            r_prev2 = eval_exact(g_m, q_m, Lmax - h_ep / 100)
            fd1 = (r_end["R"] - r_prev["R"]) / h_ep
            fd2 = (r_end["R"] - r_prev2["R"]) / (h_ep / 100)
            if label in ("strict_B", "interface"):
                D = r_end["R_d"] + Lmax - r_end["u_d"]
                formula_47 = 2 * q_m**3 * D * (1 - qt * r_end["u_d"] - r_end["R_d"])
            else:
                s_st = r_end["s_star"]
                chi_s = r_end["chi_u0"]
                formula_47 = -2 * q_m**2 * chi_s * ((mp.sqrt(alpha_q) / q_m) * mp.sqrt(qt * s_st * (2 - qt * s_st)) + chi_s)
            err = abs(fd2 - formula_47)
            if err > max_err_47:
                max_err_47 = err
            # Also check sign
            if label == "strict_B":
                assert formula_47 > 0
            elif label == "interface":
                assert abs(formula_47) < mp.mpf("1e-35")
            else:
                assert formula_47 < 0
    check("T4.2 (4.7) right-endpoint derivative (strict B, interface, strict A)", max_err_47 < mp.mpf("1e-6"), f"max_err={mp.nstr(max_err_47, 6)}")

    # 2E: Theorem 4.2 Step 3 Left-endpoint expansion: dR/dL = 2*beta*L + O(L^3)
    max_ratio_drift = mp.mpf(0)
    for q_m, g_m in [(mp.mpf("0.5"), mp.mpf("1.33333333333333333333")), (mp.mpf("0.25"), mp.mpf("1.6")), (mp.mpf("0.5"), mp.mpf("1.48"))]:
        P_ncvx = (1 + q_m) * g_m**2 - (1 + q_m) * g_m - 2 * (1 - q_m)
        beta = -g_m * q_m * P_ncvx / ((1 - q_m) * ((1 + q_m) * g_m + 1 - q_m))
        r1 = eval_exact(g_m, q_m, mp.mpf("1e-5"))
        r2 = eval_exact(g_m, q_m, mp.mpf("1e-6"))
        c1 = (r1["dR_dL"] - 2 * beta * mp.mpf("1e-5")) / mp.mpf("1e-5") ** 3
        c2 = (r2["dR_dL"] - 2 * beta * mp.mpf("1e-6")) / mp.mpf("1e-6") ** 3
        rel_diff = abs(c1 - c2) / max(abs(c2), mp.mpf(1))
        if rel_diff > max_ratio_drift:
            max_ratio_drift = rel_diff
    check("T4.2 Step 3: dR/dL = 2*beta*L + O(L^3) (no L^2 term)", max_ratio_drift < mp.mpf("1e-7"), f"rel_drift_in_L3_coeff={mp.nstr(max_ratio_drift, 6)}")


# ==============================================================================
# PART 3 TESTS: THEOREM 4.3 (eps_glob, gamma_sat, UNIVERSAL ORDERING, INEQS)
# ==============================================================================
def run_thm43_checks():
    print("\n" + "=" * 72)
    print("PART 3: THEOREM 4.3 (eps_glob, gamma_sat < gamma_cusp, ORDERING)")
    print("=" * 72)

    # 3A: Check universal inequality chain for gamma_sat < gamma_cusp on y in (0, pi/4)
    min_gap_u = mp.mpf("1e9")
    min_gap_tan = mp.mpf("1e9")
    min_gap_k = mp.mpf("1e9")
    for i in range(1, 200):
        y = (mp.pi / 4) * mp.mpf(i) / 200
        t = mp.pi / 4 - y
        u = mp.pi / 2 - mp.sqrt(2) * y / mp.sin(y)
        k = mp.sin(t) * mp.cos(t) / (mp.cos(t) + mp.sin(t))
        min_gap_u = min(min_gap_u, 2 * (1 - mp.pi / 4) * t - u)
        min_gap_tan = min(min_gap_tan, (mp.sqrt(2) / mp.pi) * t - mp.tan(u))
        min_gap_k = min(min_gap_k, k - (mp.sqrt(2) / mp.pi) * t)
        assert u > 0 and u < mp.mpf(1) / 6
    check(
        "T4.3(3)B: 0 < u(y) < 2(1-pi/4)t and tan(u(y)) < (sqrt(2)/pi)t < k(t)",
        min_gap_u > 0 and min_gap_tan > 0 and min_gap_k > 0,
        f"min_gaps=({mp.nstr(min_gap_u, 4)}, {mp.nstr(min_gap_tan, 4)}, {mp.nstr(min_gap_k, 4)})",
    )

    # 3B: Constructive eps_glob(q), universal threshold ordering, and global optimality of L*=1/qt
    all_ok = True
    details = []
    for q_f in [0.01, 0.1, 0.25, 0.5, 0.75, 0.95]:
        q_m = mp.mpf(str(q_f))
        _, qt, alpha_q, omega_q = make_params(q_m)
        Lmax = 1 / qt
        L1 = Lmax / 2
        # s_min(q) on [L1, Lmax]
        Ls = [L1 + (Lmax - L1) * mp.mpf(k) / 40 for k in range(41)]
        s_min = min(s_cut_exact(Lv, q_m) for Lv in Ls)
        u1 = mp.mpf("0.5") * min(s_min, qt * L1 / (4 * (1 + qt)), (1 - q_m) / (2 * q_m) * (1 - 1 / mp.sqrt(1 + 3 * q_m)))
        # Verify line 388 bound
        term4 = (1 - q_m - q_m * u1) * mp.sqrt((1 + qt * L1**2) / q_m) - L1
        bound4 = 3 * (1 - q_m) / (8 * q_m) * (mp.sqrt(1 + 3 * q_m) - 1)
        assert term4 >= bound4 - mp.mpf("1e-40")

        # m_1(q) = -max_{L in [L1, Lmax]} chi(u1; L; 1)
        m1 = -max(chi_p_hs(u1, Lv, mp.mpf(1), q_m)[0] for Lv in Ls)
        assert m1 > 0
        eps_glob = min(m1 / 2, qt * L1 / 4, 1 - q_m, term4)
        assert eps_glob > 0

        _, g_sat = solve_phi_sat(q_m)
        g_cusp = 2 / (1 + q_m)
        g_cvx = (2 * q_m - 1 + mp.sqrt(1 + 4 * q_m - 4 * q_m**2)) / (2 * q_m)
        g_ncvx = (1 + mp.sqrt((9 - 7 * q_m) / (1 + q_m))) / 2
        ordered = (1 < 1 + eps_glob <= g_sat < g_cusp < g_cvx < g_ncvx < 2 - q_m)
        if not ordered:
            all_ok = False

        # Verify that for gamma = 1 + 0.9*eps_glob, L*=Lmax beats all L in [0, Lmax)
        g_test = 1 + mp.mpf("0.9") * eps_glob
        R_end = eval_exact(g_test, q_m, Lmax)["R"]
        for k in range(0, 40):
            Lv = Lmax * mp.mpf(k) / 40
            rk = eval_exact(g_test, q_m, Lv)
            if rk["R"] >= R_end:
                all_ok = False
            if Lv >= L1 and rk["branch"] != "B":
                all_ok = False
        details.append(f"q={q_f}: 1+eps={mp.nstr(1+eps_glob,5)} <= g_sat={mp.nstr(g_sat,6)} < cusp={mp.nstr(g_cusp,5)}")
    check("T4.3(3) constructive eps_glob & universal ordering", all_ok, "; ".join(details[:3]))

    # 3C: Diagnostic check — does Type II ever beat Type I BEFORE gamma_sat? (Just informative, does not fail MAIN)
    q_m = mp.mpf("0.5")
    _, g_sat = solve_phi_sat(q_m)
    r_end_sat = eval_exact(g_sat, q_m, mp.mpf(1))["R"]
    max_interior = max(eval_exact(g_sat, q_m, mp.mpf(k) / 100)["R"] for k in range(1, 100))
    print(f"[INFO] At q=1/2, gamma=gamma_sat={mp.nstr(g_sat, 10)}: R(L=1)={mp.nstr(r_end_sat, 12)}, max_interior={mp.nstr(max_interior, 12)} (diff={mp.nstr(max_interior - r_end_sat, 4)})")


# ==============================================================================
# PART 4 TESTS: PROPOSITION 4.4 (TRIG COLLAPSE & CHEBYSHEV SLICES)
# ==============================================================================
def run_prop44_checks():
    print("\n" + "=" * 72)
    print("PART 4: PROPOSITION 4.4 (TRIG COLLAPSE & RATIONAL-FREQUENCY SLICES)")
    print("=" * 72)

    # 4A: Verify (4.12) across multiple (q, gamma <= gamma_sat)
    max_err_412 = mp.mpf(0)
    for q_f in [0.05, 0.1, 0.25, 0.5, 0.8]:
        q_m = mp.mpf(str(q_f))
        _, qt, _, omega_q = make_params(q_m)
        phi_sat, g_sat = solve_phi_sat(q_m)
        for frac in [mp.mpf("0.2"), mp.mpf("0.7"), mp.mpf("1.0")]:
            g_m = 1 + frac * (g_sat - 1)
            phi_d = solve_phi_d(g_m, q_m)
            r_trig = ((1 + q_m) * mp.cos(phi_d) - q_m * (g_m + 1) * mp.cos(omega_q * phi_d)) ** 2
            r_dir = eval_exact(g_m, q_m, 1 / qt)["R"]
            max_err_412 = max(max_err_412, abs(r_trig - r_dir))
            if frac == 1:
                r_sat_form = (2 * (1 + q_m) - q_m * (g_sat + 1) ** 2) / (2 + q_m)
                max_err_412 = max(max_err_412, abs(r_sat_form - r_dir))
    check("P4.4(1): eq (4.12) & gamma_sat collapse vs direct eval", max_err_412 < mp.mpf("1e-38"), f"max_err={mp.nstr(max_err_412, 6)}")

    # 4B: Verify (4.13) q=1/7 and (4.14) q=1/17
    err_1_7 = mp.mpf(0)
    q17 = mp.mpf(1) / 7
    for g_m in [mp.mpf("1.05"), mp.mpf("1.2"), mp.mpf("1.4"), mp.sqrt(6) - 1]:
        r_dir = eval_exact(g_m, q17, mp.mpf(6))["R"]
        r_form = ((g_m**2 + 2 * g_m + 9) / (7 * (g_m + 1))) ** 2
        err_1_7 = max(err_1_7, abs(r_dir - r_form))
    check("P4.4(2): eq (4.13) q=1/7, L=6 on (1, sqrt(6)-1]", err_1_7 < mp.mpf("1e-38"), f"max_err={mp.nstr(err_1_7, 6)}")

    err_1_17 = mp.mpf(0)
    q117 = mp.mpf(1) / 17
    for g_m in [mp.mpf("1.05"), mp.mpf("1.25"), mp.mpf("1.45"), mp.mpf("1.5")]:
        r_dir = eval_exact(g_m, q117, mp.mpf(16))["R"]
        r_form = (g_m + 7) ** 3 / (289 * (g_m + 1))
        err_1_17 = max(err_1_17, abs(r_dir - r_form))
    check("P4.4(2): eq (4.14) q=1/17, L=16 on (1, 3/2]", err_1_17 < mp.mpf("1e-38"), f"max_err={mp.nstr(err_1_17, 6)}")

    # 4C: Verify general rational-frequency Chebyshev elimination for Type II (e.g. m/n = 3/2, 5/3, 4/3)
    max_err_cheb = mp.mpf(0)
    for m, n in [(3, 2), (5, 3), (4, 3), (2, 1)]:
        q_m = mp.mpf(n**2) / (2 * m**2 - n**2)
        _, qt, alpha_q, omega_q = make_params(q_m)
        L = mp.mpf("0.6") / qt
        s = mp.mpf("0.5") * s_cut_exact(L, q_m)
        st = curve_state(s, L, q_m)
        A = st["A"]
        c = st["c"]
        tau = L - s
        cos_dphi_alg = mp.sqrt(1 - (c * L) ** 2) * mp.sqrt(1 - (c * tau) ** 2) + (c * L) * (c * tau)
        sin_dphi_alg = (c * L) * mp.sqrt(1 - (c * tau) ** 2) - (c * tau) * mp.sqrt(1 - (c * L) ** 2)
        # Solve T_n(x) = cos_dphi_alg on [cos(pi/(2m)), 1]
        lo, hi = mp.cos(mp.pi / (2 * m)), mp.mpf(1)
        for _ in range(180):
            mid = (lo + hi) / 2
            if mp.chebyt(n, mid) < cos_dphi_alg:
                lo = mid
            else:
                hi = mid
        x_alg = (lo + hi) / 2
        cos_wdphi_alg = mp.chebyt(m, x_alg)
        sin_wdphi_alg = mp.chebyu(m - 1, x_alg) * mp.sqrt(1 - x_alg**2)
        qtL = qt * L
        sin_Th_alg = sin_wdphi_alg * mp.sqrt(1 - qtL**2) - cos_wdphi_alg * qtL
        cos_Th_alg = cos_wdphi_alg * mp.sqrt(1 - qtL**2) + sin_wdphi_alg * qtL
        R_s = st["R_s"]
        W_s = st["W_s"]
        cos_al_alg = cos_Th_alg * W_s - sin_Th_alg * R_s
        sin_al_alg = sin_Th_alg * W_s + cos_Th_alg * R_s
        x_bar_alg = 2 - st["R_bar"] * cos_al_alg
        y_bar_alg = st["R_bar"] * sin_al_alg
        err = max(
            abs(cos_dphi_alg - mp.cos(st["dphi"])),
            abs(sin_dphi_alg - mp.sin(st["dphi"])),
            abs(sin_Th_alg - st["Tx"]),
            abs(cos_Th_alg - st["Ty"]),
            abs(x_bar_alg - st["x"]),
            abs(y_bar_alg - st["y"]),
        )
        max_err_cheb = max(max_err_cheb, err)
    check("P4.4(3): Rational-frequency Chebyshev-radical elimination (m/n in {3/2,5/3,4/3,2/1})", max_err_cheb < mp.mpf("1e-40"), f"max_err={mp.nstr(max_err_cheb, 6)}")


# ==============================================================================
# PART 5 TESTS: GLOBAL MAXIMIZATION & QUOTED BENCHMARKS + SANDWICHES
# ==============================================================================
def maximize_R(gamma, q):
    """Find global maximum of R(gamma, q, L) on [0, 1/qt] to 35+ digits."""
    q_m, qt, _, _ = make_params(q)
    gamma = mp.mpf(gamma)
    Lmax = 1 / qt
    # Coarse grid scan on 32 points
    N = 32
    best_R = mp.mpf(-1)
    best_L = mp.mpf(0)
    vals = []
    for k in range(N + 1):
        Lv = Lmax * mp.mpf(k) / N
        rv = eval_exact(gamma, q_m, Lv)
        vals.append((Lv, rv["R"], rv["dR_dL"] if k > 0 else mp.mpf(0), rv["branch"]))
        if rv["R"] > best_R:
            best_R = rv["R"]
            best_L = Lv

    # Check all sign changes of dR/dL from + to - and refine via bisection on dR/dL = 0
    candidates = [(mp.mpf(0), (gamma - 1) ** 2, "ZERO"), (Lmax, vals[-1][1], vals[-1][3])]
    tol_L = mp.mpf("1e-38") * max(mp.mpf(1), Lmax)
    for k in range(1, N):
        if vals[k][2] >= 0 and (k + 1 < N and vals[k + 1][2] <= 0):
            lo, hi = vals[k][0], vals[k + 1][0]
            for _ in range(160):
                mid = (lo + hi) / 2
                if hi - lo <= tol_L:
                    break
                rm = eval_exact(gamma, q_m, mid)
                if rm["dR_dL"] > 0:
                    lo = mid
                else:
                    hi = mid
            Ls = (lo + hi) / 2
            rs = eval_exact(gamma, q_m, Ls)
            candidates.append((Ls, rs["R"], rs["branch"]))
        # Also check last interval if dR/dL changes sign between N-1 and N-
        if k == N - 1 and vals[k][2] > 0:
            # Check near Lmax
            r_near = eval_exact(gamma, q_m, Lmax * mp.mpf("0.9999999"))
            if r_near["dR_dL"] < 0:
                lo, hi = vals[k][0], Lmax * mp.mpf("0.9999999")
                for _ in range(160):
                    mid = (lo + hi) / 2
                    if hi - lo <= tol_L:
                        break
                    rm = eval_exact(gamma, q_m, mid)
                    if rm["dR_dL"] > 0:
                        lo = mid
                    else:
                        hi = mid
                Ls = (lo + hi) / 2
                rs = eval_exact(gamma, q_m, Ls)
                candidates.append((Ls, rs["R"], rs["branch"]))

    # Also refine around best_L if interior
    best_cand = max(candidates, key=lambda t: t[1])
    return best_cand


def run_benchmark_and_sandwich_checks():
    print("\n" + "=" * 72)
    print("PART 5: QUOTED BENCHMARKS & PHASE II/III SANDWICH VERIFICATION")
    print("=" * 72)

    benchmarks = [
        ("q=1/2, gamma=11/10", Fraction(1, 2), Fraction(11, 10), mp.mpf("0.2118019439"), mp.mpf("0.2118019441")),
        ("q=1/2, gamma=6/5",   Fraction(1, 2), Fraction(6, 5),   mp.mpf("0.1913194913"), mp.mpf("0.1913194915")),
        ("q=1/2, gamma=4/3",   Fraction(1, 2), Fraction(4, 3),   mp.mpf("0.1825615397"), mp.mpf("0.1825615976")),
        ("q=1/4, gamma=8/5",   Fraction(1, 4), Fraction(8, 5),   mp.mpf("0.4699246914"), mp.mpf("0.4699247770")),
        ("q=1/2, gamma=7/5",   Fraction(1, 2), Fraction(7, 5),   mp.mpf("0.1878072698"), mp.mpf("0.1878073545")),
        ("q=1/2, gamma=71/50", Fraction(1, 2), Fraction(71, 50), mp.mpf("0.1919430762"), mp.mpf("0.1919430899")),
    ]
    for name, q_f, g_f, lo_q, hi_q in benchmarks:
        q_m = mp.mpf(q_f.numerator) / q_f.denominator
        g_m = mp.mpf(g_f.numerator) / g_f.denominator
        L_star, Phi_val, br = maximize_R(g_m, q_m)
        inside = (lo_q <= Phi_val <= hi_q)
        # Check stationary system (4.8) if interior
        stat_ok = True
        if 0 < L_star < (1 - q_m) / q_m:
            r_st = eval_exact(g_m, q_m, L_star)
            stat_ok = abs(r_st["dR_dL"]) < mp.mpf("1e-30") and r_st["branch"] == "A"
        check(
            f"Benchmark {name}: Phi in [{lo_q}, {hi_q}]",
            inside and stat_ok,
            f"Phi={mp.nstr(Phi_val, 16)}, L*={mp.nstr(L_star, 12)}, branch={br}",
        )

    # Check the L=4/5 slice at (q=1/2, gamma=71/50)
    r_slice = eval_exact(mp.mpf(71) / 50, mp.mpf(1) / 2, mp.mpf(4) / 5)["R"]
    check(
        "Benchmark slice R(71/50, 1/2, 4/5) in [0.1919429888, 0.1919429889]",
        mp.mpf("0.1919429888") <= r_slice <= mp.mpf("0.1919429889"),
        f"R={mp.nstr(r_slice, 16)}",
    )

    # Check sandwiches (2.2), (2.3), and Phase III collapse across (q, gamma)
    sand_ok = True
    for q_f in [0.1, 0.25, 0.5, 0.8]:
        q_m = mp.mpf(str(q_f))
        g_ncvx = (1 + mp.sqrt((9 - 7 * q_m) / (1 + q_m))) / 2
        # Phase II points
        for frac in [mp.mpf("0.05"), mp.mpf("0.5"), mp.mpf("0.95")]:
            g_m = 1 + frac * (g_ncvx - 1)
            _, Phi_val, _ = maximize_R(g_m, q_m)
            lb1 = (1 - g_m * q_m) ** 2
            ub1 = (1 - (2 - g_m) * q_m) ** 2
            P_ncvx = (1 + q_m) * g_m**2 - (1 + q_m) * g_m - 2 * (1 - q_m)
            lb2 = (g_m - 1) ** 2
            ub2 = (g_m - 1) ** 2 + g_m * (1 - q_m) * (-P_ncvx) / ((1 + q_m) * g_m + 1 - q_m)
            if not (lb1 < Phi_val <= ub1 and lb2 < Phi_val <= ub2):
                sand_ok = False
                print(f"SANDWICH FAIL q={q_f}, g={float(g_m)}: Phi={Phi_val}, ({lb1},{ub1}), ({lb2},{ub2})")
        # Phase III point
        g_p3 = (g_ncvx + (2 - q_m)) / 2
        L_p3, Phi_p3, _ = maximize_R(g_p3, q_m)
        if abs(Phi_p3 - (g_p3 - 1) ** 2) > mp.mpf("1e-35"):
            sand_ok = False
            print(f"PHASE III FAIL q={q_f}, g={float(g_p3)}: Phi={Phi_p3}, (g-1)^2={(g_p3-1)**2}")
    check("Phase II sandwiches (2.2)-(2.3) & Phase III exactness", sand_ok)


def run_extreme_corner_checks():
    print("\n" + "=" * 72)
    print("PART 6: EXTREME CORNERS & RIGHT-ENDPOINT O(sqrt(h)) RATE CHECK")
    print("=" * 72)

    # 6A: Extreme q -> 0+ and q -> 1- corners for 0 < u_0 <= s* < s_cut < L and ordering
    corner_ok = True
    for q_str in ["1e-6", "1e-4", "0.9999", "0.999999"]:
        q_m = mp.mpf(q_str)
        _, qt, _, omega_q = make_params(q_m)
        Lmax = 1 / qt
        _, g_sat = solve_phi_sat(q_m)
        g_cusp = 2 / (1 + q_m)
        g_cvx = (2 * q_m - 1 + mp.sqrt(1 + 4 * q_m - 4 * q_m**2)) / (2 * q_m)
        g_ncvx = (1 + mp.sqrt((9 - 7 * q_m) / (1 + q_m))) / 2
        if not (1 < g_sat < g_cusp < g_cvx < g_ncvx < 2 - q_m):
            corner_ok = False
        for g_m in [1 + (g_sat - 1) * mp.mpf("0.01"), 1 + (g_sat - 1) * mp.mpf("0.5"), g_sat, (g_sat + g_cusp) / 2]:
            for lf in [mp.mpf("0.1"), mp.mpf("0.5"), mp.mpf("0.99"), mp.mpf("1.0")]:
                L = lf * Lmax
                res = eval_exact(g_m, q_m, L)
                if not (0 < res["u_0"] <= res["s_star"] + mp.mpf("1e-35") and res["s_star"] < res["s_cut"] < L):
                    corner_ok = False
                    print(f"CORNER ORDER FAIL q={q_str} g={mp.nstr(g_m, 8)} lf={lf}: {res}")
    check("Extreme corners (q=1e-6..1-1e-6): threshold ordering & 0 < u_0 <= s* < s_cut < L", corner_ok)

    # 6B: Verify right-endpoint FD converges as O(sqrt(h)) to exact (4.7) across all 3 cases
    q_m = mp.mpf("0.5")
    _, qt, alpha_q, _ = make_params(q_m)
    Lmax = 1 / qt
    _, g_sat = solve_phi_sat(q_m)
    ep_ok = True
    for label, g_m in [("strict_B", mp.mpf("1.15")), ("interface", g_sat), ("strict_A", mp.mpf("1.35"))]:
        r_end = eval_exact(g_m, q_m, Lmax)
        if label in ("strict_B", "interface"):
            D = r_end["R_d"] + Lmax - r_end["u_d"]
            f47 = 2 * q_m**3 * D * (1 - qt * r_end["u_d"] - r_end["R_d"])
        else:
            s_st, chi_s = r_end["s_star"], r_end["chi_u0"]
            f47 = -2 * q_m**2 * chi_s * ((mp.sqrt(alpha_q) / q_m) * mp.sqrt(qt * s_st * (2 - qt * s_st)) + chi_s)
        errs = []
        for exp in [12, 16, 20]:
            h_v = mp.mpf(10) ** (-exp)
            fd_v = (r_end["R"] - eval_exact(g_m, q_m, Lmax - h_v)["R"]) / h_v
            errs.append(abs(fd_v - f47))
        # Expect error to shrink by ~100x each time h shrinks by 10000x (O(sqrt(h)))
        ratio1 = errs[0] / errs[1]
        ratio2 = errs[1] / errs[2]
        if not (errs[2] < mp.mpf("1e-9") and 90 < ratio1 < 110 and 90 < ratio2 < 110):
            ep_ok = False
        print(f"  [INFO] right-endpoint {label}: errs={[mp.nstr(e,4) for e in errs]}, ratios=({mp.nstr(ratio1,5)}, {mp.nstr(ratio2,5)})")
    check("Right-endpoint (4.7) O(sqrt(h)) convergence rate (strict B, interface, strict A)", ep_ok)


if __name__ == "__main__":
    try:
        run_symbolic_checks()
        run_prop41_thm42_checks()
        run_thm43_checks()
        run_prop44_checks()
        run_benchmark_and_sandwich_checks()
        run_extreme_corner_checks()
    except Exception:
        traceback.print_exc()
        sys.exit(2)

    print("\n" + "=" * 72)
    print(f"SUMMARY: {len(FAILURES)} failures")
    for name, detail in FAILURES:
        print(f"  - {name}: {detail}")
    print("=" * 72)
    sys.exit(0 if not FAILURES else 1)

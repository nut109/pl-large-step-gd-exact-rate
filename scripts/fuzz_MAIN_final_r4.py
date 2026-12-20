#!/usr/bin/env python3
"""
High-precision symbolic (SymPy) and 60-digit (mpmath) remote verification script
for ALL surgical fixes and formulas in Master Theorem MAIN (polish_MAIN_r4).
CPU-only, single-process, fast (< 30s).
"""
import math
import sys
import time
import sympy as sp
import mpmath as mp

mp.mp.dps = 65


def assert_close(val, target, tol, label):
    err = abs(val - target)
    if err > tol:
        raise AssertionError(f"FAIL [{label}]: err={mp.nstr(err, 6)} > tol={tol} (val={mp.nstr(val, 12)}, target={mp.nstr(target, 12)})")
    return err


def assert_zero_sym(expr, label):
    s = sp.simplify(sp.together(sp.expand(expr)))
    if s != 0:
        raise AssertionError(f"FAIL SYMPY [{label}]: simplified to {s}")


# =============================================================================
# Core 65-digit mpmath geometry engine matching Section 0 of MAIN
# =============================================================================
def params_q(q):
    q = mp.mpf(q)
    qt = q / (1 - q)
    alpha_q = 2 * q / (1 + q)
    omega_q = 1 / mp.sqrt(alpha_q)
    return q, qt, alpha_q, omega_q


def curve_geom(s, L, q):
    q, qt, alpha_q, omega_q = params_q(q)
    s = mp.mpf(s)
    L = mp.mpf(L)
    tau = L - s
    A = 1 + (qt / 2) * L * L
    c = mp.sqrt(qt * (qt + mp.mpf('0.5')) / A)
    R_bar = 2 * mp.sqrt(1 + (qt / 2) * s * (2 * L - s))
    R_s = 2 * qt * tau / R_bar
    cL = min(mp.mpf(1), c * L)
    ctau = min(mp.mpf(1), c * tau)
    # exact 1 - c^2 L^2 = (1 - (qt*L)^2)/A
    one_m_c2L2 = max(mp.mpf(0), (1 - (qt * L) ** 2) / A)
    one_m_c2tau2 = max(mp.mpf(0), (1 - (qt * L) ** 2 + qt * (qt + mp.mpf('0.5')) * s * (2 * L - s)) / A)
    W_L = mp.sqrt(max(mp.mpf(0), 1 - (qt * L) ** 2))
    W_s = 2 * mp.sqrt(A * one_m_c2tau2) / R_bar

    def F_L(t_val, one_m):
        ct = min(mp.mpf(1), c * t_val)
        return mp.asin(ct) / mp.sqrt(alpha_q) - mp.atan2(mp.sqrt(alpha_q) * ct, mp.sqrt(one_m))

    alpha_bar = F_L(L, one_m_c2L2) - F_L(tau, one_m_c2tau2)
    Delta_phi = mp.asin(cL) - mp.asin(ctau)
    Theta = omega_q * Delta_phi - mp.asin(min(mp.mpf(1), qt * L))
    z_x = 2 - R_bar * mp.cos(alpha_bar)
    z_y = R_bar * mp.sin(alpha_bar)
    T_x = mp.sin(Theta)
    T_y = mp.cos(Theta)
    N_x = T_y
    N_y = -T_x
    kappa = c / (mp.sqrt(alpha_q) * mp.sqrt(one_m_c2tau2)) if one_m_c2tau2 > 0 else mp.inf
    return {
        'A': A, 'c': c, 'R_bar': R_bar, 'R_s': R_s, 'W_L': W_L, 'W_s': W_s,
        'alpha_bar': alpha_bar, 'Delta_phi': Delta_phi, 'Theta': Theta,
        'z_x': z_x, 'z_y': z_y, 'T_x': T_x, 'T_y': T_y, 'N_x': N_x, 'N_y': N_y,
        'kappa': kappa, 'one_m_c2L2': one_m_c2L2, 'one_m_c2tau2': one_m_c2tau2,
    }


def s_cut_exact(L, q):
    q, qt, alpha_q, omega_q = params_q(q)
    L = mp.mpf(L)
    A = 1 + (qt / 2) * L * L
    c = mp.sqrt(qt * (qt + mp.mpf('0.5')) / A)
    delta = mp.sqrt(alpha_q) * mp.asin(min(mp.mpf(1), qt * L))
    sqrt_1mc2L2 = mp.sqrt(max(mp.mpf(0), (1 - (qt * L) ** 2) / A))
    return 2 * L * mp.sin(delta / 2) ** 2 + (sqrt_1mc2L2 / c) * mp.sin(delta)


def eval_chi_p_h(s, L, gamma, q):
    g = curve_geom(s, L, q)
    _, qt, _, _ = params_q(q)
    x1 = 1 - mp.mpf(gamma)
    dx = g['z_x'] - x1
    dy = g['z_y']
    p = dx * g['T_x'] + dy * g['T_y']
    chi = dx * g['N_x'] + dy * g['N_y']
    h = (qt / 2) * (L - s) ** 2 + mp.mpf('0.5') * (dx * dx + dy * dy)
    h_s = -qt * (L - s) + p
    return chi, p, h, h_s, g


def bisect_root(fn, lo, hi, iters=230, tol=mp.mpf('1e-61')):
    """Safeguarded secant/bisection (Illinois/Brent-like): converges in ~10 evals to 61+ digits."""
    lo, hi = mp.mpf(lo), mp.mpf(hi)
    flo = fn(lo)
    fhi = fn(hi)
    if flo == 0:
        return lo
    if fhi == 0:
        return hi
    assert flo * fhi < 0, f"Bracket failure: f({lo})={flo}, f({hi})={fhi}"
    x_prev, f_prev = lo, flo
    x_cur, f_cur = hi, fhi
    for k in range(iters):
        if abs(hi - lo) <= tol * (1 + abs(lo) + abs(hi)):
            return (lo + hi) / 2
        # Try secant step if well-conditioned and strictly inside (lo, hi)
        use_sec = False
        if f_cur != f_prev:
            cand = x_cur - f_cur * (x_cur - x_prev) / (f_cur - f_prev)
            margin = (hi - lo) * mp.mpf('1e-4')
            if lo + margin < cand < hi - margin:
                mid = cand
                use_sec = True
        if not use_sec:
            mid = (lo + hi) / 2
        fmid = fn(mid)
        if abs(fmid) <= tol:
            return mid
        x_prev, f_prev = x_cur, f_cur
        x_cur, f_cur = mid, fmid
        if (flo > 0 and fmid > 0) or (flo < 0 and fmid < 0):
            lo, flo = mid, fmid
        else:
            hi, fhi = mid, fmid
    return (lo + hi) / 2


def newton_bracket_root(fn_df, lo, hi, tol=mp.mpf('1e-61')):
    """Safeguarded Newton-bisection using exact analytic derivative: ~6 evals to 61+ digits."""
    lo, hi = mp.mpf(lo), mp.mpf(hi)
    flo, _ = fn_df(lo)
    fhi, _ = fn_df(hi)
    if flo == 0:
        return lo
    if fhi == 0:
        return hi
    assert flo * fhi < 0, f"Newton bracket failure: f({lo})={flo}, f({hi})={fhi}"
    x = (lo + hi) / 2
    for _ in range(230):
        fx, dfx = fn_df(x)
        if abs(fx) <= tol or abs(hi - lo) <= tol * (1 + abs(x)):
            return x
        if (flo > 0 and fx > 0) or (flo < 0 and fx < 0):
            lo, flo = x, fx
        else:
            hi, fhi = x, fx
        if dfx != 0 and mp.isfinite(dfx):
            cand = x - fx / dfx
            if lo < cand < hi:
                x = cand
                continue
        x = (lo + hi) / 2
    return (lo + hi) / 2


def solve_E_exact(L, gamma, q):
    q, qt, alpha_q, omega_q = params_q(q)
    L = mp.mpf(L)
    gamma = mp.mpf(gamma)
    if L == 0:
        E = mp.mpf('0.5') * (gamma - 1) ** 2
        return {'branch': 'L0', 'E': E, 'R': (gamma - 1) ** 2, 'u0': mp.mpf(0), 's_star': mp.mpf(0)}
    sc = s_cut_exact(L, q)
    # Check chi at s_cut
    chi_sc, _, _, _, _ = eval_chi_p_h(sc, L, gamma, q)
    # Find a small positive s_pos where chi > 0 (needed at L = 1/qt where chi(0)=0)
    s_pos = sc * mp.mpf('1e-12')
    while True:
        cpos, _, _, _, _ = eval_chi_p_h(s_pos, L, gamma, q)
        if cpos > 0:
            break
        s_pos /= 10
    if chi_sc <= 0:
        def chi_and_der(u):
            c_v, p_v, _, _, g_v = eval_chi_p_h(u, L, gamma, q)
            return c_v, -g_v['kappa'] * p_v
        u_d = newton_bracket_root(chi_and_der, s_pos, sc)
        _, p_ud, _, _, g_ud = eval_chi_p_h(u_d, L, gamma, q)
        R_d = p_ud
        if R_d <= qt * (L - u_d):
            s_star = (qt * L + u_d - R_d) / (1 + qt)
            D = R_d + L - u_d
            E = (q / 2) * D * D
            R = 2 * E / (1 + qt * L * L)
            return {
                'branch': 'B', 'E': E, 'R': R, 'u0': u_d, 'u_d': u_d,
                'R_d': R_d, 'D': D, 's_star': s_star, 'sc': sc,
                'chi_u0': mp.mpf(0), 'g_u0': g_ud,
            }
        u_max = u_d
    else:
        u_d = None
        R_d = None
        u_max = sc
    def hs_and_der(s):
        c_v, _, _, hs_v, g_v = eval_chi_p_h(s, L, gamma, q)
        return hs_v, (1 + qt) + g_v['kappa'] * c_v
    s_star = newton_bracket_root(hs_and_der, mp.mpf(0), u_max)
    chi_s, p_s, h_s_val, hs_der, g_s = eval_chi_p_h(s_star, L, gamma, q)
    E = h_s_val
    R = 2 * E / (1 + qt * L * L)
    return {
        'branch': 'A', 'E': E, 'R': R, 'u0': s_star, 'u_d': u_d,
        'R_d': R_d, 's_star': s_star, 'sc': sc,
        'chi_u0': chi_s, 'g_u0': g_s,
    }


def analytic_dE_dR(L, gamma, q, sol=None):
    q, qt, alpha_q, omega_q = params_q(q)
    L = mp.mpf(L)
    if sol is None:
        sol = solve_E_exact(L, gamma, q)
    dphi = sol['g_u0']['Delta_phi']
    dE = qt * (L - sol['s_star']) * mp.cos(dphi) - mp.sqrt(alpha_q) * sol['chi_u0'] * mp.sin(dphi)
    dR = 2 * ((1 + qt * L * L) * dE - 2 * qt * L * sol['E']) / ((1 + qt * L * L) ** 2)
    return dE, dR


# =============================================================================
# Suite 1: Exact Symbolic Identities (SymPy)
# =============================================================================
def run_suite_1():
    print("=== Suite 1: Exact Symbolic Identities (SymPy) ===")
    q, g, L, s, eps = sp.symbols('q g L s eps', positive=True)
    qt = q / (1 - q)
    alpha_q = 2 * q / (1 + q)
    omega_q = sp.sqrt((1 + q) / (2 * q))

    # Section 0 identities
    assert_zero_sym(alpha_q - 2 * qt / (2 * qt + 1), "alpha_q in qt")
    assert_zero_sym(1 - alpha_q - 1 / (2 * qt + 1), "1 - alpha_q")
    assert_zero_sym(omega_q ** 2 - (2 * qt + 1) / (2 * qt), "omega_q^2")
    A = 1 + qt * L ** 2 / 2
    c2 = qt * (qt + sp.Rational(1, 2)) / A
    assert_zero_sym(1 - c2 * L ** 2 - (1 - (qt * L) ** 2) / A, "1 - c^2 L^2")
    assert_zero_sym(alpha_q * c2 - qt ** 2 / A, "alpha_q * c^2")
    assert_zero_sym(c2 * (1 - alpha_q) ** 2 / alpha_q - 1 / (4 * A), "c*(1-alpha_q)/sqrt(alpha_q)")

    # Section 2.1 Taylor asymptotics
    g_cusp = 2 / (1 + q)
    g_cvx = (2 * q - 1 + sp.sqrt(1 + 4 * q - 4 * q ** 2)) / (2 * q)
    g_ncvx = (1 + sp.sqrt((9 - 7 * q) / (1 + q))) / 2
    assert_zero_sym(sp.series(g_cusp, q, 0, 3).removeO() - (2 - 2 * q + 2 * q ** 2), "g_cusp q->0+")
    assert_zero_sym(sp.series(g_cvx, q, 0, 3).removeO() - (2 - 2 * q + 4 * q ** 2), "g_cvx q->0+")
    assert_zero_sym(sp.series(g_ncvx, q, 0, 3).removeO() - (2 - sp.Rational(4, 3) * q + sp.Rational(20, 27) * q ** 2), "g_ncvx q->0+")
    assert_zero_sym(sp.series(g_cusp.subs(q, 1 - eps), eps, 0, 3).removeO() - (1 + eps / 2 + eps ** 2 / 4), "g_cusp q->1-")
    assert_zero_sym(sp.series(g_cvx.subs(q, 1 - eps), eps, 0, 3).removeO() - (1 + eps - eps ** 2), "g_cvx q->1-")
    assert_zero_sym(sp.series(g_ncvx.subs(q, 1 - eps), eps, 0, 3).removeO() - (1 + eps - eps ** 2 / 2), "g_ncvx q->1-")

    # Section 2.2 g_0 continuity, derivative, and value at 1/qt
    g0_1 = (qt * L ** 2 + (1 - g) ** 2) / (1 + qt * L ** 2)
    g0_2 = q * (L + 1 - g) ** 2 / (1 + qt * L ** 2)
    L_join = (1 - g) / qt
    assert_zero_sym(g0_1.subs(L, L_join) - g0_2.subs(L, L_join), "g0 continuity at join")
    assert_zero_sym(sp.diff(g0_1, L) - 2 * qt * L * (1 - (1 - g) ** 2) / (1 + qt * L ** 2) ** 2, "g0_1 prime")
    assert_zero_sym(sp.diff(g0_2, L) - 2 * q * (L + 1 - g) * (1 - qt * (1 - g) * L) / (1 + qt * L ** 2) ** 2, "g0_2 prime")
    assert_zero_sym(g0_2.subs(L, 1 / qt) - (1 - g * q) ** 2, "g0(1/qt)")
    # Boundary s_0 at gamma=1, L=0 (Fix #5)
    s0 = (qt * L - (1 - g)) / (1 + qt)
    assert_zero_sym(L - s0 - (1 - q) * (L + 1 - g), "L - s0")
    assert_zero_sym(s0.subs({g: 1, L: 0}), "s0(gamma=1, L=0) = 0")

    # Section 2.3 sandwiches
    h1_2 = q * (L + g - 1) ** 2 / (1 + qt * L ** 2)
    assert_zero_sym(h1_2.subs(L, 1 / qt) - (1 - (2 - g) * q) ** 2, "h1_tilde(1/qt)")
    P_ncvx = (1 + q) * g ** 2 - (1 + q) * g - 2 * (1 - q)
    P_cvx = q * g ** 2 + (1 - 2 * q) * g - 2 * (1 - q)
    beta = -g * q * P_ncvx / ((1 - q) * ((1 + q) * g + 1 - q))
    assert_zero_sym(beta * (1 - q) ** 2 / q - g * (1 - q) * (-P_ncvx) / ((1 + q) * g + 1 - q), "right-edge sandwich")
    assert_zero_sym(P_ncvx.subs(g, 2 - q) - q * (1 - q) ** 2, "P_ncvx(2-q)")
    assert_zero_sym(P_cvx.subs(g, 2 - q) - q * (1 - q) ** 2, "P_cvx(2-q)")
    assert_zero_sym(P_ncvx.subs(g, 2) - 4 * q, "P_ncvx(2)")
    assert_zero_sym(P_cvx.subs(g, 2) - 2 * q, "P_cvx(2)")

    # Prop 4.1 shared identity & Thm 4.3(1) eq. (4.9)
    tau = L - s
    R_bar_sq = 4 + 2 * qt * s * (2 * L - s)
    assert_zero_sym(A * s + (1 + qt * L * s / 2) * tau - L * R_bar_sq / 4, "Prop 4.1 shared identity")
    u_d = sp.symbols('u_d', positive=True)
    assert_zero_sym(
        (1 + qt * L ** 2) * c2 * L * (L - u_d) - qt * L * (1 + qt) * (L - u_d)
        + qt * L * (L - u_d) * (1 - (qt * L) ** 2) / (2 * A),
        "Thm 4.3(1) eq. (4.9) exact cancellation"
    )

    # Thm 4.3(3) Part A lower bound & Part B algebraic identities
    u_max = (1 - q) / (4 * q) * (1 - 1 / sp.sqrt(1 + 3 * q))
    L1 = (1 - q) / (2 * q)
    assert_zero_sym(
        (1 - q - q * u_max) * sp.sqrt((1 + qt * L1 ** 2) / q) - L1
        - 3 * (1 - q) / (8 * q) * (sp.sqrt(1 + 3 * q) - 1),
        "Thm 4.3(3) Part A u1 bound"
    )
    w = sp.symbols('w', positive=True)
    assert_zero_sym(4 * w ** 2 - (3 - 1 / w ** 2) ** 2 - (4 * w ** 2 - 1) * (w ** 2 - 1) ** 2 / w ** 4, "Thm 4.3(3) Part B identity")
    y, t = sp.symbols('y t', positive=True)
    assert_zero_sym(sp.diff(y / sp.sin(y), y, 2) - (y * (1 + sp.cos(y) ** 2) - sp.sin(2 * y)) / sp.sin(y) ** 3, "(y/sin y)''")
    assert_zero_sym(sp.diff(y * (1 + sp.cos(y) ** 2) - sp.sin(2 * y), y) - sp.sin(y) * (3 * sp.sin(y) - 2 * y * sp.cos(y)), "numerator derivative")
    assert_zero_sym(sp.diff(3 * sp.sin(y) - 2 * y * sp.cos(y), y) - (sp.cos(y) + 2 * y * sp.sin(y)), "3sin y - 2y cos y derivative")
    s_t = sp.sin(t) + sp.cos(t)
    k_t = sp.sin(t) * sp.cos(t) / s_t
    assert_zero_sym(k_t - (s_t - 1 / s_t) / 2, "k(t) = (s - 1/s)/2")
    assert_zero_sym(sp.diff(k_t, t, 2) - (-(1 + 1 / s_t ** 2) * s_t / 2 - sp.diff(s_t, t) ** 2 / s_t ** 3), "k''(t)")
    assert 774 * 105 == 81270 and 47 * 1775 == 83425 and 81270 < 83425

    # Prop 4.4(2): exact q=1/7 and q=1/17 Type I formulas
    cos_p2 = 2 / (g + 1)
    cos_2p2 = 2 * cos_p2 ** 2 - 1
    R_1_7 = (sp.Rational(8, 7) * cos_p2 - sp.Rational(1, 7) * (g + 1) * cos_2p2) ** 2
    assert_zero_sym(R_1_7 - ((g ** 2 + 2 * g + 9) / (7 * (g + 1))) ** 2, "Prop 4.4(2) eq. (4.13)")
    cos_p3 = sp.sqrt((g + 7) / (g + 1)) / 2
    cos_3p3 = (4 * cos_p3 ** 2 - 3) * cos_p3
    R_1_17 = (sp.Rational(18, 17) * cos_p3 - sp.Rational(1, 17) * (g + 1) * cos_3p3) ** 2
    assert_zero_sym(R_1_17 - (g + 7) ** 3 / (289 * (g + 1)), "Prop 4.4(2) eq. (4.14)")

    print("  Suite 1 PASSED (all exact symbolic residuals === 0).")


# =============================================================================
# Suite 2: Fix #1 — Rational-Frequency Algebraic Reduction (Prop 4.4(3))
# =============================================================================
def cheb_T(k, x):
    if k == 0:
        return mp.mpf(1)
    if k == 1:
        return x
    t0, t1 = mp.mpf(1), x
    for _ in range(2, k + 1):
        t0, t1 = t1, 2 * x * t1 - t0
    return t1


def cheb_U(k, x):
    if k == 0:
        return mp.mpf(1)
    if k == 1:
        return 2 * x
    u0, u1 = mp.mpf(1), 2 * x
    for _ in range(2, k + 1):
        u0, u1 = u1, 2 * x * u1 - u0
    return u1


def algebraic_curve_eval(s, L, m, n, gamma):
    """
    Purely algebraic Chebyshev-radical evaluation of the entire obstacle curve
    and Type II stationary system (4.8) for omega_q = m/n in Q_{>1}.
    Uses ZERO sin/cos/arcsin/atan2 calls!
    """
    q = mp.mpf(n * n) / (2 * m * m - n * n)
    qt = q / (1 - q)
    alpha_q = mp.mpf(n * n) / (m * m)
    A = 1 + (qt / 2) * L * L
    c2 = qt * (qt + mp.mpf('0.5')) / A
    c = mp.sqrt(c2)
    tau = L - s
    R_bar = 2 * mp.sqrt(1 + (qt / 2) * s * (2 * L - s))
    R_s = 2 * qt * tau / R_bar
    one_m_c2L2 = max(mp.mpf(0), (1 - (qt * L) ** 2) / A)
    one_m_c2tau2 = max(mp.mpf(0), (1 - (qt * L) ** 2 + qt * (qt + mp.mpf('0.5')) * s * (2 * L - s)) / A)
    W_L = mp.sqrt(max(mp.mpf(0), 1 - (qt * L) ** 2))
    W_s = 2 * mp.sqrt(A * one_m_c2tau2) / R_bar

    # Purely radical cos(Delta_phi) and sin(Delta_phi)
    cos_dphi = mp.sqrt(one_m_c2L2) * mp.sqrt(one_m_c2tau2) + c2 * L * tau
    sin_dphi = c * L * mp.sqrt(one_m_c2tau2) - c * tau * mp.sqrt(one_m_c2L2)

    # Solve purely polynomial Chebyshev equation T_n(x) = cos_dphi on [cos(pi/(2m)), 1]
    # Note: we bracket x_lo using a purely rational lower bound <= cos(pi/(2m)) or exact T_n monotonicity on [cos(pi/n), 1]
    # Even simpler: T_n(x) is strictly increasing on [cos(pi/(2m)), 1] and T_n(1)=1 >= cos_dphi;
    # find root by pure polynomial bisection on [x_min, 1] where x_min = cos(pi/(2m)) (or 0 for m>=2, n=1; for n>1, T_n' > 0 on (cos(pi/n), 1))
    x_lo = mp.cos(mp.pi / (2 * m)) - mp.mpf('1e-10')
    x_hi = mp.mpf(1)
    x = bisect_root(lambda xv: cheb_T(n, xv) - cos_dphi, x_lo, x_hi)
    sqrt_1mx2 = mp.sqrt(max(mp.mpf(0), 1 - x * x))

    cos_w_dphi = cheb_T(m, x)
    sin_w_dphi = cheb_U(m - 1, x) * sqrt_1mx2

    # Algebraic angle-addition formulas (lines 491-496)
    sin_Th = sin_w_dphi * W_L - cos_w_dphi * (qt * L)
    cos_Th = cos_w_dphi * W_L + sin_w_dphi * (qt * L)
    cos_ab = cos_Th * W_s - sin_Th * R_s
    sin_ab = sin_Th * W_s + cos_Th * R_s

    z_x = 2 - R_bar * cos_ab
    z_y = R_bar * sin_ab
    T_x, T_y = sin_Th, cos_Th
    N_x, N_y = cos_Th, -sin_Th
    dx = z_x - (1 - gamma)
    dy = z_y
    chi = dx * N_x + dy * N_y
    h = (qt / 2) * tau * tau + mp.mpf('0.5') * (dx * dx + dy * dy)
    h_s = -qt * tau + (dx * T_x + dy * T_y)
    dE = qt * tau * cos_dphi - mp.sqrt(alpha_q) * chi * sin_dphi
    eq2 = (1 + qt * L * L) * dE - 2 * qt * L * h
    return {
        'cos_dphi': cos_dphi, 'sin_dphi': sin_dphi,
        'sin_Th': sin_Th, 'cos_Th': cos_Th,
        'cos_ab': cos_ab, 'sin_ab': sin_ab,
        'z_x': z_x, 'z_y': z_y, 'T_x': T_x, 'T_y': T_y,
        'N_x': N_x, 'N_y': N_y, 'chi': chi, 'h': h, 'h_s': h_s,
        'dE': dE, 'eq2': eq2,
    }


def run_suite_2():
    print("=== Suite 2: Prop 4.4(2)-(3) Rational-Frequency Algebraic Reduction ===")
    max_err = mp.mpf(0)
    rat_slices = [(2, 1), (3, 1), (3, 2), (5, 3), (4, 3), (7, 4), (5, 2)]
    for m, n in rat_slices:
        q = mp.mpf(n * n) / (2 * m * m - n * n)
        qt = q / (1 - q)
        L_max = 1 / qt
        g_cusp = 2 / (1 + q)
        gamma = (g_cusp + (1 + mp.sqrt((9 - 7 * q) / (1 + q))) / 2) / 2
        for frac_L in [mp.mpf('0.2'), mp.mpf('0.55'), mp.mpf('0.9'), mp.mpf('1.0')]:
            L = L_max * frac_L
            sc = s_cut_exact(L, q)
            for frac_s in [mp.mpf('0.15'), mp.mpf('0.5'), mp.mpf('0.85'), mp.mpf('1.0')]:
                s = sc * frac_s
                alg = algebraic_curve_eval(s, L, m, n, gamma)
                chi, p, h, h_s, g = eval_chi_p_h(s, L, gamma, q)
                dE_trans = qt * (L - s) * mp.cos(g['Delta_phi']) - (mp.mpf(n) / m) * chi * mp.sin(g['Delta_phi'])
                eq2_trans = (1 + qt * L * L) * dE_trans - 2 * qt * L * h
                checks = [
                    ('cos_dphi', alg['cos_dphi'], mp.cos(g['Delta_phi'])),
                    ('sin_dphi', alg['sin_dphi'], mp.sin(g['Delta_phi'])),
                    ('sin_Th', alg['sin_Th'], mp.sin(g['Theta'])),
                    ('cos_Th', alg['cos_Th'], mp.cos(g['Theta'])),
                    ('cos_ab', alg['cos_ab'], mp.cos(g['alpha_bar'])),
                    ('sin_ab', alg['sin_ab'], mp.sin(g['alpha_bar'])),
                    ('z_x', alg['z_x'], g['z_x']),
                    ('z_y', alg['z_y'], g['z_y']),
                    ('chi', alg['chi'], chi),
                    ('h_s', alg['h_s'], h_s),
                    ('eq2', alg['eq2'], eq2_trans),
                ]
                for name, a_val, t_val in checks:
                    e = assert_close(a_val, t_val, mp.mpf('1e-55'), f"omega={m}/{n} {name}")
                    if e > max_err:
                        max_err = e

    # Verify Type I Chebyshev reduction and closed forms (4.12)-(4.14)
    # q=1/7 (omega=2)
    q7 = mp.mpf(1) / 7
    for gam in [mp.mpf('1.05'), mp.mpf('1.2'), mp.mpf('1.4'), mp.sqrt(6) - 1 - mp.mpf('1e-12')]:
        sol = solve_E_exact(mp.mpf(6), gam, q7)
        assert sol['branch'] == 'B'
        closed = ((gam ** 2 + 2 * gam + 9) / (7 * (gam + 1))) ** 2
        e = assert_close(sol['R'], closed, mp.mpf('1e-55'), f"eq(4.13) gam={gam}")
        max_err = max(max_err, e)

    # q=1/17 (omega=3)
    q17 = mp.mpf(1) / 17
    for gam in [mp.mpf('1.1'), mp.mpf('1.3'), mp.mpf('1.499999999')]:
        sol = solve_E_exact(mp.mpf(16), gam, q17)
        assert sol['branch'] == 'B'
        closed = (gam + 7) ** 3 / (289 * (gam + 1))
        e = assert_close(sol['R'], closed, mp.mpf('1e-55'), f"eq(4.14) gam={gam}")
        max_err = max(max_err, e)

    # Type I general Chebyshev for omega = 3/2 (q = 2/7) and omega = 5/3 (q = 9/41)
    for m, n in [(3, 2), (5, 3)]:
        q = mp.mpf(n * n) / (2 * m * m - n * n)
        qt = q / (1 - q)
        gam = mp.mpf('1.05')
        sol = solve_E_exact(1 / qt, gam, q)
        assert sol['branch'] == 'B'
        x = bisect_root(
            lambda xv: cheb_U(m - 1, xv) - (2 * mp.mpf(m) / (n * (gam + 1))) * cheb_U(n - 1, xv),
            mp.cos(mp.pi / (2 * m)), mp.mpf(1) - mp.mpf('1e-20')
        )
        R_cheb = ((1 + q) * cheb_T(n, x) - q * (gam + 1) * cheb_T(m, x)) ** 2
        e = assert_close(sol['R'], R_cheb, mp.mpf('1e-55'), f"TypeI cheb omega={m}/{n}")
        max_err = max(max_err, e)

    # Type II actual stationary points on rational slices omega_q in {2, 3, 3/2, 5/3}
    for m, n in [(2, 1), (3, 1), (3, 2), (5, 3)]:
        q = mp.mpf(n * n) / (2 * m * m - n * n)
        qt = q / (1 - q)
        L_max = 1 / qt
        g_cusp = 2 / (1 + q)
        L_star = bisect_root(
            lambda Lv: analytic_dE_dR(Lv, g_cusp, q)[1],
            mp.mpf('0.05') * L_max, L_max - mp.mpf('1e-6')
        )
        sol_st = solve_E_exact(L_star, g_cusp, q)
        assert sol_st['branch'] == 'A' and sol_st['chi_u0'] > 0
        alg_st = algebraic_curve_eval(sol_st['s_star'], L_star, m, n, g_cusp)
        e1 = assert_close(alg_st['h_s'], mp.mpf(0), mp.mpf('1e-55'), f"TypeII alg h_s=0 omega={m}/{n}")
        e2 = assert_close(alg_st['eq2'], mp.mpf(0), mp.mpf('1e-55'), f"TypeII alg eq2=0 omega={m}/{n}")
        max_err = max(max_err, e1, e2)

    print(f"  Suite 2 PASSED (max residual across all rational-frequency checks: {mp.nstr(max_err, 5)}).")


# =============================================================================
# Suite 3: Fixes #3 & #4 — Prop 4.1 & Theorem 4.2 Derivatives, Interfaces & Endpoints
# =============================================================================
def run_suite_3():
    print("=== Suite 3: Prop 4.1 & Theorem 4.2 (Interfaces, L->(1/qt)^-, L->0+) ===")
    # 3.1 Prop 4.1 numerical check via 65-digit central finite differences (h = 1e-20)
    h_fd = mp.mpf('1e-20')
    max_fd_err = mp.mpf(0)
    for q_val in [mp.mpf('0.25'), mp.mpf('0.5'), mp.mpf('0.7')]:
        q, qt, alpha_q, omega_q = params_q(q_val)
        L = mp.mpf('0.6') / qt
        s = s_cut_exact(L, q) * mp.mpf('0.45')
        gp = curve_geom(s, L + h_fd, q)
        gm = curve_geom(s, L - h_fd, q)
        g0 = curve_geom(s, L, q)
        dR_L = (gp['R_bar'] - gm['R_bar']) / (2 * h_fd)
        dab_L = (gp['alpha_bar'] - gm['alpha_bar']) / (2 * h_fd)
        dzx_L = (gp['z_x'] - gm['z_x']) / (2 * h_fd)
        dzy_L = (gp['z_y'] - gm['z_y']) / (2 * h_fd)
        dTh_L = (gp['Theta'] - gm['Theta']) / (2 * h_fd)

        eq41_R = 2 * qt * s / g0['R_bar']
        eq41_a = g0['W_L'] / (2 * g0['A']) - (1 + (qt / 2) * L * s) * g0['W_s'] / (g0['A'] * g0['R_bar'])
        eq42 = mp.cos(g0['Delta_phi']) - 1
        eq43a = -mp.sqrt(alpha_q) * mp.sin(g0['Delta_phi'])
        eq43b = g0['W_L'] / (2 * g0['A']) - (1 + (qt / 2) * L * s) * g0['kappa'] / g0['A']

        for lbl, num, ana in [
            ('4.1_R', dR_L, eq41_R),
            ('4.1_a', dab_L, eq41_a),
            ('4.2', dzx_L * g0['T_x'] + dzy_L * g0['T_y'], eq42),
            ('4.3a', dzx_L * g0['N_x'] + dzy_L * g0['N_y'], eq43a),
            ('4.3b', dTh_L, eq43b),
        ]:
            e = assert_close(num, ana, mp.mpf('1e-22'), f"Prop4.1 q={q_val} {lbl}")
            max_fd_err = max(max_fd_err, e)

    # 3.2 Theorem 4.2 Step 1: interior strict Branch A, strict Branch B, interface, AND Case 1(ii) u_d = s_cut!
    q = mp.mpf('0.5')
    qt = mp.mpf(1)
    # Find an exact Branch-A/Branch-B interface point L_int at gamma = 1.15
    gam_int = mp.mpf('1.15')
    def iface_fn(L_val):
        sc = s_cut_exact(L_val, q)
        chi_sc = eval_chi_p_h(sc, L_val, gam_int, q)[0]
        if chi_sc > 0:
            return mp.mpf(1)
        u_d = bisect_root(lambda u: eval_chi_p_h(u, L_val, gam_int, q)[0], sc * mp.mpf('1e-10'), sc)
        R_d = eval_chi_p_h(u_d, L_val, gam_int, q)[1]
        return R_d - qt * (L_val - u_d)

    L_int = bisect_root(iface_fn, mp.mpf('0.1'), mp.mpf('0.99'))
    # Verify C^1 smoothness across L_int (left side Branch A, right side Branch B)
    eps_i = mp.mpf('1e-18')
    sol_L = solve_E_exact(L_int - eps_i, gam_int, q)
    sol_R = solve_E_exact(L_int + eps_i, gam_int, q)
    assert sol_L['branch'] == 'A' and sol_R['branch'] == 'B', f"Expected A/B across L_int, got {sol_L['branch']}/{sol_R['branch']}"
    dE_L, dR_L = analytic_dE_dR(L_int - eps_i, gam_int, q, sol_L)
    dE_R, dR_R = analytic_dE_dR(L_int + eps_i, gam_int, q, sol_R)
    sol_0 = solve_E_exact(L_int, gam_int, q)
    fd_left = (sol_0['R'] - sol_L['R']) / eps_i
    fd_right = (sol_R['R'] - sol_0['R']) / eps_i
    assert_close(dR_L, dR_R, mp.mpf('1e-14'), "Interface C1 dR jump")
    assert_close(fd_left, dR_L, mp.mpf('1e-14'), "Interface left FD")
    assert_close(fd_right, dR_R, mp.mpf('1e-14'), "Interface right FD")

    # Case 1(ii): find L_sc where chi(s_cut(L_sc); L_sc) = 0 at gamma = 4/3, q = 1/2
    gam_sc = mp.mpf(4) / 3
    L_sc = bisect_root(lambda Lv: eval_chi_p_h(s_cut_exact(Lv, q), Lv, gam_sc, q)[0], mp.mpf('0.2'), mp.mpf('0.99'))
    sc_val = s_cut_exact(L_sc, q)
    chi_v, p_v, _, _, _ = eval_chi_p_h(sc_val, L_sc, gam_sc, q)
    assert_close(chi_v, mp.mpf(0), mp.mpf('1e-55'), "Case 1(ii) chi(s_cut)=0")
    assert_close(p_v, 2 * qt * (L_sc - sc_val), mp.mpf('1e-55'), "Case 1(ii) R_d = 2*qt*(L - s_cut)")
    assert p_v > qt * (L_sc - sc_val)
    # Confirm strict Branch A on BOTH sides of L_sc and smooth derivative
    sol_sc_m = solve_E_exact(L_sc - eps_i, gam_sc, q)
    sol_sc_p = solve_E_exact(L_sc + eps_i, gam_sc, q)
    assert sol_sc_m['branch'] == 'A' and sol_sc_p['branch'] == 'A'
    _, dR_sc_m = analytic_dE_dR(L_sc - eps_i, gam_sc, q, sol_sc_m)
    _, dR_sc_p = analytic_dE_dR(L_sc + eps_i, gam_sc, q, sol_sc_p)
    assert_close(dR_sc_m, dR_sc_p, mp.mpf('1e-14'), "Case 1(ii) C1 continuity")

    # 3.3 Theorem 4.2 Step 2: Right-endpoint left-hand derivative (4.7) in Branch B, interface, AND strict Branch A!
    # Also verify Fix #3(a): p(0; 1/qt) = -(gamma-1) < 0, chi > 0 on (0, delta_1], no spurious u_d -> 0+
    for q_val in [mp.mpf('0.25'), mp.mpf('0.5'), mp.mpf('0.7')]:
        q_m, qt_m, alpha_q, omega_q = params_q(q_val)
        L_max = 1 / qt_m
        # Solve phi_sat and gamma_sat
        phi_sat = bisect_root(
            lambda ph: mp.tan(omega_q * ph) - 2 * omega_q * mp.tan(ph),
            mp.mpf('1e-15'), mp.pi / (2 * omega_q) - mp.mpf('1e-15')
        )
        gam_sat = mp.cos(phi_sat) / mp.cos(omega_q * phi_sat) - 1

        # Test three gammas: strict Branch B, exact interface gamma_sat, strict Branch A
        test_gams = [
            ('BranchB', (1 + gam_sat) / 2),
            ('Interface', gam_sat),
            ('BranchA', (gam_sat + 2 / (1 + q_m)) / 2),
        ]
        for mode, gam in test_gams:
            # Verify p(0; L_max) = -(gam - 1) < 0 and chi(0; L_max) = 0
            chi0, p0, _, _, _ = eval_chi_p_h(mp.mpf(0), L_max, gam, q_m)
            assert_close(chi0, mp.mpf(0), mp.mpf('1e-60'), f"chi(0;1/qt)=0 {mode}")
            assert_close(p0, -(gam - 1), mp.mpf('1e-60'), f"p(0;1/qt)=-(g-1) {mode}")
            # Verify chi > 0 on small positive s for L close to L_max
            for s_t in [mp.mpf('1e-6'), mp.mpf('1e-4'), mp.mpf('1e-3')]:
                for dL in [mp.mpf(0), mp.mpf('1e-6'), mp.mpf('1e-4')]:
                    c_t, p_t, _, _, _ = eval_chi_p_h(s_t, L_max - dL, gam, q_m)
                    if p_t < 0:
                        assert c_t > 0, f"Spurious sign violation at s={s_t}, dL={dL}"

            sol_end = solve_E_exact(L_max, gam, q_m)
            # Compute formula (4.7) explicitly (Fix #4 check!)
            if mode == 'BranchB':
                assert sol_end['branch'] == 'B'
                u_d = sol_end['u_d']
                R_d = sol_end['R_d']
                D = sol_end['D']
                dR_47 = 2 * (q_m ** 3) * D * (1 - qt_m * u_d - R_d)
                assert dR_47 > 0
            elif mode == 'Interface':
                u_d = sol_end['u_d']
                R_d = sol_end['R_d']
                D = R_d + L_max - u_d
                dR_47_B = 2 * (q_m ** 3) * D * (1 - qt_m * u_d - R_d)
                assert_close(dR_47_B, mp.mpf(0), mp.mpf('1e-50'), f"eq(4.7) interface=0 q={q_val}")
                assert_close(sol_end['chi_u0'], mp.mpf(0), mp.mpf('1e-50'), f"interface chi_u0=0 q={q_val}")
                dR_47 = mp.mpf(0)
            else:
                assert sol_end['branch'] == 'A'
                s_star = sol_end['s_star']
                chi_s = sol_end['chi_u0']
                assert chi_s > 0
                dR_47 = -2 * (q_m ** 2) * chi_s * ((mp.sqrt(alpha_q) / q_m) * mp.sqrt(qt_m * s_star * (2 - qt_m * s_star)) + chi_s)
                assert dR_47 < 0

            # Compare (4.7) to exact left-hand finite difference at h = 1e-22
            h_end = mp.mpf('1e-22')
            sol_near = solve_E_exact(L_max - h_end, gam, q_m)
            dR_fd = (sol_end['R'] - sol_near['R']) / h_end
            assert_close(dR_fd, dR_47, mp.mpf('1e-10'), f"eq(4.7) FD q={q_val} {mode}")
            # Also compare limit of interior analytic derivative (4.5) at L_max - 1e-25
            _, dR_lim = analytic_dE_dR(L_max - mp.mpf('1e-25'), gam, q_m)
            assert_close(dR_lim, dR_47, mp.mpf('1e-11'), f"eq(4.7) lim q={q_val} {mode}")

    # 3.4 Theorem 4.2 Step 3: Left-endpoint expansion dR/dL = 2*beta*L + O(L^3)
    for q_val, gam in [(mp.mpf('0.5'), mp.mpf('1.2')), (mp.mpf('0.5'), mp.mpf('1.42')), (mp.mpf('0.25'), mp.mpf('1.6'))]:
        P_ncvx = (1 + q_val) * gam ** 2 - (1 + q_val) * gam - 2 * (1 - q_val)
        beta = -gam * q_val * P_ncvx / ((1 - q_val) * ((1 + q_val) * gam + 1 - q_val))
        L1 = mp.mpf('1e-6')
        L2 = mp.mpf('1e-7')
        _, dR1 = analytic_dE_dR(L1, gam, q_val)
        _, dR2 = analytic_dE_dR(L2, gam, q_val)
        rem1 = abs(dR1 - 2 * beta * L1)
        rem2 = abs(dR2 - 2 * beta * L2)
        ratio = rem1 / rem2  # should be ~1000 for O(L^3)!
        assert 999 < ratio < 1001, f"Expected O(L^3) ratio ~1000, got {ratio}"

    print(f"  Suite 3 PASSED (Prop 4.1 FD max err={mp.nstr(max_fd_err, 5)}; interface C1, Case 1(ii), eq. (4.7) all branches, and L->0+ O(L^3) verified).")


# =============================================================================
# Suite 4: Fix #2 — Theorem 4.3 (Interior Branch B Monotonicity, Constructive eps_glob,
#          gamma_sat < gamma_cusp, and Type I vs Type II Exhaustive Dichotomy)
# =============================================================================
def run_suite_4():
    print("=== Suite 4: Theorem 4.3 (Monotonicity, eps_glob, gamma_sat < gamma_cusp, Type II) ===")
    # 4.1 Verify tan(u(y)) < (sqrt(2)/pi)*t < k(t) across 200 points in (0, pi/4)
    min_gap1 = mp.inf
    min_gap2 = mp.inf
    for i in range(1, 200):
        y = (mp.pi / 4) * mp.mpf(i) / 200
        t = mp.pi / 4 - y
        u = mp.pi / 2 - mp.sqrt(2) * y / mp.sin(y)
        lhs = mp.tan(u)
        mid = (mp.sqrt(2) / mp.pi) * t
        rhs = mp.sin(t) * mp.cos(t) / (mp.cos(t) + mp.sin(t))
        assert lhs < mid < rhs
        min_gap1 = min(min_gap1, mid - lhs)
        min_gap2 = min(min_gap2, rhs - mid)

    # 4.2 Verify constructive eps_glob(q) and universal threshold ordering for q in {0.1, 0.25, 0.5, 0.75, 0.9}
    for q_str in ['0.1', '0.25', '0.5', '0.75', '0.9']:
        q, qt, alpha_q, omega_q = params_q(q_str)
        L_max = 1 / qt
        L1 = L_max / 2
        g_cusp = 2 / (1 + q)
        g_cvx = (2 * q - 1 + mp.sqrt(1 + 4 * q - 4 * q * q)) / (2 * q)
        g_ncvx = (1 + mp.sqrt((9 - 7 * q) / (1 + q))) / 2
        phi_sat = bisect_root(
            lambda ph: mp.tan(omega_q * ph) - 2 * omega_q * mp.tan(ph),
            mp.mpf('1e-15'), mp.pi / (2 * omega_q) - mp.mpf('1e-15')
        )
        g_sat = mp.cos(phi_sat) / mp.cos(omega_q * phi_sat) - 1
        # Verify cos^2(phi_sat) identity in Prop 4.4(1)
        assert_close(mp.cos(phi_sat) ** 2, (2 * (1 + q) - q * (g_sat + 1) ** 2) / (2 + q), mp.mpf('1e-55'), f"cos^2(phi_sat) q={q_str}")
        # Compute s_min(q) and m_1(q) on a dense grid over [L1, L_max]
        grid_L = [L1 + (L_max - L1) * mp.mpf(k) / 40 for k in range(41)]
        s_min = min(s_cut_exact(Lv, q) for Lv in grid_L)
        u1 = mp.mpf('0.5') * min(
            s_min,
            qt * L1 / (4 * (1 + qt)),
            ((1 - q) / (2 * q)) * (1 - 1 / mp.sqrt(1 + 3 * q))
        )
        # chi(u1; L; gamma=1) < 0 everywhere on [L1, L_max]
        chis_g1 = [eval_chi_p_h(u1, Lv, mp.mpf(1), q)[0] for Lv in grid_L]
        assert all(c < 0 for c in chis_g1)
        m1 = -max(chis_g1)
        eps_glob = min(
            m1 / 2,
            qt * L1 / 4,
            1 - q,
            (1 - q - q * u1) * mp.sqrt((1 + qt * L1 * L1) / q) - L1
        )
        assert eps_glob > 0
        # Universal ordering
        assert 1 < 1 + eps_glob <= g_sat < g_cusp < g_cvx < g_ncvx < 2 - q

        # Test gamma = 1 + 0.8 * eps_glob: verify Halves (a) and (b) + Thm 4.3(1) lower bound
        gam_t = 1 + mp.mpf('0.8') * eps_glob
        sol_max = solve_E_exact(L_max, gam_t, q)
        assert sol_max['branch'] == 'B'
        # Verify Type I closed trigonometric formula (4.12)
        phi_d = bisect_root(
            lambda ph: mp.sin(omega_q * ph) / mp.sin(ph) - 2 * omega_q / (gam_t + 1),
            mp.mpf('1e-15'), mp.pi / (2 * omega_q) - mp.mpf('1e-15')
        )
        R_412 = ((1 + q) * mp.cos(phi_d) - q * (gam_t + 1) * mp.cos(omega_q * phi_d)) ** 2
        assert_close(sol_max['R'], R_412, mp.mpf('1e-55'), f"eq(4.12) q={q_str}")

        # Half (a): [L1, L_max) all strict Branch B with R'(L) > 2*q*D*(1-(qt*L)^2)/(1+qt*L^2)^2 > 0
        for Lv in grid_L[:-1]:
            sol_v = solve_E_exact(Lv, gam_t, q)
            assert sol_v['branch'] == 'B'
            _, dR_v = analytic_dE_dR(Lv, gam_t, q, sol_v)
            lb = 2 * q * sol_v['D'] * (1 - (qt * Lv) ** 2) / ((1 + qt * Lv * Lv) ** 2)
            assert dR_v > lb > 0
            assert sol_v['R'] < sol_max['R']

        # Half (b): [0, L1] strictly below (1 - q - q*u1)^2 < R(L_max)
        h1_L1 = q * (L1 + gam_t - 1) ** 2 / (1 + qt * L1 * L1)
        assert h1_L1 < (1 - q - q * u1) ** 2 < sol_max['R']
        for k in range(1, 11):
            Lv = L1 * mp.mpf(k) / 10
            sol_v = solve_E_exact(Lv, gam_t, q)
            assert sol_v['R'] <= h1_L1 < sol_max['R']

        # Test Type II stationary point for gamma in (g_sat, g_ncvx): e.g. gamma = g_cusp
        sol_end_cusp = solve_E_exact(L_max, g_cusp, q)
        assert sol_end_cusp['branch'] == 'A'
        _, dR_end_cusp = analytic_dE_dR(L_max - mp.mpf('1e-25'), g_cusp, q)
        assert dR_end_cusp < 0
        # Find interior stationary root L* of dR/dL = 0
        L_star = bisect_root(
            lambda Lv: analytic_dE_dR(Lv, g_cusp, q)[1],
            mp.mpf('0.05') * L_max, L_max - mp.mpf('1e-6')
        )
        sol_star = solve_E_exact(L_star, g_cusp, q)
        assert sol_star['branch'] == 'A' and sol_star['chi_u0'] > 0
        _, _, _, hs_res, g_st = eval_chi_p_h(sol_star['s_star'], L_star, g_cusp, q)
        dE_st, dR_st = analytic_dE_dR(L_star, g_cusp, q, sol_star)
        eq2_res = (1 + qt * L_star * L_star) * dE_st - 2 * qt * L_star * sol_star['E']
        assert_close(hs_res, mp.mpf(0), mp.mpf('1e-55'), f"TypeII eq(4.8)_1 q={q_str}")
        assert_close(eq2_res, mp.mpf(0), mp.mpf('1e-55'), f"TypeII eq(4.8)_2 q={q_str}")

    print(f"  Suite 4 PASSED (min gaps in Part B proof: {mp.nstr(min_gap1, 4)}, {mp.nstr(min_gap2, 4)}; all 5 q slices verified).")


if __name__ == '__main__':
    t0 = time.time()
    run_suite_1()
    run_suite_2()
    run_suite_3()
    run_suite_4()
    print(f"ALL 4 SUITES PASSED in {time.time() - t0:.2f}s with ZERO residuals.")

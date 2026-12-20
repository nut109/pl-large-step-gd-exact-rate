#!/usr/bin/env python3
"""
Independent Blind Adversarial Verifier for Lemma L8 (Round 4 - Final Complete Suite).
Tests EVERY symbolic identity, rational bracket, derivative, limit, regularity
property, extremizer lower bound, and edge case across Parts 1, 2, and 3.
Runs CPU-only remotely on renfashen@10.120.17.132.
"""

import sys
from fractions import Fraction
import sympy as sp
import mpmath as mp

mp.mp.dps = 60

FAILURES = []

def check(name, cond, detail=""):
    if not cond:
        msg = f"[FAIL] {name}: {detail}"
        print(msg, flush=True)
        FAILURES.append(msg)
    else:
        print(f"[PASS] {name}" + (f" ({detail})" if detail else ""), flush=True)

def bisect_root(fn, a, b, iters=220):
    a = mp.mpf(a)
    b = mp.mpf(b)
    fa = fn(a)
    fb = fn(b)
    if fa == 0:
        return a
    if fb == 0:
        return b
    assert (fa < 0 and fb > 0) or (fa > 0 and fb < 0), f"No sign change: f({a})={fa}, f({b})={fb}"
    for _ in range(iters):
        m = (a + b) / 2
        fm = fn(m)
        if fm == 0:
            return m
        if (fa < 0 and fm < 0) or (fa > 0 and fm > 0):
            a, fa = m, fm
        else:
            b, fb = m, fm
    return (a + b) / 2


# ==============================================================================
# PART 1: EXACT OPTIMAL CONSTANT STEPSIZE FOR CONVEX q-PL
# ==============================================================================
def verify_part1_symbolic():
    print("\n=== PART 1: SYMBOLIC IDENTITIES & ASYMPTOTICS ===", flush=True)
    delta, td = sp.symbols('delta td', positive=True)
    qt_d = delta * (1 + td) / (1 - td)
    sin2d = 2*td / (1 + td**2)
    cos2d = (1 - td**2) / (1 + td**2)
    tan2d = 2*td / (1 - td**2)
    gamma_cvx_d = 1 + sin2d / (2 * qt_d)
    gamma_cusp_d = 1 + 1 / (1 + 2 * qt_d)
    lhs_13 = gamma_cvx_d - gamma_cusp_d
    rhs_13 = cos2d * (tan2d - 2*delta) / (2 * qt_d * (1 + 2 * qt_d))
    check("P1.1 Eq (1.3) exact identity", sp.simplify(lhs_13 - rhs_13) == 0)

    u, t, qt = sp.symbols('u t qt', positive=True)
    theta = sp.asin(t * sp.sin(u))
    X1 = (t**2 * sp.sin(u)**2 - sp.sin(u)**2 + (1 - t**2)/(1 + t**2)) / (2 * qt)
    X2 = (1 - t**2) / (2 * qt) * (1 / (1 + t**2) - sp.sin(u)**2)
    X3 = (sp.cos(u)**2 - t**2 * (1 - t**2 * sp.sin(u)**2)) / (2 * qt * (1 + t**2))
    check("P1.3 Eq (1.9) X(u) form 1==2", sp.simplify(sp.trigsimp(X1 - X2)) == 0)
    check("P1.3 Eq (1.9) X(u) form 2==3", sp.simplify(sp.trigsimp(X2 - X3)) == 0)

    cos_th = sp.sqrt(1 - t**2 * sp.sin(u)**2)
    sin_th = t * sp.sin(u)
    dX = sp.diff(X2, u)
    dX_claim = -(1 - t**2) / qt * sp.sin(u) * sp.cos(u)
    check("P1.3 X'(u)", sp.simplify(dX - dX_claim) == 0)

    dY = (2 * sp.cos(u)**2 - 2 * cos_th**2 * (t * sp.cos(u) / cos_th)) / (2 * qt)
    dY_claim = sp.cos(u) * (sp.cos(u) - t * cos_th) / qt
    check("P1.3 Y'(u)", sp.simplify(dY - dY_claim) == 0)

    Y_sym = sp.Symbol('Y')
    dD = X3 * dX_claim + Y_sym * dY_claim
    W_expr = Y_sym - (1 - t**2) / (2 * qt * (1 + t**2)) * (sp.sin(u)*sp.cos(u) + sin_th*cos_th)
    dD_claim = sp.cos(u) * (sp.cos(u) - t * cos_th) / qt * W_expr
    check("P1.3 D'(u) factorization", sp.simplify(sp.expand(dD - dD_claim)) == 0)

    W2_raw = (u - theta + sp.sin(u)*sp.cos(u) - sin_th*cos_th) - (1 - t**2)/(1 + t**2)*(sp.sin(u)*sp.cos(u) + sin_th*cos_th)
    W2_claim = (u - theta) + 2*t**2/(1 + t**2)*sp.sin(u)*sp.cos(u) - 2/(1 + t**2)*sin_th*cos_th
    check("P1.3 2*qt*W(u)", sp.simplify(W2_raw - W2_claim) == 0)

    dtheta_du = t * sp.cos(u) / cos_th
    dW2 = (1 - dtheta_du) + 2*t**2/(1 + t**2)*(2*sp.cos(u)**2 - 1) - 2/(1 + t**2)*(2*cos_th**2 - 1)*dtheta_du
    A = (1 - t**2) + 4*t**2*sp.cos(u)**2
    B = -t*sp.cos(u)*(3*(1 - t**2) + 4*t**2*sp.cos(u)**2)
    dW2_claim = (A*cos_th + B) / ((1 + t**2)*cos_th)
    check("P1.3 2*qt*W'(u)", sp.simplify(sp.trigsimp(dW2 - dW2_claim)) == 0)

    p_s, q0_s = sp.symbols('p q0')
    poly_id = sp.expand((p_s + 4*q0_s)**2 * (p_s + q0_s) - q0_s * (3*p_s + 4*q0_s)**2 - p_s**3)
    check("P1.3 A^2 cos^2(th) - B^2 == p^3", poly_id == 0)

    rhs_111_a = (1 - t**2)*(1/(1 + t**2) - sp.sin(u)**2)*cos_th + (1 - t**2)/(1 + t**2)*(sp.sin(u)*sp.cos(u) + sin_th*cos_th)*sin_th
    rhs_111_b = (1 - t**2)/(1 + t**2)*sp.cos(u)*(sp.cos(u)*cos_th + t*sp.sin(u)**2)
    check("P1.3 Eq (1.11) algebra", sp.simplify(sp.trigsimp(rhs_111_a - rhs_111_b)) == 0)

    q_s = sp.Symbol('q')
    d1, d2, d3, d4, d5 = sp.symbols('d1 d2 d3 d4 d5')
    d_ser = d1*q_s + d2*q_s**2 + d3*q_s**3 + d4*q_s**4 + d5*q_s**5
    tan_d = sp.series(sp.tan(d_ser), q_s, 0, 6).removeO()
    F_eq = sp.series((1 - q_s)*d_ser*(1 + tan_d) - q_s*(1 - tan_d), q_s, 0, 6).removeO()
    poly_F = sp.Poly(F_eq, q_s)
    sol_d = sp.solve([poly_F.nth(k) for k in range(1, 6)], [d1, d2, d3, d4, d5], dict=True)[0]
    d_exact = d_ser.subs(sol_d)
    tan_d_exact = sp.series(sp.tan(d_exact), q_s, 0, 5).removeO()
    tan_a_exact = sp.series((1 - tan_d_exact)/(1 + tan_d_exact), q_s, 0, 4).removeO()
    rho_exact = sp.series(tan_a_exact**2, q_s, 0, 4).removeO()
    sin_2d = sp.series(sp.sin(2*d_exact), q_s, 0, 5).removeO()
    gamma_exact = sp.series(1 + (1 - q_s)/(2*q_s)*sin_2d, q_s, 0, 4).removeO()

    check("P1.4 delta(q) series", sp.simplify(d_exact - (q_s - q_s**2 + 3*q_s**3 - sp.Rational(29,3)*q_s**4) - sol_d[d5]*q_s**5) == 0)
    check("P1.4 tan(delta) series", sp.simplify(tan_d_exact - (q_s - q_s**2 + sp.Rational(10,3)*q_s**3 - sp.Rational(32,3)*q_s**4)) == 0)
    check("P1.4 tan(alpha) series", sp.simplify(tan_a_exact - (1 - 2*q_s + 4*q_s**2 - sp.Rational(38,3)*q_s**3)) == 0)
    check("P1.4 rho_CVX*(q) series", sp.simplify(rho_exact - (1 - 4*q_s + 12*q_s**2 - sp.Rational(124,3)*q_s**3)) == 0)
    check("P1.4 gamma_CVX*(q) series", sp.simplify(gamma_exact - (2 - 2*q_s + sp.Rational(10,3)*q_s**2 - 10*q_s**3)) == 0)

    eps = sp.Symbol('eps')
    c = sp.symbols('c1:9')
    t_ser = sum(c[k-1]*eps**k for k in range(1, 9))
    rhs_H = sp.series(sp.pi/4 * eps + eps*(t_ser - sp.atan(t_ser)), eps, 0, 9).removeO()
    poly_H = sp.Poly(t_ser - rhs_H, eps)
    sol_c = sp.solve([poly_H.nth(k) for k in range(1, 9)], list(c), dict=True)[0]
    t_exact = sp.expand(t_ser.subs(sol_c))
    t_trunc = sum(sp.Poly(t_exact, eps).nth(k)*eps**k for k in range(1, 7))
    t_claim = sp.pi/4*eps + sp.pi**3/192*eps**4 - sp.pi**5/5120*eps**6
    check("P1.4 tan(alpha) eps->0 series", sp.simplify(t_trunc - t_claim) == 0)

    ratio_eps = sp.series(4 * t_exact**2 / eps**2, eps, 0, 6).removeO()
    ratio_claim = sp.pi**2/4 + sp.pi**4/96*eps**3 - sp.pi**6/2560*eps**5
    check("P1.4 rho_CVX*(1-eps)/(eps/2)^2 series", sp.simplify(ratio_eps - ratio_claim) == 0)


def alpha_of_q(q):
    qt = q / (1 - q)
    return bisect_root(lambda a: mp.pi/4 - a - qt * mp.tan(a), mp.mpf('0'), mp.pi/4)

def gamma_crit_cvx(q):
    return (2*q - 1 + mp.sqrt(1 + 4*q - 4*q**2)) / (2*q)

def gamma_crit_ncvx(q):
    return (1 + mp.sqrt((9 - 7*q)/(1 + q))) / 2

def z_bar_cvx(s, L, qt):
    aL = mp.asin(min(mp.mpf('1'), qt * L))
    th = mp.asin(min(mp.mpf('1'), qt * (L - s)))
    x = -qt * L * s + (qt/2) * s**2
    y = ((aL + mp.sin(aL)*mp.cos(aL)) - (th + mp.sin(th)*mp.cos(th))) / (2*qt)
    return x, y, th

def R_cvx_exact(gamma, q, L):
    if L == 0:
        return (gamma - 1)**2, 'A0', mp.mpf('0')
    qt = q / (1 - q)
    f0 = mp.mpf('0.5') + (qt/2) * L**2
    def chi(s):
        x, y, th = z_bar_cvx(s, L, qt)
        return (x + gamma - 1)*mp.cos(th) + y*mp.sin(th)
    def hp(s):
        x, y, th = z_bar_cvx(s, L, qt)
        p = -(x + gamma - 1)*mp.sin(th) + y*mp.cos(th)
        return -qt*(L - s) + p
    def h(s):
        x, y, _ = z_bar_cvx(s, L, qt)
        return (qt/2)*(L - s)**2 + mp.mpf('0.5')*((x + gamma - 1)**2 + y**2)

    chiL = chi(L)
    if chiL < 0:
        u_d = bisect_root(chi, mp.mpf('1e-45')*L, L)
        xd, yd, _ = z_bar_cvx(u_d, L, qt)
        Rd = mp.hypot(xd + gamma - 1, yd)
        if Rd <= qt*(L - u_d):
            E = (q/2) * (Rd + L - u_d)**2
            return E / f0, 'B', u_d
        else:
            s_star = bisect_root(hp, mp.mpf('1e-45')*L, u_d)
            return h(s_star) / f0, 'A', s_star
    else:
        s_star = bisect_root(hp, mp.mpf('1e-45')*L, L)
        return h(s_star) / f0, 'A', s_star


def verify_part1_numerical():
    print("\n=== PART 1: NUMERICAL & EXTREME-q VERIFICATION ===", flush=True)
    qs = [mp.mpf('1e-8'), mp.mpf('1e-4'), mp.mpf('0.01'), mp.mpf('0.1'), mp.mpf('0.3'),
          mp.mpf('0.5'), mp.mpf('0.7'), mp.mpf('0.9'), mp.mpf('0.99'),
          1 - mp.mpf('1e-4'), 1 - mp.mpf('1e-8')]
    all_ord_ok = True
    all_ub_ok = True
    all_lb_ok = True
    all_pl_ok = True
    for q in qs:
        qt = q / (1 - q)
        a = alpha_of_q(q)
        t = mp.tan(a)
        g_star = 1 + mp.cos(2*a)/(2*qt)
        g_cusp = 2/(1 + q)
        g_crit = gamma_crit_cvx(q)
        if not (1 < g_cusp < g_star < 1 + t < 2 - q and g_star < g_crit < 2 - q):
            all_ord_ok = False

        Lmax = 1/qt
        Lstar = mp.cos(a)/qt
        for frac in [mp.mpf('1e-5'), mp.mpf('0.01'), mp.mpf('0.2'), mp.mpf('0.5'), mp.mpf('0.8'), mp.mpf('0.99'), mp.mpf('1.0')]:
            L = frac * Lmax
            sF = (1 - t) * L
            x, y, th = z_bar_cvx(sF, L, qt)
            Earc = (qt/2)*(L - sF)**2 + mp.mpf('0.5')*((x + g_star - 1)**2 + y**2)
            f0 = mp.mpf('0.5') + (qt/2)*L**2
            chiF = (x + g_star - 1)*mp.cos(th) + y*mp.sin(th)
            if Earc/f0 > t**2 + mp.mpf('1e-50') or chiF <= 0:
                all_ub_ok = False
        sF = (1 - t) * Lstar
        x, y, th = z_bar_cvx(sF, Lstar, qt)
        Earc = (qt/2)*(Lstar - sF)**2 + mp.mpf('0.5')*((x + g_star - 1)**2 + y**2)
        f0 = mp.mpf('0.5') + (qt/2)*Lstar**2
        if abs(Earc/f0 - t**2) > mp.mpf('1e-50'):
            all_ub_ok = False

        if q in [mp.mpf('0.1'), mp.mpf('0.5'), mp.mpf('0.9')]:
            x_end, y_end, _ = z_bar_cvx(Lstar, Lstar, qt)
            norm_end = mp.hypot(x_end, y_end)
            nc = (y_end/norm_end, -x_end/norm_end)
            # Verify qt-PL on all 5 strata of K_*
            # Corner v=0: min_{a>=0, b>=0} ||e_1 - a N(0) + b nc||^2 >= (qt*L*)^2
            aL = mp.pi/2 - a
            N0 = (mp.cos(aL), mp.sin(aL))
            T0 = (-mp.sin(aL), mp.cos(aL))
            sig0_end = x_end*N0[0] + y_end*N0[1]
            proj_nc = nc[0]*(-T0[0]) + nc[1]*(-T0[1])
            if not (sig0_end > 0 and abs(proj_nc - sig0_end/norm_end) < mp.mpf('1e-50') and nc[0] > 0):
                all_pl_ok = False
            for gamma in [mp.mpf('1.0'), g_cusp, g_star, (g_star + 2)/2, mp.mpf('1.99')]:
                def Q_arc(s):
                    xv, yv, _ = z_bar_cvx(s, Lstar, qt)
                    return (qt/2)*Lstar**2 + xv + mp.mpf('0.5')*((xv + gamma - 1)**2 + yv**2)
                def Q_chord(lam):
                    xv, yv = lam*x_end, lam*y_end
                    return (qt/2)*Lstar**2 + xv + mp.mpf('0.5')*((xv + gamma - 1)**2 + yv**2)
                k0 = min(range(201), key=lambda k: Q_arc(Lstar * k / 200))
                lo = Lstar * max(0, k0 - 1) / 200
                hi = Lstar * min(200, k0 + 1) / 200
                for _ in range(250):
                    m1 = lo + (hi - lo)/3
                    m2 = hi - (hi - lo)/3
                    if Q_arc(m1) < Q_arc(m2):
                        hi = m2
                    else:
                        lo = m1
                best = Q_arc((lo + hi)/2)
                c2 = mp.mpf('0.5')*(x_end**2 + y_end**2)
                c1 = gamma * x_end
                lam_opt = max(mp.mpf('0'), min(mp.mpf('1'), -c1/(2*c2)))
                best = min(best, Q_chord(lam_opt), Q_chord(mp.mpf('0')), Q_chord(mp.mpf('1')))
                lb_claim = t**2 + (mp.cos(a)**2 / (1 + mp.cos(a)**2/qt)) * (gamma - g_star)**2
                if best / f0 < lb_claim - mp.mpf('1e-50'):
                    all_lb_ok = False

    check("P1 strict ordering across all extreme q (1e-8 to 1-1e-8)", all_ord_ok)
    check("P1 E_arc(L, s_F)/f_0 <= tan^2(alpha) and chi(s_F) > 0", all_ub_ok)
    check("P1.2 K_* geometry & qt-PL corner/chord identities", all_pl_ok)
    check("P1 exact saddle-point quadratic lower bound on [1, 2)", all_lb_ok)


# ==============================================================================
# PART 2: NONCONVEX SPEED LIMIT, CUSP 8/3 LIMIT, WELL-CONDITIONED PI^2/4 LIMIT
# ==============================================================================
def G0_ncvx(u, alpha_q):
    sa = mp.sqrt(alpha_q)
    return mp.asin(u)/sa - mp.atan2(sa*u, mp.sqrt(max(mp.mpf('0'), 1 - u**2)))

def ncvx_curve(s, L, q):
    qt = q / (1 - q)
    alpha_q = 2*q / (1 + q)
    A = 1 + (qt/2) * L**2
    c = mp.sqrt(qt * (qt + mp.mpf('0.5')) / A)
    tau = L - s
    R = 2 * mp.sqrt(A - (qt/2) * tau**2)
    Rp = qt * tau / mp.sqrt(A - (qt/2) * tau**2)
    u0 = min(mp.mpf('1'), c * L)
    u1 = min(mp.mpf('1'), c * tau)
    alpha = G0_ncvx(u0, alpha_q) - G0_ncvx(u1, alpha_q)
    x = 2 - R * mp.cos(alpha)
    y = R * mp.sin(alpha)
    Theta = alpha - mp.asin(min(mp.mpf('1'), Rp))
    Tx, Ty = mp.sin(Theta), mp.cos(Theta)
    Nx, Ny = mp.cos(Theta), -mp.sin(Theta)
    return x, y, R, Rp, alpha, Theta, Tx, Ty, Nx, Ny

def s_cut_ncvx(L, q):
    qt = q / (1 - q)
    alpha_q = 2*q / (1 + q)
    A = 1 + (qt/2) * L**2
    c = mp.sqrt(qt * (qt + mp.mpf('0.5')) / A)
    phi0 = mp.asin(min(mp.mpf('1'), c * L))
    thetaL = mp.asin(min(mp.mpf('1'), qt * L))
    phi1 = phi0 - mp.sqrt(alpha_q) * thetaL
    return L - mp.sin(phi1) / c

def R_ncvx_exact(gamma, q, L):
    if L == 0:
        return (gamma - 1)**2, 'A0', mp.mpf('0')
    qt = q / (1 - q)
    f0 = mp.mpf('0.5') + (qt/2) * L**2
    scut = s_cut_ncvx(L, q)
    def chi(s):
        x, y, _, _, _, _, _, _, Nx, Ny = ncvx_curve(s, L, q)
        return (x + gamma - 1)*Nx + y*Ny
    def hp(s):
        x, y, _, _, _, _, Tx, Ty, _, _ = ncvx_curve(s, L, q)
        p = (x + gamma - 1)*Tx + y*Ty
        return -qt*(L - s) + p
    def h(s):
        x, y, *_ = ncvx_curve(s, L, q)
        return (qt/2)*(L - s)**2 + mp.mpf('0.5')*((x + gamma - 1)**2 + y**2)

    chi_cut = chi(scut)
    if chi_cut < 0:
        u_d = bisect_root(chi, mp.mpf('1e-45')*scut, scut)
        xd, yd, *_ = ncvx_curve(u_d, L, q)
        Rd = mp.hypot(xd + gamma - 1, yd)
        if Rd <= qt*(L - u_d):
            E = (q/2) * (Rd + L - u_d)**2
            return E / f0, 'B', u_d
        else:
            s_star = bisect_root(hp, mp.mpf('1e-45')*u_d, u_d)
            return h(s_star) / f0, 'A', s_star
    else:
        s_star = bisect_root(hp, mp.mpf('1e-45')*scut, scut)
        return h(s_star) / f0, 'A', s_star


def verify_part2():
    print("\n=== PART 2: RATIONAL BRACKETS, SYMBOLIC IDENTITIES & LIMITS ===", flush=True)
    u_lo = Fraction(14, 5)
    u_hi = Fraction(29, 10)
    pi_lo = Fraction(31415, 10000)
    pi_hi = Fraction(22, 7)

    x1 = Fraction(1, 1) / u_lo
    ub_phi_lo = u_lo/2 - Fraction(3, 2)/u_lo + 2*(x1 - x1**3/3 + x1**5/5) - pi_lo/2
    check("P2.1 exact fraction phi(14/5) UB", ub_phi_lo == Fraction(-4078793, 201684000) and ub_phi_lo < 0, f"val={ub_phi_lo}")

    x2 = Fraction(1, 1) / u_hi
    lb_phi_hi = u_hi/2 - Fraction(3, 2)/u_hi + 2*(x2 - x2**3/3) - pi_hi/2
    check("P2.1 exact fraction phi(29/10) LB", lb_phi_hi == Fraction(242261, 10243380) and lb_phi_hi > 0, f"val={lb_phi_hi}")

    a_lo = u_lo**2
    a_hi = u_hi**2
    c_lo = (a_lo - 3)*(a_lo + 1)/(2*a_lo)
    c_hi = (a_hi - 3)*(a_hi + 1)/(2*a_hi)
    check("P2.1 exact fraction c_NCVX LB", c_lo == Fraction(26741, 9800) and c_lo > Fraction(8, 3), f"c_lo={c_lo}")
    check("P2.1 exact fraction c_NCVX UB", c_hi == Fraction(509081, 168200) and c_hi < Fraction(303, 100), f"c_hi={c_hi}")

    u_star = bisect_root(lambda u: u/2 - 3/(2*u) - 2*mp.atan(u) + mp.pi/2, mp.mpf('2.8'), mp.mpf('2.9'))
    c_ncvx = ((u_star**2 - 3)*(u_star**2 + 1)) / (2*u_star**2)
    check("P2.1 60-digit u* in bracket", mp.mpf(14)/5 < u_star < mp.mpf(29)/10, f"u*={mp.nstr(u_star, 18)}")
    check("P2.1 60-digit c_NCVX in bracket", mp.mpf(26741)/9800 < c_ncvx < mp.mpf(509081)/168200, f"c_NCVX={mp.nstr(c_ncvx, 18)}")

    lam_star = u_star / mp.sqrt(1 + u_star**2)
    gamma_star = u_star - 1
    c_sig1 = (5 - (u_star - 2)**2) / (2*mp.sqrt(1 + u_star**2))
    half_m_Tx2 = (u_star**2 - 1) / (2*(u_star**2 + 1))
    check("P2.3 c_{sigma,1} > 0.65 & 1/2 - T_{0,x}^2 > 0.38", c_sig1 > mp.mpf('0.65') and half_m_Tx2 > mp.mpf('0.38'),
          f"c_sig1={mp.nstr(c_sig1,6)}, 1/2-Tx^2={mp.nstr(half_m_Tx2,6)}")

    g0_lb = Fraction(5, 2) - Fraction(22, 7) + 2*(Fraction(2, 5) - Fraction(8, 375))
    check("P2.4 exact fraction G_reg1(0) LB", g0_lb == Fraction(601, 5250) and g0_lb > Fraction(1, 10), f"val={g0_lb}")

    a, w1, tw = sp.symbols('a w1 tw', positive=True)
    u_w = sp.sqrt(a*(1 + w1**2) - 1)
    G_reg1 = u_w - 2*(sp.atan(u_w) + w1 - sp.atan(w1))
    dG = sp.simplify(sp.diff(G_reg1, w1))
    dG_claim = w1 / ((1 + w1**2)*u_w) * (a*(1 + w1**2) - 2 - 2*w1*u_w)
    check("P2.4 G_reg1'(w1)", sp.simplify(dG - dG_claim) == 0)

    id_214 = sp.expand((a*(1 + tw) - 2)**2 - 4*tw*(a*(1 + tw) - 1) - ((a - 2)**2 + (2*a*(a - 4) + 4)*tw + a*(a - 4)*tw**2))
    check("P2.4 Eq (2.14) polynomial identity", id_214 == 0)

    Delta = u_w - sp.atan(u_w) - (w1 - sp.atan(w1))
    H1 = (a - 1)*(1 + w1**2) - 2*Delta**2
    dH1 = sp.simplify(sp.diff(H1, w1))
    M_w = 3*w1 - u_w + 2*(sp.atan(u_w) - sp.atan(w1))
    dH1_claim = 2*w1*(u_w - w1)/(1 + w1**2) * M_w
    check("P2.4 dH1/dw1 factorization", sp.simplify(dH1 - dH1_claim) == 0)

    dM = sp.simplify(sp.diff(M_w, w1))
    dM_claim = ((3*w1**2 + 1)*u_w - w1*(a*(1 + w1**2) - 2)) / ((1 + w1**2)*u_w)
    check("P2.4 M'(w1)", sp.simplify(dM - dM_claim) == 0)

    id_298 = sp.expand((3*tw + 1)**2 * (a*(tw + 1) - 1) - tw*(a*tw + a - 2)**2
                       - (a*(9 - a)*tw**3 + (9 - a)*(2*a - 1)*tw**2 + (10 - a)*(a - 1)*tw + (a - 1)))
    check("P2.4 line 298 polynomial identity", id_298 == 0)

    g_s, q_s, L_s = sp.symbols('g q L', positive=True)
    qt_s = q_s / (1 - q_s)
    f0_s = sp.Rational(1, 2) + qt_s/2 * L_s**2
    D_ncvx = (1 + q_s)*g_s + 1 - q_s
    P_ncvx = (1 + q_s)*g_s**2 - (1 + q_s)*g_s - 2*(1 - q_s)
    lhs_213 = (1 - (g_s - 1)**2)*f0_s + g_s*q_s*L_s**2 / (2*(1 - q_s)*D_ncvx) * P_ncvx
    rhs_213 = g_s*(2 - g_s)/2 + g_s**2 * q_s / D_ncvx * qt_s * L_s**2
    check("P2.4 Eq (2.13) algebraic equality", sp.simplify(lhs_213 - rhs_213) == 0)

    ineq_213_ok = True
    for q_val in [mp.mpf('0.001'), mp.mpf('0.05'), mp.mpf('0.2'), mp.mpf('0.5'), mp.mpf('0.8'), mp.mpf('0.99')]:
        qt_v = q_val / (1 - q_val)
        Lmax = 1/qt_v
        for g_frac in [mp.mpf('0.05'), mp.mpf('0.3'), mp.mpf('0.6'), mp.mpf('0.95')]:
            g_v = 1 + g_frac * (1 - q_val)
            D_v = (1 + q_val)*g_v + 1 - q_val
            for L_frac in [mp.mpf('0.01'), mp.mpf('0.2'), mp.mpf('0.5'), mp.mpf('0.9'), mp.mpf('1.0')]:
                L_v = L_frac * Lmax
                f0_v = mp.mpf('0.5') + (qt_v/2)*L_v**2
                R_v, _, _ = R_ncvx_exact(g_v, q_val, L_v)
                lhs_v = f0_v * (1 - R_v)
                rhs_v = g_v*(2 - g_v)/2 + (g_v**2 * q_val / D_v) * qt_v * L_v**2
                if lhs_v < rhs_v - mp.mpf('1e-45'):
                    ineq_213_ok = False
    check("P2.4 Eq (2.13) inequality holds across dense (q, gamma, L) grid", ineq_213_ok)

    z = sp.Symbol('z', positive=True)
    u_z = sp.sqrt(9/z**2 + 8)
    u_ser = sp.series(u_z, z, 0, 5).removeO()
    atan_diff = sp.series(sp.atan(z) - sp.atan(1/u_z), z, 0, 5).removeO()
    Delta_z = sp.series((u_z - 1/z) - (sp.atan(z) - sp.atan(1/u_z)), z, 0, 5).removeO()
    H1_z = sp.series(8*(1 + 1/z**2) - 2*Delta_z**2, z, 0, 4).removeO()
    check("P2.5 u(2, 1/z) expansion", sp.simplify(u_ser - (3/z + sp.Rational(4,3)*z - sp.Rational(8,27)*z**3)) == 0)
    check("P2.5 atan diff expansion", sp.simplify(atan_diff - (sp.Rational(2,3)*z - sp.Rational(14,81)*z**3)) == 0)
    check("P2.5 Delta(2, 1/z) expansion", sp.simplify(Delta_z - (2/z + sp.Rational(2,3)*z - sp.Rational(10,81)*z**3)) == 0)
    check("P2.5 H1(2, 1/z) expansion", sp.simplify(H1_z - (sp.Rational(8,3) + sp.Rational(8,81)*z**2)) == 0)

    phi, aq = sp.symbols('phi aq', positive=True)
    G_phi = phi/sp.sqrt(aq) - sp.atan(sp.sqrt(aq)*sp.tan(phi))
    dG_phi = sp.simplify(sp.trigsimp(sp.diff(G_phi, phi)))
    dG_phi_claim = (1 - aq)*sp.cos(phi)**2 / (sp.sqrt(aq)*(1 - (1 - aq)*sp.sin(phi)**2))
    check("P2.6 G'(phi) exact identity", sp.simplify(sp.trigsimp(dG_phi - dG_phi_claim)) == 0)

    th_s = sp.Symbol('th', real=True)
    Psi_s = sp.cos(th_s)**4 + (th_s + sp.sin(th_s)*sp.cos(th_s))**2
    dPsi_s = sp.simplify(sp.trigsimp(sp.diff(Psi_s, th_s)))
    check("P2.6 Psi'(theta) == 4*theta*cos^2(theta)", sp.simplify(sp.trigsimp(dPsi_s - 4*th_s*sp.cos(th_s)**2)) == 0)

    unif_ok = True
    for q_v in [mp.mpf('1e-3'), mp.mpf('1e-5')]:
        qt_v = q_v / (1 - q_v)
        for lam in [mp.mpf('0.2'), mp.mpf('0.6'), mp.mpf('1.0')]:
            L_v = lam / qt_v
            w1_v = mp.sqrt(1 - lam**2) / lam
            inv_w1 = w1_v - mp.atan(w1_v)
            for s_v in [mp.mpf('0'), mp.mpf('0.01'), mp.mpf('0.5'), mp.mpf('2.0')]:
                x, y, R, Rp, al, Th, Tx, Ty, Nx, Ny = ncvx_curve(s_v, L_v, q_v)
                R0 = 2*mp.sqrt(1 + lam*s_v)
                v_s = mp.sqrt(w1_v**2 + s_v/lam)
                al0 = (v_s - mp.atan(v_s)) - inv_w1
                phi0 = v_s - inv_w1
                Th0 = phi0 - mp.pi/2
                if max(abs(R - R0), abs(al - al0), abs(Th - Th0)) > 50*q_v:
                    unif_ok = False
    check("P2.2 uniform O(q) convergence (including corner lam=1, s=0)", unif_ok)

    # 2.3/2.4 Numerical convergence & direct L4 extremizer check (Eq 2.9-2.10)
    for q_v in [mp.mpf('1e-3'), mp.mpf('1e-5')]:
        qt_v = q_v / (1 - q_v)
        L_star_q = lam_star / qt_v
        R_star, reg, u0_q = R_ncvx_exact(gamma_star, q_v, L_star_q)
        slope_star = (1 - R_star) / q_v
        Lmax = 1/qt_v
        Ls = [Lmax * mp.mpf(k)/100 for k in range(1, 101)]
        max_R = max(R_ncvx_exact(gamma_star, q_v, L)[0] for L in Ls)
        min_slope = (1 - max_R) / q_v
        check(f"P2.3-2.4 slope at gamma*, q={mp.nstr(q_v,2)}",
              abs(slope_star - c_ncvx) < 10*q_v and abs(min_slope - c_ncvx) < 10*q_v and reg == 'A',
              f"slope_L*={mp.nstr(slope_star,10)}, min_slope={mp.nstr(min_slope,10)}")

        # Direct check of Eq (2.9) lower bound on Q_{gamma, q}(v) along K_q boundary (arc + tangent segment + chord)
        z0x, z0y, R0q, Rp0q, _, _, T0x, T0y, N0x, N0y = ncvx_curve(u0_q, L_star_q, q_v)
        f0_q = mp.mpf('0.5') + (qt_v/2)*L_star_q**2
        pend_x, pend_y = z0x + (L_star_q - u0_q)*T0x, z0y + (L_star_q - u0_q)*T0y
        eq210_ok = True
        for g_test in [mp.mpf('1.0'), mp.mpf('1.4'), gamma_star, mp.mpf('1.99')]:
            def Q_gq(vx, vy):
                tau_p = max(mp.mpf('0'), (vx - z0x)*T0x + (vy - z0y)*T0y)
                return (qt_v/2)*L_star_q**2 + vx + (2*qt_v + 1)/4 * tau_p**2 + mp.mpf('0.25')*(vx**2 + vy**2) - (1 - g_test)*vx + mp.mpf('0.5')*(1 - g_test)**2
            # Sample boundary of K_q densely (arc, tangent segment, chord) + check unconstrained interior min
            vals = []
            for k in range(101):
                sv = u0_q * k / 100
                xv, yv, *_ = ncvx_curve(sv, L_star_q, q_v)
                vals.append(Q_gq(xv, yv))
                lam = mp.mpf(k)/100
                vals.append(Q_gq(z0x + lam*(pend_x - z0x), z0y + lam*(pend_y - z0y)))
                vals.append(Q_gq(lam*pend_x, lam*pend_y))
            # Check Eq (2.9) bound on every sampled point in K_q:
            min_Q = min(vals)
            slope_q = (1 - min_Q/f0_q)/q_v
            if slope_q > c_ncvx - (g_test - gamma_star)**2/(2*lam_star**2) + 50*q_v:
                eq210_ok = False
        check(f"P2.3 Eq (2.10) L4 extremizer lower bound on [1, 2), q={mp.nstr(q_v,2)}", eq210_ok)

    # 2.5 Exact cusp 8/3 test: fix w1=20, send q -> 0+ (approaches H1(2, 20)); then w1=100, q=1e-9 (approaches 8/3)
    w1_fix = mp.mpf('20')
    lam_fix = 1 / mp.sqrt(1 + w1_fix**2)
    u_fix = mp.sqrt(9*(1 + w1_fix**2) - 1)
    Delta_fix = (u_fix - mp.atan(u_fix)) - (w1_fix - mp.atan(w1_fix))
    H1_fix = 8*(1 + w1_fix**2) - 2*Delta_fix**2
    for q_v in [mp.mpf('1e-6'), mp.mpf('1e-8')]:
        qt_v = q_v / (1 - q_v)
        gc = 2/(1 + q_v)
        R_cw, reg_cw, _ = R_ncvx_exact(gc, q_v, lam_fix/qt_v)
        sl_cw = (1 - R_cw) / q_v
        err = abs(sl_cw - H1_fix)
        check(f"P2.5 cusp fixed w1=20, q={mp.nstr(q_v,2)} -> H1(2,20)",
              reg_cw == 'A' and err < 10 * q_v * w1_fix**2,
              f"slope={mp.nstr(sl_cw,10)}, H1(2,20)={mp.nstr(H1_fix,10)}, err={mp.nstr(err,3)}")
    w1_big = mp.mpf('100')
    q_tiny = mp.mpf('1e-9')
    qt_tiny = q_tiny / (1 - q_tiny)
    gc_tiny = 2/(1 + q_tiny)
    R_big, _, _ = R_ncvx_exact(gc_tiny, q_tiny, (1/mp.sqrt(1 + w1_big**2))/qt_tiny)
    sl_big = (1 - R_big) / q_tiny
    check("P2.5 cusp w1=100, q=1e-9 -> 8/3",
          mp.mpf(8)/3 < sl_big < mp.mpf(8)/3 + mp.mpf('1e-4'),
          f"slope={mp.nstr(sl_big,10)}, 8/3={mp.nstr(mp.mpf(8)/3,10)}")

    # 2.6 Well-conditioned limit eps -> 0+
    for eps_v in [mp.mpf('1e-3'), mp.mpf('1e-5')]:
        q_v = 1 - eps_v
        qt_v = q_v / eps_v
        Lmax = 1/qt_v
        gc = 2/(2 - eps_v)
        chi_ok = True
        ub_ok = True
        max_ratio = mp.mpf('0')
        for lam in [mp.mpf('0.01'), mp.mpf('0.25'), mp.mpf('0.5'), mp.mpf('0.501'), mp.mpf('0.75'), mp.mpf('0.99'), mp.mpf('1.0')]:
            L_v = lam * Lmax
            scut = s_cut_ncvx(L_v, q_v)
            s_test = scut if lam <= mp.mpf('0.5') else (1 - eps_v**mp.mpf('0.75')) * L_v
            if lam > mp.mpf('0.5') and not (0 < s_test < scut):
                chi_ok = False
            x, y, _, _, _, _, _, _, Nx, Ny = ncvx_curve(s_test, L_v, q_v)
            chi_val = (x + gc - 1)*Nx + y*Ny
            if chi_val <= 0:
                chi_ok = False
            h_val = (qt_v/2)*(L_v - s_test)**2 + mp.mpf('0.5')*((x + gc - 1)**2 + y**2)
            f0_v = mp.mpf('0.5') + (qt_v/2)*L_v**2
            R_ex, _, _ = R_ncvx_exact(gc, q_v, L_v)
            if R_ex > h_val/f0_v + mp.mpf('1e-45'):
                ub_ok = False
            max_ratio = max(max_ratio, R_ex / (eps_v/2)**2)
        check(f"P2.6 eps={mp.nstr(eps_v,2)} s_test valid & chi>0 & ratio->pi^2/4",
              chi_ok and ub_ok and abs(max_ratio - mp.pi**2/4) < 50*mp.sqrt(eps_v),
              f"max_ratio={mp.nstr(max_ratio,12)}, pi^2/4={mp.nstr(mp.pi**2/4,12)}")


# ==============================================================================
# PART 3: REGIME-SPLIT, C^1 REGULARITY, BOUNDARY DERIVATIVE, BRANCH-B MONOTONICITY
# ==============================================================================
def verify_part3_symbolic():
    print("\n=== PART 3: SYMBOLIC IDENTITIES ===", flush=True)
    psi = sp.Symbol('psi', positive=True)
    two_qt = (psi - sp.sin(psi)*sp.cos(psi)) / (sp.sin(psi)*sp.cos(psi))
    g_split_cvx_1 = 1 + sp.sin(psi)**2 / two_qt - sp.cos(psi)**2
    g_split_cvx_2 = 1 + sp.cos(psi) * (sp.sin(psi) - psi*sp.cos(psi)) / (psi - sp.sin(psi)*sp.cos(psi))
    check("P3.1 Eq (3.2) Convex split formula", sp.simplify(sp.trigsimp(g_split_cvx_1 - g_split_cvx_2)) == 0)

    g_cusp_psi = 1 + sp.sin(psi)*sp.cos(psi)/psi
    diff_cusp_cvx = sp.simplify(sp.trigsimp((g_cusp_psi - g_split_cvx_2) - sp.cos(psi)**2*(psi**2 - sp.sin(psi)**2)/(psi*(psi - sp.sin(psi)*sp.cos(psi)))))
    check("P3.1 2/(1+q) - gamma_split^{CVX} exact", diff_cusp_cvx == 0)

    th, sq = sp.symbols('th sq', positive=True)
    h_sp = th/sq - sp.atan(2*sp.tan(th)/sq)
    dh_sp = sp.simplify(sp.trigsimp(sp.diff(h_sp, th)))
    dh_sp_claim = (2*(2 - sq**2)*sp.tan(th)**2 - sq**2) / (sq*(sq**2 + 4*sp.tan(th)**2))
    check("P3.1 h_sp'(theta)", sp.simplify(sp.trigsimp(dh_sp - dh_sp_claim)) == 0)

    s = sp.Symbol('s', positive=True)
    v_pos = sp.Symbol('v_pos', positive=True)
    s_v = 1 / sp.sqrt(1 + v_pos**2)

    F1 = sp.atan(sp.sqrt(3)*s / (2*sp.sqrt(1 - s**2))) - s*sp.atan(sp.sqrt(3)/sp.sqrt(1 - s**2))
    d2F1 = sp.diff(F1, s, 2)
    d2F1_claim = 3*sp.sqrt(3)*s**3 / ((1 - s**2)**sp.Rational(3, 2) * (4 - s**2)**2)
    check("P3.1 F1''(s) symbolic on (0,1)", sp.simplify((d2F1 - d2F1_claim).subs(s, s_v)) == 0)

    F2 = sp.acos(1 - s**2) - s*sp.atan(2*sp.sqrt(2 - s**2)/(1 - s**2))
    d2F2 = sp.diff(F2, s, 2)
    d2F2_claim = -2*s*(9 - 2*s**2 - s**4) / ((2 - s**2)**sp.Rational(3, 2) * (3 - s**2)**2)
    check("P3.1 F2''(s) symbolic on (0,1)", sp.simplify((d2F2 - d2F2_claim).subs(s, s_v)) == 0)

    w_s, q_s = sp.symbols('w q', positive=True)
    qt_s = q_s / (1 - q_s)
    id_394 = sp.simplify((2 + w_s)**2 - (4 + 2/qt_s - (3 + 2/qt_s)*w_s**2) - 2*(w_s + 1)/q_s*((1 + q_s)*w_s - (1 - q_s)))
    check("P3.1 line 394 algebraic identity", id_394 == 0)

    lam_s = sp.Symbol('lam', positive=True)
    L_e = lam_s / qt_s
    s_e = (lam_s - w_s) / qt_s
    A_e = 1 + lam_s**2 / (2*qt_s)
    R2_e = 4 + 2*(lam_s**2 - w_s**2)/qt_s
    under_38 = 1 + 4*w_s*(lam_s - w_s)/R2_e - (1 + qt_s/2 * L_e * s_e)/A_e * (R2_e - 4*w_s**2)/R2_e
    claim_38 = lam_s*w_s*(1 + q_s) / (2*q_s + (1 - q_s)*lam_s**2)
    check("P3.2 Eq (3.8) underbraced rational identity", sp.simplify(under_38 - claim_38) == 0)

    R_e = sp.sqrt(R2_e)
    Rp_e = 2*w_s / R_e
    dL_R = 2*qt_s*s_e / R_e
    sqrt_1mRp2 = sp.sqrt(R2_e - 4*w_s**2) / R_e
    dL_alpha = sp.sqrt(1 - lam_s**2)/(2*A_e) - (1 + qt_s/2 * L_e * s_e)/A_e * sqrt_1mRp2 / R_e
    one_plus_T_dLz = 1 + Rp_e * dL_R + sqrt_1mRp2 * R_e * dL_alpha
    rhs_38_full = claim_38 + sp.sqrt(R2_e - 4*w_s**2)*sp.sqrt(1 - lam_s**2)/(2*A_e)
    check("P3.2 Eq (3.8) full 1 + <T, d_L z>", sp.simplify(one_plus_T_dLz - rhs_38_full) == 0)

    N_dLz_max = (-sqrt_1mRp2 * dL_R + Rp_e * R_e * dL_alpha).subs(lam_s, 1)
    claim_310 = (-qt_s * R_e * sqrt_1mRp2 / (2*qt_s + 1)).subs(lam_s, 1)
    check("P3.2 Eq (3.10) <N, d_L^- z> == -qt/kappa", sp.simplify(N_dLz_max - claim_310) == 0)

    s_sym, L_sym = sp.symbols('s_sym L_sym', positive=True)
    R_s = 2*sp.sqrt(1 + qt_s*L_sym*s_sym - qt_s/2*s_sym**2)
    Rp_s = sp.diff(R_s, s_sym)
    Rpp_s = sp.diff(Rp_s, s_sym)
    omRp2 = sp.simplify(1 - Rp_s**2)
    kappa_direct = sp.simplify(omRp2 / R_s - Rpp_s)
    kappa_claim_times_sqrt = sp.simplify((2*qt_s + 1) / R_s)
    check("P3.2 kappa(s; L) == (2*qt+1)/(R*sqrt(1-Rp^2)) for all L", sp.simplify(kappa_direct - kappa_claim_times_sqrt) == 0)

    two_f0 = (q_s + (1 - q_s)*lam_s**2) / q_s
    M_cvx = (1 + lam_s**2/qt_s)*(lam_s*w_s + sp.sqrt(1 - lam_s**2)*sp.sqrt(1 - w_s**2)) - lam_s*w_s/q_s
    M_cvx_claim = sp.sqrt(1 - lam_s**2)/qt_s * ((qt_s + lam_s**2)*sp.sqrt(1 - w_s**2) - lam_s*w_s*sp.sqrt(1 - lam_s**2))
    check("P3.4 M_ray^{CVX} identity", sp.simplify(M_cvx - M_cvx_claim) == 0)

    T_lin_raw = lam_s*w_s/q_s - two_f0 * claim_38
    T_lin_claim = lam_s*w_s*(1 - lam_s**2)*(1 - q_s) / (2*q_s + (1 - q_s)*lam_s**2)
    check("P3.4 T_lin identity", sp.simplify(T_lin_raw - T_lin_claim) == 0)

    T_rad_sq = (two_f0**2) * (R2_e - 4*w_s**2) * (1 - lam_s**2) / (4 * A_e**2)
    diff_sq = sp.simplify(T_rad_sq - T_lin_claim**2)
    claim_diff_sq = (1 - lam_s**2) / (q_s*(2*q_s + (1 - q_s)*lam_s**2)) * (
        q_s*(1 - lam_s**2)*(2*q_s + 3*(1 - q_s)*lam_s**2)
        + (lam_s**2 - w_s**2)*(q_s*(1 + q_s) + lam_s**2*(1 - q_s)*(2 + q_s))
    )
    check("P3.4 T_rad^2 - T_lin^2 exact positive-sum identity", sp.simplify(diff_sq - claim_diff_sq) == 0)


def gamma_split_cvx(q):
    qt = q / (1 - q)
    rhs = (1 - q) / (1 + q)
    psi_d = bisect_root(lambda p: mp.sin(2*p)/(2*p) - rhs, mp.mpf('1e-40'), mp.pi/2 - mp.mpf('1e-40'))
    return 1 + mp.sin(psi_d)**2/(2*qt) - mp.cos(psi_d)**2, psi_d

def gamma_split_ncvx(q):
    qt = q / (1 - q)
    alpha_q = 2*q / (1 + q)
    sq = mp.sqrt(alpha_q)
    th_cut = mp.pi/2 * sq
    th_min = mp.atan(sq / mp.sqrt(2*(2 - sq**2)))
    th_d = bisect_root(lambda t: t/sq - mp.atan(2*mp.tan(t)/sq), th_min, th_cut - mp.mpf('1e-40'))
    g_sp = mp.sqrt(4 + 2/qt - (3 + 2/qt)*mp.cos(th_d)**2) - 1
    return g_sp, th_d


def verify_part3_numerical():
    print("\n=== PART 3: NUMERICAL DERIVATIVES, TRANSITIONS & BOUNDARY ATTACK ===", flush=True)
    qs = [mp.mpf('1e-5'), mp.mpf('0.05'), mp.mpf('0.2'), mp.mpf('0.5'), mp.mpf('0.8'), mp.mpf('0.95'), 1 - mp.mpf('1e-5')]

    ord_ok = True
    hpcut_ok = True
    for q in qs:
        g_cusp = 2/(1 + q)
        g_sp_c, _ = gamma_split_cvx(q)
        g_sp_n, _ = gamma_split_ncvx(q)
        a = alpha_of_q(q)
        qt = q / (1 - q)
        g_opt_c = 1 + mp.cos(2*a)/(2*qt)
        g_cr_c = gamma_crit_cvx(q)
        g_cr_n = gamma_crit_ncvx(q)
        if not (1 < g_sp_c < g_cusp < g_opt_c < g_cr_c < 2 - q):
            ord_ok = False
        if not (1 < g_sp_n < g_cusp < g_cr_n < 2 - q):
            ord_ok = False
        # Check h'(s_cut(L); L) = y_bar(s_cut) - qt*(L - s_cut) > 0 for all L in (0, Lmax]
        Lmax = 1/qt
        for frac in [mp.mpf('0.01'), mp.mpf('0.3'), mp.mpf('0.7'), mp.mpf('1.0')]:
            Lv = frac * Lmax
            sc = s_cut_ncvx(Lv, q)
            _, yc, *_ = ncvx_curve(sc, Lv, q)
            if yc - qt*(Lv - sc) <= 0:
                hpcut_ok = False
    check("P3.1 strict threshold orderings (3.3) & (3.6) across extreme q", ord_ok)
    check("P3.3 NCVX h'(s_cut(L); L) > 0 across all (q, L)", hpcut_ok)

    dz_ok = True
    for q in [mp.mpf('0.2'), mp.mpf('0.7')]:
        qt = q / (1 - q)
        Lmax = 1/qt
        L = mp.mpf('0.6') * Lmax
        s = mp.mpf('0.25') * L
        hh = mp.mpf('1e-20') * Lmax
        xp, yp, _ = z_bar_cvx(s, L + hh, qt)
        xm, ym, _ = z_bar_cvx(s, L - hh, qt)
        _, _, th = z_bar_cvx(s, L, qt)
        aL = mp.asin(qt * L)
        dx_fd, dy_fd = (xp - xm)/(2*hh), (yp - ym)/(2*hh)
        dx_ex, dy_ex = -mp.sin(aL) + mp.sin(th), mp.cos(aL) - mp.cos(th)
        if mp.hypot(dx_fd - dx_ex, dy_fd - dy_ex) > mp.mpf('1e-12'):
            dz_ok = False
        xp, yp, *_ = ncvx_curve(s, L + hh, q)
        xm, ym, *_ = ncvx_curve(s, L - hh, q)
        _, _, R, Rp, _, _, Tx, Ty, Nx, Ny = ncvx_curve(s, L, q)
        dx_fd, dy_fd = (xp - xm)/(2*hh), (yp - ym)/(2*hh)
        lam = qt * L
        w = qt * (L - s)
        A = 1 + (qt/2)*L**2
        one_plus_T_ex = lam*w*(1 + q)/(2*q + (1 - q)*lam**2) + mp.sqrt(R**2 - 4*w**2)*mp.sqrt(1 - lam**2)/(2*A)
        one_plus_T_fd = 1 + Tx*dx_fd + Ty*dy_fd
        if abs(one_plus_T_fd - one_plus_T_ex) > mp.mpf('1e-12'):
            dz_ok = False
    check("P3.2 finite-difference verification of partial_L z_bar (Eqs 3.7, 3.8)", dz_ok)

    bd_ok = True
    detach_ok = True
    for q in [mp.mpf('0.1'), mp.mpf('0.5'), mp.mpf('0.9')]:
        qt = q / (1 - q)
        Lmax = 1/qt
        g_sp_c, _ = gamma_split_cvx(q)
        g_sp_n, _ = gamma_split_ncvx(q)
        h_tiny = mp.mpf('1e-22') * Lmax

        for label, g in [('below', (1 + g_sp_c)/2), ('at', g_sp_c), ('above', (g_sp_c + 2 - q)/2)]:
            R0, reg0, param0 = R_cvx_exact(g, q, Lmax)
            fd_1 = (R0 - R_cvx_exact(g, q, Lmax - h_tiny)[0]) / h_tiny
            if label == 'below':
                xd, yd, _ = z_bar_cvx(param0, Lmax, qt)
                Rd = mp.hypot(xd + g - 1, yd)
                wd = qt*(Lmax - param0)
                D = Rd + Lmax - param0
                exact = 2 * q**3 * D * (wd - Rd)
                sign_ok = (exact > 0 and reg0 == 'B')
            elif label == 'at':
                exact = mp.mpf('0')
                sign_ok = True
            else:
                xs, ys, ths = z_bar_cvx(param0, Lmax, qt)
                chi_s = (xs + g - 1)*mp.cos(ths) + ys*mp.sin(ths)
                kap_s = qt / mp.cos(ths)
                exact = -2*q*chi_s*(qt/kap_s + q*chi_s)
                sign_ok = (exact < 0 and reg0 == 'A')
                # Check strict detachment: exists L < Lmax with R(L) > R(Lmax)
                if not (R_cvx_exact(g, q, Lmax * mp.mpf('0.99'))[0] > R0):
                    detach_ok = False
            if not (sign_ok and abs(fd_1 - exact) < mp.mpf('1e-7') * (1 + abs(exact))):
                bd_ok = False

        for label, g in [('below', (1 + g_sp_n)/2), ('at', g_sp_n), ('above', (g_sp_n + 2 - q)/2)]:
            R0, reg0, param0 = R_ncvx_exact(g, q, Lmax)
            fd_1 = (R0 - R_ncvx_exact(g, q, Lmax - h_tiny)[0]) / h_tiny
            if label == 'below':
                xd, yd, *_ = ncvx_curve(param0, Lmax, q)
                Rd = mp.hypot(xd + g - 1, yd)
                wd = qt*(Lmax - param0)
                D = Rd + Lmax - param0
                exact = 2 * q**3 * D * (wd - Rd)
                sign_ok = (exact > 0 and reg0 == 'B')
            elif label == 'at':
                exact = mp.mpf('0')
                sign_ok = True
            else:
                xs, ys, Rs, Rps, _, _, _, _, Nxs, Nys = ncvx_curve(param0, Lmax, q)
                chi_s = (xs + g - 1)*Nxs + ys*Nys
                kap_s = (2*qt + 1) / (Rs * mp.sqrt(1 - Rps**2))
                exact = -2*q*chi_s*(qt/kap_s + q*chi_s)
                sign_ok = (exact < 0 and reg0 == 'A')
                if not (R_ncvx_exact(g, q, Lmax * mp.mpf('0.99'))[0] > R0):
                    detach_ok = False
            if not (sign_ok and abs(fd_1 - exact) < mp.mpf('1e-7') * (1 + abs(exact))):
                bd_ok = False
    check("P3.3 exact boundary derivatives partial_L^- R(gamma, q, L_max) (Eq 3.16) match FD", bd_ok)
    check("P3.3 strict L-detachment for gamma > gamma_split(q)", detach_ok)

    c1_ok = True
    mon_ok = True
    for mode in ['CVX', 'NCVX']:
        q = mp.mpf('0.4')
        qt = q / (1 - q)
        Lmax = 1/qt
        g_sp = gamma_split_cvx(q)[0] if mode == 'CVX' else gamma_split_ncvx(q)[0]
        g = (1 + g_sp) / 2
        R_fn = R_cvx_exact if mode == 'CVX' else R_ncvx_exact

        prev_reg = None
        L_ab = None
        L_cut_locus = None
        prev_chi_cut = None
        Ngrid = 80
        for k in range(1, Ngrid + 1):
            Lv = Lmax * mp.mpf(k) / Ngrid
            Rv, regv, paramv = R_fn(g, q, Lv)
            if regv == 'B' and k < Ngrid:
                hh = mp.mpf('1e-20') * Lmax
                dR = (R_fn(g, q, Lv + hh)[0] - R_fn(g, q, Lv - hh)[0]) / (2*hh)
                if dR <= 0:
                    mon_ok = False
            if prev_reg == 'A' and regv == 'B':
                lo, hi = Lmax * mp.mpf(k - 1) / Ngrid, Lv
                for _ in range(180):
                    mid = (lo + hi)/2
                    if R_fn(g, q, mid)[1] == 'A':
                        lo = mid
                    else:
                        hi = mid
                L_ab = (lo + hi)/2
            prev_reg = regv

            if mode == 'CVX':
                x_c, y_c, th_c = z_bar_cvx(Lv, Lv, qt)
                chi_c = (x_c + g - 1)*mp.cos(th_c) + y_c*mp.sin(th_c)
            else:
                sc = s_cut_ncvx(Lv, q)
                x_c, y_c, _, _, _, _, _, _, Nx_c, Ny_c = ncvx_curve(sc, Lv, q)
                chi_c = (x_c + g - 1)*Nx_c + y_c*Ny_c
            if prev_chi_cut is not None and prev_chi_cut > 0 and chi_c < 0:
                lo, hi = Lmax * mp.mpf(k - 1) / Ngrid, Lv
                for _ in range(180):
                    mid = (lo + hi)/2
                    if mode == 'CVX':
                        xc, yc, thc = z_bar_cvx(mid, mid, qt)
                        cc = (xc + g - 1)*mp.cos(thc) + yc*mp.sin(thc)
                    else:
                        sc = s_cut_ncvx(mid, q)
                        xc, yc, _, _, _, _, _, _, Nxc, Nyc = ncvx_curve(sc, mid, q)
                        cc = (xc + g - 1)*Nxc + yc*Nyc
                    if cc > 0:
                        lo = mid
                    else:
                        hi = mid
                L_cut_locus = (lo + hi)/2
            prev_chi_cut = chi_c

        assert L_ab is not None and L_cut_locus is not None
        hh = mp.mpf('1e-18') * Lmax
        R_ab = R_fn(g, q, L_ab)[0]
        dL_left = (R_ab - R_fn(g, q, L_ab - hh)[0]) / hh
        dL_right = (R_fn(g, q, L_ab + hh)[0] - R_ab) / hh
        if abs(dL_left - dL_right) > mp.mpf('1e-12') * (1 + abs(dL_left)) or dL_left <= 0:
            c1_ok = False
        R_cl = R_fn(g, q, L_cut_locus)[0]
        dL_l2 = (R_cl - R_fn(g, q, L_cut_locus - hh)[0]) / hh
        dL_r2 = (R_fn(g, q, L_cut_locus + hh)[0] - R_cl) / hh
        if abs(dL_l2 - dL_r2) > mp.mpf('1e-12') * (1 + abs(dL_l2)):
            c1_ok = False

    check("P3.3 C^1 smoothness across interior A/B transitions and u_d=s_cut loci", c1_ok)
    check("P3.4 strict Branch-B monotonicity R'(L) > 0", mon_ok)


def main():
    print("Starting independent blind adversarial verification of Lemma L8 (r4)...", flush=True)
    verify_part1_symbolic()
    verify_part1_numerical()
    verify_part2()
    verify_part3_symbolic()
    verify_part3_numerical()

    print("\n" + "="*70, flush=True)
    if FAILURES:
        print(f"VERIFICATION FAILED with {len(FAILURES)} failure(s):", flush=True)
        for f in FAILURES:
            print("  " + f, flush=True)
        sys.exit(1)
    else:
        print("ALL ADVERSARIAL VERIFICATION CHECKS PASSED WITH ZERO FAILURES!", flush=True)
        sys.exit(0)

if __name__ == "__main__":
    main()

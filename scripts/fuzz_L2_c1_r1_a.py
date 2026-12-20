#!/usr/bin/env python3
"""
Fuzz and symbolic verification script for Blueprint Lemma L2:
"Closed-Form Obstacle Curve and Critical Geometry".

Checks:
1. Exact SymPy algebraic identities in L2(1):
   - R_bar'(s) = 2*qt*(L - s) / R_bar(s)
   - R_bar(s)*R_bar''(s) - (1 - R_bar'(s)^2) == -(2*qt + 1)
   - (dF/dtau)^2 == (1 - R_bar'(L - tau)^2) / R_bar(L - tau)^2
   - ||T(s)||^2 == 1, T'(s) == kappa(s)*N(s), N'(s) == -kappa(s)*T(s)
   - kappa(s) == (2*qt + 1) / (R_bar(s)*sqrt(1 - R_bar'(s)^2))
   - nu'(s) < 0 identity
   - Regime 2 algebraic identity for E_exact
2. Exhaustive + extremal numerical fuzzing across (q, gamma, L) in (0,1) x (1,2-q) x (0,1/qt]:
   - Including small q < 1/17 (checking multiple roots of T_x = 0 on (0, L) vs unique Theta = 0)
   - Including boundary L = 1/qt (checking removable singularity of F(L) and chi(0) = 0)
   - Checking unique s_cut in (0, L) with Theta(s_cut) = 0, alpha_bar(s_cut) in (0, pi/2),
     T_x < 0 and T_y > 0 on (0, s_cut), y_bar(s_cut) = 2*qt*(L - s_cut)
   - Checking chi(u) behavior on [0, s_cut], uniqueness of u_d in (0, s_cut],
     p(u_d) = R_d > 0, chi > 0 on (0, u_d), chi < 0 on (u_d, s_cut]
   - Checking Regime 1 vs Regime 2 well-posedness, h''(s) > 1 + qt, unique s* in (0, min(u_d, s_cut)),
     strict pre-cut ordering 0 < u_0 <= s* < s_cut < L, and T_x < 0, T_y > 0, N_x > 0 on (0, s*].
   - Checking continuity across the Regime 1 / Regime 2 boundary R_d = qt*(L - u_d).
"""

import math
import sys
import mpmath as mp
import numpy as np
import sympy as sp
from scipy.optimize import brentq


def run_sympy_checks():
    print("=== 1. SymPy Exact Symbolic Verification ===")
    q, L, s, tau = sp.symbols("q L s tau", positive=True, real=True)
    qt = q / (1 - q)
    # Use qt directly as a positive symbol too, to simplify cleanly
    qt_sym = sp.Symbol("qt", positive=True, real=True)
    A = 1 + qt_sym * L**2 / 2
    alpha_q = 2 * qt_sym / (2 * qt_sym + 1)
    # Check alpha_q == 2*q/(1+q)
    assert sp.simplify(alpha_q.subs(qt_sym, qt) - 2 * q / (1 + q)) == 0, "alpha_q mismatch"

    c_sq = qt_sym * (qt_sym + sp.Rational(1, 2)) / A
    c = sp.sqrt(c_sq)

    R_s = 2 * sp.sqrt(A - qt_sym * (L - s) ** 2 / 2)
    Rp_s = sp.diff(R_s, s)
    Rpp_s = sp.diff(Rp_s, s)

    # Identity 1: R_bar'(s) = 2*qt*(L - s)/R_bar(s)
    id1 = sp.simplify(Rp_s - 2 * qt_sym * (L - s) / R_s)
    assert id1 == 0, f"Identity 1 failed: {id1}"
    print("  [PASS] R_bar'(s) == 2*qt*(L - s) / R_bar(s)")

    # Identity 2: R_bar*R_bar'' - (1 - R_bar'^2) == -(2*qt + 1)
    id2 = sp.simplify(R_s * Rpp_s - (1 - Rp_s**2) + (2 * qt_sym + 1))
    assert id2 == 0, f"Identity 2 failed: {id2}"
    print("  [PASS] R_bar(s)*R_bar''(s) - (1 - R_bar'(s)^2) == -(2*qt + 1)")

    # Identity 3: (dF/dtau)^2 == (1 - R_bar'(L - tau)^2) / R_bar(L - tau)^2
    # Work with theta = arcsin(c*tau) in (0, pi/2)
    theta = sp.Symbol("theta", positive=True, real=True)
    G_theta = theta / sp.sqrt(alpha_q) - sp.atan(sp.sqrt(alpha_q) * sp.tan(theta))
    dG_dtheta = sp.simplify(sp.diff(G_theta, theta))
    # Express in terms of sin(theta) = c*tau, cos(theta) = sqrt(1 - c^2*tau^2)
    # Substitute tan(theta) = c*tau / sqrt(1 - c^2*tau^2), sec^2 = 1/(1 - c^2*tau^2)
    F_tau = sp.asin(c * tau) / sp.sqrt(alpha_q) - sp.atan(
        sp.sqrt(alpha_q) * c * tau / sp.sqrt(1 - c_sq * tau**2)
    )
    dF_dtau = sp.diff(F_tau, tau)
    R_tau = R_s.subs(s, L - tau)
    Rp_tau = Rp_s.subs(s, L - tau)
    rhs_sq = (1 - Rp_tau**2) / R_tau**2
    id3 = sp.simplify(dF_dtau**2 - rhs_sq)
    assert id3 == 0, f"Identity 3 failed: {id3}"
    print("  [PASS] (dF/dtau)^2 == (1 - R_bar'(L - tau)^2) / R_bar(L - tau)^2")

    # Also check 1 - R_bar'(L - tau)^2 == 4*A*(1 - c^2*tau^2) / R_bar(L - tau)^2
    id3b = sp.simplify((1 - Rp_tau**2) - 4 * A * (1 - c_sq * tau**2) / R_tau**2)
    assert id3b == 0, f"Identity 3b failed: {id3b}"
    # Check 1 - c^2*L^2 == (1 - (qt*L)^2) / A
    id3c = sp.simplify((1 - c_sq * L**2) - (1 - (qt_sym * L) ** 2) / A)
    assert id3c == 0, f"Identity 3c failed: {id3c}"
    print("  [PASS] 1 - R_bar'(s)^2 == 4*A*(1 - c^2*(L-s)^2)/R_bar(s)^2 and 1 - c^2*L^2 == (1 - (qt*L)^2)/A")

    # Check dF/dtau > 0 explicitly
    # dF/dtau = 2*sqrt(A)*sqrt(1 - c^2*tau^2) / R_tau^2
    id3d = sp.simplify(dF_dtau - 2 * sp.sqrt(A) * sp.sqrt(1 - c_sq * tau**2) / R_tau**2)
    assert id3d == 0, f"Identity 3d failed: {id3d}"
    print("  [PASS] dF/dtau == +2*sqrt(A)*sqrt(1 - c^2*tau^2) / R_bar(L - tau)^2 > 0")

    # Check 1 - R_bar'(s)^2 == 4*(1 - (qt*L)^2 + qt*(qt + 1/2)*s*(2*L - s)) / R_bar(s)^2
    id3e = sp.simplify(
        (1 - Rp_s**2) - 4 * (1 - (qt_sym * L) ** 2 + qt_sym * (qt_sym + sp.Rational(1, 2)) * s * (2 * L - s)) / R_s**2
    )
    assert id3e == 0, f"Identity 3e failed: {id3e}"
    print("  [PASS] Cancellation-free 1 - R_bar'(s)^2 formula verified")

    # Identity 4: Unit speed, Frenet T'(s) = kappa(s)*N(s), N'(s) = -kappa(s)*T(s)
    # Treat alpha_bar as a generic function of s satisfying alpha_bar'(s) = sqrt(1 - Rp^2)/R
    al = sp.Function("al")(s)
    z_x = 2 - R_s * sp.cos(al)
    z_y = R_s * sp.sin(al)
    al_p_expr = sp.sqrt(1 - Rp_s**2) / R_s
    T_x = sp.diff(z_x, s).subs(sp.diff(al, s), al_p_expr)
    T_y = sp.diff(z_y, s).subs(sp.diff(al, s), al_p_expr)
    speed_sq = sp.simplify(T_x**2 + T_y**2)
    assert speed_sq == 1, f"Unit speed failed: {speed_sq}"

    N_x = T_y
    N_y = -T_x
    kappa = (2 * qt_sym + 1) / (R_s * sp.sqrt(1 - Rp_s**2))
    Tp_x = sp.diff(T_x, s).subs(sp.diff(al, s), al_p_expr)
    Tp_y = sp.diff(T_y, s).subs(sp.diff(al, s), al_p_expr)
    assert sp.simplify(Tp_x - kappa * N_x) == 0, "T'_x != kappa*N_x"
    assert sp.simplify(Tp_y - kappa * N_y) == 0, "T'_y != kappa*N_y"
    Np_x = sp.diff(N_x, s).subs(sp.diff(al, s), al_p_expr)
    Np_y = sp.diff(N_y, s).subs(sp.diff(al, s), al_p_expr)
    assert sp.simplify(Np_x + kappa * T_x) == 0, "N'_x != -kappa*T_x"
    assert sp.simplify(Np_y + kappa * T_y) == 0, "N'_y != -kappa*T_y"
    print("  [PASS] ||T||^2 == 1, T' == kappa*N, N' == -kappa*T with kappa == (2*qt+1)/(R_bar*sqrt(1-R_bar'^2))")

    # Identity 5: nu'(s) formula
    nu = Rp_s / (R_s * sp.sqrt(1 - Rp_s**2))
    nup = sp.simplify(sp.diff(nu, s))
    expected_nup = (R_s * Rpp_s - Rp_s**2 * (1 - Rp_s**2)) / (R_s**2 * (1 - Rp_s**2) ** sp.Rational(3, 2))
    assert sp.simplify(nup - expected_nup) == 0, f"nu' mismatch: {nup}"
    print("  [PASS] nu'(s) == (R_bar*R_bar'' - R_bar'^2*(1 - R_bar'^2)) / (R_bar^2*(1 - R_bar'^2)^(3/2)) < 0")

    # Identity 6: Regime 2 E_exact identity & boundary match
    R_d, u_d = sp.symbols("R_d u_d", positive=True, real=True)
    s_star = (qt_sym * L + u_d - R_d) / (1 + qt_sym)
    lhs_E = (qt_sym / (1 + qt_sym)) / 2 * (R_d + L - u_d) ** 2
    rhs_E = qt_sym / 2 * (L - s_star) ** 2 + sp.Rational(1, 2) * (R_d + s_star - u_d) ** 2
    assert sp.simplify(lhs_E - rhs_E) == 0, "Regime 2 E_exact mismatch"
    # At boundary R_d == qt*(L - u_d): s_star == u_d and E_exact == (qt/2)*(L - u_d)^2 + (1/2)*R_d^2
    assert sp.simplify(s_star.subs(R_d, qt_sym * (L - u_d)) - u_d) == 0
    assert sp.simplify(lhs_E.subs(R_d, qt_sym * (L - u_d)) - (qt_sym / 2 * (L - u_d) ** 2 + sp.Rational(1, 2) * (qt_sym * (L - u_d)) ** 2)) == 0
    print("  [PASS] Regime 2 E_exact algebraic identity and boundary continuity verified")

    # Identity 7: Polar-to-tangent angle Theta = alpha - arcsin(R'), T=(sin Theta, cos Theta), N=(cos Theta, -sin Theta)
    # Use symbol u in (0, 1) for R'(s) so SymPy simplifies cos(asin(u)) -> sqrt(1 - u^2) cleanly
    u_sym = sp.Symbol("u", positive=True, real=True)
    psi_u = sp.asin(u_sym)
    Th_u = al - psi_u
    Tx_u = -u_sym * sp.cos(al) + sp.sqrt(1 - u_sym**2) * sp.sin(al)
    Ty_u = u_sym * sp.sin(al) + sp.sqrt(1 - u_sym**2) * sp.cos(al)
    assert sp.simplify(sp.expand_trig(sp.sin(Th_u)) - Tx_u) == 0, "T_x != sin(Theta)"
    assert sp.simplify(sp.expand_trig(sp.cos(Th_u)) - Ty_u) == 0, "T_y != cos(Theta)"
    # Check Theta'(s) = alpha'(s) - R''(s)/sqrt(1 - R'^2) == kappa(s)
    dTh_expr = al_p_expr - Rpp_s / sp.sqrt(1 - Rp_s**2)
    assert sp.simplify(dTh_expr - kappa) == 0, "Theta' != kappa"
    print("  [PASS] T=(sin Theta, cos Theta), N=(cos Theta, -sin Theta), Theta'=kappa verified", flush=True)

    # Identity 8: p'(u) = 1 + kappa*chi, chi'(u) = -kappa*p, h''(u) = 1 + qt + kappa*chi
    # Verify symbolically using Frenet frame (T = (sin Th, cos Th), N = (cos Th, -sin Th), Th' = kappa_f)
    Th_f = sp.Function("Th")(s)
    zx_f = sp.Function("zx")(s)
    zy_f = sp.Function("zy")(s)
    gamma_sym, kap_sym = sp.symbols("gamma kap", positive=True, real=True)
    Tx_f, Ty_f = sp.sin(Th_f), sp.cos(Th_f)
    Nx_f, Ny_f = sp.cos(Th_f), -sp.sin(Th_f)
    frenet_subs = {
        sp.diff(zx_f, s): Tx_f,
        sp.diff(zy_f, s): Ty_f,
        sp.diff(Th_f, s): kap_sym,
    }
    dx_f = zx_f - (1 - gamma_sym)
    dy_f = zy_f
    p_f = dx_f * Tx_f + dy_f * Ty_f
    chi_f = dx_f * Nx_f + dy_f * Ny_f
    dp_f = sp.diff(p_f, s).subs(frenet_subs)
    dchi_f = sp.diff(chi_f, s).subs(frenet_subs)
    assert sp.simplify(dp_f - (1 + kap_sym * chi_f)) == 0, "p' != 1 + kappa*chi"
    assert sp.simplify(dchi_f + kap_sym * p_f) == 0, "chi' != -kappa*p"
    h_f = qt_sym / 2 * (L - s) ** 2 + sp.Rational(1, 2) * (dx_f**2 + dy_f**2)
    hp_f = sp.diff(h_f, s).subs(frenet_subs)
    hpp_f = sp.diff(hp_f, s).subs(frenet_subs)
    assert sp.simplify(hp_f - (-qt_sym * (L - s) + p_f)) == 0, "h' mismatch"
    assert sp.simplify(hpp_f - (1 + qt_sym + kap_sym * chi_f)) == 0, "h'' mismatch"
    print("  [PASS] ODEs p'=1+kappa*chi, chi'=-kappa*p, h'=-qt(L-s)+p, h''=1+qt+kappa*chi verified", flush=True)


class CurveL2:
    def __init__(self, q, gamma, L, lf=None):
        self.q = float(q)
        self.qt = self.q / (1.0 - self.q)
        self.gamma = float(gamma)
        self.L = float(L)
        self.qtL = float(lf) if lf is not None else self.qt * self.L
        self.one_minus_qtL_sq = max(0.0, (1.0 - self.qtL) * (1.0 + self.qtL))
        self.A = 1.0 + 0.5 * self.qt * self.L**2
        self.alpha_q = 2.0 * self.q / (1.0 + self.q)
        self.sqrt_aq = math.sqrt(self.alpha_q)
        self.c = math.sqrt(self.qt * (self.qt + 0.5) / self.A)
        self.FL = self.F(self.L)

    def F(self, tau):
        # Continuous cancellation-free evaluation valid up to c*tau = 1
        if tau <= 0.0:
            return 0.0
        s = self.L - tau
        om_c2t2 = max(
            0.0,
            (self.one_minus_qtL_sq + self.qt * (self.qt + 0.5) * s * (2.0 * self.L - s)) / self.A,
        )
        x = self.c * tau
        sqrt_om = math.sqrt(om_c2t2)
        th = math.atan2(x, sqrt_om)
        return th / self.sqrt_aq - math.atan2(self.sqrt_aq * x, sqrt_om)

    def R(self, s):
        # Cancellation-free: A - 0.5*qt*(L-s)^2 = 1 + 0.5*qt*s*(2*L - s)
        return 2.0 * math.sqrt(1.0 + 0.5 * self.qt * s * (2.0 * self.L - s))

    def Rp(self, s):
        tau = self.L - s
        return 2.0 * self.qt * tau / self.R(s)

    def one_minus_Rp_sq(self, s):
        # Cancellation-free: 4*(1 - (qt*L)^2 + qt*(qt + 0.5)*s*(2*L - s)) / R(s)^2
        num = 4.0 * (
            self.one_minus_qtL_sq + self.qt * (self.qt + 0.5) * s * (2.0 * self.L - s)
        )
        R = self.R(s)
        return num / (R * R)

    def alpha(self, s):
        return self.FL - self.F(self.L - s)

    def psi(self, s):
        # Use atan2(Rp, sqrt(1 - Rp^2)) to avoid precision loss near Rp = 1
        rp = max(0.0, self.Rp(s))
        om = max(0.0, self.one_minus_Rp_sq(s))
        return math.atan2(rp, math.sqrt(om))

    def Theta(self, s):
        return self.alpha(s) - self.psi(s)

    def z(self, s):
        R = self.R(s)
        a = self.alpha(s)
        return (2.0 - R * math.cos(a), R * math.sin(a))

    def T(self, s):
        th = self.Theta(s)
        return (math.sin(th), math.cos(th))

    def N(self, s):
        th = self.Theta(s)
        return (math.cos(th), -math.sin(th))

    def p(self, s):
        zx, zy = self.z(s)
        tx, ty = self.T(s)
        return (zx - (1.0 - self.gamma)) * tx + zy * ty

    def chi(self, s):
        zx, zy = self.z(s)
        nx, ny = self.N(s)
        return (zx - (1.0 - self.gamma)) * nx + zy * ny

    def h(self, s):
        zx, zy = self.z(s)
        dx = zx - (1.0 - self.gamma)
        return 0.5 * self.qt * (self.L - s) ** 2 + 0.5 * (dx * dx + zy * zy)

    def hp(self, s):
        return -self.qt * (self.L - s) + self.p(s)

    def kappa(self, s):
        R = self.R(s)
        return (2.0 * self.qt + 1.0) / (R * math.sqrt(self.one_minus_Rp_sq(s)))

    def nu(self, s):
        R = self.R(s)
        rp = self.Rp(s)
        return rp / (R * math.sqrt(self.one_minus_Rp_sq(s)))


def check_edge_case_multiple_Tx_roots():
    print("\n=== 2. Diagnostic Check: Multiple T_x = 0 Roots for q < 1/17 ===")
    for q in [0.005, 0.01, 0.02, 0.05, 1.0 / 17.0, 0.06, 0.1, 0.5]:
        qt = q / (1.0 - q)
        for frac in [0.99, 1.0]:
            L = frac / qt
            gamma = 1.0 + 0.5 * (1.0 - q)
            c = CurveL2(q, gamma, L)
            ThL = c.Theta(L)
            # Count roots of sin(Theta(s)) = 0 on (0, L), i.e., integer k >= 0 with k*pi < Theta(L)
            n_Tx_roots = int(math.floor(ThL / math.pi)) + 1 if ThL > 0 else 0
            # Exact count: Theta(0) in [-pi/2, 0), Theta(L) = F(L) > 0, Theta strictly increasing
            # Roots of sin(Theta(s)) = 0 in (0, L) correspond to Theta(s) = k*pi for 0 <= k < Theta(L)/pi
            # Note: if Theta(L) == k*pi exactly, s=L is not in (0, L)
            n_strict = sum(1 for k in range(0, 100) if k * math.pi < ThL - 1e-12)
            # Also count roots of sin(alpha) == Rp on (0, L)
            s_grid = np.linspace(1e-9 * L, (1.0 - 1e-9) * L, 4000)
            vals = [math.sin(c.alpha(s)) - c.Rp(s) for s in s_grid]
            sign_changes = sum(1 for i in range(len(vals) - 1) if vals[i] * vals[i + 1] <= 0)
            if frac == 1.0 or n_strict > 1:
                print(
                    f"  q={q:.5f}, L/Lmax={frac:.2f}: F(L)=Theta(L)={ThL:.4f} rad ({ThL/math.pi:.3f}*pi), "
                    f"#roots(T_x=0 in (0,L))={n_strict}, #roots(sin(alpha)=R' in (0,L))~={sign_changes}"
                )


def fuzz_point(q, gamma, L, stats, lf=None):
    c = CurveL2(q, gamma, L, lf=lf)
    # 1. Check monotonicity of R', nu, Theta on a grid
    grid = np.linspace(1e-7 * L, L, 200)
    rps = [c.Rp(s) for s in grid]
    nus = [c.nu(s) for s in grid]
    ths = [c.Theta(s) for s in grid]
    for i in range(len(grid) - 1):
        assert rps[i] > rps[i + 1] - 1e-13, f"R' not decreasing at {(q, gamma, L)}"
        assert nus[i] > nus[i + 1] - 1e-12, f"nu not decreasing at {(q, gamma, L)}"
        assert ths[i] < ths[i + 1] + 1e-13, f"Theta not increasing at {(q, gamma, L)}"

    # 2. Unique root s_cut of Theta(s) = 0 in (0, L)
    assert c.Theta(0.0) < 0.0 < c.Theta(L), f"Theta endpoints failed at {(q, gamma, L)}"
    xtol_L = max(1e-300, 1e-15 * L)
    s_cut = brentq(c.Theta, 0.0, L, xtol=xtol_L, rtol=4.0 * np.finfo(float).eps)
    assert 0.0 < s_cut < L
    alpha_cut = c.alpha(s_cut)
    assert 0.0 < alpha_cut < 0.5 * math.pi, f"alpha(s_cut)={alpha_cut}"
    Tx_cut, Ty_cut = c.T(s_cut)
    assert abs(Tx_cut) < 1e-10 and abs(Ty_cut - 1.0) < 1e-10, (
        f"T(s_cut)={(Tx_cut, Ty_cut)} at q={q}, gamma={gamma}, L={L}, s_cut={s_cut}"
    )
    zx_cut, zy_cut = c.z(s_cut)
    expected_y = 2.0 * c.qt * (L - s_cut)
    assert abs(zy_cut - expected_y) < 1e-10 * max(1.0, expected_y), f"y_bar(s_cut) mismatch"
    assert abs(math.sin(alpha_cut) - c.Rp(s_cut)) < 1e-11

    # Check T_x < 0 and T_y > 0 on (0, s_cut)
    pre_grid = np.linspace(1e-7 * s_cut, (1.0 - 1e-7) * s_cut, 100)
    for s in pre_grid:
        tx, ty = c.T(s)
        assert tx < 0.0 and ty > 0.0, f"T sign failed on (0, s_cut) at s={s}"

    # 3. Check chi on [0, s_cut]
    chi0 = c.chi(0.0)
    if lf is not None and abs(lf - 1.0) < 1e-14:
        assert abs(chi0) < 1e-14, f"chi(0) expected 0 at L=1/qt, got {chi0}"
        stats["L_eq_1_over_qt_count"] += 1
    else:
        assert chi0 > 0.0, f"chi(0) <= 0 for L < 1/qt: {chi0}"

    chi_cut = c.chi(s_cut)
    # Check chi(eps) > 0 for tiny eps > 0
    eps = 1e-9 * s_cut
    assert c.chi(eps) > 0.0, f"chi(eps) <= 0 at {(q, gamma, L)}: {c.chi(eps)}"

    # Check number of sign changes of chi on (0, s_cut]
    chi_vals = [c.chi(s) for s in np.linspace(eps, s_cut, 300)]
    sign_flips = sum(
        1 for i in range(len(chi_vals) - 1) if chi_vals[i] * chi_vals[i + 1] < 0.0
    )
    assert sign_flips <= 1, f"Multiple roots of chi on (0, s_cut]: {sign_flips} at {(q, gamma, L)}"

    if chi_cut <= 0.0:
        u_d = brentq(c.chi, eps, s_cut, xtol=xtol_L, rtol=4.0 * np.finfo(float).eps)
        # Check chi > 0 on (0, u_d), chi < 0 on (u_d, s_cut]
        for s in np.linspace(eps, (1.0 - 1e-7) * u_d, 40):
            assert c.chi(s) > -1e-13, f"chi <= 0 before u_d at {(q, gamma, L)}"
        if u_d < s_cut * (1.0 - 1e-7):
            for s in np.linspace(u_d + 1e-7 * (s_cut - u_d), s_cut, 40):
                assert c.chi(s) < 1e-13, f"chi >= 0 after u_d at {(q, gamma, L)}"
        zx_d, zy_d = c.z(u_d)
        R_d = math.hypot(zx_d - (1.0 - gamma), zy_d)
        p_d = c.p(u_d)
        assert R_d > 0.0 and abs(p_d - R_d) < 1e-10 * max(1.0, R_d), f"p(u_d) != R_d: {p_d} vs {R_d}"
    else:
        u_d = None
        R_d = None
        for s in np.linspace(eps, s_cut, 80):
            assert c.chi(s) > 0.0, f"chi <= 0 when chi(s_cut) > 0 at {(q, gamma, L)}"

    # Check Regime 2 vs Regime 1
    in_regime2 = (u_d is not None) and (u_d < s_cut) and (R_d <= c.qt * (L - u_d))
    if in_regime2:
        stats["regime2"] += 1
        u0 = u_d
        s_star = (c.qt * L + u_d - R_d) / (1.0 + c.qt)
        assert u_d - 1e-13 <= s_star < s_cut < L, f"Regime 2 ordering failed: u_d={u_d}, s*={s_star}, s_cut={s_cut}"
        E1 = 0.5 * q * (R_d + L - u_d) ** 2
        E2 = 0.5 * c.qt * (L - s_star) ** 2 + 0.5 * (R_d + s_star - u_d) ** 2
        assert abs(E1 - E2) < 1e-11 * max(1.0, E1)
        # Check contradiction inequality from statement:
        # 2*qt*(L - s_cut) = y_bar(s_cut) < y_bar(u_d) + (s_cut - u_d) <= R_d + (s_cut - u_d)
        _, zy_d = c.z(u_d)
        assert zy_cut < zy_d + (s_cut - u_d) + 1e-13
        assert zy_d <= R_d + 1e-13
    else:
        stats["regime1"] += 1
        u_max = s_cut if u_d is None else min(u_d, s_cut)
        hp0 = c.hp(0.0)
        hp_max = c.hp(u_max)
        assert abs(hp0 - (-gamma * c.qt * L)) < 1e-12 * max(1.0, abs(hp0))
        assert hp0 < 0.0, f"h'(0) >= 0: {hp0}"
        assert hp_max > 0.0, f"h'(u_max) <= 0: {hp_max} at {(q, gamma, L)}"
        if u_d is None:
            assert abs(hp_max - c.qt * (L - s_cut)) < 1e-10 * max(1.0, hp_max)
        # Check h''(s) = 1 + qt + kappa(s)*chi(s) > 1 + qt on (0, u_max)
        for s in np.linspace(1e-6 * u_max, (1.0 - 1e-6) * u_max, 40):
            hpp = 1.0 + c.qt + c.kappa(s) * c.chi(s)
            assert hpp > 1.0 + c.qt, f"h'' <= 1+qt at s={s}"
        s_star = brentq(c.hp, 0.0, u_max, xtol=xtol_L, rtol=4.0 * np.finfo(float).eps)
        u0 = s_star
        assert 0.0 < u0 <= s_star < u_max <= s_cut < L

    # Common post-checks: 0 < u0 <= s* < s_cut < L, alpha(s*) in (0, pi/2), T_x < 0, T_y > 0, N_x > 0 on (0, s*]
    assert 0.0 < u0 <= s_star + 1e-14 and s_star < s_cut < L
    assert 0.0 < c.alpha(s_star) < 0.5 * math.pi
    for s in np.linspace(1e-7 * s_star, s_star, 30):
        tx, ty = c.T(s)
        nx, _ = c.N(s)
        assert tx < 0.0 and ty > 0.0 and nx > 0.0

    # Track minimum margin s_cut - s_star
    margin = (s_cut - s_star) / s_cut
    if margin < stats["min_rel_margin_s_cut_minus_s_star"]:
        stats["min_rel_margin_s_cut_minus_s_star"] = margin
        stats["min_margin_params"] = (q, gamma, L, "R2" if in_regime2 else "R1")


def run_fuzz_suite():
    print("\n=== 3. Exhaustive & Extremal Numerical Fuzz Suite ===")
    rng = np.random.default_rng(42)
    stats = {
        "total": 0,
        "regime1": 0,
        "regime2": 0,
        "L_eq_1_over_qt_count": 0,
        "min_rel_margin_s_cut_minus_s_star": 1.0,
        "min_margin_params": None,
    }

    # Structured extremal grid
    qs = [1e-4, 1e-3, 0.01, 0.05, 1.0 / 17.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 0.999]
    g_fracs = [1e-4, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0 - 1e-4]
    L_fracs = [1e-4, 0.05, 0.25, 0.5, 0.8, 0.99, 1.0]

    for q in qs:
        qt = q / (1.0 - q)
        for gf in g_fracs:
            gamma = 1.0 + gf * (1.0 - q)
            for lf in L_fracs:
                L = lf / qt
                fuzz_point(q, gamma, L, stats, lf=lf)
                stats["total"] += 1

    # Random log-uniform / uniform stress samples
    for _ in range(1500):
        u = rng.uniform()
        if u < 0.25:
            q = 10.0 ** rng.uniform(-4, -1)
        elif u < 0.5:
            q = 1.0 - 10.0 ** rng.uniform(-4, -1)
        else:
            q = rng.uniform(0.01, 0.99)
        qt = q / (1.0 - q)
        gamma = 1.0 + rng.uniform(1e-5, 1.0 - 1e-5) * (1.0 - q)
        lf = 1.0 if rng.uniform() < 0.15 else rng.uniform(1e-4, 1.0)
        L = lf / qt
        fuzz_point(q, gamma, L, stats, lf=lf)
        stats["total"] += 1

    print(f"  [PASS] All {stats['total']} cases passed!", flush=True)
    print(f"         Regime 1: {stats['regime1']}, Regime 2: {stats['regime2']}, L=1/qt boundary: {stats['L_eq_1_over_qt_count']}", flush=True)
    print(f"         Min relative margin (s_cut - s*)/s_cut = {stats['min_rel_margin_s_cut_minus_s_star']:.6e} at {stats['min_margin_params']}", flush=True)


def run_mpmath_precision_checks():
    print("\n=== 4. 50-Digit mpmath Extremal & Integral-Formula Verification ===", flush=True)
    mp.mp.dps = 50
    cases = [
        ("tiny_q_Lmax", mp.mpf("0.001"), mp.mpf("1.5"), mp.mpf("1.0")),
        ("q_1_17_Lmax", mp.mpf(1) / 17, mp.mpf("1.4"), mp.mpf("1.0")),
        ("q_0.05_L0.99", mp.mpf("0.05"), mp.mpf("1.5"), mp.mpf("0.99")),
        ("mid_R2", mp.mpf("0.3"), mp.mpf("1.1"), mp.mpf("1.0")),
        ("mid_R1", mp.mpf("0.5"), mp.mpf("1.4"), mp.mpf("0.8")),
        ("near_1_q", mp.mpf("0.999"), mp.mpf("1.0005"), mp.mpf("1.0")),
    ]
    for name, q, gamma, lf in cases:
        qt = q / (1 - q)
        L = lf / qt
        A = 1 + qt * L**2 / 2
        aq = 2 * q / (1 + q)
        saq = mp.sqrt(aq)
        c_val = mp.sqrt(qt * (qt + mp.mpf("0.5")) / A)
        om_qtL2 = max(mp.mpf(0), 1 - lf**2)

        def F_mp(tau):
            if tau <= 0:
                return mp.mpf(0)
            s = L - tau
            om = (om_qtL2 + qt * (qt + mp.mpf("0.5")) * s * (2 * L - s)) / A
            x = c_val * tau
            som = mp.sqrt(max(mp.mpf(0), om))
            th = mp.atan2(x, som)
            return th / saq - mp.atan2(saq * x, som)

        FL = F_mp(L)

        def R_mp(s):
            return 2 * mp.sqrt(1 + qt * s * (2 * L - s) / 2)

        def Rp_mp(s):
            return 2 * qt * (L - s) / R_mp(s)

        def alpha_mp(s):
            return FL - F_mp(L - s)

        def Theta_mp(s):
            om = 4 * (om_qtL2 + qt * (qt + mp.mpf("0.5")) * s * (2 * L - s)) / R_mp(s) ** 2
            psi = mp.atan2(Rp_mp(s), mp.sqrt(max(mp.mpf(0), om)))
            return alpha_mp(s) - psi

        def z_mp(s):
            R = R_mp(s)
            a = alpha_mp(s)
            return (2 - R * mp.cos(a), R * mp.sin(a))

        def chi_mp(s):
            zx, zy = z_mp(s)
            th = Theta_mp(s)
            return (zx - (1 - gamma)) * mp.cos(th) - zy * mp.sin(th)

        def p_mp(s):
            zx, zy = z_mp(s)
            th = Theta_mp(s)
            return (zx - (1 - gamma)) * mp.sin(th) + zy * mp.cos(th)

        s_cut = mp.findroot(Theta_mp, (mp.mpf(0), L), solver="anderson")
        assert 0 < s_cut < L
        zx_c, zy_c = z_mp(s_cut)
        assert abs(zy_c - 2 * qt * (L - s_cut)) < mp.mpf("1e-40")
        assert abs(chi_mp(0) - (gamma - 1) * mp.sqrt(om_qtL2)) < mp.mpf("1e-45")

        # Check integral formula for chi(u) when u_d exists and u_d < s_cut
        if chi_mp(s_cut) < 0:
            u_d = mp.findroot(chi_mp, (mp.mpf("1e-12") * s_cut, s_cut), solver="anderson")
            R_d = p_mp(u_d)
            assert R_d > 0
            u_test = (u_d + s_cut) / 2
            th_u = Theta_mp(u_test)
            chi_direct = chi_mp(u_test)
            chi_integral = R_d * mp.sin(Theta_mp(u_d) - th_u) + mp.quad(
                lambda t: mp.sin(Theta_mp(t) - th_u), [u_d, u_test]
            )
            assert abs(chi_direct - chi_integral) < mp.mpf("1e-35"), f"Integral formula mismatch in {name}"
            status_str = f"u_d={float(u_d):.5g}, R_d={float(R_d):.5g}, integral_err={float(abs(chi_direct - chi_integral)):.2e}"
        else:
            status_str = f"no u_d (chi(s_cut)={float(chi_mp(s_cut)):.5g})"
        print(f"  [PASS] {name}: s_cut={float(s_cut):.6g}, F(L)={float(FL):.5f} rad, {status_str}", flush=True)


if __name__ == "__main__":
    run_sympy_checks()
    check_edge_case_multiple_Tx_roots()
    run_fuzz_suite()
    run_mpmath_precision_checks()
    print("\nALL CHECKS COMPLETED SUCCESSFULLY.", flush=True)

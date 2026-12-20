#!/usr/bin/env python3
"""
Blind Adversarial Attack Script for Lemma L2 (Cycle 1, Attempt 1).
Hunts for:
  1. Exact algebraic / symbolic discrepancies via SymPy.
  2. Counterexamples to literal claims in L2(1), L2(2), L2(3), including
     wrap-around roots of T_x = 0 and sin(alpha_bar) = R_bar' on (0, L),
     non-equivalence of T_x = 0 and sin(alpha_bar) = R_bar' on (0, L),
     L = 1/qt boundary singularities / chi(0) = 0,
     and Proof B's parenthetical remark on sin(alpha_bar) = R_bar' for F(L) <= pi.
  3. High-precision (mpmath 50-digit) + dense adversarial corner testing across
     extreme q, gamma, L, regime transitions, and near-boundary regions.
"""

import json
import math
import sys
import traceback
import sympy as sp
import mpmath as mp

mp.mp.dps = 50


def run_sympy_checks():
    print("=== 1. INDEPENDENT SYMPY VERIFICATION ===")
    q, qt, L, s, tau, R, Rp, Rpp = sp.symbols("q qt L s tau R Rp Rpp", positive=True)
    # Use unconstrained real s_var in (0, L)
    tau_v = sp.Symbol("tau_v", positive=True)
    s_v = sp.Symbol("s_v", positive=True)
    A = 1 + qt * L**2 / 2
    alpha_q = 2 * qt / (2 * qt + 1)
    # Check alpha_q vs 2*q/(1+q) with qt = q/(1-q)
    q_s = sp.Symbol("q_s", positive=True)
    diff_aq = sp.simplify(2 * q_s / (1 + q_s) - alpha_q.subs(qt, q_s / (1 - q_s)))
    assert diff_aq == 0, f"alpha_q mismatch: {diff_aq}"

    c2 = qt * (qt + sp.Rational(1, 2)) / A
    c = sp.sqrt(c2)

    R_expr = 2 * sp.sqrt(A - qt * (L - s_v) ** 2 / 2)
    Rp_expr = sp.diff(R_expr, s_v)
    Rp_target = 2 * qt * (L - s_v) / R_expr
    assert sp.simplify(Rp_expr - Rp_target) == 0, "R_bar' mismatch"

    Rpp_expr = sp.diff(Rp_expr, s_v)
    curv_id = sp.simplify(R_expr * Rpp_expr - (1 - Rp_expr**2) + (2 * qt + 1))
    assert curv_id == 0, f"R*R''-(1-R'^2) != -(2qt+1): {curv_id}"

    # Check 1 - R'^2 = 4*A*(1 - c^2*(L-s)^2) / R^2
    one_m_Rp2 = sp.simplify((1 - Rp_expr**2) - 4 * A * (1 - c2 * (L - s_v) ** 2) / R_expr**2)
    assert one_m_Rp2 == 0, f"1-Rp^2 factorization mismatch: {one_m_Rp2}"

    # Check F'(tau) directly from definition
    theta = sp.asin(c * tau_v)
    F_expr = theta / sp.sqrt(alpha_q) - sp.atan(sp.sqrt(alpha_q) * sp.tan(theta))
    # Replace sin(asin(u)) and cos(asin(u)) cleanly using u = c*tau_v in (0, 1)
    u = sp.Symbol("u", positive=True)
    # G(theta) = theta/sqrt(aq) - atan(sqrt(aq)*tan(theta))
    th = sp.Symbol("th", positive=True)
    G = th / sp.sqrt(alpha_q) - sp.atan(sp.sqrt(alpha_q) * sp.tan(th))
    Gp = sp.simplify(sp.trigsimp(sp.diff(G, th)))
    Gp_claim = (1 - alpha_q) * sp.cos(th) ** 2 / (sp.sqrt(alpha_q) * (1 - (1 - alpha_q) * sp.sin(th) ** 2))
    assert sp.simplify(sp.trigsimp(Gp - Gp_claim)) == 0, f"G' mismatch: {Gp} vs {Gp_claim}"

    # Substitute sin(th) = c*tau_v, cos(th) = sqrt(1 - c^2*tau_v^2), dth/dtau = c / sqrt(1 - c^2*tau_v^2)
    Fp_expr = (1 - alpha_q) * (1 - c2 * tau_v**2) / (sp.sqrt(alpha_q) * (1 - (1 - alpha_q) * c2 * tau_v**2)) * c / sp.sqrt(1 - c2 * tau_v**2)
    R_tau = R_expr.subs(s_v, L - tau_v)
    Rp_tau = Rp_target.subs(s_v, L - tau_v)
    target_Fp2 = (1 - Rp_tau**2) / R_tau**2
    assert sp.simplify(Fp_expr**2 - target_Fp2) == 0, "F'^2 identity mismatch"

    # Also verify Proof A's arcsin formula for atan2(sqrt(aq)*u, sqrt(1-u^2)):
    # Derivative w.r.t. u of asin(sqrt(aq)*u / sqrt(1 - (1-aq)*u^2)) vs atan(sqrt(aq)*u/sqrt(1-u^2))
    # Assume 0 < u < 1 by setting u = sin(th)
    u_sin = sp.sin(th)
    arg_asin = sp.sqrt(alpha_q) * u_sin / sp.sqrt(1 - (1 - alpha_q) * u_sin**2)
    # Check sin(atan(sqrt(aq)*tan(th))) = sqrt(aq)*sin(th) / sqrt(cos^2(th) + aq*sin^2(th))
    lhs_sq = sp.simplify(sp.trigsimp((sp.sqrt(alpha_q) * sp.tan(th)) ** 2 / (1 + alpha_q * sp.tan(th) ** 2) - arg_asin**2))
    assert lhs_sq == 0, f"Proof A arcsin rewrite mismatch: {lhs_sq}"

    # Frenet frame and curvature symbolically
    ab = sp.Function("ab")(s_v)
    R_f = sp.Function("R_f")(s_v)
    ab_p = sp.sqrt(1 - sp.diff(R_f, s_v) ** 2) / R_f
    Tx = -sp.diff(R_f, s_v) * sp.cos(ab) + sp.sqrt(1 - sp.diff(R_f, s_v) ** 2) * sp.sin(ab)
    Ty = sp.diff(R_f, s_v) * sp.sin(ab) + sp.sqrt(1 - sp.diff(R_f, s_v) ** 2) * sp.cos(ab)
    assert sp.simplify(sp.trigsimp(Tx**2 + Ty**2 - 1)) == 0, "Unit speed failed"

    Nx, Ny = Ty, -Tx
    dTx = sp.diff(Tx, s_v).subs(sp.diff(ab, s_v), ab_p)
    dTy = sp.diff(Ty, s_v).subs(sp.diff(ab, s_v), ab_p)
    # Substitute R_f * R_f'' = -2*qt - R_f'^2
    R_f_pp = (-2 * qt - sp.diff(R_f, s_v) ** 2) / R_f
    kappa = (2 * qt + 1) / (R_f * sp.sqrt(1 - sp.diff(R_f, s_v) ** 2))
    assert sp.simplify(sp.trigsimp(dTx.subs(sp.diff(R_f, s_v, 2), R_f_pp) - kappa * Nx)) == 0, "T'_x != kappa*N_x"
    assert sp.simplify(sp.trigsimp(dTy.subs(sp.diff(R_f, s_v, 2), R_f_pp) - kappa * Ny)) == 0, "T'_y != kappa*N_y"

    dNx = sp.diff(Nx, s_v).subs(sp.diff(ab, s_v), ab_p).subs(sp.diff(R_f, s_v, 2), R_f_pp)
    dNy = sp.diff(Ny, s_v).subs(sp.diff(ab, s_v), ab_p).subs(sp.diff(R_f, s_v, 2), R_f_pp)
    assert sp.simplify(sp.trigsimp(dNx + kappa * Tx)) == 0, "N'_x != -kappa*T_x"
    assert sp.simplify(sp.trigsimp(dNy + kappa * Ty)) == 0, "N'_y != -kappa*T_y"

    # Check nu'(s) in both Proof A and Proof B
    nu = sp.diff(R_f, s_v) / (R_f * sp.sqrt(1 - sp.diff(R_f, s_v) ** 2))
    dnu = sp.diff(nu, s_v)
    nu_p_A = (R_f * sp.diff(R_f, s_v, 2) - sp.diff(R_f, s_v) ** 2 * (1 - sp.diff(R_f, s_v) ** 2)) / (
        R_f**2 * (1 - sp.diff(R_f, s_v) ** 2) ** sp.Rational(3, 2)
    )
    assert sp.simplify(dnu - nu_p_A) == 0, "nu' Proof A mismatch"
    nu_p_B = -(2 * qt + sp.diff(R_f, s_v) ** 2 * (2 - sp.diff(R_f, s_v) ** 2)) / (
        R_f**2 * (1 - sp.diff(R_f, s_v) ** 2) ** sp.Rational(3, 2)
    )
    assert sp.simplify(dnu.subs(sp.diff(R_f, s_v, 2), R_f_pp) - nu_p_B) == 0, "nu' Proof B mismatch"

    # Check g(s) = sin(ab) - R_f' derivatives at a crossing in (pi/2, pi) (Proof B remark!)
    g_p = sp.cos(ab) * ab_p - sp.diff(R_f, s_v, 2)
    # At crossing with ab in (pi/2, pi): sin(ab) = R_f', cos(ab) = -sqrt(1 - R_f'^2)
    g_p_at_root = sp.simplify(
        g_p.subs(sp.cos(ab), -sp.sqrt(1 - sp.diff(R_f, s_v) ** 2)).subs(sp.diff(R_f, s_v, 2), R_f_pp)
    )
    assert sp.simplify(g_p_at_root - (2 * qt + 2 * sp.diff(R_f, s_v) ** 2 - 1) / R_f) == 0, f"g' at root mismatch: {g_p_at_root}"

    # Check g'' at a tangent root where g = 0 and g' = 0
    g_pp = sp.diff(g_p, s_v).subs(sp.diff(ab, s_v), ab_p)
    # Also need R_f''' from (R_f * R_f'' + R_f'^2)' = 0 => R_f*R_f''' + 3*R_f'*R_f'' = 0 => R_f''' = -3*R_f'*R_f''/R_f
    R_f_ppp = -3 * sp.diff(R_f, s_v) * R_f_pp / R_f
    g_pp_at_tangent = sp.simplify(
        g_pp.subs(sp.diff(R_f, s_v, 3), R_f_ppp)
        .subs(sp.diff(R_f, s_v, 2), R_f_pp)
        .subs(sp.sin(ab), sp.diff(R_f, s_v))
        .subs(sp.cos(ab), -sp.sqrt(1 - sp.diff(R_f, s_v) ** 2))
    )
    # Substitute 2*qt + 2*R_f'^2 - 1 = 0 => qt = (1 - 2*R_f'^2)/2? Wait, keep qt general first:
    print("  g'' at any root in (pi/2, pi) (unrestricted):", sp.factor(g_pp_at_tangent))
    g_pp_when_gp0 = sp.simplify(g_pp_at_tangent.subs(qt, (1 - 2 * sp.diff(R_f, s_v) ** 2) / 2))
    print("  g'' at tangent root (where g=0, g'=0):", sp.factor(g_pp_when_gp0))

    # Check Regime 2 E_exact identity
    Rd, ud = sp.symbols("Rd ud", positive=True)
    s_star = (qt * L + ud - Rd) / (1 + qt)
    E_lhs = (qt / (1 + qt)) / 2 * (Rd + L - ud) ** 2
    E_rhs = qt / 2 * (L - s_star) ** 2 + sp.Rational(1, 2) * (Rd + s_star - ud) ** 2
    assert sp.simplify(E_lhs - E_rhs) == 0, "Regime 2 E_exact mismatch"

    print("  ALL SYMPY IDENTITIES PASSED!")


# --- High-precision mpmath geometry evaluator ---
class CurveMP:
    def __init__(self, q, gamma, L, L_frac=None):
        self.q = mp.mpf(q)
        self.qt = self.q / (1 - self.q)
        self.gamma = mp.mpf(gamma)
        self.L = mp.mpf(L)
        self.one_m_qtL2 = (1 - mp.mpf(L_frac) ** 2) if L_frac is not None else (1 - (self.qt * self.L) ** 2)
        self.A = 1 + self.qt * self.L**2 / 2
        self.alpha_q = 2 * self.q / (1 + self.q)
        self.c2 = self.qt * (self.qt + mp.mpf("0.5")) / self.A
        self.c = mp.sqrt(self.c2)
        self.FL = self.F(self.L)

    def R(self, s):
        s = mp.mpf(s)
        tau = self.L - s
        # cancellation-free: 1 + (qt/2)*s*(2L - s)
        return 2 * mp.sqrt(1 + self.qt * s * (2 * self.L - s) / 2)

    def Rp(self, s):
        s = mp.mpf(s)
        return 2 * self.qt * (self.L - s) / self.R(s)

    def one_m_Rp2(self, s):
        s = mp.mpf(s)
        # cancellation-free: 4 * [ (1 - (qt*L)^2) + qt*(qt+1/2)*s*(2L-s) ] / R^2
        num = 4 * (self.one_m_qtL2 + self.qt * (self.qt + mp.mpf("0.5")) * s * (2 * self.L - s))
        if num < 0 and num > -mp.mpf("1e-45"):
            num = mp.mpf(0)
        return num / (self.R(s) ** 2)

    def sqrt_1mRp2(self, s):
        return mp.sqrt(self.one_m_Rp2(s))

    def F(self, tau):
        tau = mp.mpf(tau)
        # cancellation-free 1 - c^2*tau^2
        one_m_ct2 = (self.one_m_qtL2 + self.qt * (self.qt + mp.mpf("0.5")) * (self.L - tau) * (self.L + tau)) / self.A
        if one_m_ct2 < 0 and one_m_ct2 > -mp.mpf("1e-45"):
            one_m_ct2 = mp.mpf(0)
        ct = self.c * tau
        if ct > 1 and ct - 1 < mp.mpf("1e-45"):
            ct = mp.mpf(1)
        th = mp.atan2(ct, mp.sqrt(one_m_ct2))
        term2 = mp.atan2(mp.sqrt(self.alpha_q) * ct, mp.sqrt(one_m_ct2))
        return th / mp.sqrt(self.alpha_q) - term2

    def alpha_bar(self, s):
        return self.FL - self.F(self.L - mp.mpf(s))

    def Theta(self, s):
        s = mp.mpf(s)
        rp = self.Rp(s)
        srp = self.sqrt_1mRp2(s)
        psi = mp.atan2(rp, srp)
        return self.alpha_bar(s) - psi

    def z(self, s):
        R = self.R(s)
        ab = self.alpha_bar(s)
        return (2 - R * mp.cos(ab), R * mp.sin(ab))

    def T(self, s):
        th = self.Theta(s)
        return (mp.sin(th), mp.cos(th))

    def N(self, s):
        Tx, Ty = self.T(s)
        return (Ty, -Tx)

    def p_chi(self, s):
        zx, zy = self.z(s)
        dx = zx - (1 - self.gamma)
        dy = zy
        Tx, Ty = self.T(s)
        Nx, Ny = Ty, -Tx
        return (dx * Tx + dy * Ty, dx * Nx + dy * Ny)

    def bisect(self, fn, a, b, tol=mp.mpf("1e-42"), max_iter=250):
        a, b = mp.mpf(a), mp.mpf(b)
        fa, fb = fn(a), fn(b)
        if fa == 0:
            return a
        if fb == 0:
            return b
        assert fa * fb < 0, f"Bisect endpoints same sign: f({a})={fa}, f({b})={fb}"
        for _ in range(max_iter):
            m = (a + b) / 2
            if b - a <= tol * max(abs(a), abs(b), mp.mpf("1e-45")):
                return m
            fm = fn(m)
            if fm == 0:
                return m
            if fa * fm < 0:
                b, fb = m, fm
            else:
                a, fa = m, fm
        return (a + b) / 2

    def find_s_cut(self):
        return self.bisect(self.Theta, 0, self.L)

    def find_u_d(self, s_cut):
        # Check chi at s_cut
        _, chi_cut = self.p_chi(s_cut)
        if chi_cut > 0:
            return None
        if chi_cut == 0:
            return s_cut
        # Find small delta where chi(delta) > 0
        delta = s_cut / 2
        while True:
            _, c_val = self.p_chi(delta)
            if c_val > 0:
                break
            delta /= 10
            assert delta > mp.mpf("1e-45"), "Failed to find delta > 0 with chi(delta) > 0!"
        return self.bisect(lambda u: self.p_chi(u)[1], delta, s_cut)


def attack_literal_discrepancies():
    print("\n=== 2. ATTACKING LITERAL DISCREPANCIES IN L2(2) AND L2(3) ===")

    # Attack 2A: Multiple roots of T_x(s) = 0 and sin(alpha_bar(s)) = R_bar'(s) on (0, L),
    # AND non-equivalence of T_x(s) = 0 vs sin(alpha_bar(s)) = R_bar'(s)!
    for q_str, L_frac_str in [("0.05", "1.0"), ("0.05", "0.99"), ("0.01", "1.0"), ("0.0588235", "1.0")]:
        q = mp.mpf(q_str)
        qt = q / (1 - q)
        L = mp.mpf(L_frac_str) / qt
        C = CurveMP(q, mp.mpf("1.5"), L)
        s_cut = C.find_s_cut()
        FL = C.FL
        print(f"\n  [Wrap-around check] q={q_str}, L/L_max={L_frac_str} (L={mp.nstr(L, 8)}): F(L)={mp.nstr(FL, 10)} (pi={mp.nstr(mp.pi, 10)})")
        print(f"    s_cut = {mp.nstr(s_cut, 12)}, alpha_bar(s_cut) = {mp.nstr(C.alpha_bar(s_cut), 10)}")
        if FL > mp.pi:
            # Find s_Tx2 where Theta(s) = pi (so T_x(s) = 0 again!)
            s_Tx2 = C.bisect(lambda s: C.Theta(s) - mp.pi, s_cut, L)
            ab_Tx2 = C.alpha_bar(s_Tx2)
            Tx_at_Tx2 = C.T(s_Tx2)[0]
            sin_ab_minus_Rp_at_Tx2 = mp.sin(ab_Tx2) - C.Rp(s_Tx2)
            print(f"    SECOND ROOT of T_x=0: s_2 = {mp.nstr(s_Tx2, 12)} in (s_cut, L)")
            print(f"      T_x(s_2) = {mp.nstr(Tx_at_Tx2, 6)}, alpha_bar(s_2) = {mp.nstr(ab_Tx2, 10)} (> pi!)")
            print(f"      sin(alpha_bar(s_2)) - R_bar'(s_2) = {mp.nstr(sin_ab_minus_Rp_at_Tx2, 10)} != 0! (NON-EQUIVALENCE!)")

            # Find s_pi where alpha_bar(s) = pi, and s_sin2 in (s_cut, s_pi) where sin(alpha_bar) = R_bar'
            s_pi2 = C.bisect(lambda s: C.alpha_bar(s) - mp.pi / 2, s_cut, L)
            s_pi = C.bisect(lambda s: C.alpha_bar(s) - mp.pi, s_pi2, L)
            g = lambda s: mp.sin(C.alpha_bar(s)) - C.Rp(s)
            s_sin2 = C.bisect(g, s_pi2, s_pi)
            Tx_at_sin2 = C.T(s_sin2)[0]
            print(f"    SECOND ROOT of sin(alpha_bar)=R_bar': s_sin2 = {mp.nstr(s_sin2, 12)} in (s_cut, L)")
            print(f"      sin(alpha_bar(s_sin2)) - R_bar'(s_sin2) = {mp.nstr(g(s_sin2), 6)}, alpha_bar(s_sin2) = {mp.nstr(C.alpha_bar(s_sin2), 10)} in (pi/2, pi)")
            print(f"      T_x(s_sin2) = {mp.nstr(Tx_at_sin2, 10)} > 0 != 0! (NON-EQUIVALENCE!)")
            assert abs(Tx_at_Tx2) < mp.mpf("1e-35")
            assert abs(sin_ab_minus_Rp_at_Tx2) > mp.mpf("1e-10")
            assert abs(g(s_sin2)) < mp.mpf("1e-35")
            assert Tx_at_sin2 > mp.mpf("1e-10")

    # Attack 2B: Check whether sin(alpha_bar) = R_bar' EVER has a root in (s_cut, L) when F(L) <= pi!
    print("\n  [Testing Proof B's remark: sin(alpha_bar) - R_bar' on (s_cut, L) when F(L) <= pi]")
    min_g_below_pi = mp.mpf("inf")
    worst_case = None
    for q_val in [mp.mpf(1) / 17, mp.mpf("0.05882353"), mp.mpf("0.059"), mp.mpf("0.06"), mp.mpf("0.08"), mp.mpf("0.1"), mp.mpf("0.2")]:
        qt = q_val / (1 - q_val)
        L = 1 / qt
        C = CurveMP(q_val, mp.mpf("1.5"), L)
        assert C.FL <= mp.pi + mp.mpf("1e-40")
        s_cut = C.find_s_cut()
        # Sample 400 points on (s_cut, L)
        for k in range(1, 400):
            s = s_cut + (L - s_cut) * k / 400
            val = mp.sin(C.alpha_bar(s)) - C.Rp(s)
            if val < min_g_below_pi:
                min_g_below_pi = val
                worst_case = (float(q_val), float(s / L), float(val))
    print(f"    Min of sin(alpha_bar(s)) - R_bar'(s) on (s_cut, L) for q >= 1/17, L=1/qt: {worst_case}")
    assert min_g_below_pi > 0, "COUNTEREXAMPLE TO PROOF B'S REMARK FOUND!"

    # Attack 2C: Check exact boundary L = 1/qt for chi(0) = 0 and TWO roots of chi on [0, s_cut]
    print("\n  [Boundary attack at L = 1/qt for L2(3) chi(0) = 0]")
    C_bd = CurveMP(mp.mpf("0.5"), mp.mpf("1.2"), mp.mpf("1.0"))  # q=0.5 => qt=1 => L=1=1/qt
    s_cut = C_bd.find_s_cut()
    u_d = C_bd.find_u_d(s_cut)
    p0, chi0 = C_bd.p_chi(0)
    print(f"    q=0.5, gamma=1.2, L=1.0 (=1/qt): chi(0) = {mp.nstr(chi0, 10)}, p(0) = {mp.nstr(p0, 10)}")
    print(f"    s_cut = {mp.nstr(s_cut, 12)}, u_d = {mp.nstr(u_d, 12)} (TWO roots of chi in [0, s_cut]: 0 and u_d!)")
    assert abs(chi0) < mp.mpf("1e-45")
    assert u_d is not None and 0 < u_d < s_cut


def attack_adversarial_grid():
    print("\n=== 3. HIGH-PRECISION ADVERSARIAL CORNER HUNTING ===")
    # Test extreme corners and check EVERY claim of L2(1), L2(2), L2(3) (with clarified L2(2)/L2(3))
    q_list = [
        mp.mpf("1e-6"),
        mp.mpf("1e-3"),
        mp.mpf("0.05"),
        mp.mpf(1) / 17 - mp.mpf("1e-6"),
        mp.mpf(1) / 17,
        mp.mpf(1) / 17 + mp.mpf("1e-6"),
        mp.mpf("0.25"),
        mp.mpf("0.5"),
        mp.mpf("0.9"),
        mp.mpf("0.999"),
        mp.mpf("0.999999"),
    ]
    L_fracs = [mp.mpf("1e-5"), mp.mpf("0.1"), mp.mpf("0.5"), mp.mpf("0.9999"), mp.mpf("1.0")]
    g_fracs = [mp.mpf("1e-6"), mp.mpf("0.01"), mp.mpf("0.2"), mp.mpf("0.5"), mp.mpf("0.9"), mp.mpf("0.999999")]

    n_cases = 0
    n_reg1_no_ud = 0
    n_reg1_with_ud = 0
    n_reg2 = 0
    min_rel_precut_margin = mp.mpf("inf")
    worst_precut = None
    found_ud_near_scut = None

    for q in q_list:
        qt = q / (1 - q)
        for lf in L_fracs:
            L = lf / qt
            # First check curve geometry (independent of gamma)
            C0 = CurveMP(q, 1 + (1 - q) / 2, L, L_frac=lf)
            s_cut = C0.find_s_cut()
            assert 0 < s_cut < L
            ab_cut = C0.alpha_bar(s_cut)
            assert 0 < ab_cut < mp.pi / 2
            Tx_cut, Ty_cut = C0.T(s_cut)
            assert abs(Tx_cut) < mp.mpf("1e-35")
            assert abs(Ty_cut - 1) < mp.mpf("1e-35")
            assert abs(mp.sin(ab_cut) - C0.Rp(s_cut)) < mp.mpf("1e-35")
            y_cut = C0.z(s_cut)[1]
            assert abs(y_cut - 2 * qt * (L - s_cut)) < mp.mpf("1e-35") * (1 + abs(y_cut)), (
                f"y_cut mismatch at q={q}, lf={lf}: diff={abs(y_cut - 2*qt*(L - s_cut))}"
            )

            # Check monotonicity of nu(s) and R'(s) and signs on (0, s_cut)
            prev_nu = mp.mpf("inf")
            prev_Rp = mp.mpf("inf")
            for frac in [mp.mpf("1e-4"), mp.mpf("0.1"), mp.mpf("0.5"), mp.mpf("0.9"), mp.mpf("0.9999")]:
                s = frac * s_cut
                rp = C0.Rp(s)
                srp = C0.sqrt_1mRp2(s)
                nu = rp / (C0.R(s) * srp)
                assert 0 < rp < 1 and rp < prev_Rp
                assert nu < prev_nu
                prev_Rp, prev_nu = rp, nu
                Tx, Ty = C0.T(s)
                assert Tx < 0 and Ty > 0

            for gf in g_fracs:
                gamma = 1 + gf * (1 - q)
                C = CurveMP(q, gamma, L, L_frac=lf)
                n_cases += 1

                p0, chi0 = C.p_chi(0)
                assert p0 < 0
                if lf < 1:
                    assert chi0 > 0
                else:
                    assert abs(chi0) < mp.mpf("1e-45")

                u_d = C.find_u_d(s_cut)
                if u_d is not None:
                    p_ud, chi_ud = C.p_chi(u_d)
                    zx, zy = C.z(u_d)
                    Rd = mp.hypot(zx - (1 - gamma), zy)
                    assert abs(chi_ud) < mp.mpf("1e-34") * (1 + Rd)
                    assert Rd > 0
                    assert abs(p_ud - Rd) < mp.mpf("1e-34") * (1 + Rd)
                    # Verify chi > 0 on (0, u_d) and chi < 0 on (u_d, s_cut]
                    for f1 in [mp.mpf("0.01"), mp.mpf("0.5"), mp.mpf("0.99")]:
                        assert C.p_chi(f1 * u_d)[1] > 0
                    if u_d < s_cut:
                        for f2 in [mp.mpf("0.01"), mp.mpf("0.5"), mp.mpf("1.0")]:
                            u_test = u_d + f2 * (s_cut - u_d)
                            assert C.p_chi(u_test)[1] < 0
                    if abs(s_cut - u_d) / s_cut < mp.mpf("0.05"):
                        found_ud_near_scut = (float(q), float(lf), float(gf), float(u_d / s_cut))

                # Determine regime
                if u_d is not None and u_d < s_cut and Rd <= qt * (L - u_d):
                    n_reg2 += 1
                    u0 = u_d
                    s_star = (qt * L + u_d - Rd) / (1 + qt)
                    assert u_d <= s_star < s_cut < L
                    E1 = (q / 2) * (Rd + L - u_d) ** 2
                    E2 = (qt / 2) * (L - s_star) ** 2 + mp.mpf("0.5") * (Rd + s_star - u_d) ** 2
                    assert abs(E1 - E2) < mp.mpf("1e-35") * (1 + E1)
                else:
                    if u_d is None:
                        n_reg1_no_ud += 1
                        s_end = s_cut
                    else:
                        n_reg1_with_ud += 1
                        s_end = min(u_d, s_cut)
                    hp = lambda s: -qt * (L - s) + C.p_chi(s)[0]
                    assert hp(0) < 0
                    assert hp(s_end) > 0
                    s_star = C.bisect(hp, 0, s_end)
                    u0 = s_star
                    assert 0 < u0 == s_star < s_end <= s_cut < L

                rel_margin = (s_cut - s_star) / s_cut
                if rel_margin < min_rel_precut_margin:
                    min_rel_precut_margin = rel_margin
                    worst_precut = (float(q), float(lf), float(gf), float(rel_margin))

                # Check final assertions on (0, s*]
                assert 0 < C.alpha_bar(s_star) < mp.pi / 2
                for frac in [mp.mpf("0.01"), mp.mpf("0.5"), mp.mpf("1.0")]:
                    Tx, Ty = C.T(frac * s_star)
                    Nx = Ty
                    assert Tx < 0 and Ty > 0 and Nx > 0

    print(f"  Verified {n_cases} extreme corner cases in 50-digit mpmath!")
    print(f"  Breakdown: Reg1(no u_d)={n_reg1_no_ud}, Reg1(with u_d)={n_reg1_with_ud}, Reg2={n_reg2}")
    print(f"  Smallest relative pre-cut margin (s_cut - s*)/s_cut: {worst_precut}")
    print(f"  Sample u_d near s_cut: {found_ud_near_scut}")

    # Test specifically if u_d = s_cut is reachable!
    # At s_cut, N(s_cut) = (1, 0), so chi(s_cut) = x_bar(s_cut) - (1 - gamma) = 0 <=> gamma = 1 - x_bar(s_cut).
    print("\n  [Checking reachability of u_d = s_cut (chi(s_cut) = 0)]")
    for q_str in ["0.1", "0.5", "0.9"]:
        q = mp.mpf(q_str)
        qt = q / (1 - q)
        L = 1 / qt
        C0 = CurveMP(q, mp.mpf("1.1"), L)
        s_cut = C0.find_s_cut()
        x_cut = C0.z(s_cut)[0]
        gamma_crit = 1 - x_cut
        in_range = (1 < gamma_crit < 2 - q)
        print(f"    q={q_str}, L=1/qt: x_bar(s_cut)={mp.nstr(x_cut, 10)}, gamma_crit=1-x_bar(s_cut)={mp.nstr(gamma_crit, 10)}, in (1, 2-q={2-float(q):.3f})? {in_range}")
        if in_range:
            C_crit = CurveMP(q, gamma_crit, L)
            p_c, chi_c = C_crit.p_chi(s_cut)
            Rd_c = mp.hypot(C_crit.z(s_cut)[0] - (1 - gamma_crit), C_crit.z(s_cut)[1])
            print(f"      At gamma_crit: chi(s_cut)={mp.nstr(chi_c, 6)}, p(s_cut)=Rd={mp.nstr(Rd_c, 10)}, 2*qt*(L-s_cut)={mp.nstr(2*qt*(L-s_cut), 10)}")
            assert abs(chi_c) < mp.mpf("1e-40")
            assert abs(p_c - Rd_c) < mp.mpf("1e-40")
            assert Rd_c > qt * (L - s_cut)


if __name__ == "__main__":
    try:
        run_sympy_checks()
        attack_literal_discrepancies()
        attack_adversarial_grid()
        print("\nATTACK SCRIPT COMPLETED SUCCESSFULLY (ALL ASSERTIONS PASSED).")
    except Exception as e:
        sys.stdout.flush()
        traceback.print_exc(file=sys.stdout)
        sys.stdout.flush()
        sys.exit(1)

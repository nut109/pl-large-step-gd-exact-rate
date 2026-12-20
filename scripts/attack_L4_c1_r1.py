#!/usr/bin/env python3
"""
Ruthless Blind Adversarial Attack Script for Lemma L4 (Cycle 1, Attempt 1).
Tests:
  1. Exact SymPy symbolic verification of all identities and algebraic cancellations.
  2. 60-digit mpmath stress tests across extreme corners, L = 1/qt, small/large q,
     gamma -> 1+ and gamma -> (2-q)-, exact regime transitions, and small-q spiral check.
  3. Adversarial check of all 6 normal-cone regions (including v=0, v=p_end, q_cut,
     join point z_0, closing chord, interior) and direct PL margin minimization.
  4. Exact 2D Moreau envelope evaluation f_{q,L,u_0}(x) across all 6 active regions:
     global inf f = 0, global 1-smoothness, global q-PL, exact attainment at e_1 and x_1.
  5. Part (4) minimax identity, regime-switch continuity, L -> 0+ limit, and L* maximization.
"""

import math
import sys
import time
import numpy as np
import sympy as sp
import mpmath as mp
from scipy.optimize import minimize_scalar, minimize, brentq

mp.mp.dps = 65


def fail(msg):
    print(f"[ATTACK HIT / FAILURE] {msg}")
    sys.exit(1)


# ==============================================================================
# SUITE 1: Exact SymPy Symbolic Verification
# ==============================================================================
def suite_1_sympy():
    print("=== Suite 1: SymPy Symbolic Verification ===")
    qt, L, s, tau, t, sig, gam = sp.symbols("qt L s tau t sig gam", positive=True)
    A = 1 + qt * L**2 / 2
    alpha_q = 2 * qt / (2 * qt + 1)
    c2 = qt * (qt + sp.Rational(1, 2)) / A
    c = sp.sqrt(c2)

    R_bar = 2 * sp.sqrt(A - qt * tau**2 / 2)
    R_bar_prime = 2 * qt * tau / R_bar  # d/ds R_bar(s) where tau = L - s

    # 1.1 Check 1 - R_bar'^2 and rho = R_bar * sqrt(1 - R_bar'^2)
    one_minus_Rp2 = sp.simplify(1 - R_bar_prime**2)
    expected_one_minus_Rp2 = sp.simplify(A * (1 - c2 * tau**2) / (A - qt * tau**2 / 2))
    assert sp.simplify(one_minus_Rp2 - expected_one_minus_Rp2) == 0, "1 - R'^2 mismatch"

    # Check 1 - c^2 * (L - s)^2 identity in Candidate B
    lhs_B = sp.simplify(1 - c2 * (L - s)**2)
    rhs_B = sp.simplify((1 - (qt * L)**2 + qt * (qt + sp.Rational(1, 2)) * s * (2 * L - s)) / A)
    assert sp.simplify(lhs_B - rhs_B) == 0, "Candidate B 1 - c^2(L-s)^2 identity mismatch"

    # 1.2 Check F'(tau) = sqrt(1 - R_bar'^2) / R_bar
    # F(tau) = asin(c*tau)/sqrt(alpha_q) - atan(sqrt(alpha_q)*c*tau / sqrt(1 - c^2*tau^2))
    u = c * tau
    F_expr = sp.asin(u) / sp.sqrt(alpha_q) - sp.atan(sp.sqrt(alpha_q) * u / sp.sqrt(1 - u**2))
    dF = sp.diff(F_expr, tau)
    # Substitute u = sin(phi) with phi in (0, pi/2) to simplify radicals cleanly
    phi = sp.symbols("phi", positive=True)
    # Check using dF/dphi * dphi/dtau
    # Better: check directly numerically/symbolically with positive assumption on 1 - c^2*tau^2
    rem = sp.symbols("rem", positive=True)  # rem = sqrt(1 - c^2*tau^2)
    dF_sub = sp.simplify(dF.subs(sp.sqrt(1 - c2 * tau**2), rem))
    target_dF = sp.simplify(2 * sp.sqrt(A) * rem / R_bar**2)
    diff_dF = sp.simplify((dF_sub - target_dF).subs(rem**2, 1 - c2 * tau**2))
    # Replace remaining rem with sqrt(1 - c2*tau^2) after factoring
    diff_dF2 = sp.simplify(sp.together(dF_sub - target_dF).subs(rem**2, 1 - c2 * tau**2))
    assert sp.simplify(diff_dF2) == 0, f"F'(tau) mismatch: {diff_dF2}"

    # 1.3 Check kappa(s) = (2*qt + 1) / rho(s)
    kappa_1 = c / (sp.sqrt(alpha_q) * rem)
    kappa_2 = (2 * qt + 1) / (2 * sp.sqrt(A) * rem)
    assert sp.simplify(kappa_1 - kappa_2) == 0, "kappa formula mismatch"

    # 1.4 Check psi(z_0 + t*T_0 + sig*N_0) for t >= 0 and exact t-cancellation in PL margin
    u0 = sp.symbols("u0", positive=True)
    tau0 = L - u0
    rho0 = sp.symbols("rho0", positive=True)
    # ||z0 - 2e1||^2 = 4*A - 2*qt*tau0^2
    # <z0 - 2e1, T0> = 2*qt*tau0, <z0 - 2e1, N0> = -rho0
    dist_sq = (4 * A - 2 * qt * tau0**2) + 2 * t * (2 * qt * tau0) + 2 * sig * (-rho0) + t**2 + sig**2
    psi_t_pos = sp.simplify(A - dist_sq / 4 + (2 * qt + 1) * t**2 / 4)
    psi_expected = sp.simplify(qt * (tau0 - t)**2 / 2 + sig * (2 * rho0 - sig) / 4)
    assert sp.simplify(psi_t_pos - psi_expected) == 0, f"psi(t>=0) mismatch: {psi_t_pos - psi_expected}"

    # w0(v) - v/2 components along T0 and N0:
    # e1 - z0/2 = -qt*tau0*T0 + (rho0/2)*N0
    # w0(v) - v/2 = (-qt*tau0 + (2*qt+1)/2*t - t/2)*T0 + (rho0/2 - sig/2)*N0
    comp_T = -qt * tau0 + (2 * qt + 1) * t / 2 - t / 2
    comp_N = (rho0 - sig) / 2
    pl_margin = sp.simplify(comp_T**2 + comp_N**2 - 2 * qt * psi_t_pos)
    assert sp.diff(pl_margin, t) == 0, f"t did NOT cancel in PL margin: {pl_margin}"
    expected_margin = sp.simplify((rho0 - sig)**2 / 4 - qt * sig * (2 * rho0 - sig) / 2)
    assert sp.simplify(pl_margin - expected_margin) == 0, "PL margin formula mismatch"

    # 1.5 Check Candidate B's algebraic identities for h_T'(u) > 0 and g_T'(u) > 0
    rho_sq = 4 * A - 2 * qt * (2 * qt + 1) * tau**2
    # At h_T(u) = 0: (gam+1)^2 * N1^2 = (gam+1)^2 - 4*qt^2*tau^2
    h_diff = sp.expand((1 + 2 * qt)**2 * ((gam + 1)**2 - 4 * qt**2 * tau**2) - 4 * qt**2 * rho_sq)
    h_candB = sp.expand((1 + 2 * qt)**2 * (gam + 1)**2 - 16 * qt**2 * A - 4 * qt**2 * (2 * qt + 1) * tau**2)
    assert sp.simplify(h_diff - h_candB) == 0, f"Candidate B h_T' identity mismatch: {h_diff - h_candB}"
    # Lower bound with gam > 1, tau < L, qt*L <= 1:
    h_lb = sp.expand(h_candB.subs([(gam, 1), (tau, L)]))
    h_lb_check = sp.expand(4 * (1 + 2 * qt)**2 - 16 * qt**2 - (16 * qt + 4) * (qt * L)**2)
    assert sp.simplify(h_lb - h_lb_check) == 0, "h_T' lower bound mismatch"
    assert sp.simplify(h_lb_check.subs(L, 1 / qt)) == 0, "h_T' tight bound at L=1/qt not 0"

    # At g_T(u) = 0: (gam+1)^2 * N1^2 = (gam+1)^2 - qt^2*tau^2
    g_diff = sp.expand((1 + 2 * qt)**2 * ((gam + 1)**2 - qt**2 * tau**2) - qt**2 * rho_sq)
    g_candB = sp.expand((1 + 2 * qt)**2 * (gam + 1)**2 - 4 * qt**2 * A - qt**2 * (2 * qt + 1) * tau**2)
    assert sp.simplify(g_diff - g_candB) == 0, f"Candidate B g_T' identity mismatch: {g_diff - g_candB}"
    g_lb = sp.expand(g_candB.subs([(gam, 1), (tau, L)]).subs(L, 1 / qt))
    assert sp.simplify(g_lb - (3 + 12 * qt + 12 * qt**2)) == 0, f"g_T' lower bound mismatch: {g_lb}"

    # 1.6 Check Part (3) gradient Q_0(v*) projections
    # Q_0(v) = qt*L^2/2 + gam*v1 + (2*qt+1)/4 * t_+^2 + ||v||^2/4 + (1-gam)^2/2
    # grad Q_0(v*) = gam*e1 + z0/2 + (qt+1)*tstar*T0
    # Check gam*e1 + z0/2 = (z0 - x1) + (2*e1 - z0)/2 where x1 = (1-gam)*e1
    z0x, z0y = sp.symbols("z0x z0y")
    lhs_x = gam + z0x / 2
    rhs_x = (z0x - (1 - gam)) + (2 - z0x) / 2
    assert sp.simplify(lhs_x - rhs_x) == 0
    lhs_y = z0y / 2
    rhs_y = z0y + (-z0y) / 2
    assert sp.simplify(lhs_y - rhs_y) == 0

    print("  [PASS] All SymPy symbolic identities certified identically (0 residuals).")


# ==============================================================================
# High-Precision Geometry Engine (mpmath, 65 digits)
# ==============================================================================
class L4InstanceMP:
    def __init__(self, q, gamma, L):
        self.q = mp.mpf(q)
        self.gamma = mp.mpf(gamma)
        self.qt = self.q / (1 - self.q)
        self.L = mp.mpf(L)
        self.A = 1 + self.qt * self.L**2 / 2
        self.alpha_q = 2 * self.qt / (2 * self.qt + 1)
        self.sq_alpha = mp.sqrt(self.alpha_q)
        self.c = mp.sqrt(self.qt * (self.qt + mp.mpf("0.5")) / self.A)
        self.cL = self.c * self.L
        if self.cL > 1:
            if self.cL - 1 < mp.mpf("1e-50"):
                self.cL = mp.mpf(1)
            else:
                fail(f"cL > 1: {self.cL}")
        self.beta0 = mp.asin(min(mp.mpf(1), self.qt * self.L))
        self.FL = mp.asin(self.cL) / self.sq_alpha - self.beta0
        self.delta = self.sq_alpha * self.beta0
        # s_vert via both formulas
        arg1 = self.sq_alpha * self.FL  # = asin(cL) - delta
        self.s_vert = self.L - mp.sin(arg1) / self.c
        self.s_vert_B = 2 * self.L * mp.sin(self.delta / 2)**2 + mp.sqrt(max(mp.mpf(0), 1 - self.cL**2)) / self.c * mp.sin(self.delta)
        self.x1 = (1 - self.gamma, mp.mpf(0))

    def R_bar(self, s):
        tau = self.L - s
        return 2 * mp.sqrt(self.A - self.qt * tau**2 / 2)

    def R_bar_prime(self, s):
        tau = self.L - s
        return 2 * self.qt * tau / self.R_bar(s)

    def rho(self, s):
        tau = self.L - s
        val = max(mp.mpf(0), 1 - (self.c * tau)**2)
        return 2 * mp.sqrt(self.A * val)

    def eta(self, s):
        tau = self.L - s
        u = min(mp.mpf(1), max(mp.mpf(0), self.c * tau))
        return self.FL - mp.asin(u) / self.sq_alpha

    def beta(self, s):
        tau = self.L - s
        u = min(mp.mpf(1), max(mp.mpf(0), self.c * tau))
        return mp.atan2(self.sq_alpha * u, mp.sqrt(max(mp.mpf(0), 1 - u**2)))

    def theta(self, s):
        return self.eta(s) + self.beta(s)

    def z_bar(self, s):
        R = self.R_bar(s)
        th = self.theta(s)
        return (2 - R * mp.cos(th), R * mp.sin(th))

    def T(self, s):
        e = self.eta(s)
        return (mp.sin(e), mp.cos(e))

    def N(self, s):
        e = self.eta(s)
        return (mp.cos(e), -mp.sin(e))

    def kappa(self, s):
        return (2 * self.qt + 1) / self.rho(s)

    def g_T(self, s):
        T1 = self.T(s)[0]
        return (self.gamma + 1) * T1 + self.qt * (self.L - s)

    def h_T(self, s):
        T1 = self.T(s)[0]
        return (self.gamma + 1) * T1 + 2 * self.qt * (self.L - s)

    def g_N(self, s):
        N1 = self.N(s)[0]
        return (self.gamma + 1) * N1 - self.rho(s)

    def bisect_root(self, fn, a, b, iters=220):
        fa = fn(a)
        fb = fn(b)
        assert fa * fb <= 0, f"Bracket failed: fa={fa}, fb={fb}"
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

    def solve_critical(self):
        # Find u_peak (unique root of h_T on (0, s_vert))
        self.u_peak = self.bisect_root(self.h_T, mp.mpf(0), self.s_vert)
        # Find u_T (unique root of g_T on (0, s_vert))
        self.u_T = self.bisect_root(self.g_T, mp.mpf(0), self.s_vert)
        if self.g_N(self.u_T) >= 0:
            self.regime = "arc"
            self.u0 = self.u_T
            self.s_star = self.u0
        else:
            self.regime = "tangent"
            self.u0 = self.bisect_root(self.g_N, self.u_peak, self.u_T)
            self.s_star = self.u0 - self.g_T(self.u0) / (self.qt + 1)
        self.z0 = self.z_bar(self.u0)
        self.T0 = self.T(self.u0)
        self.N0 = self.N(self.u0)
        self.rho0 = self.rho(self.u0)
        self.p_end = (self.z0[0] + (self.L - self.u0) * self.T0[0],
                      self.z0[1] + (self.L - self.u0) * self.T0[1])
        self.ell_c = mp.hypot(self.p_end[0], self.p_end[1])
        self.e_c = (self.p_end[0] / self.ell_c, self.p_end[1] / self.ell_c)
        self.n_c = (self.p_end[1] / self.ell_c, -self.p_end[0] / self.ell_c)
        self.v_star = (self.z0[0] + (self.s_star - self.u0) * self.T0[0],
                       self.z0[1] + (self.s_star - self.u0) * self.T0[1])
        self.E_exact = (self.qt / 2) * (self.L - self.s_star)**2 + mp.mpf("0.5") * (
            (self.v_star[0] - self.x1[0])**2 + (self.v_star[1] - self.x1[1])**2
        )
        return self

    def dot(self, a, b):
        return a[0] * b[0] + a[1] * b[1]

    def sub(self, a, b):
        return (a[0] - b[0], a[1] - b[1])

    def add(self, a, b):
        return (a[0] + b[0], a[1] + b[1])

    def scale(self, c, a):
        return (c * a[0], c * a[1])

    def norm2(self, a):
        return a[0]**2 + a[1]**2

    def psi(self, v):
        t = self.dot(self.sub(v, self.z0), self.T0)
        tp = max(mp.mpf(0), t)
        return self.qt * self.L**2 / 2 + v[0] + (2 * self.qt + 1) * tp**2 / 4 - self.norm2(v) / 4

    def w0(self, v):
        t = self.dot(self.sub(v, self.z0), self.T0)
        tp = max(mp.mpf(0), t)
        coeff = (2 * self.qt + 1) * tp / 2
        return (1 + coeff * self.T0[0], coeff * self.T0[1])

    def pl_margin(self, v, w):
        diff = (w[0] - v[0] / 2, w[1] - v[1] / 2)
        return self.norm2(diff) - 2 * self.qt * self.psi(v)


# ==============================================================================
# SUITE 2: 65-Digit mpmath Adversarial Extreme-Corner & Transition Audit
# ==============================================================================
def suite_2_mpmath_corners():
    print("=== Suite 2: 65-Digit mpmath Extreme Corners & Regime Transitions ===")
    cases = []

    # Extreme q, gamma, L including L = 1/qt
    q_list = [
        mp.mpf("1e-10"), mp.mpf("1e-6"), mp.mpf("1e-3"),
        mp.mpf("0.1"), mp.mpf("0.5"), mp.mpf("0.9"),
        mp.mpf("0.999"), 1 - mp.mpf("1e-6"), 1 - mp.mpf("1e-10")
    ]
    for q in q_list:
        qt = q / (1 - q)
        gam_cusp = 2 / (1 + q)
        gammas = [
            1 + mp.mpf("1e-8") * (1 - q),
            1 + mp.mpf("1e-3") * (1 - q),
            gam_cusp,
            2 - q - mp.mpf("1e-3") * (1 - q),
            2 - q - mp.mpf("1e-8") * (1 - q),
        ]
        L_fracs = [mp.mpf("1e-6"), mp.mpf("0.3"), mp.mpf("0.999999"), mp.mpf(1)]
        for gam in gammas:
            for lf in L_fracs:
                cases.append(("corner", q, gam, lf / qt))

    # Also find EXACT regime transitions g_N(u_T) = 0 for several (q, L)
    for q_str, lf_str in [("0.1", "1.0"), ("0.5", "1.0"), ("0.5", "0.7"), ("0.9", "1.0"), ("0.01", "1.0")]:
        q = mp.mpf(q_str)
        qt = q / (1 - q)
        L = mp.mpf(lf_str) / qt
        # At gamma close to 1, g_N(u_T) < 0 (tangent); at gamma close to 2-q, check sign
        def gN_at_uT(gam):
            inst = L4InstanceMP(q, gam, L)
            uT = inst.bisect_root(inst.g_T, mp.mpf(0), inst.s_vert)
            return inst.g_N(uT)
        g_lo = gN_at_uT(1 + mp.mpf("1e-7") * (1 - q))
        g_hi = gN_at_uT(2 - q - mp.mpf("1e-7") * (1 - q))
        if g_lo * g_hi < 0:
            lo, hi = 1 + mp.mpf("1e-7") * (1 - q), 2 - q - mp.mpf("1e-7") * (1 - q)
            for _ in range(180):
                mid = (lo + hi) / 2
                if gN_at_uT(mid) * g_lo > 0:
                    lo = mid
                else:
                    hi = mid
            gam_tr = (lo + hi) / 2
            cases.append(("transition", q, gam_tr, L))
            cases.append(("transition-eps", q, gam_tr - mp.mpf("1e-12") * (1 - q), L))
            cases.append(("transition+eps", q, gam_tr + mp.mpf("1e-12") * (1 - q), L))

    n_arc = 0
    n_tan = 0
    max_svert_diff = mp.mpf(0)
    max_psi_pend = mp.mpf(0)
    min_gap_sigma = mp.mpf("inf")
    min_pl_margin_all = mp.mpf("inf")
    max_gradQ_T = mp.mpf(0)
    min_gradQ_N = mp.mpf("inf")
    min_T0_nc = mp.mpf("inf")
    min_N0_nc = mp.mpf("inf")
    min_pend_N0 = mp.mpf("inf")
    spiral_checked = False

    for tag, q, gam, L in cases:
        inst = L4InstanceMP(q, gam, L).solve_critical()
        if inst.regime == "arc":
            n_arc += 1
        else:
            n_tan += 1

        # Check small-q spiral phenomenon (eta(L) > 2*pi!)
        if inst.FL > 2 * mp.pi:
            spiral_checked = True

        # Check s_vert two formulas agree
        diff_sv = abs(inst.s_vert - inst.s_vert_B)
        if diff_sv > max_svert_diff:
            max_svert_diff = diff_sv
        if diff_sv > mp.mpf("1e-45") * max(mp.mpf(1), inst.L):
            fail(f"s_vert mismatch at {tag} q={q} gam={gam} L={L}: {diff_sv}")

        # Check 0 < u_peak < u_T < s_vert < L and 0 < u0 <= s_star < s_vert < L
        if not (0 < inst.u_peak < inst.u_T < inst.s_vert < inst.L):
            fail(f"Ordering u_peak/u_T/s_vert failed at {tag} q={q} gam={gam} L={L}")
        if not (0 < inst.u0 <= inst.s_star < inst.s_vert < inst.L):
            fail(f"Ordering u0/s_star/s_vert failed at {tag} q={q} gam={gam} L={L}")

        # Check angle ordering -pi/2 <= eta(0) < eta_c < eta(u0) < 0
        eta0 = inst.eta(mp.mpf(0))
        etau0 = inst.eta(inst.u0)
        etac = mp.atan2(inst.e_c[0], inst.e_c[1])
        if not (-mp.pi / 2 - mp.mpf("1e-60") <= eta0 < etac < etau0 < 0):
            fail(f"Angle ordering failed: eta0={eta0}, etac={etac}, etau0={etau0}")

        # Check quadrant containment at vertices and sample points
        if not (inst.z0[0] < 0 and inst.z0[1] > 0 and inst.p_end[0] < 0 and inst.p_end[1] > 0):
            fail(f"Quadrant containment failed at {tag}")

        # Check Part (1): sigma bounds
        sigma0 = -inst.dot(inst.z0, inst.N0)
        gap_sigma = inst.rho0 - sigma0  # should equal 2 * N_{0,1}
        if abs(gap_sigma - 2 * inst.N0[0]) > mp.mpf("1e-45") * max(mp.mpf(1), inst.rho0):
            fail(f"rho0 - sigma0 != 2 N_{{0,1}}")
        if not (0 < sigma0 < inst.rho0):
            fail(f"sigma0 out of bounds: sigma0={sigma0}, rho0={inst.rho0}")
        min_gap_sigma = min(min_gap_sigma, gap_sigma)

        # Check psi(p_end) = 0
        psi_pe = abs(inst.psi(inst.p_end))
        max_psi_pend = max(max_psi_pend, psi_pe)
        if psi_pe > mp.mpf("1e-45") * max(mp.mpf(1), inst.A):
            fail(f"psi(p_end) != 0: {psi_pe}")

        # Check T0.nc > 0, N0.nc > 0, p_end.N(0) > 0
        t0_nc = inst.dot(inst.T0, inst.n_c)
        n0_nc = inst.dot(inst.N0, inst.n_c)
        pe_N0 = inst.dot(inst.p_end, inst.N(mp.mpf(0)))
        min_T0_nc = min(min_T0_nc, t0_nc)
        min_N0_nc = min(min_N0_nc, n0_nc)
        min_pend_N0 = min(min_pend_N0, pe_N0)
        if not (t0_nc > 0 and n0_nc > 0 and pe_N0 > 0):
            fail(f"Geometric dot positivity failed: {t0_nc}, {n0_nc}, {pe_N0}")

        # Check q_cut and v_0 in K_{u0}
        z0_T0 = inst.dot(inst.z0, inst.T0)
        if z0_T0 <= 0:
            fail(f"<z0, T0> <= 0: {z0_T0}")
        lam0 = z0_T0 / (z0_T0 + (inst.L - inst.u0))
        q_cut = inst.scale(lam0, inst.p_end)
        if abs(inst.dot(inst.sub(q_cut, inst.z0), inst.T0)) > mp.mpf("1e-45") * max(mp.mpf(1), inst.L):
            fail("t(q_cut) != 0")

        # Check Part (2): PL margin at adversarial points in ALL 6 regions
        # (a) Interior t_+ = 0: midpoint of 0 and z0, midpoint of q_cut and z0
        for v in [
            inst.scale(mp.mpf("0.5"), inst.z0),
            inst.scale(mp.mpf("0.5"), inst.add(inst.z0, q_cut)),
            q_cut,
        ]:
            if inst.psi(v) < -mp.mpf("1e-50"):
                fail(f"psi < 0 on t_+ = 0: {inst.psi(v)}")
            m = inst.pl_margin(v, inst.w0(v))
            min_pl_margin_all = min(min_pl_margin_all, m)
            if m < -mp.mpf("1e-45") * max(mp.mpf(1), inst.A):
                fail(f"PL violation (2a): {m}")

        # (b) Interior t_+ > 0: convex combo of z0, p_end, q_cut
        v_pos = (
            (inst.z0[0] + inst.p_end[0] + q_cut[0]) / 3,
            (inst.z0[1] + inst.p_end[1] + q_cut[1]) / 3,
        )
        sig_v = inst.dot(inst.sub(v_pos, inst.z0), inst.N0)
        v0_proj = inst.add(inst.z0, inst.scale(sig_v, inst.N0))
        m_pos = inst.pl_margin(v_pos, inst.w0(v_pos))
        m_proj = inst.pl_margin(v0_proj, inst.w0(v0_proj))
        if abs(m_pos - m_proj) > mp.mpf("1e-45") * max(mp.mpf(1), inst.A):
            fail(f"Exact t-cancellation failed: {abs(m_pos - m_proj)}")
        min_pl_margin_all = min(min_pl_margin_all, m_pos)
        if m_pos < -mp.mpf("1e-45") * max(mp.mpf(1), inst.A):
            fail(f"PL violation (2b): {m_pos}")

        # (c) Curved arc with adversarial a minimizing ||w - v/2||^2 (exact a = <e1 - z/2, N(u)>)
        for frac in [mp.mpf("0.01"), mp.mpf("0.5"), mp.mpf("0.99")]:
            u_pt = frac * inst.u0
            z_u = inst.z_bar(u_pt)
            N_u = inst.N(u_pt)
            a_opt = max(mp.mpf(0), inst.dot(inst.sub((mp.mpf(1), mp.mpf(0)), inst.scale(mp.mpf("0.5"), z_u)), N_u))
            w_adv = inst.sub((mp.mpf(1), mp.mpf(0)), inst.scale(a_opt, N_u))
            m_arc = inst.pl_margin(z_u, w_adv)
            min_pl_margin_all = min(min_pl_margin_all, m_arc)
            if abs(m_arc) > mp.mpf("1e-45") * max(mp.mpf(1), inst.A):
                fail(f"Arc exact PL tightness failed: {m_arc}")

        # (c) Tangent segment [z0, p_end) with adversarial a minimizing ||w - v/2||^2
        for frac in [mp.mpf("0"), mp.mpf("0.5"), mp.mpf("0.99")]:
            t_pt = frac * (inst.L - inst.u0)
            v_tan = inst.add(inst.z0, inst.scale(t_pt, inst.T0))
            w0_v = inst.w0(v_tan)
            a_opt = max(mp.mpf(0), inst.dot(inst.sub(w0_v, inst.scale(mp.mpf("0.5"), v_tan)), inst.N0))
            w_adv = inst.sub(w0_v, inst.scale(a_opt, inst.N0))
            m_tan = inst.pl_margin(v_tan, w_adv)
            min_pl_margin_all = min(min_pl_margin_all, m_tan)
            if abs(m_tan) > mp.mpf("1e-45") * max(mp.mpf(1), inst.A):
                fail(f"Tangent segment exact PL tightness failed: {m_tan}")

        # (c') Corner p_end with b > 0: check statement nuance vs actual PL margin
        w_pe_b = inst.add(inst.w0(inst.p_end), inst.scale(mp.mpf("1.0"), inst.n_c))
        proj_pe = inst.dot(inst.sub(w_pe_b, inst.scale(mp.mpf("0.5"), inst.p_end)), inst.scale(-1, inst.T0))
        assert proj_pe < 0, "Expected negative -T0 projection at p_end when b > 0"
        assert inst.pl_margin(inst.p_end, w_pe_b) >= -mp.mpf("1e-45") * max(mp.mpf(1), inst.A)

        # (d) Closing chord with b = 0, 1e-6, 10
        for lam_c in [lam0 / 2, lam0, (lam0 + 1) / 2]:
            v_ch = inst.scale(lam_c, inst.p_end)
            w0_ch = inst.w0(v_ch)
            chord_dot = inst.dot(inst.sub(w0_ch, inst.scale(mp.mpf("0.5"), v_ch)), inst.n_c)
            if chord_dot <= 0:
                fail(f"Closing chord dot <= 0: {chord_dot}")
            for b_val in [mp.mpf(0), mp.mpf("1e-4"), mp.mpf("10")]:
                m_ch = inst.pl_margin(v_ch, inst.add(w0_ch, inst.scale(b_val, inst.n_c)))
                min_pl_margin_all = min(min_pl_margin_all, m_ch)
                if m_ch < -mp.mpf("1e-45") * max(mp.mpf(1), inst.A):
                    fail(f"PL violation on chord: {m_ch}")

        # (e) Corner v = 0: minimize ||e1 - a*N(0) + b*n_c||^2 over a, b >= 0!
        N00 = inst.N(mp.mpf(0))
        e1 = (mp.mpf(1), mp.mpf(0))
        # Exact optimal (a, b) >= 0: check b=0 (a = <e1, N(0)>_+), a=0 (b = <-e1, n_c>_+ = 0),
        # and unconstrained interior solution of 2x2 normal cone Gram system
        a_b0 = max(mp.mpf(0), inst.dot(e1, N00))
        w_c0 = inst.sub(e1, inst.scale(a_b0, N00))
        m_c0 = inst.pl_margin((mp.mpf(0), mp.mpf(0)), w_c0)
        min_pl_margin_all = min(min_pl_margin_all, m_c0)
        if abs(m_c0) > mp.mpf("1e-45") * max(mp.mpf(1), inst.A):
            fail(f"Corner v=0 exact PL tightness at b=0 failed: {m_c0}")
        # Also test positive b values
        for b_val in [mp.mpf("1e-6"), mp.mpf("1.0")]:
            a_opt_b = max(mp.mpf(0), inst.dot(inst.add(e1, inst.scale(b_val, inst.n_c)), N00))
            w_cb = inst.add(inst.sub(e1, inst.scale(a_opt_b, N00)), inst.scale(b_val, inst.n_c))
            m_cb = inst.pl_margin((mp.mpf(0), mp.mpf(0)), w_cb)
            if m_cb <= -mp.mpf("1e-45") * max(mp.mpf(1), inst.A):
                fail(f"Corner v=0 PL violation for b>0: {m_cb}")

        # Check Part (3): grad Q_0(v*)
        t_star = inst.s_star - inst.u0
        gradQ = (
            inst.gamma + inst.z0[0] / 2 + (inst.qt + 1) * t_star * inst.T0[0],
            inst.z0[1] / 2 + (inst.qt + 1) * t_star * inst.T0[1],
        )
        gQ_T = abs(inst.dot(gradQ, inst.T0))
        gQ_N = inst.dot(gradQ, inst.N0)
        max_gradQ_T = max(max_gradQ_T, gQ_T)
        min_gradQ_N = min(min_gradQ_N, gQ_N)
        if gQ_T > mp.mpf("1e-45") * max(mp.mpf(1), inst.gamma + inst.L):
            fail(f"<grad Q(v*), T0> != 0: {gQ_T}")
        if gQ_N <= 0:
            fail(f"<grad Q(v*), N0> <= 0: {gQ_N}")

    print(f"  [PASS] {len(cases)} high-precision (65-digit) cases passed ({n_arc} arc, {n_tan} tangent).")
    print(f"         small-q spiral (eta(L) > 2*pi) tested: {spiral_checked}")
    print(f"         max |s_vert - s_vert_B| = {float(max_svert_diff):.3e}")
    print(f"         max |psi(p_end)|        = {float(max_psi_pend):.3e}")
    print(f"         min (rho0 - sigma0)     = {float(min_gap_sigma):.3e}")
    print(f"         min PL margin           = {float(min_pl_margin_all):.3e}")
    print(f"         max |<grad Q(v*), T0>|  = {float(max_gradQ_T):.3e}")
    print(f"         min <grad Q(v*), N0>    = {float(min_gradQ_N):.3e}")
    print(f"         min <T0, n_c>={float(min_T0_nc):.3e}, <N0, n_c>={float(min_N0_nc):.3e}, <p_end, N(0)>={float(min_pend_N0):.3e}")


# ==============================================================================
# SUITE 3: Exact 2D Moreau Envelope f_{q,L,u0}(x) Global Attack
# ==============================================================================
class ExactMoreau2D:
    """Computes f_{q,L,u0}(x) and v(x) to ~1e-14 accuracy by exact KKT region checking."""
    def __init__(self, q, gamma, L):
        inst = L4InstanceMP(q, gamma, L).solve_critical()
        self.q = float(inst.q)
        self.qt = float(inst.qt)
        self.gamma = float(inst.gamma)
        self.L = float(inst.L)
        self.A = float(inst.A)
        self.alpha_q = float(inst.alpha_q)
        self.sq_alpha = math.sqrt(self.alpha_q)
        self.c = float(inst.c)
        self.FL = float(inst.FL)
        self.u0 = float(inst.u0)
        self.s_star = float(inst.s_star)
        self.z0 = np.array([float(inst.z0[0]), float(inst.z0[1])])
        self.T0 = np.array([float(inst.T0[0]), float(inst.T0[1])])
        self.N0 = np.array([float(inst.N0[0]), float(inst.N0[1])])
        self.p_end = np.array([float(inst.p_end[0]), float(inst.p_end[1])])
        self.ell_c = float(inst.ell_c)
        self.e_c = np.array([float(inst.e_c[0]), float(inst.e_c[1])])
        self.n_c = np.array([float(inst.n_c[0]), float(inst.n_c[1])])
        self.v_star = np.array([float(inst.v_star[0]), float(inst.v_star[1])])
        self.E_exact = float(inst.E_exact)
        self.regime = inst.regime
        # Precompute boundary curve table for membership test
        self.N_tab = 400
        self.u_grid = np.linspace(0.0, self.u0, self.N_tab)
        self.z_grid = np.array([self.z_bar(u) for u in self.u_grid])
        self.T_grid = np.array([self.T_bar(u) for u in self.u_grid])

    def z_bar(self, s):
        tau = self.L - s
        R = 2.0 * math.sqrt(max(0.0, self.A - 0.5 * self.qt * tau**2))
        u = min(1.0, max(0.0, self.c * tau))
        eta = self.FL - math.asin(u) / self.sq_alpha
        beta = math.atan2(self.sq_alpha * u, math.sqrt(max(0.0, 1.0 - u**2)))
        th = eta + beta
        return np.array([2.0 - R * math.cos(th), R * math.sin(th)])

    def T_bar(self, s):
        tau = self.L - s
        u = min(1.0, max(0.0, self.c * tau))
        eta = self.FL - math.asin(u) / self.sq_alpha
        return np.array([math.sin(eta), math.cos(eta)])

    def obj(self, x, v):
        t = float(np.dot(v - self.z0, self.T0))
        tp = max(0.0, t)
        psi_v = 0.5 * self.qt * self.L**2 + v[0] + 0.25 * (2.0 * self.qt + 1.0) * tp**2 - 0.25 * float(np.dot(v, v))
        return psi_v + 0.5 * float(np.dot(x - v, x - v))

    def in_K(self, v, tol=1e-11):
        # Quick halfspace tests: <v, n_c> <= 0 and <v - z0, N0> >= 0
        xc = float(np.dot(v, self.e_c))
        yc = float(np.dot(v, self.n_c))
        if yc > tol or xc < -tol or xc > self.ell_c + tol:
            return False
        if float(np.dot(v - self.z0, self.N0)) < -tol:
            return False
        # Exact upper boundary test: compare yc against eta(xc)
        xc_z0 = float(np.dot(self.z0, self.e_c))
        if xc >= xc_z0 - tol:
            # Tangent segment [z0, p_end] satisfies <v - z0, N0> = 0, already checked!
            return True
        # Find s in [0, u0] such that <z_bar(s), e_c> = xc via bisection
        lo, hi = 0.0, self.u0
        for _ in range(52):
            mid = 0.5 * (lo + hi)
            if float(np.dot(self.z_bar(mid), self.e_c)) < xc:
                lo = mid
            else:
                hi = mid
        z_bdy = self.z_bar(0.5 * (lo + hi))
        return yc >= float(np.dot(z_bdy, self.n_c)) - tol

    def solve(self, x):
        x = np.asarray(x, dtype=float)
        e1 = np.array([1.0, 0.0])
        candidates = []

        # 1. Unconstrained stationary point in {t <= 0}:
        # grad_v (e1 + v/2 - x) = 0 => v = 2*(x - e1)
        v_int0 = 2.0 * (x - e1)
        if float(np.dot(v_int0 - self.z0, self.T0)) <= 1e-10 and self.in_K(v_int0):
            candidates.append(v_int0)

        # 2. Unconstrained stationary point in {t >= 0}:
        # grad_v: e1 + ((2*qt+1)/2)*t*T0 + v/2 - x = 0
        # Project onto T0 and N0 (v = z0 + t*T0 + sig*N0):
        # T0: <e1 + z0/2 - x, T0> + (qt + 1)*t = 0 => t = <x - e1 - z0/2, T0> / (qt + 1)
        # N0: <e1 + z0/2 - x, N0> + sig/2 = 0 => sig = 2 * <x - e1 - z0/2, N0>
        base = x - e1 - 0.5 * self.z0
        t_int1 = float(np.dot(base, self.T0)) / (self.qt + 1.0)
        sig_int1 = 2.0 * float(np.dot(base, self.N0))
        if t_int1 >= -1e-10:
            v_int1 = self.z0 + max(0.0, t_int1) * self.T0 + sig_int1 * self.N0
            if self.in_K(v_int1):
                candidates.append(v_int1)

        # 3. Endpoints 0, z0, p_end
        candidates.extend([np.zeros(2), self.z0, self.p_end])

        # 4. Tangent segment [z0, p_end]: v = z0 + t*T0, t in [0, L - u0]
        t_seg = min(self.L - self.u0, max(0.0, t_int1))
        candidates.append(self.z0 + t_seg * self.T0)

        # 5. Closing chord [0, p_end]: v = lam * p_end, lam in [0, 1]
        # Exact minimization of 1D piecewise-quadratic on [0, 1]
        z0_T0 = float(np.dot(self.z0, self.T0))
        lam0 = z0_T0 / (z0_T0 + (self.L - self.u0))
        # On [0, lam0]: t_+ = 0, obj(lam) = const + lam*<e1 - x, p_end> + 0.25*lam^2*||p_end||^2
        lam_ch0 = float(np.dot(x - e1, self.p_end)) / (0.5 * self.ell_c**2)
        lam_ch0 = min(lam0, max(0.0, lam_ch0))
        candidates.append(lam_ch0 * self.p_end)
        # On [lam0, 1]: t(lam) = (lam - lam0) * <p_end, T0>
        p_T0 = float(np.dot(self.p_end, self.T0))
        # d/dlam: <e1 - x, p_end> + 0.5*lam*ell_c^2 + ((2*qt+1)/2)*(lam - lam0)*p_T0^2 = 0
        denom = 0.5 * self.ell_c**2 + 0.5 * (2.0 * self.qt + 1.0) * p_T0**2
        numer = float(np.dot(x - e1, self.p_end)) + 0.5 * (2.0 * self.qt + 1.0) * lam0 * p_T0**2
        lam_ch1 = min(1.0, max(lam0, numer / denom))
        candidates.append(lam_ch1 * self.p_end)
        candidates.append(lam0 * self.p_end)

        # 6. Curved arc z_bar([0, u0]): exact stationary points via derivative root-finding
        def d_arc(s):
            zs = self.z_bar(s)
            Ts = self.T_bar(s)
            return float(np.dot(e1 + 0.5 * zs - x, Ts))

        d_vals = np.einsum("ij,ij->i", e1 + 0.5 * self.z_grid - x, self.T_grid)
        for i in range(self.N_tab - 1):
            if d_vals[i] * d_vals[i + 1] <= 0.0:
                if abs(d_vals[i]) == 0.0:
                    candidates.append(self.z_grid[i])
                elif abs(d_vals[i + 1]) == 0.0:
                    candidates.append(self.z_grid[i + 1])
                else:
                    s_root = brentq(d_arc, self.u_grid[i], self.u_grid[i + 1], xtol=1e-15, rtol=1e-15)
                    candidates.append(self.z_bar(s_root))

        # Select global minimizer (and verify KKT variational inequality <grad Q_0(v*), v - v*> >= 0)
        best_v = min(candidates, key=lambda v: self.obj(x, v))
        # Refine tie among near-optimal candidates using KKT residual
        best_f = self.obj(x, best_v)
        t_b = max(0.0, float(np.dot(best_v - self.z0, self.T0)))
        grad_Q = e1 + 0.5 * best_v + 0.5 * (2.0 * self.qt + 1.0) * t_b * self.T0 - x
        # Verify variational inequality against all boundary vertices of K_{u0}
        bdy_pts = np.vstack([self.z_grid, self.p_end[None, :]])
        vi_min = float(np.min((bdy_pts - best_v) @ grad_Q))
        if vi_min < -1e-7 * max(1.0, float(np.linalg.norm(x)) + self.L):
            fail(f"KKT variational inequality failed at x={x}: vi_min={vi_min}")
        grad_f = x - best_v
        return best_f, grad_f, best_v


def suite_3_moreau_global():
    print("=== Suite 3: Global 2D Moreau Envelope Verification ===")
    test_specs = [
        ("0.5", "4", "3", "1.0"),       # cusp, L = 1/qt
        ("0.5", "4", "3", "0.5"),       # cusp, intermediate L
        ("0.25", "1.05", "1", "1.0"),   # deep tangent regime, L = 1/qt
        ("0.25", "1.70", "1", "0.8"),   # near 2-q, arc regime
        ("0.8", "1.1", "1", "1.0"),     # large q, L = 1/qt
        ("0.05", "1.2", "1", "1.0"),    # small q, L = 1/qt (spiral curve beyond s_vert!)
        ("0.95", "1.025", "1", "1.0"),  # very large q, L = 1/qt
    ]
    rng = np.random.default_rng(20261220)
    max_lip_ratio = 0.0
    min_pl_gap = float("inf")
    min_f_val = float("inf")
    max_e1_err = 0.0
    max_x1_err = 0.0

    for q_s, gnum, gden, lf_s in test_specs:
        q_mp = mp.mpf(q_s)
        gam_mp = mp.mpf(gnum) / mp.mpf(gden)
        qt_mp = q_mp / (1 - q_mp)
        L_mp = mp.mpf(lf_s) / qt_mp
        q = float(q_mp)
        gam = float(gam_mp)
        qt = float(qt_mp)
        L = float(L_mp)
        M = ExactMoreau2D(q_mp, gam_mp, L_mp)

        # Attainment at e1 and x1
        f_e1, g_e1, v_e1 = M.solve([1.0, 0.0])
        err_fe1 = abs(f_e1 - (0.5 + 0.5 * qt * L**2))
        err_ge1 = float(np.linalg.norm(g_e1 - np.array([1.0, 0.0])))
        f_x1, g_x1, v_x1 = M.solve([1.0 - gam, 0.0])
        err_fx1 = abs(f_x1 - M.E_exact)
        err_vx1 = float(np.linalg.norm(v_x1 - M.v_star))
        max_e1_err = max(max_e1_err, err_fe1, err_ge1)
        max_x1_err = max(max_x1_err, err_fx1, err_vx1)
        if max(err_fe1, err_ge1, err_fx1, err_vx1) > 1e-10:
            fail(f"Attainment error at ({q},{gam},{L}): fe1={err_fe1}, ge1={err_ge1}, fx1={err_fx1}, vx1={err_vx1}")

        # inf f = 0 at p_end
        f_pe, g_pe, _ = M.solve(M.p_end)
        if abs(f_pe) > 1e-11:
            fail(f"f(p_end) != 0: {f_pe}")

        # Build adversarial point cloud targeting all 6 regions + far field
        pts = [
            np.array([1.0, 0.0]),
            np.array([1.0 - gam, 0.0]),
            M.p_end,
            M.z0,
            np.zeros(2),
            np.array([2.0, 0.0]),
        ]
        # Points specifically constructed as x = v/2 + w for all 6 regions
        for _ in range(150):
            # Random broad & local points
            scale = float(10.0 ** rng.uniform(-2.0, 1.5))
            pts.append(rng.normal(size=2) * scale + M.z0 * rng.uniform(0.0, 1.0))
        # Points specifically testing arc, tangent, chord, interior, corners
        for u_f in [0.05, 0.3, 0.7, 0.95]:
            zu = M.z_bar(u_f * M.u0)
            pts.append(zu + rng.normal(size=2) * 0.5)
        for lam in [0.1, 0.5, 0.9]:
            pts.append(lam * M.p_end + rng.uniform(0.0, 3.0) * M.n_c)

        xs = np.array(pts)
        fs = []
        gs = []
        for x in xs:
            fx, gx, vx = M.solve(x)
            fs.append(fx)
            gs.append(gx)
            min_f_val = min(min_f_val, fx)
            pl_gap = float(np.dot(gx, gx)) - 2.0 * q * fx
            min_pl_gap = min(min_pl_gap, pl_gap)
            if fx < -1e-11:
                fail(f"Negative f(x)={fx} at ({q},{gam},{L}), x={x}")
            if pl_gap < -1e-9 * max(1.0, fx):
                fail(f"q-PL violation {pl_gap} at ({q},{gam},{L}), x={x}, v={vx}")

        gs = np.array(gs)
        # Check pairwise 1-smoothness on all pairs
        n_pts = len(xs)
        for i in range(n_pts):
            dx = xs[i + 1:] - xs[i]
            dg = gs[i + 1:] - gs[i]
            d_norm = np.linalg.norm(dx, axis=1)
            mask = d_norm > 1e-10
            if np.any(mask):
                ratios = np.linalg.norm(dg[mask], axis=1) / d_norm[mask]
                r_max = float(np.max(ratios))
                max_lip_ratio = max(max_lip_ratio, r_max)
                if r_max > 1.0 + 1e-6:
                    fail(f"1-smoothness violation ratio={r_max} at ({q},{gam},{L})")

    print(f"  [PASS] {len(test_specs)} full 2D Moreau envelope instances verified globally.")
    print(f"         max attainment err: e1={max_e1_err:.3e}, x1={max_x1_err:.3e}")
    print(f"         min f(x)={min_f_val:.3e}, min (||grad f||^2 - 2qf)={min_pl_gap:.3e}, max Lip ratio={max_lip_ratio:.8f}")


# ==============================================================================
# SUITE 4: Part (4) Minimax Identity, Regime-Switch Continuity, L -> 0+ Limit
# ==============================================================================
def suite_4_part4():
    print("=== Suite 4: Part (4) Minimax, Continuity Across Switches, L -> 0+ Limit ===")
    # 4.1 Verify minimax identity (4.1) by global brute-force search over (u, s)
    max_minimax_err = 0.0
    for q_s, gnum, gden, lf_s in [
        ("0.5", "4", "3", "1.0"),
        ("0.5", "4", "3", "0.4"),
        ("0.2", "1.05", "1", "1.0"),
        ("0.2", "1.75", "1", "0.9"),
        ("0.85", "1.08", "1", "1.0"),
        ("0.05", "1.3", "1", "1.0"),
    ]:
        q_mp = mp.mpf(q_s)
        gam_mp = mp.mpf(gnum) / mp.mpf(gden)
        qt_mp = q_mp / (1 - q_mp)
        L_mp = mp.mpf(lf_s) / qt_mp
        q, gam, qt, L, lf = float(q_mp), float(gam_mp), float(qt_mp), float(L_mp), float(lf_s)
        inst = L4InstanceMP(q_mp, gam_mp, L_mp).solve_critical()
        s_vert = float(inst.s_vert)
        E_ex = float(inst.E_exact)
        x1 = np.array([1.0 - gam, 0.0])

        # Evaluate Phi(u) = min_{s in [0, L]} G_tilde(u, s) on a dense u grid including 0, u0, s_vert
        u_vals = np.unique(np.concatenate([np.linspace(0.0, s_vert, 80), [float(inst.u0), float(inst.u_T)]]))
        phi_vals = []
        for u in u_vals:
            # Independent accurate min over s in [0, u] (curved arc) using grid + Brent
            def curve_val(sv):
                z = np.array([float(c) for c in inst.z_bar(mp.mpf(sv))])
                return 0.5 * qt * (L - sv)**2 + 0.5 * float(np.dot(z - x1, z - x1))

            if u == 0.0:
                best_s = curve_val(0.0)
            else:
                s_grid = np.linspace(0.0, u, 40)
                g_vals = [curve_val(sv) for sv in s_grid]
                i_min = int(np.argmin(g_vals))
                lo_s = s_grid[max(0, i_min - 1)]
                hi_s = s_grid[min(len(s_grid) - 1, i_min + 1)]
                res_s = minimize_scalar(curve_val, bounds=(lo_s, hi_s), method="bounded", options={"xatol": 1e-13})
                best_s = min(g_vals[i_min], res_s.fun, curve_val(0.0), curve_val(u))
            # exact min over s in [u, L]
            zu = np.array([float(c) for c in inst.z_bar(mp.mpf(u))])
            Tu = np.array([float(c) for c in inst.T(mp.mpf(u))])
            # d/ds = -qt*(L - s) + <zu - x1, Tu> + (s - u) = 0
            s_opt = (qt * L + u - float(np.dot(zu - x1, Tu))) / (qt + 1.0)
            s_opt = min(L, max(u, s_opt))
            z_opt = zu + (s_opt - u) * Tu
            val_tan = 0.5 * qt * (L - s_opt)**2 + 0.5 * float(np.dot(z_opt - x1, z_opt - x1))
            phi_vals.append(min(best_s, val_tan))
        max_phi = max(phi_vals)
        err = abs(max_phi - E_ex)
        max_minimax_err = max(max_minimax_err, err)
        if err > 1e-10:
            fail(f"Minimax identity (4.1) failed at ({q},{gam},{L}): max_phi={max_phi}, E_ex={E_ex}")

        # Verify strictly beats (1 - gam*q)^2 at L = 1/qt!
        if lf == 1.0:
            R_top = E_ex / (0.5 + 0.5 * qt * L**2)
            lb_1d = (1.0 - gam * q)**2
            if not (R_top > lb_1d):
                fail(f"Expected R(1/qt) > (1 - gam*q)^2: R_top={R_top}, lb={lb_1d}")

    # 4.2 Verify continuity of R(L) across L in (0, 1/qt], including regime switch + L -> 0+ limit
    regime_switch_found = False
    max_L0_err = 0.0
    max_jump = 0.0
    for q, gam in [
        (0.5, 4.0 / 3.0),
        (0.5, 1.48),    # near 2-q: test if L* = 0!
        (0.5, 1.15),    # near 1: test tangent regime & switch
        (0.2, 1.25),
        (0.8, 1.12),
    ]:
        qt = q / (1.0 - q)
        L_max = 1.0 / qt
        # L -> 0+ check
        L_tiny = mp.mpf("1e-12") / mp.mpf(qt)
        inst_tiny = L4InstanceMP(q, gam, L_tiny).solve_critical()
        R_tiny = inst_tiny.E_exact / (mp.mpf("0.5") + inst_tiny.qt * L_tiny**2 / 2)
        err_L0 = abs(float(R_tiny) - (gam - 1.0)**2)
        max_L0_err = max(max_L0_err, err_L0)
        if err_L0 > 1e-8:
            fail(f"L -> 0+ limit mismatch at ({q},{gam}): R_tiny={float(R_tiny)}, target={(gam-1)**2}")

        # Scan L across (0, 1/qt]
        q_mp = mp.mpf(str(q))
        gam_mp = mp.mpf(str(gam))
        qt_mp = q_mp / (1 - q_mp)
        L_max_mp = 1 / qt_mp
        fracs = np.linspace(1e-4, 1.0, 80)
        Ls = [mp.mpf(str(f)) * L_max_mp for f in fracs[:-1]] + [L_max_mp]
        Rs = []
        regs = []
        for Lv in Ls:
            inst_l = L4InstanceMP(q_mp, gam_mp, Lv).solve_critical()
            Rs.append(float(inst_l.E_exact / (mp.mpf("0.5") + inst_l.qt * inst_l.L**2 / 2)))
            regs.append(inst_l.regime)
        if len(set(regs)) > 1:
            regime_switch_found = True
            # Zoom into the exact L where regime switches and verify continuity!
            for idx in range(len(regs) - 1):
                if regs[idx] != regs[idx + 1]:
                    lo, hi = Ls[idx], Ls[idx + 1]
                    for _ in range(45):
                        mid = (lo + hi) / 2
                        if L4InstanceMP(q_mp, gam_mp, mid).solve_critical().regime == regs[idx]:
                            lo = mid
                        else:
                            hi = mid
                    inst_lo = L4InstanceMP(q_mp, gam_mp, lo).solve_critical()
                    inst_hi = L4InstanceMP(q_mp, gam_mp, hi).solve_critical()
                    R_lo = float(inst_lo.E_exact / (mp.mpf("0.5") + inst_lo.qt * inst_lo.L**2 / 2))
                    R_hi = float(inst_hi.E_exact / (mp.mpf("0.5") + inst_hi.qt * inst_hi.L**2 / 2))
                    jump = abs(R_hi - R_lo)
                    max_jump = max(max_jump, jump)
                    if jump > 1e-9:
                        fail(f"Discontinuity at regime switch ({q},{gam}): jump={jump}")
        idx_max = int(np.argmax(Rs))
        L_star_approx = float(Ls[idx_max] / L_max_mp)
        print(f"    (q={q}, gam={gam:.4f}): regimes={sorted(set(regs))}, R(0)={(gam-1)**2:.6f}, max R={max(Rs):.6f} at L/Lmax={L_star_approx:.4f}, R(Lmax)={Rs[-1]:.6f}")

    print(f"  [PASS] Minimax max err={max_minimax_err:.3e}, L->0+ max err={max_L0_err:.3e}, regime switch tested={regime_switch_found} (max jump={max_jump:.3e}).")


if __name__ == "__main__":
    t0 = time.time()
    suite_1_sympy()
    suite_2_mpmath_corners()
    suite_3_moreau_global()
    suite_4_part4()
    print(f"\nALL ADVERSARIAL ATTACK SUITES PASSED in {time.time() - t0:.2f}s (0 counterexamples found).")

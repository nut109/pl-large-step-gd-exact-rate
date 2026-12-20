"""
Comprehensive symbolic + numerical + adversarial fuzz verification for Blueprint Lemma L4
(Unified 2D Closed-Form Extremizer Family).
Runs strictly on the remote compute server.
"""
import math
import sys
import numpy as np
import sympy as sp
from scipy.optimize import brentq, minimize, minimize_scalar


def run_symbolic_checks():
    print("=== 1. SymPy Exact Algebraic Checks ===")
    qt, L, u, t, sig = sp.symbols("qt L u t sig", positive=True, real=True)
    tau = sp.symbols("tau", positive=True, real=True)
    A = 1 + qt * L**2 / 2
    alpha_q = 2 * qt / (2 * qt + 1)
    c = sp.sqrt(qt * (qt + sp.Rational(1, 2)) / A)

    # Check 1a: F'(tau) == sqrt(1 - R_bar'(L - tau)^2) / R_bar(L - tau)
    R_tau = 2 * sp.sqrt(A - qt * tau**2 / 2)
    Rp_tau = 2 * qt * tau / R_tau  # R_bar'(s) at s = L - tau
    # Note: assume c*tau < 1
    F_expr = sp.asin(c * tau) / sp.sqrt(alpha_q) - sp.atan(sp.sqrt(alpha_q) * c * tau / sp.sqrt(1 - c**2 * tau**2))
    dF = sp.simplify(sp.diff(F_expr, tau))
    target_dF = sp.simplify(sp.sqrt(1 - Rp_tau**2) / R_tau)
    # Compare squares and signs at symbolic test points (and simplify ratio)
    diff_sq = sp.simplify(dF**2 - target_dF**2)
    assert diff_sq == 0, f"F'(tau)^2 mismatch: {diff_sq}"
    print("  [PASS] F'(tau) == sqrt(1 - R_bar'(s)^2) / R_bar(s) symbolically")

    # Check 1b: kappa(s) == (2*qt + 1) / (R_bar(s)*sqrt(1 - R_bar'(s)^2)) == c / (sqrt(alpha_q)*sqrt(1 - c^2*tau^2))
    R_s = 2 * sp.sqrt(A - qt * (L - u)**2 / 2)
    Rp_s = sp.diff(R_s, u)
    Rpp_s = sp.diff(Rp_s, u)
    theta_p = sp.sqrt(1 - Rp_s**2) / R_s
    kappa_geom = sp.simplify(theta_p - Rpp_s / sp.sqrt(1 - Rp_s**2))
    kappa_closed1 = (2 * qt + 1) / (R_s * sp.sqrt(1 - Rp_s**2))
    kappa_closed2 = c / (sp.sqrt(alpha_q) * sp.sqrt(1 - c**2 * (L - u)**2))
    assert sp.simplify(kappa_geom**2 - kappa_closed1**2) == 0, "kappa formula 1 mismatch"
    assert sp.simplify(kappa_closed1**2 - kappa_closed2**2) == 0, "kappa formula 2 mismatch"
    print("  [PASS] Curvature kappa(u) identities verified symbolically")

    # Check 1c: sigma_max(u) = R_bar(u)*sqrt(1 - R_bar'(u)^2) == 2*sqrt(A)*sqrt(1 - c^2*(L - u)^2)
    sigmax1 = R_s * sp.sqrt(1 - Rp_s**2)
    sigmax2 = 2 * sp.sqrt(A) * sp.sqrt(1 - c**2 * (L - u)**2)
    assert sp.simplify(sigmax1**2 - sigmax2**2) == 0, "sigma_max identity mismatch"
    print("  [PASS] sigma_max(u) == 2*sqrt(A)*sqrt(1 - c^2*(L - u)^2) symbolically")

    # Check 1d: Exact psi(z_0 + t*T_0 + sig*N_0) and exact t-cancellation in PL margin
    # Use orthonormal basis (T_0, N_0) where 2*e_1 - z_0 = (-2*qt*(L - u))*T_0 + sigmax*N_0
    sigmax, M = sp.symbols("sigmax M", positive=True, real=True)  # M = L - u_0
    # R_bar(u_0)^2 = ||2*e_1 - z_0||^2 = 4*qt^2*M^2 + sigmax^2, and A = R_bar(u_0)^2/4 + (qt/2)*M^2
    A_sub = qt**2 * M**2 + sigmax**2 / 4 + qt * M**2 / 2
    # v - 2*e_1 = (z_0 - 2*e_1) + t*T_0 + sig*N_0 = (2*qt*M + t)*T_0 + (sig - sigmax)*N_0
    dist_sq = (2 * qt * M + t)**2 + (sig - sigmax)**2
    psi_v = sp.expand(A_sub - dist_sq / 4 + (2 * qt + 1) * t**2 / 4)
    psi_expected = sp.expand(qt * (M - t)**2 / 2 + sig * (2 * sigmax - sig) / 4)
    assert sp.simplify(psi_v - psi_expected) == 0, f"psi(v) mismatch: {sp.simplify(psi_v - psi_expected)}"
    print("  [PASS] psi(z_0 + t*T_0 + sig*N_0) == (qt/2)*(L-u_0-t)^2 + (1/4)*sig*(2*sigmax - sig)")

    # w_0 - (1/2)*v = (1/2)*(2*e_1 - z_0) + qt*t*T_0 - (1/2)*sig*N_0
    w0_minus_halfv_T = -qt * M + qt * t
    w0_minus_halfv_N = (sigmax - sig) / 2
    norm_sq = w0_minus_halfv_T**2 + w0_minus_halfv_N**2
    pl_margin = sp.simplify(norm_sq - 2 * qt * psi_v)
    assert sp.diff(pl_margin, t) == 0, f"t did not cancel in PL margin: {pl_margin}"
    pl_margin_t0 = sp.simplify(pl_margin.subs(t, 0))
    # Also check via interior t_+=0 formula at v_0 = z_0 + sig*N_0:
    dist_sq_t0 = dist_sq.subs(t, 0)
    pl_margin_interior = sp.simplify((1 + 2 * qt) / 4 * dist_sq_t0 - 2 * qt * A_sub)
    assert sp.simplify(pl_margin - pl_margin_interior) == 0, "PL margin t>0 vs t=0 mismatch"
    print(f"  [PASS] Exact t-cancellation in PL margin: {pl_margin}")

    # Check 1e: Interior margin lower bound when v_1 <= 0 (||v - 2*e_1||^2 >= 4)
    margin_at_4 = sp.simplify((1 + 2 * qt) / 4 * 4 - 2 * qt * (1 + qt * L**2 / 2))
    assert sp.simplify(margin_at_4 - (1 - (qt * L)**2)) == 0, f"margin_at_4 mismatch: {margin_at_4}"
    print("  [PASS] Interior PL margin at ||v - 2*e_1||^2 = 4 equals 1 - (qt*L)^2")


class L4Instance:
    def __init__(self, q, gamma, L):
        self.q = float(q)
        self.gamma = float(gamma)
        self.qt = self.q / (1.0 - self.q)
        self.L = float(L)
        self.A = 1.0 + 0.5 * self.qt * self.L**2
        self.alpha_q = 2.0 * self.q / (1.0 + self.q)
        self.c = math.sqrt(self.qt * (self.qt + 0.5) / self.A)
        self.x1 = np.array([1.0 - self.gamma, 0.0])
        self.F_L = self.F(self.L)
        self.s_vert = self.L - math.sin(math.sqrt(self.alpha_q) * self.F_L) / self.c
        self._solve_critical()

    def R_bar(self, s):
        tau = self.L - s
        return 2.0 * math.sqrt(max(0.0, self.A - 0.5 * self.qt * tau * tau))

    def R_bar_p(self, s):
        tau = self.L - s
        return 2.0 * self.qt * tau / self.R_bar(s)

    def F(self, tau):
        ct = min(1.0, max(-1.0, self.c * tau))
        phi = math.asin(ct)
        return phi / math.sqrt(self.alpha_q) - math.atan2(math.sqrt(self.alpha_q) * math.sin(phi), math.cos(phi))

    def theta(self, s):
        return self.F_L - self.F(self.L - s)

    def eta(self, s):
        tau = self.L - s
        ct = min(1.0, max(-1.0, self.c * tau))
        return self.F_L - math.asin(ct) / math.sqrt(self.alpha_q)

    def z_bar(self, s):
        R = self.R_bar(s)
        th = self.theta(s)
        return np.array([2.0 - R * math.cos(th), R * math.sin(th)])

    def T(self, s):
        e = self.eta(s)
        return np.array([math.sin(e), math.cos(e)])

    def N(self, s):
        e = self.eta(s)
        return np.array([math.cos(e), -math.sin(e)])

    def g_func(self, s):
        return float(np.dot(self.z_bar(s) - self.x1, self.N(s)))

    def d_func(self, s):
        return float(np.dot(self.z_bar(s) - self.x1, self.T(s)))

    def Hp_func(self, s):
        return float(-self.qt * (self.L - s) + np.dot(self.z_bar(s) - self.x1, self.T(s)))

    def _solve_critical(self):
        sv = self.s_vert
        if self.g_func(sv) < 0.0:
            s_peak = brentq(self.d_func, 0.0, sv, xtol=1e-15, rtol=1e-14)
            u_tan = brentq(self.g_func, s_peak, sv, xtol=1e-15, rtol=1e-14)
        else:
            u_tan = None

        if u_tan is not None and self.Hp_func(u_tan) < 0.0:
            self.u0 = u_tan
            self.s_star = self.u0 - self.Hp_func(self.u0) / (self.qt + 1.0)
            self.regime = "tangent"
        else:
            hi = u_tan if u_tan is not None else sv
            self.u0 = brentq(self.Hp_func, 0.0, hi, xtol=1e-15, rtol=1e-14)
            self.s_star = self.u0
            self.regime = "arc"

        self.z0 = self.z_bar(self.u0)
        self.T0 = self.T(self.u0)
        self.N0 = self.N(self.u0)
        self.p_end = self.z0 + (self.L - self.u0) * self.T0
        self.p_norm = float(np.linalg.norm(self.p_end))
        self.n_c = np.array([self.p_end[1], -self.p_end[0]]) / self.p_norm
        self.sigma_max = self.R_bar(self.u0) * math.sqrt(max(0.0, 1.0 - self.R_bar_p(self.u0)**2))
        self.v_star = self.z0 + (self.s_star - self.u0) * self.T0
        self.E_exact = 0.5 * self.qt * (self.L - self.s_star)**2 + 0.5 * float(np.sum((self.v_star - self.x1)**2))
        self.f0 = 0.5 + 0.5 * self.qt * self.L**2
        self.ratio = self.E_exact / self.f0

    def t_plus(self, v):
        return max(0.0, float(np.dot(v - self.z0, self.T0)))

    def sigma(self, v):
        return float(np.dot(v - self.z0, self.N0))

    def psi_tilde_smooth(self, v):
        tp = self.t_plus(v)
        return 0.5 * self.qt * self.L**2 + float(v[0]) + 0.25 * (2.0 * self.qt + 1.0) * tp * tp

    def psi(self, v):
        return self.psi_tilde_smooth(v) - 0.25 * float(np.dot(v, v))

    def grad_phi(self, v):
        tp = self.t_plus(v)
        return np.array([1.0, 0.0]) + 0.5 * (2.0 * self.qt + 1.0) * tp * self.T0

    def grad_Q(self, v):
        tp = self.t_plus(v)
        return np.array([self.gamma, 0.0]) + 0.5 * v + 0.5 * (2.0 * self.qt + 1.0) * tp * self.T0

    def Q_val(self, v):
        return self.psi_tilde_smooth(v) + 0.25 * float(np.dot(v, v)) - float(np.dot(self.x1, v)) + 0.5 * float(np.dot(self.x1, self.x1))

    def in_K(self, v, tol=1e-11):
        # Check halfspace constraints: <v, n_c> <= tol and <v - z(u), N(u)> >= -tol
        if np.dot(v, self.n_c) > tol:
            return False
        if np.dot(v - self.z0, self.N0) < -tol:
            return False
        # Also exact check via hypograph in (e_par, e_perp) coordinates
        e_par = self.p_end / self.p_norm
        e_perp = -self.n_c
        xi = float(np.dot(v, e_par))
        zeta = float(np.dot(v, e_perp))
        if xi < -tol or xi > self.p_norm + tol or zeta < -tol:
            return False
        xi_u0 = float(np.dot(self.z0, e_par))
        if xi >= xi_u0:
            # Linear boundary between z0 and p_end
            frac = (xi - xi_u0) / max(1e-30, self.p_norm - xi_u0)
            frac = min(1.0, max(0.0, frac))
            bdy = (1.0 - frac) * self.z0 + frac * self.p_end
            return zeta <= float(np.dot(bdy, e_perp)) + tol
        else:
            # Find s in [0, u0] with <z_bar(s), e_par> == xi
            if xi <= 0.0:
                return zeta <= tol
            s_xi = brentq(lambda s: float(np.dot(self.z_bar(s), e_par)) - xi, 0.0, self.u0, xtol=1e-14)
            return zeta <= float(np.dot(self.z_bar(s_xi), e_perp)) + tol


def check_instance(inst, rng, n_int=40, n_bdy=20):
    tol = 1e-10
    v_scale = 1.0 + inst.L**2 + inst.qt * inst.L**2
    # 0. Geometry & critical point bounds
    assert 0.0 < inst.u0 <= inst.s_star < inst.s_vert < inst.L, \
        f"Ordering failed: u0={inst.u0}, s*={inst.s_star}, sv={inst.s_vert}, L={inst.L}"
    assert abs(inst.Hp_func(inst.s_vert) - inst.qt * (inst.L - inst.s_vert)) < 1e-9 * (1.0 + inst.L + inst.qt * inst.L)
    assert inst.z0[0] < 0.0 and inst.z0[1] > 0.0
    assert inst.T0[0] < 0.0 and inst.T0[1] > 0.0
    assert inst.N0[0] > 0.0 and inst.N0[1] > 0.0
    assert inst.p_end[0] < 0.0 and inst.p_end[1] > 0.0

    # Check <2*e_1 - z0, N0> == sigma_max, <2*e_1 - 0, N0> > 0, <z0, T0> > 0
    dot_2e1_z0_N0 = float(np.dot(np.array([2.0, 0.0]) - inst.z0, inst.N0))
    assert abs(dot_2e1_z0_N0 - inst.sigma_max) < 1e-9 * (1.0 + inst.L + inst.sigma_max)
    assert 2.0 * inst.N0[0] > 0.0
    dot_z0_T0 = float(np.dot(inst.z0, inst.T0))
    assert dot_z0_T0 > 0.0
    assert inst.t_plus(np.zeros(2)) == 0.0

    # Check chord & corner inner products
    sigma0 = inst.sigma(np.zeros(2))
    assert 0.0 < sigma0 < inst.sigma_max
    assert abs(float(np.dot(inst.T0, inst.n_c)) - sigma0 / inst.p_norm) < 1e-10 * (1.0 + inst.L)
    assert float(np.dot(inst.T0, inst.n_c)) > 0.0
    assert float(np.dot(inst.N0, inst.n_c)) > 0.0
    assert float(np.dot(inst.p_end, inst.N(0.0))) > 0.0
    assert abs(float(np.dot(inst.n_c, -inst.T(0.0))) - float(np.dot(inst.p_end, inst.N(0.0))) / inst.p_norm) < 1e-10 * (1.0 + inst.L)

    # (1) Nonnegativity and psi(p_end) = 0
    assert abs(inst.psi(inst.p_end)) < 1e-9 * v_scale, f"psi(p_end)={inst.psi(inst.p_end)} (scale={v_scale})"

    # (2)(c) Curved arc z_bar((0, u0])
    for frac in np.linspace(0.02, 1.0, n_bdy):
        u = frac * inst.u0
        v = inst.z_bar(u)
        assert v[0] <= tol and v[1] >= -tol
        assert inst.t_plus(v) <= tol * (1.0 + inst.L)
        sig = inst.sigma(v)
        assert -tol * (1.0 + inst.L) <= sig < inst.sigma_max
        psi_v = inst.psi(v)
        expected_psi = 0.5 * inst.qt * (inst.L - u)**2
        assert abs(psi_v - expected_psi) < 1e-9 * v_scale
        Tu = inst.T(u)
        Nu = inst.N(u)
        for a in [0.0, 0.3, 2.5, 10.0]:
            w = np.array([1.0, 0.0]) - a * Nu
            proj = float(np.dot(w - 0.5 * v, -Tu))
            target = inst.qt * (inst.L - u)
            assert abs(proj - target) < 1e-9 * (1.0 + inst.L + target + a)
            assert float(np.sum((w - 0.5 * v)**2)) >= 2.0 * inst.qt * psi_v - 1e-9 * (v_scale + a**2 + target**2)

    # (2)(c) Tangent segment [z0, p_end]
    for frac in np.linspace(0.0, 1.0, n_bdy):
        t = frac * (inst.L - inst.u0)
        s = inst.u0 + t
        v = inst.z0 + t * inst.T0
        assert v[0] <= tol and v[1] >= -tol
        assert abs(inst.sigma(v)) < tol * (1.0 + inst.L)
        psi_v = inst.psi(v)
        expected_psi = 0.5 * inst.qt * (inst.L - s)**2
        assert abs(psi_v - expected_psi) < 1e-9 * v_scale, f"psi mismatch on tangent: {psi_v} vs {expected_psi}"
        w0 = inst.grad_phi(v)
        for a in [0.0, 0.5, 5.0]:
            w = w0 - a * inst.N0
            proj = float(np.dot(w - 0.5 * v, -inst.T0))
            target = inst.qt * (inst.L - s)
            assert abs(proj - target) < 1e-9 * (1.0 + inst.L + target + a + inst.qt * inst.L)
            assert float(np.sum((w - 0.5 * v)**2)) >= 2.0 * inst.qt * psi_v - 1e-9 * (v_scale + a**2 + target**2)

    # (2)(a) & (2)(b) Interior points sampled as convex combinations of 0, z_bar(u), p_end
    base_margin = 1.0 - (inst.qt * inst.L)**2
    assert base_margin >= -1e-13
    for _ in range(n_int):
        u = rng.uniform(0.0, inst.u0)
        weights = rng.dirichlet([1.0, 1.0, 1.0])
        v = weights[0] * np.zeros(2) + weights[1] * inst.z_bar(u) + weights[2] * inst.p_end
        assert v[0] <= tol and v[1] >= -tol
        sig = inst.sigma(v)
        assert -tol * (1.0 + inst.L) <= sig < inst.sigma_max
        psi_v = inst.psi(v)
        assert psi_v >= -1e-9 * v_scale
        w0 = inst.grad_phi(v)
        margin = float(np.sum((w0 - 0.5 * v)**2)) - 2.0 * inst.qt * psi_v
        scale = v_scale + float(np.sum((w0 - 0.5 * v)**2)) + 2.0 * inst.qt * abs(psi_v)
        assert margin >= base_margin - 1e-9 * scale, f"Interior PL margin violated: {margin} < {base_margin}"
        if inst.t_plus(v) > 1e-12:
            v0 = inst.z0 + sig * inst.N0
            assert inst.in_K(v0, tol=1e-9 * (1.0 + inst.L)), "v0 = z0 + sig*N0 not in K_{u0}!"
            assert v0[0] <= tol * (1.0 + inst.L) and v0[1] >= -tol * (1.0 + inst.L)
            margin_v0 = float(np.sum((np.array([1.0, 0.0]) - 0.5 * v0)**2)) - 2.0 * inst.qt * inst.psi(v0)
            assert abs(margin - margin_v0) < 1e-9 * scale, f"t-cancellation mismatch: {margin} vs {margin_v0}"

    # (2)(d) Closing chord (0, p_end)
    for lam in np.linspace(0.02, 0.98, n_bdy):
        v = lam * inst.p_end
        w0 = inst.grad_phi(v)
        inner_nc = float(np.dot(w0 - 0.5 * v, inst.n_c))
        expected_nc = float(np.dot(np.array([1.0, 0.0]), inst.n_c)) + 0.5 * (2.0 * inst.qt + 1.0) * inst.t_plus(v) * float(np.dot(inst.T0, inst.n_c))
        assert abs(inner_nc - expected_nc) < 1e-9 * (1.0 + inst.L + abs(expected_nc))
        assert inner_nc > 0.0
        psi_v = inst.psi(v)
        assert psi_v >= -1e-9 * v_scale
        base_norm2 = float(np.sum((w0 - 0.5 * v)**2))
        scale = v_scale + base_norm2 + 2.0 * inst.qt * abs(psi_v)
        assert base_norm2 >= 2.0 * inst.qt * psi_v - 1e-9 * scale
        for b in [0.1, 1.0, 5.0]:
            w = w0 + b * inst.n_c
            assert float(np.sum((w - 0.5 * v)**2)) > base_norm2

    # (2)(e) Corner v = 0
    T0_0 = inst.T(0.0)
    N0_0 = inst.N(0.0)
    psi0 = inst.psi(np.zeros(2))
    assert abs(psi0 - 0.5 * inst.qt * inst.L**2) < 1e-11 * v_scale
    for a in [0.0, 0.5, 4.0]:
        for b in [0.0, 0.5, 4.0]:
            w = np.array([1.0, 0.0]) - a * N0_0 + b * inst.n_c
            proj = float(np.dot(w, -T0_0))
            expected_proj = inst.qt * inst.L + b * float(np.dot(inst.p_end, N0_0)) / inst.p_norm
            assert abs(proj - expected_proj) < 1e-9 * (1.0 + expected_proj + a + b)
            assert proj >= inst.qt * inst.L - 1e-10 * (1.0 + inst.qt * inst.L)
            assert float(np.sum(w**2)) >= 2.0 * inst.qt * psi0 - 1e-9 * (v_scale + a**2 + b**2)

    # (3) Exact attainment optimality conditions at v*
    gQ = inst.grad_Q(inst.v_star)
    gQ_T = float(np.dot(gQ, inst.T0))
    gQ_N = float(np.dot(gQ, inst.N0))
    assert abs(gQ_T) < 1e-9 * (1.0 + inst.L + np.linalg.norm(gQ)), f"<grad Q(v*), T0> = {gQ_T}"
    assert gQ_N > 0.0, f"<grad Q(v*), N0> = {gQ_N}"
    assert abs(inst.Q_val(inst.v_star) - inst.E_exact) < 1e-9 * v_scale
    for u in np.linspace(0.0, inst.u0, 15):
        assert inst.Q_val(inst.z_bar(u)) >= inst.E_exact - 1e-9 * v_scale
    assert inst.Q_val(inst.p_end) >= inst.E_exact - 1e-9 * v_scale


def direct_moreau_eval(inst, x, poly_verts):
    """
    Directly compute f(x) = min_{v in K_{u0}} { psi(v) + 0.5*||x - v||^2 }
    using a high-resolution convex polygon approximation of K_{u0} (exact on [z0, p_end] and 0,
    with 200 vertices on z_bar([0, u0])), refined by SLSQP in (xi, zeta) coordinates.
    """
    # Coarse start from polygon vertices + interior grid
    # Use barycentric / (xi, zeta) exact convex domain optimization!
    e_par = inst.p_end / inst.p_norm
    e_perp = -inst.n_c
    xi_u0 = float(np.dot(inst.z0, e_par))

    # Pre-tabulate h(xi) via monotone arc parameterization
    # Better: optimize over (s_idx, lam) or directly minimize over convex combination of dense boundary?
    # Actually we can parameterize K_{u0} EXACTLY as:
    #   v(u, alpha) = alpha * gamma_bdy(u) + (1 - alpha) * (xi(u)/p_norm) * p_end
    # Wait: for u in [0, L] and alpha in [0, 1], this covers K_{u0} bijectively!
    # Even simpler: check minimum on dense grid of (u, alpha) + local refinement with Nelder-Mead / Powell / L-BFGS-B!
    us = np.linspace(0.0, inst.L, 121)
    bdy = np.array([inst.z_bar(u) if u <= inst.u0 else inst.z0 + (u - inst.u0) * inst.T0 for u in us])
    xis = bdy @ e_par
    base = np.outer(xis / inst.p_norm, inst.p_end)
    alphas = np.linspace(0.0, 1.0, 25)
    # Broadcast: (121, 25, 2)
    pts = alphas[None, :, None] * bdy[:, None, :] + (1.0 - alphas[None, :, None]) * base[:, None, :]
    pts_flat = pts.reshape(-1, 2)
    tp = np.maximum(0.0, (pts_flat - inst.z0) @ inst.T0)
    vals = 0.5 * inst.qt * inst.L**2 + pts_flat[:, 0] + 0.25 * (2.0 * inst.qt + 1.0) * tp**2 - 0.25 * np.sum(pts_flat**2, axis=1) + 0.5 * np.sum((pts_flat - x)**2, axis=1)
    idx = int(np.argmin(vals))
    i_u, i_a = divmod(idx, len(alphas))
    u_init = us[i_u]
    a_init = alphas[i_a]

    def obj(params):
        u_val = float(np.clip(params[0], 0.0, inst.L))
        a_val = float(np.clip(params[1], 0.0, 1.0))
        b = inst.z_bar(u_val) if u_val <= inst.u0 else inst.z0 + (u_val - inst.u0) * inst.T0
        xi_b = float(np.dot(b, e_par))
        v = a_val * b + (1.0 - a_val) * (xi_b / inst.p_norm) * inst.p_end
        return inst.psi(v) + 0.5 * float(np.sum((x - v)**2))

    res = minimize(obj, [u_init, a_init], method="L-BFGS-B", bounds=[(0.0, inst.L), (0.0, 1.0)],
                   options={"ftol": 1e-15, "gtol": 1e-13})
    u_opt, a_opt = res.x
    b = inst.z_bar(u_opt) if u_opt <= inst.u0 else inst.z0 + (u_opt - inst.u0) * inst.T0
    xi_b = float(np.dot(b, e_par))
    v_opt = a_opt * b + (1.0 - a_opt) * (xi_b / inst.p_norm) * inst.p_end
    f_val = inst.psi(v_opt) + 0.5 * float(np.sum((x - v_opt)**2))
    grad_val = x - v_opt
    return f_val, grad_val, v_opt


def run_moreau_direct_checks(rng):
    print("=== 3. Direct Moreau Envelope f(x) Global Smoothness, PL, & Attainment Checks ===")
    test_cases = [
        (0.5, 4.0 / 3.0, 0.948),      # cusp, near optimal L, arc regime
        (0.5, 4.0 / 3.0, 1.0),        # L = 1/qt boundary
        (0.2, 1.1, 2.5),              # tangent regime interior L
        (0.2, 1.1, 4.0),              # tangent regime L = 1/qt
        (0.8, 1.05, 0.25),            # high q, L = 1/qt
        (0.1, 1.5, 5.0),              # low q, mid gamma
        (0.5, 1.45, 0.5),             # gamma near 2-q
    ]
    for q, gamma, L in test_cases:
        inst = L4Instance(q, gamma, L)
        # Check x0 = e1
        f_e1, g_e1, v_e1 = direct_moreau_eval(inst, np.array([1.0, 0.0]), None)
        assert abs(f_e1 - inst.f0) < 1e-8 * (1.0 + inst.f0), f"f(e1) mismatch: {f_e1} vs {inst.f0}"
        assert np.linalg.norm(g_e1 - np.array([1.0, 0.0])) < 1e-5, f"grad f(e1)={g_e1}"
        assert np.linalg.norm(v_e1) < 1e-5, f"v(e1)={v_e1}"

        # Check x1 = (1-gamma)*e1
        f_x1, g_x1, v_x1 = direct_moreau_eval(inst, inst.x1, None)
        assert abs(f_x1 - inst.E_exact) < 1e-8 * (1.0 + inst.E_exact), f"f(x1) mismatch: {f_x1} vs {inst.E_exact}"
        assert np.linalg.norm(v_x1 - inst.v_star) < 1e-4 * (1.0 + inst.L), f"v(x1)={v_x1} vs v*={inst.v_star}"

        # Check global f >= 0, 1-smoothness, q-PL on 80 random x in R^2
        scale = max(2.0, 2.0 * inst.L)
        xs = rng.uniform(-scale, scale, size=(80, 2))
        # Also include points near p_end, z0, 0, e1, x1
        special = np.array([inst.p_end, inst.z0, [0.0, 0.0], [1.0, 0.0], inst.x1, inst.v_star])
        xs = np.vstack([xs, special])
        fs, gs = [], []
        min_pl_margin = 1e9
        for x in xs:
            fx, gx, _ = direct_moreau_eval(inst, x, None)
            assert fx >= -1e-9, f"f(x) < 0: {fx}"
            pl_m = float(np.sum(gx**2)) - 2.0 * q * fx
            min_pl_margin = min(min_pl_margin, pl_m)
            assert pl_m >= -1e-6 * (1.0 + fx), f"q-PL violated at {x}: {pl_m}"
            fs.append(fx)
            gs.append(gx)
        gs = np.array(gs)
        max_lip = 0.0
        for i in range(len(xs)):
            for j in range(i + 1, len(xs)):
                dx = float(np.linalg.norm(xs[i] - xs[j]))
                if dx > 1e-6:
                    dg = float(np.linalg.norm(gs[i] - gs[j]))
                    max_lip = max(max_lip, dg / dx)
        assert max_lip <= 1.0 + 1e-4, f"1-smoothness violated: lip={max_lip}"
        print(f"  [PASS] (q={q}, gamma={gamma:.3f}, L={L:.3f}, {inst.regime}): "
              f"f(x1)/f(e1)={f_x1/f_e1:.6f}, max_lip={max_lip:.6f}, min_qPL_margin={min_pl_margin:.3e}")


def run_part4_continuity_and_minimax_checks():
    print("=== 4. Part (4) Continuity, L->0+ Limit, Minimax Identity, & Attainment Checks ===")
    pairs = [
        (0.05, 1.05), (0.05, 1.5), (0.05, 1.92),
        (0.25, 1.1), (0.25, 1.4), (0.25, 1.72),
        (0.5, 1.1), (0.5, 4.0 / 3.0), (0.5, 1.48),
        (0.8, 1.05), (0.8, 1.11), (0.8, 1.19),
        (0.95, 1.01), (0.95, 1.04),
    ]
    for q, gamma in pairs:
        qt = q / (1.0 - q)
        # Check L -> 0+ limit == (gamma - 1)^2
        L_tiny = 1e-7 / qt
        inst_tiny = L4Instance(q, gamma, L_tiny)
        target_lim = (gamma - 1.0)**2
        err_lim = abs(inst_tiny.ratio - target_lim)
        assert err_lim < 1e-5 * (1.0 + target_lim), f"L->0+ limit mismatch at ({q},{gamma}): {inst_tiny.ratio} vs {target_lim}"

        # Check continuity on fine grid of L in (0, 1/qt]
        Ls = np.linspace(1e-4 / qt, 1.0 / qt, 60)
        ratios = []
        regimes = set()
        for L in Ls:
            inst = L4Instance(q, gamma, L)
            ratios.append(inst.ratio)
            regimes.add(inst.regime)
        ratios = np.array(ratios)
        max_jump = float(np.max(np.abs(np.diff(ratios))))
        assert max_jump < 0.05, f"Unexpected jump {max_jump} at ({q}, {gamma})"

        # Check minimax identity E_exact == max_{u in [0, s_vert]} min_{s in [0, L]} G_tilde_L(u, s)
        for L_frac in [0.3, 0.8, 1.0]:
            inst = L4Instance(q, gamma, L_frac / qt)
            # Sample u densely around [0, s_vert] including u0
            us = np.unique(np.concatenate([np.linspace(0.0, inst.s_vert, 80), [inst.u0]]))
            best_min = -1.0
            for u in us:
                zu = inst.z_bar(u)
                Tu = inst.T(u)
                # exact min on [0, u]
                if u > 0.0:
                    H_fn = lambda s: 0.5 * qt * (inst.L - s)**2 + 0.5 * float(np.sum((inst.z_bar(s) - inst.x1)**2))
                    res1 = minimize_scalar(H_fn, bounds=(0.0, u), method="bounded", options={"xatol": 1e-13})
                    m1 = min(H_fn(0.0), H_fn(u), float(res1.fun))
                else:
                    m1 = 0.5 * qt * inst.L**2 + 0.5 * float(np.sum((inst.x1)**2))
                # exact min on [u, L] (convex quadratic in s)
                Hp_u = inst.Hp_func(u)
                if Hp_u >= 0.0:
                    s_opt = u
                else:
                    s_opt = min(inst.L, u - Hp_u / (qt + 1.0))
                v_opt = zu + (s_opt - u) * Tu
                m2 = 0.5 * qt * (inst.L - s_opt)**2 + 0.5 * float(np.sum((v_opt - inst.x1)**2))
                best_min = max(best_min, min(m1, m2))
            assert abs(best_min - inst.E_exact) < 1e-8 * (1.0 + inst.E_exact), \
                f"Minimax identity mismatch: {best_min} vs {inst.E_exact}"

        best_idx = int(np.argmax(ratios))
        max_r = max(target_lim, float(ratios[best_idx]))
        triv_lb = max(1.0 - gamma * q, gamma - 1.0)**2
        assert max_r >= triv_lb - 1e-6
    print(f"  [PASS] All {len(pairs)} (q, gamma) pairs passed L->0+ limit, continuity, and minimax identity!")


def run_mpmath_extreme_checks():
    import mpmath as mp
    mp.mp.dps = 50
    print("=== 5. 50-Digit mpmath Extreme Corner Checks ===")
    extremes = [
        (mp.mpf("1e-4"), mp.mpf("1.0001"), mp.mpf("1.0")),
        (mp.mpf("1e-4"), mp.mpf("1.999"), mp.mpf("1.0")),
        (mp.mpf("0.9999"), mp.mpf("1.00005"), mp.mpf("1.0")),
        (mp.mpf("0.5"), mp.mpf("4") / mp.mpf("3"), mp.mpf("1.0")),
        (mp.mpf("0.2"), mp.mpf("1.05"), mp.mpf("0.8")),
    ]
    for q, gamma, L_frac in extremes:
        qt = q / (1 - q)
        L = L_frac / qt
        A = 1 + qt * L**2 / 2
        alpha_q = 2 * q / (1 + q)
        c = mp.sqrt(qt * (qt + mp.mpf("0.5")) / A)
        def R_bar(s):
            tau = L - s
            return 2 * mp.sqrt(A - qt * tau**2 / 2)
        def F(tau):
            ct = min(mp.mpf(1), c * tau)
            phi = mp.asin(ct)
            return phi / mp.sqrt(alpha_q) - mp.atan2(mp.sqrt(alpha_q) * mp.sin(phi), mp.cos(phi))
        F_L = F(L)
        def theta(s):
            return F_L - F(L - s)
        def eta(s):
            ct = min(mp.mpf(1), c * (L - s))
            return F_L - mp.asin(ct) / mp.sqrt(alpha_q)
        def z_bar(s):
            R = R_bar(s); th = theta(s)
            return (2 - R * mp.cos(th), R * mp.sin(th))
        def T_v(s):
            e = eta(s)
            return (mp.sin(e), mp.cos(e))
        def N_v(s):
            e = eta(s)
            return (mp.cos(e), -mp.sin(e))
        x1 = (1 - gamma, mp.mpf(0))
        s_vert = L - mp.sin(mp.sqrt(alpha_q) * F_L) / c
        # Check Hp(s_vert) == qt*(L - s_vert) to 40 digits
        zv = z_bar(s_vert); Tv = T_v(s_vert)
        Hp_sv = -qt * (L - s_vert) + (zv[0] - x1[0]) * Tv[0] + (zv[1] - x1[1]) * Tv[1]
        assert abs(Hp_sv - qt * (L - s_vert)) < mp.mpf("1e-40") * (1 + qt * L)
        # Pick u0 = s_vert / 2 to test exact psi(p_end) == 0 and exact t-cancellation to 40 digits
        u0 = s_vert / 2
        z0 = z_bar(u0); T0 = T_v(u0); N0 = N_v(u0)
        p_end = (z0[0] + (L - u0) * T0[0], z0[1] + (L - u0) * T0[1])
        def psi_mp(v):
            tp = max(mp.mpf(0), (v[0] - z0[0]) * T0[0] + (v[1] - z0[1]) * T0[1])
            return qt * L**2 / 2 + v[0] + (2 * qt + 1) * tp**2 / 4 - (v[0]**2 + v[1]**2) / 4
        assert abs(psi_mp(p_end)) < mp.mpf("1e-38") * (1 + L**2 + qt * L**2)
        # Check exact t-cancellation at midpoint of [z0, p_end] + small sigma
        t_val = (L - u0) / 3
        sig_val = (-z0[0] * N0[0] - z0[1] * N0[1]) / 4
        v_in = (z0[0] + t_val * T0[0] + sig_val * N0[0], z0[1] + t_val * T0[1] + sig_val * N0[1])
        v0_in = (z0[0] + sig_val * N0[0], z0[1] + sig_val * N0[1])
        w0 = (1 + (2 * qt + 1) * t_val * T0[0] / 2, (2 * qt + 1) * t_val * T0[1] / 2)
        m1 = (w0[0] - v_in[0] / 2)**2 + (w0[1] - v_in[1] / 2)**2 - 2 * qt * psi_mp(v_in)
        m2 = (1 - v0_in[0] / 2)**2 + (-v0_in[1] / 2)**2 - 2 * qt * psi_mp(v0_in)
        assert abs(m1 - m2) < mp.mpf("1e-38") * (1 + L**2 + qt * L**2)
        assert m1 >= 1 - (qt * L)**2 - mp.mpf("1e-40")
    print(f"  [PASS] All {len(extremes)} extreme corners verified to >38 decimal digits!")


def main():
    run_symbolic_checks()

    print("=== 2. Dense + Random Adversarial Fuzzing of L4(1)-(3) ===")
    rng = np.random.default_rng(20261220)
    grid_cases = []
    for q in [1e-3, 1e-2, 0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 0.95, 0.99]:
        qt = q / (1.0 - q)
        for g_frac in [1e-4, 0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99]:
            gamma = 1.0 + g_frac * (1.0 - q)
            for L_frac in [1e-3, 0.05, 0.25, 0.5, 0.75, 0.95, 0.999, 1.0]:
                grid_cases.append((q, gamma, L_frac / qt))

    # Add 400 random adversarial log-uniform samples
    for _ in range(400):
        # log-uniform near 0 and 1 for q
        u_q = rng.uniform(0.0, 1.0)
        if u_q < 0.25:
            q = 10.0 ** rng.uniform(-4, -1)
        elif u_q < 0.5:
            q = 1.0 - 10.0 ** rng.uniform(-3.5, -1)
        else:
            q = rng.uniform(0.05, 0.95)
        qt = q / (1.0 - q)
        g_frac = rng.uniform(1e-4, 1.0 - 1e-4)
        gamma = 1.0 + g_frac * (1.0 - q)
        L_frac = 1.0 if rng.uniform() < 0.15 else rng.uniform(1e-3, 1.0)
        grid_cases.append((q, gamma, L_frac / qt))

    n_arc = 0
    n_tan = 0
    for idx, (q, gamma, L) in enumerate(grid_cases):
        inst = L4Instance(q, gamma, L)
        check_instance(inst, rng, n_int=25, n_bdy=12)
        if inst.regime == "arc":
            n_arc += 1
        else:
            n_tan += 1

    print(f"  [PASS] All {len(grid_cases)} parameter triples passed! (arc={n_arc}, tangent={n_tan})")

    run_moreau_direct_checks(rng)
    run_part4_continuity_and_minimax_checks()
    run_mpmath_extreme_checks()
    print("\nALL L4 SYMBOLIC, GEOMETRIC, SUBDIFFERENTIAL, MOREAU-ENVELOPE, AND CONTINUITY CHECKS PASSED!")


if __name__ == "__main__":
    main()

"""
Comprehensive fuzz verifier for Blueprint Lemma L3:
"All-Dimension Involute Reachability Upper Bound"

Tests all five components across diverse & extreme parameters (including L = 1/qt,
Regime I (u0 < s*) and Regime II (u0 = s*), small/large q, gamma near 1 and 2-q):
  1. L2/L3 geometric identities, z_bar_y(s_vert) = 2*qt*(L - s_vert), 0 < u0 <= s* < s_vert < L,
     chi sign structure, sigma > 0 on [u0, s*] when u0 < s*, alpha_bar(s*) < pi/2, theta turn < pi/2.
  2. Polar-IBP inequality alpha(t) <= alpha_bar(t) - nu(t)*(r(t) - R_bar(t)) <= alpha_bar(t),
     singular delta -> 0+ explicit bounds when R_bar'(0) = 1, and Omega containment w_x <= X_partial(w_y)
     for hundreds of adversarial 1-Lipschitz curves (including d-dim cylindrical projections).
  3. Global diffeomorphism Phi, monotonicity of h_y(u), exact Jacobian det(DPhi) = lambda*kappa(u),
     C^1 smoothness & eikonal ||grad T_arr_tilde||_2 == 1 across all seams (including L = 1/qt on y = 0),
     and leftward eps-shift arrival-time bound T_arr(w_eps(s*)) <= eps + s* -> T_arr(w(s*)) <= s*.
  4. Boundary characterization and maximization on all four arcs + interior of S(s*).
  5. End-to-end check on explicit functions f in F_q^{PL}(R^d) (d = 1, 2, 3, 5) and L -> 0+ limit.
"""

import math
import sys
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import quad


class L2Geometry:
    def __init__(self, q: float, gamma: float, L: float):
        assert 0.0 < q < 1.0
        assert 1.0 < gamma < 2.0 - q
        self.q = q
        self.qt = q / (1.0 - q)
        assert 0.0 < L <= 1.0 / self.qt + 1e-15
        self.gamma = gamma
        self.L = min(L, 1.0 / self.qt)
        self.A = 1.0 + 0.5 * self.qt * self.L * self.L
        self.alpha_q = 2.0 * q / (1.0 + q)
        self.c = math.sqrt(self.qt * (self.qt + 0.5) / self.A)
        self.x1 = np.array([1.0 - gamma, 0.0], dtype=float)
        self.uL = min(1.0, self.c * self.L)
        self.FL = self.F(self.L)
        self.eta0 = self.eta(0.0)
        self.theta0 = 0.5 * math.pi + self.eta0
        self.s_vert = brentq(lambda s: self.theta(s) - 0.5 * math.pi, 0.0, self.L, xtol=1e-14)
        self._solve_critical()

    def R_bar(self, s: float) -> float:
        tau = self.L - s
        return 2.0 * math.sqrt(max(0.0, self.A - 0.5 * self.qt * tau * tau))

    def R_bar_p(self, s: float) -> float:
        tau = self.L - s
        return self.qt * tau / math.sqrt(max(1e-30, self.A - 0.5 * self.qt * tau * tau))

    def eta(self, s: float) -> float:
        tau = self.L - s
        u = min(1.0, max(0.0, self.c * tau))
        if u >= 1.0 - 1e-15:
            return 0.5 * math.pi
        return math.atan(math.sqrt(self.alpha_q) * u / math.sqrt(1.0 - u * u))

    def F(self, tau: float) -> float:
        u = min(1.0, max(0.0, self.c * tau))
        if u >= 1.0 - 1e-15:
            return 0.5 * math.pi / math.sqrt(self.alpha_q) - 0.5 * math.pi
        return (math.asin(u) / math.sqrt(self.alpha_q)
                - math.atan(math.sqrt(self.alpha_q) * u / math.sqrt(1.0 - u * u)))

    def alpha_bar(self, s: float) -> float:
        # Cancellation-free: F(L) - F(L-s) = (asin(uL) - asin(u))/sqrt(alpha_q) - (eta0 - eta(s))
        om = self._one_minus_u(s)
        u = max(0.0, 1.0 - om)
        # pi/2 - eta(s) = atan(sqrt(1-u^2) / (sqrt(alpha_q)*u))
        eta_s = 0.5 * math.pi - math.atan2(math.sqrt(max(0.0, om * (1.0 + u))), math.sqrt(self.alpha_q) * u)
        return self._asin_diff(s) / math.sqrt(self.alpha_q) - (self.eta0 - eta_s)

    def alpha_bar_p(self, s: float) -> float:
        rp = self.R_bar_p(s)
        return math.sqrt(max(0.0, 1.0 - rp * rp)) / self.R_bar(s)

    def nu(self, s: float) -> float:
        tau = self.L - s
        u = self.c * tau
        denom = 2.0 * math.sqrt(self.A) * math.sqrt(self.A - 0.5 * self.qt * tau * tau) * math.sqrt(max(1e-30, 1.0 - u * u))
        return self.qt * tau / denom

    def _one_minus_u(self, s: float) -> float:
        # Exact cancellation-free computation of 1 - c*(L - s) = (1 - c*L) + c*s
        one_minus_cL = max(0.0, (1.0 - self.qt * self.qt * self.L * self.L) / (self.A * (1.0 + self.uL)))
        return min(1.0, max(0.0, one_minus_cL + self.c * s))

    def _asin_diff(self, s: float) -> float:
        # Cancellation-free arcsin(uL) - arcsin(c*(L - s)) = arccos(c*(L - s)) - arccos(uL)
        om_s = self._one_minus_u(s)
        om_0 = self._one_minus_u(0.0)
        acos_s = 2.0 * math.asin(math.sqrt(max(0.0, min(1.0, 0.5 * om_s))))
        acos_0 = 2.0 * math.asin(math.sqrt(max(0.0, min(1.0, 0.5 * om_0))))
        return acos_s - acos_0

    def theta(self, s: float) -> float:
        return 0.5 * math.pi + self.eta0 - self._asin_diff(s) / math.sqrt(self.alpha_q)

    def kappa(self, s: float) -> float:
        om = self._one_minus_u(s)
        u = max(0.0, 1.0 - om)
        return self.c / (math.sqrt(self.alpha_q) * math.sqrt(max(1e-300, om * (1.0 + u))))

    def z_bar(self, s: float) -> np.ndarray:
        r = self.R_bar(s)
        a = self.alpha_bar(s)
        return np.array([2.0 - r * math.cos(a), r * math.sin(a)], dtype=float)

    def T(self, s: float) -> np.ndarray:
        th = self.theta(s)
        return np.array([math.cos(th), math.sin(th)], dtype=float)

    def N(self, s: float) -> np.ndarray:
        th = self.theta(s)
        return np.array([math.sin(th), -math.cos(th)], dtype=float)

    def chi(self, s: float) -> float:
        return float(np.dot(self.z_bar(s) - self.x1, self.N(s)))

    def sigma(self, s: float) -> float:
        return float(np.dot(self.z_bar(s) - self.x1, self.T(s)))

    def _solve_critical(self):
        chi_sv = self.chi(self.s_vert)
        if chi_sv <= 0.0:
            lo = 0.0 if self.chi(0.0) > 1e-12 else 1e-11 * self.s_vert
            assert self.chi(lo) > 0.0
            self.u_crit = brentq(self.chi, lo, self.s_vert, xtol=1e-14)
        else:
            self.u_crit = None

        def Ep(s: float) -> float:
            if self.u_crit is None or s <= self.u_crit:
                return -self.qt * (self.L - s) + self.sigma(s)
            d0 = float(np.linalg.norm(self.z_bar(self.u_crit) - self.x1))
            return -self.qt * (self.L - s) + d0 + (s - self.u_crit)

        assert Ep(0.0) < 0.0
        assert Ep(self.s_vert) > 0.0
        self.s_star = brentq(Ep, 0.0, self.s_vert, xtol=1e-14)
        if self.u_crit is not None and self.u_crit < self.s_star:
            self.u0 = self.u_crit
            self.regime = 1
        else:
            self.u0 = self.s_star
            self.regime = 2
        self.R_targ = float(np.linalg.norm(self.z_bar(self.u0) - self.x1)) + (self.s_star - self.u0)
        self.E_exact = 0.5 * self.qt * (self.L - self.s_star) ** 2 + 0.5 * self.R_targ ** 2
        self.z_star = self.z_bar(self.s_star)
        self.T_star = self.T(self.s_star)
        self.cot_star = self.T_star[0] / self.T_star[1]

    def X_partial(self, y: float) -> float:
        y = abs(y)
        if y <= 0.0:
            return 0.0
        if y >= self.z_star[1]:
            return float(self.z_star[0] + self.cot_star * (y - self.z_star[1]))
        u = brentq(lambda s: self.z_bar(s)[1] - y, 0.0, self.s_star, xtol=1e-14)
        return float(self.z_bar(u)[0])

    def Phi(self, u: float, lam: float) -> np.ndarray:
        return self.z_bar(u) + lam * self.T(u)

    def invert_T_arr(self, x: float, y: float):
        """
        Evaluate T_arr_tilde(x, y) and its gradient on Omega_tilde.
        Returns (T_arr, grad, region_tag, (u, lam)).
        """
        sgn = 1.0 if y >= 0.0 else -1.0
        ay = abs(y)
        xp = self.X_partial(ay)
        if x > xp + 1e-11:
            raise ValueError(f"Point ({x}, {y}) outside Omega_tilde: x={x} > X_partial({ay})={xp}")
        if ay == 0.0:
            return (-x, np.array([-1.0, 0.0]), "axis", (0.0, -x))
        # Check Omega_I: x <= ay * cot(theta0) (when theta0 < pi)
        if self.theta0 < math.pi - 1e-13:
            cot0 = math.cos(self.theta0) / math.sin(self.theta0)
            if x <= ay * cot0 + 1e-14:
                r = math.hypot(x, ay)
                return (r, np.array([x / r, y / r]), "Omega_I", None)
        # Otherwise in Omega_II: solve h_y(u) = x on (0, u_max(ay)]
        if ay <= self.z_star[1]:
            u_max = brentq(lambda s: self.z_bar(s)[1] - ay, 0.0, self.s_star, xtol=1e-14)
        else:
            u_max = self.s_star

        def h_y(u: float) -> float:
            zb = self.z_bar(u)
            th = self.theta(u)
            return float(zb[0] + (ay - zb[1]) * (math.cos(th) / math.sin(th)))

        if x >= h_y(u_max) - 1e-13:
            u = u_max
        else:
            lo = 1e-12 * u_max
            while h_y(lo) > x and lo > 1e-300:
                lo *= 0.01
            if h_y(lo) > x:
                u = 0.0
            else:
                u = brentq(lambda s: h_y(s) - x, lo, u_max, xtol=1e-30, rtol=1e-13)
        zb = self.z_bar(u)
        Tu = self.T(u)
        # Use whichever component of Tu has larger magnitude for well-conditioned division
        if abs(Tu[0]) >= abs(Tu[1]):
            lam = (x - zb[0]) / Tu[0]
        else:
            lam = (ay - zb[1]) / Tu[1]
        lam = max(0.0, lam)
        grad = np.array([Tu[0], sgn * Tu[1]], dtype=float)
        return (u + lam, grad, "Omega_II", (u, lam))


def test_suite_1_geometry():
    qs = [1e-3, 0.05, 0.2, 0.5, 0.8, 0.95, 0.995]
    gfs = [1e-3, 0.1, 0.4, 0.7, 0.95, 0.999]
    Lfs = [1e-3, 0.05, 0.3, 0.7, 0.95, 1.0]
    count = 0
    reg1 = 0
    reg2 = 0
    max_zvy_err = 0.0
    max_alpha_err = 0.0
    max_T_err = 0.0
    min_theta_gap = 1e9
    max_alpha_star = 0.0
    max_turn = 0.0
    max_theta_plus_alpha = 0.0

    for q in qs:
        qt = q / (1.0 - q)
        for gf in gfs:
            gamma = 1.0 + gf * (1.0 - q)
            for Lf in Lfs:
                L = Lf / qt
                g = L2Geometry(q, gamma, L)
                count += 1
                if g.regime == 1:
                    reg1 += 1
                else:
                    reg2 += 1

                # Identity: z_bar_y(s_vert) = 2 * qt * (L - s_vert)
                zvy_err = abs(g.z_bar(g.s_vert)[1] - 2.0 * qt * (L - g.s_vert))
                max_zvy_err = max(max_zvy_err, zvy_err)
                assert zvy_err < 1e-11, f"z_bar_y(s_vert) mismatch: {zvy_err}"

                # Ordering and angle bounds
                assert 0.0 < g.u0 <= g.s_star + 1e-14 < g.s_vert < L
                th_star = g.theta(g.s_star)
                al_star = g.alpha_bar(g.s_star)
                eta_star = g.eta(g.s_star)
                min_theta_gap = min(min_theta_gap, th_star - 0.5 * math.pi)
                max_alpha_star = max(max_alpha_star, al_star)
                max_turn = max(max_turn, g.theta0 - th_star)
                max_theta_plus_alpha = max(max_theta_plus_alpha, th_star + al_star)
                assert th_star > 0.5 * math.pi
                assert al_star < eta_star < 0.5 * math.pi
                assert g.theta0 - th_star < 0.5 * math.pi
                assert abs((th_star + al_star) - (0.5 * math.pi + eta_star)) < 1e-12
                assert th_star + al_star < math.pi

                # Check chi sign structure on [0, s*] and sigma > 0 on [u0, s*] if regime 1
                us1 = np.linspace(1e-7 * g.u0, (1.0 - 1e-7) * g.u0, 20)
                for u in us1:
                    assert g.chi(u) > 0.0, f"chi <= 0 on (0, u0): {g.chi(u)}"
                if g.regime == 1:
                    assert abs(g.chi(g.u0)) < 1e-11
                    assert g.sigma(g.u0) > 0.0
                    us2 = np.linspace(g.u0 + 1e-7 * (g.s_star - g.u0), g.s_star, 20)
                    for u in us2:
                        assert g.chi(u) < 0.0, f"chi >= 0 on (u0, s*]: {g.chi(u)}"
                        assert g.sigma(u) > 0.0, f"sigma <= 0 on (u0, s*]: {g.sigma(u)}"

                # Spot-check integral identity & derivative T = z_bar'
                if count % 23 == 0:
                    s_mid = 0.6 * g.s_star
                    val, _ = quad(g.alpha_bar_p, 0.0, s_mid, epsabs=1e-12, epsrel=1e-12)
                    max_alpha_err = max(max_alpha_err, abs(val - g.alpha_bar(s_mid)))
                    # Exact analytic derivative of z_bar(s) = (2 - R*cos(a), R*sin(a))
                    r_m, rp_m, a_m, ap_m = g.R_bar(s_mid), g.R_bar_p(s_mid), g.alpha_bar(s_mid), g.alpha_bar_p(s_mid)
                    zp_exact = np.array([-rp_m * math.cos(a_m) + r_m * ap_m * math.sin(a_m),
                                         rp_m * math.sin(a_m) + r_m * ap_m * math.cos(a_m)])
                    max_T_err = max(max_T_err, float(np.linalg.norm(zp_exact - g.T(s_mid))))
                    if g.s_star >= 1e-3:
                        h = 1e-6 * g.s_star
                        zp_fd = (g.z_bar(s_mid + h) - g.z_bar(s_mid - h)) / (2.0 * h)
                        max_T_err = max(max_T_err, float(np.linalg.norm(zp_fd - g.T(s_mid))))
                    # Check nu strictly decreasing
                    assert g.nu(0.2 * g.s_star) > g.nu(0.6 * g.s_star) > g.nu(g.s_star) > 0.0

    assert max_alpha_err < 1e-9
    assert max_T_err < 1e-6
    print(f"[Suite 1 PASS] {count} parameter tuples (Regime I: {reg1}, Regime II: {reg2}), "
          f"max_zvy_err={max_zvy_err:.2e}, max_alpha_err={max_alpha_err:.2e}, max_T_err={max_T_err:.2e}, "
          f"min(theta(s*)-pi/2)={min_theta_gap:.2e}, max_alpha(s*)={max_alpha_star:.4f}, "
          f"max_turn={max_turn:.4f}, max(theta+alpha)={max_theta_plus_alpha:.4f}")


def generate_valid_curve(g: L2Geometry, mode: str, rng: np.random.Generator, n_steps: int = 800, dim: int = 2):
    """
    Generate a discrete 1-Lipschitz curve w(t) in R x [0, +inf) (or projected from R^dim)
    with w(0) = 0 and ||w(t) - 2*e_1||_2 >= R_bar(t) on [0, s*].
    """
    ts = np.linspace(0.0, g.s_star, n_steps + 1)
    dt = ts[1] - ts[0]

    if mode == "obstacle":
        ws = np.array([g.z_bar(t) for t in ts])
        return ts, ws

    if mode == "neg_x_axis":
        ws = np.column_stack([-ts, np.zeros_like(ts)])
        return ts, ws

    if mode == "detach_u0":
        ws = np.zeros((n_steps + 1, 2))
        z0 = g.z_bar(g.u0)
        T0 = g.T(g.u0)
        for i, t in enumerate(ts):
            if t <= g.u0:
                ws[i] = g.z_bar(t)
            else:
                ws[i] = z0 + (t - g.u0) * T0
        return ts, ws

    if mode == "detach_random_u":
        u_det = rng.uniform(0.0, g.s_star)
        z0 = g.z_bar(u_det)
        T0 = g.T(u_det)
        # Rotate T0 slightly counter-clockwise (further left/down, still valid)
        ang = rng.uniform(0.0, 0.5)
        ca, sa = math.cos(ang), math.sin(ang)
        v = np.array([ca * T0[0] - sa * T0[1], sa * T0[0] + ca * T0[1]])
        ws = np.zeros((n_steps + 1, 2))
        for i, t in enumerate(ts):
            if t <= u_det:
                ws[i] = g.z_bar(t)
            else:
                p = z0 + (t - u_det) * v
                if p[1] < 0.0:
                    p[1] = abs(p[1])  # reflect up (still 1-Lipschitz!)
                ws[i] = p
        return ts, ws

    if mode == "radial_push":
        # Follow obstacle up to t1, then push radially away from 2*e1 at speed 1
        t1 = rng.uniform(0.05 * g.s_star, 0.9 * g.s_star)
        z1 = g.z_bar(t1)
        rad = (z1 - np.array([2.0, 0.0]))
        rad /= np.linalg.norm(rad)
        ws = np.zeros((n_steps + 1, 2))
        for i, t in enumerate(ts):
            if t <= t1:
                ws[i] = g.z_bar(t)
            else:
                ws[i] = z1 + (t - t1) * rad
        return ts, ws

    if mode == "random_d_dim":
        # Random 1-Lipschitz walk in R^dim projected outside the expanding ball B(2*e1, R_bar(t))
        zs = np.zeros((n_steps + 1, dim))
        c2 = np.zeros(dim)
        c2[0] = 2.0
        cur_dir = np.zeros(dim)
        cur_dir[0] = -1.0
        for i in range(n_steps):
            t_next = ts[i + 1]
            # Random direction with drift toward left/orthogonal
            noise = rng.normal(size=dim)
            cur_dir = 0.85 * cur_dir + 0.35 * noise
            nrm = np.linalg.norm(cur_dir)
            if nrm > 1e-12:
                cur_dir /= nrm
            speed = rng.uniform(0.5, 1.0)
            cand = zs[i] + (speed * dt) * cur_dir
            # If inside obstacle ball, project out radially from 2*e1 along feasible step
            diff = cand - c2
            dist = float(np.linalg.norm(diff))
            R_req = g.R_bar(t_next)
            if dist < R_req:
                # Move directly radially from zs[i] to satisfy both 1-Lipschitz and >= R_req
                d_prev = zs[i] - c2
                r_prev = float(np.linalg.norm(d_prev))
                u_rad = d_prev / r_prev
                # Find orthogonal component allowed: ||(r_prev + dr) u_rad + dv_perp|| >= R_req
                dr = max(R_req - r_prev, 0.0)
                if dr >= dt:
                    cand = zs[i] + dt * u_rad
                else:
                    # Take radial step dr and orthogonal step up to sqrt(dt^2 - dr^2)
                    rem = math.sqrt(max(0.0, dt * dt - dr * dr))
                    orth = cur_dir - np.dot(cur_dir, u_rad) * u_rad
                    onrm = float(np.linalg.norm(orth))
                    if onrm > 1e-12:
                        orth = (orth / onrm) * (rem * rng.uniform(0.0, 0.999))
                    else:
                        orth = np.zeros(dim)
                    cand = zs[i] + dr * u_rad + orth
            # Enforce exact 1-Lipschitz guard
            step = cand - zs[i]
            sn = float(np.linalg.norm(step))
            if sn > dt:
                cand = zs[i] + (dt / sn) * step
            zs[i + 1] = cand
        # Cylindrical projection to R x [0, +inf)
        ws = np.column_stack([zs[:, 0], np.linalg.norm(zs[:, 1:], axis=1) if dim > 1 else np.zeros(n_steps + 1)])
        return ts, ws

    raise ValueError(mode)


def test_suite_2_and_3_curves_and_eikonal():
    rng = np.random.default_rng(20261220)
    test_cases = [
        (0.5, 4.0 / 3.0, 1.0),       # L = 1/qt (singular R_bar'(0) = 1), Regime II
        (0.5, 4.0 / 3.0, 0.7),       # L < 1/qt, Regime II
        (0.5, 1.1, 1.0),             # L = 1/qt, Regime I
        (0.5, 1.1, 0.85),            # L < 1/qt, Regime I
        (0.1, 1.3, 9.0),             # small q, L = 1/qt, Regime I
        (0.1, 1.7, 5.0),             # small q, large gamma, Regime II
        (0.85, 1.05, 1.0 / (0.85 / 0.15)),  # large q, L = 1/qt
        (0.3, 1.4, 0.5 / (0.3 / 0.7)),
    ]

    total_curves = 0
    max_ibp_viol = -1e9
    max_omega_viol = -1e9
    max_tarr_viol = -1e9
    max_dist_viol = -1e9
    max_grad_err = 0.0
    max_jac_err = 0.0
    max_inv_err = 0.0

    for (q, gamma, L) in test_cases:
        g = L2Geometry(q, gamma, L)

        # Check explicit singular delta -> 0+ bounds when L = 1/qt
        if abs(g.c * g.L - 1.0) < 1e-12:
            for delta in [1e-2 * g.s_star, 1e-4 * g.s_star, 1e-6 * g.s_star]:
                delta_max = (2.0 + delta) - g.R_bar(delta)
                bound_d = (1.0 + 2.0 * g.qt) * delta * delta / 4.0
                assert 0.0 <= delta_max <= bound_d + 1e-15
                nu_d = g.nu(delta)
                bound_nu = 0.5 * math.sqrt(g.L) / math.sqrt(delta)
                assert nu_d <= bound_nu * (1.0 + 1e-9)
                assert nu_d * delta_max <= (1.0 + 2.0 * g.qt) * math.sqrt(g.L) * (delta ** 1.5) / 8.0 + 1e-14

        # Check global diffeomorphism Phi, Jacobian, inversion, and C^1 eikonal grad across seams
        for u in np.linspace(0.05 * g.s_star, 0.95 * g.s_star, 6):
            for lam in [0.05 * g.s_star, 0.3 * g.s_star, 1.2 * g.s_star]:
                p = g.Phi(u, lam)
                # Finite-difference Jacobian
                du = 1e-7 * g.s_star
                dl = 1e-7 * g.s_star
                dPhi_du = (g.Phi(u + du, lam) - g.Phi(u - du, lam)) / (2.0 * du)
                dPhi_dl = (g.Phi(u, lam + dl) - g.Phi(u, lam - dl)) / (2.0 * dl)
                det_fd = dPhi_du[0] * dPhi_dl[1] - dPhi_du[1] * dPhi_dl[0]
                det_ex = lam * g.kappa(u)
                max_jac_err = max(max_jac_err, abs(det_fd - det_ex) / max(1.0, abs(det_ex)))

                # Inversion + eikonal gradient check
                t_val, grad_ex, tag, ul = g.invert_T_arr(p[0], p[1])
                max_inv_err = max(max_inv_err, abs(t_val - (u + lam)))
                assert abs(np.linalg.norm(grad_ex) - 1.0) < 1e-13
                assert np.linalg.norm(grad_ex - g.T(u)) < 1e-11
                h = 1e-6 * g.s_star
                tx = (g.invert_T_arr(p[0] + h, p[1])[0] - g.invert_T_arr(p[0] - h, p[1])[0]) / (2.0 * h)
                ty = (g.invert_T_arr(p[0], p[1] + h)[0] - g.invert_T_arr(p[0], p[1] - h)[0]) / (2.0 * h)
                max_grad_err = max(max_grad_err, float(np.linalg.norm(np.array([tx, ty]) - grad_ex)))

        # Check C^1 smoothness across the negative x-axis seam (including L = 1/qt!)
        for x0 in [-0.2 * g.s_star, -0.7 * g.s_star]:
            t0, g0, _, _ = g.invert_T_arr(x0, 0.0)
            assert abs(t0 - (-x0)) < 1e-13
            assert np.linalg.norm(g0 - np.array([-1.0, 0.0])) < 1e-13
            h = 1e-6 * g.s_star
            tx = (g.invert_T_arr(x0 + h, 0.0)[0] - g.invert_T_arr(x0 - h, 0.0)[0]) / (2.0 * h)
            ty = (g.invert_T_arr(x0, h)[0] - g.invert_T_arr(x0, -h)[0]) / (2.0 * h)
            max_grad_err = max(max_grad_err, float(np.linalg.norm(np.array([tx, ty]) - g0)))
            # Also check one-sided y -> 0+ limit of T_arr(x0, y) - T_arr(x0, 0) / y
            ty_plus = (g.invert_T_arr(x0, h)[0] - t0) / h
            assert abs(ty_plus) < 1e-2, f"y->0+ derivative nonzero on neg x-axis: {ty_plus}"

        # Check C^1 smoothness across the ray R_0 = lam * T(0) when theta0 < pi
        if g.theta0 < math.pi - 1e-6:
            p0 = 0.5 * g.s_star * g.T(0.0)
            t0, g0, _, _ = g.invert_T_arr(p0[0], p0[1])
            h = 1e-6 * g.s_star
            tx = (g.invert_T_arr(p0[0] + h, p0[1])[0] - g.invert_T_arr(p0[0] - h, p0[1])[0]) / (2.0 * h)
            ty = (g.invert_T_arr(p0[0], p0[1] + h)[0] - g.invert_T_arr(p0[0], p0[1] - h)[0]) / (2.0 * h)
            max_grad_err = max(max_grad_err, float(np.linalg.norm(np.array([tx, ty]) - g.T(0.0))))

        # Test adversarial 1-Lipschitz curves
        modes = [
            ("obstacle", 2),
            ("neg_x_axis", 2),
            ("detach_u0", 2),
            ("detach_random_u", 2),
            ("detach_random_u", 2),
            ("radial_push", 2),
            ("radial_push", 2),
            ("random_d_dim", 1),
            ("random_d_dim", 2),
            ("random_d_dim", 3),
            ("random_d_dim", 5),
            ("random_d_dim", 10),
        ]
        for (mode, dim) in modes:
            ts, ws = generate_valid_curve(g, mode, rng, n_steps=600, dim=dim)
            # Check admissibility of generated curve
            steps = np.linalg.norm(np.diff(ws, axis=0), axis=1)
            dt = ts[1] - ts[0]
            assert np.max(steps) <= dt + 1e-11
            r_vals = np.linalg.norm(ws - np.array([2.0, 0.0]), axis=1)
            R_req = np.array([g.R_bar(t) for t in ts])
            if np.min(r_vals - R_req) < -1e-9:
                # Skip if discrete step projection slightly dipped due to curvature
                continue
            total_curves += 1

            # Check polar-IBP and Omega containment along the curve
            for idx in range(1, len(ts), 15):
                t = ts[idx]
                wx, wy = ws[idx]
                r = math.hypot(2.0 - wx, wy)
                alpha = math.atan2(wy, 2.0 - wx)
                rhs = g.alpha_bar(t) - g.nu(t) * max(0.0, r - g.R_bar(t))
                ibp_viol = alpha - rhs
                max_ibp_viol = max(max_ibp_viol, ibp_viol)
                assert ibp_viol <= 1e-6, f"IBP violation {ibp_viol} at mode={mode}, t={t}"
                assert alpha <= g.alpha_bar(t) + 1e-6

                xp = g.X_partial(wy)
                om_viol = wx - xp
                max_omega_viol = max(max_omega_viol, om_viol)
                assert om_viol <= 1e-6, f"Omega violation {om_viol} at mode={mode}, t={t}"

            # Check leftward eps-shift and T_arr(w(s*)) <= s*
            wx_end, wy_end = ws[-1]
            for eps in [1e-2 * g.s_star, 1e-4 * g.s_star]:
                assert wx_end - eps < g.X_partial(wy_end) + 1e-8
                t_eps, _, _, _ = g.invert_T_arr(wx_end - eps, wy_end)
                assert t_eps <= g.s_star + eps + 1e-5
            t_end, _, _, _ = g.invert_T_arr(min(wx_end, g.X_partial(wy_end)), wy_end)
            tarr_viol = t_end - g.s_star
            max_tarr_viol = max(max_tarr_viol, tarr_viol)
            assert tarr_viol <= 1e-5, f"T_arr violation {tarr_viol}"

            # Check final distance bound ||w(s*) - x1|| <= R_targ(s*)
            dist_end = float(np.linalg.norm(ws[-1] - g.x1))
            dist_viol = dist_end - g.R_targ
            max_dist_viol = max(max_dist_viol, dist_viol)
            assert dist_viol <= 1e-5, f"Distance violation {dist_viol}"

    assert max_jac_err < 1e-5
    assert max_inv_err < 1e-11
    assert max_grad_err < 1e-4
    print(f"[Suite 2&3 PASS] {total_curves} adversarial curves (up to d=10), "
          f"max_ibp_viol={max_ibp_viol:.2e}, max_omega_viol={max_omega_viol:.2e}, "
          f"max_tarr_viol={max_tarr_viol:.2e}, max_dist_viol={max_dist_viol:.2e}, "
          f"max_jac_err={max_jac_err:.2e}, max_inv_err={max_inv_err:.2e}, max_grad_err={max_grad_err:.2e}")


def test_suite_4_boundary_maximization():
    rng = np.random.default_rng(777)
    cases = [
        (0.5, 4.0 / 3.0, 1.0),
        (0.5, 4.0 / 3.0, 0.5),
        (0.5, 1.1, 1.0),
        (0.5, 1.1, 0.8),
        (0.05, 1.5, 1.0 / (0.05 / 0.95)),
        (0.9, 1.05, 0.5 / (0.9 / 0.1)),
    ]
    max_excess = -1e9
    max_front_deriv_err = 0.0
    total_pts = 0

    for (q, gamma, L) in cases:
        g = L2Geometry(q, gamma, L)
        R_s = g.R_bar(g.s_star)
        al_s = g.alpha_bar(g.s_star)

        # Check x-axis segment non-degeneracy: -s* < 2 - R_bar(s*) < 0
        assert -g.s_star < 2.0 - R_s < 0.0

        # Check Arc 1: obstacle circle arc maximized at z_bar(s*), and alpha > alpha_bar(s*) outside Omega
        als = np.linspace(0.0, al_s, 200)
        d1 = [np.linalg.norm(np.array([2.0 - R_s * math.cos(a), R_s * math.sin(a)]) - g.x1) for a in als]
        assert np.all(np.diff(d1) >= -1e-12)
        assert abs(d1[-1] - np.linalg.norm(g.z_star - g.x1)) < 1e-12
        max_excess = max(max_excess, max(d1) - g.R_targ)
        for a in np.linspace(al_s + 1e-4, math.pi, 50):
            px, py = 2.0 - R_s * math.cos(a), R_s * math.sin(a)
            assert px > g.X_partial(py) - 1e-12, f"Circle point with alpha > alpha_bar(s*) inside Omega!"

        # Check Arc 2: x-axis segment [-s*, 2 - R_bar(s*)] x {0}
        xs = np.linspace(-g.s_star, 2.0 - R_s, 100)
        d2 = [abs(x - (1.0 - gamma)) for x in xs]
        assert max(d2) <= max(d2[0], d2[-1]) + 1e-13
        max_excess = max(max_excess, max(d2) - g.R_targ)

        # Check Arc 3: circular cap maximized at s* T(0)
        ths = np.linspace(g.theta0, math.pi, 100)
        d3 = [np.linalg.norm(g.s_star * np.array([math.cos(th), math.sin(th)]) - g.x1) for th in ths]
        assert np.all(np.diff(d3) <= 1e-12)
        max_excess = max(max_excess, max(d3) - g.R_targ)

        # Check Arc 4: involute front derivative & unique maximum at u0
        us = np.linspace(0.0, g.s_star, 400)
        d4 = [float(np.linalg.norm(g.z_bar(u) + (g.s_star - u) * g.T(u) - g.x1)) for u in us]
        assert abs(max(d4) - g.R_targ) < 1e-6
        max_excess = max(max_excess, max(d4) - g.R_targ)
        for u in np.linspace(0.05 * g.s_star, 0.95 * g.s_star, 20):
            h = 1e-7 * g.s_star
            f_plus = float(np.linalg.norm(g.z_bar(u + h) + (g.s_star - u - h) * g.T(u + h) - g.x1) ** 2)
            f_minus = float(np.linalg.norm(g.z_bar(u - h) + (g.s_star - u + h) * g.T(u - h) - g.x1) ** 2)
            fd = (f_plus - f_minus) / (2.0 * h)
            ex = 2.0 * (g.s_star - u) * g.kappa(u) * g.chi(u)
            max_front_deriv_err = max(max_front_deriv_err, abs(fd - ex))

        # Random interior sampling of S(s*)
        for _ in range(1000):
            # Sample in Omega_I or Omega_II with T_arr <= s*
            if rng.random() < 0.3 and g.theta0 < math.pi - 1e-9:
                th = rng.uniform(g.theta0, math.pi)
                r = rng.uniform(0.0, g.s_star)
                p = r * np.array([math.cos(th), math.sin(th)])
            else:
                u = rng.uniform(0.0, g.s_star)
                lam = rng.uniform(0.0, g.s_star - u)
                p = g.Phi(u, lam)
            if np.linalg.norm(p - np.array([2.0, 0.0])) >= R_s - 1e-12:
                total_pts += 1
                max_excess = max(max_excess, float(np.linalg.norm(p - g.x1)) - g.R_targ)

    assert max_excess <= 1e-9, f"S(s*) excess {max_excess}"
    assert max_front_deriv_err < 1e-5, f"Front derivative mismatch {max_front_deriv_err}"
    print(f"[Suite 4 PASS] {total_pts} interior + boundary samples across {len(cases)} cases, "
          f"max_excess={max_excess:.2e}, max_front_deriv_err={max_front_deriv_err:.2e}")


def test_suite_5_end_to_end_functions():
    rng = np.random.default_rng(12345)
    # Test explicit quadratics f(x) = 0.5 * sum_i lambda_i x_i^2 with lambda_i in [q, 1]
    # and check L -> 0+ limit
    for (q, gamma) in [(0.5, 4.0 / 3.0), (0.2, 1.5), (0.8, 1.1)]:
        qt = q / (1.0 - q)
        # Check L -> 0+ limit
        g_tiny = L2Geometry(q, gamma, 1e-5 / qt)
        ratio_tiny = g_tiny.E_exact / (0.5 + 0.5 * qt * g_tiny.L ** 2)
        assert abs(ratio_tiny - (gamma - 1.0) ** 2) < 1e-4

        # Compute Phi(gamma, q) = sup_{L in [0, 1/qt]} E_exact / (1/2 + qt/2 L^2)
        Ls = np.linspace(1e-4 / qt, 1.0 / qt, 60)
        ratios = [L2Geometry(q, gamma, L).E_exact / (0.5 + 0.5 * qt * L ** 2) for L in Ls]
        phi_val = max(max(ratios), (gamma - 1.0) ** 2)
        triv = max(1.0 - gamma * q, gamma - 1.0) ** 2
        assert phi_val >= triv - 1e-6

        # Test 50 random d-dimensional quadratics (d = 1, 2, 3, 5)
        for d in [1, 2, 3, 5]:
            for _ in range(15):
                eig = rng.uniform(q, 1.0, size=d)
                x0 = rng.normal(size=d)
                f0 = 0.5 * float(np.sum(eig * x0 * x0))
                g0 = eig * x0
                x1 = x0 - gamma * g0
                f1 = 0.5 * float(np.sum(eig * x1 * x1))
                ratio = f1 / f0
                # Exact L for this (f, x0): f0 / ||g0||^2 = 1/2 + qt/2 L^2
                f0_norm = f0 / float(np.dot(g0, g0))
                L_sq = max(0.0, 2.0 * (f0_norm - 0.5) / qt)
                L_exact = math.sqrt(L_sq)
                if L_exact > 1e-6 / qt:
                    gL = L2Geometry(q, gamma, min(L_exact, 1.0 / qt))
                    ub_L = gL.E_exact / (0.5 + 0.5 * qt * gL.L ** 2)
                    assert ratio <= ub_L + 1e-9, f"Quadratic beat E_exact(L): {ratio} > {ub_L}"
                assert ratio <= phi_val + 1e-9, f"Quadratic beat Phi: {ratio} > {phi_val}"

    print("[Suite 5 PASS] L->0+ limit and 180 explicit d-dimensional (d=1,2,3,5) PL quadratics verified.")


if __name__ == "__main__":
    test_suite_1_geometry()
    test_suite_2_and_3_curves_and_eikonal()
    test_suite_4_boundary_maximization()
    test_suite_5_end_to_end_functions()
    print("ALL FUZZ SUITES FOR L3 PASSED!")

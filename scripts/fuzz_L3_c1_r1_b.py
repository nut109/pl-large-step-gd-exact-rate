import math
import sys
import numpy as np
from scipy import integrate, optimize

RNG = np.random.default_rng(20261220)


class L2Geometry:
    def __init__(self, q: float, gamma: float, L: float):
        self.q = float(q)
        self.gamma = float(gamma)
        self.L = float(L)
        self.qt = self.q / (1.0 - self.q)
        self.A = 1.0 + 0.5 * self.qt * self.L * self.L
        self.alpha_q = 2.0 * self.q / (1.0 + self.q)
        self.c = math.sqrt(self.qt * (self.qt + 0.5) / self.A)
        self.x1 = np.array([1.0 - self.gamma, 0.0], dtype=float)
        self.FL = self.F(self.L)
        self.theta0 = math.pi - math.atan2(math.sqrt(max(0.0, (1.0 - self.qt * self.L) * (1.0 + self.qt * self.L))), self.qt * self.L)

        # Unique s_vert in (0, L) where theta(s_vert) = pi/2
        arg = math.sqrt(self.alpha_q) * self.FL
        assert 0.0 < arg < math.pi / 2.0, f"Invalid arg={arg}"
        self.s_vert = self.L - math.sin(arg) / self.c
        assert 0.0 < self.s_vert < self.L

        # Check chi on (0, s_vert] for unique zero u_crit
        chi_sv = self.chi(self.s_vert)
        if chi_sv <= 0.0:
            # Find first point near 0 where chi > 0
            u_lo = 1e-12 * self.s_vert
            while self.chi(u_lo) <= 0.0 and u_lo > 1e-300:
                u_lo *= 0.1
            assert self.chi(u_lo) > 0.0
            self.u_crit = optimize.brentq(self.chi, u_lo, self.s_vert, xtol=1e-15, rtol=1e-14)
        else:
            self.u_crit = None

        # Unique s* in (0, s_vert) minimizing E(s)
        ep0 = self.E_prime(0.0)
        epsv = self.E_prime(self.s_vert)
        assert ep0 < 0.0 and epsv > 0.0, f"Bad signs: ep0={ep0}, epsv={epsv}"
        self.s_star = optimize.brentq(self.E_prime, 0.0, self.s_vert, xtol=1e-15, rtol=1e-14)
        self.u0 = self.u_crit if (self.u_crit is not None and self.u_crit < self.s_star) else self.s_star
        self.R_targ = float(np.linalg.norm(self.z_bar(self.u0) - self.x1)) + (self.s_star - self.u0)
        self.E_exact = 0.5 * self.qt * (self.L - self.s_star) ** 2 + 0.5 * self.R_targ ** 2

    def R_bar(self, s: float) -> float:
        tau = self.L - s
        return 2.0 * math.sqrt(max(0.0, self.A - 0.5 * self.qt * tau * tau))

    def R_bar_p(self, s: float) -> float:
        tau = self.L - s
        return self.qt * tau / math.sqrt(self.A - 0.5 * self.qt * tau * tau)

    def R_bar_pp(self, s: float) -> float:
        tau = self.L - s
        return -self.qt * self.A / ((self.A - 0.5 * self.qt * tau * tau) ** 1.5)

    def one_minus_ct2(self, s: float) -> float:
        # Exact cancellation-free 1 - c^2*(L - s)^2 = (1 - (qt*L)^2)/A + c^2*s*(2*L - s)
        rem0 = max(0.0, (1.0 - self.qt * self.L) * (1.0 + self.qt * self.L)) / self.A
        return rem0 + (self.c * self.c) * s * (2.0 * self.L - s)

    def F(self, tau: float) -> float:
        s = self.L - tau
        ct = min(1.0, max(0.0, self.c * tau))
        om = max(0.0, self.one_minus_ct2(s))
        sq = math.sqrt(om)
        phi = math.atan2(ct, sq)
        return phi / math.sqrt(self.alpha_q) - math.atan2(math.sqrt(self.alpha_q) * ct, sq)

    def alpha_bar(self, s: float) -> float:
        return self.FL - self.F(self.L - s)

    def alpha_bar_p(self, s: float) -> float:
        tau = self.L - s
        sq = math.sqrt(max(0.0, self.one_minus_ct2(s)))
        return math.sqrt(self.A) * sq / (2.0 * (self.A - 0.5 * self.qt * tau * tau))

    def nu(self, s: float) -> float:
        tau = self.L - s
        sq = math.sqrt(self.one_minus_ct2(s))
        return (self.qt * tau) / (2.0 * math.sqrt(self.A) * math.sqrt(self.A - 0.5 * self.qt * tau * tau) * sq)

    def theta(self, s: float) -> float:
        # Exact cancellation-free: theta(s) = theta0 - (acos(c*tau) - acos(c*L))/sqrt(alpha_q)
        # where acos(c*tau) = atan2(sqrt(1 - c^2*tau^2), c*tau)
        tau = self.L - s
        ct = max(0.0, self.c * tau)
        ac_s = math.atan2(math.sqrt(max(0.0, self.one_minus_ct2(s))), ct)
        ac_0 = math.atan2(math.sqrt(max(0.0, self.one_minus_ct2(0.0))), self.c * self.L)
        return self.theta0 - (ac_s - ac_0) / math.sqrt(self.alpha_q)

    def kappa(self, s: float) -> float:
        sq = math.sqrt(self.one_minus_ct2(s))
        return (2.0 * self.qt + 1.0) / (2.0 * math.sqrt(self.A) * sq)

    def z_bar(self, s: float) -> np.ndarray:
        R = self.R_bar(s)
        al = self.alpha_bar(s)
        # Cancellation-free 2 - R*cos(al) = (2 - R) + 2*R*sin(al/2)^2
        # and 2 - R = (4 - R^2)/(2 + R) = (4 - 4*(A - 0.5*qt*tau^2))/(2 + R)
        #           = -2*qt*(L^2 - tau^2)/(2 + R) = -2*qt*s*(2*L - s)/(2 + R)
        two_minus_R = -2.0 * self.qt * s * (2.0 * self.L - s) / (2.0 + R)
        sin_half = math.sin(0.5 * al)
        zx = two_minus_R + 2.0 * R * sin_half * sin_half
        return np.array([zx, R * math.sin(al)], dtype=float)

    def T(self, s: float) -> np.ndarray:
        th = self.theta(s)
        return np.array([math.cos(th), math.sin(th)], dtype=float)

    def N(self, s: float) -> np.ndarray:
        th = self.theta(s)
        return np.array([math.sin(th), -math.cos(th)], dtype=float)

    def chi(self, u: float) -> float:
        return float(np.dot(self.z_bar(u) - self.x1, self.N(u)))

    def xi(self, u: float) -> float:
        return float(np.dot(self.z_bar(u) - self.x1, self.T(u)))

    def H(self, s: float) -> float:
        if self.u_crit is not None and s >= self.u_crit:
            return float(np.linalg.norm(self.z_bar(self.u_crit) - self.x1)) + (s - self.u_crit)
        return float(np.linalg.norm(self.z_bar(s) - self.x1))

    def E_prime(self, s: float) -> float:
        if self.u_crit is not None and s >= self.u_crit:
            return -self.qt * (self.L - s) + self.H(s)
        return -self.qt * (self.L - s) + self.xi(s)

    def Phi(self, u: float, lam: float) -> np.ndarray:
        return self.z_bar(u) + lam * self.T(u)

    def X_gamma(self, y: float) -> float:
        y = abs(float(y))
        if y == 0.0:
            return 0.0
        zs = self.z_bar(self.s_star)
        if y <= zs[1]:
            u = optimize.brentq(lambda s: self.z_bar(s)[1] - y, 0.0, self.s_star, xtol=1e-15, rtol=1e-14)
            return float(self.z_bar(u)[0])
        th = self.theta(self.s_star)
        return float(zs[0] + (y - zs[1]) / math.tan(th))

    def T_arr_tilde(self, x: float, y: float):
        """Returns (T_arr(x, |y|), G(x, y), region) for (x, y) in Omega_tilde."""
        ay = abs(float(y))
        sgn = 1.0 if y >= 0.0 else -1.0
        if ay == 0.0:
            assert x <= 1e-12, f"Point ({x}, {y}) outside Omega_tilde"
            return -x, np.array([-1.0, 0.0]), "axis"
        # Check Omega_I if L < 1/qt
        is_sing = abs(self.qt * self.L - 1.0) < 1e-14
        if not is_sing:
            x_seam = ay / math.tan(self.theta0)
            if x <= x_seam + 1e-14:
                r = math.hypot(x, ay)
                return r, np.array([x / r, y / r]), "Omega_I"
        # Solve x(u; ay) = x on (0, u_max(ay)]
        zs = self.z_bar(self.s_star)
        if ay <= zs[1]:
            u_max = optimize.brentq(lambda s: self.z_bar(s)[1] - ay, 0.0, self.s_star, xtol=1e-15, rtol=1e-14)
        else:
            u_max = self.s_star
        x_right = self.z_bar(u_max)[0] + (ay - self.z_bar(u_max)[1]) / math.tan(self.theta(u_max))
        assert x <= x_right + 1e-11, f"Point ({x}, {y}) outside Omega_tilde: x_right={x_right}"
        if abs(x - x_right) <= 1e-12:
            u = u_max
        else:
            def x_of_u(u_val):
                z = self.z_bar(u_val)
                return float(z[0] + (ay - z[1]) / math.tan(self.theta(u_val))) - x
            if not is_sing:
                u_lo = 0.0
            else:
                u_lo = min(1e-12 * u_max, 1e-12)
                while x_of_u(u_lo) > 0.0 and u_lo > 1e-300:
                    u_lo *= 0.1
            u = optimize.brentq(x_of_u, u_lo, u_max, xtol=1e-300, rtol=1e-13)
        z = self.z_bar(u)
        Tu = self.T(u)
        lam = (ay - z[1]) / Tu[1]
        G = np.array([Tu[0], sgn * Tu[1]], dtype=float)
        return u + lam, G, "Omega_II"


def test_1_l2_identities():
    qs = [1e-3, 0.05, 0.2, 0.5, 0.8, 0.95, 0.999]
    g_fracs = [0.005, 0.1, 0.35, 0.5, 0.75, 0.95, 0.995]
    L_fracs = [1e-4, 0.05, 0.25, 0.6, 0.9, 0.999, 1.0]

    max_err_R_id = 0.0
    max_err_theta_id = 0.0
    max_err_zy_sv = 0.0
    max_err_speed = 0.0
    max_err_ode_chi = 0.0
    max_err_ode_xi = 0.0
    max_err_zy_decomp = 0.0
    max_err_cot_sum = 0.0
    min_Ep_sv_gap = 1e9
    min_theta_star_gap = 1e9
    min_alpha_star_gap = 1e9
    count_interior_u0 = 0
    count_boundary_u0 = 0

    for q in qs:
        qt = q / (1.0 - q)
        for gf in g_fracs:
            gamma = 1.0 + gf * (1.0 - q)
            for Lf in L_fracs:
                L = Lf / qt
                g = L2Geometry(q, gamma, L)
                if g.u0 < g.s_star:
                    count_interior_u0 += 1
                else:
                    count_boundary_u0 += 1

                # Exact identity at s_vert
                zy_sv = g.z_bar(g.s_vert)[1]
                rhs_sv = 2.0 * qt * (L - g.s_vert)
                max_err_zy_sv = max(max_err_zy_sv, abs(zy_sv - rhs_sv) / max(1.0, abs(rhs_sv)))
                min_Ep_sv_gap = min(min_Ep_sv_gap, g.E_prime(g.s_vert) - qt * (L - g.s_vert))

                min_theta_star_gap = min(min_theta_star_gap, g.theta(g.s_star) - math.pi / 2.0)
                min_alpha_star_gap = min(min_alpha_star_gap, math.pi / 2.0 - g.alpha_bar(g.s_star))

                # Cotangent identity at s*
                al_s = g.alpha_bar(g.s_star)
                th_s = g.theta(g.s_star)
                cot_lhs = 1.0 / math.tan(al_s) + 1.0 / math.tan(th_s)
                cot_rhs = math.sqrt(1.0 - g.R_bar_p(g.s_star) ** 2) / (math.sin(al_s) * math.sin(th_s))
                max_err_cot_sum = max(max_err_cot_sum, abs(cot_lhs - cot_rhs) / max(1.0, abs(cot_rhs)))

                # Interior checks on (0, s_vert)
                for frac in [0.05, 0.25, 0.5, 0.75, 0.95]:
                    s = frac * g.s_vert
                    h = 1e-6 * g.s_vert
                    # R*R' = 2*qt*(L-s)
                    max_err_R_id = max(max_err_R_id, abs(g.R_bar(s) * g.R_bar_p(s) - 2.0 * qt * (L - s)))
                    # theta(s) = pi - acos(R'(s)) - alpha_bar(s)
                    th_alt = math.pi - math.acos(g.R_bar_p(s)) - g.alpha_bar(s)
                    max_err_theta_id = max(max_err_theta_id, abs(g.theta(s) - th_alt))
                    # unit speed and tangent vector match
                    zb_p = (g.z_bar(s + h) - g.z_bar(s - h)) / (2.0 * h)
                    max_err_speed = max(max_err_speed, float(np.linalg.norm(zb_p - g.T(s))))
                    # nu decreasing
                    assert g.nu(s + h) < g.nu(s - h), "nu not strictly decreasing"
                    # ODE for chi and xi
                    chi_p = (g.chi(s + h) - g.chi(s - h)) / (2.0 * h)
                    xi_p = (g.xi(s + h) - g.xi(s - h)) / (2.0 * h)
                    scale = max(1.0, abs(g.kappa(s)))
                    max_err_ode_chi = max(max_err_ode_chi, abs(chi_p + g.kappa(s) * g.xi(s)) / scale)
                    max_err_ode_xi = max(max_err_ode_xi, abs(xi_p - (1.0 + g.kappa(s) * g.chi(s))) / scale)
                    # y-component decomposition
                    zy_rhs = g.xi(s) * math.sin(g.theta(s)) - g.chi(s) * math.cos(g.theta(s))
                    max_err_zy_decomp = max(max_err_zy_decomp, abs(g.z_bar(s)[1] - zy_rhs))
                    # Sign of chi implies xi > 0
                    if g.chi(s) <= 0.0:
                        assert g.xi(s) > 0.0

                # Check u0 property
                if g.u0 < g.s_star:
                    assert abs(g.chi(g.u0)) < 1e-11
                    assert g.xi(g.u0) > 0.0
                    assert abs(g.xi(g.u0) - float(np.linalg.norm(g.z_bar(g.u0) - g.x1))) < 1e-12

    print(f"[Test 1 PASS] 343 grid points (u0<s*: {count_interior_u0}, u0=s*: {count_boundary_u0})")
    print(f"  max_err_R_id={max_err_R_id:.2e}, max_err_theta_id={max_err_theta_id:.2e}, "
          f"max_err_zy_sv={max_err_zy_sv:.2e}, max_err_speed={max_err_speed:.2e}")
    print(f"  max_err_ode_chi={max_err_ode_chi:.2e}, max_err_ode_xi={max_err_ode_xi:.2e}, "
          f"max_err_zy_decomp={max_err_zy_decomp:.2e}, max_err_cot_sum={max_err_cot_sum:.2e}")
    print(f"  min(E'(s_vert)-qt(L-s_vert))={min_Ep_sv_gap:.2e}, "
          f"min(theta(s*)-pi/2)={min_theta_star_gap:.2e}, min(pi/2-alpha(s*))={min_alpha_star_gap:.2e}")
    assert max_err_R_id < 1e-11
    assert max_err_theta_id < 1e-11
    assert max_err_zy_sv < 1e-11
    assert max_err_speed < 1e-5
    assert max_err_ode_chi < 1e-5
    assert max_err_ode_xi < 1e-5
    assert max_err_zy_decomp < 1e-11
    assert max_err_cot_sum < 1e-11
    assert min_Ep_sv_gap >= -1e-12
    assert min_theta_star_gap > 0.0
    assert min_alpha_star_gap > 0.0


def generate_feasible_curve(g: L2Geometry, kind: str, n_steps: int = 400):
    """Generate a discrete 1-Lipschitz curve w(t) on [0, s*] with w(0)=(0,0) and ||w(t)-2e1|| >= R_bar(t)."""
    ts = np.linspace(0.0, g.s_star, n_steps + 1)
    dt = ts[1] - ts[0]
    w = np.zeros((n_steps + 1, 2), dtype=float)
    if kind == "extremizer":
        for i, t in enumerate(ts):
            if t <= g.u0:
                w[i] = g.z_bar(t)
            else:
                w[i] = g.z_bar(g.u0) + (t - g.u0) * g.T(g.u0)
        return ts, w
    elif kind == "rescaled_arc":
        c_al = RNG.uniform(0.0, 1.0)
        for i, t in enumerate(ts):
            R = g.R_bar(t)
            al = c_al * g.alpha_bar(t)
            w[i] = np.array([2.0 - R * math.cos(al), R * math.sin(al)])
        return ts, w
    elif kind == "axis_only":
        for i, t in enumerate(ts):
            w[i] = np.array([-t, 0.0])
        return ts, w
    elif kind == "high_d_proj":
        # Generate a 1-Lipschitz curve in R^d (d=5) staying outside ball B(2e1, R_bar(t)), then project
        d = int(RNG.integers(2, 8))
        z = np.zeros((n_steps + 1, d), dtype=float)
        c2 = np.zeros(d); c2[0] = 2.0
        for i in range(n_steps):
            t_next = ts[i + 1]
            # Random unit direction biased toward upper-left / outward
            v = RNG.normal(size=d)
            v[0] -= RNG.uniform(0.2, 2.0)
            v /= np.linalg.norm(v)
            step = RNG.uniform(0.6, 1.0) * dt
            cand = z[i] + step * v
            # If inside obstacle ball B(2e1, R_bar(t_next)), project radially outward while maintaining 1-Lip
            dist = float(np.linalg.norm(cand - c2))
            R_req = g.R_bar(t_next)
            if dist < R_req:
                # Move directly radially away from 2e1 from z[i]
                rad = z[i] - c2
                rad_n = float(np.linalg.norm(rad))
                rad_u = rad / rad_n
                # Pick tangential component orthogonal to rad_u to stay 1-Lip and hit R_req
                dr = max(0.0, R_req - rad_n)
                if dr >= dt:
                    cand = c2 + (rad_n + dt) * rad_u
                else:
                    # Find point on sphere of radius R_req at distance dt from z[i]
                    # Law of cosines: R_req^2 = rad_n^2 + dt^2 + 2*rad_n*a => radial advance a = (R_req^2 - rad_n^2 - dt^2)/(2*rad_n)
                    # Wait: better, take tangent direction u_perp
                    tang = v - np.dot(v, rad_u) * rad_u
                    tn = float(np.linalg.norm(tang))
                    if tn < 1e-12:
                        tang = np.zeros(d); tang[1] = 1.0
                    else:
                        tang /= tn
                    # Exact step along circle / outward: R_new^2 = (rad_n + dr_step)^2 + ds_perp^2 = R_req^2, dr_step^2 + ds_perp^2 = dt^2
                    # => 2*rad_n*dr_step + dt^2 = R_req^2 - rad_n^2 => dr_step = (R_req^2 - rad_n^2 - dt^2)/(2*rad_n)
                    dr_step = (R_req ** 2 - rad_n ** 2 - dt ** 2) / (2.0 * rad_n)
                    if abs(dr_step) >= dt:
                        cand = z[i] + dt * rad_u
                    else:
                        ds_perp = math.sqrt(max(0.0, dt ** 2 - dr_step ** 2))
                        cand = z[i] + dr_step * rad_u + ds_perp * tang
            z[i + 1] = cand
        for i in range(n_steps + 1):
            w[i] = np.array([z[i, 0], float(np.linalg.norm(z[i, 1:]))])
        return ts, w
    else:
        # Adversarial random 2D polar curve with speed <= 1 trying to maximize alpha or distance to x1
        r_curr = 2.0
        al_curr = 0.0
        w[0] = np.array([0.0, 0.0])
        mode = kind
        for i in range(n_steps):
            t_next = ts[i + 1]
            R_next = g.R_bar(t_next)
            # Minimum required dr
            dr_min = max(-dt, R_next - r_curr)
            if dr_min > dt:
                dr = dt
            else:
                if mode == "hug_then_sprint":
                    if i < n_steps // 2:
                        dr = dr_min
                    else:
                        dr = RNG.uniform(dr_min, dt)
                elif mode == "zigzag_axis":
                    if i % 30 < 15:
                        dr = max(dr_min, dt * RNG.uniform(0.8, 1.0))
                    else:
                        dr = dr_min
                else:
                    dr = RNG.uniform(dr_min, dt)
            # Max angular step keeping chord length <= dt:
            # r_next^2 + r_curr^2 - 2 r_next r_curr cos(dal) <= dt^2
            r_next = r_curr + dr
            cos_max = (r_next ** 2 + r_curr ** 2 - dt ** 2) / (2.0 * r_next * r_curr)
            cos_max = min(1.0, max(-1.0, cos_max))
            dal_max = math.acos(cos_max)
            if mode == "zigzag_axis" and (i % 30 < 15):
                dal = -min(al_curr, dal_max)  # push down onto y=0 axis!
            else:
                dal = RNG.uniform(-min(al_curr, dal_max), dal_max)
                if RNG.random() < 0.7:
                    dal = dal_max  # push aggressively upward!
            al_next = max(0.0, al_curr + dal)
            r_curr, al_curr = r_next, al_next
            w[i + 1] = np.array([2.0 - r_curr * math.cos(al_curr), r_curr * math.sin(al_curr)])
        return ts, w


def test_2_3_4_curves_eikonal_and_boundary():
    configs = [
        (0.5, 4.0 / 3.0, 0.978),        # u0 = s*, near optimal L at (0.5, 4/3)
        (0.5, 4.0 / 3.0, 1.0),          # L = 1/qt singular endpoint!
        (0.5, 1.08, 1.0),               # u0 < s* AND L = 1/qt!
        (0.5, 1.08, 0.85),              # u0 < s* AND L < 1/qt!
        (0.25, 1.6, 3.0),               # L = 1/qt = 3.0
        (0.25, 1.15, 2.5),              # u0 < s*
        (0.8, 1.05, 0.25),              # high q, u0 < s*, L = 1/qt = 0.25
        (0.8, 1.15, 0.18),              # high q, u0 = s*
        (0.1, 1.5, 5.0),                # low q
        (0.9, 1.02, 1.0 / 9.0),         # very high q, L = 1/qt
    ]

    max_polar_ibp_viol = -1e9
    max_omega_viol = -1e9
    max_tarr_viol = -1e9
    max_dist_viol = -1e9
    max_grad_err = 0.0
    max_seam_grad_err = 0.0
    max_axis_grad_err = 0.0
    max_extr_gap = 0.0
    max_inv_deriv_err = 0.0

    for (q, gamma, L) in configs:
        g = L2Geometry(q, gamma, L)
        is_sing = abs(g.qt * L - 1.0) < 1e-13

        # --- Test 3A: Eikonal gradient check in interior, on seam ray, and on negative x-axis ---
        eps_fd = 1e-6
        # Interior points in Omega_II
        for _ in range(15):
            u = RNG.uniform(0.05 * g.s_star, 0.95 * g.s_star)
            lam = RNG.uniform(0.05 * g.s_star, 1.2 * g.s_star)
            p = g.Phi(u, lam)
            val, G, reg = g.T_arr_tilde(p[0], p[1])
            assert abs(val - (u + lam)) < 1e-10
            vx_p, _, _ = g.T_arr_tilde(p[0] + eps_fd, p[1])
            vx_m, _, _ = g.T_arr_tilde(p[0] - eps_fd, p[1])
            vy_p, _, _ = g.T_arr_tilde(p[0], p[1] + eps_fd)
            vy_m, _, _ = g.T_arr_tilde(p[0], p[1] - eps_fd)
            grad_fd = np.array([(vx_p - vx_m) / (2 * eps_fd), (vy_p - vy_m) / (2 * eps_fd)])
            max_grad_err = max(max_grad_err, float(np.linalg.norm(grad_fd - G)))
            assert abs(float(np.linalg.norm(G)) - 1.0) < 1e-12

        # Seam ray {lam * T(0)} when L < 1/qt
        if not is_sing:
            for lam in [0.2 * g.s_star, 0.7 * g.s_star]:
                p = lam * g.T(0.0)
                val, G, _ = g.T_arr_tilde(p[0], p[1])
                assert abs(val - lam) < 1e-11
                vx_p, _, _ = g.T_arr_tilde(p[0] + eps_fd, p[1])
                vx_m, _, _ = g.T_arr_tilde(p[0] - eps_fd, p[1])
                vy_p, _, _ = g.T_arr_tilde(p[0], p[1] + eps_fd)
                vy_m, _, _ = g.T_arr_tilde(p[0], p[1] - eps_fd)
                grad_fd = np.array([(vx_p - vx_m) / (2 * eps_fd), (vy_p - vy_m) / (2 * eps_fd)])
                max_seam_grad_err = max(max_seam_grad_err, float(np.linalg.norm(grad_fd - G)))

        # Negative x-axis {(x, 0): x < 0} for BOTH L < 1/qt and L = 1/qt!
        for lam in [0.15 * g.s_star, 0.8 * g.s_star]:
            x0 = -lam
            val, G, _ = g.T_arr_tilde(x0, 0.0)
            assert abs(val - lam) < 1e-12
            vx_p, _, _ = g.T_arr_tilde(x0 + eps_fd, 0.0)
            vx_m, _, _ = g.T_arr_tilde(x0 - eps_fd, 0.0)
            vy_p, _, _ = g.T_arr_tilde(x0, eps_fd)
            vy_m, _, _ = g.T_arr_tilde(x0, -eps_fd)
            grad_fd = np.array([(vx_p - vx_m) / (2 * eps_fd), (vy_p - vy_m) / (2 * eps_fd)])
            # Note: for L = 1/qt, sin(theta(u)) ~ O(y^{1/3}), so dy finite diff is O(eps^{1/3}) -> use smaller eps for check
            if is_sing:
                eps_y = 1e-5 * g.s_star
                vy_p2, G_p2, _ = g.T_arr_tilde(x0, eps_y)
                vy_m2, G_m2, _ = g.T_arr_tilde(x0, -eps_y)
                assert abs(vy_p2 - vy_m2) < 1e-13  # even symmetry
                # Verify one-sided y-derivative -> 0 and G(x0, +-eps_y) -> (-1, 0)
                assert abs((vy_p2 - val) / eps_y) < 1e-3, f"dy={abs((vy_p2 - val) / eps_y)}"
                assert float(np.linalg.norm(G_p2 - G)) < 1e-3
                assert float(np.linalg.norm(G_m2 - G)) < 1e-3
                grad_fd[1] = (vy_p2 - vy_m2) / (2 * eps_y)
            max_axis_grad_err = max(max_axis_grad_err, float(np.linalg.norm(grad_fd - G)))

        # --- Test 4: Boundary arcs and involute front maximization ---
        # Involute front derivative and monotonicity of ||p(u)-2e1||
        us = np.linspace(1e-5 * g.s_star, (1.0 - 1e-5) * g.s_star, 120)
        prev_r2 = 1e9
        for u in us:
            pu = g.Phi(u, g.s_star - u)
            r2 = float(np.linalg.norm(pu - np.array([2.0, 0.0])))
            assert r2 <= prev_r2 + 1e-11 and r2 >= g.R_bar(g.s_star) - 1e-11
            prev_r2 = r2
            du = 1e-7 * g.s_star
            f_p = float(np.sum((g.Phi(u + du, g.s_star - (u + du)) - g.x1) ** 2))
            f_m = float(np.sum((g.Phi(u - du, g.s_star - (u - du)) - g.x1) ** 2))
            df_fd = (f_p - f_m) / (2.0 * du)
            df_ex = 2.0 * (g.s_star - u) * g.kappa(u) * g.chi(u)
            max_inv_deriv_err = max(max_inv_deriv_err, abs(df_fd - df_ex) / max(1.0, abs(df_ex)))
            dist_u = float(np.linalg.norm(pu - g.x1))
            max_dist_viol = max(max_dist_viol, dist_u - g.R_targ)

        # Obstacle circle arc
        for al in np.linspace(0.0, g.alpha_bar(g.s_star), 40):
            p = np.array([2.0 - g.R_bar(g.s_star) * math.cos(al), g.R_bar(g.s_star) * math.sin(al)])
            t_val, _, _ = g.T_arr_tilde(p[0], p[1])
            assert t_val <= g.s_star + 1e-10
            assert float(np.linalg.norm(p - g.x1)) <= float(np.linalg.norm(g.z_bar(g.s_star) - g.x1)) + 1e-11
            max_dist_viol = max(max_dist_viol, float(np.linalg.norm(p - g.x1)) - g.R_targ)

        # Circular cap
        for th in np.linspace(g.theta0, math.pi, 30):
            p = g.s_star * np.array([math.cos(th), math.sin(th)])
            assert float(np.linalg.norm(p - np.array([2.0, 0.0]))) >= g.R_bar(g.s_star) - 1e-11
            assert float(np.linalg.norm(p - g.x1)) <= float(np.linalg.norm(g.s_star * g.T(0.0) - g.x1)) + 1e-11
            max_dist_viol = max(max_dist_viol, float(np.linalg.norm(p - g.x1)) - g.R_targ)

        # x-axis segment
        for x_ax in np.linspace(-g.s_star, 2.0 - g.R_bar(g.s_star), 30):
            p = np.array([x_ax, 0.0])
            max_dist_viol = max(max_dist_viol, float(np.linalg.norm(p - g.x1)) - g.R_targ)

        # --- Test 2 & 3B: Adversarial 1-Lipschitz curves ---
        kinds = ["extremizer", "axis_only", "rescaled_arc", "rescaled_arc",
                 "hug_then_sprint", "hug_then_sprint", "zigzag_axis", "zigzag_axis",
                 "random_polar", "random_polar", "high_d_proj", "high_d_proj", "high_d_proj"]
        for kind in kinds:
            ts, w = generate_feasible_curve(g, kind, n_steps=300)
            # Check 1-Lipschitz and obstacle feasibility (up to discretization eps)
            steps = np.linalg.norm(np.diff(w, axis=0), axis=1)
            dt = ts[1] - ts[0]
            assert np.max(steps) <= dt + 1e-11, f"Not 1-Lip: {np.max(steps)} > {dt}"
            for i in range(1, len(ts)):
                t = ts[i]
                r = float(np.linalg.norm(w[i] - np.array([2.0, 0.0])))
                Rb = g.R_bar(t)
                assert r >= Rb - 1e-11, f"kind={kind} cfg={(q,gamma,L)} i={i} t={t} r={r} Rb={Rb} diff={r-Rb}"
                al = math.atan2(w[i, 1], 2.0 - w[i, 0])
                rhs_ibp = g.alpha_bar(t) - g.nu(t) * max(0.0, r - Rb)
                max_polar_ibp_viol = max(max_polar_ibp_viol, al - rhs_ibp)
                # Omega containment
                Xg = g.X_gamma(w[i, 1])
                max_omega_viol = max(max_omega_viol, w[i, 0] - Xg)
            # Arrival time and distance at s*
            t_arr_end, _, _ = g.T_arr_tilde(w[-1, 0], w[-1, 1])
            max_tarr_viol = max(max_tarr_viol, t_arr_end - g.s_star)
            d_end = float(np.linalg.norm(w[-1] - g.x1))
            max_dist_viol = max(max_dist_viol, d_end - g.R_targ)
            if kind == "extremizer":
                max_extr_gap = max(max_extr_gap, abs(d_end - g.R_targ), abs(t_arr_end - g.s_star))

    print(f"[Tests 2-4 PASS] 10 configs x 13 curves + Eikonal + boundary arcs")
    print(f"  max_polar_ibp_viol={max_polar_ibp_viol:.2e} (should be <= 1e-4 discret.)")
    print(f"  max_omega_viol={max_omega_viol:.2e}, max_tarr_viol={max_tarr_viol:.2e}")
    print(f"  max_dist_viol={max_dist_viol:.2e}, max_extr_gap={max_extr_gap:.2e}")
    print(f"  max_grad_err={max_grad_err:.2e}, max_seam_grad_err={max_seam_grad_err:.2e}, "
          f"max_axis_grad_err={max_axis_grad_err:.2e}, max_inv_deriv_err={max_inv_deriv_err:.2e}")
    assert max_polar_ibp_viol < 2e-3
    assert max_omega_viol < 2e-3
    assert max_tarr_viol < 2e-3
    assert max_dist_viol < 2e-3
    assert max_extr_gap < 1e-10
    assert max_grad_err < 1e-4
    assert max_seam_grad_err < 1e-4
    assert max_axis_grad_err < 1e-4
    assert max_inv_deriv_err < 1e-4


def test_5_singular_asymptotics_and_L0_limit():
    # Verify O(delta^2) and O(delta^{-1/2}) bounds explicitly at L = 1/qt
    for q in [0.1, 0.5, 0.9]:
        qt = q / (1.0 - q)
        L = 1.0 / qt
        gamma = 1.0 + 0.5 * (1.0 - q)
        g = L2Geometry(q, gamma, L)
        for delta in [1e-2 * L, 1e-4 * L, 1e-6 * L, 1e-8 * L]:
            h_max = (2.0 + delta) - g.R_bar(delta)
            bound_h = 0.5 * qt * g.A * delta * delta
            assert 0.0 <= h_max <= bound_h + 1e-15, f"h_max={h_max} > {bound_h}"
            nu_d = g.nu(delta)
            bound_nu = 1.0 / (2.0 * math.sqrt(g.A * g.c * delta))
            assert 0.0 < nu_d <= bound_nu * (1.0 + 1e-12), f"nu_d={nu_d} > {bound_nu}"
            assert nu_d * h_max <= (qt * math.sqrt(g.A) / (4.0 * math.sqrt(g.c))) * (delta ** 1.5) + 1e-14

    # Verify L -> 0+ limit gives (gamma - 1)^2
    for (q, gamma) in [(0.2, 1.5), (0.5, 4.0 / 3.0), (0.8, 1.1)]:
        qt = q / (1.0 - q)
        L_tiny = 1e-5 / qt
        g = L2Geometry(q, gamma, L_tiny)
        ratio = g.E_exact / (0.5 + 0.5 * qt * L_tiny * L_tiny)
        assert abs(ratio - (gamma - 1.0) ** 2) < 1e-7

    print("[Test 5 PASS] Singular boundary O(delta^2)*O(delta^{-1/2}) = O(delta^{3/2}) and L->0+ limit verified.")


def test_6_continuous_time_curves():
    """Verify exact continuous-time 1-Lipschitz curves (r(t) = R_bar(t) + h(t) >= R_bar(t) for ALL t)
    including at the singular endpoint L = 1/qt, achieving machine-level zero violation."""
    configs = [
        (0.5, 4.0 / 3.0, 0.978),
        (0.5, 4.0 / 3.0, 1.0),    # singular L = 1/qt
        (0.5, 1.08, 1.0),         # singular L = 1/qt AND u0 < s*
        (0.25, 1.15, 2.5),        # u0 < s*
        (0.8, 1.05, 0.25),        # high q, singular L = 1/qt, u0 < s*
    ]
    max_ibp_v = -1e9
    max_om_v = -1e9
    max_tarr_v = -1e9
    max_dist_v = -1e9

    for (q, gamma, L) in configs:
        g = L2Geometry(q, gamma, L)
        # Parameterize smooth h(t) >= 0 with h(0)=0 and |R_bar'(t) + h'(t)| <= 1 everywhere on [0, s*].
        # Note: since 1 - R_bar'(t) >= 0 and = O(t) near 0 when L=1/qt, choosing
        # h'(t) = a * (1 - R_bar'(t)) * sin^2(omega * t) or piecewise smooth in [-(R_bar'(t)+0.5), 1 - R_bar'(t)]
        # guarantees r'(t) = R_bar'(t) + h'(t) in [-1, 1] and h(t) >= 0 EVERYWHERE in continuous time!
        profiles = [
            ("zero_h", lambda t: 0.0),
            ("max_sprint_half", lambda t: 0.5 * (1.0 - g.R_bar_p(t))),
            ("osc_positive", lambda t: 0.85 * (1.0 - g.R_bar_p(t)) * (math.sin(7.0 * t / g.s_star) ** 2)),
            ("bump_up_down", lambda t: (0.7 * (1.0 - g.R_bar_p(t))) if t < 0.5 * g.s_star else (-0.3 * (1.0 - g.R_bar_p(t)))),
            ("near_max_radial", lambda t: 0.95 * (1.0 - g.R_bar_p(t)) * (t / g.s_star)),
        ]
        for pname, hp_fn in profiles:
            # Integrate [h(t), alpha(t)] from t=0 to s* with alpha'(t) = sqrt(1 - (R_bar'(t) + h'(t))^2) / (R_bar(t) + h(t))
            # For bump_up_down ensure h stays >= 0 by checking
            def rhs(t, y):
                h_val, al_val = y[0], y[1]
                hp = hp_fn(t)
                if h_val <= 0.0 and hp < 0.0:
                    hp = 0.0
                rp = g.R_bar_p(t) + hp
                rp = max(-1.0, min(1.0, rp))
                r_val = g.R_bar(t) + max(0.0, h_val)
                # Use cancellation-free 1 - rp^2 = (1 - rp)*(1 + rp)
                one_m_rp2 = max(0.0, (1.0 - rp) * (1.0 + rp))
                alp = math.sqrt(one_m_rp2) / r_val
                return [hp, alp]

            t_eval = np.linspace(0.0, g.s_star, 60)
            sol = integrate.solve_ivp(rhs, (0.0, g.s_star), [0.0, 0.0], t_eval=t_eval,
                                      method="DOP853", rtol=1e-11, atol=1e-13)
            assert sol.success, f"ODE failed for {pname}"
            for k in range(1, len(t_eval)):
                t = float(t_eval[k])
                h_val = max(0.0, float(sol.y[0, k]))
                al_val = float(sol.y[1, k])
                r_val = g.R_bar(t) + h_val
                rhs_ibp = g.alpha_bar(t) - g.nu(t) * h_val
                max_ibp_v = max(max_ibp_v, al_val - rhs_ibp)
                wx = 2.0 - r_val * math.cos(al_val)
                wy = r_val * math.sin(al_val)
                Xg = g.X_gamma(wy)
                max_om_v = max(max_om_v, wx - Xg)
            # Final point at s*
            h_end = max(0.0, float(sol.y[0, -1]))
            al_end = float(sol.y[1, -1])
            r_end = g.R_bar(g.s_star) + h_end
            w_end = np.array([2.0 - r_end * math.cos(al_end), r_end * math.sin(al_end)])
            t_arr_end, _, _ = g.T_arr_tilde(w_end[0], w_end[1])
            max_tarr_v = max(max_tarr_v, t_arr_end - g.s_star)
            max_dist_v = max(max_dist_v, float(np.linalg.norm(w_end - g.x1)) - g.R_targ)

    print(f"[Test 6 PASS] Continuous-time exact ODE curves (25 runs incl. singular L=1/qt):")
    print(f"  max_ibp_v={max_ibp_v:.2e}, max_om_v={max_om_v:.2e}, "
          f"max_tarr_v={max_tarr_v:.2e}, max_dist_v={max_dist_v:.2e}")
    assert max_ibp_v < 1e-8
    assert max_om_v < 1e-8
    assert max_tarr_v < 1e-8
    assert max_dist_v < 1e-8


if __name__ == "__main__":
    test_1_l2_identities()
    test_2_3_4_curves_eikonal_and_boundary()
    test_5_singular_asymptotics_and_L0_limit()
    test_6_continuous_time_curves()
    print("ALL L3 FUZZ CHECKS PASSED!")

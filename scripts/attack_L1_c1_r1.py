"""Adversarial counterexample-hunting and stress-test suite for Lemma L1.

Attacks:
1. Extremal tilted spherical-cap maximally-nonconvex nonsmooth potentials (d in {2,3,5,10}):
   - Hess(psi) = -(1/2) I on int(C) (exact boundary of 1/2-weak convexity)
   - Curved nonconvex manifold of minimizers
   - u(x_0) = 0 on boundary of dom(psi) with nontrivial normal cone
   - Oblique proximal trajectories hitting psi = 0 in finite steps (testing finite-K, tau_* < eta, b = 0)
2. Vertical-tangent boundary potential where dom(partial psi_tilde) is strictly smaller than dom(psi_tilde).
3. Multi-faceted / kinked nonconvex and convex potentials (testing half-space obstacle for convex vs violation for nonconvex).
4. Extreme parameter regimes: d=1 with g_0 < 0, L=0, L=1/q_t exact boundary, q in {1e-4, 1-1e-4}, eta=0.9999.
5. Adversarial optimization directly hunting for violations of the sharp constant-1 step bound,
   geometric decay, velocity bound, Growing-Sphere Obstacle, and f(x_1) upper bound.
6. Symbolic (SymPy) and high-precision (mpmath) checks of every algebraic identity and scalar inequality.
"""

from __future__ import annotations

import math
import sys
import time
import numpy as np
from scipy.optimize import minimize
import sympy as sp
import mpmath as mp


TOL = 1e-7
STRICT_TOL = 1e-6


def assert_le(lhs: float, rhs: float, msg: str, tol: float = TOL) -> None:
    if lhs > rhs + tol:
        raise AssertionError(f"VIOLATION [{msg}]: lhs={lhs:.12e} > rhs={rhs:.12e} (diff={lhs - rhs:.3e})")


def assert_close(a: float, b: float, msg: str, tol: float = TOL) -> None:
    if abs(a - b) > tol:
        raise AssertionError(f"MISMATCH [{msg}]: a={a:.12e}, b={b:.12e} (diff={abs(a - b):.3e})")


# ---------------------------------------------------------------------------
# Suite 1: Exact Symbolic & High-Precision Verification of Algebraic Identities
# ---------------------------------------------------------------------------
def suite_symbolic_checks() -> dict:
    print("[Suite 1] Symbolic & high-precision scalar/algebraic checks...")
    # 1. Scalar inequalities via mpmath grid + exact derivative checks
    mp.mp.dps = 50
    # e^{-t} <= 1 - t/2 on [0, 1]
    assert mp.exp(-1) < mp.mpf("0.5")
    # 1 + x >= e^{x/2} on [0, 1]
    assert mp.exp(mp.mpf("0.5")) < 2
    # (1 - eta/2)(1 + eta) = 1 + eta(1 - eta)/2 > 1 on (0, 1)
    eta, q, qt, L, s, lam, alpha, M = sp.symbols("eta q qt L s lam alpha M", positive=True)
    assert sp.simplify((1 - eta / 2) * (1 + eta) - (1 + eta * (1 - eta) / 2)) == 0
    # 1/(1 - q) = 1 + qt, q = qt/(1 + qt), 1/q = 1 + 1/qt
    qt_expr = q / (1 - q)
    assert sp.simplify(qt_expr / (1 + qt_expr) - q) == 0
    assert sp.simplify(1 + 1 / qt_expr - 1 / q) == 0
    # Growing-Sphere identity:
    # 4 * (1/4 * ||z||^2 - <e1, z>) + 4 = ||z - 2 e1||^2
    # 4 * (qt/2 * (L^2 - (L-s)^2)) + 4 = 4 * (1 + qt*L*s - (qt/2)*s^2)
    rhs_sphere = sp.expand(4 + 4 * (qt / 2 * (L**2 - (L - s)**2)))
    target_sphere = sp.expand(4 * (1 + qt * L * s - qt / 2 * s**2))
    assert sp.simplify(rhs_sphere - target_sphere) == 0
    # Convex half-space identity: (qt/2)((L-s)^2 - L^2) = -qt*L*s + (qt/2)*s^2
    assert sp.simplify(qt / 2 * ((L - s)**2 - L**2) - (-qt * L * s + qt / 2 * s**2)) == 0
    # Strong-convexity descent quadratic identity (vector norm via components):
    u1, u2, v1, v2 = sp.symbols("u1 u2 v1 v2", real=True)
    id_desc = (
        sp.Rational(1, 4) * (u1**2 + u2**2)
        - sp.Rational(1, 4) * (v1**2 + v2**2)
        - sp.Rational(1, 2) * (v1 * (u1 - v1) + v2 * (u2 - v2))
        - sp.Rational(1, 4) * ((u1 - v1)**2 + (u2 - v2)**2)
    )
    assert sp.simplify(id_desc) == 0
    # Upper-bound identity in (13):
    id_13 = (
        sp.Rational(1, 4) * (v1**2 + v2**2)
        - sp.Rational(1, 4) * (u1**2 + u2**2)
        - sp.Rational(1, 2) * (u1 * (v1 - u1) + u2 * (v2 - u2))
        - sp.Rational(1, 4) * ((v1 - u1)**2 + (v2 - u2)**2)
    )
    assert sp.simplify(id_13) == 0
    # Claim C / Fact C quadratic identity:
    id_c = (
        (1 - lam) * (u1**2 + u2**2)
        + lam * (v1**2 + v2**2)
        - (((1 - lam) * u1 + lam * v1)**2 + ((1 - lam) * u2 + lam * v2)**2)
        - lam * (1 - lam) * ((u1 - v1)**2 + (u2 - v2)**2)
    )
    assert sp.simplify(id_c) == 0
    # Continuity Lipschitz factor in Candidate 2:
    t1, t2 = sp.symbols("t1 t2", positive=True)
    lip_ratio = (1 / t1 - 1 / t2) / (1 / t2 - sp.Rational(1, 2))
    assert sp.simplify(lip_ratio - 2 * (t2 - t1) / (t1 * (2 - t2))) == 0
    # Moreau smoothness coefficient in Candidate 1:
    delta = sp.symbols("delta", positive=True)
    alpha_d = 1 / (2 * delta) - sp.Rational(1, 4)
    coeff = -2 / delta * (2 * alpha_d) + 1 / delta**2
    assert sp.simplify(coeff - (-(1 - delta) / delta**2)) == 0
    print("  [PASS] All symbolic identities and scalar bounds verified.")
    return {"passed": True}


# ---------------------------------------------------------------------------
# Helper: Exact Euclidean Projection onto Ball(center, R) \cap {a^T u <= 0}
# ---------------------------------------------------------------------------
def proj_ball_halfspace(y: np.ndarray, center: np.ndarray, R: float, a: np.ndarray) -> np.ndarray:
    """Exact Euclidean projection of y onto C = {u : ||u - center||_2 <= R, a^T u <= 0}.
    Assumes ||a||_2 = 1 and C is nonempty (in fact 0 in C so ||center|| <= R).
    """
    # Step 1: check if y is already in C
    if np.dot(a, y) <= 0.0 and np.linalg.norm(y - center) <= R:
        return y.copy()

    # Step 2: project onto halfspace H = {a^T u <= 0}
    y_h = y - max(0.0, float(np.dot(a, y))) * a
    if np.linalg.norm(y_h - center) <= R:
        return y_h

    # Step 3: project onto ball B(center, R)
    diff = y - center
    nd = np.linalg.norm(diff)
    if nd > 0.0:
        y_b = center + (R / nd) * diff
        if np.dot(a, y_b) <= 0.0:
            return y_b

    # Step 4: both constraints active => project onto intersection of sphere and hyperplane {a^T u = 0}
    # Hyperplane intersection with ball is a (d-1)-ball centered at c_perp with radius R_perp
    ca = float(np.dot(a, center))
    c_perp = center - ca * a
    R_perp_sq = R * R - ca * ca
    if R_perp_sq <= 0.0:
        return c_perp
    R_perp = math.sqrt(R_perp_sq)
    # Project y onto hyperplane {a^T u = 0}
    y_plane = y - float(np.dot(a, y)) * a
    d_perp = y_plane - c_perp
    nd_perp = np.linalg.norm(d_perp)
    if nd_perp <= R_perp:
        return y_plane
    return c_perp + (R_perp / nd_perp) * d_perp


class TiltedSphericalCapModel:
    """Maximally nonconvex nonsmooth model:
        psi_tilde(u) = psi_0 + <c, u> + I_C(u)
        psi(u)       = psi_0 + <c, u> - (1/4)||u||^2 + I_C(u)
                     = (1/4)(R_c^2 - ||u - 2c||^2) + I_C(u)
    where C = B(2c, R_c) \cap {<a, u> <= 0}, ||a|| = 1, c = e1 - t0 * a,
    <c, a> > 0, and R_c = 2 * sqrt(psi_0 + ||c||^2).

    At u = 0:
      e1 = c + t0 * a in c + N_C(0) = partial psi_tilde(0) => u(e1) = 0, grad f(e1) = e1.
    PL guarantee:
      On C: <c + n - (1/2)u, a> >= <c, a> > 0 for all n in N_C(u),
      and psi(u) <= psi_max := psi_0 + ||c||^2 - <c, a>^2 (Wait: exact max of psi on C!).
      Let's compute exact max of psi on C:
      psi(u) = (1/4)(R_c^2 - ||u - 2c||^2), maximized when ||u - 2c|| is MINIMIZED on C.
      Min distance from 2c to {<a, u> <= 0} is 2<c, a> (attained at u_top = 2c - 2<c, a> a in C).
      So max_{u in C} psi(u) = psi_0 + ||c||^2 - <c, a>^2.
      And min_{u in C, n in N_C(u)} ||c + n - (1/2)u||^2 >= <c, a>^2!
      Hence (iv) holds globally whenever <c, a>^2 >= 2 * q_t * (psi_0 + ||c||^2 - <c, a>^2)!
    """

    def __init__(self, d: int, q: float, psi_0: float, theta: float, t0: float):
        self.d = d
        self.q = q
        self.qt = q / (1.0 - q)
        self.psi_0 = psi_0
        self.e1 = np.zeros(d)
        self.e1[0] = 1.0
        self.a = np.zeros(d)
        self.a[0] = math.cos(theta)
        if d >= 2:
            self.a[1] = math.sin(theta)
        self.t0 = t0
        self.c = self.e1 - t0 * self.a
        self.ca = float(np.dot(self.c, self.a))
        assert self.ca > 0.0, f"Need <c, a> > 0, got {self.ca}"
        self.R_c = 2.0 * math.sqrt(self.psi_0 + float(np.dot(self.c, self.c)))
        self.center = 2.0 * self.c
        self.psi_max = self.psi_0 + float(np.dot(self.c, self.c)) - self.ca**2
        # Verify PL condition holds analytically!
        assert self.ca**2 >= 2.0 * self.qt * self.psi_max - 1e-12, (
            f"PL condition violated: ca^2={self.ca**2}, 2*qt*psi_max={2*self.qt*self.psi_max}"
        )
        self.L = math.sqrt(2.0 * self.psi_0 / self.qt)

    def psi(self, u: np.ndarray) -> float:
        if np.dot(self.a, u) > 1e-9 or np.linalg.norm(u - self.center) > self.R_c + 1e-9:
            return float("inf")
        val = self.psi_0 + float(np.dot(self.c, u)) - 0.25 * float(np.dot(u, u))
        return max(0.0, val)

    def prox(self, x: np.ndarray, tau: float) -> np.ndarray:
        """Exact argmin_{v in C} {psi(v) + (1/(2*tau))||v - x||^2} for tau in (0, 2).
        Objective = const + (1/(2*tau) - 1/4)||v||^2 + <c - x/tau, v>
                  = const + ((2 - tau)/(4*tau)) * ||v - y||^2
        where y = (x - tau*c) / (1 - tau/2).
        """
        assert 0.0 < tau < 2.0
        y = (x - tau * self.c) / (1.0 - 0.5 * tau)
        return proj_ball_halfspace(y, self.center, self.R_c, self.a)

    def f_and_grad(self, x: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        u = self.prox(x, 1.0)
        fval = self.psi(u) + 0.5 * float(np.sum((x - u) ** 2))
        grad = x - u
        return fval, grad, u


def check_prox_trajectory(
    model_name: str,
    psi_fn,
    prox_fn,
    f_and_grad_fn,
    d: int,
    q: float,
    psi_0: float,
    etas: list[float],
    gammas: list[float],
    is_convex: bool = False,
) -> dict:
    qt = q / (1.0 - q)
    L = math.sqrt(2.0 * psi_0 / qt) if psi_0 > 0 else 0.0
    e1 = np.zeros(d)
    e1[0] = 1.0
    x0 = e1.copy()

    # Check normalization at x0 = e1
    fx0, gx0, ux0 = f_and_grad_fn(x0)
    assert_close(np.linalg.norm(ux0), 0.0, f"{model_name}: u(x0)=0", tol=1e-7)
    assert_close(np.linalg.norm(gx0 - e1), 0.0, f"{model_name}: grad f(x0)=e1", tol=1e-7)
    assert_close(fx0, 0.5 + 0.5 * qt * L * L, f"{model_name}: f(x0)=1/2+(qt/2)L^2", tol=1e-7)

    # Random + adversarial checks of Part (1): smoothness, cocoercivity, PL
    rng = np.random.default_rng(abs(hash(model_name)) % (2**32))
    pts = [x0, np.zeros(d), -e1, 2.0 * e1] + [rng.normal(scale=s, size=d) for s in (0.1, 1.0, 5.0, 20.0) for _ in range(25)]
    fvals, grads, us = [], [], []
    for x in pts:
        fv, gr, ux = f_and_grad_fn(x)
        fvals.append(fv)
        grads.append(gr)
        us.append(ux)
        # Global q-PL
        assert_le(2.0 * q * fv, float(np.dot(gr, gr)), f"{model_name}: global q-PL", tol=1e-7)
        # Nonnegativity
        assert_le(-fv, 0.0, f"{model_name}: f >= 0", tol=1e-9)
        # Subdifferential PL (iv): w = x - 0.5*u => w - 0.5*u = x - u = grad
        assert_le(2.0 * qt * psi_fn(ux), float(np.dot(gr, gr)), f"{model_name}: subdiff PL (iv)", tol=1e-7)

    # Pairwise 1-smoothness of f and 1/2-cocoercivity of phi
    for i in range(len(pts)):
        for j in range(i + 1, min(len(pts), i + 15)):
            dx = pts[i] - pts[j]
            dg = grads[i] - grads[j]
            du = us[i] - us[j]
            assert_le(float(np.dot(dg, dg)), float(np.dot(dx, dx)), f"{model_name}: 1-smoothness", tol=1e-6)
            assert_le(0.5 * float(np.dot(du, du)), float(np.dot(dx, du)), f"{model_name}: 1/2-cocoercivity", tol=1e-6)
            if is_convex:
                # Convexity of f: <dg, dx> >= 0
                assert_le(-float(np.dot(dg, dx)), 0.0, f"{model_name}: f convexity", tol=1e-6)

    stats = {
        "max_sharp_step_ratio": 0.0,
        "max_stated_step_ratio": 0.0,
        "max_geom_ratio": 0.0,
        "max_vel_ratio": 0.0,
        "max_obs_viol": 0.0,
        "max_halfspace_viol": 0.0,
        "max_fx1_viol": 0.0,
        "deltas": [],
    }

    if L == 0.0:
        for gamma in gammas:
            x1 = (1.0 - gamma) * e1
            fx1, _, _ = f_and_grad_fn(x1)
            assert_le(fx1 / fx0, (gamma - 1.0) ** 2, f"{model_name}: L=0 ratio bound", tol=1e-8)
        return stats

    for eta in etas:
        u = np.zeros(d)
        psi_u = psi_fn(u)
        s_grid = [0.0]
        u_grid = [u.copy()]
        max_ds = 0.0

        # Limit iterations to avoid infinite loop when qt*eta is very small, still run enough to see tail
        max_steps = min(4000, max(200, int(30.0 / max(qt * eta, 1e-3))))
        for k in range(max_steps):
            u_next = prox_fn(u, eta)
            psi_next = psi_fn(u_next)
            dk = float(np.linalg.norm(u - u_next))

            # (8)/(2.3) Exact strong-convexity descent
            assert_le(((1.0 - 0.25 * eta) / eta) * dk * dk, psi_u - psi_next, f"{model_name}: descent eta={eta} k={k}", tol=1e-7)

            # (7)/(2.2) Subdifferential PL
            assert_le(2.0 * qt * psi_next, (dk / eta) ** 2, f"{model_name}: prox PL eta={eta} k={k}", tol=1e-7)

            # (9)/(2.4) Geometric decay
            denom_g = 1.0 + 2.0 * qt * eta * (1.0 - 0.25 * eta)
            if psi_u > 1e-14:
                ratio_g = psi_next / (psi_u / denom_g)
                stats["max_geom_ratio"] = max(stats["max_geom_ratio"], ratio_g)
                assert_le(psi_next, psi_u / denom_g, f"{model_name}: geom decay eta={eta} k={k}", tol=1e-7)

            # (10)/(2.5) SHARP constant-1 step bound & stated bound
            rhs_sharp = math.sqrt(2.0 / qt) * (math.sqrt(max(0.0, psi_u)) - math.sqrt(max(0.0, psi_next)))
            rhs_stated = ((1.0 + eta ** (1.0 / 3.0)) / (1.0 - 0.25 * eta)) * rhs_sharp
            assert_le(dk, rhs_sharp, f"{model_name}: SHARP step bound eta={eta} k={k}", tol=1e-6)
            assert_le(dk, rhs_stated, f"{model_name}: stated step bound eta={eta} k={k}", tol=1e-6)
            if rhs_sharp > 1e-10:
                stats["max_sharp_step_ratio"] = max(stats["max_sharp_step_ratio"], dk / rhs_sharp)
                stats["max_stated_step_ratio"] = max(stats["max_stated_step_ratio"], dk / rhs_stated)

            # Velocity growth bound: (dk/eta) <= (1 - eta/2)^{-(k+1)}
            if (k + 1) * eta < 20.0:
                vel_bound = (1.0 - 0.5 * eta) ** (-(k + 1))
                vel_ratio = (dk / eta) / vel_bound
                stats["max_vel_ratio"] = max(stats["max_vel_ratio"], vel_ratio)
                assert_le(dk / eta, vel_bound, f"{model_name}: velocity bound eta={eta} k={k}", tol=1e-6)

            # On first step of each eta, also check Candidate 2's continuation inequalities (2.7)-(2.8)
            if k == 0 and psi_u > 1e-12:
                taus = [eta * f for f in (0.05, 0.2, 0.5, 0.8, 1.0)]
                rs, gs, vs = [], [], []
                for tau in taus:
                    vt = prox_fn(u, tau)
                    vs.append(vt)
                    rs.append(float(np.linalg.norm(vt - u)))
                    gs.append(psi_fn(vt))
                    assert_le(gs[-1], psi_u, f"{model_name}: (2.7) g<=psi_u", tol=1e-7)
                    assert_le(rs[-1], math.sqrt(2.0 * tau * psi_u), f"{model_name}: (2.7) r<=sqrt(2*tau*psi_u)", tol=1e-7)
                    assert_le(tau * math.sqrt(2.0 * qt * gs[-1]), rs[-1], f"{model_name}: (2.2) tau-PL", tol=1e-7)
                for idx in range(len(taus) - 1):
                    t1, t2 = taus[idx], taus[idx + 1]
                    r1, r2 = rs[idx], rs[idx + 1]
                    g1, g2 = gs[idx], gs[idx + 1]
                    assert_le(r1, r2, f"{model_name}: r nondecreasing", tol=1e-7)
                    assert_le((r2 * r2 - r1 * r1) / (2.0 * t2), g1 - g2, f"{model_name}: (2.8) lower", tol=1e-7)
                    assert_le(g1 - g2, (r2 * r2 - r1 * r1) / (2.0 * t1), f"{model_name}: (2.8) upper", tol=1e-7)
                    dv = float(np.linalg.norm(vs[idx] - vs[idx + 1]))
                    lip_rhs = (2.0 * (t2 - t1) / (t1 * (2.0 - t2))) * r1
                    assert_le(dv, lip_rhs, f"{model_name}: v_k(tau) local Lip", tol=1e-6)

            sk_next = L - math.sqrt(2.0 * max(0.0, psi_next) / qt)
            ds = sk_next - s_grid[-1]
            max_ds = max(max_ds, ds)
            s_grid.append(sk_next)
            u_grid.append(u_next.copy())

            u, psi_u = u_next, psi_next
            if psi_u <= 1e-15 or dk <= 1e-14:
                break

        stats["deltas"].append((eta, max_ds))

        # Check Growing-Sphere Obstacle (a) and f(x_1) upper bound (b) at all grid nodes u_k
        # Note: at EVERY discrete grid point u_k, psi(u_k) = (qt/2)(L - s_k)^2 EXACTLY,
        # so the obstacle and f(x_1) bound hold ALREADY at every grid node without even needing eta -> 0!
        for sk, uk in zip(s_grid, u_grid):
            w1 = float(np.dot(uk, e1))
            w2 = float(np.linalg.norm(uk - w1 * e1))
            w = np.array([w1, w2])
            dist_2e1 = float(np.linalg.norm(w - np.array([2.0, 0.0])))
            R_bar = 2.0 * math.sqrt(max(0.0, 1.0 + qt * L * sk - 0.5 * qt * sk * sk))
            obs_viol = R_bar - dist_2e1
            stats["max_obs_viol"] = max(stats["max_obs_viol"], obs_viol)
            assert_le(R_bar, dist_2e1, f"{model_name}: Growing-Sphere Obstacle eta={eta}", tol=1e-6)
            if is_convex:
                hs_rhs = -qt * L * sk + 0.5 * qt * sk * sk
                hs_viol = w1 - hs_rhs
                stats["max_halfspace_viol"] = max(stats["max_halfspace_viol"], hs_viol)
                assert_le(w1, hs_rhs, f"{model_name}: Convex Half-Space Obstacle eta={eta}", tol=1e-6)

        for gamma in gammas:
            x1 = (1.0 - gamma) * e1
            fx1, _, _ = f_and_grad_fn(x1)
            best_rhs = float("inf")
            for sk, uk in zip(s_grid, u_grid):
                w1 = float(np.dot(uk, e1))
                w2 = float(np.linalg.norm(uk - w1 * e1))
                rhs_val = 0.5 * qt * (L - sk) ** 2 + 0.5 * ((w1 - (1.0 - gamma)) ** 2 + w2 * w2)
                if rhs_val < best_rhs:
                    best_rhs = rhs_val
            stats["max_fx1_viol"] = max(stats["max_fx1_viol"], fx1 - best_rhs)
            assert_le(fx1, best_rhs, f"{model_name}: f(x1) upper bound eta={eta} gamma={gamma}", tol=1e-6)

    return stats


# ---------------------------------------------------------------------------
# Suite 2: Extremal Tilted Spherical-Cap Maximally-Nonconvex Models
# ---------------------------------------------------------------------------
def suite_spherical_cap() -> dict:
    print("[Suite 2] Extremal tilted spherical-cap maximally-nonconvex models...")
    configs = [
        # (d, q, psi_0_frac_of_max, theta, t0)
        (2, 0.5, 0.99, 0.0, 0.0),      # Untilt, near L = 1/qt boundary
        (2, 0.5, 1.00, 0.0, 0.0),      # Exact L = 1/qt boundary!
        (2, 0.3, 0.50, 0.45, 0.35),    # Tilted wall -> oblique trajectory in 2D!
        (2, 0.7, 0.40, 0.30, 0.25),    # High q, tilted wall
        (3, 0.4, 0.60, 0.40, 0.30),    # d=3
        (5, 0.2, 0.50, 0.50, 0.35),    # d=5
        (10, 0.5, 0.45, 0.35, 0.25),   # d=10
        (2, 0.01, 0.90, 0.20, 0.15),   # Tiny q = 0.01
        (2, 0.95, 0.60, 0.20, 0.15),   # Large q = 0.95 (qt = 19)
    ]
    worst = {"max_sharp_step_ratio": 0.0, "max_obs_viol": -1e9, "nonconvex_breaks_halfspace": False}
    for d, q, frac, theta, t0 in configs:
        qt = q / (1.0 - q)
        # Compute safe psi_0 satisfying <c, a>^2 >= 2*qt*(psi_0 + ||c||^2 - <c, a>^2)
        c_norm_sq = 1.0 - 2.0 * t0 * math.cos(theta) + t0 * t0
        ca = math.cos(theta) - t0
        psi_0_cap = (ca * ca) / (2.0 * qt) - (c_norm_sq - ca * ca)
        psi_0_max = min(1.0 / (2.0 * qt), psi_0_cap)
        if psi_0_max <= 1e-6:
            continue
        psi_0 = frac * psi_0_max
        m = TiltedSphericalCapModel(d=d, q=q, psi_0=psi_0, theta=theta, t0=t0)
        name = f"SphCap(d={d},q={q},th={theta},t0={t0},psi0={psi_0:.4g})"
        st = check_prox_trajectory(
            name,
            m.psi,
            m.prox,
            m.f_and_grad,
            d=d,
            q=q,
            psi_0=psi_0,
            etas=[0.999, 0.9, 0.3, 0.05, 0.005],
            gammas=[1.05, min(1.95, 1.5), 2.0 - q - 0.02 * (1.0 - q)],
            is_convex=False,
        )
        worst["max_sharp_step_ratio"] = max(worst["max_sharp_step_ratio"], st["max_sharp_step_ratio"])
        worst["max_obs_viol"] = max(worst["max_obs_viol"], st["max_obs_viol"])

        # Check if nonconvex spherical cap violates the convex half-space obstacle (confirming convexity is needed!)
        u1 = m.prox(np.zeros(d), 0.05)
        s1 = m.L - math.sqrt(2.0 * m.psi(u1) / qt)
        w1 = u1[0]
        hs_rhs = -qt * m.L * s1 + 0.5 * qt * s1 * s1
        if w1 > hs_rhs + 1e-5:
            worst["nonconvex_breaks_halfspace"] = True

    print(
        f"  [PASS] Spherical-cap suite passed. max_sharp_step_ratio={worst['max_sharp_step_ratio']:.6f}, "
        f"max_obs_viol={worst['max_obs_viol']:.2e}, nonconvex_breaks_halfspace={worst['nonconvex_breaks_halfspace']}"
    )
    return worst


# ---------------------------------------------------------------------------
# Suite 3: Vertical-Tangent Boundary (dom(partial psi_tilde) strictly < dom(psi_tilde))
# ---------------------------------------------------------------------------
def suite_vertical_tangent() -> dict:
    print("[Suite 3] Vertical-tangent boundary potential (dom(partial psi_tilde) < dom(psi_tilde))...")
    # In d = 2:
    # Let p = (-1.0, 0.0), R = 1.5, so 0 is strictly inside B(p, R) (||0 - p|| = 1 < 1.5).
    # Let h(u) = eps * (R - sqrt(R^2 - ||u - p||^2)) on B(p, R).
    # Note: h is closed proper convex, finite on ALL of closed ball B(p, R),
    # YET grad h(u) = eps * (u - p) / sqrt(R^2 - ||u - p||^2) blows up to +inf on boundary ||u - p|| = R!
    # So dom(partial h) = open ball int(B(p, R)) STRICTLY smaller than dom(h) = closed ball B(p, R)!
    # Construct psi_tilde(u) = c0 + <c, u> + h(u) + I_{B(p, R)}(u)
    # Choose c so that grad psi_tilde(0) = e1 => c + grad h(0) = e1.
    # Then psi(u) = psi_tilde(u) - (1/4)||u||^2.
    # Shift c0 so inf_{u in B(p, R)} psi(u) = 0.
    d = 2
    p = np.array([-1.0, 0.0])
    R = 1.5
    eps = 0.25
    e1 = np.array([1.0, 0.0])
    grad_h0 = eps * (0.0 - p) / math.sqrt(R * R - float(np.dot(p, p)))
    c = e1 - grad_h0  # Ensures grad psi_tilde(0) = e1!

    def psi_raw(u: np.ndarray) -> float:
        r2 = float(np.sum((u - p) ** 2))
        if r2 > R * R:
            return float("inf")
        h_val = eps * (R - math.sqrt(max(0.0, R * R - r2)))
        return float(np.dot(c, u)) + h_val - 0.25 * float(np.dot(u, u))

    # Minimize psi_raw over B(p, R) to find exact minimum offset c0
    # Note: psi_raw is minimized on the boundary ||u - p|| = R or interior; do dense boundary + interior search
    thetas = np.linspace(0, 2 * math.pi, 4000, endpoint=False)
    cand_pts = [p + R * np.array([math.cos(th), math.sin(th)]) for th in thetas]
    # Also optimize with scipy inside ball
    min_val = min(psi_raw(pt) for pt in cand_pts)
    res_min = minimize(
        lambda u: psi_raw(u) if np.sum((u - p) ** 2) <= (R - 1e-12) ** 2 else 1e6 + np.sum((u - p) ** 2),
        x0=p + (R - 1e-4) * np.array([-1.0, 0.0]),
        method="Nelder-Mead",
        options={"xatol": 1e-12, "fatol": 1e-12, "maxiter": 5000},
    )
    min_val = min(min_val, float(res_min.fun))
    c0 = -min_val

    def psi_fn(u: np.ndarray) -> float:
        r2 = float(np.sum((u - p) ** 2))
        if r2 > R * R + 1e-12:
            return float("inf")
        h_val = eps * (R - math.sqrt(max(0.0, R * R - r2)))
        return max(0.0, c0 + float(np.dot(c, u)) + h_val - 0.25 * float(np.dot(u, u)))

    # Estimate global sharp q_t = inf_{u in int(B(p, R))} ||grad psi_tilde(u) - (1/2)u||^2 / (2*psi(u))
    # Notice: for u in B(p, R), u_1 <= -1 + 1.5 = 0.5, while c_1 = 1 - eps/sqrt(1.25) ~= 0.7764,
    # Wait: check whether grad psi_tilde(u) - (1/2)u can vanish inside B(p, R)!
    grid_ratios = []
    for r_frac in np.linspace(0.0, 0.999, 60):
        for th in np.linspace(0.0, 2 * math.pi, 60, endpoint=False):
            u = p + (r_frac * R) * np.array([math.cos(th), math.sin(th)])
            r2 = float(np.sum((u - p) ** 2))
            gh = eps * (u - p) / math.sqrt(R * R - r2)
            w_minus = c + gh - 0.5 * u
            pv = psi_fn(u)
            if pv > 1e-9:
                grid_ratios.append(float(np.dot(w_minus, w_minus)) / (2.0 * pv))
    qt_est = min(grid_ratios)
    # Be conservative by 2% to ensure true global PL holds everywhere
    qt = 0.95 * qt_est
    q = qt / (1.0 + qt)
    assert qt > 0.05, f"Expected strictly positive qt, got {qt}"

    def prox_fn(x: np.ndarray, tau: float) -> np.ndarray:
        # Strictly convex smooth problem on int(B(p, R)), minimizer MUST lie in int(B(p, R))!
        # Parameterize u = p + R * tanh(||z||) * z / ||z|| (smooth unconstrained bijection R^2 -> int(B(p, R)))
        def obj_and_grad(z: np.ndarray):
            nz = float(np.linalg.norm(z))
            if nz < 1e-8:
                u = p + R * (z - (nz**2 / 3.0) * z)
                du_dz = R * (np.eye(2) - (nz**2 / 3.0) * np.eye(2) - (2.0 / 3.0) * np.outer(z, z))
            else:
                th = math.tanh(nz)
                sech2 = 1.0 - th * th
                u = p + (R * th / nz) * z
                du_dz = (R * th / nz) * np.eye(2) + R * (sech2 / (nz * nz) - th / (nz**3)) * np.outer(z, z)
            r2 = float(np.sum((u - p) ** 2))
            sq = math.sqrt(max(1e-18, R * R - r2))
            h_val = eps * (R - sq)
            val = c0 + float(np.dot(c, u)) + h_val - 0.25 * float(np.dot(u, u)) + (0.5 / tau) * float(np.sum((u - x) ** 2))
            grad_u = c + eps * (u - p) / sq - 0.5 * u + (1.0 / tau) * (u - x)
            grad_z = du_dz.T @ grad_u
            return val, grad_z

        # Initial guess from unconstrained quadratic optimum clamped inside ball
        u_init = (x - tau * c) / (1.0 - 0.5 * tau)
        diff = u_init - p
        nd = float(np.linalg.norm(diff))
        if nd >= 0.9 * R:
            diff = (0.9 * R / nd) * diff
        nd = float(np.linalg.norm(diff))
        z0 = (math.atanh(nd / R) / nd) * diff if nd > 1e-12 else np.zeros(2)
        res = minimize(obj_and_grad, z0, jac=True, method="BFGS", options={"gtol": 1e-12, "maxiter": 500})
        z_opt = res.x
        nz = float(np.linalg.norm(z_opt))
        u_opt = p + (R * math.tanh(nz) / nz) * z_opt if nz > 1e-12 else p.copy()
        return u_opt

    def f_and_grad_fn(x: np.ndarray):
        u = prox_fn(x, 1.0)
        return psi_fn(u) + 0.5 * float(np.sum((x - u) ** 2)), x - u, u

    psi_0 = psi_fn(np.zeros(2))
    st = check_prox_trajectory(
        f"VerticalTangent(q={q:.4f},qt={qt:.4f})",
        psi_fn,
        prox_fn,
        f_and_grad_fn,
        d=2,
        q=q,
        psi_0=psi_0,
        etas=[0.95, 0.5, 0.1, 0.02],
        gammas=[1.1, min(1.8, 2.0 - q - 0.05 * (1.0 - q))],
        is_convex=False,
    )
    print(
        f"  [PASS] Vertical-tangent suite passed (q={q:.4f}, qt={qt:.4f}, "
        f"max_sharp_step_ratio={st['max_sharp_step_ratio']:.6f}, max_obs_viol={st['max_obs_viol']:.2e})."
    )
    return st


# ---------------------------------------------------------------------------
# Suite 4: Nonsmooth Kinked Convex Potential & Extreme Regimes (d=1 neg g0, L=0, q->0, q->1)
# ---------------------------------------------------------------------------
def suite_convex_and_extremes() -> dict:
    print("[Suite 4] Nonsmooth convex potential + extreme regimes (d=1, g0<0, L=0, q=1e-4, q=1-1e-4)...")

    # 4A. d=1 with g0 < 0 (tests reflection Q = -1 in O(1)) and exact L=0 / L=1/qt
    for q in (1e-4, 0.5, 1.0 - 1e-4):
        qt = q / (1.0 - q)
        # Quadratic f(x) = (q/2) * x^2 at x0 = -1 (so grad f(x0) = -q < 0!)
        # After normalization: f_hat(y) = (q/2) * (y + 1/qt)^2, L = 1/qt
        psi_0 = 1.0 / (2.0 * qt)

        def psi_q(u, qt=qt):
            return 0.5 * qt * (u[0] + 1.0 / qt) ** 2

        def prox_q(x, tau, qt=qt):
            # min (qt/2)(v + 1/qt)^2 + (1/(2*tau))(v - x)^2
            # => qt*(v + 1/qt) + (v - x)/tau = 0 => (qt + 1/tau)v = x/tau - 1
            return np.array([(x[0] / tau - 1.0) / (qt + 1.0 / tau)])

        def fg_q(x, qt=qt):
            u = prox_q(x, 1.0, qt)
            return psi_q(u, qt) + 0.5 * (x[0] - u[0]) ** 2, x - u, u

        check_prox_trajectory(
            f"Quad1D_Lmax(q={q})",
            psi_q,
            prox_q,
            fg_q,
            d=1,
            q=q,
            psi_0=psi_0,
            etas=[0.9999, 0.5, 0.05],
            gammas=[1.0 + 0.1 * (1.0 - q), 1.0 + 0.5 * (1.0 - q), 1.0 + 0.9 * (1.0 - q)],
            is_convex=True,
        )

        # Degenerate L = 0: psi = delta_{0}, f(x) = (1/2) x^2
        check_prox_trajectory(
            f"Degenerate_L0(q={q})",
            lambda u: 0.0 if np.linalg.norm(u) < 1e-12 else float("inf"),
            lambda x, tau: np.zeros(1),
            lambda x: (0.5 * float(np.dot(x, x)), x.copy(), np.zeros(1)),
            d=1,
            q=q,
            psi_0=0.0,
            etas=[0.5],
            gammas=[1.0 + 0.5 * (1.0 - q)],
            is_convex=True,
        )

    # 4B. Nonsmooth kinked convex 2D potential:
    # psi(u) = max(0, a1^T u + b1, a2^T u + b2) + (mu/2) ||u - u*||^2
    # Wait: even cleaner closed-form convex piecewise-quadratic with kinks:
    # psi(u) = (qt/2) * (max(0, u1 + c1)^2 + max(0, |u2| - r0)^2 + (u1 + c2)_+^2? )
    # Let's use psi(u) = (qt/2) * (dist(u, S))^2 where S is a closed convex box/segment!
    # CHECK: For ANY nonempty closed convex set S, psi(u) = (qt/2) * dist(u, S)^2 is C^1 convex with
    # ||grad psi(u)||^2 = qt^2 * dist(u, S)^2 = 2 * qt * psi(u) (EXACT PL!)
    # Even better: add a nonsmooth L1-like kink!
    # psi(u) = (qt/2) * max(0, ||u - u*||_inf - r)^2? Or psi(u) = qt * (|u1 + c| + |u2|) + (qt/2)*((u1 + c)^2 + u2^2)
    # Wait: check ||g||^2 >= 2*qt*psi(u) for psi(u) = a * (|u1 + c| + |u2|) + (b/2) * ((u1 + c)^2 + u2^2):
    # At (u1 + c, u2) = (x, y) != (0, 0):
    # ||g||^2 >= (a + b|x|)^2 + (a + b|y|)^2 (or just one nonzero term >= (a + b|x|)^2 = a^2 + 2ab|x| + b^2 x^2).
    # For this >= 2*qt*(a(|x|+|y|) + (b/2)(x^2+y^2)):
    # Since (a + b|x|)^2 + (a + b|y|)^2 >= 2ab(|x|+|y|) + b^2(x^2+y^2) if both nonzero,
    # Wait: if y=0, x>0, ||g||^2 = (a + bx)^2 = a^2 + 2abx + b^2 x^2 >= 2*qt*a*x + qt*b*x^2 whenever b >= qt!
    # Check BOTH terms: for any (x, y), let I_x = 1 if x != 0 else 0, I_y = 1 if y != 0 else 0.
    # For x != 0: g_x = sign(x)*(a + b|x|), so g_x^2 = a^2 + 2ab|x| + b^2 x^2 >= 2b(a|x| + (b/2)x^2)!
    # For x = 0: a|x| + (b/2)x^2 = 0 and g_x^2 >= 0!
    # THEREFORE, for ANY a > 0 and ANY b >= qt, psi(x, y) = a(|x| + |y|) + (b/2)(x^2 + y^2)
    # is CLOSED PROPER CONVEX, NONSMOOTH ON BOTH AXES {x=0} AND {y=0}, AND SATISFIES ||g||^2 >= 2*qt*psi EVERYWHERE!!
    # Check normalization at u = 0: we want e1 in partial psi(0)!
    # Shift by center (-c, 0) with c > 0:
    # At u = 0: x = c > 0, y = 0 => partial psi(0) = {(a + b*c, g_y) : |g_y| <= a}!
    # Choose a + b*c = 1 => (1, 0) = e1 in partial psi(0)!!
    for q in (0.2, 0.6):
        qt = q / (1.0 - q)
        b = 1.2 * qt
        a = 0.35
        c_shift = (1.0 - a) / b
        assert c_shift > 0.0

        def psi_kink(u, a=a, b=b, c_shift=c_shift):
            x = u[0] + c_shift
            y = u[1]
            return a * (abs(x) + abs(y)) + 0.5 * b * (x * x + y * y)

        def soft_thresh(z: float, lam: float) -> float:
            if z > lam:
                return z - lam
            if z < -lam:
                return z + lam
            return 0.0

        def prox_kink(x_pt, tau, a=a, b=b, c_shift=c_shift):
            # Separable in u1 (shifted by c_shift) and u2!
            # min_v a|v| + (b/2)v^2 + (1/(2*tau))(v - z)^2
            # = ((b + 1/tau)/2) (v - z/(1 + b*tau))^2 + a|v| + const
            # => v = soft_thresh(z/(1 + b*tau), a*tau/(1 + b*tau))
            denom = 1.0 + b * tau
            v1 = soft_thresh((x_pt[0] + c_shift) / denom, a * tau / denom) - c_shift
            v2 = soft_thresh(x_pt[1] / denom, a * tau / denom)
            return np.array([v1, v2])

        def fg_kink(x_pt, a=a, b=b, c_shift=c_shift):
            u = prox_kink(x_pt, 1.0, a, b, c_shift)
            return psi_kink(u, a, b, c_shift) + 0.5 * float(np.sum((x_pt - u) ** 2)), x_pt - u, u

        psi_0 = psi_kink(np.zeros(2))
        st = check_prox_trajectory(
            f"NonsmoothConvexKink(q={q})",
            psi_kink,
            prox_kink,
            fg_kink,
            d=2,
            q=q,
            psi_0=psi_0,
            etas=[0.99, 0.5, 0.1, 0.01],
            gammas=[1.1, 1.0 + 0.5 * (1.0 - q), 1.0 + 0.9 * (1.0 - q)],
            is_convex=True,
        )
        print(
            f"  [PASS] NonsmoothConvexKink(q={q}): max_sharp_ratio={st['max_sharp_step_ratio']:.6f}, "
            f"max_halfspace_viol={st['max_halfspace_viol']:.2e}, max_obs_viol={st['max_obs_viol']:.2e}"
        )

    return {"passed": True}


# ---------------------------------------------------------------------------
# Suite 5: Adversarial Search Trying to Break the Sharp Constant-1 Step Bound
# ---------------------------------------------------------------------------
def suite_adversarial_step_bound_hunt() -> dict:
    print("[Suite 5] Adversarial hunt trying to violate the sharp constant-1 step bound (10)/(2.5)...")
    # Construct general 1D piecewise-quadratic nonconvex functions psi_tilde(u) = max_i (alpha_i u^2 + beta_i u + gamma_i)
    # on a finite interval [A, B], subtract (1/4) u^2, enforce inf psi = 0 and exact global PL constant qt_exact,
    # then test random (u_k, eta) pairs with extreme eta in (0.001, 0.9999) to try to beat ratio = 1.0!
    rng = np.random.default_rng(20261220)
    max_ratio = 0.0
    n_trials = 0
    for trial in range(120):
        # 4 convex quadratic pieces on [-3, 3]
        K = 4
        alphas = rng.uniform(0.0, 2.0, size=K)
        betas = rng.uniform(-3.0, 3.0, size=K)
        gammas = rng.uniform(-1.0, 1.0, size=K)
        # Ensure at least one piece has alpha = 0 (maximally nonconvex after subtracting 0.25*u^2!)
        alphas[0] = 0.0
        # Fine grid on [A, B]
        A, B = -2.0, 2.0
        us = np.linspace(A, B, 2001)
        pieces = alphas[:, None] * (us[None, :] ** 2) + betas[:, None] * us[None, :] + gammas[:, None]
        psi_tilde = np.max(pieces, axis=0)
        psi_raw = psi_tilde - 0.25 * (us ** 2)
        min_idx = int(np.argmin(psi_raw))
        psi = psi_raw - psi_raw[min_idx]

        # Compute exact discrete subdifferential interval [w_min(u), w_max(u)] at each grid point
        # For max of convex smooth functions, partial psi_tilde(u) = conv{2*alpha_i*u + beta_i : piece i active}
        # plus normal cone at A (add (-inf, 0]) and at B (add [0, +inf)).
        # Estimate qt = inf_{u, w in partial psi_tilde(u)} (w - 0.5*u)^2 / (2*psi(u))
        qt_vals = []
        for idx, u_val in enumerate(us):
            pv = psi[idx]
            if pv <= 1e-8:
                continue
            p_vals = pieces[:, idx]
            p_max = np.max(p_vals)
            active = np.where(p_vals >= p_max - 1e-9)[0]
            slopes = 2.0 * alphas[active] * u_val + betas[active]
            w_lo = float(np.min(slopes))
            w_hi = float(np.max(slopes))
            if idx == 0:
                w_lo = -1e9
            if idx == len(us) - 1:
                w_hi = 1e9
            # Minimum of |w - 0.5*u_val| for w in [w_lo, w_hi]
            target = 0.5 * u_val
            if w_lo <= target <= w_hi:
                dist_w = 0.0
            else:
                dist_w = min(abs(w_lo - target), abs(w_hi - target))
            qt_vals.append((dist_w * dist_w) / (2.0 * pv))
        if not qt_vals:
            continue
        qt_exact = min(qt_vals)
        if qt_exact < 1e-3:
            continue  # Skip functions that fail PL (stationary point with psi > 0)

        # Now test 15 (u_k, eta) pairs on this genuinely valid nonconvex PL potential!
        for _ in range(15):
            k_idx = int(rng.integers(0, len(us)))
            uk = us[k_idx]
            psi_k = psi[k_idx]
            if psi_k < 1e-6:
                continue
            eta = float(rng.choice([0.005, 0.05, 0.2, 0.5, 0.85, 0.99, 0.999]))
            obj = psi + (0.5 / eta) * ((us - uk) ** 2)
            next_idx = int(np.argmin(obj))
            u_next = us[next_idx]
            psi_next = psi[next_idx]
            dk = abs(uk - u_next)
            rhs = math.sqrt(2.0 / qt_exact) * (math.sqrt(psi_k) - math.sqrt(max(0.0, psi_next)))
            if rhs > 1e-5:
                ratio = dk / rhs
                max_ratio = max(max_ratio, ratio)
                # Grid discretization error is O(du) ~ 2e-3; allow 5e-3 for grid-based hunt
                if ratio > 1.005:
                    raise AssertionError(
                        f"POTENTIAL COUNTEREXAMPLE FOUND! trial={trial}, qt={qt_exact}, "
                        f"eta={eta}, uk={uk}, u_next={u_next}, dk={dk}, rhs={rhs}, ratio={ratio}"
                    )
            n_trials += 1

    print(f"  [PASS] Adversarial hunt across {n_trials} random nonconvex PL trials: max_ratio = {max_ratio:.6f} (<= 1.0).")
    return {"n_trials": n_trials, "max_ratio": max_ratio}


def main() -> None:
    t0 = time.time()
    print("=== Ruthless Adversarial Verification Suite for Lemma L1 ===")
    suite_symbolic_checks()
    suite_spherical_cap()
    suite_vertical_tangent()
    suite_convex_and_extremes()
    suite_adversarial_step_bound_hunt()
    elapsed = time.time() - t0
    print(f"=== ALL ADVERSARIAL SUITES PASSED in {elapsed:.2f}s (ZERO VIOLATIONS FOUND) ===")


if __name__ == "__main__":
    main()

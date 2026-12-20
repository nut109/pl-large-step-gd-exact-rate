"""Fuzz-verification script for Blueprint Lemma L1 (Moreau Equivalence & Proximal Curve Reduction).

Runs remotely on the math server to stress-test every intermediate inequality,
edge case, constant, and sign in Parts (1) and (2) of Lemma L1 across:
- 1D, 2D, 3D, 5D functions
- Convex and genuinely nonconvex (semiconvex) psi
- Hard-domain-boundary (nonsmooth) psi with u(x_0) = 0 on the boundary of dom(psi)
- Small, moderate, and huge q_t (q in {0.01, 0.2, 0.5, 0.8, 0.99, 0.999})
- Small and large proximal step sizes eta in {0.001, 0.01, 0.1, 0.5, 0.95}
- Degenerate L = 0 case
"""

import math
import sys
import numpy as np
from scipy.optimize import minimize


TOL = 1e-6
STRICT_TOL = 1e-7


class RadialSemiconvexPsi:
    """Genuine nonconvex psi(u) = g(||u - c||_2) with psi_tilde(u) = psi(u) + 0.25||u||^2 strictly convex.

    g(r) = int_0^r phi(t) dt where phi(t) is continuous piecewise-linear:
      - [0, r1]: slope s1 > 0
      - [r1, r2]: slope s2 in (-0.5, 0)  <-- genuinely NEGATIVE radial curvature!
      - [r2, inf): slope s3 > 0
    Plus optional half-space domain restriction u_1 <= b_max (with c_1 < b_max) to test nonsmooth boundaries.
    """

    def __init__(self, d, c, s1=2.0, r1=1.0, s2=-0.42, r2=2.8, s3=0.6, b_max=None):
        self.d = d
        self.c = np.asarray(c, dtype=float)
        self.s1 = float(s1)
        self.r1 = float(r1)
        self.s2 = float(s2)
        self.r2 = float(r2)
        self.s3 = float(s3)
        self.b_max = b_max  # if not None, dom(psi) = {u : u[0] <= b_max}

        self.p1 = s1 * r1
        self.p2 = self.p1 + s2 * (r2 - r1)
        assert self.p2 > 0.1, f"phi(r2) must stay positive, got {self.p2}"
        assert s2 > -0.5, "Must keep psi + 0.25||u||^2 strictly convex"

        self.g1 = 0.5 * s1 * r1**2
        self.g2 = self.g1 + self.p1 * (r2 - r1) + 0.5 * s2 * (r2 - r1) ** 2

        # Compute exact minimum of phi(r)^2 / (2 g(r)) over r > 0 on dense grid + analytical endpoints
        rs = np.concatenate([
            np.linspace(1e-6, r1, 500),
            np.linspace(r1, r2, 2000),
            np.linspace(r2, 20.0 * r2, 2000),
        ])
        vals = np.array([self._phi(r) ** 2 / (2.0 * self._g(r)) for r in rs])
        # Asymptotic limit as r -> inf is s3
        self.qt = float(min(vals.min(), s3) * 0.999)
        self.q = self.qt / (1.0 + self.qt)
        self.is_convex = (s2 >= 0.0)

    def _phi(self, r):
        if r <= self.r1:
            return self.s1 * r
        elif r <= self.r2:
            return self.p1 + self.s2 * (r - self.r1)
        else:
            return self.p2 + self.s3 * (r - self.r2)

    def _g(self, r):
        if r <= self.r1:
            return 0.5 * self.s1 * r**2
        elif r <= self.r2:
            dr = r - self.r1
            return self.g1 + self.p1 * dr + 0.5 * self.s2 * dr**2
        else:
            dr = r - self.r2
            return self.g2 + self.p2 * dr + 0.5 * self.s3 * dr**2

    def val(self, u):
        u = np.asarray(u, dtype=float)
        if self.b_max is not None and u[0] > self.b_max + 1e-12:
            return float("inf")
        r = float(np.linalg.norm(u - self.c))
        return self._g(r)

    def grad_smooth(self, u):
        u = np.asarray(u, dtype=float)
        diff = u - self.c
        r = float(np.linalg.norm(diff))
        if r < 1e-14:
            return np.zeros_like(u)
        return (self._phi(r) / r) * diff

    def prox(self, x, eta):
        """Solve argmin_v { psi(v) + (1/(2*eta)) ||v - x||^2 }."""
        x = np.asarray(x, dtype=float)
        assert 0.0 < eta <= 1.0 + 1e-12

        def obj_and_grad(v):
            diff = v - self.c
            r = float(np.linalg.norm(diff))
            val = self._g(r) + 0.5 / eta * float(np.dot(v - x, v - x))
            if r < 1e-14:
                g_psi = np.zeros_like(v)
            else:
                g_psi = (self._phi(r) / r) * diff
            grad = g_psi + (v - x) / eta
            return val, grad

        bounds = None
        v0 = x.copy()
        if self.b_max is not None:
            bounds = [(None, self.b_max)] + [(None, None)] * (self.d - 1)
            v0[0] = min(v0[0], self.b_max)

        res = minimize(
            obj_and_grad,
            v0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"ftol": 1e-15, "gtol": 1e-13, "maxiter": 500},
        )
        # Refine with BFGS if unconstrained and gradient not tiny
        if bounds is None and np.linalg.norm(res.jac) > 1e-11:
            res2 = minimize(
                obj_and_grad,
                res.x,
                method="BFGS",
                jac=True,
                options={"gtol": 1e-13, "maxiter": 500},
            )
            if res2.fun < res.fun:
                res = res2
        return res.x, float(res.fun)


class AnisotropicNonconvexPsi:
    """2D/3D anisotropic non-radial nonconvex psi(u) = 0.5 (u-c)^T A (u-c) - alpha * h(||u - p||_2)
    where h(r) = sqrt(1 + r^2) - 1 has Hessian eigenvalues in (0, 1],
    so taking A >= c_min I and alpha appropriately keeps psi_tilde convex while psi is nonconvex!
    """

    def __init__(self, A, c, alpha=0.0, p=None):
        self.A = np.asarray(A, dtype=float)
        self.d = self.A.shape[0]
        self.c = np.asarray(c, dtype=float)
        self.alpha = float(alpha)
        self.p = np.asarray(p if p is not None else c, dtype=float)
        eigvals = np.linalg.eigvalsh(self.A)
        assert eigvals[0] - self.alpha > -0.49, "Need psi_tilde strictly convex"
        # Shift so inf psi = 0
        res = minimize(self._raw_val_and_grad, self.c, jac=True, method="BFGS", options={"gtol": 1e-13})
        self.u_star = res.x
        self.min_raw = float(res.fun)
        self.is_convex = (eigvals[0] - self.alpha >= -1e-12)
        # Empirically lower-bound qt via grid + random sampling + optimization
        self.qt = self._compute_qt()
        self.q = self.qt / (1.0 + self.qt)

    def _raw_val_and_grad(self, u):
        dc = u - self.c
        val = 0.5 * float(dc @ (self.A @ dc))
        grad = self.A @ dc
        if self.alpha != 0.0:
            dp = u - self.p
            s = math.sqrt(1.0 + float(np.dot(dp, dp)))
            val -= self.alpha * (s - 1.0)
            grad -= self.alpha * (dp / s)
        return val, grad

    def val(self, u):
        v, _ = self._raw_val_and_grad(np.asarray(u, dtype=float))
        return max(0.0, v - self.min_raw)

    def grad_smooth(self, u):
        _, g = self._raw_val_and_grad(np.asarray(u, dtype=float))
        return g

    def _compute_qt(self):
        rng = np.random.default_rng(12345)
        ratios = []
        # Check local Hessian at u_star
        dp = self.u_star - self.p
        s = math.sqrt(1.0 + float(np.dot(dp, dp)))
        H = self.A.copy()
        if self.alpha != 0.0:
            H -= self.alpha * (np.eye(self.d) / s - np.outer(dp, dp) / (s**3))
        eig_star = np.linalg.eigvalsh(H)
        assert eig_star[0] > 1e-5, f"Need strict local minimum at u_star, got eig={eig_star[0]}"
        ratios.append(float(eig_star[0]))
        # Sample many points
        for scale in [0.01, 0.1, 0.5, 1.0, 3.0, 10.0, 30.0]:
            pts = self.u_star + scale * rng.normal(size=(400, self.d))
            for u in pts:
                v = self.val(u)
                if v > 1e-12:
                    g = self.grad_smooth(u)
                    ratios.append(float(np.dot(g, g)) / (2.0 * v))
        # Also minimize ||g(u)||^2 / (2 psi(u)) from several starts
        for scale in [0.2, 1.0, 3.0]:
            u0 = self.u_star + scale * rng.normal(size=self.d)
            def r_obj(u):
                v = self.val(u)
                if v < 1e-11:
                    return 1e6
                g = self.grad_smooth(u)
                return float(np.dot(g, g)) / (2.0 * v)
            r = minimize(r_obj, u0, method="Nelder-Mead", options={"maxiter": 600})
            if r.fun < 1e5:
                ratios.append(float(r.fun))
        return float(min(ratios) * 0.995)

    def prox(self, x, eta):
        x = np.asarray(x, dtype=float)
        def obj_and_grad(v):
            raw_v, raw_g = self._raw_val_and_grad(v)
            val = (raw_v - self.min_raw) + 0.5 / eta * float(np.dot(v - x, v - x))
            grad = raw_g + (v - x) / eta
            return val, grad
        res = minimize(obj_and_grad, x, method="BFGS", jac=True, options={"gtol": 1e-13, "maxiter": 500})
        return res.x, max(0.0, float(res.fun))


class NormalizedWrapper:
    """Normalizes a given psi around x_0 so that u(x_0) = 0, grad f(x_0) = e_1, x_0 = e_1."""

    def __init__(self, base_psi, x0):
        self.base = base_psi
        self.d = base_psi.d
        self.qt = base_psi.qt
        self.q = base_psi.q
        self.is_convex = base_psi.is_convex

        u0, f0 = base_psi.prox(x0, 1.0)
        g0 = x0 - u0
        lam = float(np.linalg.norm(g0))
        assert lam > 1e-9, "Need grad f(x0) != 0"
        self.u0 = u0
        self.lam = lam
        # Build orthogonal matrix Q with Q e_1 = g0 / lam
        e1_dir = g0 / lam
        if self.d == 1:
            self.Q = np.array([[1.0 if e1_dir[0] >= 0 else -1.0]])
        else:
            M = np.eye(self.d)
            M[:, 0] = e1_dir
            # Find column with smallest overlap to swap if needed
            if abs(e1_dir[0]) < 0.5:
                pass
            else:
                # Use Householder reflection or QR with guaranteed first column
                pass
            # Gram-Schmidt with first vector fixed as e1_dir
            cols = [e1_dir]
            for j in range(self.d):
                ej = np.zeros(self.d)
                ej[j] = 1.0
                v = ej.copy()
                for c in cols:
                    v -= np.dot(v, c) * c
                nv = np.linalg.norm(v)
                if nv > 1e-6:
                    cols.append(v / nv)
                if len(cols) == self.d:
                    break
            self.Q = np.column_stack(cols)
            assert np.linalg.norm(self.Q.T @ self.Q - np.eye(self.d)) < 1e-12
            assert np.linalg.norm(self.Q[:, 0] - e1_dir) < 1e-12

    def _to_base(self, u_hat):
        return self.u0 + self.lam * (self.Q @ u_hat)

    def _from_base(self, u_base):
        return (self.Q.T @ (u_base - self.u0)) / self.lam

    def val(self, u_hat):
        v = self.base.val(self._to_base(u_hat))
        return v / (self.lam ** 2)

    def prox(self, x_hat, eta):
        x_base = self._to_base(x_hat)
        u_base, f_base = self.base.prox(x_base, eta)
        return self._from_base(u_base), f_base / (self.lam ** 2)

    def f_and_grad(self, x_hat):
        u_hat, f_val = self.prox(x_hat, 1.0)
        return f_val, x_hat - u_hat, u_hat


def verify_moreau_equivalence(model, name, rng):
    """Verify Part (1) properties on random points."""
    d = model.d
    q = model.q
    qt = model.qt
    pts = rng.normal(scale=2.5, size=(60, d))
    f_vals = []
    grads = []
    u_vals = []
    phi_vals = []
    for x in pts:
        fv, gv, uv = model.f_and_grad(x)
        f_vals.append(fv)
        grads.append(gv)
        u_vals.append(uv)
        phi_vals.append(0.5 * float(np.dot(x, x)) - fv)

        # (1) Check f(x) = psi(u(x)) + 0.5 ||x - u(x)||^2
        psi_u = model.val(uv)
        err_moreau = abs(fv - (psi_u + 0.5 * float(np.dot(x - uv, x - uv))))
        assert err_moreau < 1e-6, f"[{name}] Moreau identity failed: err={err_moreau}"

        # (2) Check global q-PL: ||grad f(x)||^2 >= 2 q f(x)
        gn2 = float(np.dot(gv, gv))
        assert gn2 + 1e-6 >= 2.0 * q * fv, f"[{name}] q-PL failed: ||g||^2={gn2}, 2qf={2*q*fv}"

        # (3) Check subgradient PL (iv): w = x - 0.5 u in partial psi_tilde(u), ||w - 0.5 u||^2 >= 2 qt psi(u)
        w = x - 0.5 * uv
        wn2 = float(np.dot(w - 0.5 * uv, w - 0.5 * uv))
        assert wn2 + 1e-6 >= 2.0 * qt * psi_u, f"[{name}] (iv) failed: {wn2} < {2*qt*psi_u}"

        # (4) Check subgradient inequality for psi_tilde at uv tested on another point
        # (checked pairwise below)

    # Pairwise checks: 1-smoothness of f, 1/2-cocoercivity & 2-smoothness of phi, convexity of psi_tilde (and psi if convex)
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            dx = pts[i] - pts[j]
            dg = grads[i] - grads[j]
            du = u_vals[i] - u_vals[j]
            # 1-smoothness of f
            assert np.linalg.norm(dg) <= np.linalg.norm(dx) + 1e-6, f"[{name}] 1-smoothness failed"
            # 1/2-cocoercivity of grad phi = u(x)
            ip = float(np.dot(dx, du))
            assert ip + 1e-6 >= 0.5 * float(np.dot(du, du)), f"[{name}] 1/2-cocoercivity of phi failed"
            # 2-smoothness of phi
            assert np.linalg.norm(du) <= 2.0 * np.linalg.norm(dx) + 1e-6, f"[{name}] 2-smoothness of phi failed"
            # Convexity of phi
            assert phi_vals[j] + 1e-6 >= phi_vals[i] + float(np.dot(u_vals[i], pts[j] - pts[i])), f"[{name}] phi convexity failed"
            # Subgradient inequality of psi_tilde at u_i with w_i = x_i - 0.5 u_i tested at u_j
            psi_tilde_i = model.val(u_vals[i]) + 0.25 * float(np.dot(u_vals[i], u_vals[i]))
            psi_tilde_j = model.val(u_vals[j]) + 0.25 * float(np.dot(u_vals[j], u_vals[j]))
            w_i = pts[i] - 0.5 * u_vals[i]
            assert psi_tilde_j + 1e-6 >= psi_tilde_i + float(np.dot(w_i, u_vals[j] - u_vals[i])), f"[{name}] psi_tilde convexity failed"
            # If convex subclass, check convexity of f and psi
            if model.is_convex:
                assert f_vals[j] + 1e-6 >= f_vals[i] + float(np.dot(grads[i], pts[j] - pts[i])), f"[{name}] f convexity failed"
                assert model.val(u_vals[j]) + 1e-6 >= model.val(u_vals[i]) + float(np.dot(grads[i], u_vals[j] - u_vals[i])), f"[{name}] psi convexity failed"


def verify_proximal_reduction(model, name, etas=(0.95, 0.5, 0.1, 0.01, 0.002), gammas=None):
    """Verify Part (2): normalization, step bounds, geometric decay, curve, obstacles, and f(x_1) bound."""
    d = model.d
    q = model.q
    qt = model.qt
    e1 = np.zeros(d)
    e1[0] = 1.0

    # Check normalization at x_0 = e_1
    f0, g0, u0 = model.f_and_grad(e1)
    assert np.linalg.norm(u0) < 1e-6, f"[{name}] u(x_0) != 0: {u0}"
    assert np.linalg.norm(g0 - e1) < 1e-6, f"[{name}] grad f(x_0) != e_1: {g0}"
    psi0 = model.val(np.zeros(d))
    assert abs(psi0 - (f0 - 0.5)) < 1e-6, f"[{name}] psi0 != f0 - 1/2"
    assert -1e-7 <= psi0 <= 1.0 / (2.0 * qt) + 1e-6, f"[{name}] psi0={psi0} out of [0, {1/(2*qt)}]"
    psi0_clamped = max(0.0, psi0)
    L = math.sqrt(2.0 * psi0_clamped / qt)
    assert L <= 1.0 / qt + 1e-6, f"[{name}] L={L} > 1/qt={1/qt}"
    assert abs(f0 - (0.5 + 0.5 * qt * L**2)) < 1e-6

    if gammas is None:
        gammas = [1.0 + 0.25 * (1.0 - q), 1.0 + 0.5 * (1.0 - q), 1.0 + 0.85 * (1.0 - q)]

    max_sharp_ratio = 0.0
    max_stated_ratio = 0.0
    max_decay_ratio = 0.0
    min_descent_slack = float("inf")
    max_step_growth_ratio = 0.0

    # Handle L = 0 case
    if L < 1e-7:
        for gamma in gammas:
            x1 = (1.0 - gamma) * e1
            f1, _, _ = model.f_and_grad(x1)
            assert f1 / f0 <= (gamma - 1.0) ** 2 + 1e-6, f"[{name}] L=0 bound failed"
        return {
            "L": L,
            "max_sharp_ratio": 0.0,
            "max_stated_ratio": 0.0,
            "max_decay_ratio": 0.0,
            "min_descent_slack": 0.0,
            "obstacle_min_slack": 0.0,
            "f1_min_slack": 0.0,
        }

    # Test discrete proximal scheme for all etas
    best_curve_data = None
    for eta in etas:
        u = np.zeros(d)
        psi_u = psi0_clamped
        us = [u.copy()]
        psis = [psi_u]
        ss = [0.0]

        n_steps = min(4000, max(60, int(math.ceil(12.0 / (qt * eta)))))
        for k in range(n_steps):
            u_next, _ = model.prox(u, eta)
            psi_next = model.val(u_next)
            dk = float(np.linalg.norm(u - u_next))

            # (1) Exact strong-convexity descent (B): psi(u_k) - psi(u_{k+1}) >= ((1 - eta/4)/eta) ||u_k - u_{k+1}||^2
            lhs_B = psi_u - psi_next
            rhs_B = ((1.0 - eta / 4.0) / eta) * (dk ** 2)
            min_descent_slack = min(min_descent_slack, lhs_B - rhs_B)
            assert lhs_B + 1e-7 >= rhs_B, (
                f"[{name}, eta={eta}, k={k}] Descent (B) failed: {lhs_B} < {rhs_B}"
            )

            # (2) Geometric decay: psi(u_{k+1}) <= psi(u_k) / (1 + 2 qt eta (1 - eta/4))
            decay_bound = psi_u / (1.0 + 2.0 * qt * eta * (1.0 - eta / 4.0))
            if decay_bound > 1e-13:
                max_decay_ratio = max(max_decay_ratio, psi_next / decay_bound)
            assert psi_next <= decay_bound + 1e-7, (
                f"[{name}, eta={eta}, k={k}] Geometric decay failed: {psi_next} > {decay_bound}"
            )

            # (3) Sharp unconditional step bound: dk <= sqrt(2/qt) * (sqrt(psi_u) - sqrt(psi_next))
            delta_s = math.sqrt(2.0 / qt) * (math.sqrt(max(0.0, psi_u)) - math.sqrt(max(0.0, psi_next)))
            if delta_s > 1e-10:
                sharp_ratio = dk / delta_s
                stated_factor = (1.0 + eta ** (1.0 / 3.0)) / (1.0 - eta / 4.0)
                stated_ratio = dk / (stated_factor * delta_s)
                max_sharp_ratio = max(max_sharp_ratio, sharp_ratio)
                max_stated_ratio = max(max_stated_ratio, stated_ratio)
                assert dk <= delta_s + 1e-6, (
                    f"[{name}, eta={eta}, k={k}] SHARP step bound failed: dk={dk} > delta_s={delta_s} (ratio={sharp_ratio})"
                )
                assert dk <= stated_factor * delta_s + 1e-6, (
                    f"[{name}, eta={eta}, k={k}] Stated step bound failed"
                )
            else:
                assert dk < 1e-4, f"[{name}, eta={eta}, k={k}] Large step with tiny delta_s={delta_s}, dk={dk}"

            # (4) Step-size growth bound: (dk / eta) <= (1 - eta/2)^{-(k+1)} (check when (k+1)*eta <= 20 to avoid overflow)
            if (k + 1) * eta <= 20.0:
                growth_bound = (1.0 - eta / 2.0) ** (-(k + 1))
                max_step_growth_ratio = max(max_step_growth_ratio, (dk / eta) / growth_bound)
                assert (dk / eta) <= growth_bound + 1e-5, (
                    f"[{name}, eta={eta}, k={k}] Step growth bound failed: {dk/eta} > {growth_bound}"
                )

            u = u_next
            psi_u = psi_next
            us.append(u.copy())
            psis.append(psi_u)
            ss.append(L - math.sqrt(2.0 * max(0.0, psi_u) / qt))

            if psi_u < 1e-11 * max(1.0, psi0_clamped):
                break

        if best_curve_data is None or eta < best_curve_data[0]:
            best_curve_data = (eta, np.array(ss), np.array(us), np.array(psis))

    # Verify curve properties, cylindrical projection, obstacle (a), and f(x_1) bound (b) on finest eta
    eta_fine, ss, us, psis = best_curve_data
    # Project cylindrically: w(s) = (<u, e1>, ||u - <u, e1> e1||_2)
    w1 = us[:, 0]
    if d == 1:
        w2 = np.zeros_like(w1)
    else:
        w2 = np.linalg.norm(us[:, 1:], axis=1)
    ws = np.column_stack([w1, w2])

    # Check 1-Lipschitzness of w on all sampled pairs
    for i in range(0, len(ss), max(1, len(ss) // 80)):
        for j in range(i + 1, len(ss), max(1, len(ss) // 80)):
            dw = float(np.linalg.norm(ws[j] - ws[i]))
            ds = float(ss[j] - ss[i])
            assert dw <= ds + 1e-5, f"[{name}] w not 1-Lipschitz: dw={dw} > ds={ds}"

    # Check (a) Growing-Sphere Obstacle at all nodes s_k
    obstacle_min_slack = float("inf")
    halfspace_min_slack = float("inf")
    e1_2d = np.array([1.0, 0.0])
    for s_val, w_val in zip(ss, ws):
        R_bar = 2.0 * math.sqrt(max(0.0, 1.0 + qt * L * s_val - 0.5 * qt * s_val**2))
        dist_2e1 = float(np.linalg.norm(w_val - 2.0 * e1_2d))
        slack = dist_2e1 - R_bar
        obstacle_min_slack = min(obstacle_min_slack, slack)
        assert slack >= -1e-5, (
            f"[{name}] Growing-Sphere Obstacle violated at s={s_val}: ||w-2e1||={dist_2e1} < R_bar={R_bar}"
        )
        if model.is_convex:
            hs_rhs = -qt * L * s_val + 0.5 * qt * s_val**2
            hs_slack = hs_rhs - w_val[0]
            halfspace_min_slack = min(halfspace_min_slack, hs_slack)
            assert hs_slack >= -1e-5, (
                f"[{name}] Convex half-space obstacle violated at s={s_val}: w1={w_val[0]} > {hs_rhs}"
            )

    # Check (b) f(x_1) <= inf_{s in [0, L]} { (qt/2)(L-s)^2 + (1/2)||w(s) - (1-gamma)e_1||^2 }
    f1_min_slack = float("inf")
    for gamma in gammas:
        x1 = (1.0 - gamma) * e1
        f1, _, _ = model.f_and_grad(x1)
        x1_2d = np.array([1.0 - gamma, 0.0])
        rhs_vals = 0.5 * qt * (L - ss) ** 2 + 0.5 * np.sum((ws - x1_2d) ** 2, axis=1)
        rhs_inf = float(np.min(rhs_vals))
        slack = rhs_inf - f1
        f1_min_slack = min(f1_min_slack, slack)
        assert slack >= -1e-5, (
            f"[{name}, gamma={gamma}] Bound (b) violated: f(x_1)={f1} > rhs_inf={rhs_inf}"
        )

    return {
        "L": L,
        "eta_fine": eta_fine,
        "n_pts": len(ss),
        "max_sharp_ratio": max_sharp_ratio,
        "max_stated_ratio": max_stated_ratio,
        "max_decay_ratio": max_decay_ratio,
        "min_descent_slack": min_descent_slack,
        "max_step_growth_ratio": max_step_growth_ratio,
        "obstacle_min_slack": obstacle_min_slack,
        "halfspace_min_slack": halfspace_min_slack if model.is_convex else None,
        "f1_min_slack": f1_min_slack,
    }


def main():
    rng = np.random.default_rng(20261220)
    test_cases = []

    # Case 1: 1D nonconvex radial semiconvex (moderate qt)
    base1 = RadialSemiconvexPsi(d=1, c=[-1.8], s1=2.0, r1=1.0, s2=-0.42, r2=2.8, s3=0.6)
    test_cases.append(("1D_nonconvex_radial", NormalizedWrapper(base1, np.array([0.8]))))

    # Case 2: 2D nonconvex radial semiconvex
    base2 = RadialSemiconvexPsi(d=2, c=[-1.5, 0.7], s1=2.0, r1=1.0, s2=-0.45, r2=2.8, s3=0.5)
    test_cases.append(("2D_nonconvex_radial", NormalizedWrapper(base2, np.array([1.2, -0.5]))))

    # Case 3: 2D nonconvex WITH HARD DOMAIN BOUNDARY (nonsmooth u(x_0)=0 on boundary of dom(psi)!)
    # c = [-1.5, 0.3], b_max = 0.0, choose x0 = [1.0, 0.3] so u(x0) lies ON u_1 = 0 boundary!
    base3 = RadialSemiconvexPsi(d=2, c=[-1.5, 0.3], s1=1.8, r1=1.0, s2=-0.4, r2=2.5, s3=0.5, b_max=0.0)
    u_check, _ = base3.prox(np.array([5.0, 0.3]), 1.0)
    assert abs(u_check[0] - 0.0) < 1e-8, f"Expected boundary contact, got {u_check}"
    test_cases.append(("2D_nonconvex_hard_boundary", NormalizedWrapper(base3, np.array([5.0, 0.3]))))

    # Case 4: 2D convex WITH HARD DOMAIN BOUNDARY (tests convex subclass + boundary nonsmoothness)
    base4 = RadialSemiconvexPsi(d=2, c=[-1.2, -0.4], s1=1.5, r1=1.0, s2=0.4, r2=2.5, s3=0.8, b_max=0.0)
    test_cases.append(("2D_convex_hard_boundary", NormalizedWrapper(base4, np.array([4.0, -0.1]))))

    # Case 5: 3D anisotropic non-radial nonconvex
    Q3, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    A3 = Q3 @ np.diag([0.8, 2.5, 6.0]) @ Q3.T
    base5 = AnisotropicNonconvexPsi(A3, c=np.array([-1.0, 0.5, -0.3]), alpha=0.45, p=np.array([-0.2, 0.1, 0.4]))
    test_cases.append(("3D_anisotropic_nonconvex", NormalizedWrapper(base5, np.array([1.5, -0.8, 1.1]))))

    # Case 6: 2D convex anisotropic (very small q_t ~ 0.02, q ~ 0.02)
    Q2, _ = np.linalg.qr(rng.normal(size=(2, 2)))
    A_small = Q2 @ np.diag([0.02, 1.5]) @ Q2.T
    base6 = AnisotropicNonconvexPsi(A_small, c=np.array([-2.0, 1.0]), alpha=0.0)
    test_cases.append(("2D_convex_tiny_qt", NormalizedWrapper(base6, np.array([1.0, -0.5]))))

    # Case 7: 2D HUGE q_t (q ~ 0.999, qt ~ 1000) -- critical stress test for unconditional step bound at eta=0.5, 0.95!
    A_huge = Q2 @ np.diag([1000.0, 4000.0]) @ Q2.T
    base7 = AnisotropicNonconvexPsi(A_huge, c=np.array([-0.05, 0.02]), alpha=0.0)
    test_cases.append(("2D_convex_huge_qt_1000", NormalizedWrapper(base7, np.array([0.8, -0.3]))))

    # Case 8: 2D nonconvex with HUGE q_t (qt ~ 500) + negative curvature bump in radial direction?
    # Note: to have negative curvature while qt=500, take radial piecewise-linear with s1=800, s2=-0.45 on narrow band
    base8 = RadialSemiconvexPsi(d=2, c=[-0.2, 0.1], s1=800.0, r1=0.05, s2=-0.45, r2=0.15, s3=600.0)
    test_cases.append(("2D_nonconvex_huge_qt", NormalizedWrapper(base8, np.array([0.5, -0.2]))))

    # Case 9: 5D nonconvex radial (higher dimension check)
    base9 = RadialSemiconvexPsi(d=5, c=[-1.1, 0.4, -0.3, 0.2, -0.5], s1=1.6, r1=1.0, s2=-0.38, r2=2.5, s3=0.7)
    test_cases.append(("5D_nonconvex_radial", NormalizedWrapper(base9, np.array([0.9, -0.6, 0.7, -0.4, 0.2]))))

    # Case 10: Degenerate L = 0 case! (psi = 0 at u(x_0)=0, e.g., indicator of {0}, where psi(0)=0 and f(x) = 0.5||x||^2)
    # Emulate with huge quadratic A = 1e6 I centered at 0? Wait: exact L=0 occurs when psi(u) = 0 for u = 0, +inf elsewhere,
    # or psi(u) = 0 on ball B(0, 1) and quadratic outside! Here let's test u(x_0)=0 on boundary of flat zero-set:
    # psi(u) = 0.5 * qt * max(0, ||u - c|| - R)^2 -> zero on ball ||u - c|| <= R!
    # Wait: if psi(0) = 0 and e_1 in partial psi(0), we can test directly!
    class IndicatorZeroBallPsi:
        """Convex psi(u) = 0 for ||u - c|| <= R, +inf otherwise! Wait: does indicator of a convex set satisfy (iv)?
        YES! On dom(psi) = B(c, R), psi(u) = 0 identically, so ||g||^2 >= 0 = 2 qt psi(u) holds for ALL qt > 0!
        And for x0 outside B(c, R), u(x0) lies on the sphere with psi(u(x0)) = 0 -> EXACT L = 0!
        """
        def __init__(self, d, c, R, qt=1.0):
            self.d = d
            self.c = np.asarray(c, dtype=float)
            self.R = float(R)
            self.qt = float(qt)
            self.q = qt / (1.0 + qt)
            self.is_convex = True

        def val(self, u):
            if np.linalg.norm(u - self.c) <= self.R + 1e-8:
                return 0.0
            return float("inf")

        def prox(self, x, eta):
            diff = x - self.c
            dist = float(np.linalg.norm(diff))
            if dist <= self.R:
                u = x.copy()
            else:
                u = self.c + (self.R / dist) * diff
            return u, 0.5 / eta * float(np.dot(x - u, x - u))

    base10 = IndicatorZeroBallPsi(d=3, c=[-1.0, 0.2, -0.1], R=1.0, qt=2.0)
    test_cases.append(("3D_degenerate_L0_indicator", NormalizedWrapper(base10, np.array([2.5, -0.3, 0.4]))))

    print(f"Running L1 fuzz verification across {len(test_cases)} diverse test cases...")
    summary = []
    for name, model in test_cases:
        verify_moreau_equivalence(model, name, rng)
        etas = (0.95, 0.5, 0.1, 0.01, 0.002) if model.qt < 50 else (0.95, 0.5, 0.1, 0.01, 0.0005)
        stats = verify_proximal_reduction(model, name, etas=etas)
        summary.append((name, model.d, model.q, model.qt, model.is_convex, stats))
        print(
            f"[PASS] {name:28s} | d={model.d} q={model.q:.4f} qt={model.qt:8.3f} cvx={str(model.is_convex):5s} "
            f"| L={stats['L']:.4f} sharp_step_ratio={stats['max_sharp_ratio']:.6f} "
            f"stated_ratio={stats['max_stated_ratio']:.6f} decay_ratio={stats['max_decay_ratio']:.6f} "
            f"obs_slack={stats['obstacle_min_slack']:+.2e} f1_slack={stats['f1_min_slack']:+.2e}"
        )

    # Extra direct algebraic stress test: verify sharp step bound vs naive (A)+(B) gap at huge qt
    print("\nAll Part (1) & Part (2) assertions PASSED with zero violations across all 10 cases!")
    return 0


if __name__ == "__main__":
    sys.exit(main())

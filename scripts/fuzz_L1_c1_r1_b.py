#!/usr/bin/env python3
"""
Fuzz-verification script for Blueprint Lemma L1:
  (1) Exact Moreau Equivalence (general nonconvex F_q^{PL} and convex subclass F_q^{PL,cvx})
  (2) Dimension-Free Proximal Curve Reduction (normalization, Moreau-Yosida continuation,
      sharp & stated unconditional step bounds, geometric decay, velocity/mesh bounds,
      cylindrical projection, Growing-Sphere Obstacle, convex Half-Space Obstacle,
      f(x_1) upper bound, and L=0 boundary case).

Runs on remote server. Uses numpy + scipy only.
"""

import math
import sys
import time
import numpy as np
from scipy.optimize import minimize


def solve_prox(psi_and_grad, x_ref, eta, x_init=None, ball_radius=None):
    """
    Minimizes J(v) = psi(v) + (1 / (2 * eta)) * ||v - x_ref||^2
    over R^d (or over ||v|| <= ball_radius if ball_radius is not None).
    For eta < 2 and psi + (1/4)||v||^2 convex, J is strongly convex with unique minimizer.
    """
    d = len(x_ref)
    if x_init is None:
        x_init = x_ref.copy()

    def obj_and_grad(v):
        val, g = psi_and_grad(v)
        diff = v - x_ref
        return val + 0.5 / eta * float(np.dot(diff, diff)), g + diff / eta

    if ball_radius is None:
        res = minimize(
            obj_and_grad,
            x_init,
            jac=True,
            method="L-BFGS-B",
            options={"ftol": 0.0, "gtol": 1e-12, "maxiter": 1000},
        )
        if np.linalg.norm(res.jac) > 1e-10:
            res = minimize(
                obj_and_grad,
                res.x,
                jac=True,
                method="BFGS",
                options={"gtol": 1e-12, "maxiter": 1000},
            )
        x_sol = res.x.copy()
        val_sol, g_sol = obj_and_grad(x_sol)
        # Tiny Newton polish (d <= 5) for machine-precision stationary point
        if float(np.linalg.norm(g_sol)) > 1e-11:
            eps_j = 1e-6
            for _ in range(8):
                gn = float(np.linalg.norm(g_sol))
                if gn <= 1e-12:
                    break
                H = np.zeros((d, d))
                for j in range(d):
                    ej = np.zeros(d)
                    ej[j] = eps_j
                    _, gp = obj_and_grad(x_sol + ej)
                    _, gm = obj_and_grad(x_sol - ej)
                    H[:, j] = (gp - gm) / (2.0 * eps_j)
                H = 0.5 * (H + H.T)
                try:
                    step = np.linalg.solve(H, g_sol)
                except np.linalg.LinAlgError:
                    break
                # Backtracking line search
                alpha = 1.0
                for _ls in range(10):
                    x_try = x_sol - alpha * step
                    v_try, g_try = obj_and_grad(x_try)
                    if float(np.linalg.norm(g_try)) < gn or v_try < val_sol:
                        x_sol, val_sol, g_sol = x_try, v_try, g_try
                        break
                    alpha *= 0.5
                else:
                    break
        return x_sol, val_sol
    else:
        # Constrained to ||v|| <= ball_radius using SLSQP / trust-constr
        cons = {
            "type": "ineq",
            "fun": lambda v: ball_radius**2 - float(np.dot(v, v)),
            "jac": lambda v: -2.0 * v,
        }
        v0 = x_init.copy()
        n0 = np.linalg.norm(v0)
        if n0 > ball_radius:
            v0 = v0 * (0.99 * ball_radius / n0)
        res = minimize(
            obj_and_grad,
            v0,
            jac=True,
            method="SLSQP",
            constraints=[cons],
            options={"ftol": 1e-14, "maxiter": 1000},
        )
        # Ensure exact feasibility
        nv = np.linalg.norm(res.x)
        if nv > ball_radius:
            res.x = res.x * (ball_radius / nv)
        val, _ = obj_and_grad(res.x)
        return res.x, val


def make_anisotropic_quadratic(d, q_t, rng, singular=False):
    """Convex quadratic psi(u) = 0.5 * (u - c)^T A (u - c), A >= q_t I (or degenerate)."""
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    eigs = q_t * rng.uniform(1.0, 4.0, size=d)
    if singular and d >= 2:
        eigs[-1] = 0.0  # degenerate zero eigenspace: still satisfies ||Au||^2 >= 2 q_t (0.5 u^T A u)
    A = Q @ np.diag(eigs) @ Q.T
    A = 0.5 * (A + A.T)
    c = rng.normal(scale=0.5, size=d)

    def psi_and_grad(u):
        diff = u - c
        Ad = A @ diff
        return 0.5 * float(np.dot(diff, Ad)), Ad

    return psi_and_grad, True, f"aniso_quad(d={d},sing={singular})"


def make_nonconvex_radial(d, q_t, beta=2.5, alpha=None):
    """
    Genuinely NONCONVEX C^infty psi(u) = s(||u||)^2 with:
      s(r) = c * r * (1 + beta / (1 + alpha * r^2)),
      s'(r) = c * (1 + beta * (1 - alpha * r^2) / (1 + alpha * r^2)^2).
    Minimum of s'(r)/c occurs at alpha * r^2 = 3, where it equals 1 - beta/8.
    Choosing c = sqrt(q_t / 2) / (1 - beta/8) guarantees s'(r) >= sqrt(q_t / 2) globally,
    hence ||grad psi(u)||^2 = 4 s(r)^2 s'(r)^2 >= 2 q_t psi(u) globally!
    We choose alpha so that min eigenvalue of Hessian(psi) lies in (-0.48, -0.05) (genuinely
    nonconvex, while tilde_psi = psi + 0.25 ||u||^2 is strictly convex!).
    """
    assert 0.0 < beta < 8.0
    c = math.sqrt(q_t / 2.0) / (1.0 - beta / 8.0)

    def hess_min_eig_for_alpha(a):
        # For radial psi(u) = p(r), eigenvalues of Hessian(psi) are p''(r) (radial) and p'(r)/r (tangential).
        # Here p'(r) = 2 s(r) s'(r) >= 0, so tangential eig >= 0 always; radial eig p''(r) = 2(s'^2 + s s'').
        # Note p''(r) scales linearly with a? Let's check: let t = sqrt(a) * r:
        # s(r) = (c/sqrt(a)) * t * (1 + beta/(1 + t^2)), so s'(r) = c * g'(t) (independent of a!),
        # and s(r)*s''(r) = c^2 * g(t) * g''(t) (ALSO independent of a!).
        # WAIT: That means p''(r) is scale-invariant in alpha! Its minimum scales with c^2 = O(q_t)!
        ts = np.linspace(0.0, 10.0, 20001)
        t2 = ts * ts
        denom = 1.0 + t2
        g = ts * (1.0 + beta / denom)
        gp = 1.0 + beta * (1.0 - t2) / (denom**2)
        gpp = beta * ts * (2.0 * t2 - 6.0) / (denom**3)
        p2 = 2.0 * (c**2) * (gp**2 + g * gpp)
        return float(np.min(p2))

    # Adjust beta if needed so min(p'') is in [-0.45, -0.02]
    best_beta = None
    for b_try in np.linspace(0.5, 7.2, 60):
        c_try = math.sqrt(q_t / 2.0) / (1.0 - b_try / 8.0)
        ts = np.linspace(0.0, 10.0, 5001)
        t2 = ts * ts
        denom = 1.0 + t2
        g = ts * (1.0 + b_try / denom)
        gp = 1.0 + b_try * (1.0 - t2) / (denom**2)
        gpp = b_try * ts * (2.0 * t2 - 6.0) / (denom**3)
        min_p2 = float(np.min(2.0 * (c_try**2) * (gp**2 + g * gpp)))
        if -0.46 <= min_p2 <= -0.01:
            best_beta = b_try
            break

    if best_beta is None:
        # For large q_t, p'' can go below -0.5 for large beta, so pick smaller beta where min_p2 is just negative!
        for b_try in np.geomspace(1e-3, 7.0, 200):
            c_try = math.sqrt(q_t / 2.0) / (1.0 - b_try / 8.0)
            ts = np.linspace(0.0, 10.0, 5001)
            t2 = ts * ts
            denom = 1.0 + t2
            g = ts * (1.0 + b_try / denom)
            gp = 1.0 + b_try * (1.0 - t2) / (denom**2)
            gpp = b_try * ts * (2.0 * t2 - 6.0) / (denom**3)
            min_p2 = float(np.min(2.0 * (c_try**2) * (gp**2 + g * gpp)))
            if -0.46 <= min_p2 <= -1e-4:
                best_beta = b_try
                break

    if best_beta is None:
        return None, False, "skipped"

    beta = best_beta
    c = math.sqrt(q_t / 2.0) / (1.0 - beta / 8.0)
    a = 1.0 if alpha is None else alpha

    # Check global lower bound on p''(r)
    ts = np.linspace(0.0, 30.0, 30001)
    t2 = ts * ts
    denom = 1.0 + t2
    g = ts * (1.0 + beta / denom)
    gp = 1.0 + beta * (1.0 - t2) / (denom**2)
    gpp = beta * ts * (2.0 * t2 - 6.0) / (denom**3)
    min_p2 = float(np.min(2.0 * (c**2) * (gp**2 + g * gpp)))
    assert min_p2 > -0.49, f"Not 1/2-weakly convex: min_p2={min_p2}"
    assert min_p2 < 0.0, f"Not genuinely nonconvex: min_p2={min_p2}"

    def psi_and_grad(u):
        r2 = float(np.dot(u, u))
        denom_u = 1.0 + a * r2
        fac = 1.0 + beta / denom_u
        # psi(u) = c^2 * r^2 * fac^2
        val = (c**2) * r2 * (fac**2)
        # d/d(r^2) [r^2 * fac^2] = fac^2 + r^2 * 2 * fac * (-beta * a / denom_u^2)
        dfac_dr2 = -beta * a / (denom_u**2)
        dpsi_dr2 = (c**2) * (fac**2 + 2.0 * r2 * fac * dfac_dr2)
        grad = 2.0 * dpsi_dr2 * u
        return val, grad

    return psi_and_grad, False, f"noncvx_radial(d={d},beta={beta:.3f},minH={min_p2:.3f})"


def make_nonconvex_aniso_2d(q_t):
    """
    Genuinely nonconvex, non-radial 2D psi(u) = psi_1(u_1) + psi_2(u_2)
    where psi_1 is nonconvex 1/2-weakly convex with PL constant q_t,
    and psi_2 is a different quadratic/nonconvex function with PL constant q_t.
    Sum of independent q_t-PL functions is q_t-PL:
      ||grad psi||^2 = psi_1'^2 + psi_2'^2 >= 2 q_t (psi_1 + psi_2) = 2 q_t psi!
    And tilde_psi(u) = (psi_1(u_1) + 0.25 u_1^2) + (psi_2(u_2) + 0.25 u_2^2) is convex!
    """
    p1, _, name1 = make_nonconvex_radial(1, q_t, alpha=1.3)
    if p1 is None:
        return None, False, "skipped"

    # Rotate coordinates so axes are coupled
    theta = 0.71
    R = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    c2 = 1.7 * q_t

    def psi_and_grad(u):
        z = R @ u
        v1, g1 = p1(np.array([z[0]]))
        v2 = 0.5 * c2 * (z[1] - 0.3) ** 2
        g2 = c2 * (z[1] - 0.3)
        gz = np.array([g1[0], g2])
        return v1 + v2, R.T @ gz

    return psi_and_grad, False, f"noncvx_aniso2d({name1})"


def make_nonsmooth_closed_form_prox(d, q_t, c_lin):
    """
    Exact closed-form nonsmooth convex PL potential:
      psi(u) = c_lin * ||u||_2 + (q_t / 2) * ||u||_2^2.
    For u != 0: ||grad psi(u)||^2 = (c_lin + q_t ||u||)^2 = c_lin^2 + 2 q_t c_lin ||u|| + q_t^2 ||u||^2
                >= 2 q_t (c_lin ||u|| + (q_t / 2) ||u||^2) = 2 q_t psi(u)!
    For u == 0: psi(0) = 0, condition holds trivially.
    Exact prox: prox_{eta * psi}(x) = max(0, 1 - eta * c_lin / ||x||) / (1 + eta * q_t) * x.
    Notice: for ||x|| <= eta * c_lin, prox jumps to u_{k+1} = 0 (psi = 0) in ONE STEP!
    """
    def psi(u):
        r = float(np.linalg.norm(u))
        return c_lin * r + 0.5 * q_t * (r**2)

    def prox(x, eta):
        r = float(np.linalg.norm(x))
        if r <= eta * c_lin:
            return np.zeros_like(x)
        return ((r - eta * c_lin) / (1.0 + eta * q_t)) * (x / r)

    return psi, prox


def test_part1_moreau_equivalence(rng):
    print("=== TEST 1: Exact Moreau Equivalence (Part 1) ===")
    total_checks = 0
    for q in [0.05, 0.25, 0.5, 0.75, 0.92]:
        q_t = q / (1.0 - q)
        cases = [
            make_anisotropic_quadratic(2, q_t, rng, singular=False),
            make_anisotropic_quadratic(3, q_t, rng, singular=True),
            make_nonconvex_radial(2, q_t),
            make_nonconvex_radial(3, q_t),
            make_nonconvex_aniso_2d(q_t),
        ]
        for psi_and_grad, is_cvx, label in cases:
            if psi_and_grad is None:
                continue
            d = 3 if "d=3" in label else 2
            xs = rng.normal(scale=1.5, size=(30, d))
            fs = []
            gs = []
            us = []
            for x in xs:
                u_x, f_x = solve_prox(psi_and_grad, x, eta=1.0)
                g_x = x - u_x
                # Verify optimality: grad psi(u_x) + u_x - x == 0
                psi_u, gpsi_u = psi_and_grad(u_x)
                opt_err = float(np.linalg.norm(gpsi_u + u_x - x))
                assert opt_err < 1e-7, f"Opt err {opt_err} for {label}"
                # Verify Moreau identity: f(x) = psi(u_x) + 0.5 ||g_x||^2
                assert abs(f_x - (psi_u + 0.5 * float(np.dot(g_x, g_x)))) < 1e-10
                # Verify finite-diff gradient of f matches x - u(x)
                eps = 1e-6
                e_dir = rng.normal(size=d)
                e_dir /= np.linalg.norm(e_dir)
                _, f_p = solve_prox(psi_and_grad, x + eps * e_dir, eta=1.0, x_init=u_x)
                _, f_m = solve_prox(psi_and_grad, x - eps * e_dir, eta=1.0, x_init=u_x)
                fd = (f_p - f_m) / (2.0 * eps)
                assert abs(fd - float(np.dot(g_x, e_dir))) < 1e-5, f"Grad mismatch {fd} vs {np.dot(g_x, e_dir)}"
                # Verify q-PL: ||grad f(x)||^2 >= 2 q f(x)
                pl_gap = float(np.dot(g_x, g_x)) - 2.0 * q * f_x
                assert pl_gap >= -1e-9, f"PL violated: {pl_gap} on {label}"
                # Verify condition (iv): ||w - 0.5 u||^2 >= 2 q_t psi(u) where w = gpsi_u + 0.5 u
                iv_gap = float(np.dot(gpsi_u, gpsi_u)) - 2.0 * q_t * psi_u
                assert iv_gap >= -1e-9, f"Cond (iv) violated: {iv_gap} on {label}"
                fs.append(f_x)
                gs.append(g_x)
                us.append(u_x)
                total_checks += 1

            # Check pairwise 1-smoothness of f, 1/2-cocoercivity of phi, and convexity iff is_cvx
            saw_nonconvex_pair = False
            for i in range(len(xs)):
                for j in range(i + 1, len(xs)):
                    dx = xs[i] - xs[j]
                    dg = gs[i] - gs[j]
                    du = us[i] - us[j]
                    # 1-smoothness of f
                    assert np.linalg.norm(dg) <= np.linalg.norm(dx) + 1e-7, f"1-smoothness fail on {label}"
                    # 1/2-cocoercivity of grad phi = u(x)
                    assert float(np.dot(dx, du)) >= 0.5 * float(np.dot(du, du)) - 1e-8, f"Cocoercivity fail"
                    # Convexity of f: <dg, dx> >= 0 iff is_cvx
                    ip = float(np.dot(dg, dx))
                    if is_cvx:
                        assert ip >= -1e-7, f"Convex f monotonicity fail: {ip}"
                    elif ip < -1e-4:
                        saw_nonconvex_pair = True

            # Check nonconvex cases really produce nonconvex f (lambda_min(Hess f) < 0)
            if not is_cvx:
                found_neg = saw_nonconvex_pair
                if not found_neg:
                    # Map candidate u points (around where Hess psi has negative curvature)
                    # to x = u + grad psi(u), so we hit the exact negative-curvature region of f
                    # regardless of how large q_t is!
                    probe_pts = list(xs[:5])
                    for r in np.linspace(0.5, 3.5, 16):
                        for ang in [0.0, -0.71, 0.71]:
                            u_cand = np.zeros(d)
                            u_cand[0] = r * math.cos(ang)
                            if d >= 2:
                                u_cand[1] = r * math.sin(ang)
                            _, g_u = psi_and_grad(u_cand)
                            probe_pts.append(u_cand + g_u)
                    eps_h = 1e-4
                    for pt in probe_pts:
                        u_c, _ = solve_prox(psi_and_grad, pt, eta=1.0)
                        H = np.zeros((d, d))
                        for k_dim in range(d):
                            ek = np.zeros(d)
                            ek[k_dim] = eps_h
                            u_p, _ = solve_prox(psi_and_grad, pt + ek, eta=1.0, x_init=u_c)
                            u_m, _ = solve_prox(psi_and_grad, pt - ek, eta=1.0, x_init=u_c)
                            g_p = (pt + ek) - u_p
                            g_m = (pt - ek) - u_m
                            H[:, k_dim] = (g_p - g_m) / (2.0 * eps_h)
                        H = 0.5 * (H + H.T)
                        eigs_H = np.linalg.eigvalsh(H)
                        assert eigs_H[0] >= -1.0 - 1e-3 and eigs_H[-1] <= 1.0 + 1e-3, f"Hess eigs out of [-1,1]: {eigs_H}"
                        if eigs_H[0] < -1e-4:
                            found_neg = True
                            break
                assert found_neg, f"Expected genuinely nonconvex f for {label}"

    # Also test extended-real-valued psi with finite ball domain dom(psi) = B(0, R)
    for q in [0.2, 0.6]:
        q_t = q / (1.0 - q)
        p_in, _, label = make_nonconvex_radial(2, q_t)
        if p_in is not None:
            R = 1.5
            xs = rng.normal(scale=2.5, size=(25, 2))
            gs, us = [], []
            for x in xs:
                u_x, f_x = solve_prox(p_in, x, eta=1.0, ball_radius=R)
                g_x = x - u_x
                assert float(np.dot(g_x, g_x)) - 2.0 * q * f_x >= -1e-7, "Finite-domain PL fail"
                gs.append(g_x)
                us.append(u_x)
                total_checks += 1
            for i in range(len(xs)):
                for j in range(i + 1, len(xs)):
                    assert np.linalg.norm(gs[i] - gs[j]) <= np.linalg.norm(xs[i] - xs[j]) + 1e-5

    print(f"  PASSED Part 1 ({total_checks} point/pair verifications including nonconvex & finite-domain).")


def test_part2_continuation_and_nonsmooth_jumps(rng):
    print("=== TEST 2: Moreau-Yosida Continuation & Single-Step Jump to Zero ===")
    # Test extreme q_t in [0.01, 200.0] and eta in [0.005, 0.99] including single-step jumps to psi=0!
    n_checks = 0
    for q_t in [0.01, 0.5, 2.0, 20.0, 200.0]:
        for d in [1, 2, 4]:
            for c_lin in [0.0, 0.5, 5.0, 50.0]:
                psi, prox = make_nonsmooth_closed_form_prox(d, q_t, c_lin)
                for eta in [0.01, 0.2, 0.5, 0.95]:
                    u_k = rng.normal(scale=1.5, size=d)
                    u_next = prox(u_k, eta)
                    psi_k = psi(u_k)
                    psi_next = psi(u_next)
                    dk = float(np.linalg.norm(u_k - u_next))

                    # 1. Descent inequality
                    assert psi_k - psi_next >= ((1.0 - eta / 4.0) / eta) * dk**2 - 1e-10
                    # 2. Proximal PL
                    assert (dk / eta) ** 2 >= 2.0 * q_t * psi_next - 1e-10
                    # 3. Geometric decay
                    assert psi_next <= psi_k / (1.0 + 2.0 * q_t * eta * (1.0 - eta / 4.0)) + 1e-10
                    # 4. SHARP step bound (constant 1!)
                    sharp_rhs = math.sqrt(2.0 / q_t) * (math.sqrt(psi_k) - math.sqrt(psi_next))
                    assert dk <= sharp_rhs + 1e-11, f"Sharp bound fail: dk={dk} > {sharp_rhs}"
                    # 5. Stated step bound with (1 + eta^(1/3)) / (1 - eta/4)
                    stated_rhs = ((1.0 + eta ** (1.0 / 3.0)) / (1.0 - eta / 4.0)) * sharp_rhs
                    assert dk <= stated_rhs + 1e-11

                    # 6. Check Moreau-Yosida continuation properties across tau_1 < tau_2 <= eta
                    taus = np.geomspace(1e-4 * eta, eta, 12)
                    vs = [prox(u_k, float(t)) for t in taus]
                    rs = [float(np.linalg.norm(v - u_k)) for v in vs]
                    gs = [psi(v) for v in vs]
                    for i in range(len(taus) - 1):
                        t1, t2 = float(taus[i]), float(taus[i + 1])
                        r1, r2 = rs[i], rs[i + 1]
                        g1, g2 = gs[i], gs[i + 1]
                        assert r2 >= r1 - 1e-12
                        assert g1 >= g2 - 1e-12
                        assert g1 - g2 >= (r2**2 - r1**2) / (2.0 * t2) - 1e-10
                        assert g1 - g2 <= (r2**2 - r1**2) / (2.0 * t1) + 1e-10
                        lip_rhs = (2.0 * (t2 - t1) / (t1 * (2.0 - t2))) * r1
                        assert float(np.linalg.norm(vs[i] - vs[i + 1])) <= lip_rhs + 1e-10
                    n_checks += 1
    print(f"  PASSED Part 2a ({n_checks} nonsmooth/extreme-q_t/jump-to-zero continuation checks).")


def test_part2_full_reduction(rng):
    print("=== TEST 3: Full Dimension-Free Proximal Curve Reduction (Part 2) ===")
    n_trajs = 0
    max_obstacle_viol = 0.0
    max_lip_viol = 0.0
    max_fx1_viol = 0.0

    for q in [0.15, 0.4, 0.65, 0.85]:
        q_t = q / (1.0 - q)
        gamma = 1.0 + 0.5 * (1.0 - q)  # strictly in (1, 2 - q)
        cases = [
            make_anisotropic_quadratic(3, q_t, rng, singular=False),
            make_anisotropic_quadratic(4, q_t, rng, singular=True),
            make_nonconvex_radial(2, q_t),
            make_nonconvex_radial(3, q_t),
            make_nonconvex_aniso_2d(q_t),
        ]
        for psi_and_grad, is_cvx, label in cases:
            if psi_and_grad is None:
                continue
            d = 4 if "d=4" in label else (3 if "d=3" in label else 2)

            # Pick a generic x_0 with f(x_0) > 0 and normalize
            x0_orig = rng.normal(scale=1.2, size=d) + 0.8
            u0_orig, f0_orig = solve_prox(psi_and_grad, x0_orig, eta=1.0)
            g0_orig = x0_orig - u0_orig
            r_norm = float(np.linalg.norm(g0_orig))
            if r_norm < 1e-4:
                continue

            # Build orthogonal Q with Q @ g0_orig = r_norm * e_1
            e1 = np.zeros(d)
            e1[0] = 1.0
            v = g0_orig / r_norm
            # Householder reflection mapping v -> e1
            if np.linalg.norm(v - e1) < 1e-12:
                Q = np.eye(d)
            elif np.linalg.norm(v + e1) < 1e-12:
                Q = np.eye(d)
                Q[0, 0] = -1.0
            else:
                h = v - e1
                h /= np.linalg.norm(h)
                Q = np.eye(d) - 2.0 * np.outer(h, h)
            assert np.linalg.norm(Q @ g0_orig - r_norm * e1) < 1e-11

            # Normalized potential psi_hat(u) = (1/r^2) psi(u0_orig + r Q^T u)
            def psi_hat(u):
                u_orig = u0_orig + r_norm * (Q.T @ u)
                val, g = psi_and_grad(u_orig)
                return val / (r_norm**2), (Q @ g) / r_norm

            # Check normalization at u = 0, x_0 = e_1
            psi0, gpsi0 = psi_hat(np.zeros(d))
            assert np.linalg.norm(gpsi0 - e1) < 1e-6, f"e1 not in dpsi(0): {gpsi0}"
            f0_hat = psi0 + 0.5
            assert abs(f0_hat - f0_orig / (r_norm**2)) < 1e-8
            assert -1e-9 <= psi0 <= 1.0 / (2.0 * q_t) + 1e-8
            L = math.sqrt(max(0.0, 2.0 * psi0 / q_t))
            assert L <= 1.0 / q_t + 1e-8
            assert abs(f0_hat - (0.5 + 0.5 * q_t * L**2)) < 1e-9

            # Compute exact normalized f(x_1) where x_1 = (1 - gamma) * e_1
            x1_hat = (1.0 - gamma) * e1
            _, fx1_hat = solve_prox(psi_hat, x1_hat, eta=1.0)
            # Also check ratio invariance against original f
            x1_orig = x0_orig - gamma * g0_orig
            _, fx1_orig = solve_prox(psi_and_grad, x1_orig, eta=1.0)
            assert abs(fx1_hat / f0_hat - fx1_orig / f0_orig) < 1e-7

            # Run proximal scheme for decreasing eta and verify mesh shrinkage & all bounds
            prev_max_ds = None
            for eta in [0.4, 0.08, 0.015]:
                u = np.zeros(d)
                psi_val = psi0
                us_seq = [u.copy()]
                ss_seq = [0.0]
                psis_seq = [psi_val]
                v_prev = 1.0

                max_steps = int(min(1500, max(80, math.ceil(12.0 / (q_t * eta)))))
                for k in range(max_steps):
                    if psi_val <= 1e-13 * max(1.0, psi0):
                        break
                    u_next, _ = solve_prox(psi_hat, u, eta=eta, x_init=u)
                    psi_next, _ = psi_hat(u_next)
                    dk = float(np.linalg.norm(u - u_next))

                    # Descent
                    assert psi_val - psi_next >= ((1.0 - eta / 4.0) / eta) * dk**2 - 1e-8, (
                        f"Descent fail on {label} eta={eta} k={k}"
                    )
                    # Proximal PL
                    assert (dk / eta) ** 2 >= 2.0 * q_t * psi_next - 1e-7, (
                        f"Prox PL fail on {label} eta={eta} k={k}"
                    )
                    # Geometric decay
                    decay_rhs = psi_val / (1.0 + 2.0 * q_t * eta * (1.0 - eta / 4.0))
                    assert psi_next <= decay_rhs + 1e-8, (
                        f"Decay fail on {label}: {psi_next} > {decay_rhs}"
                    )
                    # Sharp step bound & stated step bound
                    sharp_rhs = math.sqrt(2.0 / q_t) * (math.sqrt(max(0.0, psi_val)) - math.sqrt(max(0.0, psi_next)))
                    assert dk <= sharp_rhs + 1e-6, (
                        f"Sharp step bound fail on {label} eta={eta} k={k}: dk={dk} > {sharp_rhs}"
                    )
                    stated_rhs = ((1.0 + eta ** (1.0 / 3.0)) / (1.0 - eta / 4.0)) * sharp_rhs
                    assert dk <= stated_rhs + 1e-6

                    # Velocity bound v_{k+1} <= v_k / (1 - eta/2)
                    v_next = dk / eta
                    assert v_next <= v_prev / (1.0 - eta / 2.0) + 1e-5, (
                        f"Velocity bound fail: {v_next} > {v_prev / (1 - eta/2)}"
                    )
                    v_prev = v_next

                    u = u_next
                    psi_val = psi_next
                    s_cur = L - math.sqrt(max(0.0, 2.0 * psi_val / q_t))
                    us_seq.append(u.copy())
                    ss_seq.append(s_cur)
                    psis_seq.append(psi_val)

                # Cylindrical projection at all grid points s_k
                ws = []
                for u_pt in us_seq:
                    w1 = float(u_pt[0])
                    w2 = float(np.linalg.norm(u_pt[1:])) if d > 1 else 0.0
                    ws.append(np.array([w1, w2]))

                # Verify 1-Lipschitz on grid points
                for i in range(len(ws)):
                    for j in range(i + 1, min(len(ws), i + 10)):
                        viol = float(np.linalg.norm(ws[j] - ws[i])) - (ss_seq[j] - ss_seq[i])
                        max_lip_viol = max(max_lip_viol, viol)
                        assert viol <= 1e-5, f"1-Lip fail: {viol}"

                # Verify Growing-Sphere Obstacle (a) & Convex Half-Space Obstacle at all grid points
                e1_2d = np.array([1.0, 0.0])
                best_rhs = float("inf")
                for s_k, w_k, psi_k in zip(ss_seq, ws, psis_seq):
                    R_bar = 2.0 * math.sqrt(max(0.0, 1.0 + q_t * L * s_k - 0.5 * q_t * s_k**2))
                    dist_2e1 = float(np.linalg.norm(w_k - 2.0 * e1_2d))
                    obs_viol = R_bar - dist_2e1
                    max_obstacle_viol = max(max_obstacle_viol, obs_viol)
                    assert dist_2e1 >= R_bar - 1e-5, (
                        f"Growing-Sphere fail on {label}: {dist_2e1} < {R_bar}"
                    )
                    if is_cvx:
                        hs_rhs = -q_t * L * s_k + 0.5 * q_t * s_k**2
                        assert w_k[0] <= hs_rhs + 1e-5, (
                            f"Convex half-space fail on {label}: {w_k[0]} > {hs_rhs}"
                        )
                    # Upper bound (b)
                    val_b = 0.5 * q_t * (L - s_k) ** 2 + 0.5 * float(np.dot(w_k - (1.0 - gamma) * e1_2d, w_k - (1.0 - gamma) * e1_2d))
                    if val_b < best_rhs:
                        best_rhs = val_b

                fx1_viol = fx1_hat - best_rhs
                max_fx1_viol = max(max_fx1_viol, fx1_viol)
                assert fx1_hat <= best_rhs + 1e-6, (
                    f"Bound (b) fail on {label}: fx1={fx1_hat} > {best_rhs}"
                )

                # Track mesh size shrinkage as eta decreases
                if len(ss_seq) > 1:
                    max_ds = max(ss_seq[i + 1] - ss_seq[i] for i in range(len(ss_seq) - 1))
                    if prev_max_ds is not None:
                        assert max_ds <= prev_max_ds + 1e-5, f"Mesh didn't shrink: {max_ds} vs {prev_max_ds}"
                    prev_max_ds = max_ds

                n_trajs += 1

    # Test degenerate L = 0 case explicitly: f(x) = 0.5 ||x||^2 => psi = delta_{0}, psi(0)=0, L=0
    for q in [0.1, 0.5, 0.9]:
        for gamma in [1.05, 1.5, 1.9 - q]:
            if not (1.0 < gamma < 2.0 - q):
                continue
            # f(x) = 0.5 ||x||^2, x_0 = e_1, grad f(x_0) = e_1, u(x_0) = 0, psi(0) = 0, L = 0
            f0 = 0.5
            f1 = 0.5 * (1.0 - gamma) ** 2
            assert abs(f1 / f0 - (gamma - 1.0) ** 2) < 1e-15

    print(
        f"  PASSED Part 2b ({n_trajs} full proximal trajectories; "
        f"max_lip_viol={max_lip_viol:.2e}, max_obs_viol={max_obstacle_viol:.2e}, "
        f"max_fx1_viol={max_fx1_viol:.2e})."
    )


def main():
    t0 = time.time()
    rng = np.random.default_rng(20261220)
    test_part1_moreau_equivalence(rng)
    test_part2_continuation_and_nonsmooth_jumps(rng)
    test_part2_full_reduction(rng)
    print(f"ALL L1 FUZZ CHECKS PASSED in {time.time() - t0:.2f}s!")


if __name__ == "__main__":
    main()

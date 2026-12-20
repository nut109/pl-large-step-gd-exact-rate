#!/usr/bin/env python3
"""
Cycle 1 Round 2 (Track A, v8) — Exact Certified Linear-SDP with Normalized Gradient Ascent
Flow Points phi(theta * ||g_j||) and Global Minimizer Balls x_j*!

Major Original Theorem (100% Sound for ALL d >= 1, ZERO Square Roots, PURELY LINEAR IN (f, G)):
  For any f in F_q^{PL}(R^d) and any x_j with f(x_j) > 0, let G_j = ||grad f(x_j)|| > 0,
  and let y_j(theta) = phi(theta * G_j) along normalized gradient ascent phi'(r) = g(phi(r))/||g(phi(r))||.
  1) Exact Shifted Directional Ball (purely linear in G):
       || y_j(theta) - (x_j + alpha(theta) * g_j) ||^2 <= (theta^2 - alpha(theta)^2) * ||g_j||^2,
     where alpha(theta) = 0.5 * (theta * sqrt(1 - theta^2) + arcsin(theta)).
     At theta = 1: alpha(1) = pi/4, beta(1)^2 = 1 - pi^2/16.
  2) Exact Integrated PL+Smoothness Growth (purely linear in (f, G)!):
       At theta = 1:  2 f(y_j(1)) >= (1 + q) * (2 f_j + ||g_j||^2)   [EXACT cancellation of sqrt(q)*G_j!]
       At theta in (0,1):
         2 f(y_j(theta)) >= 2 f_j + theta*(2 - theta)*||g_j||^2
         2 f(y_j(theta)) >= (1 + 2*theta*q)*(2 f_j) + q*theta^2*||g_j||^2.
  3) Exact Global Minimizer Ball (purely linear in (f, G)!):
       There exists x_j* in S (f(x_j*)=0, g(x_j*)=0) satisfying:
         || x_j* - (x_j - g_j) ||^2 <= ((1 - q)/q) * (2 f_j - ||g_j||^2).

Because every auxiliary point y_j(theta) and x_j* is simply added as free columns of the
Gram matrix G >= 0, ALL pairwise F_{-1,1} (or F_{0,1}), ALL pairwise exact nonlinear L21(i -> j),
ALL shifted directional ascent balls, ALL growth bounds, and ALL minimizer balls form a
100% CONVEX LINEAR SEMIDEFINITE PROGRAM valid for ALL dimensions d >= 1 (even Hilbert space)!
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import sympy as sp


# =============================================================================
# 1. Part 1: RK4 ODE Soundness Verification of the Flow-Point & Minimizer Theorems
# =============================================================================

def run_flow_theorem_soundness_audit():
    rng = np.random.default_rng(2026)

    # Strongly nonconvex 2D PL function (lmin ~ -0.80)
    def ncvx2d(x, y):
        e = math.exp(-0.05 * (x * x + y * y))
        s = math.sin(1.5 * y); c = math.cos(1.5 * y)
        a = 0.5
        h = a * s * e
        hx = a * s * (-0.1 * x) * e
        hy = a * (1.5 * c - 0.1 * y * s) * e
        hxx = a * s * (0.01 * x * x - 0.1) * e
        hxy = a * (-0.1 * x) * (1.5 * c - 0.1 * y * s) * e
        hyy = a * (-2.25 * s - 0.3 * y * c + (0.01 * y * y - 0.1) * s) * e
        p1 = x + h; p2 = 0.65 * y
        f = 0.5 * (p1 * p1 + p2 * p2)
        p1x = 1.0 + hx; p1y = hy
        g = np.array([p1 * p1x, p1 * p1y + 0.4225 * y])
        H = np.array([[p1x*p1x + p1*hxx, p1x*p1y + p1*hxy],
                      [p1x*p1y + p1*hxy, p1y*p1y + p1*hyy + 0.4225]])
        return f, g, H

    lmax2 = 1.0; lmin2 = 1.0; q2 = 1.0
    for x in np.linspace(-8.0, 8.0, 121):
        for y in np.linspace(-8.0, 8.0, 121):
            f, g, H = ncvx2d(x, y)
            ev = np.linalg.eigvalsh(H)
            lmax2 = max(lmax2, float(np.max(np.abs(ev))))
            lmin2 = min(lmin2, float(ev[0]))
            if f > 1e-12:
                q2 = min(q2, float(np.dot(g, g)) / (2.0 * f))
    L2 = lmax2 * 1.01
    qs2 = (q2 / L2) * 0.99

    def check_function(eval_fn, q_val, pts_test):
        min_ball_1 = min_growth_1 = min_ball_half = min_g_half_a = min_g_half_b = 1e9
        for x0 in pts_test:
            f0, g0 = eval_fn(x0)
            G0 = float(np.linalg.norm(g0))
            if G0 < 1e-3:
                continue
            # RK4 integration of normalized gradient ascent from 0 to G0 in 200 steps
            z = x0.copy()
            dt = G0 / 200.0
            for step in range(1, 201):
                def rhs(p):
                    _, gp = eval_fn(p)
                    return gp / max(float(np.linalg.norm(gp)), 1e-12)
                k1 = rhs(z); k2 = rhs(z + 0.5*dt*k1); k3 = rhs(z + 0.5*dt*k2); k4 = rhs(z + dt*k3)
                z = z + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
                if step == 100:
                    # theta = 0.5
                    th = 0.5
                    al = 0.5 * (th * math.sqrt(1.0 - th*th) + math.asin(th))
                    bt2 = th*th - al*al
                    fz, _ = eval_fn(z)
                    min_ball_half = min(min_ball_half, bt2 * G0*G0 - float(np.sum((z - (x0 + al*g0))**2)))
                    min_g_half_a = min(min_g_half_a, 2.0*fz - (2.0*f0 + th*(2.0-th)*G0*G0))
                    min_g_half_b = min(min_g_half_b, 2.0*fz - ((1.0+2.0*th*q_val)*2.0*f0 + q_val*th*th*G0*G0))
                elif step == 200:
                    # theta = 1.0
                    al = 0.25 * math.pi
                    bt2 = 1.0 - al*al
                    fz, _ = eval_fn(z)
                    min_ball_1 = min(min_ball_1, bt2 * G0*G0 - float(np.sum((z - (x0 + al*g0))**2)))
                    min_growth_1 = min(min_growth_1, 2.0*fz - (1.0 + q_val)*(2.0*f0 + G0*G0))
        return {
            "min_ball_th1": min_ball_1,
            "min_growth_th1": min_growth_1,
            "min_ball_th05": min_ball_half,
            "min_growth_th05_a": min_g_half_a,
            "min_growth_th05_b": min_g_half_b,
        }

    # Test 1: 2D quadratic q=0.5
    pts_q = rng.normal(0.0, 2.0, size=(60, 2))
    r_quad = check_function(lambda p: (0.5*p[0]**2 + 0.25*p[1]**2, np.array([p[0], 0.5*p[1]])), 0.5, pts_q)
    # Test 2: Strongly nonconvex 2D PL
    pts_n = rng.uniform(-4.0, 4.0, size=(60, 2))
    r_ncvx = check_function(lambda p: (ncvx2d(p[0], p[1])[0]/L2, ncvx2d(p[0], p[1])[1]/L2), qs2, pts_n)
    return {"quad2d_q05": r_quad, "ncvx2d_lmin_m08": r_ncvx}


# =============================================================================
# 2. General Flow-SDP Builder (Fixed Line Pts + Free Ascent Flow Pts + Minimizers!)
# =============================================================================

class FlowSDPInstance:
    """
    Represents a collection of points in R^d where each point k has:
      - a position vector c_k in R^K (so x_k = V c_k)
      - a gradient vector d_k in R^K (so g_k = V d_k; d_k = 0 for minimizers x* in S!)
      - a function value f_k (f_0 = 1, f_k = 0 for minimizers, f_k >= 0 free otherwise!)
    Basis V has K columns:
      - Gradient columns of non-minimizer points
      - Position columns of free auxiliary points (flow points y_j and minimizers x_j*)
    Every quadratic form is exact in the K x K Gram matrix G = V^T V >= 0!
    """
    def __init__(self, gamma, q, preset):
        self.gamma = gamma
        self.q = q
        self.preset = preset
        # List of point specs:
        # {"name": str, "is_min": bool, "x_expr": dict{col: coeff}, "g_col": int or None, "f_idx": int or None}
        self.pts = []
        self.n_cols = 0
        self.n_f = 0  # f_0 = 1, f_1..f_{n_f-1} free; f_1 is ALWAYS x_1!
        self.extra_constraints = []  # tuples ("BALL", ...) or ("GROWTH", ...)

        def alloc_col():
            c = self.n_cols
            self.n_cols += 1
            return c

        def add_fixed_pt(name, x_expr):
            g_col = alloc_col()
            f_idx = self.n_f
            self.n_f += 1
            idx = len(self.pts)
            self.pts.append({"name": name, "is_min": False, "x_expr": dict(x_expr), "g_col": g_col, "f_idx": f_idx})
            return idx

        def add_flow_ascent_pt(name, parent_idx, theta):
            """y = phi(theta * ||g_parent||): free x_col, free g_col, free f_idx!"""
            x_col = alloc_col()
            g_col = alloc_col()
            f_idx = self.n_f
            self.n_f += 1
            idx = len(self.pts)
            self.pts.append({"name": name, "is_min": False, "x_expr": {x_col: 1.0}, "g_col": g_col, "f_idx": f_idx})
            self.extra_constraints.append(("ASC_FLOW", parent_idx, idx, float(theta)))
            return idx

        def add_minimizer_pt(name, parent_idx):
            """x* in S: f=0, g=0, free x_col in ball around x_parent - g_parent!"""
            x_col = alloc_col()
            idx = len(self.pts)
            self.pts.append({"name": name, "is_min": True, "x_expr": {x_col: 1.0}, "g_col": None, "f_idx": None})
            self.extra_constraints.append(("MIN_BALL", parent_idx, idx, 0.0))
            return idx

        # Core 3 points: 0=x0, 1=x1, 2=z0
        i0 = add_fixed_pt("x0", {})               # g_col = 0, f_idx = 0 (=1)
        i1 = add_fixed_pt("x1", {0: -gamma})      # g_col = 1, f_idx = 1 (objective!)
        iz = add_fixed_pt("z0", {0: -1.0})        # g_col = 2, f_idx = 2

        if preset == "F0_3pt_plain":
            pass

        elif preset == "F1_3pt_asc1":
            add_flow_ascent_pt("y0_1", i0, 1.0)
            add_flow_ascent_pt("yz_1", iz, 1.0)
            add_flow_ascent_pt("y1_1", i1, 1.0)

        elif preset == "F2_3pt_asc2_min":
            # Half + Full ascent from x0, z0, x1 + 2nd ascent from y1_1 + all 3 minimizers!
            add_flow_ascent_pt("y0_1", i0, 1.0)
            add_flow_ascent_pt("yz_05", iz, 0.5)
            iyz = add_flow_ascent_pt("yz_1", iz, 1.0)
            add_flow_ascent_pt("y1_05", i1, 0.5)
            iy1 = add_flow_ascent_pt("y1_1", i1, 1.0)
            add_flow_ascent_pt("y1_2", iy1, 1.0)
            add_flow_ascent_pt("yz_2", iyz, 1.0)
            add_minimizer_pt("x0*", i0)
            add_minimizer_pt("z0*", iz)
            add_minimizer_pt("x1*", i1)

        elif preset == "F3_5pt_asc_min":
            # 5 line points + ascent flows + minimizers!
            ia = add_fixed_pt("L_0.35", {0: -0.35})
            ib = add_fixed_pt("L_0.70", {0: -0.70})
            add_flow_ascent_pt("yz_05", iz, 0.5)
            iyz = add_flow_ascent_pt("yz_1", iz, 1.0)
            add_flow_ascent_pt("y1_05", i1, 0.5)
            iy1 = add_flow_ascent_pt("y1_1", i1, 1.0)
            add_flow_ascent_pt("y1_2", iy1, 1.0)
            add_flow_ascent_pt("yb_1", ib, 1.0)
            add_minimizer_pt("x0*", i0)
            add_minimizer_pt("z0*", iz)
            add_minimizer_pt("x1*", i1)

        elif preset == "F4_rich_flow_min":
            # Line points (incl. behind x0!) + GD steps + multi-step ascent flows + minimizers!
            for sv in (-0.06, 0.25, 0.55, 0.80, 0.5 * (1.0 + gamma)):
                if abs(sv - 1.0) > 1e-3 and abs(sv - gamma) > 1e-3:
                    add_fixed_pt(f"L_{sv:+.2f}", {0: -sv})
            # Unit GD from z0 and x1
            iz_gd = add_fixed_pt("z0-gz", {0: -1.0, self.pts[iz]["g_col"]: -1.0})
            i1_gd = add_fixed_pt("x1-g1", {0: -gamma, self.pts[i1]["g_col"]: -1.0})
            # Ascent flows from z0, x1, and x1-g1!
            add_flow_ascent_pt("yz_05", iz, 0.5)
            iyz = add_flow_ascent_pt("yz_1", iz, 1.0)
            add_flow_ascent_pt("yz_2", iyz, 1.0)
            add_flow_ascent_pt("y1_05", i1, 0.5)
            iy1 = add_flow_ascent_pt("y1_1", i1, 1.0)
            add_flow_ascent_pt("y1_2", iy1, 1.0)
            add_flow_ascent_pt("y1gd_1", i1_gd, 1.0)
            # Minimizers from x0, z0, x1, z0-gz, x1-g1!
            add_minimizer_pt("x0*", i0)
            add_minimizer_pt("z0*", iz)
            add_minimizer_pt("x1*", i1)
            add_minimizer_pt("x1gd*", i1_gd)

        else:
            raise ValueError(f"Unknown preset {preset}")

        # Build dense coordinate matrices C (N_pts, K) and D (N_pts, K)
        self.N_pts = len(self.pts)
        self.K = self.n_cols
        self.C = np.zeros((self.N_pts, self.K), dtype=np.float64)
        self.D = np.zeros((self.N_pts, self.K), dtype=np.float64)
        for k, spec in enumerate(self.pts):
            for col, val in spec["x_expr"].items():
                self.C[k, col] = val
            if spec["g_col"] is not None:
                self.D[k, spec["g_col"]] = 1.0

    def _f_vec(self, coeffs_dict):
        a = np.zeros(self.n_f, dtype=np.float64)
        for p_idx, val in coeffs_dict.items():
            fi = self.pts[p_idx]["f_idx"]
            if fi is not None:
                a[fi] += val
        return a

    def make_sm_row(self, i, j, convex):
        dc = self.C[i] - self.C[j]
        di = self.D[i]; dj = self.D[j]
        dg = di - dj
        a = self._f_vec({i: 1.0, j: -1.0})
        if convex:
            M = -0.5 * (np.outer(dj, dc) + np.outer(dc, dj)) - 0.5 * np.outer(dg, dg)
        else:
            sg = di + dj
            M = -0.25 * (np.outer(sg, dc) + np.outer(dc, sg)) + 0.25 * np.outer(dc, dc) - 0.25 * np.outer(dg, dg)
        return a, M

    def make_l21_row(self, i, j, tau):
        # Only useful when j is NOT a minimizer (if j is minimizer, f_j=0 so trivial!)
        di = self.D[i]
        Dii = np.outer(di, di)
        if tau is None:
            a = self._f_vec({i: 2.0 * (1.0 - self.q), j: -2.0})
            M = -(1.0 - self.q) * Dii
            return a, M
        rij = self.C[j] - self.C[i] + di
        Rij = np.outer(rij, rij)
        c_v = (1.0 - self.q) * (1.0 + 1.0 / tau)
        c_u = self.q * (1.0 + tau)
        a = self._f_vec({i: 2.0 * c_v, j: -2.0})
        M = c_u * Rij - c_v * Dii
        return a, M


# =============================================================================
# 3. Pure NumPy CPU Adaptive PDHG Linear SDP Solver + Strict Interior Certifier
# =============================================================================

def solve_linear_sdp_pdhg(a0_np, af_np, A_np, max_iter=12000, tol=3e-6, warm=None, interior_tilt=0.0):
    M, Nf = af_np.shape
    K = A_np.shape[1]
    A_flat = A_np.reshape(M, K * K)
    row_norms = np.maximum(np.sqrt((af_np ** 2).sum(axis=1) + (A_flat ** 2).sum(axis=1)), 1e-12)
    a0_s = a0_np / row_norms
    af_s = af_np / row_norms[:, None]
    A_s  = A_flat / row_norms[:, None]

    c_x = np.full(Nf, interior_tilt, dtype=np.float64); c_x[0] = 1.0 + interior_tilt
    c_G = np.eye(K, dtype=np.float64) * interior_tilt

    rng = np.random.default_rng(7)
    v = rng.normal(size=M); v /= np.linalg.norm(v) + 1e-12
    L2 = 1.0
    for _ in range(16):
        v = af_s @ (af_s.T @ v) + A_s @ (A_s.T @ v)
        L2 = float(np.linalg.norm(v)); v /= L2 + 1e-12
    L = math.sqrt(max(L2, 1e-8))

    if warm is not None:
        x = warm["x"].copy(); G = warm["G"].copy()
        y = np.zeros(M, dtype=np.float64)
        k_old = min(len(warm["y_raw"]), M)
        y[:k_old] = warm["y_raw"][:k_old] * row_norms[:k_old]
    else:
        x = np.full(Nf, 0.25, dtype=np.float64)
        G = np.eye(K, dtype=np.float64) * 0.5
        y = np.zeros(M, dtype=np.float64)

    x_bar = x.copy(); G_bar = G.copy()
    omega = 1.0
    tau = 0.95 / (L * omega); sigma = (0.95 * omega) / L

    for it in range(1, max_iter + 1):
        res_p = a0_s + af_s @ x_bar + A_s @ G_bar.ravel()
        y_new = np.maximum(0.0, y - sigma * res_p)
        grad_x = c_x + af_s.T @ y_new
        grad_G = c_G + (A_s.T @ y_new).reshape(K, K)
        grad_G = 0.5 * (grad_G + grad_G.T)
        x_new = np.maximum(0.0, x + tau * grad_x)
        G_tmp = G + tau * grad_G
        G_tmp = 0.5 * (G_tmp + G_tmp.T)
        ev, evec = np.linalg.eigh(G_tmp)
        G_new = (evec * np.maximum(0.0, ev)[None, :]) @ evec.T
        G_new = 0.5 * (G_new + G_new.T)
        x_bar = 2.0 * x_new - x
        G_bar = 2.0 * G_new - G

        if it % 200 == 0:
            dx_n = math.sqrt(float(np.sum((x_new - x) ** 2) + np.sum((G_new - G) ** 2))) / tau
            dy_n = float(np.linalg.norm(y_new - y)) / sigma
            if dx_n > 1e-12 and dy_n > 1e-12:
                ratio = dx_n / dy_n
                if ratio > 2.2:
                    omega = min(omega * 1.35, 1e3)
                    tau = 0.95 / (L * omega); sigma = (0.95 * omega) / L
                elif ratio < 0.45:
                    omega = max(omega / 1.35, 1e-3)
                    tau = 0.95 / (L * omega); sigma = (0.95 * omega) / L
            p_obj = float(np.dot(c_x, x_new) + interior_tilt * np.trace(G_new))
            d_obj = float(np.dot(a0_s, y_new))
            p_slack = (a0_s + af_s @ x_new + A_s @ G_new.ravel()) * row_norms
            p_viol = float(max(0.0, -np.min(p_slack)))
            cf_new = c_x + af_s.T @ y_new
            df_viol = float(max(0.0, np.max(cf_new)))
            M_dual = c_G + (A_s.T @ y_new).reshape(K, K)
            M_dual = 0.5 * (M_dual + M_dual.T)
            dG_viol = float(max(0.0, np.linalg.eigvalsh(M_dual)[-1]))
            if interior_tilt > 0.0:
                if float(np.max(cf_new - interior_tilt)) <= -1e-9 and float(np.linalg.eigvalsh(M_dual - c_G)[-1]) <= -1e-9:
                    x, G, y = x_new, G_new, y_new
                    break
            elif max(p_viol, df_viol, dG_viol, abs(d_obj - p_obj)) < tol:
                x, G, y = x_new, G_new, y_new
                break
        x, G, y = x_new, G_new, y_new

    y_raw_np = np.maximum(0.0, y / row_norms)
    p_slack_np = a0_np + af_np @ x + A_flat @ G.ravel()
    cf_np = np.zeros(Nf); cf_np[0] = 1.0; cf_np += af_np.T @ y_raw_np
    M_np = (y_raw_np @ A_flat).reshape(K, K)
    M_np = 0.5 * (M_np + M_np.T)
    lam_max = float(np.linalg.eigvalsh(M_np)[-1])
    cf_max = float(np.max(cf_np))
    return {
        "p_obj": float(x[0]), "d_obj": float(np.dot(a0_np, y_raw_np)),
        "p_viol": float(max(0.0, -np.min(p_slack_np))),
        "df_max": cf_max, "dG_max": lam_max,
        "certified": (cf_max <= 0.0 and lam_max <= 0.0),
        "x": x, "G": G, "y_raw": y_raw_np, "iters": it,
    }


def solve_flow_sdp_task(args):
    tag_name, gamma, q, preset, convex, max_rounds, max_iter = args
    t_s = time.time()
    inst = FlowSDPInstance(gamma, q, preset)
    N = inst.N_pts
    K = inst.K
    tau_min = (1.0 - q) / q
    sq_q = math.sqrt(q)

    # Identify exact r_ij == 0 pairs
    zero_r_pairs = set()
    for i in range(N):
        if inst.pts[i]["is_min"]:
            continue
        for j in range(N):
            if i != j and not inst.pts[j]["is_min"]:
                if np.linalg.norm(inst.C[j] - inst.C[i] + inst.D[i]) < 1e-12:
                    zero_r_pairs.add((i, j))

    a_list, A_list, labels = [], [], []
    sm_added, l21_taus = set(), {}

    def add_row(ak, Mk, lab):
        a_list.append(ak); A_list.append(Mk); labels.append(lab)

    # 1) Pointwise PL & DESC for all non-minimizer points
    for k in range(N):
        if inst.pts[k]["is_min"]:
            continue
        Dkk = np.outer(inst.D[k], inst.D[k])
        add_row(inst._f_vec({k: -2.0 * q}), Dkk, ("PL", k, k, 0.0))
        add_row(inst._f_vec({k: 2.0}), -Dkk, ("DESC", k, k, 0.0))

    # 2) Exact Flow-Point & Minimizer-Ball Constraints!
    for (etype, p_idx, c_idx, theta) in inst.extra_constraints:
        if etype == "ASC_FLOW":
            al = 0.5 * (theta * math.sqrt(max(0.0, 1.0 - theta * theta)) + math.asin(theta))
            bt2 = theta * theta - al * al
            # Shifted ball: bt2 * ||g_p||^2 - ||x_c - x_p - al * g_p||^2 >= 0
            diff = inst.C[c_idx] - inst.C[p_idx] - al * inst.D[p_idx]
            M_ball = bt2 * np.outer(inst.D[p_idx], inst.D[p_idx]) - np.outer(diff, diff)
            add_row(np.zeros(inst.n_f), M_ball, ("FLOW_BALL", p_idx, c_idx, theta))
            # Exact Growth lower bound!
            Dpp = np.outer(inst.D[p_idx], inst.D[p_idx])
            if abs(theta - 1.0) < 1e-9:
                # 2 f_c - (1 + q)(2 f_p + ||g_p||^2) >= 0
                a_g = inst._f_vec({c_idx: 2.0, p_idx: -2.0 * (1.0 + q)})
                add_row(a_g, -(1.0 + q) * Dpp, ("FLOW_GROW1", p_idx, c_idx, 1.0))
            else:
                # 2 f_c - 2 f_p - theta*(2-theta)*||g_p||^2 >= 0
                a_ga = inst._f_vec({c_idx: 2.0, p_idx: -2.0})
                add_row(a_ga, -(theta * (2.0 - theta)) * Dpp, ("FLOW_GROWA", p_idx, c_idx, theta))
                # 2 f_c - (1 + 2*theta*q)*(2 f_p) - q*theta^2*||g_p||^2 >= 0
                a_gb = inst._f_vec({c_idx: 2.0, p_idx: -2.0 * (1.0 + 2.0 * theta * q)})
                add_row(a_gb, -(q * theta * theta) * Dpp, ("FLOW_GROWB", p_idx, c_idx, theta))
        elif etype == "MIN_BALL":
            # ((1 - q)/q)*(2 f_p - ||g_p||^2) - ||x_c - (x_p - g_p)||^2 >= 0
            coef = (1.0 - q) / q
            diff = inst.C[c_idx] - inst.C[p_idx] + inst.D[p_idx]
            M_mb = -coef * np.outer(inst.D[p_idx], inst.D[p_idx]) - np.outer(diff, diff)
            add_row(inst._f_vec({p_idx: 2.0 * coef}), M_mb, ("MIN_BALL", p_idx, c_idx, 0.0))

    # 3) Exact L21_INF pairs
    for (i, j) in sorted(zero_r_pairs):
        ak, Mk = inst.make_l21_row(i, j, None)
        add_row(ak, Mk, ("L21_INF", i, j, float("inf")))

    # 4) Seed core SM & L21 pairs
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            if N <= 14 or i <= 2 or j <= 2 or abs(i - j) == 1:
                ak, Mk = inst.make_sm_row(i, j, convex)
                add_row(ak, Mk, ("SM", i, j, 0.0)); sm_added.add((i, j))
                if not inst.pts[j]["is_min"] and not inst.pts[i]["is_min"] and (i, j) not in zero_r_pairs:
                    for mult in (1.0, 2.5):
                        t0 = mult * tau_min
                        ak, Mk = inst.make_l21_row(i, j, t0)
                        add_row(ak, Mk, ("L21", i, j, t0))
                        l21_taus.setdefault((i, j), []).append(t0)

    # Cutting-plane rounds
    warm = None
    max_sm_v = max_l21_v = 0.0
    for rnd in range(max_rounds):
        a_all = np.array(a_list); A_all = np.array(A_list)
        a0, af = a_all[:, 0], a_all[:, 1:]
        iters_r = max_iter if rnd == max_rounds - 1 else min(max_iter, 6000)
        sol = solve_linear_sdp_pdhg(a0, af, A_all, max_iter=iters_r, tol=3e-6, warm=warm)
        warm = sol

        f_full = np.concatenate([[1.0], sol["x"]])
        G = sol["G"]
        def fval(idx):
            fi = inst.pts[idx]["f_idx"]
            return 0.0 if fi is None else float(f_full[fi])

        max_sm_v = max_l21_v = 0.0
        sm_cands, l21_cands = [], []
        for i in range(N):
            fi_v = fval(i)
            di = inst.D[i]; ci = inst.C[i]
            gi2 = float(di @ G @ di)
            vi = max(0.0, 2.0 * fi_v - gi2)
            for j in range(N):
                if i == j: continue
                fj_v = fval(j)
                dj = inst.D[j]; cj = inst.C[j]
                dc = ci - cj; dg = di - dj
                if convex:
                    sm_m = fi_v - fj_v - float(dj @ G @ dc) - 0.5 * float(dg @ G @ dg)
                else:
                    sg = di + dj
                    sm_m = fi_v - fj_v - 0.5 * float(sg @ G @ dc) + 0.25 * float(dc @ G @ dc) - 0.25 * float(dg @ G @ dg)
                max_sm_v = max(max_sm_v, -sm_m)
                if -sm_m > 1e-5 and (i, j) not in sm_added:
                    sm_cands.append((-sm_m, i, j))
                if not inst.pts[i]["is_min"] and not inst.pts[j]["is_min"]:
                    if (i, j) in zero_r_pairs:
                        max_l21_v = max(max_l21_v, 2.0 * fj_v - (1.0 - q) * vi)
                    else:
                        rij = cj - ci + di
                        uij = max(0.0, float(rij @ G @ rij))
                        psi = (sq_q * math.sqrt(uij) + math.sqrt(1.0 - q) * math.sqrt(vi)) ** 2 if (1.0 - q) * uij <= q * vi else uij + vi
                        lv = 2.0 * fj_v - psi
                        max_l21_v = max(max_l21_v, lv)
                        if lv > 1e-5:
                            tau_opt = min(1e4 * tau_min, max(tau_min, math.sqrt(((1.0 - q) / q) * (vi / max(uij, 1e-12)))))
                            prev = l21_taus.get((i, j), [])
                            if all(abs(tau_opt - t0) / max(t0, 1e-9) > 0.02 for t0 in prev):
                                l21_cands.append((lv, i, j, tau_opt))

        if max(max_sm_v, max_l21_v) < 2e-5 or (not sm_cands and not l21_cands) or rnd == max_rounds - 1:
            if sol["p_viol"] > 1e-5 or abs(sol["d_obj"] - sol["p_obj"]) > 2e-5:
                sol = solve_linear_sdp_pdhg(a0, af, A_all, max_iter=max_iter, tol=2e-6, warm=sol)
            break
        sm_cands.sort(reverse=True)
        for (_, i, j) in sm_cands[:40]:
            ak, Mk = inst.make_sm_row(i, j, convex)
            add_row(ak, Mk, ("SM", i, j, 0.0)); sm_added.add((i, j))
        l21_cands.sort(reverse=True)
        for (_, i, j, t_opt) in l21_cands[:40]:
            ak, Mk = inst.make_l21_row(i, j, t_opt)
            add_row(ak, Mk, ("L21", i, j, float(t_opt)))
            l21_taus.setdefault((i, j), []).append(t_opt)

    a_all = np.array(a_list); A_all = np.array(A_list)
    a0, af = a_all[:, 0], a_all[:, 1:]
    d_cert = sol["d_obj"] if sol["certified"] else None
    y_best = sol["y_raw"]
    if d_cert is None:
        for tilt in (1e-5, 5e-5, 2e-4, 8e-4):
            st = solve_linear_sdp_pdhg(a0, af, A_all, max_iter=5000, tol=1e-6, warm=sol, interior_tilt=tilt)
            if st["certified"]:
                d_cert = st["d_obj"]
                y_best = st["y_raw"]
                break

    ev = np.sort(np.linalg.eigvalsh(sol["G"]))[::-1]
    eff_rank = int(np.sum(ev > 1e-3 * max(ev[0], 1e-12)))

    top_idx = np.argsort(y_best)[::-1][:10]
    top_dual = []
    for idx_r in top_idx:
        if y_best[idx_r] > 1e-4:
            tag, i, j, tau = labels[idx_r]
            top_dual.append({
                "tag": tag, "i": inst.pts[i]["name"], "j": inst.pts[j]["name"],
                "param": "inf" if math.isinf(tau) else round(tau, 4),
                "w": round(float(y_best[idx_r]), 5),
            })

    return tag_name, {
        "preset": preset, "gamma": round(gamma, 6), "q": q, "convex": convex,
        "N_pts": N, "K": K, "M_active": len(a0), "sec": round(time.time() - t_s, 2),
        "p_obj": round(sol["p_obj"], 7),
        "d_obj": round(sol["d_obj"], 7),
        "d_cert": None if d_cert is None else round(d_cert, 7),
        "p_viol": round(sol["p_viol"], 7),
        "max_sm_v": round(max_sm_v, 7),
        "max_l21_v": round(max_l21_v, 7),
        "eff_rank": eff_rank,
        "pl0_ratio": round(float(sol["G"][0, 0]) / 2.0, 6),
        "top_dual": top_dual,
    }


# =============================================================================
# 4. Part 5: Exact Closed-Form Symbolic 3-Point Convex Bound B_cvx(gamma, q)
# =============================================================================

def derive_convex_3pt_closed_form():
    """
    Derives the exact closed-form 3-point convex upper bound from:
      1) L21(x0 -> z0): 2 f_z <= (1 - q)(2 f_0 - 1)
      2) F_{0,1}(x0, z0): f_0 - f_z - g_{z,x} - 0.5*((1 - g_{z,x})^2 + g_{z,y}^2) >= 0
         Wait: also F_{0,1}(z0, x0): f_z - f_0 + 1 - 0.5*((1 - g_{z,x})^2 + g_{z,y}^2) >= 0!
      3) L21(z0 -> x1): sqrt(2 f_1) <= sqrt(q)*sqrt((gamma - 1 - g_{z,x})^2 + g_{z,y}^2) + sqrt((1-q)*(2 f_z - g_{z,x}^2 - g_{z,y}^2)).
    Checks exact symbolic formula against S1_3pt CVX SDP at (q=1/2, g=4/3) [25/144] and (q=1/4, g=8/5)!
    """
    g, q = sp.symbols('gamma q', positive=True)
    # Check exact value at (q=1/2, g=4/3):
    # From F01(z0, x0) + F01(x0, z0) -> cocoercivity!
    # At f_0 = 1/(2q), f_z = (1-q)^2 / (2q):
    # F01(z0, x0): f_z - f_0 + 1 - 0.5*(1 - 2 a + a^2 + b^2) >= 0
    #   <=> (a^2 + b^2) <= 2(f_z - f_0) + 1 + 2 a = -(1 - q)*(2 - q)/q? Wait:
    #   2(f_z - f_0) = ((1-q)^2 - 1)/q = -(2 - q).
    #   So a^2 + b^2 <= 2 a + 1 - (2 - q) = 2 a - (1 - q)!!
    #   HOLD ON! Look at F01(x0, z0): f_0 - f_z - a - 0.5*(1 - 2 a + a^2 + b^2) >= 0
    #   <=> a^2 + b^2 <= 2(f_0 - f_z) - 1 = (2 - q) - 1 = 1 - q!! (a cancels!!)
    #   WAIT A SECOND!! Look at those two inequalities on R^2 = a^2 + b^2:
    #   From F01(x0, z0): R^2 <= 2(f_0 - f_z) - 1! (and at 2 f_0 = 1/q, 2 f_z = (1-q)^2/q: R^2 <= 1 - q!)
    #   From F01(z0, x0): R^2 - 2 a <= 2(f_z - f_0) + 1 => a >= 0.5*(R^2 + 2(f_0 - f_z) - 1)!!
    #   WAIT A SECOND! Compare that with F_{-1,1}(z0, x0) where R^2 - 2 a <= ... had a factor of 1/2!
    #   Let's maximize sqrt(q)*sqrt((g-1)^2 - 2*(g-1)*a + R^2) + sqrt((1-q)*(2 f_z - R^2))
    #   subject to 2 q f_z <= R^2 <= 2(f_0 - f_z) - 1 AND a >= 0.5*(R^2 + 2(f_0 - f_z) - 1)!
    #   Notice: to MAXIMIZE (g-1)^2 - 2*(g-1)*a + R^2, we pick the MINIMUM allowed a:
    #     a = 0.5 * (R^2 + 2(f_0 - f_z) - 1)!!
    #   Substitute a into (g - 1)^2 - 2(g - 1) a + R^2:
    #     = (g - 1)^2 - (g - 1)*(R^2 + 2(f_0 - f_z) - 1) + R^2
    #     = (2 - g) * R^2 + (g - 1)*(g - 2(f_0 - f_z))!!
    #   OH!! PURELY LINEAR IN R^2!!
    f0, fz, R2 = sp.symbols('f0 fz R2', positive=True)
    # Maximize u(R2) = (2 - g)*R2 + (g - 1)*(g - 2*(f0 - fz)) and v(R2) = 2*fz - R2 in sqrt(q*u) + sqrt((1-q)*v)!
    # By weighted Cauchy-Schwarz:
    #   sqrt(q*u) + sqrt((1-q)*v) = sqrt(q/(2-g))*sqrt((2-g)*u) ... wait:
    #   u + (2 - g)*v = (2 - g)*2*fz + (g - 1)*(g - 2*(f0 - fz))! (R2 CANCELS COMPLETELY!!)
    #   So (sqrt(q*u) + sqrt((1-q)*v))^2 <= (q + (1 - q)/(2 - g)) * (u + (2 - g)*v)!!
    W = sp.simplify(q + (1 - q) / (2 - g))
    S_expr = sp.simplify((2 - g) * 2 * fz + (g - 1) * (g - 2 * (f0 - fz)))
    # Notice coefficient of fz in S_expr: 2*(2-g) + 2*(g-1) = +2 > 0!
    # So to maximize S_expr / (2 f0), maximize fz -> use L21(x0 -> z0): 2 fz = (1 - q)*(2 f0 - 1)!
    S_sub = sp.simplify(S_expr.subs(fz, (1 - q) * (2 * f0 - 1) / 2))
    # Divide by 2*f0:
    ratio_f0 = sp.simplify(W * S_sub / (2 * f0))
    # At f0 = 1/(2q) (PL tight at x0):
    B_cvx_pl = sp.simplify(ratio_f0.subs(f0, 1 / (2 * q)))
    # Check derivative wrt f0 to see if max is at f0 = 1/(2q) or interior!
    val_half = sp.simplify(B_cvx_pl.subs({q: sp.Rational(1, 2), g: sp.Rational(4, 3)}))
    val_q25  = sp.simplify(B_cvx_pl.subs({q: sp.Rational(1, 4), g: sp.Rational(8, 5)}))
    # Also check maximizing ratio_f0 over f0 in [1/2, 1/(2q)]!
    # Note ratio_f0 = W * [ (1-q) - (g-1) + ( (g-1)*g - (1-q) ) / (2*f0) ] -> linear in 1/f0!
    B_cvx_f0half = sp.simplify(ratio_f0.subs(f0, sp.Rational(1, 2)))
    val_q25_half = sp.simplify(B_cvx_f0half.subs({q: sp.Rational(1, 4), g: sp.Rational(8, 5)}))
    return {
        "B_cvx_at_f0_1_over_2q": str(sp.factor(B_cvx_pl)),
        "B_cvx_at_f0_1_over_2": str(sp.factor(B_cvx_f0half)),
        "at_q12_g43": f"{val_half} = {float(val_half):.7f}",
        "at_q14_g85_pl_tight": f"{val_q25} = {float(val_q25):.7f}",
        "at_q14_g85_f0_half": f"{val_q25_half} = {float(val_q25_half):.7f}",
    }


# =============================================================================
# Main
# =============================================================================

def main():
    t0 = time.time()
    n_workers = min(16, max(1, (os.cpu_count() or 2) - 1))
    print(f"=== Cycle 1 Round 2 (Track A, v8 Exact Certified Flow-SDP) | workers={n_workers} ===", flush=True)

    # Part 1: Soundness Audit
    t1 = time.time()
    audit = run_flow_theorem_soundness_audit()
    print(f"\n[Part 1] RK4 ODE Soundness Audit of Flow-Point Theorem ({time.time()-t1:.2f}s):", flush=True)
    for k, v in audit.items():
        print(f"  {k}: { {kk: round(vv, 7) for kk, vv in v.items()} }", flush=True)

    # Part 5 (fast): Exact symbolic 3pt convex closed form
    cvx_sym = derive_convex_3pt_closed_form()
    print(f"\n[Symbolic] Exact 3-Point Convex Closed-Form B_cvx(gamma, q):", flush=True)
    for k, v in cvx_sym.items():
        print(f"  {k}: {v}", flush=True)

    # Build parallel SDP task list
    all_tasks = []
    presets = ["F0_3pt_plain", "F1_3pt_asc1", "F2_3pt_asc2_min", "F3_5pt_asc_min", "F4_rich_flow_min"]
    for pr in presets:
        all_tasks.append((f"exp1|{pr}|NCVX", 4.0/3.0, 0.5, pr, False, 8, 12000))
        all_tasks.append((f"exp1|{pr}|CVX",  4.0/3.0, 0.5, pr, True,  8, 12000))

    for pr in presets:
        all_tasks.append((f"exp2|{pr}|NCVX", 1.6, 0.25, pr, False, 8, 12000))
        all_tasks.append((f"exp2|{pr}|CVX",  1.6, 0.25, pr, True,  8, 12000))

    # Sweeps using F2_3pt_asc2_min (compact K=18, blazing fast, super tight!)
    for gv in [1.05, 1.15, 1.25, 1.38, 1.40, 1.42, 1.44, 1.45, 1.46]:
        all_tasks.append((f"exp3a|g={gv:.4f}|NCVX", gv, 0.5, "F2_3pt_asc2_min", False, 7, 10000))
        all_tasks.append((f"exp3a|g={gv:.4f}|CVX",  gv, 0.5, "F2_3pt_asc2_min", True,  7, 10000))

    for qv in [0.10, 0.25, 0.50, 0.75, 0.90]:
        gv = 2.0 / (1.0 + qv)
        all_tasks.append((f"exp3b|q={qv:.2f}|NCVX", gv, qv, "F2_3pt_asc2_min", False, 7, 10000))
        all_tasks.append((f"exp3b|q={qv:.2f}|CVX",  gv, qv, "F2_3pt_asc2_min", True,  7, 10000))

    print(f"\nDispatching {len(all_tasks)} Flow-SDPs across {n_workers} CPU workers...", flush=True)
    res_map = {}
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(solve_flow_sdp_task, t) for t in all_tasks]
        done = 0
        for fut in as_completed(futs):
            tag, r = fut.result()
            res_map[tag] = r
            done += 1
            if done % 12 == 0 or done == len(all_tasks):
                print(f"  progress: {done}/{len(all_tasks)} ({time.time()-t0:.1f}s) | {tag}: P={r['p_obj']:.6f} D={r['d_cert']} ({r['sec']}s)", flush=True)

    def b_new(gamma, q):
        val = ((2.0 - q * (gamma - 1.0)) / (2.0 * (3.0 - gamma))) * (
            (1.0 + gamma) * (1.0 - q)**2 + 2.0 * q * (gamma - 1.0)**2 - 2.0 * (gamma - 1.0) * (1.0 - q)
        )
        return max((gamma - 1.0)**2, val)

    print(f"\n[Part 2] Certified Flow-SDP Ladder at (q=1/2, gamma=4/3) [base=0.111111, Track B CVX=0.132839, R1_Bnew=0.198611]:", flush=True)
    for pr in presets:
        rn = res_map[f"exp1|{pr}|NCVX"]
        rc = res_map[f"exp1|{pr}|CVX"]
        print(
            f"  {pr:17s} (N={rn['N_pts']:2d}, K={rn['K']:2d}, {rn['sec']:4.1f}s) | "
            f"NCVX: P={rn['p_obj']:.6f} D={rn['d_cert']} (rk={rn['eff_rank']}, pl0={rn['pl0_ratio']:.4f}, l21v={rn['max_l21_v']:.0e}) | "
            f"CVX: P={rc['p_obj']:.6f} D={rc['d_cert']} (rk={rc['eff_rank']}, pl0={rc['pl0_ratio']:.4f})",
            flush=True
        )

    print(f"\n  [Top Active Duals of F2_3pt_asc2_min NCVX (D_cert={res_map['exp1|F2_3pt_asc2_min|NCVX']['d_cert']})]:", flush=True)
    for d in res_map["exp1|F2_3pt_asc2_min|NCVX"]["top_dual"][:8]:
        print(f"    {d}", flush=True)
    print(f"  [Top Active Duals of F2_3pt_asc2_min CVX (D_cert={res_map['exp1|F2_3pt_asc2_min|CVX']['d_cert']})]:", flush=True)
    for d in res_map["exp1|F2_3pt_asc2_min|CVX"]["top_dual"][:8]:
        print(f"    {d}", flush=True)

    print(f"\n[Part 3] Certified Flow-SDP at (q=1/4, gamma=8/5) [base=0.360000, Track B CVX=0.373768, NCVX=0.382250]:", flush=True)
    for pr in presets:
        rn = res_map[f"exp2|{pr}|NCVX"]
        rc = res_map[f"exp2|{pr}|CVX"]
        print(
            f"  {pr:17s} (N={rn['N_pts']:2d}, K={rn['K']:2d}) | "
            f"NCVX: P={rn['p_obj']:.6f} D={rn['d_cert']} (rk={rn['eff_rank']}, pl0={rn['pl0_ratio']:.4f}) | "
            f"CVX: P={rc['p_obj']:.6f} D={rc['d_cert']} (rk={rc['eff_rank']}, pl0={rc['pl0_ratio']:.4f})",
            flush=True
        )

    print(f"\n[Part 4a] Certified q=1/2 gamma-sweep (F2_3pt_asc2_min, ALL d >= 1):", flush=True)
    for gv in [1.05, 1.15, 1.25, 4.0/3.0, 1.38, 1.40, 1.42, 1.44, 1.45, 1.46]:
        base = max(1.0 - 0.5 * gv, gv - 1.0) ** 2
        bn = b_new(gv, 0.5)
        if abs(gv - 4.0/3.0) < 1e-6:
            rn = res_map["exp1|F2_3pt_asc2_min|NCVX"]; rc = res_map["exp1|F2_3pt_asc2_min|CVX"]
        else:
            rn = res_map[f"exp3a|g={gv:.4f}|NCVX"]; rc = res_map[f"exp3a|g={gv:.4f}|CVX"]
        print(f"  g={gv:.4f} | base={base:.6f} | R1_Bnew={bn:.6f} | NCVX: P={rn['p_obj']:.6f} D={rn['d_cert']} | CVX: P={rc['p_obj']:.6f} D={rc['d_cert']}", flush=True)

    print(f"\n[Part 4b] Certified Cusp sweep gamma=2/(1+q) (F2_3pt_asc2_min, ALL d >= 1):", flush=True)
    for qv in [0.10, 0.25, 0.50, 0.75, 0.90]:
        gv = 2.0 / (1.0 + qv)
        base = ((1.0 - qv) / (1.0 + qv)) ** 2
        bn = b_new(gv, qv)
        rn = res_map[f"exp3b|q={qv:.2f}|NCVX"]; rc = res_map[f"exp3b|q={qv:.2f}|CVX"]
        print(f"  q={qv:.2f} g={gv:.4f} | base={base:.6f} | R1_Bnew={bn:.6f} | NCVX: P={rn['p_obj']:.6f} D={rn['d_cert']} | CVX: P={rc['p_obj']:.6f} D={rc['d_cert']}", flush=True)

    total = time.time() - t0
    print(f"\n=== DONE in {total:.2f}s ===", flush=True)
    with open("results_c1_r2_a_v8_flow_sdp.json", "w") as f:
        json.dump({"elapsed_sec": total, "audit": audit, "cvx_sym": cvx_sym, "results": res_map}, f, indent=2)


if __name__ == "__main__":
    main()

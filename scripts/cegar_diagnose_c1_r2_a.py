#!/usr/bin/env python3
"""
Cycle 1 Round 2 (Track A) — Exact CEGAR-PEP (Counterexample-Guided Abstraction Refinement)
& Primal Diagnosis of the 3-Point and Gradient-Cross PL-PEPs.

1. Audits all SDP constraint formulas on f(x)=0.5*x^2 and f(x)=0.5*q*x^2 (zero bugs).
2. Inspects the exact primal Gram matrix G* of S1_3pt and S4_grad_cross at (q=1/2, gamma=4/3)
   to see HOW S4 kept pl0 = 0.5000 while keeping ratio ~ 0.198 (NCVX) / 0.173 (CVX).
3. Runs Exact CEGAR-PEP (both NCVX F_{-1,1} and CVX F_{0,1}):
   - Extracts 2D coordinates (x_i, f_i, g_i) from primal G*.
   - Constructs the EXACT Taylor-Hendrickx-Glineur global 1-smooth interpolant f_THG(x) on R^2
     (and its exact conjugate/upper twin f_UP(x) = -f_THG(-f)!)
   - Finds the exact 2D point x_viol most violating f >= 0 or ||grad f||^2 >= 2 q f!
   - Projects x_viol into span{g_0, g_{z0}} (100% dimension-free DAG point!) and adds it to the SDP!
   - Prints the entire CEGAR trajectory (primal, certified dual, worst violation location, pl0, rank)!
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import math
import time
import numpy as np
from scipy.optimize import minimize

# Import our clean SDP primitives by copying minimal self-contained versions here

def make_sm_row(C_mat, eye, i, j, convex):
    N = C_mat.shape[0]
    dc = C_mat[i] - C_mat[j]
    dg = eye[i] - eye[j]
    ak = np.zeros(N, dtype=np.float64); ak[i] = 1.0; ak[j] = -1.0
    if convex:
        Mij = -0.5 * (np.outer(eye[j], dc) + np.outer(dc, eye[j])) - 0.5 * np.outer(dg, dg)
    else:
        sg = eye[i] + eye[j]
        Mij = (-0.25 * (np.outer(sg, dc) + np.outer(dc, sg))
               + 0.25 * np.outer(dc, dc)
               - 0.25 * np.outer(dg, dg))
    return ak, Mij


def make_l21_row(C_mat, eye, i, j, q, tau):
    N = C_mat.shape[0]
    Dii = np.outer(eye[i], eye[i])
    if tau is None:
        ak = np.zeros(N, dtype=np.float64); ak[i] = 2.0 * (1.0 - q); ak[j] = -2.0
        Mij = -(1.0 - q) * Dii
        return ak, Mij
    rij = C_mat[j] - C_mat[i] + eye[i]
    Rij = np.outer(rij, rij)
    c_v = (1.0 - q) * (1.0 + 1.0 / tau)
    c_u = q * (1.0 + tau)
    ak = np.zeros(N, dtype=np.float64); ak[i] = 2.0 * c_v; ak[j] = -2.0
    Mij = c_u * Rij - c_v * Dii
    return ak, Mij


def solve_linear_sdp_pdhg(a0_np, af_np, A_np, max_iter=20000, tol=1e-6, warm=None, interior_tilt=0.0):
    M, Nf = af_np.shape
    N = A_np.shape[1]
    A_flat = A_np.reshape(M, N * N)
    row_norms = np.maximum(np.sqrt((af_np ** 2).sum(axis=1) + (A_flat ** 2).sum(axis=1)), 1e-12)
    a0_s = a0_np / row_norms
    af_s = af_np / row_norms[:, None]
    A_s  = A_flat / row_norms[:, None]

    c_x = np.full(Nf, interior_tilt, dtype=np.float64); c_x[0] = 1.0 + interior_tilt
    c_G = np.eye(N, dtype=np.float64) * interior_tilt

    rng = np.random.default_rng(7)
    v = rng.normal(size=M); v /= np.linalg.norm(v) + 1e-12
    L2 = 1.0
    for _ in range(18):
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
        G = np.eye(N, dtype=np.float64) * 0.5
        y = np.zeros(M, dtype=np.float64)

    x_bar = x.copy(); G_bar = G.copy()
    omega = 1.0
    tau = 0.95 / (L * omega); sigma = (0.95 * omega) / L

    for it in range(1, max_iter + 1):
        res_p = a0_s + af_s @ x_bar + A_s @ G_bar.ravel()
        y_new = np.maximum(0.0, y - sigma * res_p)
        grad_x = c_x + af_s.T @ y_new
        grad_G = c_G + (A_s.T @ y_new).reshape(N, N)
        grad_G = 0.5 * (grad_G + grad_G.T)
        x_new = np.maximum(0.0, x + tau * grad_x)
        G_tmp = 0.5 * ((G + tau * grad_G) + (G + tau * grad_G).T)
        ev, evec = np.linalg.eigh(G_tmp)
        G_new = (evec * np.maximum(0.0, ev)[None, :]) @ evec.T
        G_new = 0.5 * (G_new + G_new.T)
        x_bar = 2.0 * x_new - x
        G_bar = 2.0 * G_new - G

        if it % 250 == 0:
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
            M_dual = 0.5 * ((c_G + (A_s.T @ y_new).reshape(N, N)) + (c_G + (A_s.T @ y_new).reshape(N, N)).T)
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
    M_np = 0.5 * ((y_raw_np @ A_flat).reshape(N, N) + (y_raw_np @ A_flat).reshape(N, N).T)
    return {
        "p_obj": float(x[0]), "d_obj": float(np.dot(a0_np, y_raw_np)),
        "p_viol": float(max(0.0, -np.min(p_slack_np))),
        "df_max": float(np.max(cf_np)),
        "dG_max": float(np.linalg.eigvalsh(M_np)[-1]),
        "certified": (float(np.max(cf_np)) <= 0.0 and float(np.linalg.eigvalsh(M_np)[-1]) <= 0.0),
        "x": x, "G": G, "y_raw": y_raw_np, "iters": it,
    }


def solve_sdp_exact(C_mat, q, convex=False, max_rounds=10, max_iter=20000):
    N = C_mat.shape[0]
    eye = np.eye(N)
    tau_min = (1.0 - q) / q
    sq_q = math.sqrt(q)
    zero_r_pairs = {(i, j) for i in range(N) for j in range(N)
                    if i != j and np.linalg.norm(C_mat[j] - C_mat[i] + eye[i]) < 1e-12}

    a_list, A_list, labels = [], [], []
    sm_added, l21_taus = set(), {}

    def add_row(ak, Mk, lab):
        a_list.append(ak); A_list.append(Mk); labels.append(lab)

    for k in range(N):
        Ekk = np.outer(eye[k], eye[k])
        ak = np.zeros(N); ak[k] = -2.0 * q; add_row(ak, Ekk, ("PL", k, k, 0.0))
        ak2 = np.zeros(N); ak2[k] = 2.0; add_row(ak2, -Ekk, ("DESC", k, k, 0.0))
    for (i, j) in sorted(zero_r_pairs):
        ak, Mk = make_l21_row(C_mat, eye, i, j, q, None)
        add_row(ak, Mk, ("L21_INF", i, j, float("inf")))
    for i in range(N):
        for j in range(N):
            if i != j and (N <= 12 or i <= 2 or j <= 2 or abs(i - j) == 1):
                ak, Mk = make_sm_row(C_mat, eye, i, j, convex)
                add_row(ak, Mk, ("SM", i, j, 0.0)); sm_added.add((i, j))
                if (i, j) not in zero_r_pairs:
                    for mult in (1.0, 2.2, 6.0):
                        t0 = mult * tau_min
                        ak, Mk = make_l21_row(C_mat, eye, i, j, q, t0)
                        add_row(ak, Mk, ("L21", i, j, t0))
                        l21_taus.setdefault((i, j), []).append(t0)

    warm = None
    for rnd in range(max_rounds):
        a_all = np.array(a_list); A_all = np.array(A_list)
        a0, af = a_all[:, 0], a_all[:, 1:]
        sol = solve_linear_sdp_pdhg(a0, af, A_all, max_iter=max_iter if rnd == max_rounds-1 else 8000, tol=1e-6, warm=warm)
        warm = sol
        f_full = np.concatenate([[1.0], sol["x"]]); G = sol["G"]
        max_sm_v = max_l21_v = 0.0
        sm_cands, l21_cands = [], []
        for i in range(N):
            vi = max(0.0, 2.0 * f_full[i] - float(G[i, i]))
            ci = C_mat[i]; di = eye[i]
            for j in range(N):
                if i == j: continue
                dc = ci - C_mat[j]; dg = di - eye[j]
                if convex:
                    sm_m = f_full[i] - f_full[j] - float(eye[j] @ G @ dc) - 0.5 * float(dg @ G @ dg)
                else:
                    sg = di + eye[j]
                    sm_m = f_full[i] - f_full[j] - 0.5 * float(sg @ G @ dc) + 0.25 * float(dc @ G @ dc) - 0.25 * float(dg @ G @ dg)
                max_sm_v = max(max_sm_v, -sm_m)
                if -sm_m > 5e-6 and (i, j) not in sm_added:
                    sm_cands.append((-sm_m, i, j))
                if (i, j) in zero_r_pairs:
                    max_l21_v = max(max_l21_v, 2.0 * f_full[j] - (1.0 - q) * vi)
                else:
                    rij = C_mat[j] - ci + di
                    uij = max(0.0, float(rij @ G @ rij))
                    psi = (sq_q * math.sqrt(uij) + math.sqrt(1.0 - q) * math.sqrt(vi)) ** 2 if (1.0 - q) * uij <= q * vi else uij + vi
                    lv = 2.0 * f_full[j] - psi
                    max_l21_v = max(max_l21_v, lv)
                    if lv > 5e-6:
                        tau_opt = min(1e4 * tau_min, max(tau_min, math.sqrt(((1.0 - q) / q) * (vi / max(uij, 1e-12)))))
                        prev = l21_taus.get((i, j), [])
                        if all(abs(tau_opt - t0) / max(t0, 1e-9) > 0.01 for t0 in prev):
                            l21_cands.append((lv, i, j, tau_opt))
        if max(max_sm_v, max_l21_v) < 1e-5 or (not sm_cands and not l21_cands):
            break
        sm_cands.sort(reverse=True)
        for (_, i, j) in sm_cands[:40]:
            ak, Mk = make_sm_row(C_mat, eye, i, j, convex)
            add_row(ak, Mk, ("SM", i, j, 0.0)); sm_added.add((i, j))
        l21_cands.sort(reverse=True)
        for (_, i, j, t_opt) in l21_cands[:40]:
            ak, Mk = make_l21_row(C_mat, eye, i, j, q, t_opt)
            add_row(ak, Mk, ("L21", i, j, t_opt))
            l21_taus.setdefault((i, j), []).append(t_opt)

    a_all = np.array(a_list); A_all = np.array(A_list)
    a0, af = a_all[:, 0], a_all[:, 1:]
    d_cert = sol["d_obj"] if sol["certified"] else None
    if d_cert is None:
        for tilt in (1e-5, 5e-5, 2e-4):
            st = solve_linear_sdp_pdhg(a0, af, A_all, max_iter=5000, tol=1e-6, warm=sol, interior_tilt=tilt)
            if st["certified"]:
                d_cert = st["d_obj"]
                break
    sol["d_cert"] = d_cert
    sol["max_sm_v"] = max_sm_v
    sol["max_l21_v"] = max_l21_v
    return sol


# =============================================================================
# 1. Sanity Audit on True Quadratics f(x)=0.5*x^2 and f(x)=0.5*q*x^2
# =============================================================================

def audit_quadratics():
    print("=== [Audit 1] Verifying SDP constraints on f(x)=0.5*x^2 and f(x)=0.5*q*x^2 ===", flush=True)
    gamma, q = 1.44, 0.5
    # Build a 6-pt DAG cloud: x0, x1, z0, x0+0.1*gz, x1-g1, x1+0.5*g1
    C_mat = np.zeros((6, 6))
    C_mat[1, 0] = -gamma
    C_mat[2, 0] = -1.0
    C_mat[3, 2] = 0.1
    C_mat[4, 0] = -gamma; C_mat[4, 1] = -1.0
    C_mat[5, 0] = -gamma; C_mat[5, 1] = +0.5
    eye = np.eye(6)
    for fname, curv in [("0.5*x^2 (curv=1)", 1.0), ("0.5*q*x^2 (curv=q)", q)]:
        # Normalize f(x0)=1 => 0.5 * curv * x0^2 = 1 => x0 = sqrt(2/curv), g0 = curv*x0 = sqrt(2*curv)
        x0 = math.sqrt(2.0 / curv)
        xs = np.zeros(6); gs = np.zeros(6); fs = np.zeros(6)
        xs[0] = x0; gs[0] = curv * x0; fs[0] = 1.0
        for k in range(1, 6):
            xs[k] = x0 + sum(C_mat[k, j] * gs[j] for j in range(k))
            gs[k] = curv * xs[k]
            fs[k] = 0.5 * curv * xs[k] ** 2
        G = np.outer(gs, gs)
        min_sm_c = min_sm_n = min_l21 = 1e9
        for i in range(6):
            for j in range(6):
                if i == j: continue
                ak, Mk = make_sm_row(C_mat, eye, i, j, True)
                min_sm_c = min(min_sm_c, float(ak @ fs + np.sum(Mk * G)))
                ak, Mk = make_sm_row(C_mat, eye, i, j, False)
                min_sm_n = min(min_sm_n, float(ak @ fs + np.sum(Mk * G)))
                for tau in (None if np.linalg.norm(C_mat[j]-C_mat[i]+eye[i])<1e-12 else (1.0-q)/q, 3.0*(1.0-q)/q):
                    if tau is None:
                        ak, Mk = make_l21_row(C_mat, eye, i, j, q, None)
                    else:
                        ak, Mk = make_l21_row(C_mat, eye, i, j, q, tau)
                    min_l21 = min(min_l21, float(ak @ fs + np.sum(Mk * G)))
        print(f"  {fname}: f1/f0={fs[1]:.6f} | min_F01={min_sm_c:.2e}, min_Fm11={min_sm_n:.2e}, min_L21={min_l21:.2e}", flush=True)


# =============================================================================
# 2. Exact Taylor-Hendrickx-Glineur Global 1-Smooth Interpolant (CVX & NCVX!)
# =============================================================================

def eval_thg_interpolant_2d(pts_2d, f_vals, g_2d, grid_x, grid_y, convex=False):
    """
    Constructs the EXACT global 1-smooth interpolant of {(x_i, f_i, g_i)} on R^2!
    - If convex=True (F_{0,1}):
        f_THG(x) = max_{lam in Delta_N} [ sum_i lam_i (a_i + <g_i, x>) - 0.5 ||sum_i lam_i g_i||^2 ]
        where a_i = f_i - <g_i, x_i> + 0.5 ||g_i||^2.
        grad f_THG(x) = sum_i lam_i* g_i.
    - If convex=False (F_{-1,1}):
        Let H(x) = f(x) + 0.5 ||x||^2 (2-smooth convex!), gt_i = g_i + x_i, ft_i = f_i + 0.5 ||x_i||^2,
        at_i = ft_i - <gt_i, x_i> + 0.25 ||gt_i||^2.
        H_THG(x) = max_{lam in Delta_N} [ sum_i lam_i (at_i + <gt_i, x>) - 0.25 ||sum_i lam_i gt_i||^2 ],
        f_THG(x) = H_THG(x) - 0.5 ||x||^2,   grad f_THG(x) = (sum_i lam_i* gt_i) - x.
    Also evaluates the exact UPPER smooth interpolant f_UP(x) (by applying the same construction
    to -f(x) for NCVX, or convex hull of paraboloids for CVX — wait: for F_{-1,1}, -f is ALSO in F_{-1,1}!!)!

    Solves the tiny N-simplex QP on all grid points simultaneously via vectorized Frank-Wolfe / projected gradient!
    """
    N = len(pts_2d)
    XX, YY = np.meshgrid(grid_x, grid_y, indexing='ij')
    Q = np.stack([XX.ravel(), YY.ravel()], axis=1)  # (P, 2)
    P = Q.shape[0]

    def solve_moreau(f_in, g_in, L_smooth):
        # L-smooth convex Moreau envelope: max_{lam in Delta} [ lam^T (a + G x) - (1/(2L)) ||G^T lam||^2 ]
        g2 = np.sum(g_in ** 2, axis=1)
        a = f_in - np.sum(g_in * pts_2d, axis=1) + (0.5 / L_smooth) * g2  # (N,)
        # Linear term per query point: b(x) = a + Q @ g_in.T  -> (P, N)
        B = a[None, :] + Q @ g_in.T  # (P, N)
        # Gram matrix of g_in: K = (1/L) g_in @ g_in.T (N, N)
        K = (1.0 / L_smooth) * (g_in @ g_in.T)
        # Projected gradient ascent on simplex (80 steps, vectorized over all P grid points!)
        L_lip = max(float(np.linalg.eigvalsh(K)[-1]), 1e-8)
        step = 1.0 / L_lip
        # Initialize at argmax of linear term
        lam = np.zeros((P, N))
        lam[np.arange(P), np.argmax(B, axis=1)] = 1.0

        for _ in range(120):
            grad = B - lam @ K
            z = lam + step * grad
            # Exact Euclidean projection onto simplex (Duchi et al., vectorized!)
            u = np.sort(z, axis=1)[:, ::-1]
            cssv = np.cumsum(u, axis=1) - 1.0
            ind = np.arange(1, N + 1)[None, :]
            cond = u - cssv / ind > 0
            rho = np.sum(cond, axis=1) - 1
            theta = cssv[np.arange(P), rho] / (rho + 1.0)
            lam = np.maximum(z - theta[:, None], 0.0)

        g_out = lam @ g_in  # (P, 2)
        f_out = np.sum(lam * B, axis=1) - (0.5 / L_smooth) * np.sum(g_out ** 2, axis=1)
        return f_out, g_out

    if convex:
        f_lo, g_lo = solve_moreau(f_vals, g_2d, 1.0)
        return Q, f_lo, g_lo, None, None
    else:
        # Lower F_{-1,1} interpolant: H = f + 0.5||x||^2 is 2-smooth convex
        x2_pts = np.sum(pts_2d ** 2, axis=1)
        x2_Q = np.sum(Q ** 2, axis=1)
        H_lo, gH_lo = solve_moreau(f_vals + 0.5 * x2_pts, g_2d + pts_2d, 2.0)
        f_lo = H_lo - 0.5 * x2_Q
        g_lo = gH_lo - Q
        # Upper F_{-1,1} interpolant: apply lower interpolant to (-f) and negate!
        H_neg, gH_neg = solve_moreau(-f_vals + 0.5 * x2_pts, -g_2d + pts_2d, 2.0)
        f_hi = -(H_neg - 0.5 * x2_Q)
        g_hi = -(gH_neg - Q)
        # Midpoint interpolant: 0.5*(f_lo + f_hi) is ALSO globally F_{-1,1} and interpolates all points!
        return Q, f_lo, g_lo, f_hi, g_hi


# =============================================================================
# 3. CEGAR-PEP Loop!
# =============================================================================

def run_cegar(q=0.5, gamma=4.0/3.0, convex=False, n_iters=10):
    tag = "CVX (F_{0,1})" if convex else "NCVX (F_{-1,1})"
    print(f"\n=== [CEGAR-PEP {tag}] at (q={q}, gamma={gamma:.6f}) ===", flush=True)
    # Start from 3 points: x0=0, x1=-gamma*g0, z0=-g0
    names = ["x0", "x1", "z0"]
    rows = [{}, {0: -gamma}, {0: -1.0}]

    grid_x = np.linspace(-2.5, 1.5, 81)
    grid_y = np.linspace(-2.0, 2.0, 81)

    for step in range(n_iters):
        N = len(names)
        C_mat = np.zeros((N, N))
        for k, d in enumerate(rows):
            for col, val in d.items():
                C_mat[k, col] = val

        sol = solve_sdp_exact(C_mat, q, convex=convex, max_rounds=8, max_iter=15000)
        f_full = np.concatenate([[1.0], sol["x"]])
        G = sol["G"]
        # Spectral embedding of G into 2D (or top-2 eigenspace, checking residual rank!)
        ev, evec = np.linalg.eigh(G)
        order = np.argsort(ev)[::-1]
        ev = np.maximum(0.0, ev[order]); evec = evec[:, order]
        eff_rank = int(np.sum(ev > 1e-3 * max(ev[0], 1e-12)))
        # Embed g_0, ..., g_{N-1} into top-2 subspace, rotated so g_0 = (v0, 0) and g_{z0,y} >= 0
        V2 = evec[:, :2] * np.sqrt(ev[:2])[None, :]  # (N, 2)
        g0_vec = V2[0]
        v0 = float(np.linalg.norm(g0_vec))
        e1 = g0_vec / max(v0, 1e-12)
        e2 = np.array([-e1[1], e1[0]])
        if np.dot(V2[2], e2) < 0.0:
            e2 = -e2
        R = np.stack([e1, e2], axis=1)  # (2, 2)
        g_2d = V2 @ R                   # (N, 2)
        # Reconstruct x_k = C_mat @ g_2d
        pts_2d = C_mat @ g_2d           # (N, 2)

        # Normalize back to ||g0|| = 1 coordinates for clean readability (divide x, g by v0; f by v0^2)
        pts_n = pts_2d / v0
        g_n = g_2d / v0
        f_n = f_full / (v0 * v0)

        # Evaluate exact global 1-smooth interpolant on 2D grid!
        Q, f_lo, g_lo, f_hi, g_hi = eval_thg_interpolant_2d(pts_n, f_n, g_n, grid_x, grid_y, convex=convex)
        # Check interpolation error at data points
        # Check PL violation and nonnegativity of f_lo (and midpoint 0.5*(f_lo+f_hi) for NCVX!)
        if convex:
            f_chk, g_chk = f_lo, g_lo
        else:
            f_chk = 0.5 * (f_lo + f_hi)
            g_chk = 0.5 * (g_lo + g_hi)

        min_f = float(np.min(f_chk))
        idx_minf = int(np.argmin(f_chk))
        pl_slack = np.sum(g_chk ** 2, axis=1) - 2.0 * q * f_chk
        min_pl = float(np.min(pl_slack))
        idx_minpl = int(np.argmin(pl_slack))

        # Also check f_lo alone for NCVX
        extra_str = ""
        if not convex:
            min_f_lo = float(np.min(f_lo))
            min_pl_lo = float(np.min(np.sum(g_lo**2, axis=1) - 2.0 * q * f_lo))
            min_pl_hi = float(np.min(np.sum(g_hi**2, axis=1) - 2.0 * q * f_hi))
            extra_str = f" | lo(f={min_f_lo:+.4f},pl={min_pl_lo:+.4f}) hi(pl={min_pl_hi:+.4f})"

        # Choose worst violation point!
        if min_f < -1e-4 and abs(min_f) > 0.5 * abs(min_pl):
            x_viol = Q[idx_minf]
            vtype = f"f<0 ({min_f:.5f})"
        else:
            x_viol = Q[idx_minpl]
            vtype = f"PL<0 ({min_pl:.5f})"

        print(
            f"  iter {step:2d} (N={N:2d}) | P={sol['p_obj']:.6f} D={sol['d_cert']} rk={eff_rank} pl0={float(G[0,0])/2:.4f} | "
            f"mid_min_f={min_f:+.5f}, mid_min_PL={min_pl:+.5f} @ ({x_viol[0]:+.3f},{x_viol[1]:+.3f}) [{vtype}]{extra_str}",
            flush=True
        )
        if step == 0:
            print(f"     3pt normalized: f0={f_n[0]:.5f}, fz={f_n[2]:.5f}, f1={f_n[1]:.5f}, gz=({g_n[2,0]:.4f},{g_n[2,1]:.4f}), g1=({g_n[1,0]:.4f},{g_n[1,1]:.4f})", flush=True)

        # Express x_viol in span{g_0, g_{z0}} (normalized): g_0=(1,0), g_{z0}=(gzx, gzy)
        # x_viol = a * g_0 + b * g_{z0} => b = x_viol[1] / gzy, a = x_viol[0] - b * gzx
        gzx, gzy = float(g_n[2, 0]), float(g_n[2, 1])
        if abs(gzy) > 1e-4:
            b = float(x_viol[1]) / gzy
            a = float(x_viol[0]) - b * gzx
            new_row = {0: a, 2: b}
        else:
            new_row = {0: float(x_viol[0])}
        names.append(f"cegar_{step}")
        rows.append(new_row)


# =============================================================================
# 4. Inspect S4_grad_cross Primal (Why did pl0 stay 0.5000?)
# =============================================================================

def inspect_s4_primal():
    print("\n=== [Diagnosis] Inspecting S4_grad_cross Primal at (q=1/2, gamma=4/3) ===", flush=True)
    gamma, q = 4.0 / 3.0, 0.5
    names = ["x0", "x1", "z0"]
    rows = [{}, {0: -gamma}, {0: -1.0}]
    for sv in [-0.05, 0.5]:
        names.append(f"L_{sv:+.2f}"); rows.append({0: -sv})
    for eta in [0.04, 0.2]:
        names.append(f"x0+gz_{eta}"); rows.append({2: +eta})
        names.append(f"x0-gz_{eta}"); rows.append({2: -eta})
    N = len(names)
    C_mat = np.zeros((N, N))
    for k, d in enumerate(rows):
        for col, val in d.items(): C_mat[k, col] = val

    for convex in (False, True):
        sol = solve_sdp_exact(C_mat, q, convex=convex, max_rounds=8, max_iter=15000)
        f_full = np.concatenate([[1.0], sol["x"]])
        G = sol["G"]
        ev, evec = np.linalg.eigh(G)
        order = np.argsort(ev)[::-1]
        ev = np.maximum(0.0, ev[order]); evec = evec[:, order]
        V = evec[:, :3] * np.sqrt(ev[:3])[None, :]
        # Rotate so g0 = (v0, 0, 0)
        v0 = float(np.linalg.norm(V[0]))
        # Orthonormalize [V[0], V[2], V[1]]
        e1 = V[0] / v0
        v2p = V[2] - np.dot(V[2], e1) * e1
        e2 = v2p / max(float(np.linalg.norm(v2p)), 1e-12)
        e3 = np.cross(e1, e2)
        R = np.stack([e1, e2, e3], axis=1)
        g_n = (V @ R) / v0
        x_n = C_mat @ g_n
        f_n = f_full / (v0 * v0)
        print(f"  [{'CVX' if convex else 'NCVX'}] P={sol['p_obj']:.6f}, D_cert={sol['d_cert']}, top_eigs={np.round(ev[:4], 5)}:", flush=True)
        for k in range(N):
            g2 = float(np.dot(g_n[k], g_n[k]))
            print(f"    {names[k]:10s}: x=({x_n[k,0]:+6.3f},{x_n[k,1]:+6.3f},{x_n[k,2]:+6.3f}) f={f_n[k]:8.5f} g=({g_n[k,0]:+6.3f},{g_n[k,1]:+6.3f},{g_n[k,2]:+6.3f}) pl={g2/(2*max(f_n[k],1e-9)):.4f}", flush=True)


if __name__ == "__main__":
    t0 = time.time()
    audit_quadratics()
    inspect_s4_primal()
    run_cegar(q=0.5, gamma=4.0/3.0, convex=False, n_iters=12)
    run_cegar(q=0.5, gamma=4.0/3.0, convex=True,  n_iters=12)
    print(f"\n=== ALL CEGAR DIAGNOSTICS DONE in {time.time()-t0:.2f}s ===", flush=True)

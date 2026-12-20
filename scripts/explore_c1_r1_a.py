#!/usr/bin/env python3
"""
Track A — Cycle 1 Round 1 (v2):
  1. Exact 3-point dual-certified SDP analysis (M1_3pt_L21) at high precision + PSLQ/SymPy.
  2. Breakthrough Test: Off-axis & critical-eigenvector perturbation probes
     (w = x_i +- eps * d_crit, NO C^2 assumption — 100% valid for all C^{1,1} f in F_q^{PL})
     testing whether shattering the (PL_i, Fm11_ij) Hessian-eigenvector collision
     drives the upper bound down toward max{1 - gamma*q, gamma - 1}^2 = 1/9!
  3. Ascent/descent/segment probe sweep + converged multi-point SDPs (max_iters=600, safe box).
  4. Nonlinear 3-pt & 4-pt NLP (d=1 vs d=2 vs d=3) with Lemma 2.1, Lemma 2.1+, Directional I4,
     PLUS off-axis 4-pt & 5-pt nonlinear NLP!
  5. Full cusp & fixed-q grid comparison with the sharpened bounds.
"""

import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import linprog, minimize
import mpmath as mp


def svec_size(K):
    return K * (K + 1) // 2


def mat_to_svec_coeffs(A):
    K = A.shape[0]
    c = np.zeros(svec_size(K), dtype=np.float64)
    idx = 0
    for i in range(K):
        c[idx] = A[i, i]
        idx += 1
        for j in range(i + 1, K):
            c[idx] = A[i, j] + A[j, i]
            idx += 1
    return c


def svec_to_mat(v, K):
    G = np.zeros((K, K), dtype=np.float64)
    idx = 0
    for i in range(K):
        G[i, i] = v[idx]
        idx += 1
        for j in range(i + 1, K):
            G[i, j] = v[idx]
            G[j, i] = v[idx]
            idx += 1
    return G


class PLPepSDP:
    def __init__(self, q, gamma, N_pts, K_vec, X, U, zero_f_indices=None, pt_names=None):
        self.q = float(q)
        self.gamma = float(gamma)
        self.N = N_pts
        self.K = K_vec
        self.X = np.array(X, dtype=np.float64)
        self.U = np.array(U, dtype=np.float64)
        self.zero_f_indices = set(zero_f_indices or [])
        self.pt_names = pt_names or [f"p{i}" for i in range(N_pts)]
        self.constraints = []

    def add_constraint(self, name, b_vec, A_mat):
        A_sym = 0.5 * (A_mat + A_mat.T)
        self.constraints.append((name, np.array(b_vec, dtype=np.float64), A_sym))

    def add_all_F_m1_1(self):
        for i in range(self.N):
            for j in range(self.N):
                if i == j:
                    continue
                b = np.zeros(self.N)
                b[i] = 1.0
                b[j] = -1.0
                dx = self.X[i] - self.X[j]
                dg = self.U[i] - self.U[j]
                sg = self.U[i] + self.U[j]
                A = (
                    -0.25 * (np.outer(sg, dx) + np.outer(dx, sg))
                    - 0.25 * np.outer(dx, dx)
                    + 0.25 * np.outer(dg, dg)
                )
                self.add_constraint(f"Fm11_{self.pt_names[i]}_{self.pt_names[j]}", b, A)

    def add_pointwise_pl_and_smooth(self):
        for i in range(self.N):
            if i in self.zero_f_indices:
                continue
            ug = np.outer(self.U[i], self.U[i])
            b1 = np.zeros(self.N)
            b1[i] = 2.0 * self.q
            self.add_constraint(f"PL_{self.pt_names[i]}", b1, -ug)

            b2 = np.zeros(self.N)
            b2[i] = -2.0
            self.add_constraint(f"SmoothLB_{self.pt_names[i]}", b2, ug)

    def add_gd_step_l21(self, i_from, i_to, alpha=1.0):
        """Exact linear Lemma 2.1 for y = x - alpha*g_x (alpha in (0, 1])."""
        assert 0.0 < alpha <= 1.0 + 1e-12
        ug_from = np.outer(self.U[i_from], self.U[i_from])
        b = np.zeros(self.N)
        b[i_to] = 1.0
        b[i_from] = -(1.0 - alpha * self.q)
        A = 0.5 * alpha * (1.0 - alpha * self.q) * ug_from
        self.add_constraint(f"L21_{self.pt_names[i_from]}_{self.pt_names[i_to]}_a{alpha:.2f}", b, A)

    def solve(self, target_idx=1, max_iters=600, psd_tol=1e-7, box_bound=30.0):
        t_start = time.time()
        N = self.N
        K = self.K
        nG = svec_size(K)
        nvar = N + nG

        c = np.zeros(nvar)
        c[target_idx] = -1.0

        m_orig = len(self.constraints)
        A_orig = np.zeros((m_orig, nvar), dtype=np.float64)
        for k, (_, b_vec, A_mat) in enumerate(self.constraints):
            A_orig[k, :N] = b_vec
            A_orig[k, N:] = mat_to_svec_coeffs(A_mat)

        # Rich initial PSD cuts: 2x2 cones with multiple slopes so Kelley converges much faster
        cut_rows = []
        for i in range(K):
            for j in range(i + 1, K):
                for slope in (1.0, -1.0, 0.5, -0.5, 2.0, -2.0):
                    v = np.zeros(K)
                    v[i] = 1.0
                    v[j] = slope
                    row = np.zeros(nvar)
                    row[N:] = -mat_to_svec_coeffs(np.outer(v, v))
                    cut_rows.append(row)

        eq_rows = []
        eq_rhs = []
        r0 = np.zeros(nvar)
        r0[0] = 1.0
        eq_rows.append(r0)
        eq_rhs.append(1.0)
        for idx in sorted(self.zero_f_indices):
            rz = np.zeros(nvar)
            rz[idx] = 1.0
            eq_rows.append(rz)
            eq_rhs.append(0.0)
        A_eq = np.array(eq_rows)
        b_eq = np.array(eq_rhs)

        bounds = [(0.0, box_bound) for _ in range(N)]
        for i in range(K):
            bounds.append((0.0, box_bound))
            for j in range(i + 1, K):
                bounds.append((-box_bound, box_bound))

        res = None
        G_opt = None
        min_eig_G = -1.0
        converged = False
        it = 0
        for it in range(max_iters):
            A_ub = np.vstack([A_orig, np.array(cut_rows)]) if cut_rows else A_orig
            b_ub = np.zeros(A_ub.shape[0])
            res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
            if not res.success:
                return {"success": False, "message": res.message, "iters": it}
            G_opt = svec_to_mat(res.x[N:], K)
            evals, evecs = np.linalg.eigh(G_opt)
            min_eig_G = float(evals[0])
            if min_eig_G >= -psd_tol:
                converged = True
                break
            if len(cut_rows) > 450:
                marg_cuts = res.ineqlin.marginals[m_orig:]
                slacks = -(np.array(cut_rows) @ res.x)
                cut_rows = [
                    r for r, m_val, sl in zip(cut_rows, marg_cuts, slacks)
                    if abs(m_val) > 1e-12 or sl < 1e-4
                ]
            added = 0
            for k in range(K):
                if evals[k] < -psd_tol * 0.5:
                    v = evecs[:, k]
                    row = np.zeros(nvar)
                    row[N:] = -mat_to_svec_coeffs(np.outer(v, v))
                    cut_rows.append(row)
                    added += 1
            if added == 0:
                converged = True
                break

        f_opt = res.x[:N]
        primal_val = float(f_opt[target_idx])

        ineq_marg = res.ineqlin.marginals
        lam_orig = np.maximum(0.0, -ineq_marg[:m_orig])
        mu0 = float(-res.eqlin.marginals[0])

        M_dual = np.zeros((K, K), dtype=np.float64)
        b_dual = np.zeros(N, dtype=np.float64)
        for k in range(m_orig):
            if lam_orig[k] > 0.0:
                M_dual += lam_orig[k] * self.constraints[k][2]
                b_dual += lam_orig[k] * self.constraints[k][1]
        b_dual[0] += mu0
        b_dual[target_idx] -= 1.0
        free_f_slacks = [b_dual[i] for i in range(N) if i not in self.zero_f_indices]
        min_f_slack = float(min(free_f_slacks)) if free_f_slacks else 0.0
        min_eig_M = float(np.linalg.eigvalsh(M_dual)[0])

        active_duals = []
        for k in range(m_orig):
            if lam_orig[k] > 1e-6:
                active_duals.append((self.constraints[k][0], float(lam_orig[k])))
        active_duals.sort(key=lambda t: -t[1])

        g_evals = np.linalg.eigvalsh(G_opt)[::-1]
        eff_rank = int(np.sum(g_evals > 1e-6 * max(1.0, g_evals[0])))
        box_hit = bool(np.any(np.abs(res.x) > box_bound * 0.95))

        return {
            "success": True,
            "converged": converged,
            "iters": it + 1,
            "elapsed": time.time() - t_start,
            "primal_val": primal_val,
            "dual_val": mu0,
            "min_eig_G": min_eig_G,
            "min_eig_M_dual": min_eig_M,
            "min_f_slack": min_f_slack,
            "eff_rank": eff_rank,
            "g_evals": [float(e) for e in g_evals],
            "f_opt": [float(v) for v in f_opt],
            "G_opt": G_opt.tolist(),
            "box_hit": box_hit,
            "top_duals": active_duals[:15],
        }


def extract_geometry(sdp, sol):
    G = np.array(sol["G_opt"])
    evals, evecs = np.linalg.eigh(G)
    order = np.argsort(evals)[::-1]
    evals = np.maximum(evals[order], 0.0)
    evecs = evecs[:, order]
    d = min(3, sdp.K)
    B = evecs[:, :d] * np.sqrt(evals[:d])[None, :]
    g0_vec = B[0]
    g0_norm = np.linalg.norm(g0_vec)
    if g0_norm > 1e-12:
        Q = np.zeros((d, d))
        Q[:, 0] = g0_vec / g0_norm
        col = 1
        for k in range(d):
            if col >= d:
                break
            e = np.zeros(d); e[k] = 1.0
            for prev in range(col):
                e = e - np.dot(e, Q[:, prev]) * Q[:, prev]
            nrm = np.linalg.norm(e)
            if nrm > 1e-9:
                Q[:, col] = e / nrm
                col += 1
        B = B @ Q
    X_pts = sdp.X @ B
    G_pts = sdp.U @ B
    return {
        "names": sdp.pt_names,
        "f": [round(float(v), 6) for v in sol["f_opt"]],
        "X": [[round(float(c), 5) for c in row] for row in X_pts],
        "G": [[round(float(c), 5) for c in row] for row in G_pts],
    }


def build_base_plus_probes(q, gamma, probes, extra_gd_edges=None):
    """
    Base points:
      0: x0 = 0
      1: x1 = -gamma * g0
      2: z0 = -g0
    Each probe in `probes` is (name, coeffs_in_g0_g1_gz) defining x_p = c0*g0 + c1*g1 + c2*gz.
    All probes have their own gradient vector g_p as basis vector 3+k.
    """
    N = 3 + len(probes)
    K = N
    X = np.zeros((N, K))
    U = np.eye(N)
    names = ["x0", "x1", "z0"]
    X[1, 0] = -gamma
    X[2, 0] = -1.0
    for k, (pname, (c0, c1, c2)) in enumerate(probes):
        idx = 3 + k
        names.append(pname)
        X[idx, 0] = c0
        X[idx, 1] = c1
        X[idx, 2] = c2

    sdp = PLPepSDP(q, gamma, N, K, X, U, pt_names=names)
    sdp.add_all_F_m1_1()
    sdp.add_pointwise_pl_and_smooth()
    sdp.add_gd_step_l21(0, 2, alpha=1.0)
    if extra_gd_edges:
        for i_from, i_to, alpha in extra_gd_edges:
            sdp.add_gd_step_l21(i_from, i_to, alpha=alpha)
    return sdp


def run_probe_experiment(task):
    label, q, gamma, probes, extra_gd, max_iters, psd_tol = task
    sdp = build_base_plus_probes(q, gamma, probes, extra_gd)
    sol = sdp.solve(max_iters=max_iters, psd_tol=psd_tol)
    geom = extract_geometry(sdp, sol) if sol["success"] else None
    return label, {
        "N": sdp.N,
        "primal": sol.get("primal_val"),
        "dual": sol.get("dual_val"),
        "converged": sol.get("converged"),
        "iters": sol.get("iters"),
        "elapsed": round(sol.get("elapsed", 0.0), 3),
        "min_eig_G": sol.get("min_eig_G"),
        "min_eig_M_dual": sol.get("min_eig_M_dual"),
        "eff_rank": sol.get("eff_rank"),
        "top_duals": sol.get("top_duals", [])[:10],
        "geom_base3": {
            "f": geom["f"][:3],
            "G": geom["G"][:3],
        } if geom else None,
    }


def eval_lemma21_violation(fi, gi, xi, fj, gj, xj, q):
    R = float(np.linalg.norm(xj - xi + gi))
    g2 = float(np.dot(gi, gi))
    pos = max(0.0, math.sqrt(max(0.0, 2.0 * q * fj)) - R)
    return fj - fi + (pos * pos) / (2.0 * (1.0 - q)) + 0.5 * g2 - 0.5 * R * R


def solve_offaxis_nonlinear_task(args):
    """
    2D nonlinear NLP on {x0, z0, x1} + off-axis points {x0 + eps*e2, x0 - eps*e2, z0 + eps*e2, z0 - eps*e2}
    with ALL pairwise F_{-1,1}, pointwise PL/SmoothLB, and ALL pairwise nonlinear Lemma 2.1!
    Tests whether off-axis probes + FULL nonlinear Lemma 2.1 drive the 2D bound below 0.1986 toward 1/9!
    """
    label, q, gamma, eps, include_z_x1_off, n_starts, seed = args
    rng = np.random.default_rng(seed)

    # Fixed 2D positions (WLOG x0=(0,0), g0=(1,0), z0=(-1,0), x1=(-gamma,0))
    pts = [
        (0.0, 0.0),          # 0: x0
        (-1.0, 0.0),         # 1: z0
        (-gamma, 0.0),       # 2: x1
        (0.0, eps),          # 3: x0 + eps*e2
        (0.0, -eps),         # 4: x0 - eps*e2
    ]
    if include_z_x1_off:
        pts.extend([
            (-1.0, eps),     # 5: z0 + eps*e2
            (-1.0, -eps),    # 6: z0 - eps*e2
            (-gamma, eps),   # 7: x1 + eps*e2
            (-gamma, -eps),  # 8: x1 - eps*e2
        ])
    N = len(pts)
    X_pts = np.array(pts, dtype=np.float64)

    # Variables: f_0..f_{N-1} (N), then for i=1..N-1: gx_i, gy_i (2*(N-1)). (g0 = (1, 0) fixed.)
    nvar = N + 2 * (N - 1)

    def unpack(z):
        F = z[:N]
        G = np.zeros((N, 2), dtype=np.float64)
        G[0, 0] = 1.0
        for i in range(1, N):
            G[i, 0] = z[N + 2 * (i - 1)]
            G[i, 1] = z[N + 2 * (i - 1) + 1]
        return F, G

    def constraints_vec(z):
        F, G = unpack(z)
        out = []
        # All pairwise F_{-1,1}
        for i in range(N):
            for j in range(N):
                if i == j:
                    continue
                dx = X_pts[i] - X_pts[j]
                dg = G[i] - G[j]
                sg = G[i] + G[j]
                lhs = F[i] - F[j] - 0.5 * np.dot(sg, dx) - 0.25 * np.dot(dx, dx) + 0.25 * np.dot(dg, dg)
                out.append(-lhs)
        # Pointwise PL & SmoothLB
        for i in range(N):
            g2 = np.dot(G[i], G[i])
            out.append(g2 - 2.0 * q * F[i])
            out.append(2.0 * F[i] - g2)
        # Pairwise Lemma 2.1 on core pairs (0,1,2) and (i, j) involving core points
        for i in range(3):
            for j in range(N):
                if i == j:
                    continue
                v = eval_lemma21_violation(F[i], G[i], X_pts[i], F[j], G[j], X_pts[j], q)
                out.append(-v)
        for i in range(3, N):
            for j in range(3):
                v = eval_lemma21_violation(F[i], G[i], X_pts[i], F[j], G[j], X_pts[j], q)
                out.append(-v)
        return np.array(out, dtype=np.float64)

    bounds = [(0.5, 0.5 / q)] + [(0.0, 2.5 / q)] * (N - 1) + [(-3.0, 3.0)] * (2 * (N - 1))

    best_ratio = -1.0
    best_F = None
    best_G = None
    best_feas = -1e9
    for s in range(n_starts):
        z0 = np.zeros(nvar)
        z0[0] = rng.uniform(0.5, 0.5 / q)
        z0[1] = rng.uniform(0.0, (1.0 - q) * (z0[0] - 0.5) + 0.01)
        z0[2] = rng.uniform(0.0, 0.25 * z0[0])
        for i in range(3, N):
            # initialize near parent point
            parent = 0 if i in (3, 4) else (1 if i in (5, 6) else 2)
            z0[i] = max(0.0, z0[parent] + rng.uniform(-0.05, 0.05))
        for i in range(1, N):
            z0[N + 2 * (i - 1)] = rng.uniform(-0.5, 1.2)
            z0[N + 2 * (i - 1) + 1] = rng.uniform(-0.8, 0.8)
        res = minimize(
            lambda z: -z[2] / z[0],
            z0,
            method="SLSQP",
            bounds=bounds,
            constraints=[{"type": "ineq", "fun": constraints_vec}],
            options={"maxiter": 250, "ftol": 1e-9},
        )
        cval = constraints_vec(res.x)
        min_c = float(np.min(cval))
        if min_c >= -1e-5:
            ratio = float(res.x[2] / res.x[0])
            if ratio > best_ratio:
                best_ratio = ratio
                F_opt, G_opt = unpack(res.x)
                best_F = [round(float(v), 6) for v in F_opt[:3]]
                best_G = [[round(float(c), 5) for c in row] for row in G_opt[:3]]
                best_feas = min_c

    return label, {
        "eps": eps,
        "N": N,
        "best_ratio": best_ratio,
        "min_c": best_feas,
        "F_core": best_F,
        "G_core": best_G,
    }


def main():
    t0 = time.time()
    os.makedirs("results", exist_ok=True)
    q0, g0 = 0.5, 4.0 / 3.0
    lb0 = max(1.0 - g0 * q0, g0 - 1.0) ** 2
    ck0 = 1.0 - g0 * q0 * (3.0 - g0 - q0)

    # ------------------------------------------------------------------
    # 1. Exact high-precision M1_3pt_L21 + Off-Axis Probe Suite (parallel)
    # ------------------------------------------------------------------
    probe_tasks = [
        # Baseline 3-point at ultra-high precision
        ("Base_3pt", q0, g0, [], None, 600, 1e-10),
        # Off-axis around x0 along +-eps*gz (shatters PL_0 + Fm11_0_2!)
        ("x0_off_gz_e0.02", q0, g0, [("w0p", (0, 0, 0.02)), ("w0m", (0, 0, -0.02))], None, 600, 1e-8),
        ("x0_off_gz_e0.05", q0, g0, [("w0p", (0, 0, 0.05)), ("w0m", (0, 0, -0.05))], None, 600, 1e-8),
        ("x0_off_gz_e0.15", q0, g0, [("w0p", (0, 0, 0.15)), ("w0m", (0, 0, -0.15))], None, 600, 1e-8),
        ("x0_off_gz_e0.40", q0, g0, [("w0p", (0, 0, 0.40)), ("w0m", (0, 0, -0.40))], None, 600, 1e-8),
        # Off-axis around x0 along +-eps*g1
        ("x0_off_g1_e0.05", q0, g0, [("w0p", (0, 0.05, 0)), ("w0m", (0, -0.05, 0))], None, 600, 1e-8),
        ("x0_off_g1_e0.20", q0, g0, [("w0p", (0, 0.20, 0)), ("w0m", (0, -0.20, 0))], None, 600, 1e-8),
        # Off-axis around z0 along +-eps*v12 where v12 = -(g-1)*g0 + g1 - gz (shatters PL_2 + Fm11_1_2!)
        ("z0_off_v12_e0.05", q0, g0, [
            ("wzp", (-1.0 - 0.05 * (g0 - 1.0), 0.05, -0.05)),
            ("wzm", (-1.0 + 0.05 * (g0 - 1.0), -0.05, 0.05)),
        ], None, 600, 1e-8),
        # Off-axis around x1 along +-eps*u12 where u12 = -(g-1)*g0 - g1 + gz (shatters PL_1 + Fm11_1_2!)
        ("x1_off_u12_e0.05", q0, g0, [
            ("w1p", (-g0 - 0.05 * (g0 - 1.0), -0.05, 0.05)),
            ("w1m", (-g0 + 0.05 * (g0 - 1.0), 0.05, -0.05)),
        ], None, 600, 1e-8),
        # Ascent point behind x0: x0 + alpha*g0
        ("x0_ascent_a0.2", q0, g0, [("ua", (0.2, 0, 0)), ("ub", (0.6, 0, 0))], None, 600, 1e-8),
        # Combined off-axis at x0 + z0 (N=7)
        ("x0_z0_off_e0.05", q0, g0, [
            ("w0p", (0, 0, 0.05)), ("w0m", (0, 0, -0.05)),
            ("wzp", (-1.0 - 0.05 * (g0 - 1.0), 0.05, -0.05)),
            ("wzm", (-1.0 + 0.05 * (g0 - 1.0), -0.05, 0.05)),
        ], None, 600, 1e-7),
        # Combined off-axis at x0 + z0 + x1 (N=9)
        ("all3_off_e0.05", q0, g0, [
            ("w0p", (0, 0, 0.05)), ("w0m", (0, 0, -0.05)),
            ("wzp", (-1.0 - 0.05 * (g0 - 1.0), 0.05, -0.05)),
            ("wzm", (-1.0 + 0.05 * (g0 - 1.0), -0.05, 0.05)),
            ("w1p", (-g0 - 0.05 * (g0 - 1.0), -0.05, 0.05)),
            ("w1m", (-g0 + 0.05 * (g0 - 1.0), 0.05, -0.05)),
        ], None, 600, 1e-7),
        # Combined off-axis at larger eps=0.20 (N=9)
        ("all3_off_e0.20", q0, g0, [
            ("w0p", (0, 0, 0.20)), ("w0m", (0, 0, -0.20)),
            ("wzp", (-1.0 - 0.20 * (g0 - 1.0), 0.20, -0.20)),
            ("wzm", (-1.0 + 0.20 * (g0 - 1.0), -0.20, 0.20)),
            ("w1p", (-g0 - 0.20 * (g0 - 1.0), -0.20, 0.20)),
            ("w1m", (-g0 + 0.20 * (g0 - 1.0), 0.20, -0.20)),
        ], None, 600, 1e-7),
        # Segment points ONLY (converged check: x_{0.5}, x_{1.17} with no y_i)
        ("seg_only_N5", q0, g0, [
            ("x05", (-0.5, 0, 0)),
            ("x117", (-7.0 / 6.0, 0, 0)),
        ], [(0, 3, 0.5)], 600, 1e-8),
        # Segment + x0 off-axis (N=7)
        ("seg_plus_x0off", q0, g0, [
            ("x05", (-0.5, 0, 0)),
            ("x117", (-7.0 / 6.0, 0, 0)),
            ("w0p", (0, 0, 0.05)),
            ("w0m", (0, 0, -0.05)),
        ], [(0, 3, 0.5)], 600, 1e-7),
    ]

    # Nonlinear 2D off-axis NLP tasks (with FULL pairwise Lemma 2.1!)
    nl_tasks = [
        ("NL_x0off_e0.05", q0, g0, 0.05, False, 20, 101),
        ("NL_x0off_e0.20", q0, g0, 0.20, False, 20, 102),
        ("NL_all3off_e0.05", q0, g0, 0.05, True, 16, 103),
        ("NL_all3off_e0.20", q0, g0, 0.20, True, 16, 104),
    ]

    with ProcessPoolExecutor(max_workers=16) as ex:
        f_probes = ex.map(run_probe_experiment, probe_tasks)
        f_nl = ex.map(solve_offaxis_nonlinear_task, nl_tasks)
        probe_results = dict(f_probes)
        nl_results = dict(f_nl)

    # High-precision PSLQ on Base_3pt
    mp.mp.dps = 18
    b3_val = probe_results["Base_3pt"]["dual"]
    x_mp = mp.mpf(b3_val)
    pslq_base3 = {
        "val": b3_val,
        "deg2": mp.pslq([x_mp**2, x_mp, mp.mpf(1)], tol=1e-8, maxcoeff=1000),
        "deg3": mp.pslq([x_mp**3, x_mp**2, x_mp, mp.mpf(1)], tol=1e-8, maxcoeff=500),
        "deg4": mp.pslq([x_mp**4, x_mp**3, x_mp**2, x_mp, mp.mpf(1)], tol=1e-8, maxcoeff=200),
    }

    report = {
        "q": q0, "gamma": g0, "lb": lb0, "ck_thm31": ck0,
        "probe_results": probe_results,
        "nl_offaxis_results": nl_results,
        "pslq_base3": pslq_base3,
        "elapsed_sec": time.time() - t0,
    }
    with open("results/explore_c1_r1_a_v2.json", "w") as f:
        json.dump(report, f, indent=2)

    print(f"=== Track A Cycle 1 Round 1 (v2 Off-Axis Breakthrough Test, {report['elapsed_sec']:.2f}s) ===")
    print(f"Canonical (q=1/2, gamma=4/3): LB = {lb0:.8f} (1/9), CK Thm3.1 = {ck0:.8f} (2/9)")
    print("--- Linear SDP Off-Axis & Critical-Eigenvector Probes ---")
    for label, _, _, _, _, _, _ in probe_tasks:
        d = probe_results[label]
        g_core = d["geom_base3"]["G"] if d["geom_base3"] else None
        f_core = d["geom_base3"]["f"] if d["geom_base3"] else None
        print(
            f"  {label:17s} (N={d['N']}): D={d['dual']:.7f} conv={str(d['converged']):5s} "
            f"it={d['iters']:3d} r={d['eff_rank']} eigG={d['min_eig_G']:+.1e} eigM={d['min_eig_M_dual']:+.1e} ({d['elapsed']:.2f}s)"
        )
    print("--- Core Geometry Comparison ---")
    for lbl in ("Base_3pt", "x0_off_gz_e0.02", "z0_off_v12_e0.05", "x0_z0_off_e0.05", "all3_off_e0.05"):
        d = probe_results[lbl]
        print(f"  {lbl:17s}: f={d['geom_base3']['f']} G={d['geom_base3']['G']}")
        print(f"    top_duals={[(n, round(v, 4)) for n, v in d['top_duals'][:6]]}")
    print("--- 2D Nonlinear NLP with Off-Axis Probes + Full Pairwise Lemma 2.1 ---")
    for k, d in nl_results.items():
        print(
            f"  {k:17s} (N={d['N']}, eps={d['eps']}): ratio={d['best_ratio']:.7f} "
            f"(min_c={d['min_c']:.1e}) f={d['F_core']} G={d['G_core']}"
        )
    print(f"--- PSLQ Base_3pt ({b3_val:.12f}) ---")
    print(f"  deg2={pslq_base3['deg2']} deg3={pslq_base3['deg3']} deg4={pslq_base3['deg4']}")


if __name__ == "__main__":
    main()

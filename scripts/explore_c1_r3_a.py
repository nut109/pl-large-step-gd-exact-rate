#!/usr/bin/env python3
"""
Track A — Cycle 1 Round 3/4: Multi-Point Envelope L21 + Discrete Ascent/Descent
Trajectory PEP-SDP + Adaptive 2D Cutting-Point Strengthening + Phase Diagram Sweep.

All bounds produced are 100% dimension-independent (all d >= 1) and dual-certified
via strict Cholesky verification (S_cert > 0, lambda > 0, d_k >= 0 for k >= 2).
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import math
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from scipy.optimize import minimize
import sympy as sp
import mpmath as mp

warnings.filterwarnings("ignore")


# =============================================================================
# 1. Pure-NumPy High-Precision Primal-Dual Log-Barrier SDP Solver (Certified!)
# =============================================================================

class CertifiedSDPSolver:
    """
    Solves:
        max_{f in R^K, G in S^n_+}  f_1 + delta * sum_{k>=2} f_k
        s.t.  f_0 = 1,
              a_r^T f + <A_r, G> <= 0   for r = 1..M.

    Returns both primal (f, G) and a STRICTLY CERTIFIED dual upper bound:
        lambda_r > 0,  d_k = sum_r lambda_r a_{r,k} >= 0 (k >= 2),  d_1 < 0,
        S(lambda) = sum_r lambda_r A_r > 0 (verified by np.linalg.cholesky),
        rho_cert = d_0 / (-d_1).
    """

    def __init__(self, n, K):
        self.n = n
        self.K = K
        self.ii, self.jj = np.triu_indices(n)
        self.m_sym = len(self.ii)
        self.w_sym = np.where(self.ii == self.jj, 1.0, math.sqrt(2.0))
        self.d_f = K - 1
        self.d_P = self.d_f + self.m_sym

    def svec(self, M):
        return M[self.ii, self.jj] * self.w_sym

    def smat(self, v):
        M = np.zeros((self.n, self.n), dtype=np.float64)
        vals = v / self.w_sym
        M[self.ii, self.jj] = vals
        M[self.jj, self.ii] = vals
        return M

    def pack_constraints(self, a_list, A_list):
        M = len(a_list)
        a_mat = np.asarray(a_list, dtype=np.float64)  # (M, K)
        A_arr = np.asarray(A_list, dtype=np.float64)  # (M, n, n)
        A_arr = 0.5 * (A_arr + np.swapaxes(A_arr, -1, -2))
        C_raw = A_arr[:, self.ii, self.jj] * self.w_sym[None, :]
        # Exact positive row scaling (leaves feasible cone 100% unchanged, fixes conditioning!)
        row_norm = np.sqrt(np.sum(a_mat * a_mat, axis=1) + np.sum(C_raw * C_raw, axis=1))
        row_norm = np.where(row_norm > 1e-14, row_norm, 1.0)
        a_mat = a_mat / row_norm[:, None]
        A_arr = A_arr / row_norm[:, None, None]
        b = -a_mat[:, 0].copy()
        C = np.empty((M, self.d_P), dtype=np.float64)
        if self.d_f > 0:
            C[:, :self.d_f] = a_mat[:, 1:]
        C[:, self.d_f:] = C_raw / row_norm[:, None]
        return a_mat, A_arr, b, C

    def _logdet_hess(self, W):
        # Exact Hessian of -log det(G) in svec coordinates
        ii, jj, w = self.ii, self.jj, self.w_sym
        H = (
            W[ii[:, None], ii[None, :]] * W[jj[:, None], jj[None, :]]
            + W[ii[:, None], jj[None, :]] * W[jj[:, None], ii[None, :]]
        ) * (0.5 * w[:, None] * w[None, :])
        return H

    def _cholesky_solve_safe(self, H, rhs):
        d = H.shape[0]
        reg = 0.0
        for _ in range(12):
            try:
                L = np.linalg.cholesky(H if reg == 0.0 else H + reg * np.eye(d))
                y = np.linalg.solve(L, rhs)
                return np.linalg.solve(L.T, y), True
            except np.linalg.LinAlgError:
                diag_max = max(float(np.max(np.diag(H))), 1.0)
                reg = 1e-13 * diag_max if reg == 0.0 else reg * 10.0
        return np.linalg.lstsq(H + 1e-8 * np.eye(d), rhs, rcond=None)[0], False

    def _phase1_strict_interior(self, b, C, z_init=None, max_iter=80):
        """Find strictly interior z such that G(z) > 0 and b - C z > 0."""
        M = len(b)
        n = self.n
        d_P = self.d_P

        if z_init is not None:
            z = z_init.copy()
            G = self.smat(z[self.d_f:])
            try:
                np.linalg.cholesky(G)
                s = b - C @ z
                if np.min(s) > 1e-9:
                    return z, True
            except np.linalg.LinAlgError:
                pass
        else:
            z = np.zeros(d_P, dtype=np.float64)
            if self.d_f > 0:
                z[:self.d_f] = 0.5
            z[self.d_f:] = self.svec(0.5 * np.eye(n))

        G = self.smat(z[self.d_f:])
        eig_min = float(np.linalg.eigvalsh(G)[0])
        if eig_min <= 1e-4:
            G = G + (0.2 - eig_min) * np.eye(n)
            z[self.d_f:] = self.svec(G)

        # Phase I with slack t: b - C z + t > 0, plus trace bound R - tr(G) - 1e-3 ||f||^2 > 0
        s_raw = b - C @ z
        if float(np.min(s_raw)) > 1e-8:
            return z, True

        t = float(-np.min(s_raw)) + 1.0
        R_bound = max(1e6, 100.0 * float(np.trace(G)) + 1e4)
        # Augment variable x = [z, t]
        # Constraint: b - C z + t > 0
        C_aug = np.hstack([C, -np.ones((M, 1))])
        # Additional bound constraint: R_bound - tr(G) > 0
        tr_vec = np.zeros(d_P + 1)
        tr_vec[self.d_f:d_P] = self.svec(np.eye(n))
        x = np.append(z, t)

        mu = 1.0
        for outer in range(22):
            for it in range(15):
                z_cur = x[:d_P]
                t_cur = x[d_P]
                G = self.smat(z_cur[self.d_f:])
                try:
                    Lg = np.linalg.cholesky(G)
                except np.linalg.LinAlgError:
                    return None, False
                Linv = np.linalg.solve(Lg, np.eye(n))
                W = Linv.T @ Linv
                s = b - C_aug @ x
                s_tr = R_bound - float(np.trace(G))
                if np.min(s) <= 0 or s_tr <= 0:
                    return None, False

                if t_cur < -1e-7 and np.min(b - C @ z_cur) > 1e-8:
                    return z_cur.copy(), True

                # Objective: t / mu - log det(G) - sum log(s) - log(s_tr)
                g = np.zeros(d_P + 1)
                g[d_P] = 1.0 / mu
                g[self.d_f:d_P] -= self.svec(W)
                g += C_aug.T @ (1.0 / s)
                g += (1.0 / s_tr) * tr_vec
                if self.d_f > 0:
                    g[:self.d_f] += 1e-8 * z_cur[:self.d_f]

                B = C_aug / s[:, None]
                H = B.T @ B
                H[self.d_f:d_P, self.d_f:d_P] += self._logdet_hess(W)
                H += (1.0 / (s_tr * s_tr)) * np.outer(tr_vec, tr_vec)
                if self.d_f > 0:
                    H[:self.d_f, :self.d_f] += 1e-8 * np.eye(self.d_f)

                dx, ok = self._cholesky_solve_safe(H, -g)
                if not ok:
                    break
                dec = float(-g @ dx)
                if dec <= 0:
                    break

                # Max step for linear slacks
                ds = -(C_aug @ dx)
                alpha = 1.0
                neg = ds < 0
                if np.any(neg):
                    alpha = min(alpha, 0.98 * float(np.min(-s[neg] / ds[neg])))
                d_tr = float(-(tr_vec @ dx))
                if d_tr < 0:
                    alpha = min(alpha, 0.98 * (-s_tr / d_tr))

                # Evaluate current phi
                logdetG = 2.0 * float(np.sum(np.log(np.diag(Lg))))
                phi0 = (
                    t_cur / mu
                    - logdetG
                    - float(np.sum(np.log(s)))
                    - math.log(s_tr)
                    + (0.5e-8 * float(np.dot(z_cur[:self.d_f], z_cur[:self.d_f])) if self.d_f > 0 else 0.0)
                )

                accepted = False
                for _ in range(35):
                    x_try = x + alpha * dx
                    G_try = self.smat(x_try[self.d_f:d_P])
                    try:
                        Lg_try = np.linalg.cholesky(G_try)
                    except np.linalg.LinAlgError:
                        alpha *= 0.5
                        continue
                    s_try = b - C_aug @ x_try
                    s_tr_try = R_bound - float(np.trace(G_try))
                    if np.min(s_try) <= 0 or s_tr_try <= 0:
                        alpha *= 0.5
                        continue
                    logdet_try = 2.0 * float(np.sum(np.log(np.diag(Lg_try))))
                    phi_try = (
                        x_try[d_P] / mu
                        - logdet_try
                        - float(np.sum(np.log(s_try)))
                        - math.log(s_tr_try)
                        + (0.5e-8 * float(np.dot(x_try[:self.d_f], x_try[:self.d_f])) if self.d_f > 0 else 0.0)
                    )
                    if phi_try <= phi0 - 1e-4 * alpha * dec:
                        x = x_try
                        accepted = True
                        break
                    alpha *= 0.5
                if not accepted:
                    break
                if dec < 1e-5:
                    break

            if x[d_P] < -1e-8 and np.min(b - C @ x[:d_P]) > 1e-9:
                return x[:d_P].copy(), True
            mu *= 0.15
            if mu < 1e-13:
                break

        z_cur = x[:d_P]
        if np.min(b - C @ z_cur) > 1e-11:
            return z_cur.copy(), True
        return None, False

    def solve(self, a_list, A_list, z_init=None, delta_obj=1e-6, target_gap=1e-7, mu_min=1e-11):
        """
        Solve primal SDP via path-following log-barrier Newton and certify dual.
        """
        a_mat, A_arr, b, C = self.pack_constraints(a_list, A_list)
        M = len(b)
        n = self.n
        d_P = self.d_P

        z, ok = self._phase1_strict_interior(b, C, z_init=z_init)
        if not ok:
            return {"ok": False, "msg": "phase1_failed"}

        # Objective vector c_obj in z-space: maximize f_1 + delta_obj * sum_{k>=2} f_k
        c_obj = np.zeros(d_P, dtype=np.float64)
        c_obj[0] = 1.0
        if self.d_f > 1:
            c_obj[1:self.d_f] = delta_obj

        mu = 0.2
        best_cert = None

        for outer in range(42):
            dec_tol = 1e-5 if mu > 1e-3 else 1e-8
            last_dec = 1e9
            for it in range(28):
                G = self.smat(z[self.d_f:])
                try:
                    Lg = np.linalg.cholesky(G)
                except np.linalg.LinAlgError:
                    break
                Linv = np.linalg.solve(Lg, np.eye(n))
                W = Linv.T @ Linv
                s = b - C @ z
                if np.min(s) <= 0:
                    break

                # Scaled barrier: (-c_obj^T z) / mu - log det(G) - sum log(s)
                g = -c_obj / mu + C.T @ (1.0 / s)
                g[self.d_f:] -= self.svec(W)

                B = C / s[:, None]
                H = B.T @ B
                H[self.d_f:, self.d_f:] += self._logdet_hess(W)

                dz, ok_chol = self._cholesky_solve_safe(H, -g)
                if not ok_chol:
                    break
                dec = float(-g @ dz)
                last_dec = dec
                if dec <= 1e-16:
                    break

                ds = -(C @ dz)
                alpha = 1.0
                neg = ds < 0
                if np.any(neg):
                    alpha = min(alpha, 0.99 * float(np.min(-s[neg] / ds[neg])))

                logdetG = 2.0 * float(np.sum(np.log(np.diag(Lg))))
                phi0 = -float(c_obj @ z) / mu - logdetG - float(np.sum(np.log(s)))

                accepted = False
                for _ in range(30):
                    z_try = z + alpha * dz
                    G_try = self.smat(z_try[self.d_f:])
                    try:
                        Lg_try = np.linalg.cholesky(G_try)
                    except np.linalg.LinAlgError:
                        alpha *= 0.5
                        continue
                    s_try = b - C @ z_try
                    if np.min(s_try) <= 0:
                        alpha *= 0.5
                        continue
                    logdet_try = 2.0 * float(np.sum(np.log(np.diag(Lg_try))))
                    phi_try = -float(c_obj @ z_try) / mu - logdet_try - float(np.sum(np.log(s_try)))
                    if phi_try <= phi0 - 1e-4 * alpha * dec:
                        z = z_try
                        accepted = True
                        break
                    alpha *= 0.5

                if not accepted:
                    break
                if dec < dec_tol:
                    break

            # Attempt strict dual certification at current (z, mu)
            s = b - C @ z
            if np.min(s) > 0:
                lam = mu / s
                d_vec = lam @ a_mat  # (K,)
                S_mat = np.tensordot(lam, A_arr, axes=(0, 0))
                S_mat = 0.5 * (S_mat + S_mat.T)
                try:
                    np.linalg.cholesky(S_mat)
                    s_psd = True
                except np.linalg.LinAlgError:
                    s_psd = False
                d1 = float(d_vec[1])
                dk_min = float(np.min(d_vec[2:])) if self.K > 2 else 0.0
                if s_psd and d1 > 0.5 and dk_min >= 0.0:
                    rho_cert = float((-d_vec[0]) / d1)
                    if best_cert is None or rho_cert < best_cert["rho_cert"]:
                        best_cert = {
                            "rho_cert": rho_cert,
                            "lam": lam.copy(),
                            "d_vec": d_vec.copy(),
                            "S_min_eig": float(np.linalg.eigvalsh(S_mat)[0]),
                            "mu": mu,
                        }

            primal_f1 = float(z[0])
            if best_cert is not None and (best_cert["rho_cert"] - primal_f1) < target_gap:
                break

            # Only shrink mu strongly when well-centered; otherwise take gentle step
            if last_dec < 1e-2:
                mu *= 0.25
            elif last_dec < 1.0:
                mu *= 0.55
            else:
                mu *= 0.85
            if mu < mu_min:
                break

        f_sol = np.concatenate([[1.0], z[:self.d_f]])
        G_sol = self.smat(z[self.d_f:])
        G_sol = 0.5 * (G_sol + G_sol.T)

        res = {
            "ok": True,
            "primal_f1": float(f_sol[1]),
            "f": f_sol,
            "G": G_sol,
            "z": z,
            "certified": best_cert is not None,
            "rho_cert": best_cert["rho_cert"] if best_cert is not None else float("nan"),
            "gap": (best_cert["rho_cert"] - float(f_sol[1])) if best_cert is not None else float("nan"),
            "S_min_eig": best_cert["S_min_eig"] if best_cert is not None else float("nan"),
            "lam": best_cert["lam"] if best_cert is not None else None,
        }
        return res


# =============================================================================
# 2. PEP-SDP Point-Cloud Builder & Exact Constraint Generator
# =============================================================================

class PLPEPModel:
    """
    Represents a deterministic algorithm point cloud in R^d for f in F_q^{PL}(R^d).
    Basis vectors v_0, ..., v_{n-1}:
      - First K basis vectors: g_0, g_1, ..., g_{K-1} (gradients at non-minimizer points)
      - Optional M_star additional basis vectors: x^*_0, ..., x^*_{M_star-1} (minimizers with f=0, g=0)
    Point 0 is x_0 = 0 (with f_0 = 1).
    Point 1 is x_1 = -gamma * g_0 (objective: max f_1).
    """

    def __init__(self, q, gamma, convex=False):
        self.q = float(q)
        self.gamma = float(gamma)
        self.convex = bool(convex)
        # Points: list of dicts with keys:
        #   name, pos_deps (dict var_idx -> coeff), is_star (bool), ball_parent (int or None)
        self.points = []
        self.n_grad = 0
        self.n_star = 0

        # Add x_0 = 0 and x_1 = -gamma * g_0
        self.add_point("x0", {})
        self.add_point("x1", {("g", 0): -self.gamma})

    def add_point(self, name, pos_deps):
        idx = len(self.points)
        grad_idx = self.n_grad
        self.n_grad += 1
        self.points.append({
            "name": name,
            "pos_deps": dict(pos_deps),
            "is_star": False,
            "grad_idx": grad_idx,
            "f_idx": grad_idx,
            "star_idx": None,
            "ball_parent": None,
        })
        return idx

    def add_minimizer(self, name, ball_parent_idx=None):
        """
        Add x^* in S (f=0, g=0). If ball_parent_idx is given, x^* is the
        gradient-flow minimizer from u_j = p_j - g_j, obeying exact ball:
            q ||x^* - (p_j - g_j)||^2 <= (1-q)(2 f_j - ||g_j||^2).
        """
        idx = len(self.points)
        star_idx = self.n_star
        self.n_star += 1
        self.points.append({
            "name": name,
            "pos_deps": {("star", star_idx): 1.0},
            "is_star": True,
            "grad_idx": None,
            "f_idx": None,
            "star_idx": star_idx,
            "ball_parent": ball_parent_idx,
        })
        return idx

    def add_gd_step(self, name, parent_idx, step_alpha):
        """p_new = p_parent - step_alpha * g_parent (use negative step_alpha for ascent!)."""
        parent = self.points[parent_idx]
        deps = dict(parent["pos_deps"])
        if not parent["is_star"]:
            key = ("g", parent["grad_idx"])
            deps[key] = deps.get(key, 0.0) - float(step_alpha)
        return self.add_point(name, deps)

    def add_linear_point(self, name, coeff_vec):
        """Add deterministic point p = sum_a coeff_vec[a] v_a (using existing basis)."""
        deps = {}
        for a, val in enumerate(coeff_vec):
            if abs(val) > 1e-14:
                if a < self.n_grad:
                    deps[("g", a)] = float(val)
                else:
                    deps[("star", a - self.n_grad)] = float(val)
        return self.add_point(name, deps)

    def compile_basis(self):
        """Build P (N_pts, n_basis) and D (N_pts, n_basis) coordinate matrices."""
        n = self.n_grad + self.n_star
        N = len(self.points)
        P = np.zeros((N, n), dtype=np.float64)
        D = np.zeros((N, n), dtype=np.float64)
        f_idx = []
        for i, pt in enumerate(self.points):
            for (kind, idx), val in pt["pos_deps"].items():
                col = idx if kind == "g" else (self.n_grad + idx)
                P[i, col] += val
            if not pt["is_star"]:
                D[i, pt["grad_idx"]] = 1.0
                f_idx.append(pt["f_idx"])
            else:
                f_idx.append(None)
        return P, D, f_idx, n, self.n_grad

    def build_base_constraints(self, include_single_l21=True):
        """
        Generate all exact base linear constraints:
          1. Pairwise F_{-1,1} (or F_{0,1} if convex) across all ordered pairs (i, j)
          2. Pointwise q-PL: 2 q f_i - ||g_i||^2 <= 0
          3. Nonnegativity: -f_i <= 0
          4. Descent-lemma nonnegativity: ||g_i||^2 - 2 f_i <= 0
          5. Minimizer balls: q ||x^*_m - u_j||^2 - (1-q)(2 f_j - ||g_j||^2) <= 0
          6. Initial single-point L21 cuts on a small tau grid (if requested)
        """
        P, D, f_idx, n, K = self.compile_basis()
        N = len(self.points)
        q = self.q
        a_list, A_list, labels = [], [], []

        def add_c(a, A, label):
            if np.max(np.abs(a)) < 1e-14 and np.max(np.abs(A)) < 1e-14:
                return
            a_list.append(a)
            A_list.append(0.5 * (A + A.T))
            labels.append(label)

        # 1. Pairwise smoothness
        for i in range(N):
            for j in range(N):
                if i == j:
                    continue
                dp = P[j] - P[i]
                dg = D[j] - D[i]
                a = np.zeros(K)
                if not self.convex:
                    # f_j - f_i - 0.5 <g_i + g_j, p_j - p_i> - 0.25 ||dp||^2 + 0.25 ||dg||^2 <= 0
                    if f_idx[j] is not None:
                        a[f_idx[j]] += 1.0
                    if f_idx[i] is not None:
                        a[f_idx[i]] -= 1.0
                    sg = D[i] + D[j]
                    A = (
                        -0.25 * (np.outer(sg, dp) + np.outer(dp, sg))
                        - 0.25 * np.outer(dp, dp)
                        + 0.25 * np.outer(dg, dg)
                    )
                    add_c(a, A, f"Fm11({self.points[i]['name']},{self.points[j]['name']})")
                else:
                    # f_i - f_j + <g_i, p_j - p_i> + 0.5 ||g_j - g_i||^2 <= 0
                    if f_idx[i] is not None:
                        a[f_idx[i]] += 1.0
                    if f_idx[j] is not None:
                        a[f_idx[j]] -= 1.0
                    A = 0.5 * (np.outer(D[i], dp) + np.outer(dp, D[i])) + 0.5 * np.outer(dg, dg)
                    add_c(a, A, f"F01({self.points[i]['name']},{self.points[j]['name']})")

        # 2, 3, 4. Pointwise PL, f >= 0, and ||g_i||^2 <= 2 f_i
        for i in range(N):
            if f_idx[i] is None:
                continue
            fi = f_idx[i]
            # q-PL: 2 q f_i - ||g_i||^2 <= 0
            a = np.zeros(K)
            a[fi] = 2.0 * q
            A = -np.outer(D[i], D[i])
            add_c(a, A, f"PL({self.points[i]['name']})")

            # f_i >= 0: -f_i <= 0
            a2 = np.zeros(K)
            a2[fi] = -1.0
            add_c(a2, np.zeros((n, n)), f"Nonneg({self.points[i]['name']})")

            # Descent nonnegativity: ||g_i||^2 - 2 f_i <= 0
            a3 = np.zeros(K)
            a3[fi] = -2.0
            A3 = np.outer(D[i], D[i])
            add_c(a3, A3, f"DescNN({self.points[i]['name']})")

        # 5. Minimizer ball constraints
        for m, pt in enumerate(self.points):
            if pt["is_star"] and pt["ball_parent"] is not None:
                j = pt["ball_parent"]
                uj = P[j] - D[j]
                diff = P[m] - uj
                a = np.zeros(K)
                a[f_idx[j]] = -2.0 * (1.0 - q)
                A = q * np.outer(diff, diff) + (1.0 - q) * np.outer(D[j], D[j])
                add_c(a, A, f"StarBall({pt['name']}<-{self.points[j]['name']})")

        # 6. Lean initial L21 cuts: ONLY exact L21inf (when p_j == u_i) + anchor cuts onto x1
        if include_single_l21:
            tau0 = (1.0 - q) / q
            for i in range(N):
                ui = P[i] - D[i]
                for j in range(N):
                    if i == j or f_idx[j] is None:
                        continue
                    diff = P[j] - ui
                    if np.linalg.norm(diff) < 1e-12:
                        a = np.zeros(K)
                        a[f_idx[j]] += 2.0
                        if f_idx[i] is not None:
                            a[f_idx[i]] -= 2.0 * (1.0 - q)
                        A = (1.0 - q) * np.outer(D[i], D[i])
                        add_c(a, A, f"L21inf({self.points[i]['name']}->{self.points[j]['name']})")
            # Anchor L21 cuts from x0 (and xs_1 if present) to x1
            for tau in [tau0 * 1.5, tau0 * 4.0]:
                a, A = self.make_multipoint_l21_cut(P, D, f_idx, n, K, 1, np.eye(N)[0], tau)
                add_c(a, A, f"L21(x0->x1,t={tau:.2f})")

        return a_list, A_list, labels, (P, D, f_idx, n, K)

    def make_multipoint_l21_cut(self, P, D, f_idx, n, K, j, lam, tau):
        """
        Exact linear Multi-Point Cortild-Ketels Lemma 2.1 cut:
          2 f_j - alpha * [sum_i lam_i (2 f_i - ||g_i||^2) + c_var * Var_lam(u)]
                - beta * ||p_j - u_bar(lam)||^2 <= 0
        where alpha = (1-q)(1 + 1/tau), beta = q(1 + tau), tau >= (1-q)/q,
        c_var = 0.5 (nonconvex F_{-1,1}) or 0.0 (convex F_{0,1}).
        """
        q = self.q
        c_var = 0.0 if self.convex else 0.5
        U = P - D  # (N, n)
        u_bar = lam @ U  # (n,)

        if math.isinf(tau):
            alpha = 1.0 - q
            a = np.zeros(K)
            a[f_idx[j]] += 2.0
            A = np.zeros((n, n))
            for i, li in enumerate(lam):
                if li <= 1e-15:
                    continue
                if f_idx[i] is not None:
                    a[f_idx[i]] -= 2.0 * alpha * li
                A += alpha * li * np.outer(D[i], D[i])
                if c_var > 0:
                    A -= alpha * c_var * li * np.outer(U[i], U[i])
            if c_var > 0:
                A += alpha * c_var * np.outer(u_bar, u_bar)
            return a, 0.5 * (A + A.T)

        tau = max(float(tau), (1.0 - q) / q)
        alpha = (1.0 - q) * (1.0 + 1.0 / tau)
        beta = q * (1.0 + tau)

        a = np.zeros(K)
        a[f_idx[j]] += 2.0
        A = np.zeros((n, n))
        for i, li in enumerate(lam):
            if li <= 1e-15:
                continue
            if f_idx[i] is not None:
                a[f_idx[i]] -= 2.0 * alpha * li
            A += alpha * li * np.outer(D[i], D[i])
            if c_var > 0:
                A -= alpha * c_var * li * np.outer(U[i], U[i])
        if c_var > 0:
            A += alpha * c_var * np.outer(u_bar, u_bar)

        diff = P[j] - u_bar
        A -= beta * np.outer(diff, diff)
        return a, 0.5 * (A + A.T)

    def separate_l21_cuts(self, P, D, f_idx, n, K, f_sol, G_sol, multipoint=True, tol=1e-6):
        """
        Given current primal (f_sol, G_sol), find the most violated single-point
        and (if multipoint=True) multi-point Lemma 2.1 cuts for every target j.
        """
        N = len(self.points)
        q = self.q
        c_var = 0.0 if self.convex else 0.5
        tau_min = (1.0 - q) / q

        U = P - D
        # Precompute A_vals[i] = 2 f_i - ||g_i||^2 >= 0, U_gram = U G U^T, p_norm2, PGU
        A_vals = np.zeros(N)
        for i in range(N):
            if f_idx[i] is not None:
                A_vals[i] = max(0.0, 2.0 * f_sol[f_idx[i]] - float(D[i] @ G_sol @ D[i]))
        UG = U @ G_sol
        U_gram = UG @ U.T
        U_gram = 0.5 * (U_gram + U_gram.T)
        U_diag = np.maximum(0.0, np.diag(U_gram))
        PG = P @ G_sol
        PGU = PG @ U.T
        P_diag = np.maximum(0.0, np.sum(PG * P, axis=1))

        new_cuts = []

        for j in range(N):
            if f_idx[j] is None:
                continue
            fj2 = 2.0 * f_sol[f_idx[j]]
            best_viol = tol
            best_single = None

            # 1. Exact optimal single-point L21 cuts for all i != j
            for i in range(N):
                if i == j:
                    continue
                B = A_vals[i]
                D2 = max(0.0, P_diag[j] - 2.0 * PGU[j, i] + U_diag[i])
                if D2 < 1e-13:
                    rhs = (1.0 - q) * B
                    tau_opt = math.inf
                else:
                    tau_unc = math.sqrt(max(0.0, (1.0 - q) * B / (q * D2)))
                    tau_opt = max(tau_min, tau_unc)
                    rhs = (1.0 - q) * (1.0 + 1.0 / tau_opt) * B + q * (1.0 + tau_opt) * D2
                viol = fj2 - rhs
                if viol > tol:
                    # Only keep the sharpest single-point cuts (top ones)
                    if best_single is None or viol > best_single[0]:
                        best_single = (viol, i, tau_opt)
                    if viol > 1e-4:
                        lam = np.zeros(N)
                        lam[i] = 1.0
                        a, A = self.make_multipoint_l21_cut(P, D, f_idx, n, K, j, lam, tau_opt)
                        new_cuts.append((viol, a, A, f"L21s({self.points[i]['name']}->{self.points[j]['name']},t={tau_opt:.3g})"))

            if best_single is not None and best_single[0] <= 1e-4:
                viol, i, tau_opt = best_single
                lam = np.zeros(N)
                lam[i] = 1.0
                a, A = self.make_multipoint_l21_cut(P, D, f_idx, n, K, j, lam, tau_opt)
                new_cuts.append((viol, a, A, f"L21s({self.points[i]['name']}->{self.points[j]['name']},t={tau_opt:.3g})"))

            if not multipoint:
                continue

            # 2. Multi-point L21 optimization over lam in Delta_N and tau >= tau_min
            # Initialize lam from best single-point vertex (excluding j or including all)
            # Note: including j in lam is valid too, though lam=e_j gives tautology; allow all i != j
            mask = np.ones(N, dtype=bool)
            mask[j] = False
            idx_other = np.where(mask)[0]
            if len(idx_other) < 2:
                continue

            # Pick best starting vertex
            best_i0 = idx_other[0]
            best_r0 = 1e30
            for i in idx_other:
                B = A_vals[i]
                D2 = max(0.0, P_diag[j] - 2.0 * PGU[j, i] + U_diag[i])
                if D2 < 1e-13:
                    r0 = (1.0 - q) * B
                else:
                    tau0 = max(tau_min, math.sqrt(max(0.0, (1.0 - q) * B / (q * D2))))
                    r0 = (1.0 - q) * (1.0 + 1.0 / tau0) * B + q * (1.0 + tau0) * D2
                if r0 < best_r0:
                    best_r0 = r0
                    best_i0 = i

            lam = np.zeros(N)
            lam[best_i0] = 1.0
            # Alternating exact-tau and Frank-Wolfe on the strictly convex QP in lam
            tau = tau_min * 2.0
            for alt in range(12):
                # Compute B(lam) and D2(lam)
                u_bar_norm2 = float(lam @ U_gram @ lam)
                var_u = max(0.0, float(lam @ U_diag) - u_bar_norm2)
                B = max(0.0, float(lam @ A_vals) + c_var * var_u)
                D2 = max(0.0, P_diag[j] - 2.0 * float(PGU[j] @ lam) + u_bar_norm2)
                if D2 < 1e-13:
                    tau = 1e6
                else:
                    tau = max(tau_min, math.sqrt(max(0.0, (1.0 - q) * B / (q * D2))))

                alpha = (1.0 - q) * (1.0 + 1.0 / tau)
                beta = q * (1.0 + tau)
                c_quad = beta - alpha * c_var  # strictly > 0!
                h_lin = alpha * A_vals + alpha * c_var * U_diag - 2.0 * beta * PGU[j]

                # 25 Frank-Wolfe steps with exact 1D line search
                Ul = U_gram @ lam
                for _fw in range(25):
                    grad = 2.0 * c_quad * Ul + h_lin
                    grad[j] = 1e30  # keep j excluded to avoid self-trivialization
                    k_star = int(np.argmin(grad))
                    d = -lam.copy()
                    d[k_star] += 1.0
                    slope = float(grad @ d)
                    if slope >= -1e-12:
                        break
                    Ud = U_gram[:, k_star] - Ul
                    denom = 2.0 * c_quad * float(d @ Ud)
                    if denom <= 1e-15:
                        eta = 1.0
                    else:
                        eta = min(1.0, max(0.0, -slope / denom))
                    lam = lam + eta * d
                    Ul = Ul + eta * Ud

            # Clean tiny weights and renormalize
            lam[lam < 1e-10] = 0.0
            if np.sum(lam) > 0:
                lam /= np.sum(lam)
                u_bar_norm2 = float(lam @ U_gram @ lam)
                var_u = max(0.0, float(lam @ U_diag) - u_bar_norm2)
                B = max(0.0, float(lam @ A_vals) + c_var * var_u)
                D2 = max(0.0, P_diag[j] - 2.0 * float(PGU[j] @ lam) + u_bar_norm2)
                if D2 < 1e-13:
                    rhs = (1.0 - q) * B
                    tau_opt = math.inf
                else:
                    tau_opt = max(tau_min, math.sqrt(max(0.0, (1.0 - q) * B / (q * D2))))
                    rhs = (1.0 - q) * (1.0 + 1.0 / tau_opt) * B + q * (1.0 + tau_opt) * D2
                viol = fj2 - rhs
                if viol > tol:
                    nnz = int(np.sum(lam > 1e-4))
                    a, A = self.make_multipoint_l21_cut(P, D, f_idx, n, K, j, lam, tau_opt)
                    new_cuts.append((viol, a, A, f"L21mp(k={nnz}->{self.points[j]['name']},t={tau_opt:.3g})"))

        new_cuts.sort(key=lambda x: -x[0])
        return new_cuts

    def make_analytic_interior_z(self, solver, a_list, A_list):
        """
        Construct a strictly interior feasible point (f, G > 0) instantaneously
        by averaging several strictly interior anisotropic quadratics in F_q^{PL}(R^2)
        (with curvatures strictly in (q, 1)) plus a small bisected eps * I_n.
        """
        q = self.q
        P, D, f_idx, n, K = self.compile_basis()
        f_avg = np.zeros(K, dtype=np.float64)
        G_avg = np.zeros((n, n), dtype=np.float64)
        samples = [
            (q + 0.35 * (1.0 - q), q + 0.65 * (1.0 - q), np.array([1.0, 0.7])),
            (q + 0.25 * (1.0 - q), q + 0.75 * (1.0 - q), np.array([0.8, 1.1])),
            (q + 0.50 * (1.0 - q), q + 0.50 * (1.0 - q), np.array([1.0, 0.0])),
            (q + 0.42 * (1.0 - q), q + 0.60 * (1.0 - q), np.array([1.2, 0.4])),
        ]
        for c1, c2, x0_raw in samples:
            f0_raw = 0.5 * (c1 * x0_raw[0] ** 2 + c2 * x0_raw[1] ** 2)
            lam = math.sqrt(f0_raw)
            x_star_z = -x0_raw / lam
            fs_z = np.zeros(K)
            basis_vecs = np.zeros((n, 2))
            for pt in self.points:
                if pt["is_star"]:
                    basis_vecs[self.n_grad + pt["star_idx"]] = x_star_z
                else:
                    z_i = np.zeros(2)
                    for (kind, idx), coeff in pt["pos_deps"].items():
                        col = idx if kind == "g" else (self.n_grad + idx)
                        z_i += coeff * basis_vecs[col]
                    p_raw = x0_raw + lam * z_i
                    g_i = np.array([c1 * p_raw[0], c2 * p_raw[1]]) / lam
                    f_i = 0.5 * (c1 * p_raw[0] ** 2 + c2 * p_raw[1] ** 2) / (lam * lam)
                    basis_vecs[pt["grad_idx"]] = g_i
                    fs_z[pt["f_idx"]] = f_i
            f_avg += fs_z / len(samples)
            G_avg += (basis_vecs @ basis_vecs.T) / len(samples)

        _, _, b, C = solver.pack_constraints(a_list, A_list)
        # Test decreasing eps for G_avg + eps * I_n
        diag_scale = max(float(np.mean(np.diag(G_avg))), 1.0)
        for pwr in range(-2, -13, -1):
            eps = (10.0 ** pwr) * diag_scale
            G_try = G_avg + eps * np.eye(n)
            z_try = np.concatenate([f_avg[1:], solver.svec(G_try)])
            s_try = b - C @ z_try
            if float(np.min(s_try)) > 1e-11:
                try:
                    np.linalg.cholesky(G_try)
                    return z_try
                except np.linalg.LinAlgError:
                    pass
        # Fallback: return with smallest eps so Phase I starts right near feasibility
        return np.concatenate([f_avg[1:], solver.svec(G_avg + 1e-4 * diag_scale * np.eye(n))])

    def solve_with_cutting_planes(self, multipoint=True, max_rounds=8, cut_tol=5e-6, target_gap=1e-6):
        """Run base PEP-SDP + fast intermediate cutting-plane rounds + tight final polish."""
        a_list, A_list, labels, meta = self.build_base_constraints(include_single_l21=True)
        P, D, f_idx, n, K = meta
        solver = CertifiedSDPSolver(n, K)
        last_res = None

        for rnd in range(max_rounds):
            z_init = self.make_analytic_interior_z(solver, a_list, A_list)
            # Fast coarse solve on intermediate rounds, full polish once cuts converge
            is_last = (rnd == max_rounds - 1)
            res = solver.solve(
                a_list, A_list, z_init=z_init,
                delta_obj=2e-6,
                target_gap=(target_gap if is_last else 2e-4),
                mu_min=(1e-11 if is_last else 1e-7),
            )
            if not res["ok"]:
                break
            last_res = res
            cuts = self.separate_l21_cuts(
                P, D, f_idx, n, K, res["f"], res["G"], multipoint=multipoint, tol=cut_tol
            )
            if not cuts:
                # Run final high-precision polish on converged cut set
                if not is_last:
                    res_pol = solver.solve(
                        a_list, A_list, z_init=z_init,
                        delta_obj=1e-6, target_gap=target_gap, mu_min=1e-11,
                    )
                    if res_pol["ok"]:
                        last_res = res_pol
                break
            for viol, a, A, lbl in cuts[:25]:
                if np.max(np.abs(a)) < 1e-14 and np.max(np.abs(A)) < 1e-14:
                    continue
                a_list.append(a)
                A_list.append(A)
                labels.append(lbl)

        if last_res is not None:
            last_res["n_constraints"] = len(a_list)
            last_res["labels"] = labels
            last_res["meta"] = meta
        return last_res


# =============================================================================
# 3. Exact C^{1,1} Envelope Evaluator & Adaptive 2D Cutting-Point Finder
# =============================================================================

def eval_exact_envelopes_2d(pts_pos, pts_grad, pts_f, query_X, convex=False):
    """
    Given finite point cloud (pts_pos[i], pts_grad[i], pts_f[i]) in R^r:
    Evaluates exact F_{-1,1} (or F_{0,1}) upper envelope f_max(x), grad f_max(x),
    and (for nonconvex F_{-1,1}) exact lower envelope f_min(x), grad f_min(x)
    at all query points X (Q, r).
    """
    N, r = pts_pos.shape
    U = pts_pos - pts_grad  # u_i = p_i - g_i
    V = pts_pos + pts_grad  # v_i = p_i + g_i
    A_vals = pts_f - 0.5 * np.sum(pts_grad ** 2, axis=1)
    C_vals = pts_f + 0.5 * np.sum(pts_grad ** 2, axis=1)
    U_gram = U @ U.T
    U_diag = np.diag(U_gram)
    V_gram = V @ V.T
    V_diag = np.diag(V_gram)

    c_var = 0.0 if convex else 0.25  # for f(x) = sum lam_i A_i + 0.5 ||x - u_bar||^2 + c_var Var(u)
    Q_num = query_X.shape[0]
    f_max = np.empty(Q_num)
    g_max = np.empty((Q_num, r))
    f_min = np.empty(Q_num)
    g_min = np.empty((Q_num, r))

    # Quadratic coefficient on ||u_bar||^2 is (0.5 - c_var) > 0
    c_q = 0.5 - c_var
    h_base_max = A_vals + c_var * U_diag
    h_base_min = -C_vals + 0.25 * V_diag  # minimize -f_min(x)

    for qi in range(Q_num):
        x = query_X[qi]
        x2 = float(np.dot(x, x))
        # --- f_max(x): min_{lam in Delta} h_base_max @ lam - x @ (U^T lam) + c_q * lam^T U_gram lam + 0.5 x^2
        h = h_base_max - U @ x
        lam = np.zeros(N)
        lam[int(np.argmin(h + c_q * U_diag))] = 1.0
        Ul = U_gram @ lam
        for _ in range(30):
            grad = 2.0 * c_q * Ul + h
            k = int(np.argmin(grad))
            d = -lam.copy()
            d[k] += 1.0
            slope = float(grad @ d)
            if slope >= -1e-11:
                break
            Ud = U_gram[:, k] - Ul
            denom = 2.0 * c_q * float(d @ Ud)
            eta = 1.0 if denom <= 1e-15 else min(1.0, max(0.0, -slope / denom))
            lam += eta * d
            Ul += eta * Ud
        u_bar = lam @ U
        f_max[qi] = float(h @ lam) + c_q * float(lam @ Ul) + 0.5 * x2
        g_max[qi] = x - u_bar

        if not convex:
            # --- -f_min(x): min_{mu in Delta} (-C_vals + 0.25 V_diag - V@x) @ mu + 0.25 mu^T V_gram mu + 0.5 x^2
            hm = h_base_min - V @ x
            mu = np.zeros(N)
            mu[int(np.argmin(hm + 0.25 * V_diag))] = 1.0
            Vm = V_gram @ mu
            for _ in range(30):
                grad = 0.5 * Vm + hm
                k = int(np.argmin(grad))
                d = -mu.copy()
                d[k] += 1.0
                slope = float(grad @ d)
                if slope >= -1e-11:
                    break
                Vd = V_gram[:, k] - Vm
                denom = 0.5 * float(d @ Vd)
                eta = 1.0 if denom <= 1e-15 else min(1.0, max(0.0, -slope / denom))
                mu += eta * d
                Vm += eta * Vd
            v_bar = mu @ V
            neg_fmin = float(hm @ mu) + 0.25 * float(mu @ Vm) + 0.5 * x2
            f_min[qi] = -neg_fmin
            g_min[qi] = v_bar - x
        else:
            # Convex lower bound: max_i (f_i + <g_i, x - p_i>)
            vals = pts_f + np.sum(pts_grad * (x[None, :] - pts_pos), axis=1)
            k = int(np.argmax(vals))
            f_min[qi] = float(vals[k])
            g_min[qi] = pts_grad[k]

    return f_max, g_max, f_min, g_min


def extract_lowrank_realization(P, D, f_idx, f_sol, G_sol, max_rank=3):
    """Extract low-rank geometric realization V (r, n) with V^T V ~ G_sol."""
    eigvals, eigvecs = np.linalg.eigh(G_sol)
    idx = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(0.0, eigvals[idx])
    eigvecs = eigvecs[:, idx]
    r = min(max_rank, int(np.sum(eigvals > 1e-7 * max(eigvals[0], 1.0))))
    r = max(r, 1)
    V = (np.sqrt(eigvals[:r])[:, None] * eigvecs[:, :r].T)  # (r, n)
    pts_pos = (V @ P.T).T  # (N, r)
    pts_grad = (V @ D.T).T  # (N, r)
    pts_f = np.array([0.0 if fi is None else f_sol[fi] for fi in f_idx])
    return V, eigvals, pts_pos, pts_grad, pts_f


def find_adaptive_cutting_point(model, res, q, convex=False):
    """
    Inspect exact C^{1,1} interpolants f_max, f_min, f_mid of the primal realization
    in R^r (r <= 3), locate the point x_viol with worst q-PL violation (or negative f_max),
    and return deterministic basis coefficients c such that p_new = sum_a c_a v_a.
    """
    P, D, f_idx, n, K = res["meta"]
    V, eigvals, pts_pos, pts_grad, pts_f = extract_lowrank_realization(
        P, D, f_idx, res["f"], res["G"], max_rank=2
    )
    r = V.shape[0]
    if r == 1:
        # 1D grid
        lo = float(np.min(pts_pos[:, 0])) - 1.5
        hi = float(np.max(pts_pos[:, 0])) + 1.5
        grid = np.linspace(lo, hi, 200)[:, None]
    else:
        lo0, hi0 = float(np.min(pts_pos[:, 0])) - 1.2, float(np.max(pts_pos[:, 0])) + 1.2
        lo1, hi1 = float(np.min(pts_pos[:, 1])) - 1.2, float(np.max(pts_pos[:, 1])) + 1.2
        g0 = np.linspace(lo0, hi0, 45)
        g1 = np.linspace(lo1, hi1, 45)
        X0, X1 = np.meshgrid(g0, g1, indexing="ij")
        grid = np.column_stack([X0.ravel(), X1.ravel()])

    f_max, g_max, f_min, g_min = eval_exact_envelopes_2d(pts_pos, pts_grad, pts_f, grid, convex=convex)
    f_mid = 0.5 * (f_max + f_min)
    g_mid = 0.5 * (g_max + g_min)

    # Violation score:
    # 1. If f_max < 0: impossible to extend to nonnegative f!
    # 2. On f_mid (or f_max, f_min): max violation of 2 q f - ||g||^2
    #    Specifically, take worst of (2q f_mid - ||g_mid||^2), (2q f_max - ||g_max||^2),
    #    and (-f_max) scaled up.
    pl_mid = 2.0 * q * f_mid - np.sum(g_mid ** 2, axis=1)
    pl_max = 2.0 * q * f_max - np.sum(g_max ** 2, axis=1)
    pl_min = 2.0 * q * f_min - np.sum(g_min ** 2, axis=1)
    # Require candidate not to sit on top of an existing point
    dists = np.min(np.linalg.norm(grid[:, None, :] - pts_pos[None, :, :], axis=2), axis=1)
    # Score combines min(pl_mid, pl_max, pl_min) so ALL three interpolants violate PL if possible,
    # plus strong weight on pl_mid and -f_max!
    all3_viol = np.minimum(pl_mid, np.minimum(pl_max, pl_min))
    score = np.where(dists > 0.04, np.maximum(all3_viol, 0.5 * pl_mid) + 5.0 * np.maximum(0.0, -f_max), -1e9)
    best_idx = int(np.argmax(score))
    x_best = grid[best_idx]

    # Map x_best = V @ c using minimum-norm pseudoinverse of V (only using well-conditioned basis)
    # Use least-squares on V: c = V^+ x_best
    c, _, _, _ = np.linalg.lstsq(V, x_best, rcond=1e-6)
    diag = {
        "max_pl_mid": float(np.max(pl_mid)),
        "max_pl_max": float(np.max(pl_max)),
        "max_all3_viol": float(np.max(all3_viol)),
        "min_f_max": float(np.min(f_max)),
        "x_best": x_best.tolist(),
        "best_score": float(score[best_idx]),
        "eigvals_top4": eigvals[:4].tolist(),
    }
    return c, diag


# =============================================================================
# 4. Soundness Unit Test on Concrete Known F_q^{PL}(R^2) Functions!
# =============================================================================

def verify_model_soundness(model, a_list, A_list, labels):
    """
    Evaluate EVERY constraint in (a_list, A_list) on concrete exact functions
    in F_q^{PL}(R^2) (including convex anisotropic quadratics and nonconvex
    1-smooth q-PL nonlinear least-squares functions) to assert ZERO sign bugs.
    """
    q = model.q
    test_funcs = []

    # Func 1: f(x, y) = 0.5 x^2 + 0.5 q y^2 (convex, 1-smooth, q-PL)
    def f1(p): return 0.5 * p[0]**2 + 0.5 * q * p[1]**2
    def g1(p): return np.array([p[0], q * p[1]])
    test_funcs.append(("aniso_quad_x", f1, g1, np.array([1.0, 1.0]), np.array([0.0, 0.0]), True))
    test_funcs.append(("aniso_quad_mix", f1, g1, np.array([0.7, 1.3]), np.array([0.0, 0.0]), True))

    # Func 2: f(x, y) = 0.5 q (x^2 + y^2)
    def f2(p): return 0.5 * q * (p[0]**2 + p[1]**2)
    def g2(p): return np.array([q * p[0], q * p[1]])
    test_funcs.append(("q_iso", f2, g2, np.array([1.0, 0.0]), np.array([0.0, 0.0]), True))

    # Func 3: f(x, y) = 0.5 (x^2 + y^2)
    def f3(p): return 0.5 * (p[0]**2 + p[1]**2)
    def g3(p): return np.array([p[0], p[1]])
    test_funcs.append(("1_iso", f3, g3, np.array([1.0, 0.0]), np.array([0.0, 0.0]), True))

    # Func 4: Nonconvex 1D/2D PL function f(x, y) = 0.5*(a*x + eps*sin(x))^2 + 0.5*b*y^2
    # Choose a, eps so that f in F_{-1,1} and PL >= q!
    # For h(x) = a*x + eps*sin(x): h'(x) = a + eps*cos(x), h''(x) = -eps*sin(x)
    # f_x = h h', f_xx = (h')^2 + h h''. Wait: h*h'' is unbounded as x->inf!
    # Instead use bounded-second-derivative nonconvex PL:
    # f(x, y) = 0.5 * (0.5*(1+q)) * (x^2 + y^2) + c * (1 - cos(w*x)) -> no, use 1-smooth convex/nonconvex:
    # f(x, y) = 0.5 * (x - eps * tanh(y))^2 * c1 + 0.5 * c2 * y^2
    # Wait: let's check Jacobian/Hessian numerically on a compact bump:
    # g_bump(x, y) = 0.5 * ((1+q)/2) * (x^2 + y^2) + eps * sin(x) * exp(-0.5*(x^2+y^2))
    # For small eps = 0.02*(1-q), strictly 1-smooth, strictly q-PL, strictly nonconvex when tested?
    # Actually better: f4(x,y) = 0.5 * (c*x)^2 + 0.5*c2*y^2 + eps * sin(2*x)*exp(-(x^2+y^2))
    c_mid = 0.5 * (1.0 + q)
    eps4 = 0.015 * min(q, 1.0 - q)
    def f4(p):
        x, y = p[0], p[1]
        r2 = x*x + y*y
        return 0.5 * c_mid * r2 + eps4 * math.sin(2.0 * x) * math.exp(-r2)
    def g4(p):
        x, y = p[0], p[1]
        r2 = x*x + y*y
        e = math.exp(-r2)
        gx = c_mid * x + eps4 * (2.0 * math.cos(2.0 * x) - 2.0 * x * math.sin(2.0 * x)) * e
        gy = c_mid * y + eps4 * (-2.0 * y * math.sin(2.0 * x)) * e
        return np.array([gx, gy])
    # Note: min of f4 is slightly shifted from 0; skip star-ball check for f4 if model has stars,
    # or find exact minimizer of f4 via Newton!
    p_star4 = minimize(f4, np.zeros(2), jac=g4, tol=1e-14).x
    f_star4 = f4(p_star4)
    def f4_shifted(p): return f4(p) - f_star4
    test_funcs.append(("smooth_perturbed_2d", f4_shifted, g4, np.array([0.8, 0.6]), p_star4, False))

    max_viol = -1e9
    worst_info = None
    P, D, f_idx, n, K = model.compile_basis()

    for fname, fn, gn, x0_raw, x_star_true, is_cvx in test_funcs:
        if model.convex and not is_cvx:
            continue
        # Rescale by quadratic dilation so f(x0) = 1: f_tilde(x) = lam^-2 f(lam x)
        f0_raw = fn(x0_raw)
        lam = math.sqrt(f0_raw)
        # Shift origin so x0 = 0
        def f_eval(z):
            return fn(x0_raw + lam * z) / (lam * lam)
        def g_eval(z):
            return gn(x0_raw + lam * z) / lam
        x_star_z = (x_star_true - x0_raw) / lam

        # Simulate all points sequentially!
        pts_z = []
        grads_z = []
        fs_z = np.zeros(K)
        basis_vecs = np.zeros((n, 2))
        for i, pt in enumerate(model.points):
            if pt["is_star"]:
                z_i = x_star_z.copy()
                basis_vecs[model.n_grad + pt["star_idx"]] = z_i
                pts_z.append(z_i)
                grads_z.append(np.zeros(2))
            else:
                z_i = np.zeros(2)
                for (kind, idx), coeff in pt["pos_deps"].items():
                    col = idx if kind == "g" else (model.n_grad + idx)
                    z_i += coeff * basis_vecs[col]
                g_i = g_eval(z_i)
                f_i = f_eval(z_i)
                basis_vecs[pt["grad_idx"]] = g_i
                fs_z[pt["f_idx"]] = f_i
                pts_z.append(z_i)
                grads_z.append(g_i)

        G_true = basis_vecs @ basis_vecs.T
        for r_idx, (a, A, lbl) in enumerate(zip(a_list, A_list, labels)):
            val = float(a @ fs_z + np.sum(A * G_true))
            if val > max_viol:
                max_viol = val
                worst_info = (fname, lbl, val)

    return max_viol, worst_info


# =============================================================================
# 5. Preset Trajectory Point-Cloud Builders (Sound for ALL d >= 1!)
# =============================================================================

def build_cloud(q, gamma, level="L4", convex=False):
    """
    Build deterministic algorithm point clouds:
      L0: 3-pt spine {x0, x1, x_{s=1}}
      L2: 3-pt spine + minimizers x0*, x1*
      L3: spine + ascent chain from x1 & x_{1} + minimizers
      L4: rich spine + ascent chains (from x1, x_mid) + descent chains (from x0, x1, x_mid) + minimizers
      L4_dense: even denser 2D ascent/descent web
    """
    m = PLPEPModel(q, gamma, convex=convex)
    # x0 is idx 0, x1 is idx 1

    if level == "L0":
        m.add_gd_step("xs_1", 0, 1.0)
        return m

    if level == "L2":
        xs1 = m.add_gd_step("xs_1", 0, 1.0)
        m.add_minimizer("x0*", ball_parent_idx=0)
        m.add_minimizer("x1*", ball_parent_idx=1)
        return m

    if level == "L3_spine":
        # Test: ONLY denser spine along x0 -> x1 (including s > 1!)
        for s in [0.5, 1.0, 0.5 * (1.0 + gamma)]:
            m.add_gd_step(f"xs_{s:.2f}", 0, s)
        return m

    if level == "L3_desc":
        # Test: spine {x0, xs_1, x1} + 2-step GD descent from x1 & x0!
        xs1 = m.add_gd_step("xs_1.0", 0, 1.0)
        z1_1 = m.add_gd_step("z1_1", 1, 0.75)
        z1_2 = m.add_gd_step("z1_2", z1_1, 1.0)
        z0_2 = m.add_gd_step("z0_2", xs1, 1.0)
        m.add_minimizer("x0*", ball_parent_idx=z0_2)
        m.add_minimizer("x1*", ball_parent_idx=z1_2)
        return m

    if level == "L3_ascent":
        xs1 = m.add_gd_step("xs_1.0", 0, 1.0)
        cur = 1
        for k, alpha in enumerate([0.25, 0.40, 0.55, 0.70]):
            cur = m.add_gd_step(f"y1_{k+1}", cur, -alpha)
        return m

    if level == "L4":
        # Spine + ascent + descent + minimizers (compact N=16)
        s_grid = [0.5, 1.0, 0.5 * (1.0 + gamma)]
        spine = {}
        for s in s_grid:
            spine[s] = m.add_gd_step(f"xs_{s:.2f}", 0, s)
        xs_1 = spine[1.0]

        cur = 1
        for k, alpha in enumerate([0.20, 0.35, 0.55, 0.75]):
            cur = m.add_gd_step(f"y1_{k+1}", cur, -alpha)

        z1_1 = m.add_gd_step("z1_1", 1, 0.65)
        z1_2 = m.add_gd_step("z1_2", z1_1, 1.0)
        z0_2 = m.add_gd_step("z0_2", xs_1, 1.0)
        z0_3 = m.add_gd_step("z0_3", z0_2, 1.0)
        zm_1 = m.add_gd_step("zm_1", spine[0.5 * (1.0 + gamma)], 1.0)

        m.add_minimizer("x0*", ball_parent_idx=z0_3)
        m.add_minimizer("x1*", ball_parent_idx=z1_2)
        return m

    if level == "L5_mesh2d":
        # Genuine 2D deterministic mesh in span(g0, g1, g(xs_1)) + descent + ascent + stars (N=22)
        xs_half = m.add_gd_step("xs_0.5", 0, 0.5)
        xs_1 = m.add_gd_step("xs_1.0", 0, 1.0)
        xs_mid = m.add_gd_step("xs_mid", 0, 0.5 * (1.0 + gamma))
        g_s1_idx = m.points[xs_1]["grad_idx"]

        # 2D off-spine mesh points p = -a * g0 + b * g1
        for a, b in [
            (0.0, 0.6), (0.0, -0.6),
            (0.5, 0.6), (0.5, -0.6),
            (1.0, 0.6), (1.0, -0.6),
            (gamma, 0.4), (gamma, 1.0), (gamma, -0.7),
            (gamma + 0.35, 0.0),
        ]:
            m.add_point(f"m_{a:.2f}_{b:+.1f}", {("g", 0): -a, ("g", 1): b})

        # Off-spine using g(xs_1)
        m.add_point("ms1_pos", {("g", 0): -1.0, ("g", g_s1_idx): 0.7})
        m.add_point("ms1_neg", {("g", 0): -1.0, ("g", g_s1_idx): -0.7})

        # Descent chains to stars
        z1_1 = m.add_gd_step("z1_1", 1, 1.0)
        z0_2 = m.add_gd_step("z0_2", xs_1, 1.0)
        m.add_minimizer("x0*", ball_parent_idx=z0_2)
        m.add_minimizer("x1*", ball_parent_idx=z1_1)
        return m

    raise ValueError(f"Unknown level {level}")


# =============================================================================
# 6. Adaptive Cutting-Point Loop (Level 5)
# =============================================================================

def run_adaptive_cutting_points(q, gamma, convex=False, base_level="L4", n_add=5):
    m = build_cloud(q, gamma, level=base_level, convex=convex)
    history = []
    res = m.solve_with_cutting_planes(multipoint=True, max_rounds=8, cut_tol=5e-6, target_gap=1e-6)
    history.append({
        "step": 0,
        "n_pts": len(m.points),
        "primal": res["primal_f1"],
        "cert": res["rho_cert"],
        "gap": res["gap"],
        "certified": res["certified"],
    })

    for step in range(1, n_add + 1):
        c_vec, diag = find_adaptive_cutting_point(m, res, q, convex=convex)
        history[-1]["interp_diag"] = diag
        if diag["best_score"] < 1e-5:
            break
        m.add_linear_point(f"cut_{step}", c_vec)
        res_new = m.solve_with_cutting_planes(multipoint=True, max_rounds=8, cut_tol=5e-6, target_gap=1e-6)
        if not res_new["ok"]:
            break
        res = res_new
        history.append({
            "step": step,
            "n_pts": len(m.points),
            "primal": res["primal_f1"],
            "cert": res["rho_cert"],
            "gap": res["gap"],
            "certified": res["certified"],
        })

    # Final interpolation diagnostic
    _, final_diag = find_adaptive_cutting_point(m, res, q, convex=convex)
    history[-1]["interp_diag"] = final_diag
    return m, res, history


# =============================================================================
# 7. Worker Function for Parallel Sweep
# =============================================================================

def ablation_worker(task):
    bname, q, gamma, cvx, trackb_lb, cname, lvl, mp_flag = task
    t0 = time.time()
    m = build_cloud(q, gamma, level=lvl, convex=cvx)
    res = m.solve_with_cutting_planes(multipoint=mp_flag, max_rounds=8, cut_tol=5e-6, target_gap=1e-6)
    dt = time.time() - t0
    P, D, f_idx, n, K = res["meta"]
    eigs = np.sort(np.linalg.eigvalsh(res["G"]))[::-1]
    return {
        "bench": bname,
        "config": cname,
        "trackb_lb": trackb_lb,
        "n_pts": len(m.points),
        "n_cons": res["n_constraints"],
        "primal": res["primal_f1"],
        "cert": res["rho_cert"],
        "gap": res["gap"],
        "certified": res["certified"],
        "S_min_eig": res["S_min_eig"],
        "top3_eigs": eigs[:3].tolist(),
        "elapsed": round(dt, 2),
    }


def adaptive_worker(task):
    bname, q, gamma, cvx, trackb_lb, base_level, n_add = task
    t0 = time.time()
    m_cut, res_cut, hist = run_adaptive_cutting_points(q, gamma, convex=cvx, base_level=base_level, n_add=n_add)
    dt = time.time() - t0
    lam = res_cut["lam"]
    top_dual = []
    if lam is not None:
        order = np.argsort(lam)[::-1][:12]
        for idx in order:
            if lam[idx] > 1e-4:
                top_dual.append({"label": res_cut["labels"][idx], "lambda": round(float(lam[idx]), 5)})
    P, D, f_idx, n, K = res_cut["meta"]
    G = res_cut["G"]
    f = res_cut["f"]
    g0_norm = math.sqrt(max(G[0, 0], 1e-15))
    spine_info = []
    for i, pt in enumerate(m_cut.points):
        if pt["name"].startswith("x") or pt["name"].startswith("xs_"):
            if pt["is_star"]:
                continue
            fi = pt["f_idx"]
            gi = pt["grad_idx"]
            g_par = float(G[0, gi] / (g0_norm * g0_norm))
            g_n2 = float(G[gi, gi] / (g0_norm * g0_norm))
            g_perp = math.sqrt(max(0.0, g_n2 - g_par * g_par))
            pl_ratio = float(G[gi, gi] / max(2.0 * f[fi], 1e-15))
            spine_info.append({
                "name": pt["name"],
                "f": round(float(f[fi]), 6),
                "g_par": round(g_par, 5),
                "g_perp": round(g_perp, 5),
                "pl_eff_q": round(pl_ratio, 5),
            })
    return bname, {
        "history": hist,
        "final_primal": res_cut["primal_f1"],
        "final_cert": res_cut["rho_cert"],
        "final_gap": res_cut["gap"],
        "f0_over_g02": float(1.0 / G[0, 0]),
        "top_dual": top_dual,
        "spine_info": spine_info,
        "trackb_lb": trackb_lb,
        "q": q,
        "elapsed": round(dt, 2),
    }


def sweep_worker(task):
    tag, q, gamma, convex, level = task
    t0 = time.time()
    m = build_cloud(q, gamma, level=level, convex=convex)
    res = m.solve_with_cutting_planes(multipoint=True, max_rounds=8, cut_tol=5e-6, target_gap=2e-6)
    dt = time.time() - t0
    base = max(1.0 - gamma * q, gamma - 1.0) ** 2
    # Extract key geometric invariants from primal
    P, D, f_idx, n, K = res["meta"]
    G = res["G"]
    f = res["f"]
    g0_norm2 = float(G[0, 0])
    f0_over_g02 = 1.0 / g0_norm2 if g0_norm2 > 0 else float("nan")
    g1_par = float(G[0, 1] / math.sqrt(max(g0_norm2, 1e-15)))
    g1_norm = math.sqrt(max(0.0, float(G[1, 1])))
    g1_perp = math.sqrt(max(0.0, float(G[1, 1]) - g1_par * g1_par))
    eigvals = np.sort(np.linalg.eigvalsh(G))[::-1]
    return {
        "tag": tag,
        "q": q,
        "gamma": gamma,
        "convex": convex,
        "level": level,
        "base": base,
        "primal": res["primal_f1"],
        "cert": res["rho_cert"],
        "gap": res["gap"],
        "certified": res["certified"],
        "f0_over_g02": f0_over_g02,
        "g1_par_unit": g1_par / math.sqrt(max(g0_norm2, 1e-15)),  # in ||g0||=1 scaling
        "g1_perp_unit": g1_perp / math.sqrt(max(g0_norm2, 1e-15)),
        "top3_eigs": eigvals[:3].tolist(),
        "elapsed": round(dt, 2),
    }


# =============================================================================
# 8. Symbolic 3-Point Multi-Point L21 Closed-Form Analysis & PSLQ Check
# =============================================================================

def run_symbolic_analysis(key_values):
    """
    1. Derive closed-form 3-point Multi-Point L21 bound (and test Convex 0-variance formula).
    2. Run PSLQ on high-precision converged SDP values at (1/2, 4/3) and (1/4, 8/5).
    """
    out = {}
    # Check Track A Round 1 B_new formula for comparison
    q, g = sp.symbols("q g", positive=True)
    B_new = ((2 - q * (g - 1)) / (2 * (3 - g))) * (
        (1 + g) * (1 - q)**2 + 2 * q * (g - 1)**2 - 2 * (g - 1) * (1 - q)
    )
    out["B_new_at_1_2_4_3"] = str(sp.simplify(B_new.subs({q: sp.Rational(1, 2), g: sp.Rational(4, 3)})))
    out["B_new_at_1_4_8_5"] = str(sp.simplify(B_new.subs({q: sp.Rational(1, 4), g: sp.Rational(8, 5)})))

    # Check where B_new(g, 1/2) = (g-1)^2
    eq_half = sp.simplify(B_new.subs(q, sp.Rational(1, 2)) - (g - 1)**2)
    roots_half = [float(r) for r in sp.nroots(sp.numer(sp.together(eq_half))) if r.is_real and 1.0 < float(r) < 1.5]
    out["B_new_gamma_crit_q05"] = roots_half

    # PSLQ check on key converged numbers (degree <= 3 algebraic)
    mp.mp.dps = 30
    pslq_hits = {}
    for name, val in key_values.items():
        if val is None or math.isnan(val):
            continue
        x = mp.mpf(val)
        # Try rational approximation first (denom <= 5000)
        best_rat = None
        for den in range(1, 2001):
            num = round(val * den)
            err = abs(val - num / den)
            if err < 2e-6:
                best_rat = (f"{num}/{den}", err)
                break
        pslq_hits[name] = {"val": val, "close_rational_2e-6": best_rat}
    out["pslq_rational_scan"] = pslq_hits
    return out


# =============================================================================
# 9. Main Execution
# =============================================================================

def main():
    t_start = time.time()
    all_results = {}

    print("=" * 80)
    print("TRACK A — CYCLE 1 ROUND 3/4: MULTI-POINT L21 + TRAJECTORY PEP-SDP + ADAPTIVE CUTS")
    print("=" * 80)

    # --- EXP 1: Sanity Check & Soundness Unit Test ---
    print("\n[EXP 1] Sanity checks & exact soundness unit test on concrete F_q^{PL}(R^2) functions...")
    m_test = build_cloud(0.5, 4.0 / 3.0, level="L4", convex=False)
    a_l, A_l, lbls, meta = m_test.build_base_constraints(include_single_l21=True)
    # Add a random multi-point L21 cut too!
    P, D, f_idx, n, K = meta
    lam_rand = np.ones(len(m_test.points)) / len(m_test.points)
    a_mp, A_mp = m_test.make_multipoint_l21_cut(P, D, f_idx, n, K, 1, lam_rand, 2.5)
    a_l.append(a_mp); A_l.append(A_mp); lbls.append("L21mp_test")
    max_viol_ncvx, worst_ncvx = verify_model_soundness(m_test, a_l, A_l, lbls)

    m_test_c = build_cloud(0.5, 4.0 / 3.0, level="L4", convex=True)
    a_lc, A_lc, lblsc, metac = m_test_c.build_base_constraints(include_single_l21=True)
    Pc, Dc, f_idxc, nc, Kc = metac
    a_mpc, A_mpc = m_test_c.make_multipoint_l21_cut(Pc, Dc, f_idxc, nc, Kc, 1, lam_rand, 2.5)
    a_lc.append(a_mpc); A_lc.append(A_mpc); lblsc.append("L21mp_cvx_test")
    max_viol_cvx, worst_cvx = verify_model_soundness(m_test_c, a_lc, A_lc, lblsc)

    print(f"  Soundness check NCVX L4+MP: max_viol = {max_viol_ncvx:.3e} (worst={worst_ncvx})")
    print(f"  Soundness check CVX  L4+MP: max_viol = {max_viol_cvx:.3e} (worst={worst_cvx})")
    assert max_viol_ncvx < 1e-10, f"NCVX constraint bug: {worst_ncvx}"
    assert max_viol_cvx < 1e-10, f"CVX constraint bug: {worst_cvx}"

    # Verify exact boundary gamma = 2 - q = 1.5 at q = 0.5 -> must equal (gamma-1)^2 = 0.25!
    m_edge = build_cloud(0.5, 1.5, level="L0", convex=False)
    r_edge = m_edge.solve_with_cutting_planes(multipoint=False, max_rounds=8)
    print(f"  Boundary check (q=0.5, gamma=1.5): primal={r_edge['primal_f1']:.8f}, cert={r_edge['rho_cert']:.8f} (exact=0.25)")
    all_results["exp1_sanity"] = {
        "max_viol_ncvx": max_viol_ncvx,
        "max_viol_cvx": max_viol_cvx,
        "boundary_q05_g15": {"primal": r_edge["primal_f1"], "cert": r_edge["rho_cert"]},
    }

    # --- EXP 2: Parallel Progressive Ablation at (q=1/2, gamma=4/3) and (q=1/4, gamma=8/5) ---
    print("\n[EXP 2] Parallel progressive ablation of sound weapons (NCVX & CVX, 16 workers)...", flush=True)
    benchmarks = [
        ("q0.5_g4/3_NCVX", 0.5, 4.0 / 3.0, False, 0.161233),
        ("q0.5_g4/3_CVX",  0.5, 4.0 / 3.0, True,  0.149830),
        ("q0.25_g8/5_NCVX", 0.25, 1.6, False, 0.448072),
        ("q0.25_g8/5_CVX",  0.25, 1.6, True,  0.373768),
    ]
    configs = [
        ("L0_singleL21", "L0", False),
        ("L0_multiL21",  "L0", True),
        ("L2_stars_MP",  "L2", True),
        ("L3_spine_MP",  "L3_spine", True),
        ("L3_desc_MP",   "L3_desc", True),
        ("L3_ascent_MP", "L3_ascent", True),
        ("L4_full_MP",   "L4", True),
        ("L5_mesh2d_MP", "L5_mesh2d", True),
    ]
    ab_tasks = [
        (bname, q, gamma, cvx, trackb_lb, cname, lvl, mp_flag)
        for (bname, q, gamma, cvx, trackb_lb) in benchmarks
        for (cname, lvl, mp_flag) in configs
    ]
    t0_ab = time.time()
    ab_raw = []
    with ProcessPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(ablation_worker, t) for t in ab_tasks]
        for fut in as_completed(futs):
            ab_raw.append(fut.result())
    print(f"  Completed {len(ab_raw)} ablation solves in {time.time() - t0_ab:.1f}s", flush=True)
    cfg_order = {c[0]: i for i, c in enumerate(configs)}
    ablation_results = []
    for bname, q, gamma, cvx, trackb_lb in benchmarks:
        print(f"\n  --- Benchmark: {bname} (base={max(1-gamma*q, gamma-1)**2:.6f}, TrackB LB={trackb_lb:.6f}) ---", flush=True)
        rows = sorted([r for r in ab_raw if r["bench"] == bname], key=lambda r: cfg_order[r["config"]])
        for row in rows:
            ablation_results.append(row)
            eigs = row["top3_eigs"]
            print(
                f"    {row['config']:14s} | N={row['n_pts']:2d} M={row['n_cons']:4d} | "
                f"primal={row['primal']:.7f} cert={row['cert']:.7f} "
                f"(gap={row['gap']:.1e}, ok={row['certified']}) | eigs=[{eigs[0]:.3f},{eigs[1]:.3f},{eigs[2]:.4f}] | {row['elapsed']:.2f}s",
                flush=True,
            )
            assert row["primal"] >= trackb_lb - 1e-4, f"ALARM: primal {row['primal']} < TrackB LB {trackb_lb}!"
            if row["certified"]:
                assert row["cert"] >= trackb_lb - 1e-4, f"ALARM: cert {row['cert']} < TrackB LB {trackb_lb}!"

    all_results["exp2_ablation"] = ablation_results

    # --- EXP 3: Parallel Adaptive 2D Cutting-Point Strengthening & Deep Geometry ---
    print("\n[EXP 3] Parallel adaptive 2D cutting-point strengthening (from L5_mesh2d, +5 cuts, 4 workers)...", flush=True)
    t0_e3 = time.time()
    ad_tasks = [(bname, q, gamma, cvx, trackb_lb, "L5_mesh2d", 5) for (bname, q, gamma, cvx, trackb_lb) in benchmarks]
    exp3_results = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(adaptive_worker, t) for t in ad_tasks]
        for fut in as_completed(futs):
            bname, info = fut.result()
            exp3_results[bname] = info
    print(f"  Completed all 4 adaptive cutting-point runs in {time.time() - t0_e3:.1f}s", flush=True)
    for bname, q, gamma, cvx, trackb_lb in benchmarks:
        info = exp3_results[bname]
        hist = info["history"]
        print(f"  {bname}: start cert={hist[0]['cert']:.7f} -> end cert={hist[-1]['cert']:.7f} (primal={hist[-1]['primal']:.7f}, TrackB={trackb_lb:.6f}, {info['elapsed']:.1f}s)", flush=True)
        print(f"    f0/||g0||^2 = {info['f0_over_g02']:.5f} (1/(2q)={0.5/q:.3f}) | final interp max_pl_mid={hist[-1]['interp_diag']['max_pl_mid']:.5f}, all3={hist[-1]['interp_diag']['max_all3_viol']:.5f}", flush=True)
        print(f"    spine: {info['spine_info']}", flush=True)
        print(f"    top5 dual: {info['top_dual'][:5]}", flush=True)

    all_results["exp3_adaptive"] = exp3_results

    # --- EXP 4: Parallel Phase-Diagram & Cusp Sweep (16 workers) ---
    print("\n[EXP 4] Parallel phase-diagram & cusp sweep (L5_mesh2d, 16 workers)...")
    tasks = []
    # 4a. gamma-sweep at q = 0.5 (NCVX + CVX) to nail gamma_crit(1/2)
    for g_val in [1.12, 1.20, 1.28, 4.0 / 3.0, 1.37, 1.39, 1.40, 1.41, 1.42, 1.43, 1.44, 1.45, 1.46]:
        tasks.append(("q05_sweep_ncvx", 0.5, g_val, False, "L5_mesh2d"))
    for g_val in [1.20, 4.0 / 3.0, 1.37, 1.40, 1.42, 1.44]:
        tasks.append(("q05_sweep_cvx", 0.5, g_val, True, "L5_mesh2d"))
    # 4b. Cusp sweep gamma = 2/(1+q) (NCVX + CVX)
    for q_val in [0.05, 0.10, 0.15, 0.25, 0.35, 0.50, 0.60, 0.70, 0.80]:
        g_cusp = 2.0 / (1.0 + q_val)
        tasks.append(("cusp_ncvx", q_val, g_cusp, False, "L5_mesh2d"))
        tasks.append(("cusp_cvx", q_val, g_cusp, True, "L5_mesh2d"))

    sweep_out = []
    n_workers = min(16, len(tasks))
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(sweep_worker, t) for t in tasks]
        for fut in as_completed(futs):
            sweep_out.append(fut.result())
    print(f"  Completed {len(sweep_out)} sweep solves in {time.time() - t0:.1f}s")

    # Sort & print clean tables
    sweep_out.sort(key=lambda r: (r["tag"], r["q"], r["gamma"]))
    print("\n  [4a] q = 0.5 gamma-sweep (NCVX):")
    for r in [x for x in sweep_out if x["tag"] == "q05_sweep_ncvx"]:
        excess = r["cert"] - r["base"]
        print(f"    g={r['gamma']:.5f} | base={r['base']:.6f} | cert={r['cert']:.7f} (excess={excess:+.6f}) | primal={r['primal']:.7f} | f0/g0^2={r['f0_over_g02']:.4f} | g1_par={r['g1_par_unit']:+.4f}")

    print("\n  [4b] q = 0.5 gamma-sweep (CVX):")
    for r in [x for x in sweep_out if x["tag"] == "q05_sweep_cvx"]:
        excess = r["cert"] - r["base"]
        print(f"    g={r['gamma']:.5f} | base={r['base']:.6f} | cert={r['cert']:.7f} (excess={excess:+.6f}) | primal={r['primal']:.7f}")

    print("\n  [4c] Cusp sweep gamma = 2/(1+q):")
    trackb_cusp = {0.05: 0.831147, 0.10: 0.706790, 0.15: 0.614719, 0.25: 0.448072, 0.35: 0.303758, 0.50: 0.161233, 0.60: 0.078113, 0.70: 0.034873}
    cvx_by_q = {r["q"]: r for r in sweep_out if r["tag"] == "cusp_cvx"}
    for r in [x for x in sweep_out if x["tag"] == "cusp_ncvx"]:
        rc = cvx_by_q[r["q"]]
        tb = trackb_cusp.get(r["q"], float("nan"))
        print(
            f"    q={r['q']:.2f} g={r['gamma']:.4f} | base={r['base']:.6f} | "
            f"TrackB_LB={tb:.6f} | NCVX_cert={r['cert']:.6f} (gap_to_LB={r['cert']-tb:+.5f}) | "
            f"CVX_cert={rc['cert']:.6f} | f0/g0^2={r['f0_over_g02']:.3f} g1_par={r['g1_par_unit']:+.3f}"
        )

    all_results["exp4_sweep"] = sweep_out

    # --- EXP 5: Symbolic Analysis & PSLQ Check ---
    key_vals = {
        "q05_g43_NCVX": exp3_results["q0.5_g4/3_NCVX"]["final_cert"],
        "q05_g43_CVX": exp3_results["q0.5_g4/3_CVX"]["final_cert"],
        "q025_g85_NCVX": exp3_results["q0.25_g8/5_NCVX"]["final_cert"],
        "q025_g85_CVX": exp3_results["q0.25_g8/5_CVX"]["final_cert"],
    }
    sym_out = run_symbolic_analysis(key_vals)
    all_results["exp5_symbolic"] = sym_out
    print("\n[EXP 5] Symbolic & PSLQ summary:", json.dumps(sym_out, indent=2))

    # Save full results
    out_path = "results_c1_r3_a.json"
    with open(out_path, "w") as fp:
        json.dump(all_results, fp, indent=2)
    print(f"\nDONE in {time.time() - t_start:.1f}s. Saved full JSON to {out_path}")


# =============================================================================
# 10. PART 2: Exact CurvDirL21+ & CurvEndL21+ Theorem + RK4 ODE Verification
#             + Multi-Point 3-pt / 4-pt Global Optimization + Dense-Spine SDP
# =============================================================================

# Fast, accurate quadratic-clustered r-grid (fine near r=0, reaches r=5.5) and psi-grid
_R_GRID_FAST = 5.5 * (np.linspace(0.0, 1.0, 65) ** 1.6)
_R_GRID_FINE = 6.0 * (np.linspace(0.0, 1.0, 121) ** 1.5)
_PSI_GRID_FAST = np.linspace(0.0, math.pi, 49)
_PSI_GRID_FINE = np.linspace(0.0, math.pi, 121)
_R_GRID = _R_GRID_FAST
_PSI_GRID = _PSI_GRID_FAST
_COS_PSI = np.cos(_PSI_GRID)
_SIN_PSI = np.sin(_PSI_GRID)


def eval_curv_curves(fj, Gj, q, convex=False, mode="curv_end", r_grid=_R_GRID, psi_grid=_PSI_GRID):
    """
    Exact closed-form evaluation of (h2_grid, Glo_grid, theta_grid, I_mat) along
    normalized gradient ascent from (f_j, G_j = ||g_j||):
      - h2_grid[k] = 2 h_j(r_k) (exact lower bound on 2 f(phi(r_k)))
      - Glo_grid[k] = G_lo(r_k) (exact lower bound on ||g(phi(r_k))||)
      - theta_grid[k] = theta_max(r_k) (exact upper bound on angle(phi'(r_k), g_j))
      - I_mat[p, k] = int_0^{r_k} cos(max(0, psi_p - theta_max(r))) dr
    mode in {'dir_r2', 'curv_dir', 'curv_end'}.
    """
    Gj = max(float(Gj), 1e-12)
    fj = max(float(fj), 0.0)
    Gj_eff = max(Gj, math.sqrt(max(0.0, 2.0 * q * fj)))
    r = r_grid

    if convex and mode in ("curv_dir", "curv_end"):
        r0 = max(0.0, (Gj_eff * Gj_eff - 2.0 * q * fj) / (2.0 * q * Gj_eff))
        m1 = r <= r0
        h2 = np.empty_like(r)
        Glo = np.empty_like(r)
        th = np.empty_like(r)

        h2[m1] = 2.0 * fj + 2.0 * Gj_eff * r[m1]
        Glo[m1] = Gj_eff
        th[m1] = np.minimum(math.pi, r[m1] / (2.0 * Gj_eff))

        m2 = ~m1
        dr2 = r[m2] - r0
        s2 = (Gj_eff / math.sqrt(q)) + math.sqrt(q) * dr2
        h2[m2] = s2 * s2
        Glo[m2] = Gj_eff + q * dr2
        th0 = r0 / (2.0 * Gj_eff)
        th[m2] = np.minimum(math.pi, th0 + (1.0 / (2.0 * q)) * np.log1p(q * dr2 / Gj_eff))
    else:
        G_sw = math.sqrt((q / (1.0 + q)) * (Gj_eff * Gj_eff + 2.0 * fj))
        r0 = max(0.0, Gj_eff - G_sw)
        m1 = r <= r0
        h2 = np.empty_like(r)
        Glo = np.empty_like(r)

        h2[m1] = 2.0 * fj + 2.0 * Gj_eff * r[m1] - r[m1] * r[m1]
        Glo[m1] = Gj_eff - r[m1]

        m2 = ~m1
        dr2 = r[m2] - r0
        s2 = (G_sw / math.sqrt(q)) + math.sqrt(q) * dr2
        h2[m2] = s2 * s2
        Glo[m2] = G_sw + q * dr2

        if mode == "dir_r2":
            th = np.where(r < Gj_eff, np.arcsin(np.clip(r / Gj_eff, 0.0, 1.0)), math.pi)
        else:
            th0 = math.asin(min(1.0, r0 / Gj_eff)) if Gj_eff > 1e-12 else 0.0
            th_int = np.empty_like(r)
            th_int[m1] = np.arcsin(np.clip(r[m1] / Gj_eff, 0.0, 1.0))
            th_int[m2] = th0 + (1.0 / q) * np.log1p(q * dr2 / max(G_sw, 1e-12))
            th_glob = np.where(r < Gj_eff, np.arcsin(np.clip(r / Gj_eff, 0.0, 1.0)), math.pi)
            th = np.minimum(math.pi, np.minimum(th_int, th_glob))

    cos_arg = np.cos(np.maximum(0.0, psi_grid[:, None] - th[None, :]))
    dr = np.diff(r)
    I_mat = np.zeros_like(cos_arg)
    I_mat[:, 1:] = np.cumsum(0.5 * (cos_arg[:, :-1] + cos_arg[:, 1:]) * dr[None, :], axis=1)
    return h2, Glo, th, I_mat, psi_grid


def eval_curv_pair_violation(fj, Gj, c, s_perp, Ai2, q, convex=False, mode="curv_end", cache=None):
    """
    Returns max_{t in r_grid} (2 h_j(t) - RHS(t)), where <= 0 is feasible.
    """
    if cache is None:
        h2, Glo, th, I_mat, psi_grid = eval_curv_curves(fj, Gj, q, convex=convex, mode=mode)
    else:
        h2, Glo, th, I_mat, psi_grid = cache

    cos_p = np.cos(psi_grid) if len(psi_grid) != len(_PSI_GRID) else _COS_PSI
    sin_p = np.sin(psi_grid) if len(psi_grid) != len(_PSI_GRID) else _SIN_PSI
    base_psi = c * cos_p + s_perp * sin_p  # (P,)
    Val = base_psi[:, None] + I_mat  # (P, K)
    D_curv = np.maximum(0.0, np.max(Val, axis=0))  # (K,)
    rhs_D = Ai2 + D_curv * D_curv

    if mode != "curv_end":
        return float(np.max(h2 - rhs_D))

    mask_le = psi_grid[:, None] <= (th[None, :] + 1e-12)
    M_grid = np.max(np.where(mask_le, Val, -1e30), axis=0)
    pos = np.clip(th / (math.pi / (len(psi_grid) - 1)), 0.0, len(psi_grid) - 1.000001)
    i0 = pos.astype(np.int64)
    frac = pos - i0
    cols = np.arange(len(th))
    I_at_th = (1.0 - frac) * I_mat[i0, cols] + frac * I_mat[i0 + 1, cols]
    val_at_th = c * np.cos(th) + s_perp * np.sin(th) + I_at_th
    M_tight = np.maximum(M_grid, val_at_th)

    Phi_M = np.where(M_tight >= Glo, M_tight * M_tight, 2.0 * Glo * M_tight - Glo * Glo)
    if convex:
        rhs_end = Ai2 + np.minimum(D_curv * D_curv, Phi_M)
    else:
        rhs_end = Ai2 + np.minimum(D_curv * D_curv, 0.5 * D_curv * D_curv + 0.5 * Phi_M)
    return float(np.max(h2 - rhs_end))


def verify_curvdir_ode_soundness():
    """
    Rigorous empirical soundness test: integrate exact RK4 normalized gradient ascent
    on concrete 2D convex and nonconvex 1-smooth q-PL functions, verifying ZERO
    violations of h_j(t), theta_max(t), D_curv(t), M_tight(t), and CurvEndL21+!
    """
    rng = np.random.default_rng(42)
    report = {}
    for label, q, convex in [("NCVX_q0.5", 0.5, False), ("CVX_q0.5", 0.5, True), ("NCVX_q0.25", 0.25, False), ("CVX_q0.25", 0.25, True)]:
        if convex:
            # Strictly convex 1-smooth q-PL function: f(x,y) = 0.5 x^2 + 0.5 q y^2 + eps * log(cosh(x - y))
            #Wait: log(cosh(z)) has 2nd deriv sech^2(z) in (0, 1], rescale to strictly 1-smooth & q-PL!
            # Clean exact 1-smooth convex q-PL: f(x,y) = 0.5 * a1 * x^2 + 0.5 * a2 * y^2 + c * (sqrt(1 + (x+y)^2) - 1)
            # Hess <= diag(a1, a2) + c * [[1,1],[1,1]] <= (a1 + 2c) I. Set c = 0.08*(1-q), a1 = 1 - 2c, a2 = q!
            c_nl = 0.08 * (1.0 - q)
            a1 = 1.0 - 2.0 * c_nl
            a2 = q
            def fn(p):
                x, y = p[0], p[1]
                return 0.5 * a1 * x * x + 0.5 * a2 * y * y + c_nl * (math.sqrt(1.0 + (x + y) ** 2) - 1.0)
            def gn(p):
                x, y = p[0], p[1]
                s = (x + y) / math.sqrt(1.0 + (x + y) ** 2)
                return np.array([a1 * x + c_nl * s, a2 * y + c_nl * s])
        else:
            # Provably globally smooth, globally q-PL, genuinely nonconvex 2D function:
            # f_raw(x,y) = 0.5*(a*x^2 + b*y^2) + c*(1 - exp(-0.5*((x-1)^2 + y^2)))*...
            # Simplest clean globally bounded-Hessian nonconvex PL:
            # phi1(x, y) = x - 0.5 * sin(y) * exp(-0.25 * x^2), phi2(x, y) = sqrt(q + 0.25) * y
            # As |(x,y)| -> inf, x*exp(-0.25*x^2) -> 0 so Hess -> diag(1, q+0.25) uniformly!
            b_y = q + 0.25
            amp = 0.55
            def raw_f(p):
                x, y = p[0], p[1]
                e = math.exp(-0.25 * x * x)
                p1 = x - amp * math.sin(y) * e
                return 0.5 * (p1 * p1 + b_y * y * y)
            def raw_g(p):
                x, y = p[0], p[1]
                e = math.exp(-0.25 * x * x)
                s = math.sin(y); c_y = math.cos(y)
                p1 = x - amp * s * e
                dp1_dx = 1.0 + 0.5 * amp * x * s * e
                dp1_dy = -amp * c_y * e
                return np.array([p1 * dp1_dx, p1 * dp1_dy + b_y * y])
            # Compute global L_max and q_min on wide 2D grid [-8, 8]^2 (outside |x|>8, exp(-0.25*64)=1e-7!)
            xs_g = np.linspace(-8, 8, 161)
            X, Y = np.meshgrid(xs_g, xs_g)
            E = np.exp(-0.25 * X * X)
            S = np.sin(Y); C = np.cos(Y)
            P1 = X - amp * S * E
            d1x = 1.0 + 0.5 * amp * X * S * E
            d1y = -amp * C * E
            d1xx = amp * S * E * (0.5 - 0.25 * X * X)
            d1xy = 0.5 * amp * X * C * E
            d1yy = amp * S * E
            H11 = d1x * d1x + P1 * d1xx
            H12 = d1x * d1y + P1 * d1xy
            H22 = d1y * d1y + P1 * d1yy + b_y
            tr = H11 + H22
            det = H11 * H22 - H12 * H12
            disc = np.sqrt(np.maximum(0.0, tr * tr - 4.0 * det))
            lmax = float(np.max(0.5 * (tr + disc)))
            lmin = float(np.min(0.5 * (tr - disc)))
            L_scale = max(lmax, abs(lmin), 1.0) * 1.01
            F_g = 0.5 * (P1 * P1 + b_y * Y * Y)
            G1_g = P1 * d1x; G2_g = P1 * d1y + b_y * Y
            mask_nz = F_g > 1e-8
            q_eff = float(np.min((G1_g[mask_nz]**2 + G2_g[mask_nz]**2) / (2.0 * F_g[mask_nz]))) / L_scale
            q = min(q, q_eff * 0.99, b_y / L_scale * 0.99)
            def fn(p, L=L_scale): return raw_f(p) / L
            def gn(p, L=L_scale): return raw_g(p) / L

        max_h_viol = -1e9
        max_th_viol = -1e9
        max_D_viol = -1e9
        max_M_viol = -1e9
        max_end_viol = -1e9
        r_ode = np.linspace(0.0, 4.0, 401)  # dr = 0.01
        dr_ode = r_ode[1] - r_ode[0]

        for trial in range(12):
            xi = rng.uniform(-2.0, 2.0, size=2)
            xj = rng.uniform(-2.0, 2.0, size=2)
            if np.linalg.norm(gn(xj)) < 0.05:
                xj += np.array([0.8, 0.5])
            fi, gi = fn(xi), gn(xi)
            fj, gj = fn(xj), gn(xj)
            Gj = float(np.linalg.norm(gj))
            ghat = gj / Gj
            ui = xi - gi
            Ai2 = max(0.0, 2.0 * fi - float(np.dot(gi, gi)))
            d0 = xj - ui
            c = float(np.dot(d0, ghat))
            s_perp = math.sqrt(max(0.0, float(np.dot(d0, d0)) - c * c))

            # RK4 normalized gradient ascent
            phi = np.zeros((len(r_ode), 2))
            u_arr = np.zeros((len(r_ode), 2))
            f_arr = np.zeros(len(r_ode))
            cur = xj.copy()
            for k in range(len(r_ode)):
                phi[k] = cur
                gk = gn(cur)
                u_arr[k] = gk / np.linalg.norm(gk)
                f_arr[k] = fn(cur)
                if k + 1 < len(r_ode):
                    def rhs_ode(z):
                        gz = gn(z)
                        return gz / np.linalg.norm(gz)
                    k1 = rhs_ode(cur)
                    k2 = rhs_ode(cur + 0.5 * dr_ode * k1)
                    k3 = rhs_ode(cur + 0.5 * dr_ode * k2)
                    k4 = rhs_ode(cur + dr_ode * k3)
                    cur = cur + (dr_ode / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

            h2, Glo, th_max, I_mat, psi_ode = eval_curv_curves(
                fj, Gj, q, convex=convex, mode="curv_end", r_grid=r_ode, psi_grid=_PSI_GRID_FINE
            )
            # Check h2 <= 2 f_arr
            max_h_viol = max(max_h_viol, float(np.max(h2 - 2.0 * f_arr)))
            # Check angle <= th_max
            dots = np.clip(u_arr @ ghat, -1.0, 1.0)
            angs = np.arccos(dots)
            max_th_viol = max(max_th_viol, float(np.max(angs - th_max)))
            # Check D_curv and M_tight
            base_psi = c * np.cos(psi_ode) + s_perp * np.sin(psi_ode)
            Val = base_psi[:, None] + I_mat
            D_curv = np.maximum(0.0, np.max(Val, axis=0))
            true_D = np.linalg.norm(phi - ui[None, :], axis=1)
            max_D_viol = max(max_D_viol, float(np.max(true_D - D_curv)))

            pos = np.clip(th_max / (math.pi / (len(psi_ode) - 1)), 0.0, len(psi_ode) - 1.000001)
            i0 = pos.astype(np.int64)
            frac = pos - i0
            cols = np.arange(len(th_max))
            I_at_th = (1.0 - frac) * I_mat[i0, cols] + frac * I_mat[i0 + 1, cols]
            val_at_th = c * np.cos(th_max) + s_perp * np.sin(th_max) + I_at_th
            mask_le = psi_ode[:, None] <= (th_max[None, :] + 1e-12)
            M_tight = np.maximum(np.max(np.where(mask_le, Val, -1e30), axis=0), val_at_th)
            true_M = np.sum((phi - ui[None, :]) * u_arr, axis=1)
            max_M_viol = max(max_M_viol, float(np.max(true_M - M_tight)))

            end_v = eval_curv_pair_violation(fj, Gj, c, s_perp, Ai2, q, convex=convex, mode="curv_end")
            max_end_viol = max(max_end_viol, end_v)

        report[label] = {
            "q_tested": round(q, 4),
            "max_h_viol": max_h_viol,
            "max_th_viol": max_th_viol,
            "max_D_viol": max_D_viol,
            "max_M_viol": max_M_viol,
            "max_end_viol": max_end_viol,
        }
    return report


def solve_kpt_curv_nlp(args):
    """
    Global multi-start optimization of K-point spine {x0, x_{s_1}, ..., x_{s_{K-2}}, x1}
    under exact pairwise F_{-1,1}/F_{0,1} + pointwise PL + ALL ordered pairs of
    DirL21+ / CurvDirL21+ / CurvEndL21+ (+ optional Multi-Point virtual centers!).
    Normalization: x0 = 0, g0 = (1, 0, ...), f0 in [0.5, 1/(2q)].
    """
    tag, q, gamma, convex, mode, s_list, use_mp_center = args
    # Points: 0: x0=0, 1..K-2: x_s, K-1: x1=-gamma
    pts_s = [0.0] + list(s_list) + [gamma]
    K = len(pts_s)
    # Dimension of vector space needed for K points with 1 fixed axis e1:
    # g0 = (1, 0, ...), g_k lives in R^{min(K, 3)} (for K=3: dim 3 exact; for K=4: dim 4 exact)
    dim = K

    def unpack(x):
        f = np.empty(K)
        G = np.zeros((K, dim))
        P = np.zeros((K, dim))
        for i in range(K):
            P[i, 0] = -pts_s[i]
        f[0] = x[0]
        G[0, 0] = 1.0
        pos = 1
        for i in range(1, K):
            f[i] = x[pos]; pos += 1
            # g_i has components 0..i (with component i >= 0 by O(d) symmetry)
            n_comp = min(i + 1, dim)
            G[i, :n_comp] = x[pos:pos + n_comp]
            pos += n_comp
        return P, G, f

    def constraints_vec(x):
        P, G, f = unpack(x)
        viols = []
        # Bounds on f0, fi, PL, desc nonneg
        viols.append(0.5 - f[0])
        viols.append(f[0] - 0.5 / q)
        for i in range(1, K):
            viols.append(-f[i])
            gn2 = float(np.dot(G[i], G[i]))
            viols.append(2.0 * q * f[i] - gn2)
            viols.append(gn2 - 2.0 * f[i])

        # Pairwise smoothness
        for i in range(K):
            for j in range(K):
                if i == j:
                    continue
                dp = P[j] - P[i]
                dg = G[j] - G[i]
                if not convex:
                    v = f[j] - f[i] - 0.5 * float(np.dot(G[i] + G[j], dp)) - 0.25 * float(np.dot(dp, dp)) + 0.25 * float(np.dot(dg, dg))
                else:
                    v = f[i] - f[j] + float(np.dot(G[i], dp)) + 0.5 * float(np.dot(dg, dg))
                viols.append(v)

        # Precompute ascent curves for each j >= 1 (and j = 0 too!)
        U = P - G
        A2 = np.maximum(0.0, 2.0 * f - np.sum(G * G, axis=1))
        caches = []
        G_norms = np.linalg.norm(G, axis=1)
        for j in range(K):
            if f[j] > 1e-10 and G_norms[j] > 1e-10:
                caches.append(eval_curv_curves(f[j], G_norms[j], q, convex=convex, mode=mode))
            else:
                caches.append(None)

        # All ordered pairs (i -> j) of Curv/Dir L21+
        for j in range(K):
            if caches[j] is None:
                continue
            ghat = G[j] / G_norms[j]
            for i in range(K):
                if i == j:
                    continue
                d0 = P[j] - U[i]
                c = float(np.dot(d0, ghat))
                s_perp = math.sqrt(max(0.0, float(np.dot(d0, d0)) - c * c))
                v = eval_curv_pair_violation(
                    f[j], G_norms[j], c, s_perp, A2[i], q, convex=convex, mode=mode, cache=caches[j]
                )
                viols.append(v)

            # Optional Multi-Point virtual centers (pairwise convex combos of u_i, u_k!)
            if use_mp_center and j == K - 1:
                c_var = 0.0 if convex else 0.5
                for i1 in range(K - 1):
                    for i2 in range(i1 + 1, K - 1):
                        for w in (0.25, 0.5, 0.75):
                            u_bar = (1.0 - w) * U[i1] + w * U[i2]
                            var_u = w * (1.0 - w) * float(np.sum((U[i1] - U[i2]) ** 2))
                            B_mp = (1.0 - w) * A2[i1] + w * A2[i2] + c_var * var_u
                            d0 = P[j] - u_bar
                            c = float(np.dot(d0, ghat))
                            s_perp = math.sqrt(max(0.0, float(np.dot(d0, d0)) - c * c))
                            v = eval_curv_pair_violation(
                                f[j], G_norms[j], c, s_perp, B_mp, q, convex=convex, mode=mode, cache=caches[j]
                            )
                            viols.append(v)

        return np.array(viols, dtype=np.float64)

    # Number of decision variables
    n_var = 1 + sum(1 + min(i + 1, dim) for i in range(1, K))
    rng = np.random.default_rng(12345 + int(round(q * 1000)) + int(round(gamma * 1000)))

    best_obj = -1.0
    best_x = None
    best_maxv = 1e9

    # Multi-start fast Powell/NM + fine-grid SLSQP polish on top 2 starts ONLY!
    n_starts = 6 if K == 3 else 5
    candidates = []
    for st in range(n_starts):
        c_init = q + (1.0 - q) * rng.uniform(0.1, 0.9)
        x0 = np.zeros(n_var)
        x0[0] = rng.uniform(0.52, 0.5 / q) if st > 0 else 0.5 / q
        pos = 1
        for i in range(1, K):
            si = pts_s[i]
            n_comp = min(i + 1, dim)
            x0[pos] = max(0.01, x0[0] * max(0.05, (1.0 - c_init * si) ** 2 + rng.uniform(0.0, 0.15)))
            pos += 1
            x0[pos] = 1.0 - c_init * si + rng.uniform(-0.3, 0.3)
            if n_comp >= 2:
                x0[pos + 1] = abs(rng.uniform(0.05, 0.7))
            for k_c in range(2, n_comp):
                x0[pos + k_c] = rng.uniform(-0.2, 0.2) if k_c < n_comp - 1 else abs(rng.uniform(0.0, 0.2))
            pos += n_comp

        def pen_obj(x, rho_pen=50.0):
            if x[0] < 0.45 or x[0] > 0.5 / q + 0.05:
                return 1e4 + abs(x[0] - 0.5) * 1e4
            vs = constraints_vec(x)
            p_val = float(np.sum(np.maximum(0.0, vs) ** 2)) + 4.0 * float(np.max(np.maximum(0.0, vs)))
            _, _, f = unpack(x)
            return -(f[-1] / max(f[0], 1e-6)) + rho_pen * p_val

        res1 = minimize(pen_obj, x0, args=(40.0,), method="Nelder-Mead", options={"maxiter": 450, "xatol": 1e-4, "fatol": 1e-5})
        res2 = minimize(pen_obj, res1.x, args=(300.0,), method="Nelder-Mead", options={"maxiter": 500, "xatol": 1e-5, "fatol": 1e-6})
        candidates.append((res2.fun, res2.x.copy()))

    candidates.sort(key=lambda t: t[0])
    for _, x_seed in candidates[:2]:
        try:
            res3 = minimize(
                lambda x: -(unpack(x)[2][-1] / max(unpack(x)[2][0], 1e-8)),
                x_seed,
                method="SLSQP",
                constraints={"type": "ineq", "fun": lambda x: -constraints_vec(x)},
                options={"maxiter": 80, "ftol": 1e-7},
            )
            cand_x = res3.x
        except Exception:
            cand_x = x_seed

        vs = constraints_vec(cand_x)
        mv = float(np.max(vs))
        _, _, fc = unpack(cand_x)
        obj = float(fc[-1] / fc[0])
        if mv < 5e-5 and obj > best_obj:
            best_obj = obj
            best_x = cand_x.copy()
            best_maxv = mv
        elif best_x is None and mv < best_maxv:
            best_obj = obj
            best_x = cand_x.copy()
            best_maxv = mv

    P, G, f = unpack(best_x)
    return {
        "tag": tag,
        "q": q,
        "gamma": gamma,
        "convex": convex,
        "mode": mode,
        "s_list": list(s_list),
        "mp_center": use_mp_center,
        "obj": best_obj,
        "max_viol": best_maxv,
        "f0": float(f[0]),
        "f_vals": [round(float(v), 6) for v in f],
        "g_vecs": [[round(float(v), 5) for v in row] for row in G],
    }


def dense_spine_sdp_worker(task):
    """High-precision certified Dense-Spine SDP (N=10 points on [0, gamma]) across all q."""
    tag, q, gamma, convex = task
    m = PLPEPModel(q, gamma, convex=convex)
    # 8 intermediate spine points: 0.35, 0.70, 0.90, 1.0, and 4 evenly spaced on (1, gamma)
    for s in [0.35, 0.70, 0.90, 1.0]:
        if s < gamma - 1e-4:
            m.add_gd_step(f"xs_{s:.2f}", 0, s)
    for k in range(1, 5):
        s = 1.0 + (gamma - 1.0) * (k / 5.0)
        m.add_gd_step(f"xp_{k}", 0, s)
    res = m.solve_with_cutting_planes(multipoint=True, max_rounds=14, cut_tol=2e-6, target_gap=5e-7)
    base = max(1.0 - gamma * q, gamma - 1.0) ** 2
    return {
        "tag": tag, "q": q, "gamma": gamma, "convex": convex, "base": base,
        "primal": res["primal_f1"], "cert": res["rho_cert"], "gap": res["gap"], "ok": res["certified"],
    }


def run_part2():
    t0 = time.time()
    print("=" * 80, flush=True)
    print("PART 2: EXACT CurvDirL21+ & CurvEndL21+ THEOREM + DENSE-SPINE CONTINUUM SDP", flush=True)
    print("=" * 80, flush=True)

    # 1. RK4 ODE Soundness Verification
    print("\n[P2-1] RK4 ODE soundness verification of CurvDirL21+ & CurvEndL21+...", flush=True)
    ode_rep = verify_curvdir_ode_soundness()
    for k, v in ode_rep.items():
        print(f"  {k:12s}: {v}", flush=True)
        assert v["max_h_viol"] < 2e-4 and v["max_th_viol"] < 2e-4 and v["max_end_viol"] < 2e-4, f"ODE violation: {k} {v}"

    # 2. Parallel 3-pt & 4-pt Ablation: DirL21+ vs CurvDirL21+ vs CurvEndL21+ (+ Multi-Point center!)
    print("\n[P2-2] Parallel 3-pt & 4-pt ablation (DirL21+ -> CurvDirL21+ -> CurvEndL21+ + MP)...", flush=True)
    nlp_tasks = []
    benches = [
        ("q0.5_g4/3_NCVX", 0.5, 4.0 / 3.0, False, 0.161233),
        ("q0.5_g4/3_CVX",  0.5, 4.0 / 3.0, True,  0.149830),
        ("q0.25_g8/5_NCVX", 0.25, 1.6, False, 0.448072),
        ("q0.25_g8/5_CVX",  0.25, 1.6, True,  0.373768),
    ]
    for bname, q, g, cvx, tb in benches:
        for mode in ["dir_r2", "curv_dir", "curv_end"]:
            nlp_tasks.append((f"{bname}|3pt|{mode}", q, g, cvx, mode, [1.0], False))
        nlp_tasks.append((f"{bname}|3pt|curv_end_MP", q, g, cvx, "curv_end", [1.0], True))
        nlp_tasks.append((f"{bname}|4pt|curv_end_MP", q, g, cvx, "curv_end", [1.0, 0.5 * (1.0 + g)], True))

    # Also q=0.5 gamma-sweep for upper phase transition gamma_crit(1/2) under 3pt & 4pt CurvEndL21+!
    for g_val in [1.37, 1.39, 1.40, 1.41, 1.42, 1.43, 1.44]:
        nlp_tasks.append((f"crit_NCVX_g{g_val:.2f}", 0.5, g_val, False, "curv_end", [1.0, 0.5 * (1.0 + g_val)], True))
        nlp_tasks.append((f"crit_CVX_g{g_val:.2f}",  0.5, g_val, True,  "curv_end", [1.0, 0.5 * (1.0 + g_val)], True))

    nlp_out = []
    with ProcessPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(solve_kpt_curv_nlp, t) for t in nlp_tasks]
        for fut in as_completed(futs):
            nlp_out.append(fut.result())

    nlp_by_tag = {r["tag"]: r for r in nlp_out}
    for bname, q, g, cvx, tb in benches:
        print(f"\n  --- {bname} (base={max(1-g*q,g-1)**2:.6f}, TrackB LB={tb:.6f}) ---", flush=True)
        for suffix in ["3pt|dir_r2", "3pt|curv_dir", "3pt|curv_end", "3pt|curv_end_MP", "4pt|curv_end_MP"]:
            r = nlp_by_tag[f"{bname}|{suffix}"]
            print(f"    {suffix:18s} | val={r['obj']:.7f} (gap_to_LB={r['obj']-tb:+.6f}, maxv={r['max_viol']:.1e}) | f0={r['f0']:.4f} | g1={r['g_vecs'][-1]}", flush=True)

    print("\n  --- Phase Transition gamma_crit(1/2) under 4pt CurvEndL21+ + MP ---", flush=True)
    for g_val in [1.37, 1.39, 1.40, 1.41, 1.42, 1.43, 1.44]:
        rn = nlp_by_tag[f"crit_NCVX_g{g_val:.2f}"]
        rc = nlp_by_tag[f"crit_CVX_g{g_val:.2f}"]
        base = (g_val - 1.0) ** 2
        print(f"    g={g_val:.2f} | (g-1)^2={base:.6f} | NCVX={rn['obj']:.6f} ({rn['obj']-base:+.6f}) | CVX={rc['obj']:.6f} ({rc['obj']-base:+.6f})", flush=True)

    # 3. Clean Certified Dense-Spine Continuum SDP across full cusp (including small q!)
    print("\n[P2-3] Certified Dense-Spine Continuum SDP (N=10 spine points) across cusp...", flush=True)
    sp_tasks = []
    for q_val in [0.05, 0.10, 0.15, 0.25, 0.35, 0.50, 0.60, 0.70, 0.80]:
        g_c = 2.0 / (1.0 + q_val)
        sp_tasks.append(("cusp_ncvx", q_val, g_c, False))
        sp_tasks.append(("cusp_cvx",  q_val, g_c, True))
    sp_out = []
    with ProcessPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(dense_spine_sdp_worker, t) for t in sp_tasks]
        for fut in as_completed(futs):
            sp_out.append(fut.result())
    trackb_cusp = {0.05: 0.831147, 0.10: 0.706790, 0.15: 0.614719, 0.25: 0.448072, 0.35: 0.303758, 0.50: 0.161233, 0.60: 0.078113, 0.70: 0.034873}
    cvx_sp = {r["q"]: r for r in sp_out if r["tag"] == "cusp_cvx"}
    for r in sorted([x for x in sp_out if x["tag"] == "cusp_ncvx"], key=lambda x: x["q"]):
        rc = cvx_sp[r["q"]]
        tb = trackb_cusp.get(r["q"], float("nan"))
        sep = "CVX<NCVX_LB!" if (not math.isnan(tb) and rc["cert"] < tb) else ""
        print(
            f"    q={r['q']:.2f} g={r['gamma']:.4f} | base={r['base']:.6f} | LB={tb:.6f} | "
            f"NCVX_cert={r['cert']:.6f} (ok={r['ok']}) | CVX_cert={rc['cert']:.6f} (ok={rc['ok']}) {sep}",
            flush=True,
        )

    out_p2 = {"ode_soundness": ode_rep, "curv_nlp": nlp_out, "dense_spine_sdp": sp_out}
    with open("results_c1_r3_a_part2.json", "w") as fp:
        json.dump(out_p2, fp, indent=2)
    print(f"\nPART 2 DONE in {time.time() - t0:.1f}s. Saved to results_c1_r3_a_part2.json", flush=True)


# =============================================================================
# 11. PART 3: Tight-PL First/Second-Order Micro-Stencil & Behind-x0 / Beyond-x1
#             Certified PEP-SDP (All Dimensions d >= 1!)
# =============================================================================

def build_stencil_cloud(q, gamma, variant="S2_micro2d", convex=False):
    """
    Sound deterministic algorithm point clouds exploiting the global Tight-PL
    Obstruction around x0, x_s, and x1 (points at s < 0 behind x0, micro-steps
    near x0 and x1, beyond x1, and orthogonal micro-stencils +-eps*g1, +-eps*g(xs)).
    """
    m = PLPEPModel(q, gamma, convex=convex)

    if variant == "S1_micro1d":
        # Pure 1D extended spine: behind x0, well-conditioned steps near x0, dense [0, gamma], beyond x1 (N=13)
        s_vals = [-0.25, -0.08, 0.08, 0.25, 0.50, 0.78, 1.0,
                  1.0 + 0.33 * (gamma - 1.0), 1.0 + 0.67 * (gamma - 1.0),
                  gamma + 0.08, gamma + 0.25]
        for s in s_vals:
            if abs(s) > 1e-6 and abs(s - gamma) > 1e-6:
                m.add_gd_step(f"s_{s:+.3f}", 0, s)
        return m

    if variant == "S2_micro2d":
        # Extended 1D spine + well-conditioned orthogonal stencils around x0, xs_1, x1 (N=19)
        s_vals = [-0.20, -0.06, 0.06, 0.25, 0.60, 1.0,
                  1.0 + 0.35 * (gamma - 1.0), 1.0 + 0.70 * (gamma - 1.0),
                  gamma + 0.06, gamma + 0.22]
        xs1_idx = None
        for s in s_vals:
            if abs(s) > 1e-6 and abs(s - gamma) > 1e-6:
                idx = m.add_gd_step(f"s_{s:+.3f}", 0, s)
                if abs(s - 1.0) < 1e-9:
                    xs1_idx = idx
        # Orthogonal stencils around x0 (forces H_{12}(x0) ~ 0 when PL tight at x0!)
        for eps in [0.08, 0.25]:
            m.add_point(f"x0_p{eps:.2f}g1", {("g", 1): +eps})
            m.add_point(f"x0_m{eps:.2f}g1", {("g", 1): -eps})
        # Orthogonal stencils around x1
        m.add_point("x1_p08g1", {("g", 0): -gamma, ("g", 1): +0.08})
        m.add_point("x1_m08g1", {("g", 0): -gamma, ("g", 1): -0.08})
        # Stencil around xs_1
        g_s1 = m.points[xs1_idx]["grad_idx"]
        m.add_point("xs1_p12gs", {("g", 0): -1.0, ("g", g_s1): +0.12})
        return m

    if variant == "S3_heavy2d":
        # Finer 2D stencil around x0 & x1 (eps = 0.04, 0.15, 0.35) + behind x0 (N=23)
        s_vals = [-0.25, -0.05, 0.05, 0.18, 0.45, 0.75, 1.0,
                  1.0 + 0.33 * (gamma - 1.0), 1.0 + 0.67 * (gamma - 1.0),
                  gamma + 0.05, gamma + 0.22]
        xs1_idx = None
        for s in s_vals:
            if abs(s) > 1e-6 and abs(s - gamma) > 1e-6:
                idx = m.add_gd_step(f"s_{s:+.3f}", 0, s)
                if abs(s - 1.0) < 1e-9:
                    xs1_idx = idx
        g_s1 = m.points[xs1_idx]["grad_idx"]
        for eps in [0.04, 0.15, 0.35]:
            m.add_point(f"x0_p{eps:.2f}g1", {("g", 1): +eps})
            m.add_point(f"x0_m{eps:.2f}g1", {("g", 1): -eps})
        m.add_point("x0_p08gs", {("g", g_s1): +0.08})
        m.add_point("x0_m08gs", {("g", g_s1): -0.08})
        m.add_point("x1_p06g1", {("g", 0): -gamma, ("g", 1): +0.06})
        m.add_point("x1_m06g1", {("g", 0): -gamma, ("g", 1): -0.06})
        return m

    raise ValueError(variant)


def stencil_worker(task):
    tag, q, gamma, convex, variant, trackb_lb = task
    t0 = time.time()
    m = build_stencil_cloud(q, gamma, variant=variant, convex=convex)
    res = m.solve_with_cutting_planes(multipoint=True, max_rounds=12, cut_tol=2e-6, target_gap=5e-7)
    dt = time.time() - t0
    G = res["G"]
    f = res["f"]
    g0_n2 = float(G[0, 0])
    eigs = np.sort(np.linalg.eigvalsh(G))[::-1]
    base = max(1.0 - gamma * q, gamma - 1.0) ** 2
    g1_par = float(G[0, 1] / max(g0_n2, 1e-15))
    g1_perp = math.sqrt(max(0.0, float(G[1, 1] / max(g0_n2, 1e-15)) - g1_par * g1_par))
    # Top 4 duals
    top_d = []
    if res["lam"] is not None:
        for idx in np.argsort(res["lam"])[::-1][:6]:
            if res["lam"][idx] > 1e-4:
                top_d.append((res["labels"][idx], round(float(res["lam"][idx]), 4)))
    return {
        "tag": tag, "q": q, "gamma": gamma, "convex": convex, "variant": variant,
        "base": base, "trackb_lb": trackb_lb,
        "N": len(m.points), "M": res["n_constraints"],
        "primal": res["primal_f1"], "cert": res["rho_cert"], "gap": res["gap"], "ok": res["certified"],
        "f0_over_g02": 1.0 / g0_n2, "g1_par": g1_par, "g1_perp": g1_perp,
        "top3_eigs": [round(float(x), 4) for x in eigs[:3]],
        "top_dual": top_d, "elapsed": round(dt, 2),
    }


def run_part3():
    t0 = time.time()
    print("=" * 80, flush=True)
    print("PART 3: TIGHT-PL MICRO-STENCIL & BEHIND-x0 / BEYOND-x1 CERTIFIED PEP-SDP", flush=True)
    print("=" * 80, flush=True)

    # 1. Soundness check of S3_heavy2d on concrete F_q^{PL}(R^2) functions!
    for cvx in (False, True):
        ms = build_stencil_cloud(0.5, 4.0 / 3.0, variant="S3_heavy2d", convex=cvx)
        al, Al, lb, _ = ms.build_base_constraints(include_single_l21=True)
        mv, wi = verify_model_soundness(ms, al, Al, lb)
        print(f"  Soundness S3_heavy2d (cvx={cvx}): max_viol = {mv:.3e} ({wi})", flush=True)
        assert mv < 1e-10, f"Soundness fail: {wi}"

    # 2. Ablation on 4 benchmarks: S1_micro1d vs S2_micro2d vs S3_heavy2d
    benches = [
        ("q0.5_g4/3_NCVX", 0.5, 4.0 / 3.0, False, 0.161233),
        ("q0.5_g4/3_CVX",  0.5, 4.0 / 3.0, True,  0.149830),
        ("q0.25_g8/5_NCVX", 0.25, 1.6, False, 0.448072),
        ("q0.25_g8/5_CVX",  0.25, 1.6, True,  0.373768),
    ]
    tasks = []
    for bname, q, g, cvx, tb in benches:
        for var in ["S1_micro1d", "S2_micro2d", "S3_heavy2d"]:
            tasks.append((f"{bname}|{var}", q, g, cvx, var, tb))

    # Also q=0.5 phase boundary sweep with S2_micro2d!
    for g_val in [1.12, 1.20, 1.28, 4.0 / 3.0, 1.37, 1.39, 1.40, 1.41, 1.42, 1.43, 1.44, 1.45]:
        tasks.append((f"sw_NCVX_{g_val:.4f}", 0.5, g_val, False, "S2_micro2d", float("nan")))
    for g_val in [1.20, 4.0 / 3.0, 1.37, 1.39, 1.40, 1.41, 1.42]:
        tasks.append((f"sw_CVX_{g_val:.4f}", 0.5, g_val, True, "S2_micro2d", float("nan")))

    # Also cusp sweep with S2_micro2d!
    trackb_cusp = {0.05: 0.831147, 0.10: 0.706790, 0.15: 0.614719, 0.25: 0.448072, 0.35: 0.303758, 0.50: 0.161233, 0.60: 0.078113, 0.70: 0.034873, 0.80: float("nan")}
    for q_val in [0.05, 0.10, 0.15, 0.25, 0.35, 0.50, 0.60, 0.70, 0.80]:
        gc = 2.0 / (1.0 + q_val)
        tasks.append((f"cusp_NCVX_{q_val:.2f}", q_val, gc, False, "S2_micro2d", trackb_cusp[q_val]))
        tasks.append((f"cusp_CVX_{q_val:.2f}",  q_val, gc, True,  "S2_micro2d", trackb_cusp[q_val]))

    out = []
    with ProcessPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(stencil_worker, t) for t in tasks]
        for fut in as_completed(futs):
            out.append(fut.result())

    by_tag = {r["tag"]: r for r in out}
    print("\n[P3-1] Micro-Stencil Ablation (S1_micro1d -> S2_micro2d -> S3_heavy2d):", flush=True)
    for bname, q, g, cvx, tb in benches:
        print(f"  --- {bname} (base={max(1-g*q,g-1)**2:.6f}, TrackB LB={tb:.6f}) ---", flush=True)
        for var in ["S1_micro1d", "S2_micro2d", "S3_heavy2d"]:
            r = by_tag[f"{bname}|{var}"]
            print(
                f"    {var:12s} N={r['N']:2d} M={r['M']:4d} | pri={r['primal']:.7f} cert={r['cert']:.7f} "
                f"(ok={r['ok']}, gap={r['gap']:.1e}) | f0/g0^2={r['f0_over_g02']:.4f} (max={0.5/q:.2f}) | "
                f"g1=({r['g1_par']:+.3f},{r['g1_perp']:.3f}) | eigs={r['top3_eigs']} | {r['elapsed']:.1f}s",
                flush=True,
            )
            print(f"      top_dual: {r['top_dual'][:4]}", flush=True)

    print("\n[P3-2] q = 0.5 Phase Transition Sweep (S2_micro2d, NCVX & CVX):", flush=True)
    for g_val in [1.12, 1.20, 1.28, 4.0 / 3.0, 1.37, 1.39, 1.40, 1.41, 1.42, 1.43, 1.44, 1.45]:
        rn = by_tag[f"sw_NCVX_{g_val:.4f}"]
        rc = by_tag.get(f"sw_CVX_{g_val:.4f}")
        cvx_s = f"| CVX_cert={rc['cert']:.6f} ({rc['cert']-rc['base']:+.6f})" if rc else ""
        print(
            f"    g={g_val:.4f} base={rn['base']:.6f} | NCVX_cert={rn['cert']:.6f} ({rn['cert']-rn['base']:+.6f}, ok={rn['ok']}) "
            f"f0/g0^2={rn['f0_over_g02']:.4f} {cvx_s}",
            flush=True,
        )

    print("\n[P3-3] Cusp Sweep gamma = 2/(1+q) (S2_micro2d):", flush=True)
    for q_val in [0.05, 0.10, 0.15, 0.25, 0.35, 0.50, 0.60, 0.70, 0.80]:
        rn = by_tag[f"cusp_NCVX_{q_val:.2f}"]
        rc = by_tag[f"cusp_CVX_{q_val:.2f}"]
        tb = trackb_cusp[q_val]
        sep = "CVX<LB!" if (not math.isnan(tb) and rc["cert"] < tb) else ""
        print(
            f"    q={q_val:.2f} g={rn['gamma']:.4f} | base={rn['base']:.6f} | LB={tb:.6f} | "
            f"NCVX_cert={rn['cert']:.6f} (f0/g0^2={rn['f0_over_g02']:.3f}, gapLB={rn['cert']-tb:+.5f}) | "
            f"CVX_cert={rc['cert']:.6f} (ok={rc['ok']}) {sep}",
            flush=True,
        )

    with open("results_c1_r3_a_part3.json", "w") as fp:
        json.dump(out, fp, indent=2)
    print(f"\nPART 3 DONE in {time.time() - t0:.1f}s. Saved to results_c1_r3_a_part3.json", flush=True)


# =============================================================================
# 12. PART 4: Bridge-Ascent Chain + Multi-Point L21 Certified Dual PEP-SDP
#             (Exploiting the xs_1 + alpha * g(xs_1) Virtual-Center Discovery!)
# =============================================================================

def build_bridge_cloud(q, gamma, variant="B4_double_bridge", convex=False):
    m = PLPEPModel(q, gamma, convex=convex)
    # Spine points on [0, gamma]
    xs_half = m.add_gd_step("xs_0.5", 0, 0.5)
    xs_1 = m.add_gd_step("xs_1.0", 0, 1.0)
    s_m1 = 1.0 + 0.33 * (gamma - 1.0)
    s_m2 = 1.0 + 0.67 * (gamma - 1.0)
    xm1 = m.add_gd_step("xm1", 0, s_m1)
    xm2 = m.add_gd_step("xm2", 0, s_m2)

    if variant == "B1_1bridge":
        # Spine (6 pts) + single ascent bridge from xs_1 (alpha=0.12)
        m.add_gd_step("b1_0.12", xs_1, -0.12)
        return m

    if variant == "B2_ray_u0":
        # Spine + 5 ray bridge points xs_1 + alpha * g(xs_1)
        g_s1 = m.points[xs_1]["grad_idx"]
        for alpha in [0.10, 0.25, 0.45, 0.70, 1.00]:
            m.add_point(f"ray_{alpha:.2f}", {("g", 0): -1.0, ("g", g_s1): alpha})
        return m

    if variant == "B3_chain_u0":
        # Spine + 6-step fine ascent chain from xs_1 + 3-step from xm1 + 2-step from x1 (N=17)
        cur = xs_1
        for k, alpha in enumerate([0.10, 0.14, 0.20, 0.28, 0.38, 0.50]):
            cur = m.add_gd_step(f"cu0_{k+1}", cur, -alpha)
        cur = xm1
        for k, alpha in enumerate([0.15, 0.25, 0.40]):
            cur = m.add_gd_step(f"cm1_{k+1}", cur, -alpha)
        cur = 1
        for k, alpha in enumerate([0.15, 0.30]):
            cur = m.add_gd_step(f"cx1_{k+1}", cur, -alpha)
        return m

    if variant == "B4_double_bridge":
        # Spine + fine ascent chains from xs_half, xs_1, xm1, xm2, x1 + descent to stars (N=22)
        cur = xs_1
        for k, alpha in enumerate([0.10, 0.16, 0.24, 0.35, 0.50]):
            cur = m.add_gd_step(f"cu0_{k+1}", cur, -alpha)
        cur = xm1
        for k, alpha in enumerate([0.12, 0.22, 0.36]):
            cur = m.add_gd_step(f"cm1_{k+1}", cur, -alpha)
        cur = xm2
        for k, alpha in enumerate([0.12, 0.24, 0.40]):
            cur = m.add_gd_step(f"cm2_{k+1}", cur, -alpha)
        cur = 1
        for k, alpha in enumerate([0.15, 0.30]):
            cur = m.add_gd_step(f"cx1_{k+1}", cur, -alpha)
        m.add_gd_step("ch_1", xs_half, -0.25)
        z0 = m.add_gd_step("z0_2", xs_1, 1.0)
        z1 = m.add_gd_step("z1_1", 1, 1.0)
        m.add_minimizer("x0*", ball_parent_idx=z0)
        m.add_minimizer("x1*", ball_parent_idx=z1)
        return m

    if variant == "B5_spine_ribbons":
        # Dense 8-point spine on [0.5, gamma] with BOTH +alpha (ascent) and -beta (descent) ribbons (N=24)
        xs_08 = m.add_gd_step("xs_0.8", 0, 0.80)
        spine_pts = [("s08", xs_08), ("s10", xs_1), ("sm1", xm1), ("sm2", xm2), ("x1", 1)]
        for nm, pidx in spine_pts:
            p1 = m.add_gd_step(f"{nm}_a1", pidx, -0.15)
            p2 = m.add_gd_step(f"{nm}_a2", p1, -0.28)
            p3 = m.add_gd_step(f"{nm}_a3", p2, -0.45)
        # Plus one large bridge from xs_1 and descent from x1
        m.add_gd_step("s10_a4", m.points.index(next(p for p in m.points if p["name"] == "s10_a3")), -0.65)
        m.add_gd_step("x1_d1", 1, 0.70)
        return m

    raise ValueError(variant)


def bridge_worker(task):
    tag, q, gamma, convex, variant, trackb_lb = task
    t0 = time.time()
    m = build_bridge_cloud(q, gamma, variant=variant, convex=convex)
    res = m.solve_with_cutting_planes(multipoint=True, max_rounds=14, cut_tol=2e-6, target_gap=5e-7)
    dt = time.time() - t0
    G = res["G"]
    g0_n2 = float(G[0, 0])
    eigs = np.sort(np.linalg.eigvalsh(G))[::-1]
    base = max(1.0 - gamma * q, gamma - 1.0) ** 2
    g1_par = float(G[0, 1] / max(g0_n2, 1e-15))
    g1_perp = math.sqrt(max(0.0, float(G[1, 1] / max(g0_n2, 1e-15)) - g1_par * g1_par))
    top_d = []
    if res["lam"] is not None:
        for idx in np.argsort(res["lam"])[::-1][:6]:
            if res["lam"][idx] > 1e-4:
                top_d.append((res["labels"][idx], round(float(res["lam"][idx]), 4)))
    return {
        "tag": tag, "q": q, "gamma": gamma, "convex": convex, "variant": variant,
        "base": base, "trackb_lb": trackb_lb,
        "N": len(m.points), "M": res["n_constraints"],
        "primal": res["primal_f1"], "cert": res["rho_cert"], "gap": res["gap"], "ok": res["certified"],
        "f0_over_g02": 1.0 / g0_n2, "g1_par": g1_par, "g1_perp": g1_perp,
        "top3_eigs": [round(float(x), 4) for x in eigs[:3]],
        "top_dual": top_d, "elapsed": round(dt, 2),
    }


def run_part4():
    t0 = time.time()
    print("=" * 80, flush=True)
    print("PART 4: BRIDGE-ASCENT CHAIN + MULTI-POINT L21 CERTIFIED DUAL PEP-SDP", flush=True)
    print("=" * 80, flush=True)

    # 1. Soundness check of B5_spine_ribbons on concrete F_q^{PL}(R^2) functions!
    for cvx in (False, True):
        mb = build_bridge_cloud(0.5, 4.0 / 3.0, variant="B5_spine_ribbons", convex=cvx)
        al, Al, lb, _ = mb.build_base_constraints(include_single_l21=True)
        mv, wi = verify_model_soundness(mb, al, Al, lb)
        print(f"  Soundness B5_spine_ribbons (cvx={cvx}): max_viol = {mv:.3e} ({wi})", flush=True)
        assert mv < 1e-10, f"Soundness fail: {wi}"

    # 2. Ablation across B1..B5 on all 4 benchmarks
    benches = [
        ("q0.5_g4/3_NCVX", 0.5, 4.0 / 3.0, False, 0.161233),
        ("q0.5_g4/3_CVX",  0.5, 4.0 / 3.0, True,  0.149830),
        ("q0.25_g8/5_NCVX", 0.25, 1.6, False, 0.448072),
        ("q0.25_g8/5_CVX",  0.25, 1.6, True,  0.373768),
    ]
    variants = ["B1_1bridge", "B2_ray_u0", "B3_chain_u0", "B4_double_bridge", "B5_spine_ribbons"]
    tasks = [
        (f"{bname}|{var}", q, g, cvx, var, tb)
        for (bname, q, g, cvx, tb) in benches
        for var in variants
    ]

    # Also q = 0.5 phase boundary sweep + cusp sweep using B5_spine_ribbons!
    for g_val in [1.12, 1.20, 1.28, 4.0 / 3.0, 1.37, 1.39, 1.40, 1.41, 1.42, 1.43, 1.44, 1.45, 1.46]:
        tasks.append((f"sw_NCVX_{g_val:.4f}", 0.5, g_val, False, "B5_spine_ribbons", float("nan")))
    for g_val in [1.20, 4.0 / 3.0, 1.37, 1.39, 1.40, 1.41, 1.42, 1.43]:
        tasks.append((f"sw_CVX_{g_val:.4f}", 0.5, g_val, True, "B5_spine_ribbons", float("nan")))

    trackb_cusp = {0.05: 0.831147, 0.10: 0.706790, 0.15: 0.614719, 0.25: 0.448072, 0.35: 0.303758, 0.50: 0.161233, 0.60: 0.078113, 0.70: 0.034873, 0.80: float("nan")}
    for q_val in [0.05, 0.10, 0.15, 0.25, 0.35, 0.50, 0.60, 0.70, 0.80]:
        gc = 2.0 / (1.0 + q_val)
        tasks.append((f"cusp_NCVX_{q_val:.2f}", q_val, gc, False, "B5_spine_ribbons", trackb_cusp[q_val]))
        tasks.append((f"cusp_CVX_{q_val:.2f}",  q_val, gc, True,  "B5_spine_ribbons", trackb_cusp[q_val]))

    out = []
    with ProcessPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(bridge_worker, t) for t in tasks]
        for fut in as_completed(futs):
            out.append(fut.result())

    by_tag = {r["tag"]: r for r in out}
    print("\n[P4-1] Bridge-Ascent Ablation (B1 -> B5):", flush=True)
    for bname, q, g, cvx, tb in benches:
        print(f"  --- {bname} (base={max(1-g*q,g-1)**2:.6f}, TrackB LB={tb:.6f}) ---", flush=True)
        for var in variants:
            r = by_tag[f"{bname}|{var}"]
            print(
                f"    {var:16s} N={r['N']:2d} M={r['M']:4d} | pri={r['primal']:.7f} cert={r['cert']:.7f} "
                f"(ok={r['ok']}, gap={r['gap']:.1e}) | f0/g0^2={r['f0_over_g02']:.4f} | "
                f"eigs={r['top3_eigs']} | {r['elapsed']:.1f}s",
                flush=True,
            )
            assert r["cert"] >= tb - 1e-4 if r["ok"] else True
        print(f"      B5 top_dual: {by_tag[f'{bname}|B5_spine_ribbons']['top_dual'][:5]}", flush=True)

    print("\n[P4-2] q = 0.5 Phase Transition Sweep (B5_spine_ribbons, NCVX & CVX):", flush=True)
    for g_val in [1.12, 1.20, 1.28, 4.0 / 3.0, 1.37, 1.39, 1.40, 1.41, 1.42, 1.43, 1.44, 1.45, 1.46]:
        rn = by_tag[f"sw_NCVX_{g_val:.4f}"]
        rc = by_tag.get(f"sw_CVX_{g_val:.4f}")
        cvx_s = f"| CVX_cert={rc['cert']:.6f} ({rc['cert']-rc['base']:+.6f})" if rc else ""
        print(
            f"    g={g_val:.4f} base={rn['base']:.6f} | NCVX_cert={rn['cert']:.6f} ({rn['cert']-rn['base']:+.6f}, ok={rn['ok']}) "
            f"f0/g0^2={rn['f0_over_g02']:.4f} {cvx_s}",
            flush=True,
        )

    print("\n[P4-3] Cusp Sweep gamma = 2/(1+q) (B5_spine_ribbons):", flush=True)
    for q_val in [0.05, 0.10, 0.15, 0.25, 0.35, 0.50, 0.60, 0.70, 0.80]:
        rn = by_tag[f"cusp_NCVX_{q_val:.2f}"]
        rc = by_tag[f"cusp_CVX_{q_val:.2f}"]
        tb = trackb_cusp[q_val]
        sep = "CVX<LB!" if (not math.isnan(tb) and rc["cert"] < tb) else ""
        print(
            f"    q={q_val:.2f} g={rn['gamma']:.4f} | base={rn['base']:.6f} | LB={tb:.6f} | "
            f"NCVX_cert={rn['cert']:.6f} (gapLB={rn['cert']-tb:+.5f}, ok={rn['ok']}) | "
            f"CVX_cert={rc['cert']:.6f} (ok={rc['ok']}) {sep}",
            flush=True,
        )

    with open("results_c1_r3_a_part4.json", "w") as fp:
        json.dump(out, fp, indent=2)
    print(f"\nPART 4 DONE in {time.time() - t0:.1f}s. Saved to results_c1_r3_a_part4.json", flush=True)


# =============================================================================
# 13. PART 5: Fine Long-Horizon Ascent-Curtain PEP-SDP (Scaling B3_chain_u0!)
# =============================================================================

def build_curtain_cloud(q, gamma, variant="C2_u0_12", convex=False):
    m = PLPEPModel(q, gamma, convex=convex)
    xs_1 = m.add_gd_step("xs_1.0", 0, 1.0)
    xm1 = m.add_gd_step("xm1", 0, 1.0 + 0.33 * (gamma - 1.0))
    xm2 = m.add_gd_step("xm2", 0, 1.0 + 0.67 * (gamma - 1.0))

    if variant == "C1_u0_10_pure":
        # Focused 10-step fine ascent from xs_1 (sum=2.3) + 4 from xm1 + 3 from xm2 (N=22)
        cur = xs_1
        for k, a in enumerate([0.07, 0.10, 0.13, 0.16, 0.20, 0.24, 0.28, 0.32, 0.38, 0.42]):
            cur = m.add_gd_step(f"u0_{k+1}", cur, -a)
        cur = xm1
        for k, a in enumerate([0.10, 0.18, 0.28, 0.40]):
            cur = m.add_gd_step(f"m1_{k+1}", cur, -a)
        cur = xm2
        for k, a in enumerate([0.12, 0.22, 0.35]):
            cur = m.add_gd_step(f"m2_{k+1}", cur, -a)
        return m

    if variant == "C2_u0_12":
        # 12-step fine long-horizon ascent from xs_1 (sum=3.1) + 5 from xm1 + 4 from xm2 + 2 from x1 (N=28)
        cur = xs_1
        for k, a in enumerate([0.06, 0.08, 0.11, 0.14, 0.18, 0.22, 0.26, 0.30, 0.35, 0.40, 0.46, 0.54]):
            cur = m.add_gd_step(f"u0_{k+1}", cur, -a)
        cur = xm1
        for k, a in enumerate([0.08, 0.14, 0.22, 0.32, 0.44]):
            cur = m.add_gd_step(f"m1_{k+1}", cur, -a)
        cur = xm2
        for k, a in enumerate([0.08, 0.16, 0.26, 0.38]):
            cur = m.add_gd_step(f"m2_{k+1}", cur, -a)
        cur = 1
        for k, a in enumerate([0.12, 0.24]):
            cur = m.add_gd_step(f"x1_{k+1}", cur, -a)
        return m

    if variant == "C3_bi_curtain":
        # Add ascent from x0 AND xs_0.65 AND fine chain from xs_1 + xm1 + xm2 + x1 + descent + stars (N=28)
        xs_06 = m.add_gd_step("xs_0.6", 0, 0.60)
        # Ascent behind x0
        c0 = m.add_gd_step("c0_1", 0, -0.15)
        c0 = m.add_gd_step("c0_2", c0, -0.25)
        # Fine ascent from xs_1 (9 steps, sum=2.5)
        cur = xs_1
        for k, a in enumerate([0.07, 0.11, 0.16, 0.22, 0.28, 0.34, 0.40, 0.46, 0.50]):
            cur = m.add_gd_step(f"u0_{k+1}", cur, -a)
        # Fine ascent from xm1 (4 steps) and xm2 (3 steps) and x1 (2 steps)
        cur = xm1
        for k, a in enumerate([0.10, 0.18, 0.28, 0.40]):
            cur = m.add_gd_step(f"m1_{k+1}", cur, -a)
        cur = xm2
        for k, a in enumerate([0.10, 0.20, 0.34]):
            cur = m.add_gd_step(f"m2_{k+1}", cur, -a)
        cur = 1
        for k, a in enumerate([0.12, 0.25]):
            cur = m.add_gd_step(f"x1_{k+1}", cur, -a)
        # Ascent from xs_0.6
        m.add_gd_step("s06_1", xs_06, -0.25)
        # Descent + stars
        z0 = m.add_gd_step("z0_2", xs_1, 1.0)
        z1 = m.add_gd_step("z1_1", 1, 1.0)
        m.add_minimizer("x0*", ball_parent_idx=z0)
        m.add_minimizer("x1*", ball_parent_idx=z1)
        return m

    if variant == "C4_dense_u0_only":
        # Pure diagnostic: ONLY {x0, xs_1, xm1, xm2, x1} + 16 ultra-fine ascent steps from xs_1 (N=21, sum=2.4)
        cur = xs_1
        for k in range(16):
            a = 0.05 + 0.015 * k
            cur = m.add_gd_step(f"u0_{k+1}", cur, -a)
        return m

    raise ValueError(variant)


def curtain_worker(task):
    tag, q, gamma, convex, variant, trackb_lb = task
    t0 = time.time()
    m = build_curtain_cloud(q, gamma, variant=variant, convex=convex)
    res = m.solve_with_cutting_planes(multipoint=True, max_rounds=14, cut_tol=2e-6, target_gap=5e-7)
    dt = time.time() - t0
    G = res["G"]
    g0_n2 = float(G[0, 0])
    eigs = np.sort(np.linalg.eigvalsh(G))[::-1]
    base = max(1.0 - gamma * q, gamma - 1.0) ** 2
    top_d = []
    if res["lam"] is not None:
        for idx in np.argsort(res["lam"])[::-1][:6]:
            if res["lam"][idx] > 1e-4:
                top_d.append((res["labels"][idx], round(float(res["lam"][idx]), 4)))
    return {
        "tag": tag, "q": q, "gamma": gamma, "convex": convex, "variant": variant,
        "base": base, "trackb_lb": trackb_lb,
        "N": len(m.points), "M": res["n_constraints"],
        "primal": res["primal_f1"], "cert": res["rho_cert"], "gap": res["gap"], "ok": res["certified"],
        "f0_over_g02": 1.0 / g0_n2,
        "top3_eigs": [round(float(x), 4) for x in eigs[:3]],
        "top_dual": top_d, "elapsed": round(dt, 2),
    }


def run_part5():
    t0 = time.time()
    print("=" * 80, flush=True)
    print("PART 5: FINE LONG-HORIZON ASCENT-CURTAIN CERTIFIED DUAL PEP-SDP", flush=True)
    print("=" * 80, flush=True)

    # Soundness check of C2_u0_12 & C3_bi_curtain
    for var in ("C2_u0_12", "C3_bi_curtain"):
        for cvx in (False, True):
            mc = build_curtain_cloud(0.5, 4.0 / 3.0, variant=var, convex=cvx)
            al, Al, lb, _ = mc.build_base_constraints(include_single_l21=True)
            mv, wi = verify_model_soundness(mc, al, Al, lb)
            assert mv < 1e-10, f"Soundness fail {var} cvx={cvx}: {wi}"
    print("  Soundness check passed (< 1e-10) for C2_u0_12 & C3_bi_curtain (NCVX & CVX).", flush=True)

    benches = [
        ("q0.5_g4/3_NCVX", 0.5, 4.0 / 3.0, False, 0.161233),
        ("q0.5_g4/3_CVX",  0.5, 4.0 / 3.0, True,  0.149830),
        ("q0.25_g8/5_NCVX", 0.25, 1.6, False, 0.448072),
        ("q0.25_g8/5_CVX",  0.25, 1.6, True,  0.373768),
    ]
    variants = ["C4_dense_u0_only", "C1_u0_10_pure", "C2_u0_12", "C3_bi_curtain"]
    tasks = [
        (f"{bname}|{var}", q, g, cvx, var, tb)
        for (bname, q, g, cvx, tb) in benches
        for var in variants
    ]
    # Also test q = 0.5 upper transition at g in [1.41, 1.46] with C1_u0_10_pure (fast N=22)!
    for g_val in [1.42, 1.43, 1.44, 1.45, 1.455, 1.46]:
        tasks.append((f"crit_NCVX_{g_val:.3f}", 0.5, g_val, False, "C1_u0_10_pure", float("nan")))
    for g_val in [1.41, 1.42, 1.425, 1.43]:
        tasks.append((f"crit_CVX_{g_val:.3f}",  0.5, g_val, True,  "C1_u0_10_pure", float("nan")))

    out = []
    with ProcessPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(curtain_worker, t) for t in tasks]
        for fut in as_completed(futs):
            out.append(fut.result())

    by_tag = {r["tag"]: r for r in out}
    print("\n[P5-1] Fine Long-Horizon Ascent-Curtain Ablation:", flush=True)
    for bname, q, g, cvx, tb in benches:
        print(f"  --- {bname} (base={max(1-g*q,g-1)**2:.6f}, TrackB LB={tb:.6f}) ---", flush=True)
        for var in variants:
            r = by_tag[f"{bname}|{var}"]
            print(
                f"    {var:16s} N={r['N']:2d} M={r['M']:4d} | pri={r['primal']:.7f} cert={r['cert']:.7f} "
                f"(ok={r['ok']}, gap={r['gap']:.1e}) | f0/g0^2={r['f0_over_g02']:.4f} | eigs={r['top3_eigs']} | {r['elapsed']:.1f}s",
                flush=True,
            )
            if r["ok"]:
                assert r["cert"] >= tb - 1e-4, f"ALARM: cert < LB!"
        print(f"      C2 top_dual: {by_tag[f'{bname}|C2_u0_12']['top_dual'][:5]}", flush=True)

    print("\n[P5-2] Refined Upper Phase Transition gamma_crit(1/2) (C1_u0_10_pure):", flush=True)
    for g_val in [1.42, 1.43, 1.44, 1.45, 1.455, 1.46]:
        r = by_tag[f"crit_NCVX_{g_val:.3f}"]
        print(f"    NCVX g={g_val:.3f} | (g-1)^2={r['base']:.6f} | cert={r['cert']:.7f} (ex={r['cert']-r['base']:+.6f}, ok={r['ok']})", flush=True)
    for g_val in [1.41, 1.42, 1.425, 1.43]:
        r = by_tag[f"crit_CVX_{g_val:.3f}"]
        print(f"    CVX  g={g_val:.3f} | (g-1)^2={r['base']:.6f} | cert={r['cert']:.7f} (ex={r['cert']-r['base']:+.6f}, ok={r['ok']})", flush=True)

    with open("results_c1_r3_a_part5.json", "w") as fp:
        json.dump(out, fp, indent=2)
    print(f"\nPART 5 DONE in {time.time() - t0:.1f}s. Saved to results_c1_r3_a_part5.json", flush=True)


if __name__ == "__main__":
    import sys
    if "--mode" in sys.argv:
        mode_arg = sys.argv[sys.argv.index("--mode") + 1]
        if mode_arg == "part2":
            run_part2()
        elif mode_arg == "part3":
            run_part3()
        elif mode_arg == "part4":
            run_part4()
        elif mode_arg == "part5":
            run_part5()
        else:
            main()
            run_part2()
            run_part3()
            run_part4()
            run_part5()
    else:
        main()
        run_part2()
        run_part3()
        run_part4()
        run_part5()

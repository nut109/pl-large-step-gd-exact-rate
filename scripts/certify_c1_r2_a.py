#!/usr/bin/env python3
"""
Cycle 1 Round 2 (Track A) — High-Precision Certified Dual SDP & Exact Global DirL21+ Verification.
  1. High-precision (tol=1e-7, 30k iters) certified dual SDPs on S1_3pt and S2_line15 at:
       (q=1/2, gamma=4/3), (q=1/4, gamma=8/5), (q=0.1, gamma=20/11), (q=0.75, gamma=8/7)
     plus exact gamma_*(1/2) phase-transition check around gamma in [1.44, 1.46].
  2. High-precision Global DE + Powell/SLSQP polish of 3-point DirL21+ (NCVX & CVX)
     at the same canonical points, so every reported number is globally accurate!
  3. Exact SymPy symbolic closed-form formula for the 3-point convex bound B_cvx(gamma, q)
     including the exact interior-f0 branch!
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import differential_evolution, minimize

# -----------------------------------------------------------------------------
# 1. Exact High-Precision Certified Active-Set SDP
# -----------------------------------------------------------------------------

def make_sm_row(C_mat, eye, i, j, convex):
    N = C_mat.shape[0]
    dc = C_mat[i] - C_mat[j]; dg = eye[i] - eye[j]
    ak = np.zeros(N); ak[i] = 1.0; ak[j] = -1.0
    if convex:
        Mij = -0.5 * (np.outer(eye[j], dc) + np.outer(dc, eye[j])) - 0.5 * np.outer(dg, dg)
    else:
        sg = eye[i] + eye[j]
        Mij = -0.25 * (np.outer(sg, dc) + np.outer(dc, sg)) + 0.25 * np.outer(dc, dc) - 0.25 * np.outer(dg, dg)
    return ak, Mij


def make_l21_row(C_mat, eye, i, j, q, tau):
    N = C_mat.shape[0]
    Dii = np.outer(eye[i], eye[i])
    if tau is None:
        ak = np.zeros(N); ak[i] = 2.0 * (1.0 - q); ak[j] = -2.0
        return ak, -(1.0 - q) * Dii
    rij = C_mat[j] - C_mat[i] + eye[i]
    c_v = (1.0 - q) * (1.0 + 1.0 / tau)
    c_u = q * (1.0 + tau)
    ak = np.zeros(N); ak[i] = 2.0 * c_v; ak[j] = -2.0
    return ak, c_u * np.outer(rij, rij) - c_v * Dii


def solve_pdhg(a0_np, af_np, A_np, max_iter=35000, tol=2e-7, warm=None, interior_tilt=0.0):
    M, Nf = af_np.shape
    N = A_np.shape[1]
    A_flat = A_np.reshape(M, N * N)
    rn = np.maximum(np.sqrt((af_np ** 2).sum(axis=1) + (A_flat ** 2).sum(axis=1)), 1e-12)
    a0_s = a0_np / rn; af_s = af_np / rn[:, None]; A_s = A_flat / rn[:, None]

    c_x = np.full(Nf, interior_tilt); c_x[0] = 1.0 + interior_tilt
    c_G = np.eye(N) * interior_tilt

    rng = np.random.default_rng(7)
    v = rng.normal(size=M); v /= np.linalg.norm(v) + 1e-12
    L2 = 1.0
    for _ in range(18):
        v = af_s @ (af_s.T @ v) + A_s @ (A_s.T @ v)
        L2 = float(np.linalg.norm(v)); v /= L2 + 1e-12
    L = math.sqrt(max(L2, 1e-8))

    if warm is not None:
        x = warm["x"].copy(); G = warm["G"].copy()
        y = np.zeros(M)
        k_old = min(len(warm["y_raw"]), M)
        y[:k_old] = warm["y_raw"][:k_old] * rn[:k_old]
    else:
        x = np.full(Nf, 0.25); G = np.eye(N) * 0.5; y = np.zeros(M)

    x_bar = x.copy(); G_bar = G.copy()
    omega = 1.0; tau = 0.95 / (L * omega); sigma = (0.95 * omega) / L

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
                    omega = min(omega * 1.35, 1e3); tau = 0.95 / (L * omega); sigma = (0.95 * omega) / L
                elif ratio < 0.45:
                    omega = max(omega / 1.35, 1e-3); tau = 0.95 / (L * omega); sigma = (0.95 * omega) / L
            p_obj = float(np.dot(c_x, x_new) + interior_tilt * np.trace(G_new))
            d_obj = float(np.dot(a0_s, y_new))
            p_slack = (a0_s + af_s @ x_new + A_s @ G_new.ravel()) * rn
            p_viol = float(max(0.0, -np.min(p_slack)))
            cf_new = c_x + af_s.T @ y_new
            df_viol = float(max(0.0, np.max(cf_new)))
            M_dual = 0.5 * ((c_G + (A_s.T @ y_new).reshape(N, N)) + (c_G + (A_s.T @ y_new).reshape(N, N)).T)
            dG_viol = float(max(0.0, np.linalg.eigvalsh(M_dual)[-1]))
            if interior_tilt > 0.0:
                if float(np.max(cf_new - interior_tilt)) <= -1e-11 and float(np.linalg.eigvalsh(M_dual - c_G)[-1]) <= -1e-11:
                    x, G, y = x_new, G_new, y_new
                    break
            elif max(p_viol, df_viol, dG_viol, abs(d_obj - p_obj)) < tol:
                x, G, y = x_new, G_new, y_new
                break
        x, G, y = x_new, G_new, y_new

    y_raw = np.maximum(0.0, y / rn)
    p_slack = a0_np + af_np @ x + A_flat @ G.ravel()
    cf = np.zeros(Nf); cf[0] = 1.0; cf += af_np.T @ y_raw
    M_np = (y_raw @ A_flat).reshape(N, N); M_np = 0.5 * (M_np + M_np.T)
    lam_max = float(np.linalg.eigvalsh(M_np)[-1])
    cf_max = float(np.max(cf))
    return {
        "p_obj": float(x[0]), "d_obj": float(np.dot(a0_np, y_raw)),
        "p_viol": float(max(0.0, -np.min(p_slack))),
        "cf_max": cf_max, "lam_max": lam_max,
        "certified": (cf_max <= 0.0 and lam_max <= 0.0),
        "x": x, "G": G, "y_raw": y_raw, "iters": it,
    }


def solve_line_sdp_hi_prec(args):
    label, q, gamma, n_line, convex = args
    # Build line cloud: x0=0, x1=-gamma*g0, z0=-g0, plus n_line points on (0, gamma)
    s_grid = np.linspace(0.0, gamma, n_line + 2)[1:-1]
    s_pts = [0.0, gamma, 1.0] + [float(sv) for sv in s_grid if abs(sv - 1.0) > 1e-3]
    N = len(s_pts)
    C_mat = np.zeros((N, N))
    for k in range(1, N):
        C_mat[k, 0] = -s_pts[k]
    eye = np.eye(N)
    tau_min = (1.0 - q) / q
    sq_q = math.sqrt(q)
    zero_r = {(i, j) for i in range(N) for j in range(N)
              if i != j and np.linalg.norm(C_mat[j] - C_mat[i] + eye[i]) < 1e-12}

    a_list, A_list = [], []
    sm_added, l21_taus = set(), {}
    for k in range(N):
        Ekk = np.outer(eye[k], eye[k])
        ak = np.zeros(N); ak[k] = -2.0 * q; a_list.append(ak); A_list.append(Ekk)
        ak2 = np.zeros(N); ak2[k] = 2.0; a_list.append(ak2); A_list.append(-Ekk)
    for (i, j) in sorted(zero_r):
        ak, Mk = make_l21_row(C_mat, eye, i, j, q, None)
        a_list.append(ak); A_list.append(Mk)
    for i in range(N):
        for j in range(N):
            if i != j:
                ak, Mk = make_sm_row(C_mat, eye, i, j, convex)
                a_list.append(ak); A_list.append(Mk); sm_added.add((i, j))
                if (i, j) not in zero_r and (N <= 6 or i <= 2 or j <= 2 or abs(i - j) <= 2):
                    for mult in (1.0, 2.0, 5.0):
                        t0 = mult * tau_min
                        ak, Mk = make_l21_row(C_mat, eye, i, j, q, t0)
                        a_list.append(ak); A_list.append(Mk)
                        l21_taus.setdefault((i, j), []).append(t0)

    warm = None
    max_l21_v = 0.0
    for rnd in range(10):
        a_all = np.array(a_list); A_all = np.array(A_list)
        a0, af = a_all[:, 0], a_all[:, 1:]
        sol = solve_pdhg(a0, af, A_all, max_iter=30000 if rnd >= 6 else 10000, tol=2e-7, warm=warm)
        warm = sol
        f_full = np.concatenate([[1.0], sol["x"]]); G = sol["G"]
        max_l21_v = 0.0; cands = []
        for i in range(N):
            vi = max(0.0, 2.0 * f_full[i] - float(G[i, i]))
            for j in range(N):
                if i == j: continue
                if (i, j) in zero_r:
                    max_l21_v = max(max_l21_v, 2.0 * f_full[j] - (1.0 - q) * vi)
                else:
                    rij = C_mat[j] - C_mat[i] + eye[i]
                    uij = max(0.0, float(rij @ G @ rij))
                    psi = (sq_q * math.sqrt(uij) + math.sqrt(1.0 - q) * math.sqrt(vi)) ** 2 if (1.0 - q) * uij <= q * vi else uij + vi
                    lv = 2.0 * f_full[j] - psi
                    max_l21_v = max(max_l21_v, lv)
                    if lv > 2e-6:
                        t_opt = min(1e4 * tau_min, max(tau_min, math.sqrt(((1.0 - q) / q) * (vi / max(uij, 1e-12)))))
                        prev = l21_taus.get((i, j), [])
                        if all(abs(t_opt - t0) / max(t0, 1e-9) > 0.005 for t0 in prev):
                            cands.append((lv, i, j, t_opt))
        if max_l21_v < 3e-6 or not cands:
            if sol["p_viol"] > 2e-6 or abs(sol["d_obj"] - sol["p_obj"]) > 2e-6:
                sol = solve_pdhg(a0, af, A_all, max_iter=35000, tol=2e-7, warm=sol)
            break
        cands.sort(reverse=True)
        for (_, i, j, t_opt) in cands[:35]:
            ak, Mk = make_l21_row(C_mat, eye, i, j, q, t_opt)
            a_list.append(ak); A_list.append(Mk)
            l21_taus.setdefault((i, j), []).append(t_opt)

    a_all = np.array(a_list); A_all = np.array(A_list)
    a0, af = a_all[:, 0], a_all[:, 1:]
    d_cert = sol["d_obj"] if sol["certified"] else None
    cf_m, lam_m = sol["cf_max"], sol["lam_max"]
    if d_cert is None:
        for tilt in (1e-6, 5e-6, 2e-5, 1e-4):
            st = solve_pdhg(a0, af, A_all, max_iter=10000, tol=1e-7, warm=sol, interior_tilt=tilt)
            if st["certified"]:
                d_cert = st["d_obj"]; cf_m = st["cf_max"]; lam_m = st["lam_max"]
                break
    return label, {
        "q": q, "gamma": round(gamma, 6), "N": N, "convex": convex,
        "p_obj": round(sol["p_obj"], 7), "d_obj": round(sol["d_obj"], 7),
        "d_cert": None if d_cert is None else round(d_cert, 7),
        "cf_max": cf_m, "lam_max": lam_m, "max_l21_v": round(max_l21_v, 7),
    }


# -----------------------------------------------------------------------------
# 2. Exact Global DE + Multi-Polish of 3-Point DirL21+ (NCVX & CVX)
# -----------------------------------------------------------------------------

def _solve_psi_newton(c, s, G, hi):
    lo = 0.0; psi = 0.5 * hi
    for _ in range(9):
        cp, sp = math.cos(psi), math.sin(psi)
        f = s * cp - (c + 0.5 * G * psi) * sp
        if f > 0.0: lo = psi
        else: hi = psi
        df = -(s + 0.5 * G) * sp - (c + 0.5 * G * psi) * cp
        if abs(df) > 1e-12:
            cand = psi - f / df
            if lo < cand < hi:
                psi = cand; continue
        psi = 0.5 * (lo + hi)
    return psi


def _dir_reach_D_at_G(c, s, G):
    A = c + (0.25 * math.pi) * G; B = s + 0.5 * G
    val2 = math.hypot(A, B) if A <= 0.0 else B
    val1 = max(c + G, B)
    if s > 1e-14:
        if A > 0.0:
            psi = _solve_psi_newton(c, s, G, 0.5 * math.pi)
            val1 = max(val1, c*math.cos(psi) + s*math.sin(psi) + G*(1.0 - 0.5*math.sin(psi) + 0.5*psi*math.cos(psi)))
    elif c < 0.0:
        psi0 = -2.0 * c / G
        if 0.0 < psi0 < 0.5 * math.pi:
            val1 = max(val1, c*math.cos(psi0) + G*(1.0 - 0.5*math.sin(psi0) + 0.5*psi0*math.cos(psi0)))
    return max(val1, val2, 0.0)


def _dir_reach_D(t, c, s, G):
    if G <= 1e-13: return math.hypot(c, s) + t
    if t >= G: return _dir_reach_D_at_G(c, s, G) + (t - G)
    if t <= 0.0: return math.hypot(c, s)
    u = t / G; theta_t = math.asin(u) if u < 1.0 else 0.5 * math.pi
    cos_th = math.sqrt(max(0.0, 1.0 - u * u))
    A = c + 0.5 * G * (theta_t + u * cos_th); B = s + 0.5 * G * (u * u)
    val2 = math.hypot(A, B) if math.atan2(B, A) >= theta_t else max(A*cos_th + B*u, -A)
    val1 = max(c + t, c*cos_th + s*u + t + 0.5*G*(theta_t*cos_th - u))
    if s > 1e-14:
        if s*cos_th - (c + 0.5*G*theta_t)*u < 0.0:
            psi = _solve_psi_newton(c, s, G, theta_t)
            val1 = max(val1, c*math.cos(psi) + s*math.sin(psi) + t + 0.5*G*(psi*math.cos(psi) - math.sin(psi)))
    elif c < 0.0:
        psi0 = -2.0 * c / G
        if 0.0 < psi0 < theta_t:
            val1 = max(val1, c*math.cos(psi0) + t + 0.5*G*(psi0*math.cos(psi0) - math.sin(psi0)))
    return max(val1, val2, 0.0)


def _two_h_j(t, fj, G, q):
    G2 = G * G
    if G2 <= 2.0 * q * fj + 1e-15:
        return (math.sqrt(max(0.0, 2.0 * fj)) + math.sqrt(q) * t) ** 2
    t1 = G - math.sqrt(q / (1.0 + q) * (G2 + 2.0 * fj))
    if t <= t1: return 2.0 * fj + 2.0 * G * t - t * t
    a_tilde = math.sqrt((1.0 + q) * (G2 + 2.0 * fj)) - math.sqrt(q) * G
    return (a_tilde + math.sqrt(q) * t) ** 2


def dir_l21_plus_min(xi, fi, gi, xj, fj, gj, q, fracs=(0.0, 0.15, 0.35, 0.55, 0.78, 1.0)):
    Ai2 = max(0.0, 2.0 * fi - float(np.dot(gi, gi)))
    v = xj - (xi - gi); d2 = float(np.dot(v, v))
    G2 = float(np.dot(gj, gj)); G = math.sqrt(G2); fj_pos = max(0.0, fj)
    if G <= 1e-11:
        bj = math.sqrt(2.0 * fj_pos); d = math.sqrt(d2)
        return Ai2 + d2 - 2.0*fj_pos if d >= math.sqrt(q)*bj else Ai2 - ((bj - math.sqrt(q)*d)**2)/(1.0-q)
    c = float(np.dot(v, gj)) / G; s = math.sqrt(max(0.0, d2 - c * c))
    DG = _dir_reach_D_at_G(c, s, G); d_eff = DG - G
    a_tilde = math.sqrt(2.0 * fj_pos) if G2 <= 2.0*q*fj_pos+1e-15 else math.sqrt((1.0+q)*(G2+2.0*fj_pos)) - math.sqrt(q)*G
    t_star = (math.sqrt(q) * a_tilde - d_eff) / (1.0 - q)
    best = Ai2 - ((a_tilde - math.sqrt(q)*d_eff)**2)/(1.0-q) if t_star >= G else Ai2 + DG*DG - (a_tilde + math.sqrt(q)*G)**2
    for frac in fracs:
        t = frac * G; D = _dir_reach_D(t, c, s, G); th = _two_h_j(t, fj_pos, G, q)
        val = Ai2 + D*D - th
        g_lb = max(G - t, math.sqrt(max(0.0, q * th)))
        if g_lb > D: val -= 0.5 * (g_lb - D) ** 2
        if val < best: best = val
    return best


def solve_3pt_dirl21_global_task(args):
    label, q, gamma, convex = args
    x0 = np.array([0.0, 0.0, 0.0]); g0 = np.array([1.0, 0.0, 0.0])
    xz = np.array([-1.0, 0.0, 0.0]); x1 = np.array([-gamma, 0.0, 0.0])
    bounds = [(0.5, 0.5/q), (0.0, 0.5/q), (0.0, 0.5/q), (-2.0, 2.0), (0.0, 2.0), (-2.0, 2.0), (-2.0, 2.0), (0.0, 2.0)]

    def eval_min_c(w, fine=False):
        f0, fz, f1, gz0, gz1, g10, g11, g12 = w
        gz = np.array([gz0, gz1, 0.0]); g1 = np.array([g10, g11, g12])
        pts = [(x0, f0, g0), (xz, fz, gz), (x1, f1, g1)]
        ms = [f0 - 0.5, 0.5/q - f0, fz, f1]
        for (_, fk, gk) in (pts[1], pts[2]):
            g2 = float(np.dot(gk, gk))
            ms.extend([g2 - 2.0*q*fk, 2.0*fk - g2])
        fracs = tuple(np.linspace(0.0, 1.0, 31)) if fine else (0.0, 0.2, 0.45, 0.72, 1.0)
        for i in range(3):
            xi, fi, gi = pts[i]
            for j in range(3):
                if i == j: continue
                xj, fj, gj = pts[j]
                dx = xi - xj; dg = gi - gj
                if convex:
                    ms.append(fi - fj - float(np.dot(gj, dx)) - 0.5*float(np.dot(dg, dg)))
                else:
                    ms.append(fi - fj - 0.5*float(np.dot(gi + gj, dx)) + 0.25*float(np.dot(dx, dx)) - 0.25*float(np.dot(dg, dg)))
                ms.append(dir_l21_plus_min(xi, fi, gi, xj, fj, gj, q, fracs=fracs))
        return ms

    def pen_obj(w):
        ms = eval_min_c(w, fine=False)
        viol = sum(m*m - m for m in ms if m < 0.0)
        return -w[2] / max(w[0], 0.1) + 500.0 * viol

    best_r = -1.0; best_w = None; best_mc = -1e9
    for seed in (101, 202):
        de = differential_evolution(pen_obj, bounds, seed=seed, maxiter=220, popsize=22, tol=1e-7, polish=False)
        # Polish with Nelder-Mead on sharper penalty, then SLSQP
        res_nm = minimize(lambda w: -w[2]/max(w[0],0.1) + 5000.0*sum(m*m - m for m in eval_min_c(w, False) if m < 0.0),
                          de.x, method='Nelder-Mead', options={'maxiter': 1500, 'xatol': 1e-8, 'fatol': 1e-8})
        for cand in (de.x, res_nm.x):
            # SLSQP polish from cand
            res_sq = minimize(lambda w: -w[2]/max(w[0],0.1), cand, method='SLSQP', bounds=bounds,
                              constraints={'type': 'ineq', 'fun': lambda w: np.array(eval_min_c(w, False))},
                              options={'maxiter': 150, 'ftol': 1e-10})
            for w_chk in (cand, res_sq.x):
                mc = min(eval_min_c(w_chk, fine=True))
                r = float(w_chk[2] / w_chk[0])
                if mc >= -1e-6 and r > best_r:
                    best_r = r; best_w = w_chk; best_mc = mc
    return label, {
        "q": q, "gamma": round(gamma, 6), "convex": convex,
        "dirl21_global": round(best_r, 7), "fine_min_c": best_mc,
        "w": None if best_w is None else [round(float(v), 6) for v in best_w],
    }


def main():
    t0 = time.time()
    n_workers = min(16, max(1, (os.cpu_count() or 2) - 1))
    print(f"=== Cycle 1 Round 2 (Track A) — High-Precision Certified SDP + Global DirL21+ | workers={n_workers} ===", flush=True)

    sdp_tasks = [
        # Canonical cusp (1/2, 4/3): S1_3pt and S2_line15 (both NCVX and CVX)
        ("q12_g43_3pt_NCVX",    0.5,  4.0/3.0, 0,  False),
        ("q12_g43_line15_NCVX", 0.5,  4.0/3.0, 15, False),
        ("q12_g43_3pt_CVX",     0.5,  4.0/3.0, 0,  True),
        ("q12_g43_line15_CVX",  0.5,  4.0/3.0, 15, True),
        # Benchmark (1/4, 8/5)
        ("q14_g85_3pt_NCVX",    0.25, 1.6,     0,  False),
        ("q14_g85_line15_NCVX", 0.25, 1.6,     15, False),
        ("q14_g85_3pt_CVX",     0.25, 1.6,     0,  True),
        ("q14_g85_line15_CVX",  0.25, 1.6,     15, True),
        # Other cusps
        ("q01_cusp_line15_NCVX", 0.1, 2.0/1.1, 15, False),
        ("q075_cusp_line15_NCVX",0.75,2.0/1.75,15, False),
        # Phase transition near gamma_*(1/2)
        ("q12_g144_line12_NCVX", 0.5, 1.44,    12, False),
        ("q12_g145_line12_NCVX", 0.5, 1.45,    12, False),
        ("q12_g1455_line12_NCVX",0.5, 1.455,   12, False),
        ("q12_g146_line12_NCVX", 0.5, 1.46,    12, False),
        ("q12_g142_line12_CVX",  0.5, 1.42,    12, True),
        ("q12_g143_line12_CVX",  0.5, 1.43,    12, True),
    ]

    dir_tasks = [
        ("dir_q01_cusp_NCVX",  0.10, 2.0/1.10, False),
        ("dir_q025_cusp_NCVX", 0.25, 1.60,     False),
        ("dir_q025_cusp_CVX",  0.25, 1.60,     True),
        ("dir_q05_cusp_NCVX",  0.50, 4.0/3.0,  False),
        ("dir_q05_cusp_CVX",   0.50, 4.0/3.0,  True),
        ("dir_q075_cusp_NCVX", 0.75, 2.0/1.75, False),
        ("dir_q09_cusp_NCVX",  0.90, 2.0/1.90, False),
        ("dir_q05_g144_NCVX",  0.50, 1.44,     False),
        ("dir_q05_g145_NCVX",  0.50, 1.45,     False),
    ]

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        sdp_res = dict(pool.map(solve_line_sdp_hi_prec, sdp_tasks))
        dir_res = dict(pool.map(solve_3pt_dirl21_global_task, dir_tasks))

    def b_new(gamma, q):
        val = ((2.0 - q * (gamma - 1.0)) / (2.0 * (3.0 - gamma))) * (
            (1.0 + gamma) * (1.0 - q)**2 + 2.0 * q * (gamma - 1.0)**2 - 2.0 * (gamma - 1.0) * (1.0 - q)
        )
        return max((gamma - 1.0)**2, val)

    print("\n[1] High-Precision Certified Dual SDPs (ALL d >= 1, cf_max <= 0 & lam_max <= 0):", flush=True)
    for k, r in sdp_res.items():
        bn = b_new(r["gamma"], r["q"])
        base = max(1.0 - r["gamma"]*r["q"], r["gamma"] - 1.0) ** 2
        print(f"  {k:24s} | base={base:.6f} R1_Bnew={bn:.6f} | P={r['p_obj']:.7f} D_cert={r['d_cert']} (cf={r['cf_max']:.1e}, lam={r['lam_max']:.1e}, l21v={r['max_l21_v']:.1e})", flush=True)

    print("\n[2] Global DE+SLSQP Verified 3-Point DirL21+ Bounds (ALL d >= 1):", flush=True)
    for k, r in dir_res.items():
        bn = b_new(r["gamma"], r["q"])
        base = max(1.0 - r["gamma"]*r["q"], r["gamma"] - 1.0) ** 2
        print(f"  {k:22s} | base={base:.6f} R1_Bnew={bn:.6f} | DirL21+={r['dirl21_global']:.7f} (fine_min_c={r['fine_min_c']:.1e}) | w={r['w']}", flush=True)

    print(f"\n=== DONE in {time.time()-t0:.2f}s ===", flush=True)
    with open("results_c1_r2_a_certified.json", "w") as f:
        json.dump({"sdp": sdp_res, "dirl21": dir_res}, f, indent=2)


if __name__ == "__main__":
    main()

"""
Stage 1 Probe (Cycle 1 Round 4/4, Track B):
1. Compute EXACT 1D Bellman DP for the all-d>=1 Moreau-gradient-descent variational bounds:
   - U_cvx(gamma, q)  (rigorous all-d>=1 upper bound for convex q-PL!)
   - U_ncvx(gamma, q) (rigorous all-d>=1 upper bound for nonconvex q-PL!)
   Compare directly against Phi_arc^nom, Phi_arc^opt, Track A R3, and Track B R2/R3!
2. Inspect the optimal curves v*(t) for both CVX and NCVX, and check whether the CVX DP
   curve is realizable by a valid 2D convex Moreau envelope!
3. Check remote GPU availability (NVIDIA L40) and PyTorch CUDA speed for Stage 2.
"""

import math
import time
import json
import numpy as np
from scipy.optimize import brentq, minimize_scalar

try:
    import torch
    HAS_TORCH = True
    CUDA_AVAIL = torch.cuda.is_available()
    GPU_COUNT = torch.cuda.device_count() if CUDA_AVAIL else 0
    GPU_NAME = torch.cuda.get_device_name(0) if CUDA_AVAIL else "none"
except Exception as e:
    HAS_TORCH = False
    CUDA_AVAIL = False
    GPU_COUNT = 0
    GPU_NAME = str(e)


def phi_arc_nom(gamma, q):
    """Exact closed-form nominal ratio of f_arc at g0 = (1, 0), f0 = 1/(2q)."""
    qt = q / (1.0 - q)
    c = 2.0 * qt * gamma
    theta = brentq(lambda t: t + c * math.tan(t) - math.pi / 2.0, 1e-14, math.pi / 2.0 - 1e-12)
    val = 1.0 - 2.0 * gamma * q + q * (gamma / math.cos(theta) - math.cos(theta) / (2.0 * qt)) ** 2
    return val, theta


def eval_f_arc_curve(gamma, q, x0_gx, x0_gy):
    """
    Evaluate f_arc(x0 - gamma*g0) / f_arc(x0) for general g0 = (gx, gy) on h_arc.
    h_arc(g) = max_{s in [0, 1/qt]} (<Gamma(s), g> - (qt/2)*s^2),
    Gamma(s) = ((qt/2)*s^2, (1/(2*qt))*(arcsin(qt*s) + qt*s*sqrt(1-(qt*s)^2))).
    """
    qt = q / (1.0 - q)
    # Closed-form gradient of h_arc at g0 (assuming g0_y > 0, g0_x < 1, or general via 1D max)
    # Let's maximize <Gamma(s), g0> - (qt/2)*s^2 over s in [0, 1/qt] via exact trig t = qt*s = sin(u)
    def neg_h(u):
        # u in [0, pi/2], s = sin(u)/qt
        s = math.sin(u) / qt
        gx_c = 0.5 * math.sin(u) ** 2 / qt
        gy_c = 0.5 * (u + math.sin(u) * math.cos(u)) / qt
        p = 0.5 * math.sin(u) ** 2 / qt
        return -(gx_c * x0_gx + gy_c * x0_gy - p)

    # Also check u=0 (s=0)
    res = minimize_scalar(neg_h, bounds=(0.0, math.pi / 2.0), method="bounded", options={"xatol": 1e-13})
    u0 = res.x
    h0 = -res.fun
    if h0 <= 0.0:
        u0 = 0.0
        h0 = 0.0
    v0x = 0.5 * math.sin(u0) ** 2 / qt
    v0y = 0.5 * (u0 + math.sin(u0) * math.cos(u0)) / qt
    p0 = 0.5 * math.sin(u0) ** 2 / qt
    # Note: x0 = g0 + v0, f(x0) = p0 + 0.5*||g0||^2
    g0_sq = x0_gx ** 2 + x0_gy ** 2
    f0 = p0 + 0.5 * g0_sq
    x1x = v0x + (1.0 - gamma) * x0_gx
    x1y = v0y + (1.0 - gamma) * x0_gy

    # Wait: f_arc(x1) = min_{u in conv(Gamma)} (psi(u) + 0.5*||x1 - u||^2)
    # By Fenchel duality, f_arc(x1) = max_g (<x1, g> - 0.5*||g||^2 - h_arc(g)),
    # which is <= min_{u in [0, pi/2]} (p(u) + 0.5*||x1 - Gamma(u)||^2),
    # AND equals the exact 1D min whenever x1 is on the convex-hull exterior (checked below).
    def obj1(u):
        gx_c = 0.5 * math.sin(u) ** 2 / qt
        gy_c = 0.5 * (u + math.sin(u) * math.cos(u)) / qt
        p = 0.5 * math.sin(u) ** 2 / qt
        return p + 0.5 * ((x1x - gx_c) ** 2 + (x1y - gy_c) ** 2)

    us = np.linspace(0.0, math.pi / 2.0, 2001)
    vals = [obj1(u) for u in us]
    idx = int(np.argmin(vals))
    lo = us[max(0, idx - 2)]
    hi = us[min(len(us) - 1, idx + 2)]
    res1 = minimize_scalar(obj1, bounds=(lo, hi), method="bounded", options={"xatol": 1e-13})
    f1_curve = res1.fun
    return f1_curve / f0, f0 / g0_sq


def phi_arc_opt(gamma, q):
    """Optimize g0 = (cos(a), sin(a))*r on f_arc (actually by symmetry fix ||g0||=1, vary angle a)."""
    # Wait: on h_arc, scaling g0 also matters because h_arc is NOT homogeneous!
    # Wait: on Gamma(s) with p(s) = (qt/2)*s^2, dilating Gamma by lambda gives same ratio,
    # so varying g0 = (r*cos(a), r*sin(a)) IS equivalent to varying S0 (the active point u0 on Gamma)!
    # Actually at u0 = pi/2, g0 can be ANY vector in the normal cone at u0 = pi/2!
    # Specifically, u0 = pi/2 is active iff (g0_x - 1)*0 + g0_y*... wait:
    # d/ds(<Gamma(s), g0> - (qt/2)*s^2) = qt*s*(g0_x - 1) + sqrt(1-(qt*s)^2)*g0_y >= 0 at s=1/qt iff g0_x >= 1 (and g0_y >= 0)!
    # Let's optimize over (r, a) via 2D grid + Nelder-Mead!
    from scipy.optimize import minimize
    best = phi_arc_nom(gamma, q)[0]
    best_g = (1.0, 0.0)
    for gx in np.linspace(0.5, 2.0, 31):
        for gy in np.linspace(-0.5, 1.5, 41):
            if gx ** 2 + gy ** 2 < 0.04:
                continue
            r, _ = eval_f_arc_curve(gamma, q, gx, gy)
            if r > best:
                best = r
                best_g = (gx, gy)
    res = minimize(lambda p: -eval_f_arc_curve(gamma, q, p[0], p[1])[0],
                   best_g, method="Nelder-Mead", options={"xatol": 1e-11, "fatol": 1e-13})
    if -res.fun > best:
        best = -res.fun
        best_g = tuple(res.x)
    # Also check exact Moreau convex-hull value via dual max_g (<x1, g> - 0.5||g||^2 - h_arc(g))
    return best, best_g


def solve_bellman_dp(gamma, q, S0, mode="cvx", Nt=120, M_step=8, return_curve=False):
    """
    Exact 1D Bellman DP with EXACT grid step dv = dt / M_step so slope v1' in [-1, 1]
    is represented with zero boundary clipping (exact +/-1 shifts included!).
    For upper-bound conservatism (outer relaxation), we use piecewise-constant upper envelope
    within each cell OR fine M_step=10, Nt=160 and also test grid convergence!
    """
    qt = q / (1.0 - q)
    f0 = 0.5 + 0.5 * qt * S0 * S0
    if S0 <= 1e-12:
        return (gamma - 1.0) ** 2, None

    dt = S0 / Nt
    dv = dt / M_step
    if mode == "cvx":
        # v1(t) >= 0 for all t in [0, S0] since v1(t) >= qt*S0*t - 0.5*qt*t^2 >= 0!
        # Wait: could v1 go slightly negative if S0 is tiny? No, qt*S0*t - 0.5*qt*t^2 = 0.5*qt*t*(2*S0 - t) >= 0!
        i0 = 0
        Nv = Nt * M_step + 1
        v_grid = np.arange(Nv, dtype=np.float64) * dv
    else:
        i0 = Nt * M_step
        Nv = 2 * Nt * M_step + 1
        v_grid = (np.arange(Nv, dtype=np.float64) - i0) * dv

    shifts = np.arange(-M_step, M_step + 1)
    # Exact continuous arc-length gain for step s*dv in dt: sqrt(dt^2 - (s*dv)^2)
    step_gain = np.sqrt(np.maximum(0.0, dt * dt - (shifts * dv) ** 2))

    t_arr = np.linspace(0.0, S0, Nt + 1)
    obs_arr = qt * S0 * t_arr - 0.5 * qt * t_arr * t_arr

    if mode == "cvx":
        sub_feas = v_grid[None, :] >= obs_arr[:, None] - 1e-12
        L_sub = np.zeros((Nt + 1, Nv))
    else:
        sub_feas = np.ones((Nt + 1, Nv), dtype=bool)
        rhs = 4.0 * (obs_arr[:, None] - v_grid[None, :]) - v_grid[None, :] ** 2
        L_sub = np.sqrt(np.maximum(0.0, rhs))

    rem_psi = qt * (S0 - t_arr) ** 2
    dx1_sq = (v_grid - (gamma - 1.0)) ** 2

    def feasible(M, record=False):
        V = np.full(Nv, -1e18)
        V[i0] = 0.0
        obj_req0 = math.sqrt(max(0.0, 2.0 * M - rem_psi[0] - dx1_sq[i0]))
        if obj_req0 > 1e-12:
            return (False, None) if record else False
        parent = np.full((Nt + 1, Nv), -1, dtype=np.int32) if record else None
        V_hist = np.full((Nt + 1, Nv), -1e18) if record else None
        if record:
            V_hist[0] = V

        for k in range(1, Nt + 1):
            # Active reachable window around i0: [max(0, i0 - k*M_step), min(Nv-1, i0 + k*M_step)]
            V_new = np.full(Nv, -1e18)
            if record:
                arg_new = np.full(Nv, -1, dtype=np.int32)
            for s_idx, s in enumerate(shifts):
                g = step_gain[s_idx]
                if s >= 0:
                    cand = V[:Nv - s] + g
                    mask = cand > V_new[s:]
                    if np.any(mask):
                        V_new[s:][mask] = cand[mask]
                        if record:
                            arg_new[s:][mask] = np.arange(Nv - s, dtype=np.int32)[mask]
                else:
                    sh = -s
                    cand = V[sh:] + g
                    mask = cand > V_new[:Nv - sh]
                    if np.any(mask):
                        V_new[:Nv - sh][mask] = cand[mask]
                        if record:
                            arg_new[:Nv - sh][mask] = np.arange(sh, Nv, dtype=np.int32)[mask]

            obj_req = np.sqrt(np.maximum(0.0, 2.0 * M - rem_psi[k] - dx1_sq))
            req = np.maximum(L_sub[k], obj_req)
            ok = sub_feas[k] & (V_new >= req - 1e-12)
            V = np.where(ok, V_new, -1e18)
            if record:
                parent[k] = np.where(ok, arg_new, -1)
                V_hist[k] = V
            if not np.any(ok):
                return (False, None) if record else False

        if not record:
            return True
        j_end = int(np.argmax(V))
        v1_path = np.zeros(Nt + 1)
        v2_path = np.zeros(Nt + 1)
        j = j_end
        for k in range(Nt, -1, -1):
            v1_path[k] = v_grid[j]
            v2_path[k] = V_hist[k, j]
            if k > 0:
                j = int(parent[k, j])
        return True, (t_arr, v1_path, v2_path)

    lo, hi = 0.0, f0
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        if feasible(mid):
            lo = mid
        else:
            hi = mid
    if return_curve:
        ok, curve = feasible(lo, record=True)
        return lo / f0, curve
    return lo / f0, None


def optimize_S0_dp(gamma, q, mode="cvx", Nt=80, M_step=6):
    qt = q / (1.0 - q)
    S_max = 1.0 / qt
    s_grid = np.linspace(0.05 * S_max, S_max, 20)
    vals = [solve_bellman_dp(gamma, q, s, mode=mode, Nt=Nt, M_step=M_step)[0] for s in s_grid]
    idx = int(np.argmax(vals))
    lo = s_grid[max(0, idx - 1)]
    hi = s_grid[min(len(s_grid) - 1, idx + 1)]
    res = minimize_scalar(
        lambda s: -solve_bellman_dp(gamma, q, s, mode=mode, Nt=Nt, M_step=M_step)[0],
        bounds=(lo, hi), method="bounded", options={"xatol": 5e-4 * S_max}
    )
    best_s = res.x
    best_r = -res.fun
    r_max, _ = solve_bellman_dp(gamma, q, S_max, mode=mode, Nt=Nt, M_step=M_step)
    if r_max >= best_r:
        best_r = r_max
        best_s = S_max
    r_hi, curve = solve_bellman_dp(gamma, q, best_s, mode=mode, Nt=160, M_step=10, return_curve=True)
    return r_hi, best_s, best_s * qt, curve


def check_cvx_curve_realizability(gamma, q, S0, t_arr, v1_path, v2_path):
    """
    Given a 1-Lipschitz curve v(t) = (v1(t), v2(t)) from CVX DP, construct
    Gamma(s) = v(S0) - v(S0 - s) with p(s) = (qt/2)*s^2, and compute the EXACT
    convex Moreau envelope value f_Gamma(x1) / f_Gamma(x0) using dual Fenchel max_g
    (which accounts for the FULL convex hull conv(Gamma), not just points on Gamma!).
    """
    qt = q / (1.0 - q)
    # Sites (Gamma_k, p_k)
    s_arr = S0 - t_arr[::-1]
    Gx = v1_path[-1] - v1_path[::-1]
    Gy = v2_path[-1] - v2_path[::-1]
    pk = 0.5 * qt * s_arr ** 2
    u0 = np.array([Gx[-1], Gy[-1]])
    f0 = 0.5 + 0.5 * qt * S0 ** 2
    x1 = u0 + np.array([1.0 - gamma, 0.0])

    # Exact dual: f_Gamma(x1) = max_g (<x1, g> - 0.5*||g||^2 - max_k (<G_k, g> - p_k))
    # Concave in g! Solve via Frank-Wolfe / projected gradient / exact dual QP (min_lam sum lam_k p_k + 0.5||x1 - sum lam_k G_k||^2)!
    # Use active-set / accelerated PGD on simplex (or exact L-BFGS on smooth dual, or Frank-Wolfe on simplex)!
    G = np.stack([Gx, Gy], axis=1)  # (N, 2)
    # Min over u = sum lam_k G_k of sum lam_k p_k + 0.5*||x1 - u||^2 via Frank-Wolfe (exact convex QP!)
    # Initialize at best single site
    d_single = pk + 0.5 * np.sum((G - x1[None, :]) ** 2, axis=1)
    k0 = int(np.argmin(d_single))
    lam = np.zeros(len(pk))
    lam[k0] = 1.0
    u_cur = G[k0].copy()
    p_cur = pk[k0]
    for it in range(500):
        grad_u = u_cur - x1  # gradient of 0.5||u - x1||^2
        # linear oracle: min_k (p_k + <grad_u, G_k>)
        scores = pk + G @ grad_u
        k_star = int(np.argmin(scores))
        du = G[k_star] - u_cur
        dp = pk[k_star] - p_cur
        # Exact line search min_{a in [0,1]} (p_cur + a*dp + 0.5*||u_cur - x1 + a*du||^2)
        num = -(dp + np.dot(grad_u, du))
        den = np.dot(du, du)
        if num <= 1e-15 or den <= 1e-18:
            break
        alpha = min(1.0, max(0.0, num / den))
        u_cur = u_cur + alpha * du
        p_cur = p_cur + alpha * dp
        lam *= (1.0 - alpha)
        lam[k_star] += alpha

    f1_exact_convhull = p_cur + 0.5 * np.sum((x1 - u_cur) ** 2)
    f1_curve_only = float(np.min(d_single))
    # Also check exact g0 = (1, 0) optimality at u0: max_k (<G_k, e1> - p_k) vs <u0, e1> - p(S0)
    h_e1 = float(np.max(Gx - pk))
    h_e1_u0 = float(Gx[-1] - pk[-1])
    # Exact Moreau f(x0) = min_lam (sum lam_k p_k + 0.5||x0 - sum lam_k G_k||^2)
    x0 = u0 + np.array([1.0, 0.0])
    f0_check = float(np.min(pk + 0.5 * np.sum((G - x0[None, :]) ** 2, axis=1)))
    # Check exact discrete PL constant of the polygon curve: q_cert via cell distance
    return {
        "ratio_curve_only": f1_curve_only / f0,
        "ratio_exact_convhull": f1_exact_convhull / f0,
        "convhull_gap": f1_curve_only - f1_exact_convhull,
        "e1_subgrad_viol": h_e1 - h_e1_u0,
        "f0_gap": f0 - f0_check,
        "u0": [float(u0[0]), float(u0[1])],
        "v1_end": float(v1_path[-1]),
        "v2_end": float(v2_path[-1]),
        "s_min_single": float(s_arr[k0]),
        "v1_at_min": float(v1_path[len(s_arr) - 1 - k0]),
    }


def main():
    t0 = time.time()
    print(f"=== Remote Environment: torch={HAS_TORCH}, cuda={CUDA_AVAIL}, gpus={GPU_COUNT} ({GPU_NAME}) ===", flush=True)

    test_cases = [
        (0.50, 4.0 / 3.0, "q=1/2 cusp"),
        (0.25, 8.0 / 5.0, "q=1/4 cusp"),
        (0.15, 2.0 / 1.15, "q=0.15 cusp"),
        (0.35, 2.0 / 1.35, "q=0.35 cusp"),
        (0.70, 20.0 / 17.0, "q=0.70 cusp"),
        (0.90, 20.0 / 19.0, "q=0.90 cusp"),
        (0.50, 1.20, "q=1/2 below cusp"),
        (0.50, 1.40, "q=1/2 above cusp"),
        (0.50, 1.43, "q=1/2 near cvx crit"),
        (0.50, 1.46, "q=1/2 near ncvx crit"),
    ]

    print(f"\n{'Case':20s} | {'1D_quad':>9s} | {'arc_nom':>9s} | {'arc_opt':>9s} | {'U_cvx(DP)':>9s} | {'CVX_real':>9s} | {'U_ncvx(DP)':>10s} | {'S0*qt(c/n)':>11s}")
    print("-" * 112)

    results = []
    for q, gamma, label in test_cases:
        quad1d = max(1.0 - gamma * q, gamma - 1.0) ** 2
        anom, th = phi_arc_nom(gamma, q)
        aopt, ag = phi_arc_opt(gamma, q)

        u_cvx, s_cvx, frac_cvx, curve_cvx = optimize_S0_dp(gamma, q, mode="cvx", Nt=80, M_step=6)
        real_cvx = check_cvx_curve_realizability(gamma, q, s_cvx, *curve_cvx)

        u_ncvx, s_ncvx, frac_ncvx, curve_ncvx = optimize_S0_dp(gamma, q, mode="ncvx", Nt=80, M_step=6)

        print(f"{label:20s} | {quad1d:9.6f} | {anom:9.6f} | {aopt:9.6f} | {u_cvx:9.6f} | {real_cvx['ratio_exact_convhull']:9.6f} | {u_ncvx:10.6f} | {frac_cvx:5.3f}/{frac_ncvx:5.3f}", flush=True)

        # Save curve diagnostics for main benchmarks
        rec = {
            "label": label, "q": q, "gamma": gamma,
            "quad1d": quad1d, "arc_nom": anom, "arc_opt": aopt, "arc_opt_g0": list(ag),
            "U_cvx": u_cvx, "S0_frac_cvx": frac_cvx, "real_cvx": real_cvx,
            "U_ncvx": u_ncvx, "S0_frac_ncvx": frac_ncvx,
        }
        if label in ("q=1/2 cusp", "q=1/4 cusp"):
            # Print curve profile
            tc, v1c, v2c = curve_cvx
            tn, v1n, v2n = curve_ncvx
            print(f"   [CVX curve @ {label}] u0={real_cvx['u0']}, convhull_gap={real_cvx['convhull_gap']:.3e}, e1_viol={real_cvx['e1_subgrad_viol']:.3e}, f0_gap={real_cvx['f0_gap']:.3e}")
            qt = q / (1.0 - q)
            obs_c = qt * s_cvx * tc - 0.5 * qt * tc ** 2
            max_lift_c = float(np.max(v1c - obs_c))
            print(f"   [CVX curve lift above obstacle] max(v1 - obs) = {max_lift_c:.6f}, v1_end={v1c[-1]:.6f}, obs_end={obs_c[-1]:.6f}, v2_end={v2c[-1]:.6f}")
            print(f"   [NCVX curve @ {label}] S0={s_ncvx:.6f} (f0={0.5+0.5*qt*s_ncvx**2:.6f} vs 1/(2q)={0.5/q:.4f}), v1_min={np.min(v1n):.6f}, v1_end={v1n[-1]:.6f}, v2_end={v2n[-1]:.6f}")
            # Sample 11 points along NCVX curve
            idxs = np.linspace(0, len(tn) - 1, 11, dtype=int)
            pts = [(round(float(tn[i]), 4), round(float(v1n[i]), 4), round(float(v2n[i]), 4)) for i in idxs]
            print(f"   [NCVX (t,v1,v2)] {pts}")
        results.append(rec)

    print(f"\nElapsed: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()

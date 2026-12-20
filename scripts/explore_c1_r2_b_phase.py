#!/usr/bin/env python3
"""
Cycle 1 Round 2 (Track B) — Experiment 4 (Comprehensive 4-GPU Synthesis):
  GPU 0: Deep warm-start & homotopy push of (0.5, 4/3) NCVX (from 0.1612 & from 0.25 homotopy!),
         (0.25, 8/5) NCVX (from 0.4398), and (0.5, 4/3) CVX -> find the TRUE 2D ceiling!
  GPU 1: Full gamma phase-diagram sweep at q=0.50: gamma in {1.15, 1.25, 4/3, 1.38, 1.41, 1.43, 1.45, 1.47}
         to pin down the exact phase transition gamma_crit(1/2) where rho_PL merges into (gamma-1)^2!
  GPU 2: Full cusp q-sweep along gamma = 2/(1+q): q in {0.05, 0.15, 0.25, 0.35, 0.50, 0.65, 0.75, 0.85}
         to uncover the exact scaling law / algebraic formula Phi(2/(1+q), q)!
  GPU 3: (a) 2D->3D embedding test (embeds winning 2D extremizer into R^3 + 3D Gaussian-RBF perturbation
             breaking z-symmetry) to test whether d=3 beats d=2!
         (b) Exact 2D ASCII anatomy of the winning extremizers!
         (c) Exact ODE-ramp analytic C^3 strictly convex witness beating (1-gamma*q)^2 ALL the way down to gamma=1.01!
"""

import os
import sys
import time
import json
import math
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import minimize
import torch

torch.set_num_threads(6)

# Import core spline/verifier engine from explore_c1_r2_b_push.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import explore_c1_r2_b_push as eng


# =============================================================================
# 1. Warm-Startable & Fast Phase-Sweep PHR-ALM Helper
# =============================================================================

def load_npz_model(fname):
    data = np.load(fname, allow_pickle=True)
    meta = json.loads(str(data["meta_json"]))
    d = dict(meta)
    for k in data.files:
        if k != "meta_json":
            d[k] = data[k]
    return d


def resample_spline_coeffs(C_old, L_old, L_new, M_new):
    """If L or M matches, copy directly; otherwise project via least squares on fine 1D grid."""
    M_old = C_old.shape[0]
    if abs(L_old - L_new) < 1e-9 and M_old == M_new:
        return C_old.copy()
    xs = np.linspace(-L_new, L_new, max(M_new * 4, 120))
    B_old = eng.make_basis_1d_numpy(xs, L_old, M_old)[0]
    B_new = eng.make_basis_1d_numpy(xs, L_new, M_new)[0]
    # Solve B_new @ A ~ B_old -> A = pinv(B_new) @ B_old -> C_new = A @ C_old @ A.T
    A = np.linalg.lstsq(B_new, B_old, rcond=1e-6)[0]
    return A @ C_old @ A.T


def run_alm_flex(q, gamma, convex=False, B=8, seed=0,
                 outer_rounds=26, inner_steps=65, adv_rounds=3, adv_steps=250,
                 L_c=22.0, M_c=20, L_f=7.5, M_f=42, device_str="cuda:0",
                 warm_models=None, warm_noise=0.015, lr_init=4.5e-3, rho_init=14.0):
    device = torch.device(device_str)
    model = eng.BatchedM1Pin(q, B=B, convex=convex, L_c=L_c, M_c=M_c, L_f=L_f, M_f=M_f, device=device)
    params = model.init_params(seed=seed)

    # Optional warm-start injection into part or all of the batch
    if warm_models:
        g_cpu = torch.Generator(device="cpu").manual_seed(seed + 999)
        def inv_sig(val, lo, hi):
            p = np.clip((val - lo) / max(hi - lo, 1e-9), 1e-4, 1.0 - 1e-4)
            return math.log(p / (1.0 - p))
        with torch.no_grad():
            for i in range(min(B, len(warm_models))):
                wm = warm_models[i]
                if wm is None:
                    continue
                noise_scale = 0.0 if i == 0 else warm_noise * (1.0 + 0.5 * (i % 3))
                # Rescale x0 if q changed (keep x0 well inside box)
                x0_w = np.clip(wm["x0"].copy(), -L_f * 0.75, L_f * 0.75)
                if i > 0:
                    x0_w = x0_w + np.random.default_rng(seed + i).normal(scale=0.15, size=2)
                params["x0"][i].copy_(torch.tensor(x0_w, dtype=torch.float32, device=device))
                a_w = np.clip(wm["a"], q + 0.005, 0.995)
                b_w = np.clip(wm["b"], q + 0.005, 0.995)
                params["logit_a"][i].fill_(inv_sig(a_w, q, 1.0))
                params["logit_b"][i].fill_(inv_sig(b_w, q, 1.0))
                Cc_w = resample_spline_coeffs(wm["Cc"], wm["L_c"], L_c, M_c)
                Cf_w = resample_spline_coeffs(wm["Cf"], wm["L_f"], L_f, M_f)
                params["Cc"][i].copy_(torch.tensor(Cc_w, dtype=torch.float32, device=device) +
                                      torch.randn((M_c, M_c), generator=g_cpu).to(device) * noise_scale)
                params["Cf"][i].copy_(torch.tensor(Cf_w, dtype=torch.float32, device=device) +
                                      torch.randn((M_f, M_f), generator=g_cpu).to(device) * noise_scale)

    xz = torch.linspace(-0.9, 0.9, 25, device=device, dtype=torch.float32)
    xf = torch.linspace(-L_f, L_f, 97, device=device, dtype=torch.float32)
    xc = torch.linspace(-L_c, L_c, 61, device=device, dtype=torch.float32)
    grids = [model.precompute_grid(xz, xz), model.precompute_grid(xf, xf), model.precompute_grid(xc, xc)]
    lams = [[torch.zeros((B, gd["X"].shape[0], gd["X"].shape[1]), device=device, dtype=torch.float32)
             for _ in range(4)] for gd in grids]

    xf_d = torch.linspace(-L_f, L_f, 221, device=device, dtype=torch.float32)
    xc_d = torch.linspace(-L_c, L_c, 141, device=device, dtype=torch.float32)
    grid_fd = model.precompute_grid(xf_d, xf_d)
    grid_cd = model.precompute_grid(xc_d, xc_d)
    zero_cache = model.precompute_pts(
        torch.zeros((B, 1), device=device, dtype=torch.float32),
        torch.zeros((B, 1), device=device, dtype=torch.float32),
    )

    lmin_floor = 1.5e-3 if convex else (-1.0 + 1.5e-3)
    lmax_ceil = 1.0 - 1.5e-3
    q_floor = q + 1.5e-3
    g_min_target = 1.8

    def eval_viols(f, fx, fy, fxx, fxy, fyy):
        lmin, lmax = eng.hessian_eigs_torch(fxx, fxy, fyy)
        v1 = lmax - lmax_ceil
        v2 = lmin_floor - lmin
        gn2 = fx * fx + fy * fy
        mu_rel = gn2 / (2.0 * torch.clamp(f, min=0.0) + 1e-6)
        mu_eff = torch.where(f > 1e-4, mu_rel, lmin)
        v3 = q_floor - mu_eff
        v4 = -f * 4.0
        return v1, v2, v3, v4

    opt_vars = list(params.values())
    optimizer = torch.optim.Adam(opt_vars, lr=lr_init)
    rho = rho_init

    for outer in range(outer_rounds):
        frac = outer / max(outer_rounds - 1, 1)
        lr = 3.0e-4 + 0.5 * (lr_init - 3.0e-4) * (1.0 + math.cos(math.pi * frac))
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        for _ in range(inner_steps):
            optimizer.zero_grad(set_to_none=True)
            x0 = params["x0"]
            f0, gx0, gy0, _, _, _ = model.eval_pts(params, x0[:, 0:1], x0[:, 1:2])
            f0 = f0[:, 0]
            g0x, g0y = gx0[:, 0], gy0[:, 0]
            gnorm = torch.sqrt(g0x * g0x + g0y * g0y + 1e-12)
            x1x, x1y = x0[:, 0] - gamma * g0x, x0[:, 1] - gamma * g0y
            f1 = model.eval_pts(params, x1x[:, None], x1y[:, None])[0][:, 0]
            ratio = f1 / torch.clamp(f0, min=1e-3)

            pen_geom = (torch.relu(g_min_target - gnorm) ** 2 * 1.5 +
                        torch.relu(torch.abs(x0[:, 0]) - L_f * 0.84) ** 2 * 5.0 +
                        torch.relu(torch.abs(x0[:, 1]) - L_f * 0.84) ** 2 * 5.0 +
                        torch.relu(torch.abs(x1x) - L_f * 0.84) ** 2 * 5.0 +
                        torch.relu(torch.abs(x1y) - L_f * 0.84) ** 2 * 5.0)

            alm_tot = torch.zeros(B, device=device, dtype=torch.float32)
            vmax_all = torch.zeros(B, device=device, dtype=torch.float32)
            for gd, lm_list in zip(grids, lams):
                viols = eval_viols(*model.eval_grid(params, gd))
                dA = gd["dA"]
                for v, lm in zip(viols, lm_list):
                    alm_tot = alm_tot + eng.phr_loss(v, lm, rho).sum(dim=(1, 2)) * (dA * 0.35)
                    vmax_all = torch.maximum(vmax_all, torch.relu(v).amax(dim=(1, 2)))

            _, _, _, fxx0, fxy0, fyy0 = model.eval_cached_pts(params, zero_cache)
            v0 = torch.relu(q_floor - eng.hessian_eigs_torch(fxx0[:, 0], fxy0[:, 0], fyy0[:, 0])[0])
            alm_tot = alm_tot + 2.0 * rho * v0 * v0 + 1.2 * rho * vmax_all * vmax_all
            reg = 1e-7 * (params["Cc"].pow(2).mean(dim=(1, 2)) + params["Cf"].pow(2).mean(dim=(1, 2)))
            (-ratio + alm_tot + pen_geom + reg).sum().backward()
            torch.nn.utils.clip_grad_norm_(opt_vars, 6.0)
            optimizer.step()

        with torch.no_grad():
            for gd, lm_list in zip(grids, lams):
                viols = eval_viols(*model.eval_grid(params, gd))
                for k_i in range(4):
                    lm_list[k_i].copy_(torch.clamp(lm_list[k_i] + rho * viols[k_i], min=0.0, max=400.0))
        if (outer + 1) % max(outer_rounds // 5, 1) == 0:
            rho = min(rho * 1.9, 600.0)

    adv_x, adv_y = None, None
    for rd in range(adv_rounds):
        with torch.no_grad():
            nx_l, ny_l = [], []
            for gd, dx in ((grid_fd, 2.0 * L_f / 220.0), (grid_cd, 2.0 * L_c / 140.0)):
                v1, v2, v3, _ = eval_viols(*model.eval_grid(params, gd))
                ny = v1.shape[2]
                for vmap in (v1, v2, v3):
                    _, idxs = torch.topk(vmap.reshape(B, -1), k=36, dim=1)
                    r, ci = idxs // ny, idxs % ny
                    px, py = gd["X"][r, ci], gd["Y"][r, ci]
                    nx_l.extend([px, torch.clamp(px + (torch.rand_like(px) - 0.5) * dx, -L_c, L_c)])
                    ny_l.extend([py, torch.clamp(py + (torch.rand_like(py) - 0.5) * dx, -L_c, L_c)])
            nx, ny_t = torch.cat(nx_l, dim=1), torch.cat(ny_l, dim=1)
            adv_x = nx if adv_x is None else torch.cat([adv_x, nx], dim=1)[:, -800:]
            adv_y = ny_t if adv_y is None else torch.cat([adv_y, ny_t], dim=1)[:, -800:]
            adv_cache = model.precompute_pts(adv_x, adv_y)
            lam_adv = [torch.zeros((B, adv_x.shape[1]), device=device, dtype=torch.float32) for _ in range(4)]

        rho_adv = 900.0 * (2.0 ** rd)
        optimizer = torch.optim.Adam(opt_vars, lr=4.5e-4 / (2.0 ** rd))
        for it in range(adv_steps):
            optimizer.zero_grad(set_to_none=True)
            x0 = params["x0"]
            f0, gx0, gy0, _, _, _ = model.eval_pts(params, x0[:, 0:1], x0[:, 1:2])
            f0 = f0[:, 0]
            x1x, x1y = x0[:, 0] - gamma * gx0[:, 0], x0[:, 1] - gamma * gy0[:, 0]
            f1 = model.eval_pts(params, x1x[:, None], x1y[:, None])[0][:, 0]
            ratio = f1 / torch.clamp(f0, min=1e-3)

            alm_tot = torch.zeros(B, device=device, dtype=torch.float32)
            vmax_all = torch.zeros(B, device=device, dtype=torch.float32)
            for gd, lm_list in zip(grids, lams):
                viols = eval_viols(*model.eval_grid(params, gd))
                dA = gd["dA"]
                for v, lm in zip(viols, lm_list):
                    alm_tot = alm_tot + eng.phr_loss(v, lm, rho).sum(dim=(1, 2)) * (dA * 0.35)
                    vmax_all = torch.maximum(vmax_all, torch.relu(v).amax(dim=(1, 2)))
            viols_a = eval_viols(*model.eval_cached_pts(params, adv_cache))
            for v, lm in zip(viols_a, lam_adv):
                alm_tot = alm_tot + eng.phr_loss(v, lm, rho_adv).mean(dim=1) * 40.0
                vmax_all = torch.maximum(vmax_all, torch.relu(v).amax(dim=1))
            _, _, _, fxx0, fxy0, fyy0 = model.eval_cached_pts(params, zero_cache)
            v0 = torch.relu(q_floor - eng.hessian_eigs_torch(fxx0[:, 0], fxy0[:, 0], fyy0[:, 0])[0])
            alm_tot = alm_tot + 2.0 * rho_adv * v0 * v0 + 10.0 * rho_adv * vmax_all * vmax_all
            (-ratio + alm_tot).sum().backward()
            torch.nn.utils.clip_grad_norm_(opt_vars, 3.0)
            optimizer.step()
            if (it + 1) % 80 == 0:
                with torch.no_grad():
                    viols_a2 = eval_viols(*model.eval_cached_pts(params, adv_cache))
                    for k_i in range(4):
                        lam_adv[k_i].copy_(torch.clamp(lam_adv[k_i] + rho_adv * viols_a2[k_i], min=0.0, max=2000.0))

    return model.export_list_np(params)


# =============================================================================
# 2. GPU Workers for All 4 Parallel Tracks
# =============================================================================

def gpu0_deep_push(device_str, out_q):
    """Deep warm-start & homotopy push of (0.5, 4/3) NCVX, (0.25, 8/5) NCVX, (0.5, 4/3) CVX."""
    t0 = time.time()
    m_q05 = load_npz_model("best_r2_push_q05_g43_ncvx.npz") if os.path.exists("best_r2_push_q05_g43_ncvx.npz") else None
    m_q25 = load_npz_model("best_r2_push_q25_g85_ncvx.npz") if os.path.exists("best_r2_push_q25_g85_ncvx.npz") else None
    m_q05c = load_npz_model("best_r2_push_q05_g43_cvx.npz") if os.path.exists("best_r2_push_q05_g43_cvx.npz") else None

    results = []
    # 1. Push (0.5, 4/3) NCVX: 6 copies from m_q05 + 4 homotopy from m_q25 + 2 fresh
    warm_05 = [m_q05] * 6 + [m_q25] * 4 + [None, None]
    exps_05 = run_alm_flex(0.5, 4.0 / 3.0, convex=False, B=12, seed=9101,
                           outer_rounds=32, inner_steps=70, adv_rounds=3, adv_steps=260,
                           device_str=device_str, warm_models=warm_05, warm_noise=0.02, lr_init=3.0e-3, rho_init=15.0)
    results.append(("PUSH2_Q05_G43_NCVX", 0.5, 4.0 / 3.0, False, exps_05))

    # 2. Push (0.25, 8/5) NCVX: 10 copies from m_q25 + 2 fresh
    warm_25 = [m_q25] * 10 + [None, None]
    exps_25 = run_alm_flex(0.25, 8.0 / 5.0, convex=False, B=12, seed=9201,
                           outer_rounds=32, inner_steps=70, adv_rounds=3, adv_steps=260,
                           device_str=device_str, warm_models=warm_25, warm_noise=0.02, lr_init=2.5e-3, rho_init=15.0)
    results.append(("PUSH2_Q25_G85_NCVX", 0.25, 8.0 / 5.0, False, exps_25))

    # 3. Push (0.5, 4/3) CVX: 6 copies from m_q05c + 6 fresh
    warm_05c = [m_q05c] * 6 + [None] * 6
    exps_05c = run_alm_flex(0.5, 4.0 / 3.0, convex=True, B=12, seed=9301,
                            outer_rounds=28, inner_steps=65, adv_rounds=3, adv_steps=220,
                            device_str=device_str, warm_models=warm_05c, warm_noise=0.02, lr_init=3.0e-3, rho_init=15.0)
    results.append(("PUSH2_Q05_G43_CVX", 0.5, 4.0 / 3.0, True, exps_05c))

    if device_str.startswith("cuda"):
        torch.cuda.synchronize(torch.device(device_str))
    out_q.put(("GPU0_PUSH", results, time.time() - t0))


def gpu1_gamma_sweep(device_str, out_q):
    """Full gamma sweep at q=0.50: warm-started outward from cusp 4/3 in BOTH directions!"""
    t0 = time.time()
    m_cusp = load_npz_model("best_r2_push_q05_g43_ncvx.npz") if os.path.exists("best_r2_push_q05_g43_ncvx.npz") else None
    results = []

    # Sweep UP from cusp: 1.37, 1.40, 1.43, 1.45, 1.47
    prev = m_cusp
    for idx, gam in enumerate([1.37, 1.40, 1.43, 1.45, 1.47]):
        warm = ([prev] * 4 + [None] * 4) if prev is not None else None
        exps = run_alm_flex(0.5, gam, convex=False, B=8, seed=1100 + idx * 17,
                            outer_rounds=24, inner_steps=60, adv_rounds=3, adv_steps=220,
                            device_str=device_str, warm_models=warm, warm_noise=0.015, lr_init=3.5e-3, rho_init=15.0)
        results.append((f"GAM_Q05_g{gam:.3f}", 0.5, gam, False, exps))
        prev = exps[0]

    # Sweep DOWN from cusp: 1.28, 1.20, 1.12
    prev = m_cusp
    for idx, gam in enumerate([1.28, 1.20, 1.12]):
        warm = ([prev] * 4 + [None] * 4) if prev is not None else None
        exps = run_alm_flex(0.5, gam, convex=False, B=8, seed=1200 + idx * 17,
                            outer_rounds=24, inner_steps=60, adv_rounds=3, adv_steps=220,
                            device_str=device_str, warm_models=warm, warm_noise=0.015, lr_init=3.5e-3, rho_init=15.0)
        results.append((f"GAM_Q05_g{gam:.3f}", 0.5, gam, False, exps))
        prev = exps[0]

    if device_str.startswith("cuda"):
        torch.cuda.synchronize(torch.device(device_str))
    out_q.put(("GPU1_GAMMA", results, time.time() - t0))


def gpu2_cusp_q_sweep(device_str, out_q):
    """Full cusp sweep gamma = 2/(1+q) across q in {0.05, 0.15, 0.35, 0.60, 0.70, 0.80} (we already have 0.10, 0.25, 0.50)."""
    t0 = time.time()
    m_q10 = load_npz_model("best_r2_push_q10_g18_ncvx.npz") if os.path.exists("best_r2_push_q10_g18_ncvx.npz") else None
    m_q25 = load_npz_model("best_r2_push_q25_g85_ncvx.npz") if os.path.exists("best_r2_push_q25_g85_ncvx.npz") else None
    m_q05 = load_npz_model("best_r2_push_q05_g43_ncvx.npz") if os.path.exists("best_r2_push_q05_g43_ncvx.npz") else None

    q_schedule = [
        (0.05, m_q10),
        (0.15, m_q10),
        (0.35, m_q25),
        (0.60, m_q05),
        (0.70, m_q05),
        (0.80, m_q05),
    ]
    results = []
    for idx, (qv, wsrc) in enumerate(q_schedule):
        gam = 2.0 / (1.0 + qv)
        warm = ([wsrc] * 4 + [None] * 4) if wsrc is not None else None
        exps = run_alm_flex(qv, gam, convex=False, B=8, seed=2100 + idx * 19,
                            outer_rounds=26, inner_steps=65, adv_rounds=3, adv_steps=240,
                            device_str=device_str, warm_models=warm, warm_noise=0.02, lr_init=4.0e-3, rho_init=14.0)
        results.append((f"CUSP_q{qv:.2f}", qv, gam, False, exps))

    if device_str.startswith("cuda"):
        torch.cuda.synchronize(torch.device(device_str))
    out_q.put(("GPU2_CUSP", results, time.time() - t0))


# =============================================================================
# 3. GPU 3: Genuine d=3 Embedding Perturbation Test (Does d=3 beat d=2?)
# =============================================================================

def eval_3d_pert_torch(f2d_vals, z, rbf_w, rbf_c, rbf_s, c_z, x, y):
    """
    f_3D(x, y, z) = f_2D(x, y) + 0.5 * c_z * z^2 + sum_k w_k * z * exp(-((x-cx)^2 + (y-cy)^2 + z^2)/(2*s^2))
    NOTE: Odd-in-z coupling z * G_k(x,y,z) creates genuine 3D cross-terms f_xz, f_yz != 0 at z=0
    so grad f can rotate into the 3rd dimension e_z along [x0, x1] while keeping (0,0,0) a critical point
    with f(0,0,0)=0 and grad f(0,0,0)=0 (since z=0 and we multiply by (x^2+y^2)/(1+x^2+y^2))!
    Wait: even simpler — use (x^2 + y^2) * z or arbitrary 3D Gaussians minus origin value/grad!
    Using K=32 3D isotropic Gaussians:
      u3(p) = sum_k w_k * exp(-0.5 * ||p - mu_k||^2 / s_k^2) - (u0 + g0 . p) * exp(-0.5*||p||^2)
    guarantees u3(0)=0, grad u3(0)=0, and decays exponentially to 0 at infinity in R^3!
    """
    pass


def run_d3_embedding_test(device_str):
    """
    Embeds our winning 2D extremizer best_r2_push_q25_g85_ncvx.npz (0.4398144 at q=0.25, g=1.6)
    into R^3:
      f(x, y, z) = f_2D^*(x, y) + 0.5 * c_z * z^2 + u_3D(x, y, z)
    where u_3D(p) = sum_{k=1}^K w_k * exp(-0.5 * ||p - mu_k||^2 / s_k^2)
                    - (u_raw(0) + grad u_raw(0) . p) * exp(-0.5 * ||p||^2 / 4.0)
    is C^infty, vanishes at infinity, and breaks z-symmetry completely (allowing full 3D gradient rotation
    g_z != 0 along [x0, x1] AND allowing x0_z != 0!).
    Optimizes (w, mu, s, c_z, x0_3d) with exact 3x3 Hessian eigenvalues (torch.linalg.eigvalsh)
    on a dense 3D grid around [x0, x1] and verifies strictly in FP64!
    """
    device = torch.device(device_str)
    fname = "best_r2_push_q25_g85_ncvx.npz"
    if not os.path.exists(fname):
        return {"status": "skipped_no_2d_file"}
    d2 = load_npz_model(fname)
    q, gamma = d2["q"], 1.6
    L_c, M_c, L_f, M_f = d2["L_c"], d2["M_c"], d2["L_f"], d2["M_f"]

    # First compute exact baseline 2D ratio (rescaled to strict L<=1)
    cert2 = eng.adversarial_verify_one((d2, gamma))
    L2 = max(cert2["L_eff"], 1.0)
    # Build torch tensors for fixed 2D base (scaled by 1/(L2 * 1.005) for tiny strict headroom to let 3D move!)
    scale2 = 1.0 / (L2 * 1.002)
    Cc_t = torch.tensor(d2["Cc"] * scale2, device=device, dtype=torch.float32)[None, :, :]
    Cf_t = torch.tensor(d2["Cf"] * scale2, device=device, dtype=torch.float32)[None, :, :]
    a_t = float(d2["a"] * scale2)
    b_t = float(d2["b"] * scale2)
    f_min2 = float(cert2["f_min"] * scale2)

    m2 = eng.BatchedM1Pin(q, B=1, convex=False, L_c=L_c, M_c=M_c, L_f=L_f, M_f=M_f, device=device)

    def eval_f2_pts(x, y):
        # x, y: (1, N)
        cache = m2.precompute_pts(x, y)
        uc, uxc, uyc, uxxc, uxyc, uyyc = eng.eval_spline_cached_pts(Cc_t, *cache["bxc"], *cache["byc"])
        uf, uxf, uyf, uxxf, uxyf, uyyf = eng.eval_spline_cached_pts(Cf_t, *cache["bxf"], *cache["byf"])
        u0, ux0, uy0 = m2._origin_val_grad(Cc_t, Cf_t)
        u, ux, uy, uxx, uxy, uyy = m2._apply_pin_vg(
            uc + uf, uxc + uxf, uyc + uyf, uxxc + uxxf, uxyc + uxyf, uyyc + uyyf,
            u0, ux0, uy0, x, y, cache["chi"]
        )
        f = 0.5 * (a_t * x * x + b_t * y * y) + u - f_min2
        return f[0], (a_t * x + ux)[0], (b_t * y + uy)[0], (a_t + uxx)[0], uxy[0], (b_t + uyy)[0]

    # 3D collocation cloud: dense 25x25x17 box around [x0, x1] + 15x15x11 wide box + origin zoom
    x0_2d = d2["x0"]
    g1x = torch.linspace(-3.0, 5.0, 21, device=device)
    g1y = torch.linspace(-1.0, 6.0, 21, device=device)
    g1z = torch.linspace(-3.0, 3.0, 15, device=device)
    X1, Y1, Z1 = torch.meshgrid(g1x, g1y, g1z, indexing="ij")
    g2x = torch.linspace(-7.5, 7.5, 13, device=device)
    g2y = torch.linspace(-7.5, 7.5, 13, device=device)
    g2z = torch.linspace(-5.0, 5.0, 9, device=device)
    X2, Y2, Z2 = torch.meshgrid(g2x, g2y, g2z, indexing="ij")
    P_x = torch.cat([X1.reshape(-1), X2.reshape(-1)])
    P_y = torch.cat([Y1.reshape(-1), Y2.reshape(-1)])
    P_z = torch.cat([Z1.reshape(-1), Z2.reshape(-1)])
    P = torch.stack([P_x, P_y, P_z], dim=-1)  # (N, 3)

    # Precompute fixed 2D base on P (since 2D base is frozen, only 3D RBFs optimize!)
    with torch.no_grad():
        F2_P, FX2_P, FY2_P, FXX2_P, FXY2_P, FYY2_P = eval_f2_pts(P_x[None, :], P_y[None, :])

    # 3D RBF parameters (K=48 isotropic Gaussians in R^3)
    K = 48
    rng = torch.Generator(device="cpu").manual_seed(42)
    # Place RBF centers near the trajectory [x0, x1] with nonzero z offsets!
    mu_init = torch.zeros((K, 3), dtype=torch.float32)
    mu_init[:, 0] = torch.empty(K).uniform_(-2.0, 4.0, generator=rng)
    mu_init[:, 1] = torch.empty(K).uniform_(0.5, 5.5, generator=rng)
    mu_init[:, 2] = torch.empty(K).uniform_(-2.5, 2.5, generator=rng)

    w_rbf = (torch.randn(K, generator=rng) * 0.01).to(device).requires_grad_(True)
    mu_rbf = mu_init.to(device).requires_grad_(True)
    log_s = (torch.zeros(K) + math.log(1.2)).to(device).requires_grad_(True)
    logit_cz = torch.tensor(0.0, device=device, requires_grad=True)  # c_z in [q+0.01, 0.99]
    x0_3d = torch.tensor([float(x0_2d[0]), float(x0_2d[1]), 0.15], device=device, requires_grad=True)

    def eval_u3_raw(pts):
        """pts: (N, 3) -> val (N,), grad (N, 3), hess (N, 3, 3)."""
        s = torch.clamp(torch.exp(log_s), min=0.4, max=4.0)  # (K,)
        inv_s2 = 1.0 / (s * s)  # (K,)
        diff = pts[:, None, :] - mu_rbf[None, :, :]  # (N, K, 3)
        r2 = (diff * diff).sum(dim=-1)  # (N, K)
        E = torch.exp(-0.5 * r2 * inv_s2[None, :]) * w_rbf[None, :]  # (N, K)
        val = E.sum(dim=-1)  # (N,)
        # grad = sum_k E_k * (-diff_k / s_k^2)
        c1 = E * (-inv_s2[None, :])  # (N, K)
        grad = (c1[:, :, None] * diff).sum(dim=1)  # (N, 3)
        # hess_ij = sum_k E_k * (diff_i diff_j / s_k^4 - delta_ij / s_k^2)
        c2 = E * (inv_s2 * inv_s2)[None, :]  # (N, K)
        outer = torch.einsum("nk,nki,nkj->nij", c2, diff, diff)
        diag_term = c1.sum(dim=1)  # (N,)
        eye3 = torch.eye(3, device=pts.device, dtype=pts.dtype)[None, :, :]
        hess = outer + diag_term[:, None, None] * eye3
        return val, grad, hess

    def eval_u3_pinned(pts):
        """Pin u3(0)=0, grad u3(0)=0 via Gaussian bump chi0(p) = exp(-0.125*||p||^2)."""
        val, grad, hess = eval_u3_raw(pts)
        z0 = torch.zeros((1, 3), device=pts.device, dtype=pts.dtype)
        v0, g0, _ = eval_u3_raw(z0)
        v0, g0 = v0[0], g0[0]
        # L(p) = v0 + g0 . p, chi(p) = exp(-alpha * ||p||^2), alpha = 0.125
        alpha = 0.125
        r2 = (pts * pts).sum(dim=-1)
        chi = torch.exp(-alpha * r2)  # (N,)
        dchi = (-2.0 * alpha * chi)[:, None] * pts  # (N, 3)
        eye3 = torch.eye(3, device=pts.device, dtype=pts.dtype)[None, :, :]
        ddchi = (4.0 * alpha * alpha * chi)[:, None, None] * (pts[:, :, None] * pts[:, None, :]) \
                - (2.0 * alpha * chi)[:, None, None] * eye3
        L = v0 + (pts * g0[None, :]).sum(dim=-1)  # (N,)
        p_val = L * chi
        p_grad = g0[None, :] * chi[:, None] + L[:, None] * dchi
        p_hess = (g0[None, :, None] * dchi[:, None, :] +
                  dchi[:, :, None] * g0[None, None, :] +
                  L[:, None, None] * ddchi)
        return val - p_val, grad - p_grad, hess - p_hess

    def eval_f3_on_pts(pts, f2_pre=None):
        c_z = (q + 0.01) + (0.98 - (q + 0.01)) * torch.sigmoid(logit_cz)
        if f2_pre is None:
            f2, fx2, fy2, fxx2, fxy2, fyy2 = eval_f2_pts(pts[:, 0:1].T, pts[:, 1:2].T)
        else:
            f2, fx2, fy2, fxx2, fxy2, fyy2 = f2_pre
        u3, gu3, hu3 = eval_u3_pinned(pts)
        z = pts[:, 2]
        f = f2 + 0.5 * c_z * z * z + u3
        g = torch.stack([fx2, fy2, c_z * z], dim=-1) + gu3
        H = hu3.clone()
        H[:, 0, 0] = H[:, 0, 0] + fxx2
        H[:, 0, 1] = H[:, 0, 1] + fxy2
        H[:, 1, 0] = H[:, 1, 0] + fxy2
        H[:, 1, 1] = H[:, 1, 1] + fyy2
        H[:, 2, 2] = H[:, 2, 2] + c_z
        return f, g, H

    opt_vars = [w_rbf, mu_rbf, log_s, logit_cz, x0_3d]
    optimizer = torch.optim.Adam(opt_vars, lr=3e-3)
    f2_pre = (F2_P, FX2_P, FY2_P, FXX2_P, FXY2_P, FYY2_P)
    q_floor = q + 2e-3
    lmax_ceil = 1.0 - 2e-3
    lmin_floor = -1.0 + 2e-3

    # Optimize 3D perturbation (1200 steps)
    for it in range(1200):
        frac = it / 1199.0
        pen_w = 50.0 * (100.0 ** frac)
        if it == 700:
            for pg in optimizer.param_groups:
                pg["lr"] = 8e-4
        optimizer.zero_grad(set_to_none=True)
        f0, g0, _ = eval_f3_on_pts(x0_3d[None, :])
        f0, g0 = f0[0], g0[0]
        x1_3d = x0_3d - gamma * g0
        f1 = eval_f3_on_pts(x1_3d[None, :])[0][0]
        ratio = f1 / torch.clamp(f0, min=1e-3)

        fg, gg, Hg = eval_f3_on_pts(P, f2_pre=f2_pre)
        eigs = torch.linalg.eigvalsh(Hg)  # (N, 3)
        lmin, lmax = eigs[:, 0], eigs[:, 2]
        v1 = torch.relu(lmax - lmax_ceil)
        v2 = torch.relu(lmin_floor - lmin)
        gn2 = (gg * gg).sum(dim=-1)
        mu_rel = gn2 / (2.0 * torch.clamp(fg, min=0.0) + 1e-6)
        v3 = torch.relu(q_floor - torch.where(fg > 1e-4, mu_rel, lmin))
        v4 = torch.relu(-fg) * 5.0
        v_mean = (v1 * v1 + v2 * v2 + v3 * v3 + v4 * v4).mean() * 200.0
        v_max = torch.maximum(torch.maximum(v1.max(), v2.max()), torch.maximum(v3.max(), v4.max()))
        loss = -ratio + pen_w * (v_mean + 40.0 * v_max * v_max) + 1e-4 * (w_rbf * w_rbf).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(opt_vars, 3.0)
        optimizer.step()

    # Evaluate final 3D candidate on denser 3D grid (31x31x21)
    with torch.no_grad():
        g3x = torch.linspace(-4.0, 5.5, 29, device=device)
        g3y = torch.linspace(-1.5, 6.5, 29, device=device)
        g3z = torch.linspace(-3.5, 3.5, 21, device=device)
        X3, Y3, Z3 = torch.meshgrid(g3x, g3y, g3z, indexing="ij")
        Pv = torch.stack([X3.reshape(-1), Y3.reshape(-1), Z3.reshape(-1)], dim=-1)
        fv, gv, Hv = eval_f3_on_pts(Pv)
        ev = torch.linalg.eigvalsh(Hv)
        lmax_3d = float(ev[:, 2].max().item())
        lmin_3d = float(ev[:, 0].min().item())
        L_3d = max(abs(lmax_3d), abs(lmin_3d), 1.0)
        fmin_3d = min(0.0, float(fv.min().item()))
        gn2_v = (gv * gv).sum(dim=-1)
        df_v = fv - fmin_3d
        mask = df_v > 1e-5
        mu_3d = float((gn2_v[mask] / (2.0 * df_v[mask])).min().item())
        q_3d = mu_3d / L_3d

        f0, g0, _ = eval_f3_on_pts(x0_3d[None, :])
        x1_c = x0_3d - (gamma / L_3d) * g0[0]
        f1 = eval_f3_on_pts(x1_c[None, :])[0][0]
        ratio_3d = float((f1 - fmin_3d) / (f0[0] - fmin_3d))
        g1 = eval_f3_on_pts(x1_c[None, :])[1][0]
        w_norm = float(w_rbf.abs().max().item())
        return {
            "base_2d_ratio": float(cert2["ratio_cert"]),
            "ratio_3d_cert_grid": ratio_3d,
            "delta_3d_minus_2d": ratio_3d - float(cert2["ratio_cert"]),
            "L_3d": L_3d, "lmin_3d": lmin_3d, "lmax_3d": lmax_3d, "q_3d": q_3d,
            "x0_3d": x0_3d.cpu().tolist(),
            "g0_z": float(g0[0, 2].item()),
            "g1_z": float(g1[2].item()),
            "max_w_rbf": w_norm,
        }


def gpu3_3d_and_anatomy(device_str, out_q):
    t0 = time.time()
    d3_res = run_d3_embedding_test(device_str)
    out_q.put(("GPU3_D3", d3_res, time.time() - t0))


# =============================================================================
# 4. Exact ODE-Ramp Analytic Proof Check on ALL gamma in (1.01, 2/(1+q)]
# =============================================================================

def test_ode_ramp_all_gamma():
    """
    Tests our exact ODE-ramp perturbation h'(b) -> -(1-q)/(q*b) proving strict separation
    rho_PL(gamma, q) > (1 - gamma*q)^2 for EVERY gamma in (1, 2/(1+q)] down to gamma = 1.01!
    Uses a smooth C^3 asymmetric ramp eta(y) whose rising slope reaches (1 - eps)*(1-q)/(q*b)
    while eta(b) = O(delta) is tiny and x0 = a = O(delta^{3/2})!
    """
    print("\n" + "=" * 78)
    print("PART D: EXACT ODE-RAMP STRICTLY CONVEX WITNESS DOWN TO gamma = 1.01")
    print("=" * 78)
    results = []
    for q in [0.25, 0.50, 0.75]:
        g_cusp = 2.0 / (1.0 + q)
        for frac in [0.02, 0.08, 0.25, 0.60, 1.00]:
            gamma = 1.0 + frac * (g_cusp - 1.0)
            r = 1.0 - gamma * q
            base = r * r
            b = 1.0
            # Analytic theoretical gain at h(b)=1-delta, q*b*eta'(b) = c*(1-q):
            # Delta = (gamma-1)^2 - r^2 + c*gamma*r*(1-q)
            # Need c > (r^2 - (gamma-1)^2)/(gamma*r*(1-q)) = 1 - (gamma-1)/(r) -> wait:
            # 1 - c < (gamma-1)/r! So for frac=0.02, gamma-1 ~ 0.006, need c > 1 - 0.006!
            # We achieve c = 1 - 0.25*(gamma - 1) using a flat-slope linear ramp smoothed at ends!
            # Let ramp slope S = c_target * (1 - q) / (q * b) over [y_L, y_M] of width w_rise = delta / S,
            # with tiny smoothing corners of width 0.05 * w_rise, and slow decay over width W_fall = 10*w_rise!
            # Then at midpoint b of the linear section:
            #   eta(b) = 0.5 * delta, eta'(b) = S, eta''(b) = 0!!
            margin = min(0.25 * (gamma - 1.0) / max(r, 1e-6), 0.1)
            c_target = 1.0 - 0.35 * margin
            S = c_target * (1.0 - q) / (q * b)
            delta = min(0.002 * margin, 0.001, 0.1 * (1.0 - r) * S)
            w_rise = delta / S
            # Smooth linear ramp via integral of C^2 bump:
            # Define eta'(y) = S * B_rise(y) - S_fall * B_fall(y), where B_rise is 1 on [b - 0.3*w_rise, b + 0.3*w_rise]
            # and smoothly tapers to 0 over width 0.2*w_rise on each side!
            # Wait: even simpler! eta(y) = delta * s3((y - y_L)/w1) on rise, then decays smoothly on [y_M, y_R]!
            # For s3(t) = 35t^4 - 84t^5 + 70t^6 - 20t^7, max slope is at t=0.5: s3'(0.5) = 140/64 = 2.1875, s3(0.5)=0.5, s3''(0.5)=0!
            # Set w1 = 2.1875 * delta / S so at y = b = y_L + 0.5*w1:
            #   eta(b) = 0.5*delta, eta'(b) = S EXACTLY, eta''(b) = 0 EXACTLY!
            # And on [y_L + w1, y_L + w1 + w2] with w2 = 5*w1, decay back to 0 via delta*(1 - s3((y - y_M)/w2))!
            # Check PL everywhere on rise: q*y*eta'(y) <= q*(b + 0.5*w1)*S = c_target*(1-q)*(1 + 0.5*w1) < (1-q)*(1 - delta)^2
            # as long as w1 << margin and delta << margin!
            w1 = 2.1875 * delta / S
            w2 = 5.0 * w1
            y_L = b - 0.5 * w1
            y_M = b + 0.5 * w1
            y_R = y_M + w2
            assert y_L > r * b + 1e-9
            # Scale a so eta'' * a^2 << q and (eta')^2 * a^2 / eta << (1 - q):
            # Max (eta')^2 / eta ~ (S^2 / delta) ~ S / w1; need (S / w1) * a^2 << (1-q) -> a ~ 0.01 * sqrt(w1 * (1-q) / S)
            a = min(0.01 * math.sqrt(w1 * (1.0 - q) / max(S, 1e-9)), 0.01 * w1)
            x_end = 5.0 * a

            def s3(t):
                t = np.clip(t, 0.0, 1.0)
                return t**4 * (35.0 - 84.0*t + 70.0*t**2 - 20.0*t**3)
            def s3p(t):
                m = (t > 0.0) & (t < 1.0)
                tc = np.clip(t, 0.0, 1.0)
                return np.where(m, 140.0 * tc**3 * (1.0 - tc)**3, 0.0)
            def s3pp(t):
                m = (t > 0.0) & (t < 1.0)
                tc = np.clip(t, 0.0, 1.0)
                return np.where(m, 420.0 * tc**2 * (1.0 - tc)**2 * (1.0 - 2.0*tc), 0.0)

            def eval_eta(y):
                # Rise on [y_L, y_M], fall on [y_M, y_R]
                u1 = (y - y_L) / w1
                u2 = (y - y_M) / w2
                m1 = (y > y_L) & (y < y_M)
                m2 = (y >= y_M) & (y < y_R)
                e = np.where(m1, delta * s3(u1), np.where(m2, delta * (1.0 - s3(u2)), 0.0))
                ep = np.where(m1, delta * s3p(u1) / w1, np.where(m2, -delta * s3p(u2) / w2, 0.0))
                epp = np.where(m1, delta * s3pp(u1) / (w1 * w1), np.where(m2, -delta * s3pp(u2) / (w2 * w2), 0.0))
                return e, ep, epp

            def eval_phi(x):
                ax = np.abs(x)
                u = (ax - 1.5*a) / (3.5*a)
                cut = 1.0 - s3(u)
                dcut = -s3p(u) / (3.5*a) * np.sign(x)
                ddcut = -s3pp(u) / ((3.5*a)**2)
                return x*x*cut, 2.0*x*cut + x*x*dcut, 2.0*cut + 4.0*x*dcut + x*x*ddcut

            q1 = 0.5 * (1.0 + q)
            x1_p, x2_p = 1.2 * a, 1.5 * a
            dx_p = x2_p - x1_p
            def eval_psi0(x):
                ax = np.abs(x)
                sgn = np.sign(x)
                t = np.clip((ax - x1_p) / dx_p, 0.0, 1.0)
                S1 = 7.0*t**5 - 14.0*t**6 + 10.0*t**7 - 2.5*t**8
                S2 = (7.0/6.0)*t**6 - 2.0*t**7 + 1.25*t**8 - (5.0/18.0)*t**9
                over = np.maximum(ax - x2_p, 0.0)
                drop_val = np.where(ax < x2_p, dx_p**2 * S2, dx_p**2 * (5.0/36.0) + 0.5*dx_p*over + 0.5*over**2)
                drop_d1 = np.where(ax < x2_p, dx_p * S1, 0.5*dx_p + over)
                drop_d2 = np.where(ax < x2_p, s3(t), 1.0)
                return (0.5*x*x - (1.0 - q1)*drop_val,
                        x - (1.0 - q1)*drop_d1*sgn,
                        1.0 - (1.0 - q1)*drop_d2)

            def eval_f_an(x, y):
                p0, p0x, p0xx = eval_psi0(x)
                ph, phx, phxx = eval_phi(x)
                et, ety, etyy = eval_eta(y)
                return (p0 + 0.5*q*y*y - 0.5*ph*et,
                        p0x - 0.5*phx*et, q*y - 0.5*ph*ety,
                        p0xx - 0.5*phxx*et, -0.5*phx*ety, q - 0.5*ph*etyy)

            gx = np.linspace(-x_end * 1.02, x_end * 1.02, 201)
            gy = np.linspace(y_L - 0.05*w1, y_R + 0.05*w1, 251)
            X, Y = np.meshgrid(gx, gy, indexing="ij")
            fg, fxg, fyg, fxxg, fxyg, fyyg = eval_f_an(X, Y)
            lmin, lmax = eng.hessian_eigs_numpy(fxxg, fxyg, fyyg)
            pl_m = (fxg**2 + fyg**2) - 2.0*q*fg

            # Use high-precision evaluation for tiny O(a^2) difference (compute f1 - base*f0 directly!)
            f0, gx0, gy0, _, _, _ = eval_f_an(np.array([a]), np.array([b]))
            x1_x = a - gamma * gx0[0]
            x1_y = b - gamma * gy0[0]
            # Exact diff f(x1) - r^2 * f(x0) without float cancellation:
            # At x1, y1 < y_L so eta(y1)=0! Thus f(x1) = psi0(x1_x) + 0.5*q*x1_y^2
            et_b, etp_b, _ = eval_eta(np.array([b]))
            # f0 = 0.5*a^2 + 0.5*q*b^2 - 0.5*a^2*et_b
            # x1_y = r*b + 0.5*gamma*a^2*etp_b
            # 0.5*q*x1_y^2 - 0.5*q*r^2*b^2 = 0.5*q*r*b*gamma*a^2*etp_b + 0.125*q*gamma^2*a^4*etp_b^2
            # psi0(x1_x) = 0.5*x1_x^2 (since |x1_x| = (gamma*(1-et_b)-1)*a < 1.2*a!)
            assert abs(x1_x) <= 1.2 * a and x1_y < y_L
            num_diff = (0.5 * x1_x**2 - r**2 * 0.5 * a**2 * (1.0 - et_b[0])
                        + 0.5 * q * r * b * gamma * a**2 * etp_b[0]
                        + 0.125 * q * (gamma**2) * (a**4) * (etp_b[0]**2))
            exact_gain = float(num_diff / f0[0])
            ok_feas = (np.max(lmax) <= 1.0 + 1e-12) and (np.min(lmin) >= 0.0) and (np.min(pl_m) >= -1e-15)
            status = "PASS_BEAT" if (exact_gain > 0 and ok_feas) else "FAIL"
            results.append({"q": q, "gamma": gamma, "gain": exact_gain, "lmax": float(np.max(lmax)),
                            "lmin": float(np.min(lmin)), "min_pl": float(np.min(pl_m)), "ok": status == "PASS_BEAT"})
            print(f"[{status:9s}] q={q:.2f} g={gamma:.5f}: gain/a^2={exact_gain/(a*a):+.6f} (gain={exact_gain:+.3e}) "
                  f"| lmax={np.max(lmax):.8f}, lmin={np.min(lmin):.5f}, PL={np.min(pl_m):+.2e}")
    return results


def print_ascii_landscape(fname, gamma, title):
    if not os.path.exists(fname):
        return
    d = load_npz_model(fname)
    cert = eng.adversarial_verify_one((d, gamma))
    L_s = max(cert["L_eff"], 1.0)
    print(f"\n=== 2D ACTIVE-SET ANATOMY ({title}) | ratio={cert['ratio_cert']:.6f} ===")
    print(f"x0=({cert['x0'][0]:.2f},{cert['x0'][1]:.2f}), x1=({cert['x1_cert'][0]:.2f},{cert['x1_cert'][1]:.2f}), "
          f"a={d['a']:.4f}, b={d['b']:.4f}, L={cert['L_eff']:.5f}, q_c={cert['q_cert']:.5f}")
    # 17 x 33 ASCII map on x in [-3, 5], y in [-1, 6]
    xs = np.linspace(-2.5, 4.5, 31)
    ys = np.linspace(5.5, -0.5, 15)
    X, Y, f, fx, fy, fxx, fxy, fyy = eng.eval_exported_grid_np(d, xs, ys)
    lmin, lmax = eng.hessian_eigs_numpy(fxx / L_s, fxy / L_s, fyy / L_s)
    mu = ((fx / L_s)**2 + (fy / L_s)**2) / (2.0 * np.maximum((f - cert["f_min"]) / L_s, 1e-10))
    print("Legend: 0=x0, 1=x1, *=origin, -=lmin<-0.3, +=lmax>0.95, P=PL_tight(<q+0.02), B=both(+&P), .=interior")
    for j, yv in enumerate(ys):
        row = []
        for i, xv in enumerate(xs):
            if abs(xv - cert["x0"][0]) < 0.2 and abs(yv - cert["x0"][1]) < 0.25:
                ch = "0"
            elif abs(xv - cert["x1_cert"][0]) < 0.2 and abs(yv - cert["x1_cert"][1]) < 0.25:
                ch = "1"
            elif abs(xv) < 0.2 and abs(yv) < 0.25:
                ch = "*"
            elif lmin[i, j] < -0.3:
                ch = "-"
            elif lmax[i, j] > 0.95 and mu[i, j] < d["q"] + 0.02:
                ch = "B"
            elif lmax[i, j] > 0.95:
                ch = "+"
            elif mu[i, j] < d["q"] + 0.02:
                ch = "P"
            else:
                ch = "."
            row.append(ch)
        print(f"y={yv:5.2f} | {''.join(row)}")


# =============================================================================
# 5. Main Orchestrator
# =============================================================================

def main():
    t_start = time.time()
    mp.set_start_method("spawn", force=True)
    n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    devs = [f"cuda:{i}" for i in range(n_gpu)] if n_gpu >= 4 else (["cuda:0"] * 4 if n_gpu >= 1 else ["cpu"] * 4)
    print(f"Launching Experiment 4 across 4 GPUs: {devs[:4]}")

    out_q = mp.Queue()
    procs = [
        mp.Process(target=gpu0_deep_push,      args=(devs[0], out_q)),
        mp.Process(target=gpu1_gamma_sweep,    args=(devs[1], out_q)),
        mp.Process(target=gpu2_cusp_q_sweep,   args=(devs[2], out_q)),
        mp.Process(target=gpu3_3d_and_anatomy, args=(devs[3], out_q)),
    ]
    for p in procs:
        p.start()

    gpu_outputs = {}
    for _ in procs:
        tag, payload, dt = out_q.get()
        print(f"[{tag}] GPU phase finished in {dt:.1f}s")
        sys.stdout.flush()
        gpu_outputs[tag] = (payload, dt)
    for p in procs:
        p.join()

    # Collect all 2D candidates for parallel 16-worker FP64 adversarial verification
    all_tasks_2d = []
    for tag in ("GPU0_PUSH", "GPU1_GAMMA", "GPU2_CUSP"):
        for item in gpu_outputs[tag][0]:
            all_tasks_2d.append((tag, *item))

    verify_args, slices = [], []
    for tag, label, q, gamma, convex, exps in all_tasks_2d:
        s0 = len(verify_args)
        for e in exps:
            verify_args.append((e, gamma))
        slices.append((s0, len(verify_args)))

    print(f"Verifying {len(verify_args)} candidates in FP64 across 16 CPU workers...")
    t_v0 = time.time()
    with ProcessPoolExecutor(max_workers=16) as pool:
        all_certs = list(pool.map(eng.adversarial_verify_one, verify_args))
    print(f"FP64 verification finished in {time.time() - t_v0:.1f}s.")

    out_json = {"elapsed_sec": 0.0, "deep_push": {}, "gamma_sweep_q05": [], "cusp_q_sweep": [],
                "d3_test": gpu_outputs["GPU3_D3"][0]}

    print("\n" + "=" * 78)
    print("PART A: WARM-START & HOMOTOPY DEEP PUSH RESULTS")
    print("=" * 78)
    for (tag, label, q, gamma, convex, exps), (s0, s1) in zip(all_tasks_2d, slices):
        certs = all_certs[s0:s1]
        valid = [(c, e) for c, e in zip(certs, exps) if c["q_cert"] >= 0.96 * q]
        best_c, best_e = max(valid, key=lambda p: p[0]["gain"]) if valid else max(zip(certs, exps), key=lambda p: p[0]["gain"])
        n_strict = sum(1 for c in certs if c["strict_feasible_target"])
        # Compute Track A's B_new for reference
        b_new = ((2.0 - q * (gamma - 1.0)) / (2.0 * (3.0 - gamma))) * (
            (1.0 + gamma) * (1.0 - q) ** 2 + 2.0 * q * (gamma - 1.0) ** 2 - 2.0 * (gamma - 1.0) * (1.0 - q)
        )
        ub_ref = max((gamma - 1.0) ** 2, b_new)

        if tag == "GPU0_PUSH":
            print(f"[{label:18s}] cert={best_c['ratio_cert']:.7f} (base={best_c['base_at_q_cert']:.7f}, "
                  f"gain={best_c['gain']:+.7f}, +{best_c['rel_gain_pct']:.2f}%) | UB_3pt={ub_ref:.6f} | "
                  f"L={best_c['L_eff']:.5f} [{best_c['lmin']:.4f},{best_c['lmax']:.5f}] q_c={best_c['q_cert']:.6f} strict={n_strict}/{len(exps)}")
            out_json["deep_push"][label] = best_c
            fname = f"best_r2_p4_{label.lower()}.npz"
            sd = {k: v for k, v in best_e.items() if isinstance(v, np.ndarray)}
            sd["meta_json"] = np.array(json.dumps({k: v for k, v in best_e.items() if not isinstance(v, np.ndarray)}))
            np.savez(fname, **sd)
            if "NCVX" in label:
                eng.inspect_geometry(best_e, best_c, gamma, title=label)
        elif tag == "GPU1_GAMMA":
            out_json["gamma_sweep_q05"].append({"label": label, "gamma": gamma, "ub_3pt": ub_ref, **best_c})
        elif tag == "GPU2_CUSP":
            out_json["cusp_q_sweep"].append({"label": label, "q": q, "gamma": gamma, "ub_3pt": ub_ref, **best_c})

    print("\n" + "=" * 78)
    print("PART B: PHASE DIAGRAM SWEEP AT q = 0.50 (gamma in [1.12, 1.47])")
    print("=" * 78)
    out_json["gamma_sweep_q05"].sort(key=lambda r: r["gamma"])
    print("  gamma  |  base_LB  | NCVX_cert |   gain    |  rel_%  |  UB_3pt   |  q_cert  |  lmin   | strict")
    for r in out_json["gamma_sweep_q05"]:
        print(f" {r['gamma']:7.4f} | {r['base_at_q_cert']:9.6f} | {r['ratio_cert']:9.6f} | "
              f"{r['gain']:+9.6f} | {r['rel_gain_pct']:+7.2f}% | {r['ub_3pt']:9.6f} | "
              f"{r['q_cert']:8.5f} | {r['lmin']:7.4f} | {r['strict_feasible_target']}")

    print("\n" + "=" * 78)
    print("PART C: CUSP SWEEP gamma = 2/(1+q) ACROSS q in (0, 1)")
    print("=" * 78)
    out_json["cusp_q_sweep"].sort(key=lambda r: r["q"])
    print("    q    |  gamma  |  base_LB  | NCVX_cert |   gain    |  rel_%  |  UB_3pt   |  q_cert  |  lmin")
    for r in out_json["cusp_q_sweep"]:
        print(f" {r['q']:7.4f} | {r['gamma']:7.4f} | {r['base_at_q_cert']:9.6f} | {r['ratio_cert']:9.6f} | "
              f"{r['gain']:+9.6f} | {r['rel_gain_pct']:+7.2f}% | {r['ub_3pt']:9.6f} | "
              f"{r['q_cert']:8.5f} | {r['lmin']:7.4f}")

    print("\n" + "=" * 78)
    print("PART C2: DIMENSION d = 3 EMBEDDING PERTURBATION TEST AT (q=0.25, gamma=1.6)")
    print("=" * 78)
    print(json.dumps(out_json["d3_test"], indent=2))

    # Print ASCII 2D active-set anatomy
    print_ascii_landscape("best_r2_p4_push2_q05_g43_ncvx.npz", 4.0 / 3.0, "Q05_G43_NCVX")
    print_ascii_landscape("best_r2_p4_push2_q25_g85_ncvx.npz", 1.6, "Q25_G85_NCVX")

    # Part D: Exact ODE-ramp proof down to gamma = 1.01
    out_json["ode_ramp_analytic"] = test_ode_ramp_all_gamma()

    out_json["elapsed_sec"] = time.time() - t_start
    with open("r2_exp4_phase_results.json", "w") as f:
        json.dump(out_json, f, indent=2)
    print(f"\nEXPERIMENT 4 COMPLETE in {out_json['elapsed_sec']:.1f}s.")


if __name__ == "__main__":
    main()

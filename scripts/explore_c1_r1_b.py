#!/usr/bin/env python3
"""
Cycle 1 Round 1 (Track B) — v2: Properly Preconditioned, Multi-Point Batched GPU Exploration.

Fixes the two bottlenecks found in v1:
  1. Conditioning: Replaces raw B-spline knots (cond ~ N^4 ~ 1e8) with H^2-preconditioned
     Fourier/Windowed-Spectral bases (cond ~ O(1)) AND initializes half the batch directly
     at the exact tilted quadratic extremizer (so step 0 starts at exact baseline max(1-gq,g-1)^2).
  2. GPU Throughput: Batches ALL (q, gamma) points x restarts into ONE GPU tensor per sweep
     (10x-20x speedup over sequential per-point loops).

Four coordinated engines:
  - Engine 1: Exact verification of explicit smooth convex perturbative witness (MOD1).
  - Engine 2: 2-Homogeneous 1D exact reduction f(r,theta) = 0.5 r^2 h(theta) (H^2-preconditioned
              Fourier K=32), BOTH Nonconvex (H in [-I,I]) and Convex (H in [0,I]), sweeping
              cusp gamma=2/(1+q) and gamma in (1, 1.5) at q=0.5, verified on 65,536 angles.
  - Engine 3: Compactly supported 2D Windowed Spectral Landscape f = f_base + W(x)W(y) sum C_mn sin sin
              (exact global feasibility outside [-R,R]^2!), Nonconvex & Convex at (1/2,4/3) & (1/4,8/5).
  - Engine 4: Nonlinear Least-Squares f = 0.5 ||Phi(x)||^2 (k=1 bent valley & k=2 diffeomorphism)
              with compactly supported Windowed Spectral perturbation at (1/2,4/3) & (1/4,8/5).
"""

import json
import math
import os
import time
import numpy as np
import torch
from scipy import optimize
import sympy as sp


def pick_device():
    if torch.cuda.is_available():
        best_idx, best_free = 0, -1
        for i in range(torch.cuda.device_count()):
            try:
                free, _ = torch.cuda.mem_get_info(i)
                if free > best_free:
                    best_free, best_idx = free, i
            except Exception:
                pass
        dev = torch.device(f"cuda:{best_idx}")
        return dev, f"cuda:{best_idx} ({torch.cuda.get_device_name(best_idx)}, {best_free/1e9:.1f}GB free)"
    torch.set_num_threads(min(16, os.cpu_count() or 1))
    return torch.device("cpu"), f"cpu ({torch.get_num_threads()} threads)"


# =============================================================================
# ENGINE 1: Explicit Smooth Convex Perturbative Witness (MOD1)
# =============================================================================
def _S(t):
    return t**4 * (35.0 - 84.0 * t + 70.0 * t**2 - 20.0 * t**3)

def _Sp(t):
    return 140.0 * (t**3) * ((1.0 - t)**3)

def _Spp(t):
    return 420.0 * (t**2) * ((1.0 - t)**2) * (1.0 - 2.0 * t)

def _I1(t):
    return 7.0 * t**5 - 14.0 * t**6 + 10.0 * t**7 - 2.5 * t**8

def _I2(t):
    return (7.0 / 6.0) * t**6 - 2.0 * t**7 + 1.25 * t**8 - (5.0 / 18.0) * t**9


def eval_psi0(x, q):
    x = np.asarray(x, dtype=np.float64)
    s, sgn = np.abs(x), np.where(x >= 0.0, 1.0, -1.0)
    q1 = 0.5 * (1.0 + q)
    D = 1.0 - q1
    val, d1, d2 = np.empty_like(s), np.empty_like(s), np.empty_like(s)
    m1, m2, m3 = s <= 2.0, (s > 2.0) & (s < 3.0), s >= 3.0
    val[m1], d1[m1], d2[m1] = 0.5 * s[m1]**2, s[m1], 1.0
    t = s[m2] - 2.0
    val[m2], d1[m2], d2[m2] = 0.5 * s[m2]**2 - D * _I2(t), s[m2] - D * _I1(t), 1.0 - D * _S(t)
    u = s[m3] - 3.0
    c0, c1 = 4.5 - (5.0 / 36.0) * D, 3.0 - 0.5 * D
    val[m3], d1[m3], d2[m3] = c0 + c1 * u + 0.5 * q1 * u**2, c1 + q1 * u, q1
    return val, sgn * d1, d2


def eval_phi(x):
    x = np.asarray(x, dtype=np.float64)
    s, sgn = np.abs(x), np.where(x >= 0.0, 1.0, -1.0)
    val, d1, d2 = np.zeros_like(s), np.zeros_like(s), np.zeros_like(s)
    m1, m2 = s <= 3.0, (s > 3.0) & (s < 7.0)
    val[m1], d1[m1], d2[m1] = s[m1]**2, 2.0 * s[m1], 2.0
    sm = s[m2]
    t = (sm - 3.0) / 4.0
    w, wp, wpp = 1.0 - _S(t), -_Sp(t), -_Spp(t)
    val[m2] = (sm**2) * w
    d1[m2] = 2.0 * sm * w + (sm**2) * wp / 4.0
    d2[m2] = 2.0 * w + sm * wp + (sm**2) * wpp / 16.0
    return val, sgn * d1, d2


def eval_eta(y, ya=0.75, yb=1.75):
    y = np.asarray(y, dtype=np.float64)
    W = yb - ya
    t = (y - ya) / W
    m = (t > 0.0) & (t < 1.0)
    eta, ep, epp = np.zeros_like(y), np.zeros_like(y), np.zeros_like(y)
    tm = t[m]
    u = 1.0 - tm
    z = 64.0 * (tm**3) * (u**3)
    zp = (64.0 / W) * 3.0 * (tm**2) * (u**2) * (1.0 - 2.0 * tm)
    zpp = (64.0 / (W**2)) * 6.0 * tm * u * (1.0 - 5.0 * tm + 5.0 * tm**2)
    eta[m], ep[m], epp[m] = z**2, 2.0 * z * zp, 2.0 * (zp**2 + z * zpp)
    return eta, ep, epp


def verify_explicit_witness():
    q, gamma, base = 0.5, 4.0 / 3.0, 1.0 / 9.0
    xs = np.concatenate([np.linspace(-7.1, -3.0, 160), np.linspace(-3.0, 3.0, 301), np.linspace(3.0, 7.1, 160)])
    ys = np.linspace(0.74, 1.76, 301)
    XX, YY = np.meshgrid(xs, ys, indexing="ij")
    ps0, ps1, ps2 = eval_psi0(XX, q)
    ph0, ph1, ph2 = eval_phi(XX)
    et0, et1, et2 = eval_eta(YY, 0.75, 1.75)

    et_1d, ep_1d, epp_1d = eval_eta(ys, 0.75, 1.75)
    min_x2 = float(np.min(-2.0 * et_1d - q * ys * ep_1d + q * et_1d))
    t_in = (ys - 0.75)
    m_in = (t_in > 0.0) & (t_in < 1.0)
    zp_1d = np.zeros_like(ys)
    zp_1d[m_in] = 64.0 * 3.0 * (t_in[m_in]**2) * ((1.0 - t_in[m_in])**2) * (1.0 - 2.0 * t_in[m_in])
    min_schur = float(np.min(epp_1d - 8.0 * zp_1d**2))

    best = None
    for eps in [2e-4, 5e-4, 7e-4, 8.5e-4, 1e-3]:
        x2_m = (1.0 - q) + 2.0 * eps * min_x2
        sc_m = (1.0 - q) + 9.0 * eps * min_schur
        val = ps0 + 0.5 * q * YY**2 - eps * ph0 * et0
        gx, gy = ps1 - eps * ph1 * et0, q * YY - eps * ph0 * et1
        hxx, hxy, hyy = ps2 - eps * ph2 * et0, -eps * ph1 * et1, q - eps * ph0 * et2
        tr, rad = 0.5 * (hxx + hyy), np.sqrt(0.25 * (hxx - hyy)**2 + hxy**2)
        lmax, lmin = float(np.max(tr + rad)), float(np.min(tr - rad))
        min_pl = float(np.min(gx**2 + gy**2 - 2.0 * q * val))

        a0, a1, _ = eval_psi0(np.array([1.0]), q)
        b0, b1, _ = eval_phi(np.array([1.0]))
        c0, c1, _ = eval_eta(np.array([1.0]), 0.75, 1.75)
        v0 = float(a0[0] + 0.5 * q - eps * b0[0] * c0[0])
        gx0, gy0 = float(a1[0] - eps * b1[0] * c0[0]), float(q - eps * b0[0] * c1[0])
        x1, y1 = 1.0 - gamma * gx0, 1.0 - gamma * gy0
        a01, _, _ = eval_psi0(np.array([x1]), q)
        b01, _, _ = eval_phi(np.array([x1]))
        c01, _, _ = eval_eta(np.array([y1]), 0.75, 1.75)
        v1 = float(a01[0] + 0.5 * q * y1**2 - eps * b01[0] * c01[0])
        ratio = v1 / v0
        if lmax <= 1.0 + 1e-13 and lmin > 0.0 and min_pl >= -1e-13 and x2_m > 0.0 and sc_m > 0.0:
            if best is None or ratio > best["ratio"]:
                best = {"eps": eps, "ratio": ratio, "gain": ratio - base, "lmax": lmax, "lmin": lmin,
                        "x2_pl_margin": x2_m, "schur_margin": sc_m, "strictly_convex": True}
    return best


# =============================================================================
# ENGINE 2: Multi-Point Batched 2-Homogeneous H^2-Preconditioned Fourier Engine
# =============================================================================
def build_fourier_basis(K, M, device, dtype):
    """
    h(theta) = p_0 + sum_{k=1}^K s_k * (p_k cos(k th) + q_k sin(k th)),
    where s_k = 1 / (1 + 0.25 k^2) gives O(1) Hessian conditioning on h''.
    Returns B0, B1, B2 of shape (2K+1, M) and scale vector s of shape (2K+1,).
    """
    thetas = torch.linspace(0.0, 2.0 * math.pi, M + 1, device=device, dtype=dtype)[:-1]
    ks = torch.arange(1, K + 1, device=device, dtype=dtype)
    scales = 1.0 / (1.0 + 0.25 * ks * ks)  # (K,)
    ang = ks[:, None] * thetas[None, :]    # (K, M)
    C = torch.cos(ang)
    S = torch.sin(ang)

    B0 = torch.zeros((2 * K + 1, M), device=device, dtype=dtype)
    B1 = torch.zeros((2 * K + 1, M), device=device, dtype=dtype)
    B2 = torch.zeros((2 * K + 1, M), device=device, dtype=dtype)

    B0[0, :] = 1.0
    B0[1:K + 1, :] = scales[:, None] * C
    B0[K + 1:, :] = scales[:, None] * S

    B1[1:K + 1, :] = -(scales * ks)[:, None] * S
    B1[K + 1:, :] = (scales * ks)[:, None] * C

    B2[1:K + 1, :] = -(scales * ks * ks)[:, None] * C
    B2[K + 1:, :] = -(scales * ks * ks)[:, None] * S
    return B0, B1, B2, ks, scales


def eval_fourier_at_angles(params, angles, ks, scales):
    """params: (B, 2K+1), angles: (B,). Returns h(angles) of shape (B,)."""
    K = ks.shape[0]
    ang = angles[:, None] * ks[None, :]  # (B, K)
    a0 = params[:, 0]
    ac = params[:, 1:K + 1] * scales[None, :]
    as_ = params[:, K + 1:] * scales[None, :]
    return a0 + (ac * torch.cos(ang) + as_ * torch.sin(ang)).sum(dim=1)


def verify_fourier_group_numpy(params_group, q, gamma, K, convex=False, M_verify=32768):
    """Exact float64 NumPy verification on M_verify angles for a group (R, 2K+1) at fixed (q, gamma)."""
    R = params_group.shape[0]
    thetas = np.linspace(0.0, 2.0 * math.pi, M_verify, endpoint=False)
    ks = np.arange(1, K + 1, dtype=np.float64)
    scales = 1.0 / (1.0 + 0.25 * ks * ks)

    # Convert preconditioned params to raw Fourier coefficients (R, K)
    a0 = params_group[:, 0:1]                               # (R, 1)
    ac = params_group[:, 1:K + 1] * scales[None, :]         # (R, K)
    as_ = params_group[:, K + 1:] * scales[None, :]         # (R, K)

    # Use rfft/irfft? Even simpler: direct matmul for R<=16, M=32768, K=32 is tiny (32 x 32768 = 8MB)!
    ang = ks[:, None] * thetas[None, :]                     # (K, M)
    C, S = np.cos(ang), np.sin(ang)

    h = a0 + ac @ C + as_ @ S                               # (R, M)
    hp = (-ac * ks[None, :]) @ S + (as_ * ks[None, :]) @ C
    hpp = (-ac * (ks**2)[None, :]) @ C + (-as_ * (ks**2)[None, :]) @ S

    tr = h + 0.25 * hpp
    rad = np.sqrt((0.25 * hpp)**2 + (0.5 * hp)**2)
    lmax_raw = np.max(tr + rad, axis=1)
    lmin_raw = np.min(tr - rad, axis=1)
    L_scale = np.maximum(lmax_raw, -lmin_raw)
    scale = L_scale * (1.0 + 1e-11)

    h_s = h / scale[:, None]
    hp_s = hp / scale[:, None]
    a0_s = a0 / scale[:, None]
    ac_s = ac / scale[:, None]
    as_s = as_ / scale[:, None]
    lmax_s = lmax_raw / scale
    lmin_s = lmin_raw / scale
    hmin_s = np.min(h_s, axis=1)

    pl_val = np.where(h_s > 1e-13, h_s + 0.25 * (hp_s**2) / np.maximum(h_s, 1e-30), np.inf)
    q_true = np.min(pl_val, axis=1)

    # Find best starting angle over ALL M_verify angles
    x1x = 1.0 - gamma * h_s
    x1y = -0.5 * gamma * hp_s
    r1sq = x1x**2 + x1y**2
    dtheta = np.arctan2(x1y, x1x)
    theta1 = np.mod(thetas[None, :] + dtheta, 2.0 * math.pi)  # (R, M)

    # Evaluate h_s at theta1 (chunked by R so fast)
    best_ratios = np.zeros(R)
    best_idx = np.zeros(R, dtype=np.int64)
    best_h1 = np.zeros(R)
    for r in range(R):
        ang1 = ks[:, None] * theta1[r][None, :]
        h1_r = a0_s[r, 0] + ac_s[r] @ np.cos(ang1) + as_s[r] @ np.sin(ang1)
        rat_r = np.where(h_s[r] > 1e-9, r1sq[r] * h1_r / np.maximum(h_s[r], 1e-30), 0.0)
        bi = int(np.argmax(rat_r))
        best_ratios[r] = rat_r[bi]
        best_idx[r] = bi
        best_h1[r] = h1_r[bi]

    strict_ok = (q_true >= q) & (lmax_s <= 1.0) & (lmin_s >= (0.0 if convex else -1.0)) & (hmin_s >= 0.0)
    if np.any(strict_ok):
        win = int(np.argmax(np.where(strict_ok, best_ratios, -1.0)))
    elif np.any(q_true >= q - 0.005):
        win = int(np.argmax(np.where(q_true >= q - 0.005, best_ratios, -1.0)))
    else:
        win = int(np.argmax(q_true))

    bi = int(best_idx[win])
    # Extract 16-angle profile of h_s[win] shifted so theta0 = 0
    prof_idx = (bi + (np.arange(16) * (M_verify // 16))) % M_verify
    profile16 = [round(float(v), 5) for v in h_s[win, prof_idx]]

    diag = {
        "ratio": float(best_ratios[win]),
        "q_target": float(q), "q_true": float(q_true[win]), "gamma": float(gamma),
        "lmax": float(lmax_s[win]), "lmin": float(lmin_s[win]),
        "h_min": float(hmin_s[win]), "h_max": float(np.max(h_s[win])),
        "strictly_valid_at_target": bool(strict_ok[win]),
        "theta0": float(thetas[bi]), "theta1": float(theta1[win, bi]),
        "dtheta_deg": float(np.degrees(dtheta[win, bi])),
        "h0": float(h_s[win, bi]), "hp0": float(hp_s[win, bi]), "h1": float(best_h1[win]),
        "r1": float(math.sqrt(r1sq[win, bi])),
        "frac_lmax_act": float(np.mean((tr[win] + rad[win]) / scale[win] > 0.99)),
        "frac_lmin_act": float(np.mean((tr[win] - rad[win]) / scale[win] < (0.01 if convex else -0.99))),
        "frac_pl_act": float(np.mean(pl_val[win] < q_true[win] + 0.01)),
        "profile16": profile16,
    }
    return diag, (params_group[win] / scale[win])


def run_2hom_multipoint_sweep(pairs, device, convex=False, K=32, M=512, R=64, steps_f32=1800, steps_f64=500, seed=42):
    """
    Optimize ALL (q, gamma) pairs in `pairs` SIMULTANEOUSLY in ONE GPU tensor of shape (P*R, 2K+1)!
    """
    torch.manual_seed(seed)
    P = len(pairs)
    B = P * R
    q_vec = torch.tensor([p[0] for p in pairs for _ in range(R)], device=device, dtype=torch.float32)
    g_vec = torch.tensor([p[1] for p in pairs for _ in range(R)], device=device, dtype=torch.float32)

    # Smart initialization: half near tilted quadratic h0(th) = (1+q)/2 + (1-q)/2 cos(2(th-alpha))
    # Note s_2 = 1/(1 + 0.25*4) = 0.5, so preconditioned coeff for k=2 is 2 * raw_coeff!
    p_init = torch.zeros((B, 2 * K + 1), device=device, dtype=torch.float32)
    for i, (q, g) in enumerate(pairs):
        for r in range(R):
            b = i * R + r
            mode = r % 4
            if mode in (0, 1):
                # Exact tilted quadratic + small smooth perturbation (starts RIGHT AT baseline!)
                alpha = (r / R) * math.pi
                a0_val = 0.5 * (1.0 + q)
                amp = 0.495 * (1.0 - q)
                p_init[b, 0] = a0_val
                # k=2 raw coeffs: amp*cos(2a), amp*sin(2a); divide by s_2 = 0.5 -> * 2.0
                p_init[b, 2] = 2.0 * amp * math.cos(2.0 * alpha)
                p_init[b, K + 2] = 2.0 * amp * math.sin(2.0 * alpha)
                if mode == 1:
                    # Add slight asymmetric perturbation across modes 1..8
                    p_init[b, 1:9] += 0.08 * (1.0 - q) * torch.randn(8, device=device)
                    p_init[b, K + 1:K + 9] += 0.08 * (1.0 - q) * torch.randn(8, device=device)
            elif mode == 2:
                # Broad nonconvex/asymmetric random start (higher modes)
                p_init[b, 0] = 0.5 * (1.0 + q)
                p_init[b, 1:11] = 0.25 * (1.0 - q) * torch.randn(10, device=device)
                p_init[b, K + 1:K + 11] = 0.25 * (1.0 - q) * torch.randn(10, device=device)
            else:
                # Near-zero minimum ray start (exploring h_min -> 0!)
                alpha = (r / R) * math.pi
                p_init[b, 0] = 0.45
                p_init[b, 2] = 2.0 * 0.42 * math.cos(2.0 * alpha)
                p_init[b, K + 2] = 2.0 * 0.42 * math.sin(2.0 * alpha)
                p_init[b, 1:7] += 0.15 * torch.randn(6, device=device)
                p_init[b, K + 1:K + 7] += 0.15 * torch.randn(6, device=device)

    def run_adam_batch(p_start, q_v, g_v, dtype, stages_cfg, eps_rad):
        B0, B1, B2, ks, scales = build_fourier_basis(K, M, device, dtype)
        pv = p_start.to(dtype).clone().detach().requires_grad_(True)
        qv = q_v.to(dtype)
        gv = g_v.to(dtype)
        opt = torch.optim.Adam([pv], lr=stages_cfg[0][2])
        lmin_b = 0.0003 if convex else -0.9997
        lmax_b = 0.9997
        qm = qv + 0.00025

        for n_st, pen_w, lr in stages_cfg:
            for pg in opt.param_groups:
                pg["lr"] = lr
            for _ in range(n_st):
                opt.zero_grad(set_to_none=True)
                h = pv @ B0
                hp = pv @ B1
                hpp = pv @ B2
                tr = h + 0.25 * hpp
                rad = torch.sqrt((0.25 * hpp)**2 + (0.5 * hp)**2 + eps_rad)
                v_lmax = torch.relu((tr + rad) - lmax_b)
                v_lmin = torch.relu(lmin_b - (tr - rad))
                v_hneg = torch.relu(1e-5 - h)
                v_pl = torch.relu(qm[:, None] * h - h * h - 0.25 * hp * hp)

                pen = (
                    (v_lmax.pow(2).mean(dim=1) + v_lmax.max(dim=1).values.pow(2))
                    + (v_lmin.pow(2).mean(dim=1) + v_lmin.max(dim=1).values.pow(2))
                    + (v_hneg.pow(2).mean(dim=1) + v_hneg.max(dim=1).values.pow(2))
                    + 2.0 * (v_pl.pow(2).mean(dim=1) + v_pl.max(dim=1).values.pow(2))
                )

                # GD step from theta_0 = 0 (WLOG by rotational invariance)
                h0 = h[:, 0]
                hp0 = hp[:, 0]
                x1x = 1.0 - gv * h0
                x1y = -0.5 * gv * hp0
                r1sq = x1x * x1x + x1y * x1y
                theta1 = torch.atan2(x1y, x1x)
                h1 = eval_fourier_at_angles(pv, theta1, ks, scales)
                ratio = r1sq * h1 / torch.clamp(h0, min=1e-4)

                loss = (-ratio + pen_w * pen).sum()
                loss.backward()
                opt.step()
        return pv.detach()

    # Stage 1: Fast FP32 global search across ALL (q, gamma) x R simultaneously!
    p32 = run_adam_batch(
        p_init, q_vec, g_vec, torch.float32,
        [(int(steps_f32 * 0.35), 25.0, 0.012), (int(steps_f32 * 0.35), 250.0, 0.003), (int(steps_f32 * 0.30), 2500.0, 0.0008)],
        eps_rad=1e-12,
    )

    # Pick top-8 per (q, gamma) point for FP64 polish
    top_k = 8
    B0_32, B1_32, B2_32, ks_32, sc_32 = build_fourier_basis(K, M, device, torch.float32)
    with torch.no_grad():
        h = p32 @ B0_32
        hp = p32 @ B1_32
        hpp = p32 @ B2_32
        tr = h + 0.25 * hpp
        rad = torch.sqrt((0.25 * hpp)**2 + (0.5 * hp)**2)
        L_est = torch.maximum((tr + rad).max(dim=1).values, -(tr - rad).min(dim=1).values)
        h_s = h / L_est[:, None]
        hp_s = hp / L_est[:, None]
        q_est = torch.where(h_s > 1e-8, h_s + 0.25 * hp_s**2 / torch.clamp(h_s, min=1e-12), torch.full_like(h_s, 1e9)).min(dim=1).values
        x1x = 1.0 - g_vec * h_s[:, 0]
        x1y = -0.5 * g_vec * hp_s[:, 0]
        h1 = eval_fourier_at_angles(p32 / L_est[:, None], torch.atan2(x1y, x1x), ks_32, sc_32)
        score = (x1x**2 + x1y**2) * h1 / torch.clamp(h_s[:, 0], min=1e-6) - 6.0 * torch.relu(q_vec - q_est)
        if convex:
            score -= 6.0 * torch.relu(-(tr - rad).min(dim=1).values / L_est)
        score = score.view(P, R)
        top_local = torch.topk(score, k=top_k, dim=1).indices  # (P, top_k)
        offsets = (torch.arange(P, device=device) * R)[:, None]
        sel_idx = (offsets + top_local).reshape(-1)

    p64_in = p32[sel_idx].double()
    q64 = q_vec[sel_idx].double()
    g64 = g_vec[sel_idx].double()

    p64 = run_adam_batch(
        p64_in, q64, g64, torch.float64,
        [(int(steps_f64 * 0.5), 5000.0, 0.0005), (int(steps_f64 * 0.5), 25000.0, 0.00012)],
        eps_rad=1e-20,
    )

    # Exact float64 NumPy verification per (q, gamma) on 32,768 angles, then 65,536 on winner
    p64_np = p64.cpu().numpy().reshape(P, top_k, 2 * K + 1)
    out = []
    for i, (q, g) in enumerate(pairs):
        diag, win_p = verify_fourier_group_numpy(p64_np[i], q, g, K, convex=convex, M_verify=32768)
        diag, win_p = verify_fourier_group_numpy(win_p[None, :], q, g, K, convex=convex, M_verify=65536)
        out.append((diag, win_p))
    return out


# =============================================================================
# ENGINE 3 & 4: Compactly Supported 2D Windowed Spectral Landscapes (Direct, NLS k=1, NLS k=2)
# =============================================================================
def window_1d(t, R):
    """W(t) = (1 - (t/R)^2)^3 on [-R, R], 0 outside. C^2 globally, exact compact support!"""
    u = t / R
    m = (u > -1.0) & (u < 1.0)
    uc = torch.clamp(u, -1.0, 1.0)
    z = 1.0 - uc * uc
    W = torch.where(m, z**3, torch.zeros_like(t))
    Wp = torch.where(m, -6.0 * uc * (z**2) / R, torch.zeros_like(t))
    Wpp = torch.where(m, (24.0 * (uc**2) * z - 6.0 * (z**2)) / (R * R), torch.zeros_like(t))
    return W, Wp, Wpp


def spectral_1d_basis(t, R, K):
    """
    Returns phi, phip, phipp of shape (N, K) where phi_k(t) = W(t) * sin(k * pi * (t+R)/(2R))
    for k = 1..K. Exact compact support on [-R, R] with C^2 boundary!
    """
    W, Wp, Wpp = window_1d(t, R)  # (N,)
    ks = torch.arange(1, K + 1, device=t.device, dtype=t.dtype)  # (K,)
    omega = ks * (math.pi / (2.0 * R))                            # (K,)
    arg = (t[:, None] + R) * omega[None, :]                       # (N, K)
    S = torch.sin(arg)
    C = torch.cos(arg)
    Sp = C * omega[None, :]
    Spp = -S * (omega * omega)[None, :]

    P0 = W[:, None] * S
    P1 = Wp[:, None] * S + W[:, None] * Sp
    P2 = Wpp[:, None] * S + 2.0 * Wp[:, None] * Sp + W[:, None] * Spp
    return P0, P1, P2


def eval_2d_spectral_field(C_pre, X, R, K, precond_mat):
    """
    C_pre: (B, K, K) preconditioned spectral coeffs.
    X: (G, 2) or (B, 1, 2).
    Returns u, ux, uy, uxx, uxy, uyy.
    """
    C = C_pre * precond_mat[None, :, :]  # (B, K, K)
    if X.ndim == 2:
        Px0, Px1, Px2 = spectral_1d_basis(X[:, 0], R, K)  # (G, K)
        Py0, Py1, Py2 = spectral_1d_basis(X[:, 1], R, K)  # (G, K)
        # u[b, g] = sum_{m,n} C[b,m,n] Px0[g,m] Py0[g,n]
        # Compute via (B, G, K) = einsum('bmn,gn->bgm', C, Py0) then dot with Px0!
        T0 = torch.einsum("bmn,gn->bgm", C, Py0)
        T1 = torch.einsum("bmn,gn->bgm", C, Py1)
        T2 = torch.einsum("bmn,gn->bgm", C, Py2)
        u = (T0 * Px0[None, :, :]).sum(dim=2)
        ux = (T0 * Px1[None, :, :]).sum(dim=2)
        uy = (T1 * Px0[None, :, :]).sum(dim=2)
        uxx = (T0 * Px2[None, :, :]).sum(dim=2)
        uxy = (T1 * Px1[None, :, :]).sum(dim=2)
        uyy = (T2 * Px0[None, :, :]).sum(dim=2)
        return u, ux, uy, uxx, uxy, uyy
    else:
        # X: (B, 1, 2)
        Px0, Px1, Px2 = spectral_1d_basis(X[:, 0, 0], R, K)  # (B, K)
        Py0, Py1, Py2 = spectral_1d_basis(X[:, 0, 1], R, K)  # (B, K)
        T0 = torch.einsum("bmn,bn->bm", C, Py0)
        T1 = torch.einsum("bmn,bn->bm", C, Py1)
        T2 = torch.einsum("bmn,bn->bm", C, Py2)
        u = (T0 * Px0).sum(dim=1, keepdim=True)
        ux = (T0 * Px1).sum(dim=1, keepdim=True)
        uy = (T1 * Px0).sum(dim=1, keepdim=True)
        uxx = (T0 * Px2).sum(dim=1, keepdim=True)
        uxy = (T1 * Px1).sum(dim=1, keepdim=True)
        uyy = (T2 * Px0).sum(dim=1, keepdim=True)
        return u, ux, uy, uxx, uxy, uyy


def optimize_2d_compact_spectral(q, gamma, family, device, convex=False, R=4.5, K=9, B=24, steps_f32=1600, steps_f64=350, seed=2026):
    """
    Compactly supported 2D spectral optimization with EXACT global feasibility outside [-R, R]^2!
    Families:
      - 'direct': f(x,y) = 0.5*(p1 x^2 + p2 y^2) + u(x,y)
      - 'nls_k1': f(x,y) = 0.5*(a1 x + a2 y + u(x,y))^2
      - 'nls_k2': f(x,y) = 0.5*((a1 x + u1)^2 + (a2 y + u2)^2)
    """
    torch.manual_seed(seed)
    ks = torch.arange(1, K + 1, device=device, dtype=torch.float32)
    precond_32 = 1.0 / (1.0 + 0.25 * (ks[:, None]**2 + ks[None, :]**2))
    precond_64 = precond_32.double()

    g1d = torch.linspace(-R, R, 75, device=device, dtype=torch.float32)
    gx_g, gy_g = torch.meshgrid(g1d, g1d, indexing="ij")
    pts_32 = torch.stack([gx_g.reshape(-1), gy_g.reshape(-1)], dim=1)  # 5625 points covering exact support!
    pts_64 = pts_32.double()

    x0_p = (1.2 * torch.randn(B, 2, device=device, dtype=torch.float32)).detach()
    # Keep baseline quadratics strictly inside (q, 1) so outside [-R, R]^2 is 100% strictly feasible!
    p_lo, p_hi = q + 0.002, 0.998

    if family == "direct":
        raw_p = torch.zeros(B, 2, device=device, dtype=torch.float32)
        raw_p[:B // 2, 0] = 2.0   # near 1
        raw_p[:B // 2, 1] = -2.0  # near q
        raw_p[B // 2:] = torch.randn(B - B // 2, 2, device=device)
        C_init = 0.15 * torch.randn(B, K, K, device=device, dtype=torch.float32)
        state = [x0_p, raw_p, C_init]
    elif family == "nls_k1":
        raw_a = torch.randn(B, 2, device=device, dtype=torch.float32)
        C_init = 0.25 * torch.randn(B, K, K, device=device, dtype=torch.float32)
        state = [x0_p, raw_a, C_init]
    else:  # nls_k2
        raw_p = torch.zeros(B, 2, device=device, dtype=torch.float32)
        raw_p[:B // 2, 0] = 2.0
        raw_p[:B // 2, 1] = -2.0
        raw_p[B // 2:] = torch.randn(B - B // 2, 2, device=device)
        C_init = 0.15 * torch.randn(B, 2, K, K, device=device, dtype=torch.float32)
        state = [x0_p, raw_p, C_init]

    def eval_fam(st, X_in, precond):
        x0_v, rp_v, C_v = st
        single = (X_in.ndim == 3)
        X0 = X_in[:, :, 0] if single else X_in[None, :, 0]
        X1 = X_in[:, :, 1] if single else X_in[None, :, 1]

        if family == "direct":
            p = p_lo + (p_hi - p_lo) * torch.sigmoid(rp_v)
            p1, p2 = p[:, 0:1], p[:, 1:2]
            u, ux, uy, uxx, uxy, uyy = eval_2d_spectral_field(C_v, X_in, R, K, precond)
            f = 0.5 * (p1 * X0**2 + p2 * X1**2) + u
            gx, gy = p1 * X0 + ux, p2 * X1 + uy
            hxx, hxy, hyy = p1 + uxx, uxy, p2 + uyy
            return f, gx, gy, hxx, hxy, hyy

        elif family == "nls_k1":
            anorm = torch.sqrt(rp_v[:, 0:1]**2 + rp_v[:, 1:2]**2 + 1e-12)
            tnorm = math.sqrt(p_lo) + (math.sqrt(p_hi) - math.sqrt(p_lo)) * torch.sigmoid(anorm - 1.0)
            a = rp_v * (tnorm / anorm)
            a1, a2 = a[:, 0:1], a[:, 1:2]
            u, ux, uy, uxx, uxy, uyy = eval_2d_spectral_field(C_v, X_in, R, K, precond)
            phi = a1 * X0 + a2 * X1 + u
            px, py = a1 + ux, a2 + uy
            return 0.5 * phi**2, phi * px, phi * py, px**2 + phi * uxx, px * py + phi * uxy, py**2 + phi * uyy

        else:  # nls_k2
            a = math.sqrt(p_lo) + (math.sqrt(p_hi) - math.sqrt(p_lo)) * torch.sigmoid(rp_v)
            a1, a2 = a[:, 0:1], a[:, 1:2]
            u1, u1x, u1y, u1xx, u1xy, u1yy = eval_2d_spectral_field(C_v[:, 0], X_in, R, K, precond)
            u2, u2x, u2y, u2xx, u2xy, u2yy = eval_2d_spectral_field(C_v[:, 1], X_in, R, K, precond)
            p1, p2 = a1 * X0 + u1, a2 * X1 + u2
            p1x, p1y = a1 + u1x, u1y
            p2x, p2y = u2x, a2 + u2y
            f = 0.5 * (p1**2 + p2**2)
            gx, gy = p1 * p1x + p2 * p2x, p1 * p1y + p2 * p2y
            hxx = p1x**2 + p2x**2 + p1 * u1xx + p2 * u2xx
            hxy = p1x * p1y + p2x * p2y + p1 * u1xy + p2 * u2xy
            hyy = p1y**2 + p2y**2 + p1 * u1yy + p2 * u2yy
            return f, gx, gy, hxx, hxy, hyy

    def run_opt(st_init, pts, precond, dtype, stages, eps_rad):
        st = [t.to(dtype).clone().detach().requires_grad_(True) for t in st_init]
        opt = torch.optim.Adam(st, lr=stages[0][2])
        lmin_b = 0.0005 if convex else -0.9995
        lmax_b = 0.9995
        q_m = q + 0.0005
        for n_st, pen_w, lr in stages:
            for pg in opt.param_groups:
                pg["lr"] = lr
            for _ in range(n_st):
                opt.zero_grad(set_to_none=True)
                f, gx, gy, hxx, hxy, hyy = eval_fam(st, pts, precond)
                tr = 0.5 * (hxx + hyy)
                rad = torch.sqrt(0.25 * (hxx - hyy)**2 + hxy**2 + eps_rad)
                v_lmax = torch.relu((tr + rad) - lmax_b)
                v_lmin = torch.relu(lmin_b - (tr - rad))
                if family == "direct":
                    # Enforce f >= 0 and f(0,0) ~ 0 by shifting or penalizing min(f) != 0
                    fmin = f.min(dim=1, keepdim=True).values
                    f_pos = f - fmin
                    v_pl = torch.relu(2.0 * q_m * f_pos - (gx * gx + gy * gy))
                    v_fneg = torch.zeros_like(f)
                else:
                    fmin = torch.zeros((f.shape[0], 1), device=device, dtype=dtype)
                    v_fneg = torch.relu(-f)
                    v_pl = torch.relu(2.0 * q_m * f - (gx * gx + gy * gy))

                pen = (
                    (v_lmax.pow(2).mean(dim=1) + v_lmax.max(dim=1).values.pow(2))
                    + (v_lmin.pow(2).mean(dim=1) + v_lmin.max(dim=1).values.pow(2))
                    + (v_fneg.pow(2).mean(dim=1) + v_fneg.max(dim=1).values.pow(2))
                    + 2.0 * (v_pl.pow(2).mean(dim=1) + v_pl.max(dim=1).values.pow(2))
                )

                x0 = (2.5 * torch.tanh(st[0] / 2.5))[:, None, :]
                f0, gx0, gy0, _, _, _ = eval_fam(st, x0, precond)
                x1 = torch.stack([x0[:, :, 0] - gamma * gx0, x0[:, :, 1] - gamma * gy0], dim=-1)
                f1, _, _, _, _, _ = eval_fam(st, x1, precond)
                f0_s = f0[:, 0] - fmin[:, 0]
                f1_s = f1[:, 0] - fmin[:, 0]
                v_f0 = torch.relu(0.05 - f0_s)
                ratio = f1_s / torch.clamp(f0_s, min=0.02)
                loss = (-ratio + pen_w * (pen + v_f0**2)).sum()
                loss.backward()
                opt.step()
        return [t.detach() for t in st]

    st32 = run_opt(
        state, pts_32, precond_32, torch.float32,
        [(int(steps_f32 * 0.4), 25.0, 0.015), (int(steps_f32 * 0.35), 250.0, 0.004), (int(steps_f32 * 0.25), 2500.0, 0.001)],
        eps_rad=1e-12,
    )

    # Polish top-4 in FP64
    with torch.no_grad():
        f, gx, gy, hxx, hxy, hyy = eval_fam(st32, pts_32, precond_32)
        tr = 0.5 * (hxx + hyy)
        rad = torch.sqrt(0.25 * (hxx - hyy)**2 + hxy**2)
        L_e = torch.maximum((tr + rad).max(dim=1).values, -(tr - rad).min(dim=1).values)
        fmin = f.min(dim=1).values if family == "direct" else torch.zeros(B, device=device)
        f_p = f - fmin[:, None]
        q_e = torch.where(f_p > 1e-4, (gx**2 + gy**2) / (2.0 * torch.clamp(f_p, min=1e-12)), torch.full_like(f_p, 1e9)).min(dim=1).values / L_e
        x0 = (2.5 * torch.tanh(st32[0] / 2.5))[:, None, :]
        f0, gx0, gy0, _, _, _ = eval_fam(st32, x0, precond_32)
        x1 = torch.stack([x0[:, :, 0] - (gamma / L_e[:, None]) * gx0, x0[:, :, 1] - (gamma / L_e[:, None]) * gy0], dim=-1)
        f1, _, _, _, _, _ = eval_fam(st32, x1, precond_32)
        sc = (f1[:, 0] - fmin) / torch.clamp(f0[:, 0] - fmin, min=1e-4) - 6.0 * torch.relu(q - q_e)
        if convex:
            sc -= 6.0 * torch.relu(-(tr - rad).min(dim=1).values / L_e)
        top4 = torch.topk(sc, k=min(4, B)).indices

    st64_in = [t[top4].double() for t in st32]
    st64 = run_opt(
        st64_in, pts_64, precond_64, torch.float64,
        [(int(steps_f64 * 0.5), 4000.0, 0.0005), (int(steps_f64 * 0.5), 20000.0, 0.00015)],
        eps_rad=1e-20,
    )

    # Independent high-resolution FP64 verification on 201x201 grid over [-R, R]^2 (exact support!)
    # Plus exact check of outside [-R, R]^2 (where u = 0, so L_out <= p_hi < 1 and q_out >= p_lo > q!).
    with torch.no_grad():
        gv = torch.linspace(-R, R, 201, device=device, dtype=torch.float64)
        gvx, gvy = torch.meshgrid(gv, gv, indexing="ij")
        pts_v = torch.stack([gvx.reshape(-1), gvy.reshape(-1)], dim=1)  # 40401
        B4 = st64[0].shape[0]
        lmax_a = torch.full((B4,), -1e9, device=device, dtype=torch.float64)
        lmin_a = torch.full((B4,), 1e9, device=device, dtype=torch.float64)
        fmin_a = torch.full((B4,), 1e9, device=device, dtype=torch.float64)
        chunk = 8192
        for s in range(0, pts_v.shape[0], chunk):
            f, gx, gy, hxx, hxy, hyy = eval_fam(st64, pts_v[s:s + chunk], precond_64)
            tr = 0.5 * (hxx + hyy)
            rad = torch.sqrt(0.25 * (hxx - hyy)**2 + hxy**2)
            lmax_a = torch.maximum(lmax_a, (tr + rad).max(dim=1).values)
            lmin_a = torch.minimum(lmin_a, (tr - rad).min(dim=1).values)
            fmin_a = torch.minimum(fmin_a, f.min(dim=1).values)

        # Include exterior bounds (outside [-R, R]^2, u == 0)
        if family in ("direct", "nls_k2"):
            p_ext = p_lo + (p_hi - p_lo) * torch.sigmoid(st64[1])
            lmax_ext = p_ext.max(dim=1).values
            lmin_ext = p_ext.min(dim=1).values
            q_ext = p_ext.min(dim=1).values
        else:
            anorm = torch.sqrt(st64[1][:, 0]**2 + st64[1][:, 1]**2 + 1e-12)
            tnorm = math.sqrt(p_lo) + (math.sqrt(p_hi) - math.sqrt(p_lo)) * torch.sigmoid(anorm - 1.0)
            lmax_ext = tnorm**2
            lmin_ext = torch.zeros_like(lmax_ext)
            q_ext = tnorm**2

        lmax_g = torch.maximum(lmax_a, lmax_ext)
        lmin_g = torch.minimum(lmin_a, lmin_ext)
        L_scale = torch.maximum(lmax_g, -lmin_g) * (1.0 + 1e-10)
        f_shift = fmin_a if family == "direct" else torch.zeros_like(fmin_a)

        # For direct family, refine f_shift down slightly? Wait: on 201x201 grid (spacing 0.045),
        # true min can be at most ~0.5 * L * (0.045/sqrt(2))^2 ~ 5e-4 below grid min!
        # Let's refine the exact continuous minimum via 15 Newton/GD steps from the grid minimizer!
        if family == "direct":
            # Find grid argmin
            argmin_pts = torch.zeros((B4, 2), device=device, dtype=torch.float64)
            best_f = torch.full((B4,), 1e9, device=device, dtype=torch.float64)
            for s in range(0, pts_v.shape[0], chunk):
                f, _, _, _, _, _ = eval_fam(st64, pts_v[s:s + chunk], precond_64)
                mv, mi = f.min(dim=1)
                upd = mv < best_f
                best_f = torch.where(upd, mv, best_f)
                argmin_pts = torch.where(upd[:, None], pts_v[s + mi], argmin_pts)
            # 30 steps of exact damped GD on f to hit continuous minimum to 1e-12!
            xm = argmin_pts[:, None, :].clone()
            for _ in range(40):
                fm, gxm, gym, _, _, _ = eval_fam(st64, xm, precond_64)
                xm = torch.stack([xm[:, :, 0] - 0.8 * gxm, xm[:, :, 1] - 0.8 * gym], dim=-1)
            f_shift, _, _, _, _, _ = eval_fam(st64, xm, precond_64)
            f_shift = f_shift[:, 0]

        q_in = torch.full((B4,), 1e9, device=device, dtype=torch.float64)
        for s in range(0, pts_v.shape[0], chunk):
            f, gx, gy, _, _, _ = eval_fam(st64, pts_v[s:s + chunk], precond_64)
            f_adj = f - f_shift[:, None]
            gn2 = gx * gx + gy * gy
            qc = torch.where(f_adj > 1e-6, gn2 / (2.0 * torch.clamp(f_adj, min=1e-14)), torch.full_like(f_adj, 1e9))
            q_in = torch.minimum(q_in, qc.min(dim=1).values / L_scale)

        # Also check exterior PL after shifting by f_shift (if f_shift > 0, exterior PL is even larger; if f_shift < 0, slightly smaller at |x|=R)
        q_ext_s = q_ext / L_scale
        if family == "direct":
            # At boundary |x|=R, f_ext >= 0.5 * q_ext * R^2; shift adds -f_shift to f
            f_bnd = 0.5 * q_ext * (R * R)
            q_ext_s = torch.where(f_shift < 0, q_ext * (f_bnd / (f_bnd - f_shift)) / L_scale, q_ext_s)
        q_true = torch.minimum(q_in, q_ext_s)

        x0 = (2.5 * torch.tanh(st64[0] / 2.5))[:, None, :]
        f0, gx0, gy0, _, _, _ = eval_fam(st64, x0, precond_64)
        x1_s = torch.stack([x0[:, :, 0] - (gamma / L_scale[:, None]) * gx0,
                            x0[:, :, 1] - (gamma / L_scale[:, None]) * gy0], dim=-1)
        f1_s, _, _, _, _, _ = eval_fam(st64, x1_s, precond_64)
        ratios = ((f1_s[:, 0] - f_shift) / torch.clamp(f0[:, 0] - f_shift, min=1e-12)).cpu().numpy()

        qt_np = q_true.cpu().numpy()
        lmax_np = (lmax_g / L_scale).cpu().numpy()
        lmin_np = (lmin_g / L_scale).cpu().numpy()
        valid = (qt_np >= q) & (lmax_np <= 1.0) & (lmin_np >= (0.0 if convex else -1.0))

        win = int(np.argmax(np.where(valid, ratios, -1.0))) if np.any(valid) else int(np.argmax(qt_np))
        return {
            "family": f"{family}_{'cvx' if convex else 'ncvx'}",
            "q_target": q, "gamma": gamma,
            "ratio": float(ratios[win]), "q_true": float(qt_np[win]),
            "lmax": float(lmax_np[win]), "lmin": float(lmin_np[win]),
            "valid": bool(valid[win]),
        }


def pslq_probe(val, q_rat, g_rat):
    matches = []
    try:
        rat = sp.nsimplify(val, rational=True, tolerance=5e-5)
        if abs(float(rat) - val) < 5e-5 and rat.q <= 400:
            matches.append(f"rat~{rat}({val-float(rat):+.1e})")
    except Exception:
        pass
    base = max(1.0 - g_rat * q_rat, g_rat - 1.0) ** 2
    ck = 1.0 - g_rat * q_rat * (3.0 - g_rat - q_rat)
    fck = (val - base) / (ck - base) if (ck - base) > 1e-12 else 0.0
    matches.append(f"fCK={fck:.4f}")
    return " ".join(matches)


def main():
    t0 = time.time()
    dev, dev_str = pick_device()
    print(f"[INFO] Device: {dev_str}", flush=True)
    os.makedirs("results", exist_ok=True)
    results = {"device": dev_str}

    # --- 1. Explicit Perturbative Convex Witness ---
    pert = verify_explicit_witness()
    results["explicit_convex_witness"] = pert
    print(f"[E1] {time.time()-t0:.1f}s explicit convex witness: {pert}", flush=True)

    # --- 2a. Batched 2-Homogeneous Cusp Sweep ---
    cusp_qs = [0.1, 0.2, 0.25, 1.0 / 3.0, 0.4, 0.5, 0.6, 2.0 / 3.0, 0.75, 0.8]
    cusp_pairs = [(q, 2.0 / (1.0 + q)) for q in cusp_qs]
    nc_cusp = run_2hom_multipoint_sweep(cusp_pairs, dev, convex=False, K=32, M=512, R=64, steps_f32=2000, steps_f64=500, seed=42)
    cv_cusp = run_2hom_multipoint_sweep(cusp_pairs, dev, convex=True, K=32, M=512, R=64, steps_f32=1800, steps_f64=500, seed=43)
    cusp_table = []
    for i, (q, g) in enumerate(cusp_pairs):
        base = ((1.0 - q) / (1.0 + q)) ** 2
        ck = 1.0 - g * q * (3.0 - g - q)
        w_nc, p_nc = nc_cusp[i]
        w_cv, p_cv = cv_cusp[i]
        cusp_table.append({
            "q": q, "gamma": g, "baseline": base, "ck_bound": ck,
            "nonconvex": w_nc, "convex": w_cv,
            "pslq_nc": pslq_probe(w_nc["ratio"], q, g),
            "pslq_cv": pslq_probe(w_cv["ratio"], q, g),
        })
        if abs(q - 0.5) < 1e-9:
            results["q05_2hom_nc_params"] = p_nc.tolist()
            results["q05_2hom_cv_params"] = p_cv.tolist()
    results["cusp_sweep"] = cusp_table
    print(f"[E2a] {time.time()-t0:.1f}s cusp sweep done", flush=True)

    # --- 2b. Batched 2-Homogeneous Gamma Sweep at q = 0.5 ---
    gammas_05 = [1.05, 1.10, 1.15, 1.20, 1.25, 1.30, 4.0 / 3.0, 1.37, 1.40, 1.43, 1.46, 1.48]
    g05_pairs = [(0.5, g) for g in gammas_05]
    nc_g05 = run_2hom_multipoint_sweep(g05_pairs, dev, convex=False, K=32, M=512, R=64, steps_f32=1800, steps_f64=500, seed=101)
    cv_g05 = run_2hom_multipoint_sweep(g05_pairs, dev, convex=True, K=32, M=512, R=48, steps_f32=1600, steps_f64=450, seed=102)
    g05_table = []
    for i, (q, g) in enumerate(g05_pairs):
        base = max(1.0 - g * q, g - 1.0) ** 2
        ck = 1.0 - g * q * (3.0 - g - q)
        g05_table.append({
            "q": q, "gamma": g, "baseline": base, "ck_bound": ck,
            "nonconvex": nc_g05[i][0], "convex": cv_g05[i][0],
        })
    results["gamma_sweep_q05"] = g05_table
    print(f"[E2b] {time.time()-t0:.1f}s gamma sweep done", flush=True)

    # --- 3 & 4. Compactly Supported 2D Spectral Landscapes (Direct, NLS k=1, NLS k=2) ---
    nonhom_res = []
    for (q, g) in [(0.5, 4.0 / 3.0), (0.25, 8.0 / 5.0)]:
        for fam, cvx in [("direct", True), ("direct", False), ("nls_k1", False), ("nls_k2", False)]:
            r = optimize_2d_compact_spectral(q, g, fam, dev, convex=cvx, R=4.5, K=9, B=24, steps_f32=1500, steps_f64=350, seed=2026)
            nonhom_res.append(r)
            print(f"   [E3/4] {time.time()-t0:.1f}s ({q},{g:.3f}) {r['family']}: ratio={r['ratio']:.6f} ok={r['valid']} qt={r['q_true']:.5f}", flush=True)
    results["nonhom_2d"] = nonhom_res

    with open("results/c1_r1_b_results.json", "w") as fp:
        json.dump(results, fp, indent=2)

    # --- CONCISE FINAL SUMMARY (<= 55 lines!) ---
    print("=" * 98)
    print(f"FINAL SUMMARY (elapsed {time.time()-t0:.1f}s on {dev_str})")
    print(f"1) EXPLICIT CONVEX WITNESS (1/2,4/3, base=1/9=0.1111111): eps={pert['eps']} ratio={pert['ratio']:.9f} (+{pert['gain']:.3e}) lmax={pert['lmax']:.8f} lmin={pert['lmin']:.4f}")
    print("-" * 98)
    print("2) 2-HOM CUSP SWEEP (gamma=2/(1+q), Fourier K=32, 65536-angle exact verify):")
    print(f"{'q':>5} {'gam':>6} {'base':>8} {'CK':>8} | {'CVX':>8} {'ok':>2} {'+base':>8} | {'NCVX':>8} {'ok':>2} {'+base':>8} {'lmin':>6} {'dth':>6} {'hmin':>5} | PSLQ(NCVX)")
    for r in cusp_table:
        nc, cv = r["nonconvex"], r["convex"]
        print(f"{r['q']:5.3f} {r['gamma']:6.4f} {r['baseline']:8.5f} {r['ck_bound']:8.5f} | "
              f"{cv['ratio']:8.5f} {'Y' if cv['strictly_valid_at_target'] else 'N':>2} {cv['ratio']-r['baseline']:+8.5f} | "
              f"{nc['ratio']:8.5f} {'Y' if nc['strictly_valid_at_target'] else 'N':>2} {nc['ratio']-r['baseline']:+8.5f} "
              f"{nc['lmin']:6.2f} {nc['dtheta_deg']:6.1f} {nc['h_min']:5.3f} | {r['pslq_nc']}")
    print("-" * 98)
    print("3) 2-HOM GAMMA SWEEP at q=0.5:")
    print(f"{'gam':>6} {'base':>8} {'CK':>8} | {'CVX':>8} {'+base':>8} {'ok':>2} | {'NCVX':>8} {'+base':>8} {'ok':>2} {'lmin':>6} {'h0':>5} {'hp0':>6} {'h1':>5} {'dth':>6}")
    for r in g05_table:
        nc, cv = r["nonconvex"], r["convex"]
        print(f"{r['gamma']:6.4f} {r['baseline']:8.5f} {r['ck_bound']:8.5f} | "
              f"{cv['ratio']:8.5f} {cv['ratio']-r['baseline']:+8.5f} {'Y' if cv['strictly_valid_at_target'] else 'N':>2} | "
              f"{nc['ratio']:8.5f} {nc['ratio']-r['baseline']:+8.5f} {'Y' if nc['strictly_valid_at_target'] else 'N':>2} "
              f"{nc['lmin']:6.2f} {nc['h0']:5.3f} {nc['hp0']:6.3f} {nc['h1']:5.3f} {nc['dtheta_deg']:6.1f}")
    print("-" * 98)
    print("4) NON-HOMOGENEOUS COMPACT 2D SPECTRAL (exact outside [-4.5,4.5]^2, 201x201 FP64 verify):")
    for r in nonhom_res:
        base = max(1.0 - r["gamma"] * r["q_target"], r["gamma"] - 1.0) ** 2
        ck = 1.0 - r["gamma"] * r["q_target"] * (3.0 - r["gamma"] - r["q_target"])
        print(f"   ({r['q_target']:.2f},{r['gamma']:.4f}) {r['family']:12s}: ratio={r['ratio']:.6f} (base={base:.6f}, +base={r['ratio']-base:+.6f}, CK={ck:.5f}, qt={r['q_true']:.5f}, lmin={r['lmin']:+.3f}, ok={r['valid']})")
    q05_nc = [r["nonconvex"] for r in cusp_table if abs(r["q"] - 0.5) < 1e-9][0]
    print(f"5) (1/2,4/3) 2-HOM NCVX h(theta) 16-pt profile (th0=0): {q05_nc['profile16']}")
    print("=" * 98)


if __name__ == "__main__":
    main()

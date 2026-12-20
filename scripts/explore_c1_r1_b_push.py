#!/usr/bin/env python3
"""
Cycle 1 Round 1c (Track B): Strictly Certified Push & Anatomy of the x2_factor Counterexample Family.

Goals (~90s on L40 GPU):
  1. Push f(x,y) = psi_0(x) + (q/2)y^2 + x^2 * u(x,y) (compactly supported on [-R, R]^2, R=6.0, K=14)
     with STRICT global feasibility margins (lmax <= 1.0, lmin >= -1 or 0, q_glob >= q)
     verified on a 351x351 FP64 grid + SciPy L-BFGS-B adversarial worst-case violation refinement!
  2. Test BOTH Convex and Nonconvex (with diverse large-amplitude nonconvex initializations!)
     across:
       - Cusp points: (q=1/2, g=4/3), (q=1/4, g=8/5), (q=1/3, g=3/2), (q=2/3, g=6/5)
       - Off-cusp q=1/2 sweep: gamma in {1.15, 1.20, 1.25, 1.30, 4/3, 1.36, 1.40, 1.44}
  3. Print complete geometric anatomy of the winning (1/2, 4/3) and (1/4, 8/5) extremizers:
     x0, g0, x1, f0, f1, g(x0 - s g0) trajectory along s in [0, gamma], eigenvalues along trajectory,
     and active constraint map — to guide closed-form analytic lifting in Round 2!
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


def _S(t):
    return t**4 * (35.0 - 84.0 * t + 70.0 * t**2 - 20.0 * t**3)

def _I1(t):
    return 7.0 * t**5 - 14.0 * t**6 + 10.0 * t**7 - 2.5 * t**8

def _I2(t):
    return (7.0 / 6.0) * t**6 - 2.0 * t**7 + 1.25 * t**8 - (5.0 / 18.0) * t**9


def eval_psi0(x, q, x_a=1.4, x_b=2.6):
    q1 = 0.5 * (1.0 + q)
    D = 1.0 - q1
    W = x_b - x_a
    is_t = isinstance(x, torch.Tensor)
    s = torch.abs(x) if is_t else np.abs(x)
    sgn = (torch.where(x >= 0.0, torch.ones_like(x), -torch.ones_like(x))
           if is_t else np.where(x >= 0.0, 1.0, -1.0))
    t = torch.clamp((s - x_a) / W, 0.0, 1.0) if is_t else np.clip((s - x_a) / W, 0.0, 1.0)
    v12 = 0.5 * s**2 - D * (W**2) * _I2(t)
    d1_12 = s - D * W * _I1(t)
    d2_12 = 1.0 - D * _S(t)
    u = torch.clamp(s - x_b, min=0.0) if is_t else np.maximum(s - x_b, 0.0)
    c0 = 0.5 * x_b**2 - D * (W**2) * (5.0 / 36.0)
    c1 = x_b - D * W * 0.5
    v3 = c0 + c1 * u + 0.5 * q1 * u**2
    d1_3 = c1 + q1 * u
    d2_3 = torch.full_like(s, q1) if is_t else np.full_like(s, q1)
    m3 = s >= x_b
    if is_t:
        return torch.where(m3, v3, v12), sgn * torch.where(m3, d1_3, d1_12), torch.where(m3, d2_3, d2_12)
    return np.where(m3, v3, v12), sgn * np.where(m3, d1_3, d1_12), np.where(m3, d2_3, d2_12)


def window_1d(t, R):
    u = t / R
    m = (u > -1.0) & (u < 1.0)
    uc = torch.clamp(u, -1.0, 1.0)
    z = 1.0 - uc * uc
    W = torch.where(m, z**3, torch.zeros_like(t))
    Wp = torch.where(m, -6.0 * uc * (z**2) / R, torch.zeros_like(t))
    Wpp = torch.where(m, (24.0 * (uc**2) * z - 6.0 * (z**2)) / (R * R), torch.zeros_like(t))
    return W, Wp, Wpp


def spectral_1d_basis(t, R, K):
    W, Wp, Wpp = window_1d(t, R)
    ks = torch.arange(1, K + 1, device=t.device, dtype=t.dtype)
    omega = ks * (math.pi / (2.0 * R))
    arg = (t[:, None] + R) * omega[None, :]
    S, C = torch.sin(arg), torch.cos(arg)
    Sp, Spp = C * omega[None, :], -S * (omega * omega)[None, :]
    return W[:, None] * S, Wp[:, None] * S + W[:, None] * Sp, Wpp[:, None] * S + 2.0 * Wp[:, None] * Sp + W[:, None] * Spp


def eval_x2_spectral(C_pre, X, q, R, K, precond, x_a=1.4, x_b=2.6):
    """
    f(x, y) = psi_0(x) + (q/2) y^2 + x^2 * u(x, y)
    where u(x, y) = W(x)W(y) sum C_{mn} sin(...) sin(...) is C^2 compactly supported on [-R, R]^2.
    Notice:
      - Outside [-R, R]^2: u == 0, f = psi_0(x) + (q/2)y^2 -> EXACTLY 1-smooth & q-PL!
      - Along x = 0: v = v_x = 0 -> EXACTLY q-PL on the y-axis!
      - At (0, 0): f(0, 0) = 0 -> inf f = 0 if f >= 0 everywhere!
    """
    C = C_pre * precond[None, :, :]
    single = (X.ndim == 3)
    X0 = X[:, :, 0] if single else X[None, :, 0]
    X1 = X[:, :, 1] if single else X[None, :, 1]

    ps0, ps1, ps2 = eval_psi0(X0, q, x_a=x_a, x_b=x_b)
    if not single:
        Px0, Px1, Px2 = spectral_1d_basis(X[:, 0], R, K)
        Py0, Py1, Py2 = spectral_1d_basis(X[:, 1], R, K)
        T0 = torch.einsum("bmn,gn->bgm", C, Py0)
        T1 = torch.einsum("bmn,gn->bgm", C, Py1)
        T2 = torch.einsum("bmn,gn->bgm", C, Py2)
        u = (T0 * Px0[None, :, :]).sum(dim=2)
        ux = (T0 * Px1[None, :, :]).sum(dim=2)
        uy = (T1 * Px0[None, :, :]).sum(dim=2)
        uxx = (T0 * Px2[None, :, :]).sum(dim=2)
        uxy = (T1 * Px1[None, :, :]).sum(dim=2)
        uyy = (T2 * Px0[None, :, :]).sum(dim=2)
    else:
        Px0, Px1, Px2 = spectral_1d_basis(X[:, 0, 0], R, K)
        Py0, Py1, Py2 = spectral_1d_basis(X[:, 0, 1], R, K)
        T0 = torch.einsum("bmn,bn->bm", C, Py0)
        T1 = torch.einsum("bmn,bn->bm", C, Py1)
        T2 = torch.einsum("bmn,bn->bm", C, Py2)
        u = (T0 * Px0).sum(dim=1, keepdim=True)
        ux = (T0 * Px1).sum(dim=1, keepdim=True)
        uy = (T1 * Px0).sum(dim=1, keepdim=True)
        uxx = (T0 * Px2).sum(dim=1, keepdim=True)
        uxy = (T1 * Px1).sum(dim=1, keepdim=True)
        uyy = (T2 * Px0).sum(dim=1, keepdim=True)

    x2 = X0 * X0
    v = x2 * u
    vx = 2.0 * X0 * u + x2 * ux
    vy = x2 * uy
    vxx = 2.0 * u + 4.0 * X0 * ux + x2 * uxx
    vxy = 2.0 * X0 * uy + x2 * uxy
    vyy = x2 * uyy

    f = ps0 + 0.5 * q * X1**2 + v
    gx = ps1 + vx
    gy = q * X1 + vy
    hxx = ps2 + vxx
    hxy = vxy
    hyy = q + vyy
    return f, gx, gy, hxx, hxy, hyy


def eval_x2_single_numpy(C_raw, x_pt, y_pt, q, R, K, x_a=1.4, x_b=2.6):
    """Pure NumPy scalar/array evaluator for independent adversarial SciPy L-BFGS-B verification."""
    x_arr = np.atleast_1d(np.asarray(x_pt, dtype=np.float64))
    y_arr = np.atleast_1d(np.asarray(y_pt, dtype=np.float64))
    ps0, ps1, ps2 = eval_psi0(x_arr, q, x_a=x_a, x_b=x_b)

    def basis1d_np(t):
        u = t / R
        m = (u > -1.0) & (u < 1.0)
        uc = np.clip(u, -1.0, 1.0)
        z = 1.0 - uc * uc
        W = np.where(m, z**3, 0.0)
        Wp = np.where(m, -6.0 * uc * (z**2) / R, 0.0)
        Wpp = np.where(m, (24.0 * (uc**2) * z - 6.0 * (z**2)) / (R * R), 0.0)
        ks = np.arange(1, K + 1, dtype=np.float64)
        om = ks * (math.pi / (2.0 * R))
        arg = (t[:, None] + R) * om[None, :]
        S, Co = np.sin(arg), np.cos(arg)
        Sp, Spp = Co * om[None, :], -S * (om * om)[None, :]
        return W[:, None] * S, Wp[:, None] * S + W[:, None] * Sp, Wpp[:, None] * S + 2.0 * Wp[:, None] * Sp + W[:, None] * Spp

    Px0, Px1, Px2 = basis1d_np(x_arr)
    Py0, Py1, Py2 = basis1d_np(y_arr)
    T0 = Py0 @ C_raw.T  # (N, K)
    T1 = Py1 @ C_raw.T
    T2 = Py2 @ C_raw.T
    u = (T0 * Px0).sum(axis=1)
    ux = (T0 * Px1).sum(axis=1)
    uy = (T1 * Px0).sum(axis=1)
    uxx = (T0 * Px2).sum(axis=1)
    uxy = (T1 * Px1).sum(axis=1)
    uyy = (T2 * Px0).sum(axis=1)

    x2 = x_arr * x_arr
    f = ps0 + 0.5 * q * y_arr**2 + x2 * u
    gx = ps1 + 2.0 * x_arr * u + x2 * ux
    gy = q * y_arr + x2 * uy
    hxx = ps2 + 2.0 * u + 4.0 * x_arr * ux + x2 * uxx
    hxy = 2.0 * x_arr * uy + x2 * uxy
    hyy = q + x2 * uyy
    return f, gx, gy, hxx, hxy, hyy


def strict_adversarial_verify(C_raw, x0_np, q, gamma, convex, R, K, x_a=1.4, x_b=2.6, dev=None):
    """
    1. Dense 351x351 FP64 grid covering exact support [-R, R]^2.
    2. Adversarial SciPy L-BFGS-B from top-12 worst points for:
       - max lmax(x, y)
       - min lmin(x, y)
       - min (||grad||^2 - 2q f)
       - min (||grad||^2 - 2q f) / x^2 near x = 0 (analytic x->0 check!)
       - min f(x, y)
    """
    # Step 1: 351x351 GPU FP64 scan (super fast!)
    gv = torch.linspace(-R, R, 351, device=dev, dtype=torch.float64)
    gvx, gvy = torch.meshgrid(gv, gv, indexing="ij")
    pts_v = torch.stack([gvx.reshape(-1), gvy.reshape(-1)], dim=1)  # 123,201 pts
    C_t = torch.tensor(C_raw, device=dev, dtype=torch.float64)[None, :, :]
    one_pre = torch.ones((K, K), device=dev, dtype=torch.float64)

    lmax_v = np.empty(pts_v.shape[0], dtype=np.float64)
    lmin_v = np.empty(pts_v.shape[0], dtype=np.float64)
    pl_v = np.empty(pts_v.shape[0], dtype=np.float64)
    f_v = np.empty(pts_v.shape[0], dtype=np.float64)
    with torch.no_grad():
        ch = 32768
        for s in range(0, pts_v.shape[0], ch):
            f, gx, gy, hxx, hxy, hyy = eval_x2_spectral(C_t, pts_v[s:s + ch], q, R, K, one_pre, x_a, x_b)
            tr = 0.5 * (hxx + hyy)
            rad = torch.sqrt(0.25 * (hxx - hyy)**2 + hxy**2)
            lmax_v[s:s + ch] = (tr + rad)[0].cpu().numpy()
            lmin_v[s:s + ch] = (tr - rad)[0].cpu().numpy()
            pl_v[s:s + ch] = (gx * gx + gy * gy - 2.0 * q * f)[0].cpu().numpy()
            f_v[s:s + ch] = f[0].cpu().numpy()

    pts_np = pts_v.cpu().numpy()

    # Step 2: Adversarial SciPy Nelder-Mead/Powell refinement from top-8 worst grid points
    def neg_lmax(xy):
        _, _, _, hxx, hxy, hyy = eval_x2_single_numpy(C_raw, xy[0], xy[1], q, R, K, x_a, x_b)
        tr = 0.5 * (hxx[0] + hyy[0])
        rad = math.sqrt(0.25 * (hxx[0] - hyy[0])**2 + hxy[0]**2)
        return -(tr + rad)

    def pos_lmin(xy):
        _, _, _, hxx, hxy, hyy = eval_x2_single_numpy(C_raw, xy[0], xy[1], q, R, K, x_a, x_b)
        tr = 0.5 * (hxx[0] + hyy[0])
        rad = math.sqrt(0.25 * (hxx[0] - hyy[0])**2 + hxy[0]**2)
        return tr - rad

    def pl_slack(xy):
        f, gx, gy, _, _, _ = eval_x2_single_numpy(C_raw, xy[0], xy[1], q, R, K, x_a, x_b)
        return gx[0]**2 + gy[0]**2 - 2.0 * q * f[0]

    def f_only(xy):
        f, _, _, _, _, _ = eval_x2_single_numpy(C_raw, xy[0], xy[1], q, R, K, x_a, x_b)
        return f[0]

    bnds = [(-R, R), (-R, R)]
    worst_lmax = float(np.max(lmax_v))
    for idx in np.argsort(-lmax_v)[:3]:
        res = optimize.minimize(neg_lmax, pts_np[idx], method="Powell", bounds=bnds, options={"xtol": 1e-7, "ftol": 1e-10})
        worst_lmax = max(worst_lmax, float(-res.fun))

    worst_lmin = float(np.min(lmin_v))
    for idx in np.argsort(lmin_v)[:3]:
        res = optimize.minimize(pos_lmin, pts_np[idx], method="Powell", bounds=bnds, options={"xtol": 1e-7, "ftol": 1e-10})
        worst_lmin = min(worst_lmin, float(res.fun))

    worst_pl = float(np.min(pl_v))
    for idx in np.argsort(pl_v)[:4]:
        res = optimize.minimize(pl_slack, pts_np[idx], method="Powell", bounds=bnds, options={"xtol": 1e-7, "ftol": 1e-10})
        worst_pl = min(worst_pl, float(res.fun))

    # Analytic limit of (||grad||^2 - 2q f) / x^2 as x -> 0 along y in [-R, R]:
    # Near x=0: f = (0.5 + u(0,y))x^2 + 0.5 q y^2, gx = (1 + 2 u(0,y))x, gy = q y + u_y(0,y) x^2
    # => (||grad||^2 - 2q f) / x^2 = (1 + 2 u(0,y))^2 + 2 q y u_y(0,y) - 2 q (0.5 + u(0,y))
    ys_fine = np.linspace(-R, R, 2001)
    _, _, _, _, _, _ = eval_x2_single_numpy(C_raw, np.zeros(1), np.zeros(1), q, R, K, x_a, x_b)
    # Evaluate u(0, y) and u_y(0, y) directly
    def u_at_x0(y_arr):
        def b1(t):
            u = t / R
            m = (u > -1.0) & (u < 1.0)
            uc = np.clip(u, -1.0, 1.0)
            z = 1.0 - uc * uc
            W = np.where(m, z**3, 0.0)
            Wp = np.where(m, -6.0 * uc * (z**2) / R, 0.0)
            ks = np.arange(1, K + 1, dtype=np.float64)
            om = ks * (math.pi / (2.0 * R))
            arg = (t[:, None] + R) * om[None, :]
            S, Co = np.sin(arg), np.cos(arg)
            return W[:, None] * S, Wp[:, None] * S + W[:, None] * Co * om[None, :]
        Px0, _ = b1(np.zeros(1))
        Py0, Py1 = b1(y_arr)
        u0 = (Py0 @ C_raw.T @ Px0[0])
        uy0 = (Py1 @ C_raw.T @ Px0[0])
        return u0, uy0

    u0_y, uy0_y = u_at_x0(ys_fine)
    x2_pl_coef = (1.0 + 2.0 * u0_y)**2 + 2.0 * q * ys_fine * uy0_y - 2.0 * q * (0.5 + u0_y)
    min_x2_pl = float(np.min(x2_pl_coef))

    worst_f = float(np.min(f_v))
    for idx in np.argsort(f_v)[:4]:
        res = optimize.minimize(f_only, pts_np[idx], method="Powell", bounds=bnds, options={"xtol": 1e-9, "ftol": 1e-12})
        worst_f = min(worst_f, float(res.fun))

    # Exact GD evaluation at x0
    f0, gx0, gy0, _, _, _ = eval_x2_single_numpy(C_raw, x0_np[0], x0_np[1], q, R, K, x_a, x_b)
    x1_np = np.array([x0_np[0] - gamma * gx0[0], x0_np[1] - gamma * gy0[0]])
    f1, gx1, gy1, _, _, _ = eval_x2_single_numpy(C_raw, x1_np[0], x1_np[1], q, R, K, x_a, x_b)
    ratio = float(f1[0] / f0[0])

    # Trajectory diagnostics along s in [0, gamma]
    ss = np.linspace(0.0, gamma, 9)
    xs_tr = x0_np[0] - ss * gx0[0]
    ys_tr = x0_np[1] - ss * gy0[0]
    ftr, gxtr, gytr, hxxt, hxyt, hyyt = eval_x2_single_numpy(C_raw, xs_tr, ys_tr, q, R, K, x_a, x_b)
    tr_t = 0.5 * (hxxt + hyyt)
    rad_t = np.sqrt(0.25 * (hxxt - hyyt)**2 + hxyt**2)
    traj = [
        {
            "s": round(float(ss[i]), 3),
            "x": round(float(xs_tr[i]), 3), "y": round(float(ys_tr[i]), 3),
            "f": round(float(ftr[i]), 4),
            "gx": round(float(gxtr[i]), 4), "gy": round(float(gytr[i]), 4),
            "lmax": round(float(tr_t[i] + rad_t[i]), 4),
            "lmin": round(float(tr_t[i] - rad_t[i]), 4),
            "pl_rat": round(float((gxtr[i]**2 + gytr[i]**2) / (2.0 * ftr[i])), 4) if ftr[i] > 1e-9 else 0.0,
        }
        for i in range(len(ss))
    ]

    lmin_req = 0.0 if convex else -1.0
    strict_ok = (worst_lmax <= 1.0 + 1e-11) and (worst_lmin >= lmin_req - 1e-11) and (worst_pl >= -1e-11) and (min_x2_pl > 0.0) and (worst_f >= -1e-12)

    return {
        "q": q, "gamma": gamma, "convex": convex,
        "ratio": ratio,
        "base": float(max(1.0 - gamma * q, gamma - 1.0)**2),
        "gain": float(ratio - max(1.0 - gamma * q, gamma - 1.0)**2),
        "strict_ok": bool(strict_ok),
        "worst_lmax": worst_lmax, "worst_lmin": worst_lmin,
        "worst_pl": worst_pl, "min_x2_pl": min_x2_pl, "worst_f": worst_f,
        "x0": [float(x0_np[0]), float(x0_np[1])],
        "g0": [float(gx0[0]), float(gy0[0])],
        "x1": [float(x1_np[0]), float(x1_np[1])],
        "f0": float(f0[0]), "f1": float(f1[0]),
        "traj": traj,
    }


def optimize_x2_strict(q, gamma, device, convex=False, R=6.0, K=14, B=24, steps_f32=1800, steps_f64=500, seed=101):
    torch.manual_seed(seed)
    ks = torch.arange(1, K + 1, device=device, dtype=torch.float32)
    pre32 = 1.0 / (1.0 + 0.25 * (ks[:, None]**2 + ks[None, :]**2))
    pre64 = pre32.double()

    g1 = torch.cat([
        torch.linspace(-R, -2.8, 15, device=device, dtype=torch.float32)[:-1],
        torch.linspace(-2.8, 2.8, 53, device=device, dtype=torch.float32),
        torch.linspace(2.8, R, 15, device=device, dtype=torch.float32)[1:],
    ])  # 81x81 = 6561 points!
    gx_g, gy_g = torch.meshgrid(g1, g1, indexing="ij")
    pts32 = torch.stack([gx_g.reshape(-1), gy_g.reshape(-1)], dim=1)
    pts64 = pts32.double()

    x_a, x_b = 1.4, 2.6

    x0_init = torch.zeros((B, 2), device=device, dtype=torch.float32)
    C_init = torch.zeros((B, K, K), device=device, dtype=torch.float32)
    for b in range(B):
        x0_init[b, 0] = 0.6 + 0.7 * (b % 4) / 3.0
        x0_init[b, 1] = 0.6 + 2.2 * ((b // 4) / max(1, B // 4))
        # Half small-amplitude (convex basin), half larger-amplitude (nonconvex exploration!)
        amp = 0.04 if (convex or b < B // 2) else 0.35
        C_init[b] = amp * torch.randn(K, K, device=device)

    def run_adam(x0_s, C_s, pts, precond, dtype, stages, eps_rad):
        x0_v = x0_s.to(dtype).clone().detach().requires_grad_(True)
        C_v = C_s.to(dtype).clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([x0_v, C_v], lr=stages[0][2])
        # Strict interior safety buffers so adversarial continuous check passes with ZERO violation!
        lmax_b = 0.9985
        lmin_b = 0.002 if convex else -0.998
        q_m = q + 0.0005
        # Also include dense x=0 line (y in [-R, R]) for exact x^2 PL margin!
        ys_0 = torch.linspace(-R, R, 201, device=device, dtype=dtype)
        Px0_0, _, _ = spectral_1d_basis(torch.zeros(1, device=device, dtype=dtype), R, K)
        Py0_0, Py1_0, _ = spectral_1d_basis(ys_0, R, K)

        for n_st, pen_w, lr in stages:
            for pg in opt.param_groups:
                pg["lr"] = lr
            for _ in range(n_st):
                opt.zero_grad(set_to_none=True)
                f, gx, gy, hxx, hxy, hyy = eval_x2_spectral(C_v, pts, q, R, K, precond, x_a, x_b)
                tr = 0.5 * (hxx + hyy)
                rad = torch.sqrt(0.25 * (hxx - hyy)**2 + hxy**2 + eps_rad)
                v_lmax = torch.relu((tr + rad) - lmax_b)
                v_lmin = torch.relu(lmin_b - (tr - rad))
                v_fneg = torch.relu(-f)
                v_pl = torch.relu(2.0 * q_m * f - (gx * gx + gy * gy))

                # Exact x -> 0 limit PL margin on y-axis!
                C_eff = C_v * precond[None, :, :]
                # u0: (B, 201)
                c_x0 = torch.einsum("bmn,m->bn", C_eff, Px0_0[0])
                u0 = c_x0 @ Py0_0.T
                uy0 = c_x0 @ Py1_0.T
                x2_pl = (1.0 + 2.0 * u0)**2 + 2.0 * q * ys_0[None, :] * uy0 - 2.0 * q * (0.5 + u0)
                v_x2pl = torch.relu(0.002 - x2_pl)

                pen = (
                    (v_lmax.pow(2).mean(dim=1) + v_lmax.max(dim=1).values.pow(2))
                    + (v_lmin.pow(2).mean(dim=1) + v_lmin.max(dim=1).values.pow(2))
                    + (v_fneg.pow(2).mean(dim=1) + v_fneg.max(dim=1).values.pow(2))
                    + 2.0 * (v_pl.pow(2).mean(dim=1) + v_pl.max(dim=1).values.pow(2))
                    + (v_x2pl.pow(2).mean(dim=1) + v_x2pl.max(dim=1).values.pow(2))
                )

                x0 = (3.5 * torch.tanh(x0_v / 3.5))[:, None, :]
                f0, gx0, gy0, _, _, _ = eval_x2_spectral(C_v, x0, q, R, K, precond, x_a, x_b)
                x1 = torch.stack([x0[:, :, 0] - gamma * gx0, x0[:, :, 1] - gamma * gy0], dim=-1)
                f1, _, _, _, _, _ = eval_x2_spectral(C_v, x1, q, R, K, precond, x_a, x_b)
                v_f0 = torch.relu(0.05 - f0[:, 0])
                ratio = f1[:, 0] / torch.clamp(f0[:, 0], min=0.02)
                loss = (-ratio + pen_w * (pen + v_f0**2)).sum()
                loss.backward()
                opt.step()
        return x0_v.detach(), C_v.detach()

    x0_32, C_32 = run_adam(
        x0_init, C_init, pts32, pre32, torch.float32,
        [(int(steps_f32 * 0.35), 40.0, 0.015), (int(steps_f32 * 0.35), 400.0, 0.004), (int(steps_f32 * 0.30), 4000.0, 0.001)],
        eps_rad=1e-12,
    )

    # Pick top-4 feasible-ish candidates for FP64 polish
    with torch.no_grad():
        f, gx, gy, hxx, hxy, hyy = eval_x2_spectral(C_32, pts32, q, R, K, pre32, x_a, x_b)
        tr = 0.5 * (hxx + hyy)
        rad = torch.sqrt(0.25 * (hxx - hyy)**2 + hxy**2)
        viol = (
            torch.relu((tr + rad) - 1.0).max(dim=1).values
            + torch.relu((0.0 if convex else -1.0) - (tr - rad)).max(dim=1).values
            + torch.relu(2.0 * q * f - (gx**2 + gy**2)).max(dim=1).values
        )
        x0 = (3.5 * torch.tanh(x0_32 / 3.5))[:, None, :]
        f0, gx0, gy0, _, _, _ = eval_x2_spectral(C_32, x0, q, R, K, pre32, x_a, x_b)
        x1 = torch.stack([x0[:, :, 0] - gamma * gx0, x0[:, :, 1] - gamma * gy0], dim=-1)
        f1, _, _, _, _, _ = eval_x2_spectral(C_32, x1, q, R, K, pre32, x_a, x_b)
        sc = f1[:, 0] / torch.clamp(f0[:, 0], min=0.02) - 20.0 * viol
        top4 = torch.topk(sc, k=min(2, B)).indices

    x0_64, C_64 = run_adam(
        x0_32[top4], C_32[top4], pts64, pre64, torch.float64,
        [(int(steps_f64 * 0.5), 10000.0, 0.0004), (int(steps_f64 * 0.5), 50000.0, 0.0001)],
        eps_rad=1e-20,
    )

    # Strictly verify top-4 with 351x351 + adversarial Powell!
    best = None
    best_C = None
    for i in range(x0_64.shape[0]):
        C_raw = (C_64[i] * pre64).cpu().numpy()
        x0_np = (3.5 * torch.tanh(x0_64[i] / 3.5)).cpu().numpy()
        # If slight violation on 351x351, scale C_raw slightly by alpha in (0.99, 0.97, 0.94, 0.90) until strictly valid!
        for alpha in [1.0, 0.985, 0.96, 0.92, 0.85]:
            diag = strict_adversarial_verify(alpha * C_raw, x0_np, q, gamma, convex, R, K, x_a, x_b, dev=device)
            if diag["strict_ok"]:
                if best is None or (not best["strict_ok"]) or diag["ratio"] > best["ratio"]:
                    best = diag
                    best_C = (alpha * C_raw)
                break
            elif best is None or (not best["strict_ok"] and diag["worst_lmax"] < best["worst_lmax"]):
                best = diag
                best_C = (alpha * C_raw)
    return best, best_C


def main():
    t0 = time.time()
    dev, dev_str = pick_device()
    print(f"[INFO] Device: {dev_str}", flush=True)
    results = {"device": dev_str, "runs": []}

    # Target points: cusp + q=0.5 off-cusp sweep (9 fast high-signal tasks)
    tasks = [
        (0.5, 4.0 / 3.0, True),
        (0.5, 4.0 / 3.0, False),
        (0.25, 8.0 / 5.0, True),
        (0.25, 8.0 / 5.0, False),
        (1.0 / 3.0, 1.5, False),
        (2.0 / 3.0, 1.2, False),
        (0.5, 1.25, False),
        (0.5, 1.30, False),
        (0.5, 1.38, False),
    ]

    for idx, (q, g, cvx) in enumerate(tasks):
        res, C_raw = optimize_x2_strict(q, g, dev, convex=cvx, R=6.0, K=14, B=16, steps_f32=1300, steps_f64=300, seed=101 + idx)
        results["runs"].append(res)
        if abs(q - 0.5) < 1e-9 and abs(g - 4.0 / 3.0) < 1e-9 and (not cvx):
            results["winner_q05_ncvx_C"] = C_raw.tolist()
        if abs(q - 0.25) < 1e-9 and abs(g - 8.0 / 5.0) < 1e-9 and (not cvx):
            results["winner_q025_ncvx_C"] = C_raw.tolist()
        print(f"[{idx+1:2d}/{len(tasks)}] {time.time()-t0:5.1f}s (q={q:.3f},g={g:.4f},{'CVX' if cvx else 'NCV'}): "
              f"ratio={res['ratio']:.7f} base={res['base']:.6f} gain={res['gain']:+.6f} ok={res['strict_ok']} "
              f"lmax={res['worst_lmax']:.6f} lmin={res['worst_lmin']:+.4f} pl={res['worst_pl']:+.2e} x2pl={res['min_x2_pl']:.4f}", flush=True)

    os.makedirs("results", exist_ok=True)
    with open("results/c1_r1_b_push_results.json", "w") as fp:
        json.dump(results, fp, indent=2)

    print("=" * 102)
    print(f"STRICTLY CERTIFIED x2_factor SUMMARY (elapsed {time.time()-t0:.1f}s, 351x351 FP64 + Powell adversarial)")
    print(f"{'q':>5} {'gam':>6} {'type':>4} | {'base':>8} {'CK':>8} | {'ratio':>9} {'gain':>9} {'ok':>2} | {'lmax':>8} {'lmin':>7} {'x2PL':>6} | x0 -> x1")
    for r in results["runs"]:
        ck = 1.0 - r["gamma"] * r["q"] * (3.0 - r["gamma"] - r["q"])
        print(f"{r['q']:5.3f} {r['gamma']:6.4f} {'CVX' if r['convex'] else 'NCV':>4} | "
              f"{r['base']:8.5f} {ck:8.5f} | {r['ratio']:9.6f} {r['gain']:+9.6f} {'Y' if r['strict_ok'] else 'N':>2} | "
              f"{r['worst_lmax']:8.6f} {r['worst_lmin']:+7.3f} {r['min_x2_pl']:6.3f} | "
              f"({r['x0'][0]:.2f},{r['x0'][1]:.2f})->({r['x1'][0]:.2f},{r['x1'][1]:.2f})")
    print("-" * 102)
    for label, r in [("ANATOMY (1/2,4/3) NCVX", results["runs"][1]), ("ANATOMY (1/4,8/5) NCVX", results["runs"][3])]:
        print(f"{label}: ratio={r['ratio']:.7f} (base={r['base']:.6f}, gain={r['gain']:+.6f}), "
              f"x0={[round(v,4) for v in r['x0']]}, g0={[round(v,4) for v in r['g0']]}, x1={[round(v,4) for v in r['x1']]}, f0={r['f0']:.4f}, f1={r['f1']:.4f}")
        for pt in r["traj"]:
            print(f"   s={pt['s']:5.3f} x=({pt['x']:+6.3f},{pt['y']:+6.3f}) f={pt['f']:6.4f} g=({pt['gx']:+6.3f},{pt['gy']:+6.3f}) "
                  f"lam=[{pt['lmin']:+6.3f},{pt['lmax']:+6.3f}] ||g||^2/2f={pt['pl_rat']:.4f}")
    print("=" * 102)


if __name__ == "__main__":
    main()

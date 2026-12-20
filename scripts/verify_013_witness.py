#!/usr/bin/env python3
"""
Cycle 1 Round 1d (Track B): Fast 45s Adversarial Verification & Anatomy of the 0.1308 / 0.3823 Witnesses
+ Exact Rational (`fractions.Fraction`) Spot-Check of the Explicit Convex Counterexample E1.

Fixes the lmax_b=0.9985 boundary conflict bug from push.py (by using lmax_b=0.99999 and q_m=q+1e-5,
then applying exact rescaling L_true = max(1.0, worst_lmax, -worst_lmin) so L_eff <= 1.0 ALWAYS,
and comparing ratio strictly against max(1 - gamma*q_glob, gamma - 1)^2!).
"""

from fractions import Fraction
import json
import math
import os
import time
import numpy as np
import torch
from scipy import optimize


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


def exact_rational_e1_spotcheck():
    """Zero-float exact Fraction evaluation of E1 at x0=(1,1), q=1/2, gamma=4/3, eps=1/2000."""
    q = Fraction(1, 2)
    gamma = Fraction(4, 3)
    eps = Fraction(1, 2000)
    # At y=1, ya=3/4, yb=7/4 -> t = 1/4, u = 3/4
    t = Fraction(1, 4)
    u = Fraction(3, 4)
    z = 64 * (t**3) * (u**3)
    zp = 64 * 3 * (t**2) * (u**2) * (1 - 2 * t)
    eta1 = z * z
    etap1 = 2 * z * zp
    # At x=1 (|x|<=2): psi0(1)=1/2, psi0'(1)=1, phi(1)=1, phi'(1)=2
    f0 = Fraction(1, 2) + q * Fraction(1, 2) - eps * 1 * eta1
    gx0 = Fraction(1, 1) - eps * 2 * eta1
    gy0 = q * 1 - eps * 1 * etap1
    x1 = 1 - gamma * gx0
    y1 = 1 - gamma * gy0
    assert abs(x1) <= 2 and y1 <= Fraction(3, 4), (x1, y1)
    # At x1, y1: eta(y1) = 0, psi0(x1) = x1^2 / 2
    f1 = Fraction(1, 2) * (x1**2) + Fraction(1, 2) * q * (y1**2)
    ratio = f1 / f0
    diff = ratio - Fraction(1, 9)
    return {
        "f0_exact": str(f0), "f1_exact": str(f1),
        "ratio_float": float(ratio),
        "diff_above_1_over_9_float": float(diff),
        "strictly_positive": bool(diff > 0),
        "x1": [float(x1), float(y1)],
    }


def _S(t):
    return t**4 * (35.0 - 84.0 * t + 70.0 * t**2 - 20.0 * t**3)

def _I1(t):
    return 7.0 * t**5 - 14.0 * t**6 + 10.0 * t**7 - 2.5 * t**8

def _I2(t):
    return (7.0 / 6.0) * t**6 - 2.0 * t**7 + 1.25 * t**8 - (5.0 / 18.0) * t**9


def eval_psi0(x, q, x_a=1.2, x_b=2.2):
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


def eval_x2_spectral(C_pre, X, q, R, K, precond, x_a=1.2, x_b=2.2):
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
    f = ps0 + 0.5 * q * X1**2 + x2 * u
    gx = ps1 + 2.0 * X0 * u + x2 * ux
    gy = q * X1 + x2 * uy
    hxx = ps2 + 2.0 * u + 4.0 * X0 * ux + x2 * uxx
    hxy = 2.0 * X0 * uy + x2 * uxy
    hyy = q + x2 * uyy
    return f, gx, gy, hxx, hxy, hyy


def eval_x2_np(C_raw, x_pt, y_pt, q, R, K, x_a=1.2, x_b=2.2):
    x_arr = np.atleast_1d(np.asarray(x_pt, dtype=np.float64))
    y_arr = np.atleast_1d(np.asarray(y_pt, dtype=np.float64))
    ps0, ps1, ps2 = eval_psi0(x_arr, q, x_a=x_a, x_b=x_b)

    def b1(t):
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

    Px0, Px1, Px2 = b1(x_arr)
    Py0, Py1, Py2 = b1(y_arr)
    T0, T1, T2 = Py0 @ C_raw.T, Py1 @ C_raw.T, Py2 @ C_raw.T
    u = (T0 * Px0).sum(axis=1)
    ux = (T0 * Px1).sum(axis=1)
    uy = (T1 * Px0).sum(axis=1)
    uxx = (T0 * Px2).sum(axis=1)
    uxy = (T1 * Px1).sum(axis=1)
    uyy = (T2 * Px0).sum(axis=1)
    x2 = x_arr * x_arr
    return (ps0 + 0.5 * q * y_arr**2 + x2 * u,
            ps1 + 2.0 * x_arr * u + x2 * ux,
            q * y_arr + x2 * uy,
            ps2 + 2.0 * u + 4.0 * x_arr * ux + x2 * uxx,
            2.0 * x_arr * uy + x2 * uxy,
            q + x2 * uyy)


def run_and_adversarially_verify(q, gamma, convex, dev, R=4.5, K=12, B=20, seed=77):
    torch.manual_seed(seed)
    ks = torch.arange(1, K + 1, device=dev, dtype=torch.float32)
    pre32 = 1.0 / (1.0 + 0.25 * (ks[:, None]**2 + ks[None, :]**2))
    pre64 = pre32.double()
    x_a, x_b = 1.2, 2.2

    g1 = torch.cat([
        torch.linspace(-R, -2.2, 18, device=dev, dtype=torch.float32)[:-1],
        torch.linspace(-2.2, 2.2, 55, device=dev, dtype=torch.float32),
        torch.linspace(2.2, R, 18, device=dev, dtype=torch.float32)[1:],
    ])
    gx_g, gy_g = torch.meshgrid(g1, g1, indexing="ij")
    pts32 = torch.stack([gx_g.reshape(-1), gy_g.reshape(-1)], dim=1)
    pts64 = pts32.double()

    x0_init = torch.zeros((B, 2), device=dev, dtype=torch.float32)
    C_init = torch.zeros((B, K, K), device=dev, dtype=torch.float32)
    for b in range(B):
        x0_init[b, 0] = 0.7 + 0.5 * (b % 3) / 2.0
        x0_init[b, 1] = 0.4 + 1.8 * ((b // 3) / max(1, B // 3))
        C_init[b] = (0.04 if (convex or b < B // 2) else 0.25) * torch.randn(K, K, device=dev)

    def run_adam(x0_s, C_s, pts, precond, dtype, stages, eps_rad):
        x0_v = x0_s.to(dtype).clone().detach().requires_grad_(True)
        C_v = C_s.to(dtype).clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([x0_v, C_v], lr=stages[0][2])
        lmax_b = 1.0
        lmin_b = 0.0005 if convex else -0.9995
        q_m = q + 1e-4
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
                pen = (
                    (v_lmax.pow(2).mean(dim=1) + v_lmax.max(dim=1).values.pow(2))
                    + (v_lmin.pow(2).mean(dim=1) + v_lmin.max(dim=1).values.pow(2))
                    + (v_fneg.pow(2).mean(dim=1) + v_fneg.max(dim=1).values.pow(2))
                    + 2.0 * (v_pl.pow(2).mean(dim=1) + v_pl.max(dim=1).values.pow(2))
                )
                x0 = (3.0 * torch.tanh(x0_v / 3.0))[:, None, :]
                f0, gx0, gy0, _, _, _ = eval_x2_spectral(C_v, x0, q, R, K, precond, x_a, x_b)
                x1 = torch.stack([x0[:, :, 0] - gamma * gx0, x0[:, :, 1] - gamma * gy0], dim=-1)
                f1, _, _, _, _, _ = eval_x2_spectral(C_v, x1, q, R, K, precond, x_a, x_b)
                v_f0 = torch.relu(0.05 - f0[:, 0])
                ratio = f1[:, 0] / torch.clamp(f0[:, 0], min=0.02)
                loss = (-ratio + pen_w * (pen + v_f0**2)).sum()
                loss.backward()
                opt.step()
        return x0_v.detach(), C_v.detach()

    x0_32, C_32 = run_adam(x0_init, C_init, pts32, pre32, torch.float32,
                           [(550, 30.0, 0.012), (550, 300.0, 0.003), (500, 3000.0, 0.0008)], 1e-12)

    with torch.no_grad():
        f, gx, gy, hxx, hxy, hyy = eval_x2_spectral(C_32, pts32, q, R, K, pre32, x_a, x_b)
        tr = 0.5 * (hxx + hyy)
        rad = torch.sqrt(0.25 * (hxx - hyy)**2 + hxy**2)
        L_e = torch.maximum(torch.ones(B, device=dev), torch.maximum((tr + rad).max(dim=1).values, -(tr - rad).min(dim=1).values))
        q_e = torch.where(f > 1e-4, (gx**2 + gy**2) / (2.0 * torch.clamp(f, min=1e-12)), torch.full_like(f, 1e9)).min(dim=1).values / L_e
        x0 = (3.0 * torch.tanh(x0_32 / 3.0))[:, None, :]
        f0, gx0, gy0, _, _, _ = eval_x2_spectral(C_32, x0, q, R, K, pre32, x_a, x_b)
        x1 = torch.stack([x0[:, :, 0] - (gamma / L_e[:, None]) * gx0, x0[:, :, 1] - (gamma / L_e[:, None]) * gy0], dim=-1)
        f1, _, _, _, _, _ = eval_x2_spectral(C_32, x1, q, R, K, pre32, x_a, x_b)
        sc = f1[:, 0] / torch.clamp(f0[:, 0], min=0.02) - 10.0 * torch.relu(q - q_e)
        if convex:
            sc -= 10.0 * torch.relu(-(tr - rad).min(dim=1).values)
        top2 = torch.topk(sc, k=2).indices

    x0_64, C_64 = run_adam(x0_32[top2], C_32[top2], pts64, pre64, torch.float64,
                           [(200, 6000.0, 0.0004), (200, 30000.0, 0.0001)], 1e-20)

    # Full adversarial verification of winner with EXACT rescaling f_tilde = f / L_true!
    gv = torch.linspace(-R, R, 351, device=dev, dtype=torch.float64)
    gvx, gvy = torch.meshgrid(gv, gv, indexing="ij")
    pts_v = torch.stack([gvx.reshape(-1), gvy.reshape(-1)], dim=1)
    pts_np = pts_v.cpu().numpy()
    one_pre = torch.ones((K, K), device=dev, dtype=torch.float64)

    best_out = None
    best_C = None
    for i in range(2):
        C_raw = (C_64[i] * pre64).cpu().numpy()
        x0_np = (3.0 * torch.tanh(x0_64[i] / 3.0)).cpu().numpy()
        C_t = torch.tensor(C_raw, device=dev, dtype=torch.float64)[None, :, :]
        lmax_v = np.empty(pts_v.shape[0])
        lmin_v = np.empty(pts_v.shape[0])
        q_v = np.empty(pts_v.shape[0])
        f_v = np.empty(pts_v.shape[0])
        with torch.no_grad():
            for s in range(0, pts_v.shape[0], 32768):
                f, gx, gy, hxx, hxy, hyy = eval_x2_spectral(C_t, pts_v[s:s + 32768], q, R, K, one_pre, x_a, x_b)
                tr = 0.5 * (hxx + hyy)
                rad = torch.sqrt(0.25 * (hxx - hyy)**2 + hxy**2)
                lmax_v[s:s + 32768] = (tr + rad)[0].cpu().numpy()
                lmin_v[s:s + 32768] = (tr - rad)[0].cpu().numpy()
                fn = f[0].cpu().numpy()
                f_v[s:s + 32768] = fn
                gn2 = (gx * gx + gy * gy)[0].cpu().numpy()
                q_v[s:s + 32768] = np.where(fn > 1e-8, gn2 / (2.0 * np.maximum(fn, 1e-30)), np.inf)

        # Adversarial Powell refinement!
        bnds = [(-R, R), (-R, R)]
        worst_lmax = max(1.0, float(np.max(lmax_v)))
        for idx in np.argsort(-lmax_v)[:4]:
            r_opt = optimize.minimize(lambda xy: -(0.5*(eval_x2_np(C_raw,xy[0],xy[1],q,R,K,x_a,x_b)[3][0]+eval_x2_np(C_raw,xy[0],xy[1],q,R,K,x_a,x_b)[5][0]) + math.sqrt(0.25*(eval_x2_np(C_raw,xy[0],xy[1],q,R,K,x_a,x_b)[3][0]-eval_x2_np(C_raw,xy[0],xy[1],q,R,K,x_a,x_b)[5][0])**2 + eval_x2_np(C_raw,xy[0],xy[1],q,R,K,x_a,x_b)[4][0]**2)),
                                      pts_np[idx], method="Powell", bounds=bnds, options={"xtol": 1e-7, "ftol": 1e-10})
            worst_lmax = max(worst_lmax, float(-r_opt.fun))

        worst_lmin = float(np.min(lmin_v))
        for idx in np.argsort(lmin_v)[:3]:
            r_opt = optimize.minimize(lambda xy: (0.5*(eval_x2_np(C_raw,xy[0],xy[1],q,R,K,x_a,x_b)[3][0]+eval_x2_np(C_raw,xy[0],xy[1],q,R,K,x_a,x_b)[5][0]) - math.sqrt(0.25*(eval_x2_np(C_raw,xy[0],xy[1],q,R,K,x_a,x_b)[3][0]-eval_x2_np(C_raw,xy[0],xy[1],q,R,K,x_a,x_b)[5][0])**2 + eval_x2_np(C_raw,xy[0],xy[1],q,R,K,x_a,x_b)[4][0]**2)),
                                      pts_np[idx], method="Powell", bounds=bnds, options={"xtol": 1e-7, "ftol": 1e-10})
            worst_lmin = min(worst_lmin, float(r_opt.fun))

        L_true = max(1.0, worst_lmax, -worst_lmin) * (1.0 + 1e-10)

        # True q_min across ALL R^2 after rescaling by L_true!
        def q_ratio_fn(xy):
            fn, gxn, gyn, _, _, _ = eval_x2_np(C_raw, xy[0], xy[1], q, R, K, x_a, x_b)
            if fn[0] <= 1e-12:
                return 1e9
            return (gxn[0]**2 + gyn[0]**2) / (2.0 * fn[0])

        q_min_in = float(np.min(q_v))
        for idx in np.argsort(q_v)[:6]:
            r_opt = optimize.minimize(q_ratio_fn, pts_np[idx], method="Powell", bounds=bnds, options={"xtol": 1e-7, "ftol": 1e-10})
            q_min_in = min(q_min_in, float(r_opt.fun))

        # Analytic x -> 0 limit check along y in [-R, R]:
        # Note: ||grad||^2 - 2 q_eff f = (q^2 y^2 - q_eff q y^2) + x^2*(...)
        # Since f(0, y) = 0.5 q y^2 and ||grad(0, y)||^2 = q^2 y^2, on x=0 ratio is q!
        # Wait: if x^2 coef of ||grad||^2 - 2 q f is NEGATIVE, then at tiny x > 0, ratio dips BELOW q!!
        # Let's compute exact min of x^2_pl_coef at q_raw = q!
        ys_f = np.linspace(-R, R, 2001)
        def b1_np(t):
            u = t / R
            m = (u > -1.0) & (u < 1.0)
            uc = np.clip(u, -1.0, 1.0)
            z = 1.0 - uc * uc
            W = np.where(m, z**3, 0.0)
            Wp = np.where(m, -6.0 * uc * (z**2) / R, 0.0)
            ks_np = np.arange(1, K + 1, dtype=np.float64)
            om = ks_np * (math.pi / (2.0 * R))
            arg = (t[:, None] + R) * om[None, :]
            S, Co = np.sin(arg), np.cos(arg)
            return W[:, None] * S, Wp[:, None] * S + W[:, None] * Co * om[None, :]
        Px0_0, _ = b1_np(np.zeros(1))
        Py0_0, Py1_0 = b1_np(ys_f)
        u0_y = Py0_0 @ C_raw.T @ Px0_0[0]
        uy0_y = Py1_0 @ C_raw.T @ Px0_0[0]
        x2_pl_coef = (1.0 + 2.0 * u0_y)**2 + 2.0 * q * ys_f * uy0_y - 2.0 * q * (0.5 + u0_y)
        min_x2_pl = float(np.min(x2_pl_coef))
        # Also evaluate actual q_ratio at tiny x = 1e-4 along all ys_f!
        f_tiny, gx_tiny, gy_tiny, _, _, _ = eval_x2_np(C_raw, np.full_like(ys_f, 1e-4), ys_f, q, R, K, x_a, x_b)
        q_tiny = float(np.min(np.where(f_tiny > 1e-12, (gx_tiny**2 + gy_tiny**2) / (2.0 * np.maximum(f_tiny, 1e-30)), np.inf)))
        q_min_in = min(q_min_in, q_tiny)

        # Also check near (0, 0): u(0,0) must satisfy 0.5 + u(0,0) > 0 and min_f >= 0
        min_f = float(np.min(f_v))
        q_true_glob = min(q_min_in, q) / L_true

        # Exact GD step on rescaled f_tilde = f / L_true:
        f0, gx0, gy0, _, _, _ = eval_x2_np(C_raw, x0_np[0], x0_np[1], q, R, K, x_a, x_b)
        x1_s = np.array([x0_np[0] - (gamma / L_true) * gx0[0], x0_np[1] - (gamma / L_true) * gy0[0]])
        f1, _, _, _, _, _ = eval_x2_np(C_raw, x1_s[0], x1_s[1], q, R, K, x_a, x_b)
        ratio_s = float(f1[0] / f0[0])
        base_qtrue = max(1.0 - gamma * q_true_glob, gamma - 1.0) ** 2

        # Trajectory anatomy
        ss = np.linspace(0.0, gamma, 9)
        xs_t = x0_np[0] - (ss / L_true) * gx0[0]
        ys_t = x0_np[1] - (ss / L_true) * gy0[0]
        ft, gxt, gyt, hxxt, hxyt, hyyt = eval_x2_np(C_raw, xs_t, ys_t, q, R, K, x_a, x_b)
        trt = 0.5 * (hxxt + hyyt) / L_true
        radt = np.sqrt(0.25 * (hxxt - hyyt)**2 + hxyt**2) / L_true
        traj = [
            f"s={ss[k]:.2f} x=({xs_t[k]:+.3f},{ys_t[k]:+.3f}) f={ft[k]/L_true:.4f} g=({gxt[k]/L_true:+.3f},{gyt[k]/L_true:+.3f}) lam=[{trt[k]-radt[k]:+.3f},{trt[k]+radt[k]:+.3f}] pl={(gxt[k]**2+gyt[k]**2)/(2*ft[k]*L_true):.4f}"
            for k in range(len(ss))
        ]

        out = {
            "q_target": q, "gamma": gamma, "convex": convex,
            "L_true": float(L_true), "lmax_raw": float(worst_lmax), "lmin_rescaled": float(worst_lmin / L_true),
            "q_true_glob": float(q_true_glob), "q_min_in_raw": float(q_min_in),
            "min_x2_pl_raw": float(min_x2_pl), "min_f": float(min_f),
            "ratio_rescaled": ratio_s, "base_at_qtrue": float(base_qtrue),
            "strict_gain_above_base_qtrue": float(ratio_s - base_qtrue),
            "x0": [float(x0_np[0]), float(x0_np[1])],
            "g0_rescaled": [float(gx0[0] / L_true), float(gy0[0] / L_true)],
            "x1_rescaled": [float(x1_s[0]), float(x1_s[1])],
            "traj": traj,
        }
        if best_out is None or out["strict_gain_above_base_qtrue"] > best_out["strict_gain_above_base_qtrue"]:
            best_out = out
            best_C = C_raw
    return best_out, best_C


def main():
    t0 = time.time()
    dev, dev_str = pick_device()
    print(f"[INFO] Device: {dev_str}", flush=True)

    rat_check = exact_rational_e1_spotcheck()
    print(f"[RATIONAL E1 CHECK] {rat_check}", flush=True)

    cases = [
        (0.5, 4.0 / 3.0, True),
        (0.5, 4.0 / 3.0, False),
        (0.25, 8.0 / 5.0, False),
    ]
    out_all = {"rational_e1": rat_check, "verified_cases": []}
    for (q, g, cvx) in cases:
        res, C_raw = run_and_adversarially_verify(q, g, cvx, dev, R=4.5, K=12, B=20, seed=77)
        out_all["verified_cases"].append(res)
        print(f"=== ({q:.2f},{g:.4f},{'CVX' if cvx else 'NCV'}) [{time.time()-t0:.1f}s] ===", flush=True)
        print(f"  ratio={res['ratio_rescaled']:.7f} vs base(q_true={res['q_true_glob']:.6f})={res['base_at_qtrue']:.7f} "
              f"-> STRICT GAIN = {res['strict_gain_above_base_qtrue']:+.7f}!", flush=True)
        print(f"  L_true={res['L_true']:.7f} lmin={res['lmin_rescaled']:+.4f} q_in_raw={res['q_min_in_raw']:.6f} "
              f"min_x2_pl={res['min_x2_pl_raw']:+.4f} min_f={res['min_f']:.2e}", flush=True)
        print(f"  x0={res['x0']} g0={res['g0_rescaled']} x1={res['x1_rescaled']}", flush=True)
        for line in res["traj"]:
            print(f"    {line}", flush=True)

    os.makedirs("results", exist_ok=True)
    with open("results/c1_r1_b_verified_013.json", "w") as fp:
        json.dump(out_all, fp, indent=2)


if __name__ == "__main__":
    main()

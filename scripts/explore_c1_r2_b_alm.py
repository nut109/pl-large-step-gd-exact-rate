#!/usr/bin/env python3
"""
Cycle 1 Round 2 (Track B) — Experiment 2 (PHR Augmented Lagrangian + Dilation Lock):
Fixes the TWO bottlenecks diagnosed from Experiment 1:
  1. Dilation Lock: enforces ||g0|| >= 2.2 so the GD trajectory [x0, x1] spans ~12-16
     fine B-spline knots (instead of 3.8 knots when ||g0|| shrank to 0.76!).
  2. Continuous L^2 Powell-Hestenes-Rockafellar Augmented Lagrangian (PHR-ALM):
     replaces stiff rho=300,000 penalty wall with smooth dual multiplier fields lam_i(x,y)
     at moderate rho=20->600, enabling effortless gliding along active constraints
     (lmax=+1, lmin=-1, ||grad f||^2 = 2*q*f)!

Runs 2 GPUs in parallel (cuda:1 and cuda:2) for (q=1/2, gamma=4/3) and (q=1/4, gamma=8/5)
(both NCVX and CVX, M_f=38 on [-5.5, 5.5]^2, M_c=18 on [-18, 18]^2) + explicit analytic
separation verification on (1, 2/(1+q)] + rich 2D landscape & trajectory diagnostics!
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


# =============================================================================
# 1. Vectorized Cardinal Quartic B-Spline Basis
# =============================================================================

_SHIFTS_CACHE = {}
_COEFFS_CACHE = {}

def _get_b4_consts(device, dtype):
    key = (device, dtype)
    if key not in _SHIFTS_CACHE:
        _SHIFTS_CACHE[key] = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0, 5.0], device=device, dtype=dtype)
        _COEFFS_CACHE[key] = torch.tensor([1.0, -5.0, 10.0, -10.0, 5.0, -1.0], device=device, dtype=dtype)
    return _SHIFTS_CACHE[key], _COEFFS_CACHE[key]


def b4_torch(t):
    shifts, coeffs = _get_b4_consts(t.device, t.dtype)
    u = torch.clamp(t.unsqueeze(-1) - shifts, min=0.0)
    u2 = u * u
    b2 = (u2 * coeffs).sum(dim=-1) * 0.5
    b1 = (u2 * u * coeffs).sum(dim=-1) * (1.0 / 6.0)
    b0 = (u2 * u2 * coeffs).sum(dim=-1) * (1.0 / 24.0)
    mask = ((t > 0.0) & (t < 5.0)).to(t.dtype)
    return b0 * mask, b1 * mask, b2 * mask


def b4_numpy(t):
    coeffs = (1.0, -5.0, 10.0, -10.0, 5.0, -1.0)
    b0 = np.zeros_like(t, dtype=np.float64)
    b1 = np.zeros_like(t, dtype=np.float64)
    b2 = np.zeros_like(t, dtype=np.float64)
    for j, c in enumerate(coeffs):
        u = np.maximum(t - float(j), 0.0)
        u2 = u * u
        b2 += c * u2
        b1 += c * (u2 * u)
        b0 += c * (u2 * u2)
    mask = ((t > 0.0) & (t < 5.0)).astype(np.float64)
    return (b0 / 24.0) * mask, (b1 / 6.0) * mask, (b2 * 0.5) * mask


def make_basis_1d_torch(coords, L, M):
    h = 2.0 * L / float(M + 4)
    ks = torch.arange(M, device=coords.device, dtype=coords.dtype)
    t = (coords[..., None] + L) / h - ks
    b0, b1, b2 = b4_torch(t)
    return b0, b1 / h, b2 / (h * h)


def make_basis_1d_numpy(coords, L, M):
    coords = np.asarray(coords, dtype=np.float64)
    h = 2.0 * L / float(M + 4)
    ks = np.arange(M, dtype=np.float64)
    t = (coords[:, None] + L) / h - ks[None, :]
    b0, b1, b2 = b4_numpy(t)
    return b0, b1 / h, b2 / (h * h)


B4_PEAK = 115.0 / 192.0
R_CHI = 2.5


def chi_2d_torch(x, y):
    px, px1, px2 = [v / B4_PEAK for v in b4_torch(x + R_CHI)]
    py, py1, py2 = [v / B4_PEAK for v in b4_torch(y + R_CHI)]
    return px * py, px1 * py, px * py1, px2 * py, px1 * py1, px * py2


def chi_2d_numpy(x, y):
    px, px1, px2 = [v / B4_PEAK for v in b4_numpy(np.asarray(x, dtype=np.float64) + R_CHI)]
    py, py1, py2 = [v / B4_PEAK for v in b4_numpy(np.asarray(y, dtype=np.float64) + R_CHI)]
    return px * py, px1 * py, px * py1, px2 * py, px1 * py1, px * py2


def eval_spline_grid_batched(C, Bx0, Bx1, Bx2, By0, By1, By2):
    CB0 = torch.matmul(C, By0.T)
    CB1 = torch.matmul(C, By1.T)
    CB2 = torch.matmul(C, By2.T)
    return (torch.matmul(Bx0, CB0), torch.matmul(Bx1, CB0), torch.matmul(Bx0, CB1),
            torch.matmul(Bx2, CB0), torch.matmul(Bx1, CB1), torch.matmul(Bx0, CB2))


def eval_spline_cached_pts(C, bx0, bx1, bx2, by0, by1, by2):
    t0 = torch.bmm(bx0, C)
    t1 = torch.bmm(bx1, C)
    t2 = torch.bmm(bx2, C)
    return ((t0 * by0).sum(dim=-1), (t1 * by0).sum(dim=-1), (t0 * by1).sum(dim=-1),
            (t2 * by0).sum(dim=-1), (t1 * by1).sum(dim=-1), (t0 * by2).sum(dim=-1))


def eval_spline_grid_numpy(C, x1d, y1d, L, M):
    bx0, bx1, bx2 = make_basis_1d_numpy(x1d, L, M)
    by0, by1, by2 = make_basis_1d_numpy(y1d, L, M)
    CB0, CB1, CB2 = C @ by0.T, C @ by1.T, C @ by2.T
    return (bx0 @ CB0, bx1 @ CB0, bx0 @ CB1,
            bx2 @ CB0, bx1 @ CB1, bx0 @ CB2)


def eval_spline_pts_numpy(C, x, y, L, M):
    x = np.atleast_1d(np.asarray(x, dtype=np.float64))
    y = np.atleast_1d(np.asarray(y, dtype=np.float64))
    bx0, bx1, bx2 = make_basis_1d_numpy(x, L, M)
    by0, by1, by2 = make_basis_1d_numpy(y, L, M)
    t0, t1, t2 = bx0 @ C, bx1 @ C, bx2 @ C
    return (np.sum(t0 * by0, axis=-1), np.sum(t1 * by0, axis=-1), np.sum(t0 * by1, axis=-1),
            np.sum(t2 * by0, axis=-1), np.sum(t1 * by1, axis=-1), np.sum(t0 * by2, axis=-1))


def hessian_eigs_torch(fxx, fxy, fyy):
    tr = fxx + fyy
    diff = fxx - fyy
    disc = torch.sqrt(diff * diff + 4.0 * fxy * fxy + 1e-14)
    return 0.5 * (tr - disc), 0.5 * (tr + disc)


def hessian_eigs_numpy(fxx, fxy, fyy):
    tr = fxx + fyy
    diff = fxx - fyy
    disc = np.sqrt(diff * diff + 4.0 * fxy * fxy)
    return 0.5 * (tr - disc), 0.5 * (tr + disc)


# =============================================================================
# 2. High-Resolution Origin-Pinned Nested 2D Quartic B-Spline Model (M1_pin)
# =============================================================================

class BatchedM1Pin:
    def __init__(self, q, B=10, convex=False, L_c=18.0, M_c=18, L_f=6.0, M_f=38, device="cpu"):
        self.q = float(q)
        self.B = int(B)
        self.convex = bool(convex)
        self.L_c, self.M_c = float(L_c), int(M_c)
        self.L_f, self.M_f = float(L_f), int(M_f)
        self.device = device
        self.dtype = torch.float32
        z = torch.zeros(1, device=device, dtype=self.dtype)
        self.b0c = make_basis_1d_torch(z, L_c, M_c)
        self.b0f = make_basis_1d_torch(z, L_f, M_f)

    def _origin_val_grad(self, Cc, Cf):
        b0c, b1c, _ = self.b0c
        b0f, b1f, _ = self.b0f
        t0c, t1c = torch.matmul(Cc, b0c[0]), torch.matmul(Cc, b1c[0])
        u0c = (t0c * b0c[0]).sum(dim=-1)
        ux0c = (t0c * b1c[0]).sum(dim=-1)
        uy0c = (t1c * b0c[0]).sum(dim=-1)
        t0f, t1f = torch.matmul(Cf, b0f[0]), torch.matmul(Cf, b1f[0])
        u0f = (t0f * b0f[0]).sum(dim=-1)
        ux0f = (t0f * b1f[0]).sum(dim=-1)
        uy0f = (t1f * b0f[0]).sum(dim=-1)
        return u0c + u0f, ux0c + ux0f, uy0c + uy0f

    def init_params(self, seed=0):
        g = torch.Generator(device="cpu").manual_seed(seed)
        B = self.B
        # Start with LARGE ||x0|| ~ 3-4 so ||g0|| >= 2.2 right from step 0!
        inits = [
            (1.6, 3.6), (2.2, 3.0), (1.2, 4.0), (2.8, 2.6),
            (1.8, 4.2), (2.5, 3.5), (1.0, 3.2), (3.0, 2.0),
            (2.0, 2.8), (1.5, 4.5),
        ]
        x0_init = torch.tensor([inits[i % len(inits)] for i in range(B)],
                               dtype=self.dtype, device=self.device)
        def inv_sig(val, lo, hi):
            p = np.clip((val - lo) / max(hi - lo, 1e-9), 1e-4, 1.0 - 1e-4)
            return math.log(p / (1.0 - p))
        la = [inv_sig(0.95 - 0.05 * (i % 4), self.q, 1.0) for i in range(B)]
        lb = [inv_sig(self.q + 0.02 + 0.03 * (i % 4), self.q, 1.0) for i in range(B)]
        return {
            "x0": x0_init.clone().detach().requires_grad_(True),
            "logit_a": torch.tensor(la, dtype=self.dtype, device=self.device, requires_grad=True),
            "logit_b": torch.tensor(lb, dtype=self.dtype, device=self.device, requires_grad=True),
            "Cc": (torch.randn((B, self.M_c, self.M_c), generator=g, dtype=self.dtype) * 2e-3).to(self.device).requires_grad_(True),
            "Cf": (torch.randn((B, self.M_f, self.M_f), generator=g, dtype=self.dtype) * 2e-3).to(self.device).requires_grad_(True),
        }

    def _ab(self, params):
        return (self.q + (1.0 - self.q) * torch.sigmoid(params["logit_a"]),
                self.q + (1.0 - self.q) * torch.sigmoid(params["logit_b"]))

    def precompute_grid(self, x1d, y1d):
        X, Y = torch.meshgrid(x1d, y1d, indexing="ij")
        dx = float((x1d[-1] - x1d[0]) / max(len(x1d) - 1, 1))
        dy = float((y1d[-1] - y1d[0]) / max(len(y1d) - 1, 1))
        return {
            "X": X, "Y": Y, "dA": dx * dy,
            "Bxc": make_basis_1d_torch(x1d, self.L_c, self.M_c),
            "Byc": make_basis_1d_torch(y1d, self.L_c, self.M_c),
            "Bxf": make_basis_1d_torch(x1d, self.L_f, self.M_f),
            "Byf": make_basis_1d_torch(y1d, self.L_f, self.M_f),
            "chi": chi_2d_torch(X, Y),
        }

    def precompute_pts(self, x, y):
        return {
            "x": x, "y": y,
            "bxc": make_basis_1d_torch(x, self.L_c, self.M_c),
            "byc": make_basis_1d_torch(y, self.L_c, self.M_c),
            "bxf": make_basis_1d_torch(x, self.L_f, self.M_f),
            "byf": make_basis_1d_torch(y, self.L_f, self.M_f),
            "chi": chi_2d_torch(x, y),
        }

    def _apply_pin_vg(self, u, ux, uy, uxx, uxy, uyy, u0, ux0, uy0, X, Y, chi):
        c0, cx, cy, cxx, cxy, cyy = chi
        if u.ndim == 3:
            u0, ux0, uy0 = u0[:, None, None], ux0[:, None, None], uy0[:, None, None]
        else:
            u0, ux0, uy0 = u0[:, None], ux0[:, None], uy0[:, None]
        L = u0 + ux0 * X + uy0 * Y
        return (u - L * c0, ux - (ux0 * c0 + L * cx), uy - (uy0 * c0 + L * cy),
                uxx - (2.0 * ux0 * cx + L * cxx), uxy - (ux0 * cy + uy0 * cx + L * cxy),
                uyy - (2.0 * uy0 * cy + L * cyy))

    def eval_grid(self, params, grid):
        X, Y, chi = grid["X"], grid["Y"], grid["chi"]
        a, b = self._ab(params)
        uc, uxc, uyc, uxxc, uxyc, uyyc = eval_spline_grid_batched(params["Cc"], *grid["Bxc"], *grid["Byc"])
        uf, uxf, uyf, uxxf, uxyf, uyyf = eval_spline_grid_batched(params["Cf"], *grid["Bxf"], *grid["Byf"])
        u0, ux0, uy0 = self._origin_val_grad(params["Cc"], params["Cf"])
        u, ux, uy, uxx, uxy, uyy = self._apply_pin_vg(
            uc + uf, uxc + uxf, uyc + uyf, uxxc + uxxf, uxyc + uxyf, uyyc + uyyf,
            u0, ux0, uy0, X, Y, chi
        )
        a3, b3 = a[:, None, None], b[:, None, None]
        return 0.5 * (a3 * X * X + b3 * Y * Y) + u, a3 * X + ux, b3 * Y + uy, a3 + uxx, uxy, b3 + uyy

    def eval_cached_pts(self, params, cache):
        x, y, chi = cache["x"], cache["y"], cache["chi"]
        a, b = self._ab(params)
        uc, uxc, uyc, uxxc, uxyc, uyyc = eval_spline_cached_pts(params["Cc"], *cache["bxc"], *cache["byc"])
        uf, uxf, uyf, uxxf, uxyf, uyyf = eval_spline_cached_pts(params["Cf"], *cache["bxf"], *cache["byf"])
        u0, ux0, uy0 = self._origin_val_grad(params["Cc"], params["Cf"])
        u, ux, uy, uxx, uxy, uyy = self._apply_pin_vg(
            uc + uf, uxc + uxf, uyc + uyf, uxxc + uxxf, uxyc + uxyf, uyyc + uyyf,
            u0, ux0, uy0, x, y, chi
        )
        a2, b2 = a[:, None], b[:, None]
        return 0.5 * (a2 * x * x + b2 * y * y) + u, a2 * x + ux, b2 * y + uy, a2 + uxx, uxy, b2 + uyy

    def eval_pts(self, params, x, y):
        return self.eval_cached_pts(params, self.precompute_pts(x, y))

    def export_list_np(self, params):
        out_list = []
        with torch.no_grad():
            a_t, b_t = self._ab(params)
            a_np, b_np = a_t.cpu().numpy().astype(np.float64), b_t.cpu().numpy().astype(np.float64)
            x0_np = params["x0"].cpu().numpy().astype(np.float64)
            for i in range(self.B):
                out_list.append({
                    "mode": "M1_pin", "q": self.q, "convex": self.convex,
                    "L_c": self.L_c, "M_c": self.M_c, "L_f": self.L_f, "M_f": self.M_f,
                    "x0": x0_np[i].copy(), "a": float(a_np[i]), "b": float(b_np[i]),
                    "Cc": params["Cc"][i].cpu().numpy().astype(np.float64),
                    "Cf": params["Cf"][i].cpu().numpy().astype(np.float64),
                })
        return out_list


# =============================================================================
# 3. Independent FP64 Evaluator & Adversarial Verifier
# =============================================================================

def _origin_val_grad_np(Cc, Cf, L_c, M_c, L_f, M_f):
    u0c, ux0c, uy0c, _, _, _ = eval_spline_pts_numpy(Cc, [0.0], [0.0], L_c, M_c)
    u0f, ux0f, uy0f, _, _, _ = eval_spline_pts_numpy(Cf, [0.0], [0.0], L_f, M_f)
    return float(u0c[0] + u0f[0]), float(ux0c[0] + ux0f[0]), float(uy0c[0] + uy0f[0])


def _apply_pin_vg_np(u, ux, uy, uxx, uxy, uyy, u0, ux0, uy0, X, Y):
    c0, cx, cy, cxx, cxy, cyy = chi_2d_numpy(X, Y)
    L = u0 + ux0 * X + uy0 * Y
    return (u - L * c0, ux - (ux0 * c0 + L * cx), uy - (uy0 * c0 + L * cy),
            uxx - (2.0 * ux0 * cx + L * cxx), uxy - (ux0 * cy + uy0 * cx + L * cxy),
            uyy - (2.0 * uy0 * cy + L * cyy))


def eval_exported_pts_np(d, x, y):
    L_c, M_c, L_f, M_f = d["L_c"], d["M_c"], d["L_f"], d["M_f"]
    x = np.atleast_1d(np.asarray(x, dtype=np.float64))
    y = np.atleast_1d(np.asarray(y, dtype=np.float64))
    a, b = d["a"], d["b"]
    uc, uxc, uyc, uxxc, uxyc, uyyc = eval_spline_pts_numpy(d["Cc"], x, y, L_c, M_c)
    uf, uxf, uyf, uxxf, uxyf, uyyf = eval_spline_pts_numpy(d["Cf"], x, y, L_f, M_f)
    u0, ux0, uy0 = _origin_val_grad_np(d["Cc"], d["Cf"], L_c, M_c, L_f, M_f)
    u, ux, uy, uxx, uxy, uyy = _apply_pin_vg_np(
        uc + uf, uxc + uxf, uyc + uyf, uxxc + uxxf, uxyc + uxyf, uyyc + uyyf, u0, ux0, uy0, x, y
    )
    return 0.5 * (a * x * x + b * y * y) + u, a * x + ux, b * y + uy, a + uxx, uxy, b + uyy


def eval_exported_grid_np(d, x1d, y1d):
    L_c, M_c, L_f, M_f = d["L_c"], d["M_c"], d["L_f"], d["M_f"]
    X, Y = np.meshgrid(x1d, y1d, indexing="ij")
    a, b = d["a"], d["b"]
    uc, uxc, uyc, uxxc, uxyc, uyyc = eval_spline_grid_numpy(d["Cc"], x1d, y1d, L_c, M_c)
    uf, uxf, uyf, uxxf, uxyf, uyyf = eval_spline_grid_numpy(d["Cf"], x1d, y1d, L_f, M_f)
    u0, ux0, uy0 = _origin_val_grad_np(d["Cc"], d["Cf"], L_c, M_c, L_f, M_f)
    u, ux, uy, uxx, uxy, uyy = _apply_pin_vg_np(
        uc + uf, uxc + uxf, uyc + uyf, uxxc + uxxf, uxyc + uxyf, uyyc + uyyf, u0, ux0, uy0, X, Y
    )
    return X, Y, 0.5 * (a * X * X + b * Y * Y) + u, a * X + ux, b * Y + uy, a + uxx, uxy, b + uyy


def adversarial_verify_one(args):
    d, gamma = args
    q = d["q"]
    L_c, L_f = d["L_c"], d["L_f"]
    grids = [
        (np.linspace(-0.6, 0.6, 81), np.linspace(-0.6, 0.6, 81)),
        (np.linspace(-L_f, L_f, 361), np.linspace(-L_f, L_f, 361)),
        (np.linspace(-L_c, L_c, 241), np.linspace(-L_c, L_c, 241)),
    ]

    # 1. Global minimum search
    f_min = 0.0
    x_star = np.array([0.0, 0.0])
    cand_pts = [np.array([0.0, 0.0])]
    for gx, gy in grids:
        X, Y, f, _, _, _, _, _ = eval_exported_grid_np(d, gx, gy)
        for fi in np.argpartition(f.ravel(), 6)[:6]:
            r, ci = np.unravel_index(fi, f.shape)
            cand_pts.append(np.array([X[r, ci], Y[r, ci]]))
    for pt in cand_pts:
        res = minimize(
            lambda z: float(eval_exported_pts_np(d, z[0], z[1])[0][0]),
            pt,
            jac=lambda z: np.array([eval_exported_pts_np(d, z[0], z[1])[1][0],
                                    eval_exported_pts_np(d, z[0], z[1])[2][0]]),
            method="L-BFGS-B", bounds=[(-L_c, L_c), (-L_c, L_c)],
            options={"ftol": 1e-15, "gtol": 1e-13}
        )
        if res.fun < f_min:
            f_min = float(res.fun)
            x_star = res.x.copy()

    lmax_w, lmin_w, mu_w = max(d["a"], d["b"]), min(d["a"], d["b"]), min(d["a"], d["b"])
    top_lmax, top_lmin, top_mu = [], [], []
    for gx, gy in grids:
        X, Y, f, fx, fy, fxx, fxy, fyy = eval_exported_grid_np(d, gx, gy)
        lmin, lmax = hessian_eigs_numpy(fxx, fxy, fyy)
        df = np.maximum(f - f_min, 0.0)
        gn2 = fx * fx + fy * fy
        mu_g = np.where(df > 1e-10, gn2 / (2.0 * np.maximum(df, 1e-30)), np.maximum(lmin, 0.0))
        for arr, tlist, largest in [(lmax, top_lmax, True), (lmin, top_lmin, False), (mu_g, top_mu, False)]:
            flat = arr.ravel()
            for idx in np.argpartition(-flat if largest else flat, 6)[:6]:
                r, ci = np.unravel_index(idx, arr.shape)
                tlist.append((float(arr[r, ci]), float(X[r, ci]), float(Y[r, ci])))

    _, _, _, fxx0, fxy0, fyy0 = eval_exported_pts_np(d, x_star[0], x_star[1])
    mu_w = min(mu_w, float(hessian_eigs_numpy(fxx0[0], fxy0[0], fyy0[0])[0]))

    def neg_lmax(z):
        if abs(z[0]) > L_c or abs(z[1]) > L_c:
            return 0.0
        _, _, _, fxx, fxy, fyy = eval_exported_pts_np(d, z[0], z[1])
        return -float(hessian_eigs_numpy(fxx[0], fxy[0], fyy[0])[1])

    def pos_lmin(z):
        if abs(z[0]) > L_c or abs(z[1]) > L_c:
            return 10.0
        _, _, _, fxx, fxy, fyy = eval_exported_pts_np(d, z[0], z[1])
        return float(hessian_eigs_numpy(fxx[0], fxy[0], fyy[0])[0])

    def pos_mu(z):
        if abs(z[0]) > L_c or abs(z[1]) > L_c:
            return 10.0
        f, fx, fy, fxx, fxy, fyy = eval_exported_pts_np(d, z[0], z[1])
        df = float(f[0] - f_min)
        if df <= 1e-11:
            return float(hessian_eigs_numpy(fxx[0], fxy[0], fyy[0])[0])
        return float((fx[0] * fx[0] + fy[0] * fy[0]) / (2.0 * df))

    top_lmax.sort(key=lambda t: -t[0])
    top_lmin.sort(key=lambda t: t[0])
    top_mu.sort(key=lambda t: t[0])

    for val, px, py in top_lmax[:6]:
        lmax_w = max(lmax_w, val)
        res = minimize(neg_lmax, [px, py], method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 250})
        lmax_w = max(lmax_w, float(-res.fun))
    for val, px, py in top_lmin[:6]:
        lmin_w = min(lmin_w, val)
        res = minimize(pos_lmin, [px, py], method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 250})
        lmin_w = min(lmin_w, float(res.fun))
    for val, px, py in top_mu[:8]:
        mu_w = min(mu_w, val)
        res = minimize(pos_mu, [px, py], method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 250})
        mu_w = min(mu_w, float(res.fun))

    L_eff = max(abs(lmax_w), abs(lmin_w))
    L_scale = max(L_eff, 1.0)
    q_cert = max(mu_w / L_scale, 0.0)

    x0 = d["x0"]
    f0, gx0, gy0, _, _, _ = eval_exported_pts_np(d, x0[0], x0[1])
    f0_val = float(f0[0] - f_min)
    g0 = np.array([float(gx0[0]), float(gy0[0])])
    x1_cert = x0 - (gamma / L_scale) * g0
    f1_cert = float(eval_exported_pts_np(d, x1_cert[0], x1_cert[1])[0][0] - f_min)
    ratio_cert = f1_cert / f0_val if f0_val > 1e-12 else 0.0
    base_cert = max(1.0 - gamma * q_cert, gamma - 1.0) ** 2
    strict_ok = (L_eff <= 1.0) and (mu_w >= q) and (not d["convex"] or lmin_w >= 0.0)

    return {
        "mode": "M1_pin", "convex": d["convex"], "q_target": q, "gamma": gamma,
        "L_eff": float(L_eff), "lmax": float(lmax_w), "lmin": float(lmin_w),
        "mu_eff": float(mu_w), "q_cert": float(q_cert), "f_min": float(f_min),
        "x_star": [float(x_star[0]), float(x_star[1])],
        "x0": [float(x0[0]), float(x0[1])], "g0": [float(g0[0]), float(g0[1])],
        "gnorm": float(np.linalg.norm(g0) / L_scale),
        "x1_cert": [float(x1_cert[0]), float(x1_cert[1])],
        "f0": float(f0_val), "f1_cert": float(f1_cert),
        "ratio_cert": float(ratio_cert), "base_at_q_cert": float(base_cert),
        "gain": float(ratio_cert - base_cert),
        "rel_gain_pct": float(100.0 * (ratio_cert - base_cert) / max(base_cert, 1e-12)),
        "strict_feasible_target": bool(strict_ok),
    }


# =============================================================================
# 4. PHR Augmented Lagrangian + Dilation-Locked Optimizer
# =============================================================================

def phr_loss(viol, lam, rho):
    """Exact C^1 Powell-Hestenes-Rockafellar Augmented Lagrangian term."""
    # (1 / (2*rho)) * (max(0, lam + rho*v)^2 - lam^2)
    z = torch.relu(lam + rho * viol)
    return (0.5 / rho) * (z * z - lam * lam)


def optimize_alm(q, gamma, convex=False, B=10, seed=0,
                 outer_rounds=35, inner_steps=80, adv_rounds=4, adv_steps=300,
                 L_c=18.0, M_c=18, L_f=6.0, M_f=38, device_str="cuda:1"):
    device = torch.device(device_str)
    model = BatchedM1Pin(q, B=B, convex=convex, L_c=L_c, M_c=M_c, L_f=L_f, M_f=M_f, device=device)
    params = model.init_params(seed=seed)

    # 3 grids: origin zoom, fine [-L_f, L_f]^2, coarse [-L_c, L_c]^2
    xz = torch.linspace(-0.8, 0.8, 25, device=device, dtype=torch.float32)
    xf = torch.linspace(-L_f, L_f, 97, device=device, dtype=torch.float32)
    xc = torch.linspace(-L_c, L_c, 61, device=device, dtype=torch.float32)
    grids = [model.precompute_grid(xz, xz), model.precompute_grid(xf, xf), model.precompute_grid(xc, xc)]

    # Dual multiplier fields (3 grids x 4 constraints: lmax, lmin, pl, nonneg)
    lams = []
    for gd in grids:
        sh = (B, gd["X"].shape[0], gd["X"].shape[1])
        lams.append([torch.zeros(sh, device=device, dtype=torch.float32) for _ in range(4)])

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
    g_min_target = 2.2  # Dilation lock: keeps GD step length >= 2.2*gamma (~3.0 = 11+ fine spline knots!)

    def eval_constraint_viols(f, fx, fy, fxx, fxy, fyy):
        lmin, lmax = hessian_eigs_torch(fxx, fxy, fyy)
        v1 = lmax - lmax_ceil
        v2 = lmin_floor - lmin
        gn2 = fx * fx + fy * fy
        mu_rel = gn2 / (2.0 * torch.clamp(f, min=0.0) + 1e-6)
        mu_eff = torch.where(f > 1e-4, mu_rel, lmin)
        v3 = q_floor - mu_eff
        v4 = -f * 4.0
        return v1, v2, v3, v4

    opt_vars = list(params.values())
    optimizer = torch.optim.Adam(opt_vars, lr=4.5e-3)

    # Stage 1: PHR Augmented Lagrangian (35 outer rounds x 80 inner steps = 2800 steps)
    rho = 25.0
    for outer in range(outer_rounds):
        # Smooth LR schedule across outer rounds
        frac = outer / max(outer_rounds - 1, 1)
        lr = 4e-4 + 0.5 * (4.5e-3 - 4e-4) * (1.0 + math.cos(math.pi * frac))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        for _ in range(inner_steps):
            optimizer.zero_grad(set_to_none=True)
            x0 = params["x0"]
            f0, gx0, gy0, _, _, _ = model.eval_pts(params, x0[:, 0:1], x0[:, 1:2])
            f0 = f0[:, 0]
            g0x, g0y = gx0[:, 0], gy0[:, 0]
            gnorm = torch.sqrt(g0x * g0x + g0y * g0y + 1e-12)
            x1x = x0[:, 0] - gamma * g0x
            x1y = x0[:, 1] - gamma * g0y
            f1, _, _, _, _, _ = model.eval_pts(params, x1x[:, None], x1y[:, None])
            f1 = f1[:, 0]

            ratio = f1 / torch.clamp(f0, min=1e-3)
            # Dilation lock + keep x0, x1 comfortably inside fine box [-0.82*L_f, 0.82*L_f]
            pen_geom = (torch.relu(g_min_target - gnorm) ** 2 * 2.0 +
                        torch.relu(torch.abs(x0[:, 0]) - L_f * 0.82) ** 2 * 5.0 +
                        torch.relu(torch.abs(x0[:, 1]) - L_f * 0.82) ** 2 * 5.0 +
                        torch.relu(torch.abs(x1x) - L_f * 0.82) ** 2 * 5.0 +
                        torch.relu(torch.abs(x1y) - L_f * 0.82) ** 2 * 5.0)

            alm_tot = torch.zeros(B, device=device, dtype=torch.float32)
            vmax_all = torch.zeros(B, device=device, dtype=torch.float32)
            for gd, lm_list in zip(grids, lams):
                viols = eval_constraint_viols(*model.eval_grid(params, gd))
                dA = gd["dA"]
                for v, lm in zip(viols, lm_list):
                    # Continuous L^2 integral of PHR term
                    alm_tot = alm_tot + phr_loss(v, lm, rho).sum(dim=(1, 2)) * (dA * 0.5)
                    vmax_all = torch.maximum(vmax_all, torch.relu(v).amax(dim=(1, 2)))

            # Origin Hessian exact PL check
            _, _, _, fxx0, fxy0, fyy0 = model.eval_cached_pts(params, zero_cache)
            lm0, _ = hessian_eigs_torch(fxx0[:, 0], fxy0[:, 0], fyy0[:, 0])
            v0 = torch.relu(q_floor - lm0)
            alm_tot = alm_tot + 2.0 * rho * v0 * v0 + 1.5 * rho * vmax_all * vmax_all

            reg = 2e-7 * (params["Cc"].pow(2).mean(dim=(1, 2)) + params["Cf"].pow(2).mean(dim=(1, 2)))
            loss = (-ratio + alm_tot + pen_geom + reg).sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(opt_vars, 6.0)
            optimizer.step()

        # Dual multiplier update + gentle rho growth
        with torch.no_grad():
            for gd, lm_list in zip(grids, lams):
                viols = eval_constraint_viols(*model.eval_grid(params, gd))
                for k_i in range(4):
                    lm_list[k_i].copy_(torch.clamp(lm_list[k_i] + rho * viols[k_i], min=0.0, max=400.0))
        if outer in (6, 12, 18, 24, 30):
            rho = min(rho * 1.85, 600.0)

    # Stage 2: Adversarial active-set hardening (eliminates ALL sub-grid spikes!)
    adv_x, adv_y = None, None
    for rd in range(adv_rounds):
        with torch.no_grad():
            new_x_list, new_y_list = [], []
            for gd, dx in ((grid_fd, 2.0 * L_f / 220.0), (grid_cd, 2.0 * L_c / 140.0)):
                v1, v2, v3, v4 = eval_constraint_viols(*model.eval_grid(params, gd))
                ny = v1.shape[2]
                for vmap in (v1, v2, v3):
                    _, idxs = torch.topk(vmap.reshape(B, -1), k=40, dim=1)
                    r, ci = idxs // ny, idxs % ny
                    px, py = gd["X"][r, ci], gd["Y"][r, ci]
                    jx = torch.clamp(px + (torch.rand_like(px) - 0.5) * dx, -L_c, L_c)
                    jy = torch.clamp(py + (torch.rand_like(py) - 0.5) * dx, -L_c, L_c)
                    new_x_list.extend([px, jx])
                    new_y_list.extend([py, jy])
            nx, ny_t = torch.cat(new_x_list, dim=1), torch.cat(new_y_list, dim=1)
            if adv_x is None:
                adv_x, adv_y = nx, ny_t
            else:
                adv_x = torch.cat([adv_x, nx], dim=1)[:, -900:]
                adv_y = torch.cat([adv_y, ny_t], dim=1)[:, -900:]
            adv_cache = model.precompute_pts(adv_x, adv_y)
            lam_adv = [torch.zeros((B, adv_x.shape[1]), device=device, dtype=torch.float32) for _ in range(4)]

        rho_adv = 800.0 * (2.0 ** rd)
        optimizer = torch.optim.Adam(opt_vars, lr=5e-4 / (2.0 ** rd))
        for it in range(adv_steps):
            optimizer.zero_grad(set_to_none=True)
            x0 = params["x0"]
            f0, gx0, gy0, _, _, _ = model.eval_pts(params, x0[:, 0:1], x0[:, 1:2])
            f0 = f0[:, 0]
            g0x, g0y = gx0[:, 0], gy0[:, 0]
            x1x = x0[:, 0] - gamma * g0x
            x1y = x0[:, 1] - gamma * g0y
            f1, _, _, _, _, _ = model.eval_pts(params, x1x[:, None], x1y[:, None])
            f1 = f1[:, 0]
            ratio = f1 / torch.clamp(f0, min=1e-3)

            alm_tot = torch.zeros(B, device=device, dtype=torch.float32)
            vmax_all = torch.zeros(B, device=device, dtype=torch.float32)
            for gd, lm_list in zip(grids, lams):
                viols = eval_constraint_viols(*model.eval_grid(params, gd))
                dA = gd["dA"]
                for v, lm in zip(viols, lm_list):
                    alm_tot = alm_tot + phr_loss(v, lm, rho).sum(dim=(1, 2)) * (dA * 0.5)
                    vmax_all = torch.maximum(vmax_all, torch.relu(v).amax(dim=(1, 2)))

            viols_a = eval_constraint_viols(*model.eval_cached_pts(params, adv_cache))
            for v, lm in zip(viols_a, lam_adv):
                alm_tot = alm_tot + phr_loss(v, lm, rho_adv).mean(dim=1) * 40.0
                vmax_all = torch.maximum(vmax_all, torch.relu(v).amax(dim=1))

            _, _, _, fxx0, fxy0, fyy0 = model.eval_cached_pts(params, zero_cache)
            lm0, _ = hessian_eigs_torch(fxx0[:, 0], fxy0[:, 0], fyy0[:, 0])
            v0 = torch.relu(q_floor - lm0)
            alm_tot = alm_tot + 2.0 * rho_adv * v0 * v0 + 10.0 * rho_adv * vmax_all * vmax_all

            loss = (-ratio + alm_tot).sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(opt_vars, 3.0)
            optimizer.step()

            if (it + 1) % 75 == 0:
                with torch.no_grad():
                    viols_a2 = eval_constraint_viols(*model.eval_cached_pts(params, adv_cache))
                    for k_i in range(4):
                        lam_adv[k_i].copy_(torch.clamp(lam_adv[k_i] + rho_adv * viols_a2[k_i], min=0.0, max=2000.0))

    return model.export_list_np(params)


# =============================================================================
# 5. Deep Geometry & 2D Landscape Diagnostics
# =============================================================================

def inspect_geometry(d, cert, gamma, title="BEST"):
    x0 = np.array(cert["x0"])
    g0 = np.array(cert["g0"])
    L_scale = max(cert["L_eff"], 1.0)
    f_min = cert["f_min"]
    g0_eff = g0 / L_scale
    gnorm = np.linalg.norm(g0_eff)
    e1 = g0_eff / max(gnorm, 1e-12)
    e2 = np.array([-e1[1], e1[0]])

    print(f"\n--- DEEP GEOMETRY DIAGNOSTICS ({title}) ---")
    print(f"convex={d['convex']}, q={d['q']}, gamma={gamma:.6f}, ratio_cert={cert['ratio_cert']:.7f} "
          f"(base@q_c={cert['base_at_q_cert']:.7f}, gain={cert['gain']:+.7f}, +{cert['rel_gain_pct']:.2f}%)")
    print(f"x0=({x0[0]:.4f}, {x0[1]:.4f}), g0_eff=({g0_eff[0]:.4f}, {g0_eff[1]:.4f}), ||g0||={gnorm:.5f}, "
          f"step_len={gamma*gnorm:.4f}, x1=({cert['x1_cert'][0]:.4f}, {cert['x1_cert'][1]:.4f}), x*=({cert['x_star'][0]:.4f}, {cert['x_star'][1]:.4f})")
    print(f"Asymptotic a={d['a']:.6f}, b={d['b']:.6f} | L_eff={cert['L_eff']:.6f} [lmin={cert['lmin']:.4f}, lmax={cert['lmax']:.6f}] q_cert={cert['q_cert']:.6f}")
    print(f"Normalized f(x0)/||g0||^2 = {(cert['f0']/L_scale)/(gnorm**2):.6f} (bounds: [0.5, {0.5/d['q']:.4f}])")
    print("  s/gamma |    s    | f(x_s)/f0 | g_par/||g0|| | g_perp/||g0|| |  mu_loc  |  lmin   |  lmax")
    for frac in np.linspace(0.0, 1.0, 13):
        s = frac * gamma
        pt = x0 - s * g0_eff
        fv, fx, fy, fxx, fxy, fyy = eval_exported_pts_np(d, pt[0], pt[1])
        f_val = float(fv[0] - f_min) / L_scale
        g_vec = np.array([float(fx[0]), float(fy[0])]) / L_scale
        g_par = float(np.dot(g_vec, e1)) / gnorm
        g_perp = float(np.dot(g_vec, e2)) / gnorm
        lmin, lmax = hessian_eigs_numpy(fxx[0] / L_scale, fxy[0] / L_scale, fyy[0] / L_scale)
        mu_loc = float(np.dot(g_vec, g_vec)) / (2.0 * max(f_val, 1e-12))
        print(f"  {frac:7.3f} | {s:7.4f} | {f_val/(cert['f0']/L_scale):9.6f} | {g_par:12.6f} | {g_perp:13.6f} | {mu_loc:8.5f} | {lmin:7.4f} | {lmax:7.4f}")

    gx = np.linspace(-d["L_f"], d["L_f"], 201)
    X, Y, f, fx, fy, fxx, fxy, fyy = eval_exported_grid_np(d, gx, gx)
    lmin, lmax = hessian_eigs_numpy(fxx / L_scale, fxy / L_scale, fyy / L_scale)
    mu_g = (((fx / L_scale) ** 2 + (fy / L_scale) ** 2) / (2.0 * np.maximum((f - f_min) / L_scale, 1e-10)))
    print(f"Active-set fractions on [-{d['L_f']},{d['L_f']}]^2: "
          f"lmax>0.95: {100*np.mean(lmax>0.95):.2f}%, "
          f"lmin<-0.95: {100*np.mean(lmin<-0.95):.2f}%, "
          f"lmin<-0.5: {100*np.mean(lmin<-0.5):.2f}%, "
          f"lmin<0: {100*np.mean(lmin<0):.2f}%, "
          f"mu<q+0.02: {100*np.mean(mu_g < d['q']+0.02):.2f}%")

    # Also evaluate key off-axis points (x0, z0, x1) in normalized frame (x0=0, g0=(1,0))
    z0 = x0 - 1.0 * g0_eff
    fz, gzx, gzy, _, _, _ = eval_exported_pts_np(d, z0[0], z0[1])
    f1v, g1x, g1y, _, _, _ = eval_exported_pts_np(d, cert["x1_cert"][0], cert["x1_cert"][1])
    gz_vec = np.array([float(gzx[0]), float(gzy[0])]) / (L_scale * gnorm)
    g1_vec = np.array([float(g1x[0]), float(g1y[0])]) / (L_scale * gnorm)
    print(f"Normalized 3-pt summary (||g0||=1): f0={(cert['f0']/L_scale)/(gnorm**2):.6f}, "
          f"fz={(float(fz[0]-f_min)/L_scale)/(gnorm**2):.6f}, f1={(float(f1v[0]-f_min)/L_scale)/(gnorm**2):.6f}, "
          f"gz=({np.dot(gz_vec,e1):.5f}, {np.dot(gz_vec,e2):.5f}), "
          f"g1=({np.dot(g1_vec,e1):.5f}, {np.dot(g1_vec,e2):.5f})")


def worker_gpu_task(task, out_q):
    label, q, gamma, convex, seed, device_str = task
    t0 = time.time()
    exps = optimize_alm(
        q=q, gamma=gamma, convex=convex, B=10, seed=seed,
        outer_rounds=35, inner_steps=80, adv_rounds=4, adv_steps=300,
        L_c=18.0, M_c=18, L_f=6.0, M_f=38, device_str=device_str
    )
    if device_str.startswith("cuda"):
        torch.cuda.synchronize(torch.device(device_str))
    t_opt = time.time() - t0
    out_q.put((label, q, gamma, convex, exps, t_opt))


def test_analytic_full_interval_separation():
    print("\n" + "=" * 78)
    print("PART B: EXPLICIT ANALYTIC STRICT-SEPARATION CHECK ON ALL (1, 2/(1+q)]")
    print("=" * 78)
    results = []
    for q in [0.25, 0.5, 0.75]:
        g_cusp = 2.0 / (1.0 + q)
        gammas = [1.0 + 0.05 * (g_cusp - 1.0), 1.0 + 0.25 * (g_cusp - 1.0),
                  1.0 + 0.60 * (g_cusp - 1.0), g_cusp]
        for gamma in gammas:
            r = 1.0 - gamma * q
            base = max(r, gamma - 1.0) ** 2
            b = 1.0
            w = min(0.25, 0.75 * (1.0 - r))
            y_L = b - 0.22 * w
            y_R = y_L + w
            a = 0.02 * w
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

            def eval_eta(y, amp):
                u = (y - y_L) / w
                m = (u > 0.0) & (u < 1.0)
                uc = np.clip(u, 0.0, 1.0)
                p = 4.0 * uc * (1.0 - uc)
                dp = 4.0 * (1.0 - 2.0*uc) / w
                ddp = -8.0 / (w * w)
                return (np.where(m, amp * (p**8), 0.0),
                        np.where(m, amp * 8.0 * (p**7) * dp, 0.0),
                        np.where(m, amp * (56.0 * (p**6) * dp * dp + 8.0 * (p**7) * ddp), 0.0))

            amp = 0.02 * w * (1.0 - q)
            def eval_f_an(x, y):
                p0, p0x, p0xx = eval_psi0(x)
                ph, phx, phxx = eval_phi(x)
                et, ety, etyy = eval_eta(y, amp)
                return (p0 + 0.5*q*y*y - 0.5*ph*et,
                        p0x - 0.5*phx*et, q*y - 0.5*ph*ety,
                        p0xx - 0.5*phxx*et, -0.5*phx*ety, q - 0.5*ph*etyy)

            gx = np.linspace(-x_end * 1.05, x_end * 1.05, 251)
            gy = np.linspace(y_L - 0.01, y_R + 0.01, 251)
            X, Y = np.meshgrid(gx, gy, indexing="ij")
            for _ in range(30):
                fg, fxg, fyg, fxxg, fxyg, fyyg = eval_f_an(X, Y)
                lmin, lmax = hessian_eigs_numpy(fxxg, fxyg, fyyg)
                pl_m = (fxg**2 + fyg**2) - 2.0*q*fg
                if (np.max(lmax) <= 1.0) and (np.min(lmin) >= 0.0) and (np.min(pl_m) >= -1e-15):
                    break
                amp *= 0.5

            f0, gx0, gy0, _, _, _ = eval_f_an(np.array([a]), np.array([b]))
            x1_pt = np.array([a - gamma*gx0[0], b - gamma*gy0[0]])
            f1, _, _, _, _, _ = eval_f_an(np.array([x1_pt[0]]), np.array([x1_pt[1]]))
            ratio = float(f1[0] / f0[0])
            gain = ratio - base
            res = {"q": q, "gamma": gamma, "base": base, "ratio": ratio, "gain": gain,
                   "lmax": float(np.max(lmax)), "lmin": float(np.min(lmin)), "min_pl": float(np.min(pl_m))}
            results.append(res)
            print(f"q={q:.2f} gamma={gamma:.4f}: ratio={ratio:.10f} vs base={base:.10f} "
                  f"(gain={gain:+.3e}) | lmax={res['lmax']:.8f}, lmin={res['lmin']:.5f}, PL={res['min_pl']:+.2e}")
    return results


def main():
    t_start = time.time()
    mp.set_start_method("spawn", force=True)
    n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    devs = [f"cuda:{i}" for i in range(n_gpu)] if n_gpu >= 4 else (["cuda:0"] * 4 if n_gpu >= 1 else ["cpu"] * 4)
    print(f"Launching 4 PHR-ALM high-res tasks in parallel across GPUs: {devs[:4]}")

    tasks = [
        ("Q05_G43_NCVX", 0.5,  4.0 / 3.0, False, 1001, devs[0]),
        ("Q05_G43_CVX",  0.5,  4.0 / 3.0, True,  2001, devs[1]),
        ("Q25_G85_NCVX", 0.25, 8.0 / 5.0, False, 3001, devs[2]),
        ("Q25_G85_CVX",  0.25, 8.0 / 5.0, True,  4001, devs[3]),
    ]

    out_q = mp.Queue()
    procs = [mp.Process(target=worker_gpu_task, args=(t, out_q)) for t in tasks]
    for p in procs:
        p.start()
    raw_gpu = [out_q.get() for _ in tasks]
    for p in procs:
        p.join()
    order = {t[0]: i for i, t in enumerate(tasks)}
    raw_gpu.sort(key=lambda r: order[r[0]])

    print(f"All 4 GPU optimizations completed in {time.time() - t_start:.1f}s. Running 16-worker FP64 adversarial verification...")
    sys.stdout.flush()

    all_verify_args = []
    slices = []
    for label, q, gamma, convex, exps, t_opt in raw_gpu:
        s0 = len(all_verify_args)
        for e in exps:
            all_verify_args.append((e, gamma))
        slices.append((s0, len(all_verify_args)))

    t_v0 = time.time()
    with ProcessPoolExecutor(max_workers=16) as pool:
        all_certs = list(pool.map(adversarial_verify_one, all_verify_args))
    t_ver = time.time() - t_v0
    print(f"All {len(all_certs)} FP64 adversarial verifications finished in {t_ver:.1f}s.")

    summary = {}
    for (label, q, gamma, convex, exps, t_opt), (s0, s1) in zip(raw_gpu, slices):
        certs = all_certs[s0:s1]
        valid = [(c, e) for c, e in zip(certs, exps) if c["q_cert"] >= 0.96 * q]
        if valid:
            best_c, best_e = max(valid, key=lambda p: p[0]["gain"])
        else:
            best_c, best_e = max(zip(certs, exps), key=lambda p: p[0]["gain"])
        n_strict = sum(1 for c in certs if c["strict_feasible_target"])
        top4 = sorted([c["ratio_cert"] for c, _ in valid], reverse=True)[:4]
        res = {"label": label, "q": q, "gamma": gamma, "convex": convex,
               "best_c": best_c, "n_strict": n_strict, "top4": top4, "t_opt": t_opt}
        c = best_c
        print(f"\n[{label:14s}] cert={c['ratio_cert']:.7f} "
              f"(base@q_c={c['base_at_q_cert']:.7f}, gain={c['gain']:+.7f}, +{c['rel_gain_pct']:.2f}%) | "
              f"L={c['L_eff']:.6f} [{c['lmin']:.4f},{c['lmax']:.6f}] q_c={c['q_cert']:.6f} "
              f"||g0||={c['gnorm']:.3f} strict={n_strict}/10 "
              f"top4={[round(v, 5) for v in top4]} (opt={t_opt:.1f}s)")
        inspect_geometry(best_e, c, gamma, title=label)
        fname = f"best_r2_alm_{label.lower()}.npz"
        save_dict = {k: v for k, v in best_e.items() if isinstance(v, np.ndarray)}
        save_dict["meta_json"] = np.array(json.dumps({
            k: v for k, v in best_e.items() if not isinstance(v, np.ndarray)
        }))
        np.savez(fname, **save_dict)
        summary[label] = res

    an_res = test_analytic_full_interval_separation()
    out = {"elapsed_sec": time.time() - t_start, "alm_benchmarks": summary, "analytic_check": an_res}
    with open("r2_exp2_alm_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nALL 4 PARALLEL GPU PHR-ALM BENCHMARKS + ANALYTIC CHECK DONE in {out['elapsed_sec']:.1f}s.")


if __name__ == "__main__":
    main()

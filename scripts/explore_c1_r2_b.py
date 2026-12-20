#!/usr/bin/env python3
"""
Cycle 1 Round 2 (Track B) — Experiment 1 (v4: Fast Clipped Batched GPU on cuda:1 + FP64 CPU Verifier):
Compares M1_pin (direct nested quartic B-spline), M2_type1 (curved 1D zero-manifold 0.5*phi^2),
and M3_type0 (2-component NLS 0.5*(phi1^2+phi2^2)) at (q=1/2, gamma=4/3) and (q=1/4, gamma=8/5),
both nonconvex and convex, with full trajectory/active-set/landscape diagnostics + analytic (1, 2/(1+q)] proof check.
"""

import os
import sys
import time
import json
import math
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import minimize
import torch

torch.set_num_threads(8)


def select_device():
    if torch.cuda.is_available():
        n = torch.cuda.device_count()
        idx = 1 if n >= 2 else 0
        return torch.device(f"cuda:{idx}")
    return torch.device("cpu")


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
# 2. Batched Model Class (M1_pin, M2_type1, M3_type0)
# =============================================================================

class BatchedNestedSpline:
    def __init__(self, mode, q, B=8, convex=False, L_c=14.0, M_c=16, L_f=4.5, M_f=30, device="cpu"):
        self.mode = mode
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
        if self.mode == "M2_type1":
            inits = [
                (0.0, 1.5), (0.8, 1.3), (-0.8, 1.6), (1.4, 1.0),
                (0.4, 2.2), (-0.5, 1.2), (1.8, 1.6), (0.0, 2.6),
            ]
        else:
            s = min(1.0 / math.sqrt(self.q), 2.0)
            inits = [
                (1.0, 1.0 * s), (1.3, 0.9 * s), (0.8, 1.3 * s), (1.6, 1.2 * s),
                (0.6, 1.0 * s), (1.1, 1.5 * s), (2.0, 0.9 * s), (1.4, 1.4 * s),
            ]
        x0_init = torch.tensor([inits[i % len(inits)] for i in range(B)],
                               dtype=self.dtype, device=self.device)
        params = {"x0": x0_init.clone().detach().requires_grad_(True)}

        def inv_sig(val, lo, hi):
            p = np.clip((val - lo) / max(hi - lo, 1e-9), 1e-4, 1.0 - 1e-4)
            return math.log(p / (1.0 - p))

        noise = 1e-3
        if self.mode == "M1_pin":
            la = [inv_sig(0.97 - 0.03 * (i % 3), self.q, 1.0) for i in range(B)]
            lb = [inv_sig(self.q + 0.02 + 0.04 * (i % 3), self.q, 1.0) for i in range(B)]
            params["logit_a"] = torch.tensor(la, dtype=self.dtype, device=self.device, requires_grad=True)
            params["logit_b"] = torch.tensor(lb, dtype=self.dtype, device=self.device, requires_grad=True)
            params["Cc"] = (torch.randn((B, self.M_c, self.M_c), generator=g, dtype=self.dtype) * noise).to(self.device).requires_grad_(True)
            params["Cf"] = (torch.randn((B, self.M_f, self.M_f), generator=g, dtype=self.dtype) * noise).to(self.device).requires_grad_(True)
        elif self.mode == "M2_type1":
            sq = math.sqrt(self.q)
            lc = [inv_sig(sq + (1.0 - sq) * (0.04 + 0.16 * (i % 4)), sq, 1.0) for i in range(B)]
            params["logit_c"] = torch.tensor(lc, dtype=self.dtype, device=self.device, requires_grad=True)
            params["Cc"] = (torch.randn((B, self.M_c, self.M_c), generator=g, dtype=self.dtype) * noise).to(self.device).requires_grad_(True)
            params["Cf"] = (torch.randn((B, self.M_f, self.M_f), generator=g, dtype=self.dtype) * noise).to(self.device).requires_grad_(True)
        elif self.mode == "M3_type0":
            la = [inv_sig(0.97 - 0.03 * (i % 3), self.q, 1.0) for i in range(B)]
            lb = [inv_sig(self.q + 0.02 + 0.04 * (i % 3), self.q, 1.0) for i in range(B)]
            params["logit_a"] = torch.tensor(la, dtype=self.dtype, device=self.device, requires_grad=True)
            params["logit_b"] = torch.tensor(lb, dtype=self.dtype, device=self.device, requires_grad=True)
            params["C1c"] = (torch.randn((B, self.M_c, self.M_c), generator=g, dtype=self.dtype) * noise).to(self.device).requires_grad_(True)
            params["C1f"] = (torch.randn((B, self.M_f, self.M_f), generator=g, dtype=self.dtype) * noise).to(self.device).requires_grad_(True)
            params["C2c"] = (torch.randn((B, self.M_c, self.M_c), generator=g, dtype=self.dtype) * noise).to(self.device).requires_grad_(True)
            params["C2f"] = (torch.randn((B, self.M_f, self.M_f), generator=g, dtype=self.dtype) * noise).to(self.device).requires_grad_(True)
        return params

    def _ab(self, params):
        if self.mode == "M2_type1":
            sq = math.sqrt(self.q)
            return sq + (1.0 - sq) * torch.sigmoid(params["logit_c"]), None
        return (self.q + (1.0 - self.q) * torch.sigmoid(params["logit_a"]),
                self.q + (1.0 - self.q) * torch.sigmoid(params["logit_b"]))

    def precompute_grid(self, x1d, y1d):
        X, Y = torch.meshgrid(x1d, y1d, indexing="ij")
        return {
            "X": X, "Y": Y,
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

    def _apply_pin_val_grad(self, u, ux, uy, uxx, uxy, uyy, u0, ux0, uy0, X, Y, chi):
        c0, cx, cy, cxx, cxy, cyy = chi
        if u.ndim == 3:
            u0, ux0, uy0 = u0[:, None, None], ux0[:, None, None], uy0[:, None, None]
        else:
            u0, ux0, uy0 = u0[:, None], ux0[:, None], uy0[:, None]
        L = u0 + ux0 * X + uy0 * Y
        return (u - L * c0, ux - (ux0 * c0 + L * cx), uy - (uy0 * c0 + L * cy),
                uxx - (2.0 * ux0 * cx + L * cxx), uxy - (ux0 * cy + uy0 * cx + L * cxy),
                uyy - (2.0 * uy0 * cy + L * cyy))

    def _apply_pin_val(self, u, ux, uy, uxx, uxy, uyy, u0, chi):
        c0, cx, cy, cxx, cxy, cyy = chi
        u0 = u0[:, None, None] if u.ndim == 3 else u0[:, None]
        return u - u0 * c0, ux - u0 * cx, uy - u0 * cy, uxx - u0 * cxx, uxy - u0 * cxy, uyy - u0 * cyy

    def eval_grid(self, params, grid):
        X, Y, chi = grid["X"], grid["Y"], grid["chi"]
        Bxc, Byc, Bxf, Byf = grid["Bxc"], grid["Byc"], grid["Bxf"], grid["Byf"]
        if self.mode == "M1_pin":
            a, b = self._ab(params)
            uc, uxc, uyc, uxxc, uxyc, uyyc = eval_spline_grid_batched(params["Cc"], *Bxc, *Byc)
            uf, uxf, uyf, uxxf, uxyf, uyyf = eval_spline_grid_batched(params["Cf"], *Bxf, *Byf)
            u0, ux0, uy0 = self._origin_val_grad(params["Cc"], params["Cf"])
            u, ux, uy, uxx, uxy, uyy = self._apply_pin_val_grad(
                uc + uf, uxc + uxf, uyc + uyf, uxxc + uxxf, uxyc + uxyf, uyyc + uyyf,
                u0, ux0, uy0, X, Y, chi
            )
            a3, b3 = a[:, None, None], b[:, None, None]
            return 0.5 * (a3 * X * X + b3 * Y * Y) + u, a3 * X + ux, b3 * Y + uy, a3 + uxx, uxy, b3 + uyy, None, None
        elif self.mode == "M2_type1":
            c, _ = self._ab(params)
            uc, uxc, uyc, uxxc, uxyc, uyyc = eval_spline_grid_batched(params["Cc"], *Bxc, *Byc)
            uf, uxf, uyf, uxxf, uxyf, uyyf = eval_spline_grid_batched(params["Cf"], *Bxf, *Byf)
            c3 = c[:, None, None]
            phi = c3 * Y + uc + uf
            px, py = uxc + uxf, c3 + uyc + uyf
            pxx, pxy, pyy = uxxc + uxxf, uxyc + uxyf, uyyc + uyyf
            return (0.5 * phi * phi, phi * px, phi * py,
                    px * px + phi * pxx, px * py + phi * pxy, py * py + phi * pyy,
                    px * px + py * py, None)
        elif self.mode == "M3_type0":
            a, b = self._ab(params)
            sa3, sb3 = torch.sqrt(a)[:, None, None], torch.sqrt(b)[:, None, None]
            u1c, u1xc, u1yc, u1xxc, u1xyc, u1yyc = eval_spline_grid_batched(params["C1c"], *Bxc, *Byc)
            u1f, u1xf, u1yf, u1xxf, u1xyf, u1yyf = eval_spline_grid_batched(params["C1f"], *Bxf, *Byf)
            u10, _, _ = self._origin_val_grad(params["C1c"], params["C1f"])
            u1, u1x, u1y, u1xx, u1xy, u1yy = self._apply_pin_val(
                u1c + u1f, u1xc + u1xf, u1yc + u1yf, u1xxc + u1xxf, u1xyc + u1xyf, u1yyc + u1yyf, u10, chi
            )
            u2c, u2xc, u2yc, u2xxc, u2xyc, u2yyc = eval_spline_grid_batched(params["C2c"], *Bxc, *Byc)
            u2f, u2xf, u2yf, u2xxf, u2xyf, u2yyf = eval_spline_grid_batched(params["C2f"], *Bxf, *Byf)
            u20, _, _ = self._origin_val_grad(params["C2c"], params["C2f"])
            u2, u2x, u2y, u2xx, u2xy, u2yy = self._apply_pin_val(
                u2c + u2f, u2xc + u2xf, u2yc + u2yf, u2xxc + u2xxf, u2xyc + u2xyf, u2yyc + u2yyf, u20, chi
            )
            p1, p1x, p1y = sa3 * X + u1, sa3 + u1x, u1y
            p2, p2x, p2y = sb3 * Y + u2, u2x, sb3 + u2y
            jfn2 = p1x * p1x + p1y * p1y + p2x * p2x + p2y * p2y
            detj = p1x * p2y - p1y * p2x
            smin2 = 0.5 * (jfn2 - torch.sqrt(torch.clamp(jfn2 * jfn2 - 4.0 * detj * detj, min=0.0) + 1e-14))
            return (0.5 * (p1 * p1 + p2 * p2), p1 * p1x + p2 * p2x, p1 * p1y + p2 * p2y,
                    p1x * p1x + p2x * p2x + p1 * u1xx + p2 * u2xx,
                    p1x * p1y + p2x * p2y + p1 * u1xy + p2 * u2xy,
                    p1y * p1y + p2y * p2y + p1 * u1yy + p2 * u2yy, None, smin2)

    def eval_cached_pts(self, params, cache):
        x, y, chi = cache["x"], cache["y"], cache["chi"]
        bxc, byc, bxf, byf = cache["bxc"], cache["byc"], cache["bxf"], cache["byf"]
        if self.mode == "M1_pin":
            a, b = self._ab(params)
            uc, uxc, uyc, uxxc, uxyc, uyyc = eval_spline_cached_pts(params["Cc"], *bxc, *byc)
            uf, uxf, uyf, uxxf, uxyf, uyyf = eval_spline_cached_pts(params["Cf"], *bxf, *byf)
            u0, ux0, uy0 = self._origin_val_grad(params["Cc"], params["Cf"])
            u, ux, uy, uxx, uxy, uyy = self._apply_pin_val_grad(
                uc + uf, uxc + uxf, uyc + uyf, uxxc + uxxf, uxyc + uxyf, uyyc + uyyf,
                u0, ux0, uy0, x, y, chi
            )
            a2, b2 = a[:, None], b[:, None]
            return 0.5 * (a2 * x * x + b2 * y * y) + u, a2 * x + ux, b2 * y + uy, a2 + uxx, uxy, b2 + uyy, None, None
        elif self.mode == "M2_type1":
            c, _ = self._ab(params)
            uc, uxc, uyc, uxxc, uxyc, uyyc = eval_spline_cached_pts(params["Cc"], *bxc, *byc)
            uf, uxf, uyf, uxxf, uxyf, uyyf = eval_spline_cached_pts(params["Cf"], *bxf, *byf)
            c2 = c[:, None]
            phi = c2 * y + uc + uf
            px, py = uxc + uxf, c2 + uyc + uyf
            pxx, pxy, pyy = uxxc + uxxf, uxyc + uxyf, uyyc + uyyf
            return (0.5 * phi * phi, phi * px, phi * py,
                    px * px + phi * pxx, px * py + phi * pxy, py * py + phi * pyy,
                    px * px + py * py, None)
        elif self.mode == "M3_type0":
            a, b = self._ab(params)
            sa2, sb2 = torch.sqrt(a)[:, None], torch.sqrt(b)[:, None]
            u1c, u1xc, u1yc, u1xxc, u1xyc, u1yyc = eval_spline_cached_pts(params["C1c"], *bxc, *byc)
            u1f, u1xf, u1yf, u1xxf, u1xyf, u1yyf = eval_spline_cached_pts(params["C1f"], *bxf, *byf)
            u10, _, _ = self._origin_val_grad(params["C1c"], params["C1f"])
            u1, u1x, u1y, u1xx, u1xy, u1yy = self._apply_pin_val(
                u1c + u1f, u1xc + u1xf, u1yc + u1yf, u1xxc + u1xxf, u1xyc + u1xyf, u1yyc + u1yyf, u10, chi
            )
            u2c, u2xc, u2yc, u2xxc, u2xyc, u2yyc = eval_spline_cached_pts(params["C2c"], *bxc, *byc)
            u2f, u2xf, u2yf, u2xxf, u2xyf, u2yyf = eval_spline_cached_pts(params["C2f"], *bxf, *byf)
            u20, _, _ = self._origin_val_grad(params["C2c"], params["C2f"])
            u2, u2x, u2y, u2xx, u2xy, u2yy = self._apply_pin_val(
                u2c + u2f, u2xc + u2xf, u2yc + u2yf, u2xxc + u2xxf, u2xyc + u2xyf, u2yyc + u2yyf, u20, chi
            )
            p1, p1x, p1y = sa2 * x + u1, sa2 + u1x, u1y
            p2, p2x, p2y = sb2 * y + u2, u2x, sb2 + u2y
            jfn2 = p1x * p1x + p1y * p1y + p2x * p2x + p2y * p2y
            detj = p1x * p2y - p1y * p2x
            smin2 = 0.5 * (jfn2 - torch.sqrt(torch.clamp(jfn2 * jfn2 - 4.0 * detj * detj, min=0.0) + 1e-14))
            return (0.5 * (p1 * p1 + p2 * p2), p1 * p1x + p2 * p2x, p1 * p1y + p2 * p2y,
                    p1x * p1x + p2x * p2x + p1 * u1xx + p2 * u2xx,
                    p1x * p1y + p2x * p2y + p1 * u1xy + p2 * u2xy,
                    p1y * p1y + p2y * p2y + p1 * u1yy + p2 * u2yy, None, smin2)

    def eval_pts(self, params, x, y):
        return self.eval_cached_pts(params, self.precompute_pts(x, y))

    def export_list_np(self, params):
        out_list = []
        with torch.no_grad():
            if self.mode == "M2_type1":
                c_np = self._ab(params)[0].cpu().numpy().astype(np.float64)
            else:
                a_t, b_t = self._ab(params)
                a_np, b_np = a_t.cpu().numpy().astype(np.float64), b_t.cpu().numpy().astype(np.float64)
            x0_np = params["x0"].cpu().numpy().astype(np.float64)
            for i in range(self.B):
                d = {"mode": self.mode, "q": self.q, "convex": self.convex,
                     "L_c": self.L_c, "M_c": self.M_c, "L_f": self.L_f, "M_f": self.M_f,
                     "x0": x0_np[i].copy()}
                if self.mode == "M1_pin":
                    d["a"], d["b"] = float(a_np[i]), float(b_np[i])
                    d["Cc"] = params["Cc"][i].cpu().numpy().astype(np.float64)
                    d["Cf"] = params["Cf"][i].cpu().numpy().astype(np.float64)
                elif self.mode == "M2_type1":
                    d["c"] = float(c_np[i])
                    d["Cc"] = params["Cc"][i].cpu().numpy().astype(np.float64)
                    d["Cf"] = params["Cf"][i].cpu().numpy().astype(np.float64)
                elif self.mode == "M3_type0":
                    d["a"], d["b"] = float(a_np[i]), float(b_np[i])
                    for k in ("C1c", "C1f", "C2c", "C2f"):
                        d[k] = params[k][i].cpu().numpy().astype(np.float64)
                out_list.append(d)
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


def _apply_pin_v_np(u, ux, uy, uxx, uxy, uyy, u0, X, Y):
    c0, cx, cy, cxx, cxy, cyy = chi_2d_numpy(X, Y)
    return u - u0 * c0, ux - u0 * cx, uy - u0 * cy, uxx - u0 * cxx, uxy - u0 * cxy, uyy - u0 * cyy


def eval_exported_pts_np(d, x, y):
    mode = d["mode"]
    L_c, M_c, L_f, M_f = d["L_c"], d["M_c"], d["L_f"], d["M_f"]
    x = np.atleast_1d(np.asarray(x, dtype=np.float64))
    y = np.atleast_1d(np.asarray(y, dtype=np.float64))
    if mode == "M1_pin":
        a, b = d["a"], d["b"]
        uc, uxc, uyc, uxxc, uxyc, uyyc = eval_spline_pts_numpy(d["Cc"], x, y, L_c, M_c)
        uf, uxf, uyf, uxxf, uxyf, uyyf = eval_spline_pts_numpy(d["Cf"], x, y, L_f, M_f)
        u0, ux0, uy0 = _origin_val_grad_np(d["Cc"], d["Cf"], L_c, M_c, L_f, M_f)
        u, ux, uy, uxx, uxy, uyy = _apply_pin_vg_np(
            uc + uf, uxc + uxf, uyc + uyf, uxxc + uxxf, uxyc + uxyf, uyyc + uyyf, u0, ux0, uy0, x, y
        )
        return 0.5 * (a * x * x + b * y * y) + u, a * x + ux, b * y + uy, a + uxx, uxy, b + uyy, None
    elif mode == "M2_type1":
        c = d["c"]
        uc, uxc, uyc, uxxc, uxyc, uyyc = eval_spline_pts_numpy(d["Cc"], x, y, L_c, M_c)
        uf, uxf, uyf, uxxf, uxyf, uyyf = eval_spline_pts_numpy(d["Cf"], x, y, L_f, M_f)
        phi = c * y + uc + uf
        px, py = uxc + uxf, c + uyc + uyf
        pxx, pxy, pyy = uxxc + uxxf, uxyc + uxyf, uyyc + uyyf
        return (0.5 * phi * phi, phi * px, phi * py,
                px * px + phi * pxx, px * py + phi * pxy, py * py + phi * pyy, px * px + py * py)
    elif mode == "M3_type0":
        sa, sb = math.sqrt(d["a"]), math.sqrt(d["b"])
        u1c, u1xc, u1yc, u1xxc, u1xyc, u1yyc = eval_spline_pts_numpy(d["C1c"], x, y, L_c, M_c)
        u1f, u1xf, u1yf, u1xxf, u1xyf, u1yyf = eval_spline_pts_numpy(d["C1f"], x, y, L_f, M_f)
        u10, _, _ = _origin_val_grad_np(d["C1c"], d["C1f"], L_c, M_c, L_f, M_f)
        u1, u1x, u1y, u1xx, u1xy, u1yy = _apply_pin_v_np(
            u1c + u1f, u1xc + u1xf, u1yc + u1yf, u1xxc + u1xxf, u1xyc + u1xyf, u1yyc + u1yyf, u10, x, y
        )
        u2c, u2xc, u2yc, u2xxc, u2xyc, u2yyc = eval_spline_pts_numpy(d["C2c"], x, y, L_c, M_c)
        u2f, u2xf, u2yf, u2xxf, u2xyf, u2yyf = eval_spline_pts_numpy(d["C2f"], x, y, L_f, M_f)
        u20, _, _ = _origin_val_grad_np(d["C2c"], d["C2f"], L_c, M_c, L_f, M_f)
        u2, u2x, u2y, u2xx, u2xy, u2yy = _apply_pin_v_np(
            u2c + u2f, u2xc + u2xf, u2yc + u2yf, u2xxc + u2xxf, u2xyc + u2xyf, u2yyc + u2yyf, u20, x, y
        )
        p1, p1x, p1y = sa * x + u1, sa + u1x, u1y
        p2, p2x, p2y = sb * y + u2, u2x, sb + u2y
        return (0.5 * (p1 * p1 + p2 * p2), p1 * p1x + p2 * p2x, p1 * p1y + p2 * p2y,
                p1x * p1x + p2x * p2x + p1 * u1xx + p2 * u2xx,
                p1x * p1y + p2x * p2y + p1 * u1xy + p2 * u2xy,
                p1y * p1y + p2y * p2y + p1 * u1yy + p2 * u2yy, None)


def eval_exported_grid_np(d, x1d, y1d):
    mode = d["mode"]
    L_c, M_c, L_f, M_f = d["L_c"], d["M_c"], d["L_f"], d["M_f"]
    X, Y = np.meshgrid(x1d, y1d, indexing="ij")
    if mode == "M1_pin":
        a, b = d["a"], d["b"]
        uc, uxc, uyc, uxxc, uxyc, uyyc = eval_spline_grid_numpy(d["Cc"], x1d, y1d, L_c, M_c)
        uf, uxf, uyf, uxxf, uxyf, uyyf = eval_spline_grid_numpy(d["Cf"], x1d, y1d, L_f, M_f)
        u0, ux0, uy0 = _origin_val_grad_np(d["Cc"], d["Cf"], L_c, M_c, L_f, M_f)
        u, ux, uy, uxx, uxy, uyy = _apply_pin_vg_np(
            uc + uf, uxc + uxf, uyc + uyf, uxxc + uxxf, uxyc + uxyf, uyyc + uyyf, u0, ux0, uy0, X, Y
        )
        return X, Y, 0.5 * (a * X * X + b * Y * Y) + u, a * X + ux, b * Y + uy, a + uxx, uxy, b + uyy, None
    elif mode == "M2_type1":
        c = d["c"]
        uc, uxc, uyc, uxxc, uxyc, uyyc = eval_spline_grid_numpy(d["Cc"], x1d, y1d, L_c, M_c)
        uf, uxf, uyf, uxxf, uxyf, uyyf = eval_spline_grid_numpy(d["Cf"], x1d, y1d, L_f, M_f)
        phi = c * Y + uc + uf
        px, py = uxc + uxf, c + uyc + uyf
        pxx, pxy, pyy = uxxc + uxxf, uxyc + uxyf, uyyc + uyyf
        return (X, Y, 0.5 * phi * phi, phi * px, phi * py,
                px * px + phi * pxx, px * py + phi * pxy, py * py + phi * pyy, px * px + py * py)
    elif mode == "M3_type0":
        sa, sb = math.sqrt(d["a"]), math.sqrt(d["b"])
        u1c, u1xc, u1yc, u1xxc, u1xyc, u1yyc = eval_spline_grid_numpy(d["C1c"], x1d, y1d, L_c, M_c)
        u1f, u1xf, u1yf, u1xxf, u1xyf, u1yyf = eval_spline_grid_numpy(d["C1f"], x1d, y1d, L_f, M_f)
        u10, _, _ = _origin_val_grad_np(d["C1c"], d["C1f"], L_c, M_c, L_f, M_f)
        u1, u1x, u1y, u1xx, u1xy, u1yy = _apply_pin_v_np(
            u1c + u1f, u1xc + u1xf, u1yc + u1yf, u1xxc + u1xxf, u1xyc + u1xyf, u1yyc + u1yyf, u10, X, Y
        )
        u2c, u2xc, u2yc, u2xxc, u2xyc, u2yyc = eval_spline_grid_numpy(d["C2c"], x1d, y1d, L_c, M_c)
        u2f, u2xf, u2yf, u2xxf, u2xyf, u2yyf = eval_spline_grid_numpy(d["C2f"], x1d, y1d, L_f, M_f)
        u20, _, _ = _origin_val_grad_np(d["C2c"], d["C2f"], L_c, M_c, L_f, M_f)
        u2, u2x, u2y, u2xx, u2xy, u2yy = _apply_pin_v_np(
            u2c + u2f, u2xc + u2xf, u2yc + u2yf, u2xxc + u2xxf, u2xyc + u2xyf, u2yyc + u2yyf, u20, X, Y
        )
        p1, p1x, p1y = sa * X + u1, sa + u1x, u1y
        p2, p2x, p2y = sb * Y + u2, u2x, sb + u2y
        return (X, Y, 0.5 * (p1 * p1 + p2 * p2), p1 * p1x + p2 * p2x, p1 * p1y + p2 * p2y,
                p1x * p1x + p2x * p2x + p1 * u1xx + p2 * u2xx,
                p1x * p1y + p2x * p2y + p1 * u1xy + p2 * u2xy,
                p1y * p1y + p2y * p2y + p1 * u1yy + p2 * u2yy, None)


def adversarial_verify_one(args):
    d, gamma = args
    q = d["q"]
    L_c, L_f = d["L_c"], d["L_f"]
    mode = d["mode"]

    grids = [
        (np.linspace(-0.5, 0.5, 81), np.linspace(-0.5, 0.5, 81)),
        (np.linspace(-L_f, L_f, 321), np.linspace(-L_f, L_f, 321)),
        (np.linspace(-L_c, L_c, 221), np.linspace(-L_c, L_c, 221)),
    ]

    if mode in ("M2_type1", "M3_type0"):
        f_min = 0.0
        x_star = np.array([0.0, 0.0])
    else:
        f_min = 0.0
        x_star = np.array([0.0, 0.0])
        cand_pts = [np.array([0.0, 0.0])]
        for gx, gy in grids:
            X, Y, f, _, _, _, _, _, _ = eval_exported_grid_np(d, gx, gy)
            flat_idx = np.argpartition(f.ravel(), 6)[:6]
            for fi in flat_idx:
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

    if mode == "M2_type1":
        lmax_w, lmin_w, mu_w = d["c"] ** 2, 0.0, d["c"] ** 2
    else:
        lmax_w, lmin_w, mu_w = max(d["a"], d["b"]), min(d["a"], d["b"]), min(d["a"], d["b"])

    top_lmax, top_lmin, top_mu = [], [], []
    for gx, gy in grids:
        X, Y, f, fx, fy, fxx, fxy, fyy, gphi2 = eval_exported_grid_np(d, gx, gy)
        lmin, lmax = hessian_eigs_numpy(fxx, fxy, fyy)
        if mode == "M2_type1":
            mu_g = gphi2
        else:
            df = np.maximum(f - f_min, 0.0)
            gn2 = fx * fx + fy * fy
            mu_g = np.where(df > 1e-10, gn2 / (2.0 * np.maximum(df, 1e-30)), np.maximum(lmin, 0.0))

        for arr, tlist, largest in [(lmax, top_lmax, True), (lmin, top_lmin, False), (mu_g, top_mu, False)]:
            flat = arr.ravel()
            idxs = np.argpartition(-flat if largest else flat, 6)[:6]
            for idx in idxs:
                r, ci = np.unravel_index(idx, arr.shape)
                tlist.append((float(arr[r, ci]), float(X[r, ci]), float(Y[r, ci])))

    if mode in ("M1_pin", "M3_type0"):
        _, _, _, fxx0, fxy0, fyy0, _ = eval_exported_pts_np(d, x_star[0], x_star[1])
        lm0, _ = hessian_eigs_numpy(fxx0[0], fxy0[0], fyy0[0])
        mu_w = min(mu_w, float(lm0))

    def neg_lmax(z):
        if abs(z[0]) > L_c or abs(z[1]) > L_c:
            return 0.0
        _, _, _, fxx, fxy, fyy, _ = eval_exported_pts_np(d, z[0], z[1])
        return -float(hessian_eigs_numpy(fxx[0], fxy[0], fyy[0])[1])

    def pos_lmin(z):
        if abs(z[0]) > L_c or abs(z[1]) > L_c:
            return 10.0
        _, _, _, fxx, fxy, fyy, _ = eval_exported_pts_np(d, z[0], z[1])
        return float(hessian_eigs_numpy(fxx[0], fxy[0], fyy[0])[0])

    def pos_mu(z):
        if abs(z[0]) > L_c or abs(z[1]) > L_c:
            return 10.0
        f, fx, fy, fxx, fxy, fyy, gphi2 = eval_exported_pts_np(d, z[0], z[1])
        if mode == "M2_type1":
            return float(gphi2[0])
        df = float(f[0] - f_min)
        if df <= 1e-11:
            return float(hessian_eigs_numpy(fxx[0], fxy[0], fyy[0])[0])
        return float((fx[0] * fx[0] + fy[0] * fy[0]) / (2.0 * df))

    top_lmax.sort(key=lambda t: -t[0])
    top_lmin.sort(key=lambda t: t[0])
    top_mu.sort(key=lambda t: t[0])

    for val, px, py in top_lmax[:5]:
        lmax_w = max(lmax_w, val)
        res = minimize(neg_lmax, [px, py], method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 250})
        lmax_w = max(lmax_w, float(-res.fun))
    for val, px, py in top_lmin[:5]:
        lmin_w = min(lmin_w, val)
        res = minimize(pos_lmin, [px, py], method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 250})
        lmin_w = min(lmin_w, float(res.fun))
    for val, px, py in top_mu[:6]:
        mu_w = min(mu_w, val)
        res = minimize(pos_mu, [px, py], method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 250})
        mu_w = min(mu_w, float(res.fun))

    L_eff = max(abs(lmax_w), abs(lmin_w))
    L_scale = max(L_eff, 1.0)
    q_cert = max(mu_w / L_scale, 0.0)

    x0 = d["x0"]
    f0, gx0, gy0, _, _, _, _ = eval_exported_pts_np(d, x0[0], x0[1])
    f0_val = float(f0[0] - f_min)
    g0 = np.array([float(gx0[0]), float(gy0[0])])
    x1_cert = x0 - (gamma / L_scale) * g0
    f1_cert = float(eval_exported_pts_np(d, x1_cert[0], x1_cert[1])[0][0] - f_min)
    ratio_cert = f1_cert / f0_val if f0_val > 1e-12 else 0.0
    base_cert = max(1.0 - gamma * q_cert, gamma - 1.0) ** 2
    strict_ok = (L_eff <= 1.0) and (mu_w >= q) and (not d["convex"] or lmin_w >= 0.0)

    return {
        "mode": mode, "convex": d["convex"], "q_target": q, "gamma": gamma,
        "L_eff": float(L_eff), "lmax": float(lmax_w), "lmin": float(lmin_w),
        "mu_eff": float(mu_w), "q_cert": float(q_cert), "f_min": float(f_min),
        "x_star": [float(x_star[0]), float(x_star[1])],
        "x0": [float(x0[0]), float(x0[1])], "g0": [float(g0[0]), float(g0[1])],
        "x1_cert": [float(x1_cert[0]), float(x1_cert[1])],
        "f0": float(f0_val), "f1_cert": float(f1_cert),
        "ratio_cert": float(ratio_cert), "base_at_q_cert": float(base_cert),
        "gain": float(ratio_cert - base_cert),
        "rel_gain_pct": float(100.0 * (ratio_cert - base_cert) / max(base_cert, 1e-12)),
        "strict_feasible_target": bool(strict_ok),
    }


# =============================================================================
# 4. Fast, Clipped, Precomputed-Basis GPU Optimizer
# =============================================================================

def optimize_batched(mode, q, gamma, convex=False, B=8, seed=0,
                     steps_s1=2200, steps_s2=400, adv_rounds=3,
                     L_c=14.0, M_c=16, L_f=4.5, M_f=30, device=None):
    if device is None:
        device = select_device()
    model = BatchedNestedSpline(mode, q, B=B, convex=convex, L_c=L_c, M_c=M_c, L_f=L_f, M_f=M_f, device=device)
    params = model.init_params(seed=seed)

    # Compact fast training grids (zero redundant overhead!)
    xz = torch.linspace(-0.7, 0.7, 21, device=device, dtype=torch.float32)
    xf = torch.linspace(-L_f, L_f, 81, device=device, dtype=torch.float32)
    xc = torch.linspace(-L_c, L_c, 53, device=device, dtype=torch.float32)
    grid_z = model.precompute_grid(xz, xz)
    grid_f = model.precompute_grid(xf, xf)
    grid_c = model.precompute_grid(xc, xc)

    xf_d = torch.linspace(-L_f, L_f, 181, device=device, dtype=torch.float32)
    xc_d = torch.linspace(-L_c, L_c, 121, device=device, dtype=torch.float32)
    grid_fd = model.precompute_grid(xf_d, xf_d)
    grid_cd = model.precompute_grid(xc_d, xc_d)

    adv_x, adv_y, adv_cache = None, None, None
    lmin_floor = 1.8e-3 if convex else (-1.0 + 1.8e-3)
    lmax_ceil = 1.0 - 1.8e-3
    q_floor = q + 1.8e-3

    zero_cache = model.precompute_pts(
        torch.zeros((B, 1), device=device, dtype=torch.float32),
        torch.zeros((B, 1), device=device, dtype=torch.float32),
    )

    def eval_viol(f, fx, fy, fxx, fxy, fyy, gphi2, smin2):
        lmin, lmax = hessian_eigs_torch(fxx, fxy, fyy)
        v1 = torch.relu(lmax - lmax_ceil)
        v2 = torch.relu(lmin_floor - lmin)
        if mode == "M2_type1":
            v3 = torch.relu(q_floor - gphi2)
            v4 = torch.zeros_like(v1)
        else:
            gn2 = fx * fx + fy * fy
            mu_rel = gn2 / (2.0 * torch.clamp(f, min=0.0) + 1e-6)
            mu_eff = torch.where(f > 1e-4, mu_rel,
                                 torch.minimum(mu_rel, smin2) if mode == "M3_type0" else lmin)
            v3 = torch.relu(q_floor - mu_eff) + 0.5 * torch.relu(2.0 * q_floor * f - gn2)
            v4 = torch.relu(-f) * 5.0
        dims = tuple(range(1, v1.ndim))
        v_sq_mean = (v1 * v1 + v2 * v2 + v3 * v3 + v4 * v4).mean(dim=dims)
        v_max = torch.maximum(torch.maximum(v1.amax(dim=dims), v2.amax(dim=dims)),
                              torch.maximum(v3.amax(dim=dims), v4.amax(dim=dims)))
        return v_sq_mean, v_max

    def compute_loss(pen_w, cur_adv_cache):
        x0 = params["x0"]
        f0, gx0, gy0, _, _, _, _, _ = model.eval_pts(params, x0[:, 0:1], x0[:, 1:2])
        f0 = f0[:, 0]
        g0x, g0y = gx0[:, 0], gy0[:, 0]
        x1x = x0[:, 0] - gamma * g0x
        x1y = x0[:, 1] - gamma * g0y
        f1, _, _, _, _, _, _, _ = model.eval_pts(params, x1x[:, None], x1y[:, None])
        f1 = f1[:, 0]

        ratio = f1 / torch.clamp(f0, min=1e-3)
        pen_box = (torch.relu(torch.abs(x0[:, 0]) - L_f * 0.80) ** 2 +
                   torch.relu(torch.abs(x0[:, 1]) - L_f * 0.80) ** 2 +
                   torch.relu(torch.abs(x1x) - L_f * 0.80) ** 2 +
                   torch.relu(torch.abs(x1y) - L_f * 0.80) ** 2 +
                   torch.relu(0.10 - f0) ** 2)

        v_tot = torch.zeros(B, device=device, dtype=torch.float32)
        v_max_all = torch.zeros(B, device=device, dtype=torch.float32)

        grids = (grid_f, grid_c) if mode == "M2_type1" else (grid_z, grid_f, grid_c)
        for gd in grids:
            vm, vmx = eval_viol(*model.eval_grid(params, gd))
            v_tot = v_tot + 300.0 * vm
            v_max_all = torch.maximum(v_max_all, vmx)

        if mode in ("M1_pin", "M3_type0"):
            _, _, _, fxx0, fxy0, fyy0, _, _ = model.eval_cached_pts(params, zero_cache)
            lm0, _ = hessian_eigs_torch(fxx0[:, 0], fxy0[:, 0], fyy0[:, 0])
            v0 = torch.relu(q_floor - lm0)
            v_tot = v_tot + 50.0 * v0 * v0
            v_max_all = torch.maximum(v_max_all, v0)

        if cur_adv_cache is not None:
            vm_a, vmx_a = eval_viol(*model.eval_cached_pts(params, cur_adv_cache))
            v_tot = v_tot + 120.0 * vm_a
            v_max_all = torch.maximum(v_max_all, vmx_a)

        reg = torch.zeros(B, device=device, dtype=torch.float32)
        for k, v in params.items():
            if k.startswith("C"):
                reg = reg + 5e-7 * (v * v).mean(dim=(1, 2))

        return (-ratio + pen_w * (v_tot + 40.0 * v_max_all * v_max_all) + 5.0 * pen_box + reg).sum()

    opt_vars = list(params.values())
    optimizer = torch.optim.Adam(opt_vars, lr=3.5e-3)

    # Stage 1: Stable clipped feasible-interior continuation
    for it in range(steps_s1):
        frac = it / max(steps_s1 - 1, 1)
        pen_w = 60.0 * (120.0 ** frac)  # 60 -> 7200
        if it == int(steps_s1 * 0.55):
            for pg in optimizer.param_groups:
                pg["lr"] = 1.2e-3
        elif it == int(steps_s1 * 0.82):
            for pg in optimizer.param_groups:
                pg["lr"] = 4.0e-4
        optimizer.zero_grad(set_to_none=True)
        loss = compute_loss(pen_w, None)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(opt_vars, 5.0)
        optimizer.step()

    # Stage 2: Adversarial active-set hardening with cached basis
    for rd in range(adv_rounds):
        with torch.no_grad():
            new_x_list, new_y_list = [], []
            for gd, dx in ((grid_fd, 2.0 * L_f / 180.0), (grid_cd, 2.0 * L_c / 120.0)):
                fg, fxg, fyg, fxxg, fxyg, fyyg, gphi2, smin2 = model.eval_grid(params, gd)
                lmin_g, lmax_g = hessian_eigs_torch(fxxg, fxyg, fyyg)
                v1 = lmax_g - lmax_ceil
                v2 = lmin_floor - lmin_g
                if mode == "M2_type1":
                    v3 = q_floor - gphi2
                else:
                    mu_rel = (fxg * fxg + fyg * fyg) / (2.0 * torch.clamp(fg, min=0.0) + 1e-6)
                    mu_eff = torch.where(fg > 1e-4, mu_rel,
                                         lmin_g if mode == "M1_pin" else torch.minimum(mu_rel, smin2))
                    v3 = q_floor - mu_eff
                ny = v1.shape[2]
                for vmap in (v1, v2, v3):
                    _, idxs = torch.topk(vmap.reshape(B, -1), k=32, dim=1)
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
                adv_x = torch.cat([adv_x, nx], dim=1)[:, -700:]
                adv_y = torch.cat([adv_y, ny_t], dim=1)[:, -700:]
            adv_cache = model.precompute_pts(adv_x, adv_y)

        lr_rd = 6e-4 / (2.0 ** rd)
        optimizer = torch.optim.Adam(opt_vars, lr=lr_rd)
        pen_w_rd = 9000.0 * (2.5 ** rd)
        for it in range(steps_s2):
            optimizer.zero_grad(set_to_none=True)
            loss = compute_loss(pen_w_rd, adv_cache)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(opt_vars, 3.0)
            optimizer.step()

    return model.export_list_np(params)


# =============================================================================
# 5. Deep Geometry & Trajectory Inspector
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

    print(f"\n--- GEOMETRY DIAGNOSTICS ({title}) ---")
    print(f"mode={d['mode']}, convex={d['convex']}, q={d['q']}, gamma={gamma:.6f}, ratio_cert={cert['ratio_cert']:.7f}")
    print(f"x0=({x0[0]:.4f}, {x0[1]:.4f}), g0_eff=({g0_eff[0]:.4f}, {g0_eff[1]:.4f}), ||g0||={gnorm:.5f}, "
          f"x1=({cert['x1_cert'][0]:.4f}, {cert['x1_cert'][1]:.4f}), x*=({cert['x_star'][0]:.4f}, {cert['x_star'][1]:.4f})")
    if d["mode"] == "M2_type1":
        print(f"Asymptotic c={d['c']:.6f} (c^2={d['c']**2:.6f})")
    else:
        print(f"Asymptotic a={d['a']:.6f}, b={d['b']:.6f}")
    print(f"Normalized f(x0)/||g0||^2 = {(cert['f0']/L_scale)/(gnorm**2):.6f} (bounds: [0.5, {0.5/d['q']:.4f}])")
    print("  s/gamma |    s    | f(x_s)/f0 | g_par/||g0|| | g_perp/||g0|| |  mu_loc  |  lmin   |  lmax")
    for frac in np.linspace(0.0, 1.0, 13):
        s = frac * gamma
        pt = x0 - s * g0_eff
        fv, fx, fy, fxx, fxy, fyy, gphi2 = eval_exported_pts_np(d, pt[0], pt[1])
        f_val = float(fv[0] - f_min) / L_scale
        g_vec = np.array([float(fx[0]), float(fy[0])]) / L_scale
        g_par = float(np.dot(g_vec, e1)) / gnorm
        g_perp = float(np.dot(g_vec, e2)) / gnorm
        lmin, lmax = hessian_eigs_numpy(fxx[0] / L_scale, fxy[0] / L_scale, fyy[0] / L_scale)
        mu_loc = (float(gphi2[0]) / L_scale) if d["mode"] == "M2_type1" else (
            float(np.dot(g_vec, g_vec)) / (2.0 * max(f_val, 1e-12))
        )
        print(f"  {frac:7.3f} | {s:7.4f} | {f_val/(cert['f0']/L_scale):9.6f} | {g_par:12.6f} | {g_perp:13.6f} | {mu_loc:8.5f} | {lmin:7.4f} | {lmax:7.4f}")

    gx = np.linspace(-d["L_f"], d["L_f"], 201)
    X, Y, f, fx, fy, fxx, fxy, fyy, gphi2 = eval_exported_grid_np(d, gx, gx)
    lmin, lmax = hessian_eigs_numpy(fxx / L_scale, fxy / L_scale, fyy / L_scale)
    mu_g = (gphi2 / L_scale) if d["mode"] == "M2_type1" else (
        ((fx / L_scale) ** 2 + (fy / L_scale) ** 2) / (2.0 * np.maximum((f - f_min) / L_scale, 1e-10))
    )
    print(f"Active-set fractions on [-{d['L_f']},{d['L_f']}]^2: "
          f"lmax>0.95: {100*np.mean(lmax>0.95):.2f}%, "
          f"lmin<-0.95: {100*np.mean(lmin<-0.95):.2f}%, "
          f"lmin<0: {100*np.mean(lmin<0):.2f}%, "
          f"mu<q+0.02: {100*np.mean(mu_g < d['q']+0.02):.2f}%")


def test_analytic_full_interval_separation():
    print("\n" + "=" * 78)
    print("PART B: EXPLICIT ANALYTIC WITNESS CHECK ON ENTIRE INTERVAL (1, 2/(1+q)]")
    print("=" * 78)
    q = 0.5
    results = []
    for gamma in [1.02, 1.05, 1.15, 1.25, 4.0 / 3.0]:
        r = 1.0 - gamma * q
        base = max(r, gamma - 1.0) ** 2
        b = 1.0
        w = min(0.25, 0.8 * (1.0 - r))
        y_L = b - 0.22 * w
        y_R = y_L + w
        a = 0.025 * w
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

        q1 = 0.75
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

        amp = 0.015 * w
        def eval_f_an(x, y):
            p0, p0x, p0xx = eval_psi0(x)
            ph, phx, phxx = eval_phi(x)
            et, ety, etyy = eval_eta(y, amp)
            return (p0 + 0.5*q*y*y - 0.5*ph*et,
                    p0x - 0.5*phx*et, q*y - 0.5*ph*ety,
                    p0xx - 0.5*phxx*et, -0.5*phx*ety, q - 0.5*ph*etyy)

        gx = np.linspace(-x_end * 1.05, x_end * 1.05, 301)
        gy = np.linspace(y_L - 0.01, y_R + 0.01, 301)
        X, Y = np.meshgrid(gx, gy, indexing="ij")
        for _ in range(25):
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
               "amp": amp, "lmax": float(np.max(lmax)), "lmin": float(np.min(lmin)),
               "min_pl_margin": float(np.min(pl_m))}
        results.append(res)
        print(f"gamma={gamma:.4f}: ratio={ratio:.10f} vs base={base:.10f} "
              f"(gain={gain:+.3e}) | lmax={res['lmax']:.8f}, lmin={res['lmin']:.6f}, "
              f"min_PL={res['min_pl_margin']:+.3e}")
    return results


# =============================================================================
# 6. Main Runner
# =============================================================================

def run_benchmark(q, gamma, device, pool, configs):
    base = max(1.0 - gamma * q, gamma - 1.0) ** 2
    print("\n" + "=" * 78)
    print(f"BENCHMARK (q={q}, gamma={gamma:.6f}) | Quadratic LB = {base:.8f}")
    print("=" * 78)

    summary = []
    best_ncvx, best_ncvx_exp = None, None
    best_cvx, best_cvx_exp = None, None

    for label, mode, convex, seed, B, s1, s2, ar in configs:
        t0 = time.time()
        exps = optimize_batched(
            mode=mode, q=q, gamma=gamma, convex=convex, B=B, seed=seed,
            steps_s1=s1, steps_s2=s2, adv_rounds=ar,
            L_c=14.0, M_c=16, L_f=4.5, M_f=30, device=device
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_opt = time.time() - t0
        certs = list(pool.map(adversarial_verify_one, [(e, gamma) for e in exps]))
        t_tot = time.time() - t0

        valid = [(c, e) for c, e in zip(certs, exps) if c["q_cert"] >= 0.96 * q]
        if valid:
            best_c, best_e = max(valid, key=lambda p: p[0]["gain"])
        else:
            best_c, best_e = max(zip(certs, exps), key=lambda p: p[0]["gain"])
        n_strict = sum(1 for c in certs if c["strict_feasible_target"])
        top3 = sorted([c["ratio_cert"] for c, _ in valid], reverse=True)[:3]
        print(f"[{label:14s}] best_cert={best_c['ratio_cert']:.7f} "
              f"(base@q_c={best_c['base_at_q_cert']:.7f}, gain={best_c['gain']:+.7f}, "
              f"+{best_c['rel_gain_pct']:.2f}%) | "
              f"L={best_c['L_eff']:.5f} [{best_c['lmin']:.4f},{best_c['lmax']:.5f}] "
              f"q_c={best_c['q_cert']:.6f} strict={n_strict}/{B} "
              f"top3={[round(v, 5) for v in top3]} (opt={t_opt:.1f}s, tot={t_tot:.1f}s)")
        sys.stdout.flush()
        summary.append({"label": label, "best": best_c, "n_strict": n_strict})
        if best_c["q_cert"] >= 0.96 * q:
            if convex:
                if best_cvx is None or best_c["gain"] > best_cvx["gain"]:
                    best_cvx, best_cvx_exp = best_c, best_e
            else:
                if best_ncvx is None or best_c["gain"] > best_ncvx["gain"]:
                    best_ncvx, best_ncvx_exp = best_c, best_e

    if best_ncvx_exp is not None:
        inspect_geometry(best_ncvx_exp, best_ncvx, gamma, title=f"BEST NCVX q={q} g={gamma:.4f}")
        fname = f"best_r2_v4_ncvx_q{int(round(q*100))}_g{int(round(gamma*1000))}.npz"
        save_dict = {k: v for k, v in best_ncvx_exp.items() if isinstance(v, np.ndarray)}
        save_dict["meta_json"] = np.array(json.dumps({
            k: v for k, v in best_ncvx_exp.items() if not isinstance(v, np.ndarray)
        }))
        np.savez(fname, **save_dict)
    if best_cvx_exp is not None:
        inspect_geometry(best_cvx_exp, best_cvx, gamma, title=f"BEST CVX q={q} g={gamma:.4f}")
        fname = f"best_r2_v4_cvx_q{int(round(q*100))}_g{int(round(gamma*1000))}.npz"
        save_dict = {k: v for k, v in best_cvx_exp.items() if isinstance(v, np.ndarray)}
        save_dict["meta_json"] = np.array(json.dumps({
            k: v for k, v in best_cvx_exp.items() if not isinstance(v, np.ndarray)
        }))
        np.savez(fname, **save_dict)

    return summary, best_ncvx, best_cvx


def main():
    t_start = time.time()
    device = select_device()
    print(f"Using device: {device}")

    configs_main = [
        ("M1_PIN_NCVX",   "M1_pin",   False, 101, 8, 2200, 400, 3),
        ("M1_PIN_CVX",    "M1_pin",   True,  201, 8, 2200, 400, 3),
        ("M2_TYPE1_NCVX", "M2_type1", False, 301, 8, 2200, 400, 3),
        ("M2_TYPE1_CVX",  "M2_type1", True,  401, 8, 1800, 350, 3),
        ("M3_TYPE0_NCVX", "M3_type0", False, 501, 8, 1800, 350, 3),
    ]
    configs_q25 = [
        ("M1_PIN_NCVX",   "M1_pin",   False, 601, 8, 2200, 400, 3),
        ("M1_PIN_CVX",    "M1_pin",   True,  701, 8, 1800, 350, 3),
        ("M2_TYPE1_NCVX", "M2_type1", False, 801, 8, 2200, 400, 3),
    ]

    with ProcessPoolExecutor(max_workers=8) as pool:
        sum_half, best_ncvx_h, best_cvx_h = run_benchmark(0.5, 4.0 / 3.0, device, pool, configs_main)
        sum_q25, best_ncvx_q, best_cvx_q = run_benchmark(0.25, 8.0 / 5.0, device, pool, configs_q25)

    an_res = test_analytic_full_interval_separation()

    out = {
        "elapsed_sec": time.time() - t_start,
        "q05_g43": sum_half,
        "q025_g85": sum_q25,
        "analytic_interval_check": an_res,
    }
    with open("r2_exp1_v4_results.json", "w") as f:
        json.dump(out, f, indent=2)

    print("\n" + "=" * 78)
    print(f"ALL DONE in {out['elapsed_sec']:.1f}s.")
    if best_ncvx_h:
        print(f"Best NCVX (0.5, 4/3):  {best_ncvx_h['mode']} cert={best_ncvx_h['ratio_cert']:.7f} "
              f"(+{best_ncvx_h['rel_gain_pct']:.2f}% over base@q_c={best_ncvx_h['base_at_q_cert']:.7f}, q_c={best_ncvx_h['q_cert']:.6f})")
    if best_cvx_h:
        print(f"Best CVX  (0.5, 4/3):  {best_cvx_h['mode']} cert={best_cvx_h['ratio_cert']:.7f} "
              f"(+{best_cvx_h['rel_gain_pct']:.2f}% over base@q_c={best_cvx_h['base_at_q_cert']:.7f}, q_c={best_cvx_h['q_cert']:.6f})")
    if best_ncvx_q:
        print(f"Best NCVX (0.25, 8/5): {best_ncvx_q['mode']} cert={best_ncvx_q['ratio_cert']:.7f} "
              f"(+{best_ncvx_q['rel_gain_pct']:.2f}% over base@q_c={best_ncvx_q['base_at_q_cert']:.7f}, q_c={best_ncvx_q['q_cert']:.6f})")
    if best_cvx_q:
        print(f"Best CVX  (0.25, 8/5): {best_cvx_q['mode']} cert={best_cvx_q['ratio_cert']:.7f} "
              f"(+{best_cvx_q['rel_gain_pct']:.2f}% over base@q_c={best_cvx_q['base_at_q_cert']:.7f}, q_c={best_cvx_q['q_cert']:.6f})")
    print("=" * 78)


if __name__ == "__main__":
    main()

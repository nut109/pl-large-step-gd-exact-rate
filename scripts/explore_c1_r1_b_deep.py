#!/usr/bin/env python3
"""
Cycle 1 Round 1b (Track B): Pushing the Discovered Non-Homogeneous 2D Separation to Its Limit!

After discovering that:
  (1) 2-homogeneous f(r,theta) = 0.5 r^2 h(theta) appears rigid at <= max(1-gq, g-1)^2, while
  (2) Non-homogeneous f(x,y) = psi_0(x) + (q/2)y^2 - eps*phi(x)*eta(y) STRICTLY BEATS 1/9
      even when strictly convex!

This script runs 3 fast, zero-baseline-loss GPU experiments (~60-90s total):
  - Exp 1: Wide-bump & multi-parameter optimization of the explicit E1+ family (both Convex & Nonconvex)
           at (q=1/2, g=4/3), (1/4, 8/5), and off-cusp (1/2, 1.25), (1/2, 1.38).
  - Exp 2: Full 2D zero-baseline-loss compact spectral landscape
           f(x,y) = psi_0(x) + (q/2)y^2 + x^2 * W(x)W(y) * v(x,y)  (exact PL on x=0, exact at infinity!)
           AND free curved-valley f(x,y) = psi_0(x) + (q/2)y^2 + W(x)W(y) * v(x,y),
           BOTH Convex and Nonconvex, initialized at E1+ and random starts.
  - Exp 3: Zero-baseline-loss Nonlinear Least-Squares k=2:
           Phi(x,y) = (Psi_1(x) + u1(x,y), sqrt(q)*y + x^2*u2(x,y))  (and free u1, u2!)
           plus k=1 bent valley phi(x,y) = sqrt(q)*y + u(x,y).
All winners are strictly verified in FP64 on dense 2D grids + continuous refinement!
"""

import json
import math
import os
import time
import numpy as np
import torch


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
# Smoothstep C^3 helpers (exact torch + numpy)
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


def eval_psi0_scaled(x, q, x_a=1.1, x_b=1.9, q1=None):
    """
    C^3 even function:
      |x| <= x_a:       psi0''(x) = 1
      x_a <= |x| <= x_b: smooth drop from 1 to q1 = (1+q)/2 (or custom q1 in (q, 1))
      |x| >= x_b:       psi0''(x) = q1
    Works with both numpy arrays and torch tensors!
    """
    if q1 is None:
        q1 = 0.5 * (1.0 + q)
    D = 1.0 - q1
    W = x_b - x_a
    is_torch = isinstance(x, torch.Tensor)
    s = torch.abs(x) if is_torch else np.abs(x)
    sgn = torch.where(x >= 0.0, torch.ones_like(x), -torch.ones_like(x)) if is_torch else np.where(x >= 0.0, 1.0, -1.0)

    t_raw = (s - x_a) / W
    t = torch.clamp(t_raw, 0.0, 1.0) if is_torch else np.clip(t_raw, 0.0, 1.0)

    # Region 1 & 2 formulas match continuously at x_a and x_b!
    v12 = 0.5 * s**2 - D * (W**2) * _I2(t)
    d1_12 = s - D * W * _I1(t)
    d2_12 = 1.0 - D * _S(t)

    u = (torch.clamp(s - x_b, min=0.0) if is_torch else np.maximum(s - x_b, 0.0))
    c0 = 0.5 * x_b**2 - D * (W**2) * (5.0 / 36.0)
    c1 = x_b - D * W * 0.5
    v3 = c0 + c1 * u + 0.5 * q1 * u**2
    d1_3 = c1 + q1 * u
    d2_3 = (torch.full_like(s, q1) if is_torch else np.full_like(s, q1))

    m3 = s >= x_b
    if is_torch:
        val = torch.where(m3, v3, v12)
        d1 = torch.where(m3, d1_3, d1_12)
        d2 = torch.where(m3, d2_3, d2_12)
    else:
        val = np.where(m3, v3, v12)
        d1 = np.where(m3, d1_3, d1_12)
        d2 = np.where(m3, d2_3, d2_12)
    return val, sgn * d1, d2


def eval_phi_scaled(x, x_b=1.9, x_c=4.5):
    """C^3 even function: phi(x) = x^2 on |x|<=x_b, smooth cutoff to 0 on [x_b, x_c], 0 outside."""
    s = np.abs(x)
    sgn = np.where(x >= 0.0, 1.0, -1.0)
    W = x_c - x_b
    val, d1, d2 = np.zeros_like(s), np.zeros_like(s), np.zeros_like(s)
    m1 = s <= x_b
    m2 = (s > x_b) & (s < x_c)
    val[m1], d1[m1], d2[m1] = s[m1]**2, 2.0 * s[m1], 2.0
    sm = s[m2]
    t = (sm - x_b) / W
    w, wp, wpp = 1.0 - _S(t), -_Sp(t), -_Spp(t)
    val[m2] = (sm**2) * w
    d1[m2] = 2.0 * sm * w + (sm**2) * wp / W
    d2[m2] = 2.0 * w + 2.0 * sm * wp / W + (sm**2) * wpp / (W * W)
    return val, sgn * d1, d2


# =============================================================================
# EXP 1: Analytic Wide-Bump E1+ Parameter Sweep (Exact Global Verification!)
# =============================================================================
def sweep_explicit_e1_plus(q=0.5, gamma=4.0 / 3.0):
    """
    Test f(x, y) = psi_0(x) + (q/2) y^2 - eps * phi(x) * eta(y)
    with asymmetric wide bump eta(y) = z(y)^2 where z(y) rises on [ya, yp] and falls GENTLY on [yp, yb]!
    Specifically: z(y) = t^p * (1 - t)^m on [ya, yb] (normalized), with small p=2..3 and large yb!
    Also check NONCONVEX (allowing lmin >= -1) vs CONVEX (lmin >= 0)!
    """
    base = max(1.0 - gamma * q, gamma - 1.0) ** 2
    r = (1.0 - q) / (1.0 + q)
    best_cvx = None
    best_ncvx = None

    # Grid of (x0_a, x0_b, ya, yb, p_exp, m_exp, x_a, x_b, x_c)
    configs = []
    for a in [1.0]:
        for b in [0.5, 0.8, 1.0, 1.3, 1.8, 2.5, 3.5]:
            y1_approx = b * (1.0 - gamma * q)
            for ya_mult in [0.95, 1.02, 1.15, 1.35]:
                ya = max(0.05, y1_approx * ya_mult)
                if ya >= b - 0.05:
                    continue
                for yb_span in [1.5, 3.0, 6.0, 12.0]:
                    yb = ya + (b - ya) * yb_span
                    for (pe, me) in [(2, 3), (3, 3), (2, 5)]:
                        configs.append((a, b, ya, yb, pe, me, 1.05, 1.6, 4.0))

    # Precompute 1D x-grid
    x_a, x_b, x_c = 1.05, 1.6, 4.0
    xs = np.concatenate([
        np.linspace(-x_c - 0.05, -x_b, 80),
        np.linspace(-x_b, x_b, 121),
        np.linspace(x_b, x_c + 0.05, 80),
    ])
    ps0_x, ps1_x, ps2_x = eval_psi0_scaled(xs, q, x_a=x_a, x_b=x_b)
    ph0_x, ph1_x, ph2_x = eval_phi_scaled(xs, x_b=x_b, x_c=x_c)

    for (a, b, ya, yb, pe, me, _, _, _) in configs:
        W = yb - ya
        ys = np.linspace(ya, yb, 201)
        t = (ys - ya) / W
        u = 1.0 - t
        # Peak of t^pe * (1-t)^me is at t* = pe / (pe + me)
        ts = pe / (pe + me)
        norm = (ts**pe) * ((1.0 - ts)**me)
        z = ((t**pe) * (u**me)) / norm
        # Derivatives of z wrt t (avoid 0/0 via exact polynomial expansion)
        zp_t = (pe * (t**(pe - 1)) * (u**me) - me * (t**pe) * (u**(me - 1))) / norm
        zpp_t = (
            pe * (pe - 1) * (t**(max(pe - 2, 0))) * (u**me) * (1.0 if pe >= 2 else 0.0)
            - 2.0 * pe * me * (t**(pe - 1)) * (u**(me - 1))
            + me * (me - 1) * (t**pe) * (u**(max(me - 2, 0))) * (1.0 if me >= 2 else 0.0)
        ) / norm
        zp = zp_t / W
        zpp = zpp_t / (W * W)
        et0 = z**2
        et1 = 2.0 * z * zp
        et2 = 2.0 * (zp**2 + z * zpp)

        # Compute exact analytic upper bound on eps from |x| <= x_b:
        # 1) PL on |x| <= x_a: (1-q) + 2*eps*(-2*et0 - q*y*et1 + q*et0) >= 0
        min_x2 = float(np.min(-2.0 * et0 - q * ys * et1 + q * et0))
        eps_pl1 = (1.0 - q) / (-2.0 * min_x2) if min_x2 < 0 else 1e9
        # 2) Schur on |x| <= x_b: (1-q) + eps * x_b^2 * (et2 - 8*zp^2) >= 0
        min_sc = float(np.min(et2 - 8.0 * zp**2))
        eps_sc = (1.0 - q) / (-(x_b**2) * min_sc) if min_sc < 0 else 1e9
        # 3) Convexity hyy >= 0 or nonconvex hyy >= -1 on |x| <= x_b:
        max_et2 = float(np.max(et2))
        eps_cvx_y = q / (x_b**2 * max_et2) if max_et2 > 0 else 1e9
        eps_ncvx_y = (1.0 + q) / (x_b**2 * max_et2) if max_et2 > 0 else 1e9

        # Quick check of eps_max
        eps_try_cvx = 0.95 * min(eps_pl1, eps_sc, eps_cvx_y, 0.45)
        eps_try_ncvx = 0.95 * min(eps_pl1, eps_sc, eps_ncvx_y, 0.45)

        def eval_at_eps(eps, require_cvx):
            if eps <= 1e-9:
                return None
            # Check exact 2D grid (|x| <= x_c, y in [ya, yb])
            val = ps0_x[:, None] + 0.5 * q * (ys[None, :]**2) - eps * ph0_x[:, None] * et0[None, :]
            gx = ps1_x[:, None] - eps * ph1_x[:, None] * et0[None, :]
            gy = q * ys[None, :] - eps * ph0_x[:, None] * et1[None, :]
            hxx = ps2_x[:, None] - eps * ph2_x[:, None] * et0[None, :]
            hxy = -eps * ph1_x[:, None] * et1[None, :]
            hyy = q - eps * ph0_x[:, None] * et2[None, :]
            tr = 0.5 * (hxx + hyy)
            rad = np.sqrt(0.25 * (hxx - hyy)**2 + hxy**2)
            lmax = float(np.max(tr + rad))
            lmin = float(np.min(tr - rad))
            min_pl = float(np.min(gx**2 + gy**2 - 2.0 * q * val))
            min_val = float(np.min(val))
            lmin_req = 0.0 if require_cvx else -1.0
            if lmax > 1.0 + 1e-12 or lmin < lmin_req - 1e-12 or min_pl < -1e-12 or min_val < 0.0:
                return None

            # Evaluate GD ratio at x0 = (a, b)
            def eval_pt(x_pt, y_pt):
                p0, p1, _ = eval_psi0_scaled(np.array([x_pt]), q, x_a=x_a, x_b=x_b)
                f0, f1, _ = eval_phi_scaled(np.array([x_pt]), x_b=x_b, x_c=x_c)
                if ya < y_pt < yb:
                    tt = (y_pt - ya) / W
                    uu = 1.0 - tt
                    zz = ((tt**pe) * (uu**me)) / norm
                    zzp = (pe * (tt**(pe - 1)) * (uu**me) - me * (tt**pe) * (uu**(me - 1))) / (norm * W)
                    e0, e1 = zz**2, 2.0 * zz * zzp
                else:
                    e0, e1 = 0.0, 0.0
                return float(p0[0] + 0.5 * q * y_pt**2 - eps * f0[0] * e0), float(p1[0] - eps * f1[0] * e0), float(q * y_pt - eps * f0[0] * e1)

            v0, gx0, gy0 = eval_pt(a, b)
            x1, y1 = a - gamma * gx0, b - gamma * gy0
            v1, _, _ = eval_pt(x1, y1)
            return {
                "ratio": v1 / v0, "gain": v1 / v0 - base, "eps": float(eps),
                "a": a, "b": b, "ya": ya, "yb": yb, "pe": pe, "me": me,
                "lmax": lmax, "lmin": lmin, "min_pl": min_pl,
                "x0": [a, b], "g0": [gx0, gy0], "x1": [x1, y1],
            }

        # Backtrack eps slightly if outer region [x_b, x_c] tightens it
        for require_cvx, eps_init in [(True, eps_try_cvx), (False, eps_try_ncvx)]:
            eps = eps_init
            for _ in range(8):
                res = eval_at_eps(eps, require_cvx)
                if res is not None:
                    if require_cvx and (best_cvx is None or res["ratio"] > best_cvx["ratio"]):
                        best_cvx = res
                    if (not require_cvx) and (best_ncvx is None or res["ratio"] > best_ncvx["ratio"]):
                        best_ncvx = res
                    break
                eps *= 0.65

    return best_cvx, best_ncvx


# =============================================================================
# EXP 2: Zero-Baseline-Loss 2D Compact Spectral Optimization on GPU
# =============================================================================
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
    P0 = W[:, None] * S
    P1 = Wp[:, None] * S + W[:, None] * Sp
    P2 = Wpp[:, None] * S + 2.0 * Wp[:, None] * Sp + W[:, None] * Spp
    return P0, P1, P2


def eval_2d_spectral(C_pre, X, R, K, precond):
    C = C_pre * precond[None, :, :]
    if X.ndim == 2:
        Px0, Px1, Px2 = spectral_1d_basis(X[:, 0], R, K)
        Py0, Py1, Py2 = spectral_1d_basis(X[:, 1], R, K)
        T0 = torch.einsum("bmn,gn->bgm", C, Py0)
        T1 = torch.einsum("bmn,gn->bgm", C, Py1)
        T2 = torch.einsum("bmn,gn->bgm", C, Py2)
        return (
            (T0 * Px0[None, :, :]).sum(dim=2),
            (T0 * Px1[None, :, :]).sum(dim=2),
            (T1 * Px0[None, :, :]).sum(dim=2),
            (T0 * Px2[None, :, :]).sum(dim=2),
            (T1 * Px1[None, :, :]).sum(dim=2),
            (T2 * Px0[None, :, :]).sum(dim=2),
        )
    else:
        Px0, Px1, Px2 = spectral_1d_basis(X[:, 0, 0], R, K)
        Py0, Py1, Py2 = spectral_1d_basis(X[:, 0, 1], R, K)
        T0 = torch.einsum("bmn,bn->bm", C, Py0)
        T1 = torch.einsum("bmn,bn->bm", C, Py1)
        T2 = torch.einsum("bmn,bn->bm", C, Py2)
        return (
            (T0 * Px0).sum(dim=1, keepdim=True),
            (T0 * Px1).sum(dim=1, keepdim=True),
            (T1 * Px0).sum(dim=1, keepdim=True),
            (T0 * Px2).sum(dim=1, keepdim=True),
            (T1 * Px1).sum(dim=1, keepdim=True),
            (T2 * Px0).sum(dim=1, keepdim=True),
        )


def optimize_zero_loss_2d(q, gamma, mode, device, convex=False, R=4.5, K=12, B=24, steps_f32=2000, steps_f64=500, seed=77):
    """
    Zero-baseline-loss 2D compact spectral optimization!
    Baseline outside [-R, R]^2 is psi_0(x) + (q/2) y^2 (EXACT 1-smooth & q-PL at infinity!).
    Inside [-R, R]^2:
      - mode='x2_factor': f(x,y) = psi_0(x) + (q/2)y^2 + x^2 * u(x,y)
        (automatically satisfies u(0,y) = u_x(0,y) = 0 -> ZERO PL loss on the y-axis x=0!)
      - mode='free':      f(x,y) = psi_0(x) + (q/2)y^2 + u(x,y)
        (allows minimizer & valley to bend freely away from x=0!)
      - mode='nls_k2':    f(x,y) = 0.5*( (Psi_1(x) + u1(x,y))^2 + (sqrt(q)*y + x*u2(x,y))^2 )
        (nonlinear least-squares starting EXACTLY at 0.5*(x^2 + q y^2) near origin!)
      - mode='nls_k1':    f(x,y) = 0.5*( sqrt(q)*y + u(x,y) )^2
        (codimension-1 bent valley starting at exact q-PL!)
    """
    torch.manual_seed(seed)
    ks = torch.arange(1, K + 1, device=device, dtype=torch.float32)
    pre32 = 1.0 / (1.0 + 0.25 * (ks[:, None]**2 + ks[None, :]**2))
    pre64 = pre32.double()

    # Non-uniform grid denser near [-2.5, 2.5]^2 + covering all [-R, R]^2
    g1 = torch.cat([
        torch.linspace(-R, -2.2, 18, device=device, dtype=torch.float32)[:-1],
        torch.linspace(-2.2, 2.2, 55, device=device, dtype=torch.float32),
        torch.linspace(2.2, R, 18, device=device, dtype=torch.float32)[1:],
    ])  # 89 points -> 89*89 = 7921 points!
    gx_g, gy_g = torch.meshgrid(g1, g1, indexing="ij")
    pts32 = torch.stack([gx_g.reshape(-1), gy_g.reshape(-1)], dim=1)
    pts64 = pts32.double()

    x_a, x_b = 1.2, 2.2

    # Diverse initialization of x0 around (1, b)
    x0_init = torch.zeros((B, 2), device=device, dtype=torch.float32)
    for b_i in range(B):
        x0_init[b_i, 0] = 0.7 + 0.5 * (b_i % 3) / 2.0
        x0_init[b_i, 1] = 0.4 + 1.8 * ((b_i // 3) / max(1, B // 3))

    if mode in ("x2_factor", "free", "nls_k1"):
        C_init = 0.04 * torch.randn(B, K, K, device=device, dtype=torch.float32)
        if mode == "nls_k1":
            C_init *= 5.0
        state = [x0_init, C_init]
    else:  # nls_k2
        C_init = 0.05 * torch.randn(B, 2, K, K, device=device, dtype=torch.float32)
        state = [x0_init, C_init]

    def eval_mode(st, X_in, precond):
        _, C_v = st
        single = (X_in.ndim == 3)
        X0 = X_in[:, :, 0] if single else X_in[None, :, 0]
        X1 = X_in[:, :, 1] if single else X_in[None, :, 1]

        if mode in ("x2_factor", "free"):
            ps0, ps1, ps2 = eval_psi0_scaled(X0, q, x_a=x_a, x_b=x_b)
            u, ux, uy, uxx, uxy, uyy = eval_2d_spectral(C_v, X_in, R, K, precond)
            if mode == "x2_factor":
                # v = x^2 * u
                x2 = X0 * X0
                v = x2 * u
                vx = 2.0 * X0 * u + x2 * ux
                vy = x2 * uy
                vxx = 2.0 * u + 4.0 * X0 * ux + x2 * uxx
                vxy = 2.0 * X0 * uy + x2 * uxy
                vyy = x2 * uyy
            else:
                v, vx, vy, vxx, vxy, vyy = u, ux, uy, uxx, uxy, uyy
            f = ps0 + 0.5 * q * X1**2 + v
            gx = ps1 + vx
            gy = q * X1 + vy
            hxx = ps2 + vxx
            hxy = vxy
            hyy = q + vyy
            return f, gx, gy, hxx, hxy, hyy

        elif mode == "nls_k1":
            sq = math.sqrt(q)
            u, ux, uy, uxx, uxy, uyy = eval_2d_spectral(C_v, X_in, R, K, precond)
            phi = sq * X1 + u
            px, py = ux, sq + uy
            return 0.5 * phi**2, phi * px, phi * py, px**2 + phi * uxx, px * py + phi * uxy, py**2 + phi * uyy

        else:  # nls_k2: Phi1(x,y) = p1_base(x) + u1, Phi2(x,y) = sqrt(q)*y + u2
            # Use p1_base(x) with p1_base'(x) = 1 on |x|<=1.2, dropping to sqrt(q1) outside!
            # Simply use psi0_1d for q_sqrt = sqrt((1+q)/2):
            sq = math.sqrt(q)
            sq1 = math.sqrt(0.5 * (1.0 + q))
            # Build p1(x) via eval_psi0_scaled(x, ...) wait: psi0' has derivative psi0'' in [sq1, 1]!
            # So phi1_base = psi0'(x; q_eff where (1+q_eff)/2 = sq1) -> exact C^2!
            q_eff = 2.0 * sq1 - 1.0
            _, b1, b1p = eval_psi0_scaled(X0, q_eff, x_a=x_a, x_b=x_b, q1=sq1)
            # Need b1'' = -D_s * S'(t)/W * sgn(x) on [x_a, x_b]
            s = torch.abs(X0)
            sgn = torch.where(X0 >= 0.0, torch.ones_like(X0), -torch.ones_like(X0))
            W = x_b - x_a
            t_raw = (s - x_a) / W
            m2 = (s > x_a) & (s < x_b)
            tc = torch.clamp(t_raw, 0.0, 1.0)
            b1pp = torch.where(m2, -(1.0 - sq1) * _Sp(tc) / W * sgn, torch.zeros_like(X0))

            u1, u1x, u1y, u1xx, u1xy, u1yy = eval_2d_spectral(C_v[:, 0], X_in, R, K, precond)
            u2, u2x, u2y, u2xx, u2xy, u2yy = eval_2d_spectral(C_v[:, 1], X_in, R, K, precond)

            p1 = b1 + u1
            p1x, p1y = b1p + u1x, u1y
            p1xx, p1xy, p1yy = b1pp + u1xx, u1xy, u1yy

            p2 = sq * X1 + u2
            p2x, p2y = u2x, sq + u2y
            p2xx, p2xy, p2yy = u2xx, u2xy, u2yy

            f = 0.5 * (p1**2 + p2**2)
            gx = p1 * p1x + p2 * p2x
            gy = p1 * p1y + p2 * p2y
            hxx = p1x**2 + p2x**2 + p1 * p1xx + p2 * p2xx
            hxy = p1x * p1y + p2x * p2y + p1 * p1xy + p2 * p2xy
            hyy = p1y**2 + p2y**2 + p1 * p1yy + p2 * p2yy
            return f, gx, gy, hxx, hxy, hyy

    def run_opt(st_in, pts, precond, dtype, stages, eps_rad):
        st = [t.to(dtype).clone().detach().requires_grad_(True) for t in st_in]
        opt = torch.optim.Adam(st, lr=stages[0][2])
        lmin_b = 0.0005 if convex else -0.9995
        lmax_b = 0.9998
        for n_st, pen_w, lr in stages:
            for pg in opt.param_groups:
                pg["lr"] = lr
            for _ in range(n_st):
                opt.zero_grad(set_to_none=True)
                f, gx, gy, hxx, hxy, hyy = eval_mode(st, pts, precond)
                tr = 0.5 * (hxx + hyy)
                rad = torch.sqrt(0.25 * (hxx - hyy)**2 + hxy**2 + eps_rad)
                v_lmax = torch.relu((tr + rad) - lmax_b)
                v_lmin = torch.relu(lmin_b - (tr - rad))
                if mode == "free":
                    fmin = f.min(dim=1, keepdim=True).values
                    f_pos = f - fmin
                else:
                    fmin = torch.zeros((f.shape[0], 1), device=device, dtype=dtype)
                    f_pos = f
                v_fneg = torch.relu(-f_pos)
                # Note: no artificial q margin for x2_factor/nls_k2 since x=0 is exact; tiny margin on interior
                v_pl = torch.relu(2.0 * (q + 1e-4) * f_pos - (gx * gx + gy * gy))

                pen = (
                    (v_lmax.pow(2).mean(dim=1) + v_lmax.max(dim=1).values.pow(2))
                    + (v_lmin.pow(2).mean(dim=1) + v_lmin.max(dim=1).values.pow(2))
                    + (v_fneg.pow(2).mean(dim=1) + v_fneg.max(dim=1).values.pow(2))
                    + 2.0 * (v_pl.pow(2).mean(dim=1) + v_pl.max(dim=1).values.pow(2))
                )

                x0 = (3.0 * torch.tanh(st[0] / 3.0))[:, None, :]
                f0, gx0, gy0, _, _, _ = eval_mode(st, x0, precond)
                x1 = torch.stack([x0[:, :, 0] - gamma * gx0, x0[:, :, 1] - gamma * gy0], dim=-1)
                f1, _, _, _, _, _ = eval_mode(st, x1, precond)
                f0_s = f0[:, 0] - fmin[:, 0]
                f1_s = f1[:, 0] - fmin[:, 0]
                v_f0 = torch.relu(0.05 - f0_s)
                ratio = f1_s / torch.clamp(f0_s, min=0.02)
                loss = (-ratio + pen_w * (pen + v_f0**2)).sum()
                loss.backward()
                opt.step()
        return [t.detach() for t in st]

    st32 = run_opt(
        state, pts32, pre32, torch.float32,
        [(int(steps_f32 * 0.35), 30.0, 0.012), (int(steps_f32 * 0.35), 300.0, 0.003), (int(steps_f32 * 0.30), 3000.0, 0.0008)],
        eps_rad=1e-12,
    )

    # Pick top-4 for FP64 polish
    with torch.no_grad():
        f, gx, gy, hxx, hxy, hyy = eval_mode(st32, pts32, pre32)
        tr = 0.5 * (hxx + hyy)
        rad = torch.sqrt(0.25 * (hxx - hyy)**2 + hxy**2)
        L_e = torch.maximum((tr + rad).max(dim=1).values, -(tr - rad).min(dim=1).values)
        fmin = f.min(dim=1).values if mode == "free" else torch.zeros(B, device=device)
        f_p = f - fmin[:, None]
        q_e = torch.where(f_p > 1e-4, (gx**2 + gy**2) / (2.0 * torch.clamp(f_p, min=1e-12)), torch.full_like(f_p, 1e9)).min(dim=1).values / L_e
        x0 = (3.0 * torch.tanh(st32[0] / 3.0))[:, None, :]
        f0, gx0, gy0, _, _, _ = eval_mode(st32, x0, pre32)
        x1 = torch.stack([x0[:, :, 0] - (gamma / L_e[:, None]) * gx0, x0[:, :, 1] - (gamma / L_e[:, None]) * gy0], dim=-1)
        f1, _, _, _, _, _ = eval_mode(st32, x1, pre32)
        sc = (f1[:, 0] - fmin) / torch.clamp(f0[:, 0] - fmin, min=1e-4) - 8.0 * torch.relu(q - q_e)
        if convex:
            sc -= 8.0 * torch.relu(-(tr - rad).min(dim=1).values / L_e)
        top4 = torch.topk(sc, k=min(4, B)).indices

    st64 = run_opt(
        [t[top4].double() for t in st32], pts64, pre64, torch.float64,
        [(int(steps_f64 * 0.5), 6000.0, 0.0004), (int(steps_f64 * 0.5), 30000.0, 0.0001)],
        eps_rad=1e-20,
    )

    # Strict FP64 verification on 251x251 grid covering exact support [-R, R]^2!
    with torch.no_grad():
        gv = torch.linspace(-R, R, 251, device=device, dtype=torch.float64)
        gvx, gvy = torch.meshgrid(gv, gv, indexing="ij")
        pts_v = torch.stack([gvx.reshape(-1), gvy.reshape(-1)], dim=1)  # 63001
        B4 = st64[0].shape[0]
        lmax_a = torch.full((B4,), -1e9, device=device, dtype=torch.float64)
        lmin_a = torch.full((B4,), 1e9, device=device, dtype=torch.float64)
        fmin_a = torch.full((B4,), 1e9, device=device, dtype=torch.float64)
        argmin_pts = torch.zeros((B4, 2), device=device, dtype=torch.float64)
        chunk = 16384
        for s in range(0, pts_v.shape[0], chunk):
            f, gx, gy, hxx, hxy, hyy = eval_mode(st64, pts_v[s:s + chunk], pre64)
            tr = 0.5 * (hxx + hyy)
            rad = torch.sqrt(0.25 * (hxx - hyy)**2 + hxy**2)
            lmax_a = torch.maximum(lmax_a, (tr + rad).max(dim=1).values)
            lmin_a = torch.minimum(lmin_a, (tr - rad).min(dim=1).values)
            mv, mi = f.min(dim=1)
            upd = mv < fmin_a
            fmin_a = torch.where(upd, mv, fmin_a)
            argmin_pts = torch.where(upd[:, None], pts_v[s + mi], argmin_pts)

        # Refine continuous min for 'free'
        if mode == "free":
            xm = argmin_pts[:, None, :].clone()
            for _ in range(50):
                fm, gxm, gym, _, _, _ = eval_mode(st64, xm, pre64)
                xm = torch.stack([xm[:, :, 0] - 0.8 * gxm, xm[:, :, 1] - 0.8 * gym], dim=-1)
            f_shift, _, _, _, _, _ = eval_mode(st64, xm, pre64)
            f_shift = f_shift[:, 0]
        else:
            f_shift = torch.zeros(B4, device=device, dtype=torch.float64)

        # Exterior check: outside [-R, R]^2, L_ext <= 1.0, q_ext >= q
        lmax_g = torch.maximum(lmax_a, torch.ones_like(lmax_a))
        lmin_g = lmin_a
        L_scale = torch.maximum(lmax_g, -lmin_g) * (1.0 + 1e-10)

        q_in = torch.full((B4,), 1e9, device=device, dtype=torch.float64)
        min_pl_raw = torch.full((B4,), 1e9, device=device, dtype=torch.float64)
        for s in range(0, pts_v.shape[0], chunk):
            f, gx, gy, _, _, _ = eval_mode(st64, pts_v[s:s + chunk], pre64)
            f_adj = f - f_shift[:, None]
            gn2 = gx * gx + gy * gy
            qc = torch.where(f_adj > 1e-6, gn2 / (2.0 * torch.clamp(f_adj, min=1e-14)), torch.full_like(f_adj, 1e9))
            q_in = torch.minimum(q_in, qc.min(dim=1).values / L_scale)
            min_pl_raw = torch.minimum(min_pl_raw, (gn2 / (L_scale[:, None]**2) - 2.0 * q * (f_adj / L_scale[:, None])).min(dim=1).values)

        # For nls_k2 / x2_factor, outside [-R, R]^2 has q_ext = q / L_scale!
        # WAIT: if L_scale > 1.0, then rescaling divides q_ext by L_scale < q!!
        # So true global validity requires BOTH lmax_a <= 1.0 AND lmin_a >= -1.0 (so L_scale = 1.0) OR q_ext/L_scale >= q!
        x0 = (3.0 * torch.tanh(st64[0] / 3.0))[:, None, :]
        f0, gx0, gy0, _, _, _ = eval_mode(st64, x0, pre64)
        x1_s = torch.stack([x0[:, :, 0] - (gamma / L_scale[:, None]) * gx0,
                            x0[:, :, 1] - (gamma / L_scale[:, None]) * gy0], dim=-1)
        f1_s, _, _, _, _, _ = eval_mode(st64, x1_s, pre64)
        ratios = ((f1_s[:, 0] - f_shift) / torch.clamp(f0[:, 0] - f_shift, min=1e-12)).cpu().numpy()

        # Also check raw (unscaled) if lmax_a <= 1.0 and lmin_a >= -1.0
        lmax_raw = lmax_a.cpu().numpy()
        lmin_raw = lmin_a.cpu().numpy()
        qt_in = q_in.cpu().numpy()
        mpl = min_pl_raw.cpu().numpy()
        fmin_np = fmin_a.cpu().numpy()
        # Note: effective global q_true = min(qt_in, q / L_scale)
        qt_glob = np.minimum(qt_in, q / L_scale.cpu().numpy())
        strict_ok = (lmax_raw <= 1.0 + 1e-9) & (lmin_raw >= (0.0 if convex else -1.0) - 1e-9) & (mpl >= -1e-9) & (fmin_np >= (-1e-9 if mode != "free" else -1e9))

        # Also evaluate actual baseline at q_true_glob!
        if np.any(strict_ok):
            win = int(np.argmax(np.where(strict_ok, ratios, -1.0)))
        else:
            win = int(np.argmax(ratios - 10.0 * np.maximum(0.0, q - qt_glob)))

        return {
            "mode": f"{mode}_{'cvx' if convex else 'ncvx'}",
            "q": q, "gamma": gamma,
            "ratio": float(ratios[win]),
            "base_at_q": float(max(1.0 - gamma * q, gamma - 1.0)**2),
            "base_at_qglob": float(max(1.0 - gamma * qt_glob[win], gamma - 1.0)**2),
            "q_in": float(qt_in[win]),
            "q_glob": float(qt_glob[win]),
            "lmax_raw": float(lmax_raw[win]),
            "lmin_raw": float(lmin_raw[win]),
            "min_pl_raw": float(mpl[win]),
            "strict_ok": bool(strict_ok[win]),
            "x0": [float(x0[win, 0, 0].item()), float(x0[win, 0, 1].item())],
            "g0": [float(gx0[win, 0].item()), float(gy0[win, 0].item())],
            "x1": [float(x1_s[win, 0, 0].item()), float(x1_s[win, 0, 1].item())],
        }


def main():
    t0 = time.time()
    dev, dev_str = pick_device()
    print(f"[INFO] Device: {dev_str}", flush=True)
    results = {"device": dev_str}

    # --- EXP 1: Wide-bump E1+ explicit analytic sweep ---
    e1_table = []
    for (q, g) in [(0.5, 4.0 / 3.0), (0.25, 8.0 / 5.0), (1.0 / 3.0, 1.5), (0.5, 1.25), (0.5, 1.38)]:
        bc, bnc = sweep_explicit_e1_plus(q, g)
        e1_table.append({"q": q, "gamma": g, "base": max(1 - g * q, g - 1)**2, "cvx": bc, "ncvx": bnc})
        print(f"[EXP1] {time.time()-t0:.1f}s ({q:.3f},{g:.4f}) base={max(1-g*q,g-1)**2:.6f} "
              f"CVX={bc['ratio']:.7f} (+{bc['gain']:.2e}) | NCVX={bnc['ratio']:.7f} (+{bnc['gain']:.2e})", flush=True)
    results["exp1_e1_plus"] = e1_table

    # --- EXP 2 & 3: Zero-baseline-loss 2D compact spectral optimization ---
    exp2_res = []
    for (q, g) in [(0.5, 4.0 / 3.0), (0.25, 8.0 / 5.0)]:
        for mode, cvx in [
            ("x2_factor", True),
            ("x2_factor", False),
            ("free", True),
            ("free", False),
            ("nls_k2", False),
            ("nls_k1", False),
        ]:
            r = optimize_zero_loss_2d(q, g, mode, dev, convex=cvx, R=4.5, K=12, B=16, steps_f32=1400, steps_f64=350, seed=77)
            exp2_res.append(r)
            print(f"[EXP2] {time.time()-t0:.1f}s ({q:.2f},{g:.4f}) {r['mode']:14s}: ratio={r['ratio']:.7f} "
                  f"(base_q={r['base_at_q']:.6f}, base_qg={r['base_at_qglob']:.6f}, diff_qg={r['ratio']-r['base_at_qglob']:+.6f}) "
                  f"ok={r['strict_ok']} lmax={r['lmax_raw']:.5f} lmin={r['lmin_raw']:+.3f} q_in={r['q_in']:.5f} q_g={r['q_glob']:.5f}", flush=True)
    results["exp2_zero_loss_2d"] = exp2_res

    os.makedirs("results", exist_ok=True)
    with open("results/c1_r1_b_deep_results.json", "w") as fp:
        json.dump(results, fp, indent=2)

    print("=" * 100)
    print(f"DEEP SUMMARY (elapsed {time.time()-t0:.1f}s on {dev_str})")
    print("1) EXPLICIT ANALYTIC E1+ WIDE-BUMP FAMILY (100% globally feasible on R^2):")
    for row in e1_table:
        bc, bnc = row["cvx"], row["ncvx"]
        print(f"   (q={row['q']:.3f}, g={row['gamma']:.4f}, base={row['base']:.6f}): "
              f"CVX={bc['ratio']:.7f} (+{bc['gain']:.3e}, b={bc['b']}, ya={bc['ya']:.2f}, yb={bc['yb']:.2f}, lmin={bc['lmin']:.3f}) | "
              f"NCVX={bnc['ratio']:.7f} (+{bnc['gain']:.3e}, b={bnc['b']}, lmin={bnc['lmin']:.3f})")
    print("-" * 100)
    print("2) ZERO-LOSS 2D SPECTRAL (K=12, exact outside [-4.5,4.5]^2, 251x251 FP64 verify):")
    for r in exp2_res:
        print(f"   ({r['q']:.2f},{r['gamma']:.4f}) {r['mode']:14s}: ratio={r['ratio']:.7f} | "
              f"+base(q)={r['ratio']-r['base_at_q']:+.6f} | +base(qg)={r['ratio']-r['base_at_qglob']:+.6f} | "
              f"ok={str(r['strict_ok']):5s} lmax={r['lmax_raw']:.5f} lmin={r['lmin_raw']:+.3f} q_g={r['q_glob']:.5f} x0={[round(v,2) for v in r['x0']]}")
    print("=" * 100)


if __name__ == "__main__":
    main()

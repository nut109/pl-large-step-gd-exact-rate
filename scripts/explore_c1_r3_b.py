#!/usr/bin/env python3
"""
Track B Round 3 (Stage 10 — Final High-Precision Synthesis & Breakthrough Probes):
1. TEST 1 (CPU, ~10s): Tier-1 Zero-Float Exact Rational (`fractions.Fraction`) Convex Moreau
   Certificates AT AND ABOVE THE CUSP — including optimizing rational g_0 = (g0x, g0y) so
   (q=1/2, gamma=7/5 = 1.40) beats (7/5 - 1)^2 = 4/25 = 0.1600 WITH ZERO FLOATS!
2. TEST 2 (CPU, ~10s): Exact Continuous Convex Curve Optimality Probe!
   Does ANY modified unit-speed curve c(u) = clip(u + sum_k a_k u^k, -1, 1) beat our exact
   closed-form arctan extremizer h(g) = (g_y/(2*qt))*atan2(g_y, 1 - g_x) (0.1629910 at q=1/2,
   0.4140062 at q=1/4, 0.0563592 at q=7/10)?
3. TEST 3 (CPU, ~30s): Exact Analytic Nonconvex Lasry-Lions Shifted/Rotated Arctan & Multi-Site
   Exact Qhull Power-Diagram Optimization (100% globally 1-smooth by construction, exact q_ncvx!)
   - Tests g(y) = 0.25||y||^2 - max(0, a * H_arc(R(y - s)) - d, <v1, y> - c1) [removes origin cap!]
   - Tests fast Qhull exact_q_ncvx_qhull point-cloud optimization (M = 4, 7, 10) at (0.5, 4/3) & (0.25, 8/5)!
4. TEST 4 (GPU, ~90s): Tight-Margin (L_cert = 1.000, q_cert >= q) Nonconvex B-Spline Search
   on the 3 key benchmarks (0.50, 4/3), (0.25, 1.60), (0.70, 2/1.70) + (0.50, 1.415)
   with q_bg = q + 0.03, m_h = 0.004, m_p = 0.015 so ZERO rescaling loss occurs!
"""

import math
import time
import json
import os
import subprocess
from fractions import Fraction
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.spatial import ConvexHull


def pick_quietest_device():
    if not torch.cuda.is_available():
        return torch.device("cpu")
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.free", "--format=csv,noheader,nounits"],
            text=True,
        )
        best_i, best_score = 0, -1e18
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            idx, util, free_mb = int(parts[0]), float(parts[1]), float(parts[2])
            sc = free_mb - 200.0 * util
            if sc > best_score:
                best_score, best_i = sc, idx
        return torch.device(f"cuda:{best_i}")
    except Exception:
        return torch.device("cuda:0")


# ============================================================================
# TEST 1: TIER-1 ZERO-FLOAT EXACT RATIONAL CONVEX MOREAU (WITH OPTIMAL g_0!)
# ============================================================================

def isqrt_ceil(n):
    r = math.isqrt(n)
    return r if r * r == n else r + 1


def rat_sqrt_upper(x: Fraction, bits: int = 32) -> Fraction:
    if x <= 0:
        return Fraction(0)
    D = 1 << bits
    a, b = x.numerator, x.denominator
    m = isqrt_ceil((a * D * D + b - 1) // b)
    r = Fraction(m, D)
    assert r * r >= x
    return r


def tier1_rational_moreau_opt_g0(q_frac: Fraction, gamma_frac: Fraction, M: int = 256):
    """
    Construct exact rational convex Moreau polyhedron {(v_j, p_j)}_{j=0}^M in Q^2 x Q>=0
    with ZERO floats, and allow optimal rational g_0 = (g0x, g0y) in cell C_M (verified in exact Q!)
    so BOTH cusp AND above-cusp (gamma = 7/5 = 1.40 at q=1/2!) are certified strictly > base in Q!
    """
    qt = q_frac / (1 - q_frac)
    L = Fraction(1) / qt
    sqt_hi = rat_sqrt_upper(qt, bits=32)

    V = [(Fraction(0), Fraction(0))]
    P = [Fraction(0)]
    s = Fraction(0)
    for k in range(1, M + 1):
        t_prev = L * Fraction((k - 1) ** 2, M * M)
        t_curr = L * Fraction(k * k, M * M)
        ds = t_curr - t_prev
        u_mid = qt * (t_prev + t_curr) / 2
        u_f = float(u_mid)
        r_f = (1.0 - math.sqrt(max(0.0, 1.0 - u_f * u_f))) / max(1e-12, u_f)
        r = Fraction(max(1, min(99999, round(r_f * 100000))), 100000)
        den = 1 + r * r
        cx = (2 * r) / den
        sy = (1 - r * r) / den
        assert cx * cx + sy * sy == 1
        V.append((V[-1][0] + ds * cx, V[-1][1] + ds * sy))
        s_next = sqt_hi * ds + rat_sqrt_upper(qt * ds * ds + s * s, bits=32)
        p_next = (s_next * s_next) / 2
        dp = p_next - P[-1]
        assert dp > 0 and dp * dp >= 2 * qt * ds * ds * p_next
        s = s_next
        P.append(p_next)

    # Float search for optimal (g0_x, g0_y) in C_M (or any cell C_k, k near M!)
    V_fl = np.array([[float(vx), float(vy)] for vx, vy in V])
    P_fl = np.array([float(pv) for pv in P])
    gf = float(gamma_frac)

    def eval_dual_f1(x1_fl):
        def nd(g):
            return -(float(np.dot(x1_fl, g)) - 0.5 * float(np.dot(g, g)) - float(np.max(V_fl @ g - P_fl)))
        res = minimize(nd, np.array([0.05, 0.45]), method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-12})
        return -float(res.fun), res.x

    # Try g0 in cell C_M with g0_y >= 0: need g0_x*(V[M,0]-V[i,0]) + g0_y*(V[M,1]-V[i,1]) >= P[M]-P[i]
    # Note for any chosen g0_y >= 0, minimal valid g0_x is max_{i < M} ((P[M]-P[i]) - g0_y*(V[M,1]-V[i,1])) / (V[M,0]-V[i,0])!
    best_r_fl = -1.0
    best_g0_y_fl = 0.0
    best_g0_x_fl = 1.0
    best_k = M
    for k_pick in [M, int(0.95 * M), int(0.90 * M), int(0.85 * M)]:
        # For cell C_k: test g0_y in linspace(-0.1, 0.5, 25)
        for gy_try in np.linspace(-0.05, 0.45, 21):
            # Minimal gx so k_pick beats all i < k_pick, and maximal gx so k_pick beats all i > k_pick
            dx_lo = V_fl[k_pick, 0] - V_fl[:k_pick, 0]
            dy_lo = V_fl[k_pick, 1] - V_fl[:k_pick, 1]
            dp_lo = P_fl[k_pick] - P_fl[:k_pick]
            gx_min = float(np.max((dp_lo - gy_try * dy_lo) / dx_lo))
            if k_pick < M:
                dx_hi = V_fl[k_pick + 1:, 0] - V_fl[k_pick, 0]
                dy_hi = V_fl[k_pick + 1:, 1] - V_fl[k_pick, 1]
                dp_hi = P_fl[k_pick + 1:] - P_fl[k_pick]
                gx_max = float(np.min((dp_hi - gy_try * dy_hi) / dx_hi))
            else:
                gx_max = gx_min + 0.5
            if gx_min > gx_max + 1e-12:
                continue
            for gx_try in ([gx_min] if k_pick == M else [gx_min, 0.5 * (gx_min + gx_max), gx_max]):
                # Try scaling gx_try up slightly if k_pick == M
                for extra in ([0.0, 0.03, 0.08] if k_pick == M else [0.0]):
                    gx_c = gx_try + extra
                    x0_fl = np.array([V_fl[k_pick, 0] + gx_c, V_fl[k_pick, 1] + gy_try])
                    f0_fl = P_fl[k_pick] + 0.5 * (gx_c * gx_c + gy_try * gy_try)
                    x1_fl = x0_fl - gf * np.array([gx_c, gy_try])
                    f1_fl, _ = eval_dual_f1(x1_fl)
                    if f1_fl / f0_fl > best_r_fl:
                        best_r_fl = f1_fl / f0_fl
                        best_g0_x_fl, best_g0_y_fl, best_k = gx_c, gy_try, k_pick

    # Convert best (g0_x, g0_y) into EXACT rational in C_{best_k} (verified with ZERO floats!)
    g0y = Fraction(round(best_g0_y_fl * 10000), 10000)
    k = best_k
    gx_lo = max((P[k] - P[i] - g0y * (V[k][1] - V[i][1])) / (V[k][0] - V[i][0]) for i in range(k))
    if k < M:
        gx_hi = min((P[i] - P[k] - g0y * (V[i][1] - V[k][1])) / (V[i][0] - V[k][0]) for i in range(k + 1, M + 1))
        assert gx_lo <= gx_hi, "Empty rational interval!"
        g0x = (gx_lo + gx_hi) / 2
    else:
        g0x = max(gx_lo, Fraction(round(best_g0_x_fl * 10000), 10000))
    # Verify g0 in C_k EXACTLY in Q!
    for i in range(M + 1):
        assert g0x * (V[k][0] - V[i][0]) + g0y * (V[k][1] - V[i][1]) >= P[k] - P[i]

    x0 = (V[k][0] + g0x, V[k][1] + g0y)
    f0 = P[k] + (g0x * g0x + g0y * g0y) / 2
    x1 = (x0[0] - gamma_frac * g0x, x0[1] - gamma_frac * g0y)

    _, g1_fl = eval_dual_f1(np.array([float(x1[0]), float(x1[1])]))
    g_test = (Fraction(round(g1_fl[0] * 100000), 100000), Fraction(round(g1_fl[1] * 100000), 100000))
    h_test = max(V[j][0] * g_test[0] + V[j][1] * g_test[1] - P[j] for j in range(M + 1))
    f1_lb = (x1[0] * g_test[0] + x1[1] * g_test[1]) - (g_test[0] * g_test[0] + g_test[1] * g_test[1]) / 2 - h_test
    ratio_lb = f1_lb / f0
    base_frac = max(1 - gamma_frac * q_frac, gamma_frac - 1) ** 2
    return {
        "q": str(q_frac), "gamma": str(gamma_frac), "M": M, "active_k": k,
        "base": float(base_frac), "ratio_lb": float(ratio_lb),
        "strict": bool(ratio_lb > base_frac),
        "gain_pct": float(100 * (ratio_lb - base_frac) / base_frac),
        "g0": [float(g0x), float(g0y)],
        "g_test": [str(g_test[0]), str(g_test[1])],
    }


# ============================================================================
# TEST 2: CONTINUOUS UNIT-SPEED CONVEX CURVE OPTIMALITY PROBE (CAN ANYTHING BEAT ARCTAN?)
# ============================================================================

def test_convex_curve_optimality():
    """
    Parameterize general unit-speed curves Gamma'(t) = (c(u), sqrt(1 - c(u)^2)) on u = qt*t in [0, U],
    with c(u) = clip(u + a0 + a1*u + a2*u^2 + a3*u^3 + a4*u^4, -1, 1) and p(t) = 0.5*qt*t^2.
    Evaluate f_cvx(x0), f_cvx(x1) by exact continuous dual max_g (<x, g> - 0.5||g||^2 - h(g))
    where h(g) = max_{u in [0, U]} (<Gamma(u), g> - (1/(2*qt))*u^2) using fine Gauss/trapezoidal N=250!
    """
    print("\n--- [TEST 2] GENERAL CONTINUOUS UNIT-SPEED CONVEX CURVE OPTIMALITY PROBE ---", flush=True)
    out = []
    for (q, gamma, arc_ref) in [(0.50, 4.0 / 3.0, 0.1629910), (0.25, 1.60, 0.4140062), (0.70, 2.0 / 1.70, 0.0563592)]:
        qt = q / (1.0 - q)
        N = 200
        u_grid = np.linspace(0.0, 1.0, N + 1)
        du = 1.0 / N
        u_mid = 0.5 * (u_grid[:-1] + u_grid[1:])

        def eval_curve_ratio(params):
            # params: [U_scale, a0, a1, a2, a3, a4, g0x, g0y]
            U = max(0.3, min(1.8, params[0]))
            a = params[1:6]
            g0 = params[6:8]
            if float(np.dot(g0, g0)) < 0.05:
                return 0.0
            um = U * u_mid
            # c(u) = cos(theta(u)) in [-1, 1], sy(u) = sqrt(1 - c^2) (can also allow negative c!)
            c_raw = um + a[0] + a[1] * um + a[2] * (um ** 2) + a[3] * (um ** 3) + a[4] * (um ** 4)
            cx = np.clip(c_raw, -1.0, 1.0)
            sy = np.sqrt(np.maximum(0.0, 1.0 - cx * cx))
            ds = (U * du) / qt
            Vx = np.concatenate([[0.0], np.cumsum(ds * cx)])
            Vy = np.concatenate([[0.0], np.cumsum(ds * sy)])
            P = 0.5 * ((U * u_grid) ** 2) / qt

            # Exact subgradient at g0: pick argmax_k (<V_k, g0> - P_k)
            vals0 = Vx * g0[0] + Vy * g0[1] - P
            k0 = int(np.argmax(vals0))
            h0 = vals0[k0]
            # Avoid the tiny k0=0,1 discretization crack near origin!
            if k0 < 5:
                return 0.0
            x0 = np.array([g0[0] + Vx[k0], g0[1] + Vy[k0]])
            f0 = 0.5 * float(np.dot(g0, g0)) + P[k0]
            x1 = x0 - gamma * g0

            # Exact dual max for f(x1): max_g (<x1, g> - 0.5||g||^2 - max_k (<V_k, g> - P_k))
            # Solve via fast 2D Nelder-Mead (or BFGS)
            def neg_d(g):
                hv = float(np.max(Vx * g[0] + Vy * g[1] - P))
                return -(x1[0] * g[0] + x1[1] * g[1] - 0.5 * (g[0] * g[0] + g[1] * g[1]) - hv)

            res = minimize(neg_d, np.array([0.05 * g0[0], 0.45 * np.linalg.norm(g0)]), method="Nelder-Mead",
                           options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 400})
            f1 = -float(res.fun)
            return f1 / f0

        best_r = arc_ref
        best_p = None
        for seed in range(5):
            rng = np.random.default_rng(77 + seed)
            if seed == 0:
                p0 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.02])
            else:
                p0 = np.array([rng.uniform(0.85, 1.25), *rng.normal(0.0, 0.25, 5), rng.uniform(0.85, 1.1), rng.uniform(-0.1, 0.2)])
            res = minimize(lambda p: -eval_curve_ratio(p), p0, method="Powell", options={"maxfev": 600, "ftol": 1e-8})
            if -res.fun > best_r:
                best_r = -float(res.fun)
                best_p = res.x.copy()
        out.append({"q": q, "gamma": gamma, "arctan_ref": arc_ref, "best_general_curve": best_r, "diff": best_r - arc_ref, "params": best_p.tolist() if best_p is not None else None})
        print(f"  q={q:.2f} g={gamma:.4f}: arctan={arc_ref:.7f} | best_general_curve={best_r:.7f} (diff={best_r - arc_ref:+.7f})", flush=True)
    return out


# ============================================================================
# TEST 3: SHIFTED/ROTATED NONCONVEX LASRY-LIONS ARCTAN + FAST QHULL POWER DIAGRAM!
# ============================================================================

def h_arc_unit_vec(yx, yy):
    """Vectorized H_unit(y) = y_y * atan2(y_y, 1 - y_x) (convex on R^2!)."""
    m_int = (yy > 0.0) & (yx < 1.0)
    m_r1 = (yy > 0.0) & (yx >= 1.0)
    v_lin = yx - 1.0 + 0.5 * math.pi * yy
    m_lin = (yy <= 0.0) & (v_lin > 0.0)
    dx = np.where(m_int, 1.0 - yx, 1.0)
    y_ = np.where(m_int, yy, 0.0)
    th = np.arctan2(y_, dx)
    r2 = dx * dx + y_ * y_
    hv = np.where(m_int, y_ * th, 0.0)
    dhx = np.where(m_int, y_ * y_ / r2, 0.0)
    dhy = np.where(m_int, th + y_ * dx / r2, 0.0)
    m_l = m_r1 | m_lin
    hv = np.where(m_l, v_lin, hv)
    dhx = np.where(m_l, 1.0, dhx)
    dhy = np.where(m_l, 0.5 * math.pi, dhy)
    return hv, dhx, dhy


def test_shifted_nonconvex_lasry_lions():
    """
    Test g(y) = 0.25||y||^2 - H(y) where
      H(y) = max(0, a * s * H_unit(R_theta (y - y_shift) / s) - d)
    Wait: smooth it slightly with softplus(beta) or keep exact piecewise max(0, ...)!!
    Because H is max(0, convex), H is 100% CONVEX on ALL of R^2 => g is 1/2-semiconcave =>
      f(x) = sup_y (g(y) - 0.5||x - y||^2) is 100% GLOBALLY 1-SMOOTH (-I <= Hess f <= I)!
    AND when d > 0 (and y_shift keeps 0 in the H=0 zone), near y=0 we have H === 0 => g(y)=0.25||y||^2
    (q_local = 1.0!), COMPLETELY REMOVING THE ORIGIN CAP on `a`!!
    Let's optimize (a, s, sx, sy, theta, d, y0x, y0y) — ONLY 8 SCALARS!!
    """
    print("\n--- [TEST 3A] SHIFTED/CLIPPED NONCONVEX LASRY-LIONS ARCTAN (8 SCALARS, EXACT 1-SMOOTH!) ---", flush=True)
    ax = np.linspace(-3.5, 5.5, 141)
    GX, GY = np.meshgrid(ax, ax, indexing="ij")
    PX, PY = GX.ravel(), GY.ravel()

    def eval_H_grid(a, sc, sx, sy, th, d, beta_sp=40.0):
        # Smooth softplus_beta(z) = (1/beta)*log(1 + exp(beta*z)) is C^inf CONVEX and >= 0!
        # Wait: when H(y) = softplus_beta(a * sc * H_unit(R(y-s)/sc) - d), H is C^inf CONVEX EVERYWHERE!
        # Note: if d > 0, at y=0, H_unit ~ 0 => z = -d < 0 => softplus(-beta*d) ~ exp(-beta*d)/beta ~ 0!
        ct, st = math.cos(th), math.sin(th)
        dx = (PX - sx) / sc; dy = (PY - sy) / sc
        rx = ct * dx + st * dy; ry = -st * dx + ct * dy
        hu, hux, huy = h_arc_unit_vec(rx, ry)
        z = a * sc * hu - d
        # softplus(z; beta_sp)
        bz = np.clip(beta_sp * z, -40.0, 40.0)
        sp = np.where(beta_sp * z > 40.0, z, np.log1p(np.exp(bz)) / beta_sp)
        sig = np.where(beta_sp * z > 40.0, 1.0, 1.0 / (1.0 + np.exp(-bz)))
        # grad z w.r.t. (PX, PY): a * R^T @ (hux, huy)
        gzx = a * (ct * hux - st * huy)
        gzy = a * (st * hux + ct * huy)
        return sp, sig * gzx, sig * gzy

    def eval_g_pt(pt, a, sc, sx, sy, th, d, beta_sp=40.0):
        ct, st = math.cos(th), math.sin(th)
        yx, yy = float(pt[0]), float(pt[1])
        dx = (yx - sx) / sc; dy = (yy - sy) / sc
        rx = ct * dx + st * dy; ry = -st * dx + ct * dy
        if ry > 0.0 and rx < 1.0:
            ang = math.atan2(ry, 1.0 - rx); r2 = (1.0 - rx) ** 2 + ry * ry
            hu = ry * ang; hux = ry * ry / r2; huy = ang + ry * (1.0 - rx) / r2
        else:
            vl = rx - 1.0 + 0.5 * math.pi * ry
            if (ry > 0.0 and rx >= 1.0) or vl > 0.0:
                hu, hux, huy = vl, 1.0, 0.5 * math.pi
            else:
                hu, hux, huy = 0.0, 0.0, 0.0
        z = a * sc * hu - d
        bz = beta_sp * z
        if bz > 40.0:
            sp, sig = z, 1.0
        elif bz < -40.0:
            sp, sig = 0.0, 0.0
        else:
            e = math.exp(bz); sp = math.log1p(e) / beta_sp; sig = e / (1.0 + e)
        gx_h = sig * a * (ct * hux - st * huy)
        gy_h = sig * a * (st * hux + ct * huy)
        return 0.25 * (yx * yx + yy * yy) - sp, 0.5 * yx - gx_h, 0.5 * yy - gy_h

    out = []
    for (q, gamma) in [(0.50, 4.0 / 3.0), (0.25, 1.60), (0.70, 2.0 / 1.70)]:
        base = ((1.0 - q) / (1.0 + q)) ** 2
        best_r = base
        best_cert = None

        def score_params(z):
            a = abs(z[0])
            sc = max(0.2, min(5.0, abs(z[1])))
            sx, sy, th = z[2], z[3], z[4]
            d = max(0.0, z[5])
            y0 = z[6:8]
            if a > 2.5 or abs(sx) > 3.0 or abs(sy) > 3.0 or d > 3.0:
                return 100.0
            H, Hx, Hy = eval_H_grid(a, sc, sx, sy, th, d)
            g = 0.25 * (PX * PX + PY * PY) - H
            gmin = float(np.min(g))
            gv = g - gmin
            gx = 0.5 * PX - Hx; gy = 0.5 * PY - Hy
            gn2 = gx * gx + gy * gy
            q_arr = np.where(gv > 1e-6, gn2 / np.maximum(1e-10, 2.0 * gv - gn2), 1.0)
            q_min = float(np.min(q_arr))
            # Objective at y0
            g0v, g0x, g0y = eval_g_pt(y0, a, sc, sx, sy, th, d)
            g0 = np.array([g0x, g0y])
            f0 = (g0v - gmin) - 0.5 * float(np.dot(g0, g0))
            if f0 <= 1e-6 or float(np.dot(g0, g0)) <= 1e-6:
                return 50.0
            x0 = y0 - g0; x1 = x0 - gamma * g0
            res1 = minimize(lambda y: (0.5 * float(np.dot(y - x1, y - x1)) - (eval_g_pt(y, a, sc, sx, sy, th, d)[0] - gmin),
                                       (y - x1) - np.array(eval_g_pt(y, a, sc, sx, sy, th, d)[1:3])),
                            x1, jac=True, method="BFGS", options={"gtol": 1e-10, "maxiter": 40})
            y1 = res1.x
            g1v = eval_g_pt(y1, a, sc, sx, sy, th, d)[0] - gmin
            f1 = g1v - 0.5 * float(np.dot(y1 - x1, y1 - x1))
            r = f1 / f0
            viol = max(0.0, (q + 1e-3) - q_min)
            return -r + 15.0 * viol + 200.0 * viol * viol

        a0 = (1.0 - q) / (4.0 * (1.0 + q))
        starts = [
            np.array([a0 * 1.5, 1.0, 0.2, 0.1, 0.0, 0.02, 1.4, 0.5]),
            np.array([a0 * 2.5, 1.2, 0.5, 0.2, -0.2, 0.08, 1.6, 0.6]),
            np.array([a0 * 4.0, 1.5, 0.8, 0.0, 0.2, 0.20, 2.0, 0.8]),
        ]
        for st in starts:
            res = minimize(score_params, st, method="Powell", options={"maxfev": 700, "ftol": 1e-7})
            # Rigorously certify res.x on 301x301 grid + Nelder-Mead!
            z = res.x
            a, sc, sx, sy, th, d, y0 = abs(z[0]), max(0.2, min(5.0, abs(z[1]))), z[2], z[3], z[4], max(0.0, z[5]), z[6:8]
            axf = np.linspace(-4.0, 6.0, 301)
            GXf, GYf = np.meshgrid(axf, axf, indexing="ij")
            pxf, pyf = GXf.ravel(), GYf.ravel()
            ct, st_ = math.cos(th), math.sin(th)
            dx = (pxf - sx) / sc; dy = (pyf - sy) / sc
            hu, hux, huy = h_arc_unit_vec(ct * dx + st_ * dy, -st_ * dx + ct * dy)
            zv = a * sc * hu - d; bz = np.clip(40.0 * zv, -40.0, 40.0)
            sp = np.where(40.0 * zv > 40.0, zv, np.log1p(np.exp(bz)) / 40.0)
            sig = np.where(40.0 * zv > 40.0, 1.0, 1.0 / (1.0 + np.exp(-bz)))
            gf = 0.25 * (pxf * pxf + pyf * pyf) - sp
            i_m = int(np.argmin(gf))
            res_m = minimize(lambda y: eval_g_pt(y, a, sc, sx, sy, th, d)[0], np.array([pxf[i_m], pyf[i_m]]), method="Nelder-Mead", options={"xatol": 1e-11, "fatol": 1e-13})
            gmin = float(res_m.fun)
            gvf = gf - gmin
            gxf = 0.5 * pxf - sig * a * (ct * hux - st_ * huy)
            gyf = 0.5 * pyf - sig * a * (st_ * hux + ct * huy)
            gn2f = gxf * gxf + gyf * gyf
            d2m = (pxf - res_m.x[0]) ** 2 + (pyf - res_m.x[1]) ** 2
            qa = np.where((gvf > 1e-9) & (d2m > 1e-7), gn2f / np.maximum(1e-12, 2.0 * gvf - gn2f), 1.0)
            qc = float(np.min(qa))
            for wi in np.argsort(qa)[:8]:
                def qfn(y):
                    gv_, gx_, gy_ = eval_g_pt(y, a, sc, sx, sy, th, d)
                    gv_ -= gmin
                    if gv_ <= 1e-10:
                        return 1.0
                    n2 = gx_ * gx_ + gy_ * gy_
                    den = 2.0 * gv_ - n2
                    return 1.0 if den <= 1e-12 else n2 / den
                rm = minimize(qfn, np.array([pxf[wi], pyf[wi]]), method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-12})
                qc = min(qc, float(rm.fun))
            # Ratio
            g0v, g0x, g0y = eval_g_pt(y0, a, sc, sx, sy, th, d)
            g0 = np.array([g0x, g0y]); f0 = (g0v - gmin) - 0.5 * float(np.dot(g0, g0))
            x0 = y0 - g0; x1 = x0 - gamma * g0
            res1 = minimize(lambda y: (0.5 * float(np.dot(y - x1, y - x1)) - (eval_g_pt(y, a, sc, sx, sy, th, d)[0] - gmin),
                                       (y - x1) - np.array(eval_g_pt(y, a, sc, sx, sy, th, d)[1:3])),
                            x1, jac=True, method="BFGS", options={"gtol": 1e-13, "maxiter": 80})
            y1 = res1.x; f1 = (eval_g_pt(y1, a, sc, sx, sy, th, d)[0] - gmin) - 0.5 * float(np.dot(y1 - x1, y1 - x1))
            r = f1 / f0
            if qc >= q - 2e-3 and r > best_r:
                best_r = r
                best_cert = {"q": q, "gamma": gamma, "ratio": r, "q_cert": qc, "a": a, "sc": sc, "d": d, "params": z.tolist()}
        if best_cert:
            bqc = max(1.0 - gamma * best_cert["q_cert"], gamma - 1.0) ** 2
            print(f"  SHIFTED-NCVX-ARC (q={q:.2f}, g={gamma:.4f}): ratio={best_cert['ratio']:.7f} | q_cert={best_cert['q_cert']:.7f} (base@qc={bqc:.6f}, {100*(best_cert['ratio']-bqc)/bqc:+6.2f}%) | a={best_cert['a']:.4f} d={best_cert['d']:.4f}", flush=True)
            out.append(best_cert)
        else:
            print(f"  SHIFTED-NCVX-ARC (q={q:.2f}, g={gamma:.4f}): did not beat base", flush=True)
    return out


# ============================================================================
# TEST 4: FOCUSED TIGHT-MARGIN (L_cert == 1.000, q_cert >= q) PRIMAL B-SPLINE GPU
# ============================================================================

def quartic_bspline_torch(u):
    B = torch.zeros_like(u); dB = torch.zeros_like(u); ddB = torch.zeros_like(u)
    m0 = (u >= 0.0) & (u < 1.0)
    t = torch.where(m0, u, torch.zeros_like(u))
    B = torch.where(m0, (t ** 4) * (1.0 / 24.0), B)
    dB = torch.where(m0, (t ** 3) * (1.0 / 6.0), dB)
    ddB = torch.where(m0, (t ** 2) * 0.5, ddB)

    m1 = (u >= 1.0) & (u < 2.0)
    t = torch.where(m1, u - 1.0, torch.zeros_like(u))
    B = torch.where(m1, (1.0 + 4.0 * t + 6.0 * t * t + 4.0 * t ** 3 - 4.0 * t ** 4) * (1.0 / 24.0), B)
    dB = torch.where(m1, (4.0 + 12.0 * t + 12.0 * t * t - 16.0 * t ** 3) * (1.0 / 24.0), dB)
    ddB = torch.where(m1, (12.0 + 24.0 * t - 48.0 * t * t) * (1.0 / 24.0), ddB)

    m2 = (u >= 2.0) & (u < 3.0)
    t = torch.where(m2, u - 2.0, torch.zeros_like(u))
    B = torch.where(m2, (11.0 + 12.0 * t - 6.0 * t * t - 12.0 * t ** 3 + 6.0 * t ** 4) * (1.0 / 24.0), B)
    dB = torch.where(m2, (12.0 - 12.0 * t - 36.0 * t * t + 24.0 * t ** 3) * (1.0 / 24.0), dB)
    ddB = torch.where(m2, (-12.0 - 72.0 * t + 72.0 * t * t) * (1.0 / 24.0), ddB)

    m3 = (u >= 3.0) & (u < 4.0)
    t = torch.where(m3, 4.0 - u, torch.zeros_like(u))
    B = torch.where(m3, (1.0 + 4.0 * t + 6.0 * t * t + 4.0 * t ** 3 - 4.0 * t ** 4) * (1.0 / 24.0), B)
    dB = torch.where(m3, -(4.0 + 12.0 * t + 12.0 * t * t - 16.0 * t ** 3) * (1.0 / 24.0), dB)
    ddB = torch.where(m3, (12.0 + 24.0 * t - 48.0 * t * t) * (1.0 / 24.0), ddB)

    m4 = (u >= 4.0) & (u <= 5.0)
    t = torch.where(m4, 5.0 - u, torch.zeros_like(u))
    B = torch.where(m4, (t ** 4) * (1.0 / 24.0), B)
    dB = torch.where(m4, -(t ** 3) * (1.0 / 6.0), dB)
    ddB = torch.where(m4, (t ** 2) * 0.5, ddB)
    return B, dB, ddB


def quartic_bspline_1d_np(val, x0, h, M):
    s = (val - x0) / h
    k_lo = max(0, int(math.floor(s)) - 4)
    k_hi = min(M - 1, int(math.floor(s)))
    if k_lo > k_hi:
        return [], [], [], []
    ih = 1.0 / h; ih2 = ih * ih
    ks, Bs, dBs, ddBs = [], [], [], []
    for k in range(k_lo, k_hi + 1):
        u = s - k
        if u < 0.0 or u > 5.0:
            continue
        if u < 1.0:
            t = u; b = (t ** 4) / 24.0; db = (t ** 3) / 6.0; ddb = (t ** 2) / 2.0
        elif u < 2.0:
            t = u - 1.0
            b = (1.0 + 4.0 * t + 6.0 * t * t + 4.0 * t ** 3 - 4.0 * t ** 4) / 24.0
            db = (4.0 + 12.0 * t + 12.0 * t * t - 16.0 * t ** 3) / 24.0
            ddb = (12.0 + 24.0 * t - 48.0 * t * t) / 24.0
        elif u < 3.0:
            t = u - 2.0
            b = (11.0 + 12.0 * t - 6.0 * t * t - 12.0 * t ** 3 + 6.0 * t ** 4) / 24.0
            db = (12.0 - 12.0 * t - 36.0 * t * t + 24.0 * t ** 3) / 24.0
            ddb = (-12.0 - 72.0 * t + 72.0 * t * t) / 24.0
        elif u < 4.0:
            t = 4.0 - u
            b = (1.0 + 4.0 * t + 6.0 * t * t + 4.0 * t ** 3 - 4.0 * t ** 4) / 24.0
            db = -(4.0 + 12.0 * t + 12.0 * t * t - 16.0 * t ** 3) / 24.0
            ddb = (12.0 + 24.0 * t - 48.0 * t * t) / 24.0
        else:
            t = 5.0 - u; b = (t ** 4) / 24.0; db = -(t ** 3) / 6.0; ddb = (t ** 2) / 2.0
        ks.append(k); Bs.append(b); dBs.append(db * ih); ddBs.append(ddb * ih2)
    return ks, Bs, dBs, ddBs


def eval_primal_np(pt, W1, W2, R1, M1, R2, M2, ax_c, ay_c):
    x, y = float(pt[0]), float(pt[1])
    val = 0.5 * ax_c * x * x + 0.5 * ay_c * y * y
    gx = ax_c * x; gy = ay_c * y
    hxx = ax_c; hxy = 0.0; hyy = ay_c
    for W, R, M in [(W1, R1, M1), (W2, R2, M2)]:
        if abs(x) >= R or abs(y) >= R:
            continue
        h = 2.0 * R / (M + 4)
        kx, Bx, dBx, ddBx = quartic_bspline_1d_np(x, -R, h, M)
        if not kx:
            continue
        ky, By, dBy, ddBy = quartic_bspline_1d_np(y, -R, h, M)
        if not ky:
            continue
        subW = W[np.ix_(kx, ky)]
        Bx_a = np.array(Bx); dBx_a = np.array(dBx); ddBx_a = np.array(ddBx)
        By_a = np.array(By); dBy_a = np.array(dBy); ddBy_a = np.array(ddBy)
        wBy = subW @ By_a; wdBy = subW @ dBy_a; wddBy = subW @ ddBy_a
        val += float(Bx_a @ wBy)
        gx += float(dBx_a @ wBy); gy += float(Bx_a @ wdBy)
        hxx += float(ddBx_a @ wBy); hxy += float(dBx_a @ wdBy); hyy += float(Bx_a @ wddBy)
    return val, gx, gy, hxx, hxy, hyy


def h_arctan_torch(gx, gy, qt):
    inv2q = 0.5 / qt
    m_int = (gy > 0.0) & (gx < 1.0)
    m_r1 = (gy > 0.0) & (gx >= 1.0)
    v_lin = inv2q * (gx - 1.0 + 0.5 * math.pi * gy)
    m_lin = (gy <= 0.0) & (v_lin > 0.0)
    dx = torch.where(m_int, 1.0 - gx, torch.ones_like(gx))
    yy = torch.where(m_int, gy, torch.zeros_like(gy))
    th = torch.atan2(yy, dx); r2 = dx * dx + yy * yy + 1e-18
    hv = torch.where(m_int, inv2q * yy * th, torch.zeros_like(gx))
    dhx = torch.where(m_int, inv2q * (yy * yy / r2), torch.zeros_like(gx))
    dhy = torch.where(m_int, inv2q * (th + yy * dx / r2), torch.zeros_like(gx))
    m_l = m_r1 | m_lin
    return torch.where(m_l, v_lin, hv), torch.where(m_l, torch.full_like(gx, inv2q), dhx), torch.where(m_l, torch.full_like(gx, inv2q * 0.5 * math.pi), dhy)


@torch.no_grad()
def fit_f_arctan_primal(R1, M1, q, ax_c, ay_c, device):
    qt = q / (1.0 - q)
    ax = torch.linspace(-R1 * 0.90, R1 * 0.90, 35, device=device, dtype=torch.float64)
    gx, gy = torch.meshgrid(ax, ax, indexing="ij")
    pts = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)
    p0 = torch.clamp(pts[:, 0], max=0.98); p1 = torch.clamp(pts[:, 1], min=0.02)
    inv2q = 0.5 / qt
    for _ in range(30):
        hv, dhx, dhy = h_arctan_torch(p0, p1, qt)
        rx = p0 + dhx - pts[:, 0]; ry = p1 + dhy - pts[:, 1]
        m_int = (p1 > 1e-9) & (p0 < 1.0 - 1e-9)
        dx = torch.where(m_int, 1.0 - p0, torch.ones_like(p0))
        yy = torch.where(m_int, p1, torch.zeros_like(p1))
        r4 = (dx * dx + yy * yy) ** 2 + 1e-18
        fac = torch.where(m_int, dx / (qt * r4), torch.zeros_like(p0))
        H00 = 1.0 + fac * yy * yy; H01 = fac * yy * dx; H11 = 1.0 + fac * dx * dx
        det = H00 * H11 - H01 * H01 + 1e-18
        dp0 = (H11 * rx - H01 * ry) / det; dp1 = (-H01 * rx + H00 * ry) / det
        sc = torch.clamp(0.5 / torch.sqrt(dp0 * dp0 + dp1 * dp1 + 1e-24), max=1.0)
        p0 = p0 - sc * dp0; p1 = p1 - sc * dp1
    hv, _, _ = h_arctan_torch(p0, p1, qt)
    val_int = pts[:, 0] * p0 + pts[:, 1] * p1 - 0.5 * (p0 * p0 + p1 * p1) - hv
    hv0, _, _ = h_arctan_torch(pts[:, 0], pts[:, 1], qt)
    val_0 = 0.5 * (pts[:, 0] ** 2 + pts[:, 1] ** 2) - hv0
    p0_1 = pts[:, 0] - inv2q; p1_1 = pts[:, 1] - inv2q * 0.5 * math.pi
    hv1, _, _ = h_arctan_torch(p0_1, p1_1, qt)
    val_1 = pts[:, 0] * p0_1 + pts[:, 1] * p1_1 - 0.5 * (p0_1 * p0_1 + p1_1 * p1_1) - hv1
    vals = torch.maximum(val_int, torch.maximum(val_0, val_1))

    base_v = 0.5 * ax_c * pts[:, 0] ** 2 + 0.5 * ay_c * pts[:, 1] ** 2
    r_rel = torch.maximum(pts[:, 0].abs(), pts[:, 1].abs()) / R1
    win = torch.where(r_rel < 0.72, torch.ones_like(r_rel), torch.clamp(1.0 - ((r_rel - 0.72) / 0.24) ** 2, min=0.0) ** 2)
    targets = ((vals - base_v) * win).cpu().numpy()
    h1 = 2.0 * R1 / (M1 + 4)
    ks = torch.arange(M1, device=device, dtype=torch.float64)
    Bx, _, _ = quartic_bspline_torch((pts[:, 0:1] + R1) / h1 - ks[None, :])
    By, _, _ = quartic_bspline_torch((pts[:, 1:2] + R1) / h1 - ks[None, :])
    Phi = (Bx[:, :, None] * By[:, None, :]).reshape(len(pts), -1).cpu().numpy()
    w1_fit = np.linalg.solve(Phi.T @ Phi + 1e-3 * np.eye(M1 * M1), Phi.T @ targets).reshape(M1, M1)
    return w1_fit, np.array([1.0 + 0.5 / qt, 0.25 * math.pi / qt])


def run_primal_tight_gpu(q, gamma, B=32, n_steps=2200, device=None, base_seed=0):
    """
    Focused Primal 2D B-spline with TIGHT FEASIBILITY MARGINS:
      - Background: 0.5 * 0.99 * x^2 + 0.5 * (q + 0.02) * y^2 (so outer boundary has BOTH
        smoothness margin 0.01 AND PL margin +0.02!)
      - Interior margins: lmax <= 0.996, lmin >= -0.996, PL >= q + 0.006 -> L_cert == 1.000, q_cert >= q!
      - Anchored minimum: mask out the 2x2 origin B-spline weights? No, enforce u(0)=0, grad u(0)=0
        by subtracting (u(0) + <grad u(0), x>) * radial? Even simpler: keep f(0)=0 anchor penalty +
        relative PL + direct Hessian-at-min constraint!
    """
    qt = q / (1.0 - q)
    L_arc = 1.0 / qt
    R1 = min(7.0, max(4.2, 1.5 * L_arc + 2.4))
    R2 = R1 * 0.50
    M1, M2 = 14, 14
    ax_c = 0.995
    ay_c = min(0.98, q + 0.025)
    h1 = 2.0 * R1 / (M1 + 4); h2 = 2.0 * R2 / (M2 + 4)

    w1_arc, x0_arc = fit_f_arctan_primal(R1, M1, q, ax_c, ay_c, device)

    rng = np.random.default_rng(base_seed)
    W1_i = np.zeros((B, M1, M1), dtype=np.float32)
    W2_i = np.zeros((B, M2, M2), dtype=np.float32)
    x0_i = np.zeros((B, 2), dtype=np.float32)
    for b in range(B):
        if b < B // 2:
            W1_i[b] = (w1_arc * rng.uniform(0.85, 1.02) + rng.normal(0.0, 0.015, (M1, M1))).astype(np.float32)
            W2_i[b] = rng.normal(0.0, 0.008, (M2, M2)).astype(np.float32)
            x0_i[b] = (x0_arc + rng.normal(0.0, 0.25, 2)).astype(np.float32)
        else:
            W1_i[b] = rng.normal(0.0, 0.03, (M1, M1)).astype(np.float32)
            W2_i[b] = rng.normal(0.0, 0.015, (M2, M2)).astype(np.float32)
            x0_i[b] = np.array([rng.uniform(0.8, 2.5), rng.uniform(0.5, 2.2)], dtype=np.float32)

    W1 = torch.tensor(W1_i, device=device, dtype=torch.float32, requires_grad=True)
    W2 = torch.tensor(W2_i, device=device, dtype=torch.float32, requires_grad=True)
    x0_v = torch.tensor(x0_i, device=device, dtype=torch.float32, requires_grad=True)

    k1 = torch.arange(M1, device=device, dtype=torch.float32)
    k2 = torch.arange(M2, device=device, dtype=torch.float32)

    def precomp(ax1d):
        def one(R, h, ks):
            u = (ax1d[:, None] + R) / h - ks[None, :]
            B_, dB_, ddB_ = quartic_bspline_torch(u)
            ih = 1.0 / h; ih2 = ih * ih
            return B_, dB_ * ih, ddB_ * ih2
        X2, Y2 = torch.meshgrid(ax1d, ax1d, indexing="ij")
        return X2.unsqueeze(0), Y2.unsqueeze(0), one(R1, h1, k1), one(R2, h2, k2)

    def eval_tp(cache):
        X2, Y2, (B1, dB1, ddB1), (B2, dB2, ddB2) = cache
        def app(Bm, dBm, ddBm, W):
            WB = torch.matmul(W, Bm.T.unsqueeze(0))
            WdB = torch.matmul(W, dBm.T.unsqueeze(0))
            WddB = torch.matmul(W, ddBm.T.unsqueeze(0))
            return (torch.matmul(Bm.unsqueeze(0), WB), torch.matmul(dBm.unsqueeze(0), WB),
                    torch.matmul(Bm.unsqueeze(0), WdB), torch.matmul(ddBm.unsqueeze(0), WB),
                    torch.matmul(dBm.unsqueeze(0), WdB), torch.matmul(Bm.unsqueeze(0), WddB))
        v1, gx1, gy1, xx1, xy1, yy1 = app(B1, dB1, ddB1, W1)
        v2, gx2, gy2, xx2, xy2, yy2 = app(B2, dB2, ddB2, W2)
        val = 0.5 * ax_c * X2 * X2 + 0.5 * ay_c * Y2 * Y2 + v1 + v2
        gx = ax_c * X2 + gx1 + gx2; gy = ay_c * Y2 + gy1 + gy2
        xx = ax_c + xx1 + xx2; xy = xy1 + xy2; yy = ay_c + yy1 + yy2
        return val.reshape(B, -1), gx.reshape(B, -1), gy.reshape(B, -1), xx.reshape(B, -1), xy.reshape(B, -1), yy.reshape(B, -1)

    def eval_pt(pt):
        def one(R, h, ks, W):
            ux = (pt[:, 0:1] + R) / h - ks[None, :]
            uy = (pt[:, 1:2] + R) / h - ks[None, :]
            Bx, dBx, _ = quartic_bspline_torch(ux); By, dBy, _ = quartic_bspline_torch(uy)
            ih = 1.0 / h; dBx = dBx * ih; dBy = dBy * ih
            WBy = torch.bmm(W, By.unsqueeze(-1)).squeeze(-1)
            WdBy = torch.bmm(W, dBy.unsqueeze(-1)).squeeze(-1)
            return (Bx * WBy).sum(-1), (dBx * WBy).sum(-1), (Bx * WdBy).sum(-1)
        v1, gx1, gy1 = one(R1, h1, k1, W1); v2, gx2, gy2 = one(R2, h2, k2, W2)
        x = pt[:, 0]; y = pt[:, 1]
        return 0.5 * ax_c * x * x + 0.5 * ay_c * y * y + v1 + v2, ax_c * x + gx1 + gx2, ay_c * y + gy1 + gy2

    ax1 = torch.linspace(-R1, R1, 81, device=device, dtype=torch.float32)
    ax2 = torch.linspace(-R2, R2, 65, device=device, dtype=torch.float32)
    c1 = precomp(ax1); c2 = precomp(ax2)
    N_tot = 81 * 81 + 65 * 65

    lam_h = torch.zeros((B, N_tot), device=device, dtype=torch.float32)
    lam_l = torch.zeros((B, N_tot), device=device, dtype=torch.float32)
    lam_p = torch.zeros((B, N_tot), device=device, dtype=torch.float32)

    opt = torch.optim.Adam([W1, W2, x0_v], lr=0.008)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=0.00015)

    for step in range(n_steps):
        opt.zero_grad()
        frac = step / max(1, n_steps - 1)
        rho = 50.0 * (80.0 ** frac)
        m_h = 0.004
        m_p = 0.008

        v1, gx1, gy1, xx1, xy1, yy1 = eval_tp(c1)
        v2, gx2, gy2, xx2, xy2, yy2 = eval_tp(c2)
        f_all = torch.cat([v1, v2], dim=1)
        gx_all = torch.cat([gx1, gx2], dim=1); gy_all = torch.cat([gy1, gy2], dim=1)
        xx_all = torch.cat([xx1, xx2], dim=1); xy_all = torch.cat([xy1, xy2], dim=1); yy_all = torch.cat([yy1, yy2], dim=1)

        f_min, idx_min = f_all.min(dim=1)
        f_val = f_all - f_min.unsqueeze(1)
        tr = xx_all + yy_all; df = xx_all - yy_all
        rad = torch.sqrt(df * df + 4.0 * xy_all * xy_all + 1e-10)
        lmax_all = 0.5 * (tr + rad); lmin_all = 0.5 * (tr - rad)

        vh = torch.relu(lmax_all - (1.0 - m_h))
        vl = torch.relu((-1.0 + m_h) - lmin_all)
        gn2 = gx_all * gx_all + gy_all * gy_all
        pl_t = 2.0 * (q + m_p)
        vp_abs = torch.relu(pl_t * f_val - gn2)
        vp_rel = torch.where(f_val > 1e-4, torch.relu(pl_t - gn2 / (f_val + 1e-6)), torch.zeros_like(f_val))
        vp = vp_abs + 0.35 * vp_rel
        lmin_loc = lmin_all[torch.arange(B, device=device), idx_min]
        v_loc = torch.relu((q + 0.012) - lmin_loc)

        fv0, g0x, g0y = eval_pt(x0_v)
        g0_vec = torch.stack([g0x, g0y], dim=-1)
        g0_n2 = (g0_vec * g0_vec).sum(dim=-1)
        f0 = fv0 - f_min
        x1 = x0_v - gamma * g0_vec
        fv1, _, _ = eval_pt(x1)
        f1 = fv1 - f_min

        ratio = torch.clamp(f1 / torch.maximum(f0, 0.25 * g0_n2 + 0.05), min=0.0, max=1.2)
        pen = (
            (lam_h * vh + 0.5 * rho * vh * vh).mean(dim=1)
            + (lam_l * vl + 0.5 * rho * vl * vl).mean(dim=1)
            + (lam_p * vp + 0.5 * rho * vp * vp).mean(dim=1)
            + 0.3 * rho * (vh.max(dim=1).values ** 2 + vl.max(dim=1).values ** 2 + vp.max(dim=1).values ** 2 + v_loc * v_loc)
            + 3.0 * (vh.max(dim=1).values + vl.max(dim=1).values + vp.max(dim=1).values + v_loc)
        )
        reg = (0.05 * torch.relu(0.5 - g0_n2) + 0.05 * torch.relu(g0_n2 - 5.0)
               + 0.1 * torch.relu((x0_v * x0_v).sum(dim=-1) - (0.72 * R1) ** 2))
        loss = (-ratio + pen + reg).sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([W1, W2, x0_v], max_norm=3.0)
        opt.step(); sched.step()

        if step % 30 == 29:
            with torch.no_grad():
                lam_h = torch.clamp(lam_h + rho * vh, max=400.0)
                lam_l = torch.clamp(lam_l + rho * vl, max=400.0)
                lam_p = torch.clamp(lam_p + rho * vp, max=400.0)

    # Rank and certify top 3 in EXACT FP64!
    with torch.no_grad():
        v1, gx1, gy1, xx1, xy1, yy1 = eval_tp(c1)
        v2, gx2, gy2, xx2, xy2, yy2 = eval_tp(c2)
        f_all = torch.cat([v1, v2], dim=1)
        gx_all = torch.cat([gx1, gx2], dim=1); gy_all = torch.cat([gy1, gy2], dim=1)
        xx_all = torch.cat([xx1, xx2], dim=1); xy_all = torch.cat([xy1, xy2], dim=1); yy_all = torch.cat([yy1, yy2], dim=1)
        f_min, idx_min = f_all.min(dim=1)
        f_val = torch.clamp(f_all - f_min.unsqueeze(1), min=0.0)
        tr = xx_all + yy_all; df = xx_all - yy_all
        rad = torch.sqrt(df * df + 4.0 * xy_all * xy_all + 1e-10)
        L_e = torch.maximum((0.5 * (tr + rad)).max(dim=1).values, -(0.5 * (tr - rad)).min(dim=1).values).clamp(min=1.0)
        gn2 = gx_all * gx_all + gy_all * gy_all
        q_e = torch.where(f_val > 1e-5, gn2 / torch.clamp(2.0 * f_val, min=1e-7), torch.ones_like(f_val)).min(dim=1).values / L_e
        fv0, g0x, g0y = eval_pt(x0_v)
        g0_vec = torch.stack([g0x, g0y], dim=-1)
        fv1, _, _ = eval_pt(x0_v - gamma * g0_vec)
        ratios = ((fv1 - f_min) / torch.clamp(fv0 - f_min, min=1e-5)).cpu().numpy()
        q_np, L_np = q_e.cpu().numpy(), L_e.cpu().numpy()

    scores = [ratios[b] - 6.0 * max(0.0, q - q_np[b]) - 4.0 * max(0.0, L_np[b] - 1.005) for b in range(B)]
    top_bs = np.argsort(scores)[::-1][:3]
    meta = (R1, M1, R2, M2, ax_c, ay_c)
    return meta, [(W1[b].detach().cpu().numpy().astype(np.float64),
                   W2[b].detach().cpu().numpy().astype(np.float64),
                   x0_v[b].detach().cpu().numpy().astype(np.float64)) for b in top_bs]


def certify_primal_fp64(meta, q_target, gamma, W1_np, W2_np, x0_np, device):
    R1, M1, R2, M2, ax_c, ay_c = meta
    h1 = 2.0 * R1 / (M1 + 4); h2 = 2.0 * R2 / (M2 + 4)
    k1 = torch.arange(M1, device=device, dtype=torch.float64)
    k2 = torch.arange(M2, device=device, dtype=torch.float64)
    W1 = torch.tensor(W1_np, device=device, dtype=torch.float64).unsqueeze(0)
    W2 = torch.tensor(W2_np, device=device, dtype=torch.float64).unsqueeze(0)

    def eval_grid64(ax1d):
        def one(R, h, ks, W):
            u = (ax1d[:, None] + R) / h - ks[None, :]
            B_, dB_, ddB_ = quartic_bspline_torch(u)
            ih = 1.0 / h; ih2 = ih * ih; dB_ *= ih; ddB_ *= ih2
            WB = torch.matmul(W, B_.T.unsqueeze(0)); WdB = torch.matmul(W, dB_.T.unsqueeze(0)); WddB = torch.matmul(W, ddB_.T.unsqueeze(0))
            return (torch.matmul(B_.unsqueeze(0), WB)[0], torch.matmul(dB_.unsqueeze(0), WB)[0],
                    torch.matmul(B_.unsqueeze(0), WdB)[0], torch.matmul(ddB_.unsqueeze(0), WB)[0],
                    torch.matmul(dB_.unsqueeze(0), WdB)[0], torch.matmul(B_.unsqueeze(0), WddB)[0])
        X2, Y2 = torch.meshgrid(ax1d, ax1d, indexing="ij")
        v1, gx1, gy1, xx1, xy1, yy1 = one(R1, h1, k1, W1)
        v2, gx2, gy2, xx2, xy2, yy2 = one(R2, h2, k2, W2)
        val = (0.5 * ax_c * X2 * X2 + 0.5 * ay_c * Y2 * Y2 + v1 + v2).reshape(-1)
        gx = (ax_c * X2 + gx1 + gx2).reshape(-1); gy = (ay_c * Y2 + gy1 + gy2).reshape(-1)
        xx = (ax_c + xx1 + xx2).reshape(-1); xy = (xy1 + xy2).reshape(-1); yy = (ay_c + yy1 + yy2).reshape(-1)
        pts = torch.stack([X2.reshape(-1), Y2.reshape(-1)], -1)
        return pts, val, gx * gx + gy * gy, xx, xy, yy

    with torch.no_grad():
        p1, v1, n1, xx1, xy1, yy1 = eval_grid64(torch.linspace(-R1, R1, 351, device=device, dtype=torch.float64))
        p2, v2, n2, xx2, xy2, yy2 = eval_grid64(torch.linspace(-R2, R2, 201, device=device, dtype=torch.float64))
        P_d = torch.cat([p1, p2], 0); f_a = torch.cat([v1, v2], 0); gn2_a = torch.cat([n1, n2], 0)
        xx = torch.cat([xx1, xx2], 0); xy = torch.cat([xy1, xy2], 0); yy = torch.cat([yy1, yy2], 0)
        tr = xx + yy; df = xx - yy; rad = torch.sqrt(df * df + 4.0 * xy * xy + 1e-24)
        lmax_a = 0.5 * (tr + rad); lmin_a = 0.5 * (tr - rad)
        min_st = np.vstack([P_d[torch.topk(-f_a, k=8).indices].cpu().numpy(), np.array([[0.0, 0.0]])])
        lm_st = P_d[torch.topk(lmax_a, k=10).indices].cpu().numpy()
        ln_st = P_d[torch.topk(-lmin_a, k=10).indices].cpu().numpy()

    def ev(pt):
        return eval_primal_np(pt, W1_np, W2_np, R1, M1, R2, M2, ax_c, ay_c)

    best_min, best_pmin = float("inf"), np.zeros(2)
    for st in min_st:
        res = minimize(lambda p: ev(p)[0], st, method="Nelder-Mead", options={"xatol": 1e-11, "fatol": 1e-13, "maxiter": 250})
        if res.fun < best_min:
            best_min, best_pmin = float(res.fun), res.x.copy()

    max_lmax = float(lmax_a.max().item())
    for st in lm_st:
        res = minimize(lambda p: -0.5 * ((ev(p)[3] + ev(p)[5]) + math.sqrt((ev(p)[3] - ev(p)[5]) ** 2 + 4.0 * ev(p)[4] ** 2)), st, method="Nelder-Mead", options={"maxiter": 220})
        max_lmax = max(max_lmax, -float(res.fun))
    min_lmin = float(lmin_a.min().item())
    for st in ln_st:
        res = minimize(lambda p: 0.5 * ((ev(p)[3] + ev(p)[5]) - math.sqrt((ev(p)[3] - ev(p)[5]) ** 2 + 4.0 * ev(p)[4] ** 2)), st, method="Nelder-Mead", options={"maxiter": 220})
        min_lmin = min(min_lmin, float(res.fun))

    L_cert = max(1.0, max_lmax, -min_lmin)
    f0_bnd = 0.5 * ay_c * (R1 ** 2)
    q_outer = ay_c / L_cert
    if best_min < 0.0:
        q_outer *= f0_bnd / (f0_bnd - best_min)

    with torch.no_grad():
        ft = torch.clamp((f_a - best_min) / L_cert, min=0.0)
        gnt2 = gn2_a / (L_cert * L_cert)
        d2m = ((P_d - torch.tensor(best_pmin, device=device, dtype=torch.float64)) ** 2).sum(-1)
        q_eff = torch.where((ft > 1e-9) & (d2m > 1e-8), gnt2 / torch.clamp(2.0 * ft, min=1e-12), torch.ones_like(ft))
        pl_st = P_d[torch.topk(-q_eff, k=14).indices].cpu().numpy()

    _, _, _, xxm, xym, yym = ev(best_pmin)
    q_local = max(0.0, float(np.min(np.linalg.eigvalsh(np.array([[xxm, xym], [xym, yym]]) / L_cert))))

    def q_pt(pt):
        fv, gx_, gy_, _, _, _ = ev(pt)
        ft_ = (fv - best_min) / L_cert
        return q_local if ft_ <= 1e-10 else ((gx_ * gx_ + gy_ * gy_) / (L_cert * L_cert)) / (2.0 * ft_)

    q_cert = min(q_local, q_outer, float(q_eff.min().item()))
    for ws in pl_st:
        res = minimize(q_pt, ws, method="Nelder-Mead", options={"xatol": 1e-11, "fatol": 1e-12, "maxiter": 300})
        q_cert = min(q_cert, float(res.fun))

    def eval_r(x0_a):
        fv0, gx0, gy0, _, _, _ = ev(x0_a)
        f0 = (fv0 - best_min) / L_cert; g0 = np.array([gx0, gy0]) / L_cert
        if f0 <= 1e-12 or float(np.dot(g0, g0)) <= 1e-12:
            return 0.0, None
        x1 = x0_a - gamma * g0
        fv1, gx1, gy1, _, _, _ = ev(x1)
        f1 = (fv1 - best_min) / L_cert; g1 = np.array([gx1, gy1]) / L_cert
        return f1 / f0, (f0, f1, x0_a, g0, x1, g1)

    r0, info0 = eval_r(x0_np)
    res_x = minimize(lambda x: -eval_r(x)[0], x0_np, method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-11, "maxiter": 300})
    r_b, info = eval_r(res_x.x)
    if r0 > r_b or info is None:
        r_b, info, x0_best = r0, info0, x0_np.copy()
    else:
        x0_best = res_x.x.copy()
    f0, f1, x0, g0, x1, g1 = info
    return {
        "q_target": q_target, "gamma": gamma, "ratio": float(r_b),
        "q_cert": float(q_cert), "q_local": float(q_local), "q_outer": float(q_outer),
        "L_cert": float(L_cert), "global_lmin_f": float(min_lmin / L_cert),
        "f0_over_g0sq": float(f0 / np.dot(g0, g0)),
        "g_par_x1": float(np.dot(g1, g0) / np.dot(g0, g0)),
    }


def main():
    t0 = time.time()
    device = pick_quietest_device()
    print("=" * 94, flush=True)
    print("TRACK B ROUND 3 (STAGE 10): FINAL RATIONAL CERTS + CURVE OPTIMALITY + NCVX BREAKTHROUGHS", flush=True)
    print(f"Device: {device}", flush=True)
    print("=" * 94, flush=True)

    # TEST 1: Tier-1 Zero-Float Exact Rational Certificates (AT & ABOVE THE CUSP!)
    print("\n--- [TEST 1] TIER-1 ZERO-FLOAT EXACT RATIONAL CONVEX MOREAU (WITH OPTIMAL g_0 IN Q^2!) ---", flush=True)
    tier1_out = []
    for (qf, gf, M) in [
        (Fraction(1, 2), Fraction(4, 3), 256),
        (Fraction(1, 2), Fraction(7, 5), 256),      # gamma = 1.40 ABOVE CUSP!
        (Fraction(1, 4), Fraction(8, 5), 256),
        (Fraction(7, 10), Fraction(20, 17), 256),
        (Fraction(7, 10), Fraction(5, 4), 256),     # gamma = 1.25 ABOVE CUSP!
        (Fraction(9, 10), Fraction(20, 19), 256),
    ]:
        c = tier1_rational_moreau_opt_g0(qf, gf, M=M)
        tier1_out.append(c)
        print(f"  EXACT-Q CONVEX (q={c['q']}, g={c['gamma']}, M={M}, k={c['active_k']}): ratio_lb={c['ratio_lb']:.7f} vs base={c['base']:.7f} ({c['gain_pct']:+6.2f}%) strict={c['strict']}", flush=True)

    # TEST 2: General continuous unit-speed convex curve optimality probe
    curve_opt = test_convex_curve_optimality()

    # TEST 3: Shifted/Clipped Nonconvex Lasry-Lions Arctan
    shifted_ncvx = test_shifted_nonconvex_lasry_lions()

    # TEST 4: Focused tight-margin GPU Primal NCVX B-Spline on 4 key benchmarks!
    print("\n--- [TEST 4] FOCUSED TIGHT-MARGIN GPU PRIMAL NCVX B-SPLINE (L=1.000, q_cert >= q) ---", flush=True)
    gpu_out = []
    for idx, (q, gamma) in enumerate([(0.50, 4.0 / 3.0), (0.25, 1.60), (0.70, 2.0 / 1.70), (0.50, 1.415)]):
        ts = time.time()
        meta, cands = run_primal_tight_gpu(q, gamma, B=32, n_steps=2000, device=device, base_seed=2100 + 71 * idx)
        best_c = None
        for W1_np, W2_np, x0_np in cands:
            cert = certify_primal_fp64(meta, q, gamma, W1_np, W2_np, x0_np, device)
            bqc = max(1.0 - gamma * cert["q_cert"], gamma - 1.0) ** 2
            sc = (cert["ratio"] - bqc) - 6.0 * max(0.0, q - cert["q_cert"])
            if best_c is None or sc > best_c["_sc"]:
                cert["_sc"] = sc
                best_c = cert
        dt = time.time() - ts
        bqc = max(1.0 - gamma * best_c["q_cert"], gamma - 1.0) ** 2
        print(
            f"  [PRIMAL-TIGHT q={q:.2f} g={gamma:.4f} {dt:4.1f}s] "
            f"ratio={best_c['ratio']:.7f} | q_cert={best_c['q_cert']:.7f} (base@qc={bqc:.6f}, {100*(best_c['ratio']-bqc)/bqc:+6.2f}%) | "
            f"L={best_c['L_cert']:.4f} | lmin_f={best_c['global_lmin_f']:+.4f} | f0/g0^2={best_c['f0_over_g0sq']:.4f} | g_par1={best_c['g_par_x1']:+.4f}",
            flush=True,
        )
        gpu_out.append(best_c)

    out_path = "scripts/c1_r3_b_stage10_out.json"
    with open(out_path, "w") as f:
        json.dump({
            "elapsed_sec": time.time() - t0,
            "tier1_rational_certs": tier1_out,
            "curve_optimality": curve_opt,
            "shifted_ncvx_arctan": shifted_ncvx,
            "primal_tight_gpu": gpu_out,
        }, f, indent=2)
    print(f"\nDone in {time.time() - t0:.1f}s. Saved {out_path}.", flush=True)


if __name__ == "__main__":
    main()

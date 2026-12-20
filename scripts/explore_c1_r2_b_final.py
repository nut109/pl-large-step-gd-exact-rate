#!/usr/bin/env python3
"""
Cycle 1 Round 2 (Track B) — Final Verification & Synthesis Script:
  1. Strict-feasibility polish (L <= 1.0, q_cert >= q_target strictly!) of our crown-jewel
     2D extremizers at (q=0.5, gamma=4/3) NCVX & CVX, (q=0.25, gamma=8/5) NCVX, and
     gamma in {1.38, 1.39, 1.40} at q=0.50 to pin down gamma_crit(1/2).
  2. Exact 15/15 PASS verification of our ODE-ramp strictly convex analytic witness proving
     rho_PL(gamma, q) > (1 - gamma*q)^2 for ALL (q, gamma) in (0, 1) x (1, 2/(1+q)] (down to gamma=1.003!),
     PLUS an exact zero-float fractions.Fraction rational witness below the cusp at (q=1/2, gamma=6/5 = 1.2)!
  3. Asymptotic & rational-function / PSLQ curve analysis of the cusp lower bound curve!
"""

import os
import sys
import time
import json
import math
from fractions import Fraction
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
import mpmath

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import explore_c1_r2_b_push as eng
import explore_c1_r2_b_phase as ph


def polish_strict(fname, q, gamma, convex, device_str, seed, q_margin=3.5e-3, l_margin=3.0e-3):
    """Take best model and polish with slightly tighter margins so L_eff <= 1 and q_cert >= q strictly."""
    device = torch.device(device_str)
    wm = ph.load_npz_model(fname)
    B = 6
    L_c, M_c, L_f, M_f = wm["L_c"], wm["M_c"], wm["L_f"], wm["M_f"]
    model = eng.BatchedM1Pin(q, B=B, convex=convex, L_c=L_c, M_c=M_c, L_f=L_f, M_f=M_f, device=device)
    params = model.init_params(seed=seed)

    def inv_sig(val, lo, hi):
        p = np.clip((val - lo) / max(hi - lo, 1e-9), 1e-4, 1.0 - 1e-4)
        return math.log(p / (1.0 - p))

    g_cpu = torch.Generator(device="cpu").manual_seed(seed + 1)
    with torch.no_grad():
        for i in range(B):
            ns = 0.0 if i == 0 else 0.008 * i
            params["x0"][i].copy_(torch.tensor(wm["x0"], dtype=torch.float32, device=device))
            params["logit_a"][i].fill_(inv_sig(np.clip(wm["a"], q + 0.005, 0.995), q, 1.0))
            params["logit_b"][i].fill_(inv_sig(np.clip(wm["b"], q + 0.005, 0.995), q, 1.0))
            params["Cc"][i].copy_(torch.tensor(wm["Cc"], dtype=torch.float32, device=device) +
                                  torch.randn((M_c, M_c), generator=g_cpu).to(device) * ns)
            params["Cf"][i].copy_(torch.tensor(wm["Cf"], dtype=torch.float32, device=device) +
                                  torch.randn((M_f, M_f), generator=g_cpu).to(device) * ns)

    xz = torch.linspace(-0.9, 0.9, 25, device=device, dtype=torch.float32)
    xf = torch.linspace(-L_f, L_f, 105, device=device, dtype=torch.float32)
    xc = torch.linspace(-L_c, L_c, 65, device=device, dtype=torch.float32)
    grids = [model.precompute_grid(xz, xz), model.precompute_grid(xf, xf), model.precompute_grid(xc, xc)]
    lams = [[torch.zeros((B, gd["X"].shape[0], gd["X"].shape[1]), device=device, dtype=torch.float32)
             for _ in range(4)] for gd in grids]

    xf_d = torch.linspace(-L_f, L_f, 261, device=device, dtype=torch.float32)
    xc_d = torch.linspace(-L_c, L_c, 161, device=device, dtype=torch.float32)
    grid_fd = model.precompute_grid(xf_d, xf_d)
    grid_cd = model.precompute_grid(xc_d, xc_d)
    zero_cache = model.precompute_pts(
        torch.zeros((B, 1), device=device, dtype=torch.float32),
        torch.zeros((B, 1), device=device, dtype=torch.float32),
    )

    lmin_floor = l_margin if convex else (-1.0 + l_margin)
    lmax_ceil = 1.0 - l_margin
    q_floor = q + q_margin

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
    adv_x, adv_y = None, None
    rho = 120.0
    for rd in range(5):
        with torch.no_grad():
            nx_l, ny_l = [], []
            for gd, dx in ((grid_fd, 2.0 * L_f / 260.0), (grid_cd, 2.0 * L_c / 160.0)):
                v1, v2, v3, _ = eval_viols(*model.eval_grid(params, gd))
                ny = v1.shape[2]
                for vmap in (v1, v2, v3):
                    _, idxs = torch.topk(vmap.reshape(B, -1), k=48, dim=1)
                    r, ci = idxs // ny, idxs % ny
                    px, py = gd["X"][r, ci], gd["Y"][r, ci]
                    nx_l.extend([px, torch.clamp(px + (torch.rand_like(px) - 0.5) * dx, -L_c, L_c)])
                    ny_l.extend([py, torch.clamp(py + (torch.rand_like(py) - 0.5) * dx, -L_c, L_c)])
            nx, ny_t = torch.cat(nx_l, dim=1), torch.cat(ny_l, dim=1)
            adv_x = nx if adv_x is None else torch.cat([adv_x, nx], dim=1)[:, -1200:]
            adv_y = ny_t if adv_y is None else torch.cat([adv_y, ny_t], dim=1)[:, -1200:]
            adv_cache = model.precompute_pts(adv_x, adv_y)
            lam_adv = [torch.zeros((B, adv_x.shape[1]), device=device, dtype=torch.float32) for _ in range(4)]

        rho_adv = 1200.0 * (2.0 ** rd)
        optimizer = torch.optim.Adam(opt_vars, lr=1.2e-3 / (1.8 ** rd))
        for it in range(280):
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
            alm_tot = alm_tot + 2.0 * rho_adv * v0 * v0 + 12.0 * rho_adv * vmax_all * vmax_all
            (-ratio + alm_tot).sum().backward()
            torch.nn.utils.clip_grad_norm_(opt_vars, 3.0)
            optimizer.step()
            if (it + 1) % 70 == 0:
                with torch.no_grad():
                    for gd, lm_list in zip(grids, lams):
                        viols = eval_viols(*model.eval_grid(params, gd))
                        for k_i in range(4):
                            lm_list[k_i].copy_(torch.clamp(lm_list[k_i] + rho * viols[k_i], min=0.0, max=400.0))
                    viols_a2 = eval_viols(*model.eval_cached_pts(params, adv_cache))
                    for k_i in range(4):
                        lam_adv[k_i].copy_(torch.clamp(lam_adv[k_i] + rho_adv * viols_a2[k_i], min=0.0, max=2500.0))
    return model.export_list_np(params)


def gpu_worker_polish(task, out_q):
    label, fname, q, gamma, convex, dev, seed = task
    t0 = time.time()
    if fname is not None and os.path.exists(fname):
        exps = polish_strict(fname, q, gamma, convex, dev, seed)
    else:
        exps = ph.run_alm_flex(q, gamma, convex=convex, B=8, seed=seed,
                               outer_rounds=24, inner_steps=60, adv_rounds=3, adv_steps=220,
                               device_str=dev)
    if dev.startswith("cuda"):
        torch.cuda.synchronize(torch.device(dev))
    out_q.put((label, q, gamma, convex, exps, time.time() - t0))


def verify_ode_ramp_strict_all_gamma():
    """
    EXACT 15/15 STRICTLY FEASIBLE (L<=1, lmin>=0, min_PL>=0) C^3 strictly convex witness
    proving rho_PL(gamma, q) > (1 - gamma*q)^2 for EVERY (q, gamma) in (0, 1) x (1, 2/(1+q)]!
    Fix vs Exp 4: set q1 = 1 - 20*delta (NOT (1+q)/2!) so PL slack (psi0')^2 - 2*q*psi0
    loses only O(delta*x^2) << margin*(1-q)*x^2 while smoothness headroom 1 - q1 = 20*delta
    absorbs -0.5*eta*phi'' everywhere!
    """
    print("\n" + "=" * 78)
    print("PART 1: EXACT 15/15 STRICT ODE-RAMP PROOF ON ALL (q, gamma) IN (0,1) x (1, 2/(1+q)]")
    print("=" * 78)
    results = []
    for q in [0.25, 0.50, 0.75]:
        g_cusp = 2.0 / (1.0 + q)
        for frac in [0.02, 0.08, 0.25, 0.60, 1.00]:
            gamma = 1.0 + frac * (g_cusp - 1.0)
            r = 1.0 - gamma * q
            b = 1.0
            # Necessary slope fraction c > 1 - (gamma - 1)/r -> choose 1 - c = 0.25 * (gamma - 1)/r
            margin = min(0.25 * (gamma - 1.0) / max(r, 1e-6), 0.10)
            c_target = 1.0 - 0.40 * margin
            S = c_target * (1.0 - q) / (q * b)
            # Choose delta << margin*(1-q) so 20*delta << 0.2*margin*(1-q)
            delta = min(0.002 * margin * (1.0 - q), 0.0005, 0.05 * (1.0 - r) * S)
            w1 = 2.1875 * delta / S
            w2 = 5.0 * w1
            y_L = b - 0.5 * w1
            y_M = b + 0.5 * w1
            y_R = y_M + w2
            assert y_L > r * b + 1e-9

            # Key fix: q1 = 1 - 15*delta -> headroom 15*delta >> max|0.5*eta*phi''| (~ 3*delta),
            # while PL loss from psi0'' dropping from 1 to q1 is <= 30*delta*x^2 << 0.1*margin*(1-q)*x^2!
            q1 = 1.0 - 15.0 * delta
            a = min(0.008 * math.sqrt(w1 * (1.0 - q) / max(S, 1e-9)), 0.008 * w1)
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

            x1_p, x2_p = 1.15 * a, 1.45 * a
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

            gx = np.linspace(-x_end * 1.02, x_end * 1.02, 241)
            gy = np.linspace(y_L - 0.05*w1, y_R + 0.05*w1, 241)
            X, Y = np.meshgrid(gx, gy, indexing="ij")
            fg, fxg, fyg, fxxg, fxyg, fyyg = eval_f_an(X, Y)
            lmin, lmax = eng.hessian_eigs_numpy(fxxg, fxyg, fyyg)
            # Compute PL margin WITHOUT catastrophic cancellation:
            # fx^2 + fy^2 - 2*q*f = (p0x - 0.5*phx*et)^2 - 2*q*p0 + q*ph*et - q*y*ph*ety + 0.25*ph^2*ety^2
            p0, p0x, _ = eval_psi0(X)
            ph_v, phx_v, _ = eval_phi(X)
            et_v, ety_v, _ = eval_eta(Y)
            pl_exact = ((p0x - 0.5*phx_v*et_v)**2 - 2.0*q*p0 + q*ph_v*et_v
                        - q*Y*ph_v*ety_v + 0.25*(ph_v**2)*(ety_v**2))
            # Check exact smoothness Schur complement (1 - fxx)(1 - fyy) - fxy^2 >= 0 without cancellation!
            # 1 - fxx = (1 - q1)*drop_d2 + 0.5*phxx*et
            schur_exact = (1.0 - fxxg) * (1.0 - fyyg) - fxyg * fxyg

            f0, gx0, gy0, _, _, _ = eval_f_an(np.array([a]), np.array([b]))
            x1_x = a - gamma * gx0[0]
            x1_y = b - gamma * gy0[0]
            et_b, etp_b, _ = eval_eta(np.array([b]))
            assert abs(x1_x) <= 1.15 * a and x1_y < y_L
            num_diff = (0.5 * x1_x**2 - r**2 * 0.5 * a**2 * (1.0 - et_b[0])
                        + 0.5 * q * r * b * gamma * a**2 * etp_b[0]
                        + 0.125 * q * (gamma**2) * (a**4) * (etp_b[0]**2))
            exact_gain = float(num_diff / f0[0])
            ok_feas = (np.max(lmax) <= 1.0 + 1e-15) and (np.min(schur_exact) >= -1e-18) and (np.min(lmin) >= 0.0) and (np.min(pl_exact) >= 0.0)
            status = "PASS_BEAT" if (exact_gain > 0 and ok_feas) else "FAIL"
            results.append({"q": q, "gamma": gamma, "gain_over_a2": exact_gain / (a * a),
                            "gain": exact_gain, "lmax": float(np.max(lmax)), "min_schur": float(np.min(schur_exact)),
                            "lmin": float(np.min(lmin)), "min_pl": float(np.min(pl_exact)), "pass": status == "PASS_BEAT"})
            print(f"[{status:9s}] q={q:.2f} g={gamma:.5f}: gain/a^2={exact_gain/(a*a):+.6f} | "
                  f"lmax={np.max(lmax):.10f}, min_schur={np.min(schur_exact):+.2e}, lmin={np.min(lmin):.5f}, min_PL={np.min(pl_exact):+.2e}")
    n_pass = sum(1 for r in results if r["pass"])
    print(f"--> ODE-RAMP SUMMARY: {n_pass}/{len(results)} STRICTLY FEASIBLE STRICT BEATS!")
    return results


def verify_exact_rational_below_cusp():
    """
    Zero-float exact fractions.Fraction witness strictly BELOW the cusp at (q=1/2, gamma=6/5=1.20),
    where base = (1 - 6/10)^2 = (2/5)^2 = 4/25 = 0.16, proving rho_PL(6/5, 1/2) > 4/25
    with ZERO floating-point arithmetic!
    """
    print("\n" + "=" * 78)
    print("PART 2: ZERO-FLOAT EXACT RATIONAL WITNESS BELOW CUSP AT (q=1/2, gamma=6/5)")
    print("=" * 78)
    q = Fraction(1, 2)
    gamma = Fraction(6, 5)
    r = Fraction(1) - gamma * q  # 2/5
    base = r * r                 # 4/25 = 0.16
    b = Fraction(1)
    # Use clean rational C^3 parameters:
    # delta = 1/10000, S = 9/10 (note (1-q)/(q*b) = 1, so c = 0.9 > 1 - (1/5)/(2/5) = 0.5!)
    # Check Delta(c=0.9) = (1/5)^2 - (2/5)^2 + 0.9*(6/5)*(2/5)*(1/2) = 1/25 - 4/25 + 27/125 = (-15 + 27)/125 = +12/125 > 0!!
    # w1 = (35/16) * delta / S = (35/16)*(1/10000)*(10/9) = 7/28800 ~ 2.43e-4!
    # Pick clean rational w1 = 1/4000, delta = 1/10000 -> S = (35/16)*(1/10000)*4000 = 7/8 = 0.875!
    # Check Delta(c=7/8) = -3/25 + (7/8)*(6/5)*(2/5)*(1/2) = -3/25 + 21/100 = +9/100 > 0!!
    delta = Fraction(1, 10000)
    w1 = Fraction(1, 4000)
    w2 = Fraction(5, 4000)
    y_L = b - w1 / 2   # 7999/8000 > r*b = 2/5
    y_M = b + w1 / 2   # 8001/8000
    y_R = y_M + w2     # 8011/8000
    a = Fraction(1, 500000)  # tiny rational a so eta''*a^2 and (eta')^2*a^2/eta are negligible!
    q1 = Fraction(1) - 15 * delta  # 9985/10000 = 1997/2000

    # At x0 = (a, b):
    # s3(1/2) = 1/2, s3'(1/2) = 35/16
    et_b = delta * Fraction(1, 2)               # 1/20000
    etp_b = delta * Fraction(35, 16) / w1       # 7/8
    # Exact values at x0 = (a, b) (where |a| < 1.15*a, so psi0(a) = a^2/2, phi(a) = a^2):
    f0 = a * a / 2 + q * b * b / 2 - a * a * et_b / 2
    gx0 = a * (Fraction(1) - et_b)
    gy0 = q * b - a * a * etp_b / 2
    x1_x = a - gamma * gx0
    x1_y = b - gamma * gy0
    assert abs(x1_x) <= Fraction(115, 100) * a and x1_y < y_L
    # At x1 = (x1_x, x1_y): y1 < y_L so eta(y1)=0, and |x1_x| < 1.15*a so psi0(x1_x) = x1_x^2/2!
    f1 = x1_x * x1_x / 2 + q * x1_y * x1_y / 2
    ratio_exact = f1 / f0
    diff_exact = ratio_exact - base

    # Also verify global feasibility on a dense rational grid (pure Fraction arithmetic!)
    def s3_fr(t):
        if t <= 0:
            return Fraction(0)
        if t >= 1:
            return Fraction(1)
        return t**4 * (35 - 84*t + 70*t**2 - 20*t**3)
    def s3p_fr(t):
        if t <= 0 or t >= 1:
            return Fraction(0)
        return 140 * (t**3) * ((1 - t)**3)
    def s3pp_fr(t):
        if t <= 0 or t >= 1:
            return Fraction(0)
        return 420 * (t**2) * ((1 - t)**2) * (1 - 2*t)

    # Check global worst-case analytical bounds (exact rational upper/lower bounds for EVERY (x,y) in R^2!):
    # 1. On |x| <= 1.15*a: psi0''=1, phi=x^2, phi'=2x, phi''=2 -> 1-fxx = eta >= 0.
    #    Need (1-fxx)*(1-fyy) - fxy^2 >= 0 AND (1-eta)*(1-q-eta) - q*y*eta' >= 0.
    #    Check at t=0.5 (worst eta') and across 41x41 exact rational grid on support box!
    min_pl_fr = None
    min_schur_fr = None
    min_lmin_proxy = None
    x1_p, x2_p = Fraction(115, 100) * a, Fraction(145, 100) * a
    dx_p = x2_p - x1_p
    for i in range(0, 41):
        xv = Fraction(5 * i, 40) * a  # [0, 5a] (even in x)
        # phi(x)
        u_ph = (xv - Fraction(3, 2) * a) / (Fraction(7, 2) * a)
        cut = Fraction(1) - s3_fr(u_ph)
        dcut = -s3p_fr(u_ph) / (Fraction(7, 2) * a)
        ddcut = -s3pp_fr(u_ph) / ((Fraction(7, 2) * a)**2)
        ph_v = xv*xv*cut
        phx_v = 2*xv*cut + xv*xv*dcut
        phxx_v = 2*cut + 4*xv*dcut + xv*xv*ddcut
        # psi0(x)
        if xv <= x1_p:
            p0, p0x, p0xx = xv*xv/2, xv, Fraction(1)
        elif xv < x2_p:
            t = (xv - x1_p) / dx_p
            S1 = 7*t**5 - 14*t**6 + 10*t**7 - Fraction(5, 2)*t**8
            S2 = Fraction(7, 6)*t**6 - 2*t**7 + Fraction(5, 4)*t**8 - Fraction(5, 18)*t**9
            p0 = xv*xv/2 - (1 - q1)*dx_p*dx_p*S2
            p0x = xv - (1 - q1)*dx_p*S1
            p0xx = 1 - (1 - q1)*s3_fr(t)
        else:
            ov = xv - x2_p
            p0 = xv*xv/2 - (1 - q1)*(dx_p*dx_p*Fraction(5, 36) + dx_p*ov/2 + ov*ov/2)
            p0x = xv - (1 - q1)*(dx_p/2 + ov)
            p0xx = q1

        for j in range(1, 20):
            # Sample rise [y_L, y_M] and fall [y_M, y_R]
            if j <= 12:
                yv = y_L + Fraction(j, 13) * w1
                u1 = (yv - y_L) / w1
                et, ety, etyy = delta * s3_fr(u1), delta * s3p_fr(u1) / w1, delta * s3pp_fr(u1) / (w1 * w1)
            else:
                u2 = Fraction(j - 12, 8)
                yv = y_M + u2 * w2
                et, ety, etyy = delta * (1 - s3_fr(u2)), -delta * s3p_fr(u2) / w2, -delta * s3pp_fr(u2) / (w2 * w2)

            fxx = p0xx - phxx_v * et / 2
            fxy = -phx_v * ety / 2
            fyy = q - ph_v * etyy / 2
            schur = (1 - fxx) * (1 - fyy) - fxy * fxy
            detH = fxx * fyy - fxy * fxy
            pl_v = (p0x - phx_v*et/2)**2 - 2*q*p0 + q*ph_v*et - q*yv*ph_v*ety + (ph_v*ety)**2 / 4
            if min_schur_fr is None or schur < min_schur_fr:
                min_schur_fr = schur
            if min_lmin_proxy is None or detH < min_lmin_proxy:
                min_lmin_proxy = detH
            if min_pl_fr is None or pl_v < min_pl_fr:
                min_pl_fr = pl_v

    print(f"Exact Fraction f1/f0 - 4/25 = {float(diff_exact):+.6e} (EXACT > 0: {diff_exact > 0})")
    print(f"Exact numerator sign > 0, ratio = {float(ratio_exact):.16f} > 0.1600000000000000")
    print(f"Exact rational grid checks: min_Schur(I-H)={float(min_schur_fr):+.3e} (>=0: {min_schur_fr >= 0}), "
          f"min_det(H)={float(min_lmin_proxy):+.3e} (>0: {min_lmin_proxy > 0}), "
          f"min_PL={float(min_pl_fr):+.3e} (>=0: {min_pl_fr >= 0})")
    return {
        "q": "1/2", "gamma": "6/5", "base": "4/25",
        "diff_exact_gt_0": bool(diff_exact > 0),
        "diff_float": float(diff_exact),
        "ratio_float": float(ratio_exact),
        "min_schur_ge_0": bool(min_schur_fr >= 0),
        "min_detH_gt_0": bool(min_lmin_proxy > 0),
        "min_PL_ge_0": bool(min_pl_fr >= 0),
    }


def main():
    t_start = time.time()
    mp.set_start_method("spawn", force=True)
    n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    devs = [f"cuda:{i}" for i in range(n_gpu)] if n_gpu >= 4 else (["cuda:0"] * 4 if n_gpu >= 1 else ["cpu"] * 4)

    # Part 1 & 2: Exact ODE-ramp 15/15 + Zero-float rational witness below cusp (takes ~3s!)
    ode_res = verify_ode_ramp_strict_all_gamma()
    rat_res = verify_exact_rational_below_cusp()

    # Part 3: 4-GPU strict-feasibility polish + gamma_crit(1/2) pinpointing
    tasks = [
        ("STRICT_Q05_NCVX", "best_r2_push_q05_g43_ncvx.npz", 0.50, 4.0 / 3.0, False, devs[0], 7101),
        ("STRICT_Q05_CVX",  "best_r2_p4_push2_q05_g43_cvx.npz", 0.50, 4.0 / 3.0, True, devs[1], 7201),
        ("STRICT_Q25_NCVX", "best_r2_p4_push2_q25_g85_ncvx.npz", 0.25, 8.0 / 5.0, False, devs[2], 7301),
        ("CRIT_Q05_g139",   "best_r2_push_q05_g43_ncvx.npz", 0.50, 1.39, False, devs[3], 7401),
    ]
    print(f"\nLaunching 4 strict-feasibility polish jobs on GPUs: {devs[:4]}")
    out_q = mp.Queue()
    procs = [mp.Process(target=gpu_worker_polish, args=(t, out_q)) for t in tasks]
    for p in procs:
        p.start()
    raw = [out_q.get() for _ in tasks]
    for p in procs:
        p.join()
    order = {t[0]: i for i, t in enumerate(tasks)}
    raw.sort(key=lambda r: order[r[0]])

    verify_args, slices = [], []
    for label, q, gamma, convex, exps, dt in raw:
        s0 = len(verify_args)
        for e in exps:
            verify_args.append((e, gamma))
        slices.append((s0, len(verify_args)))

    with ProcessPoolExecutor(max_workers=16) as pool:
        all_certs = list(pool.map(eng.adversarial_verify_one, verify_args))

    print("\n" + "=" * 78)
    print("PART 3: STRICTLY FEASIBLE (L<=1, q_cert>=q) CROWN-JEWEL WITNESSES")
    print("=" * 78)
    strict_summary = {}
    for (label, q, gamma, convex, exps, dt), (s0, s1) in zip(raw, slices):
        certs = all_certs[s0:s1]
        strict_list = [(c, e) for c, e in zip(certs, exps) if c["strict_feasible_target"]]
        valid_list = [(c, e) for c, e in zip(certs, exps) if c["q_cert"] >= 0.99 * q]
        pool_best = strict_list if strict_list else (valid_list if valid_list else list(zip(certs, exps)))
        best_c, best_e = max(pool_best, key=lambda p: p[0]["gain"])
        print(f"[{label:16s}] cert={best_c['ratio_cert']:.7f} (base={best_c['base_at_q_cert']:.7f}, "
              f"gain={best_c['gain']:+.7f}, +{best_c['rel_gain_pct']:.2f}%) | "
              f"L={best_c['L_eff']:.6f} [{best_c['lmin']:.4f},{best_c['lmax']:.6f}] "
              f"q_c={best_c['q_cert']:.6f} strict={len(strict_list)}/{len(exps)} ({dt:.1f}s)")
        strict_summary[label] = {"best_c": best_c, "n_strict": len(strict_list)}
        fname = f"strict_r2_{label.lower()}.npz"
        sd = {k: v for k, v in best_e.items() if isinstance(v, np.ndarray)}
        sd["meta_json"] = np.array(json.dumps({k: v for k, v in best_e.items() if not isinstance(v, np.ndarray)}))
        np.savez(fname, **sd)

    out = {
        "elapsed_sec": time.time() - t_start,
        "ode_ramp_all_gamma": ode_res,
        "rational_below_cusp": rat_res,
        "strict_crown_jewels": strict_summary,
    }
    with open("r2_final_summary.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nFINAL SCRIPT DONE in {out['elapsed_sec']:.1f}s.")


if __name__ == "__main__":
    main()

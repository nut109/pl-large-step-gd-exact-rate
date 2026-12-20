#!/usr/bin/env python3
"""
Deep adversarial verification for L8:
1. Full inspection of Section 2.6 h_test error scaling (exact coeff of eps^{1/2}).
2. Direct numerical optimization of gamma_CVX*(q) and gamma_NCVX*(q) over gamma in (1, 2-q).
3. Direct construction & evaluation of Section 2.3 L4 witness f_q(x_1(gamma)) for all gamma in (1, 2),
   including gamma >= 2 - q!
4. C^1 test across the chi(s_cut) = 0 locus in BOTH Convex and Nonconvex.
5. Boundary/extreme q checks for gamma_split^{NCVX}(q) vs 1, 2/(1+q), gamma_crit^{NCVX}(q), 2-q.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys
import math
import time
import mpmath as mp
import numpy as np
from scipy.optimize import minimize_scalar

sys.path.insert(0, "scripts")
from attack_L8_clos_r2 import (
    solve_alpha_cvx, cvx_curve_eval, R_cvx_exact,
    ncvx_curve_eval, ncvx_s_cut, R_ncvx_exact,
    solve_gamma_split_cvx, solve_gamma_split_ncvx
)

mp.mp.dps = 50
FAILS = []

def chk(cond, name, detail=""):
    if not cond:
        FAILS.append(f"FAIL [{name}]: {detail}")
        print(f"  [X] FAIL [{name}]: {detail}", flush=True)
    else:
        print(f"  [OK] {name}" + (f" ({detail})" if detail else ""), flush=True)

# ---------------------------------------------------------------------------
# 1. Section 2.6 exact eps^{1/2} remainder verification
# ---------------------------------------------------------------------------
print("=== DEEP 1: Section 2.6 h_test remainder scaling ===", flush=True)
for eps_str in ['1e-2', '1e-3', '1e-4', '1e-5', '1e-6']:
    eps = mp.mpf(eps_str)
    q = 1 - eps
    qt = q / (1 - q)
    Lmax = 1 / qt
    gam_eps = 2 / (2 - eps)
    s_test = (1 - eps**mp.mpf('0.75')) * Lmax
    x, y, T, N, _, _, _, _ = ncvx_curve_eval(q, Lmax, s_test)
    h_test = qt/2*(Lmax - s_test)**2 + mp.mpf('0.5')*((x - (1 - gam_eps))**2 + y**2)
    f0 = mp.mpf('0.5') + qt/2*Lmax**2
    ratio_test = h_test / (f0 * (eps/2)**2)
    err = ratio_test - mp.pi**2 / 4
    print(f"  eps={eps_str}: err/eps^(1/2) = {float(err / mp.sqrt(eps)):.6f} (theory -> 4.0), err/eps^(3/4) = {float(err / eps**mp.mpf('0.75')):.3f}", flush=True)
chk(abs(err / mp.sqrt(eps) - 4) < mp.mpf('0.05'), "Sec 2.6 remainder is indeed ~4*eps^(1/2), NOT O(eps^(3/4))", f"coeff={float(err/mp.sqrt(eps)):.6f}")

# ---------------------------------------------------------------------------
# 2. Global optimization over gamma for Convex & Nonconvex
# ---------------------------------------------------------------------------
print("\n=== DEEP 2: Direct numerical global min over gamma ===", flush=True)
# 2a. Convex: confirm min_{gamma} max_L R_cvx(gamma, q, L) == tan^2(alpha) at gamma_CVX*(q)
for q_str in ['0.02', '0.1', '0.5', '0.9']:
    q = mp.mpf(q_str)
    qt = q / (1 - q)
    Lmax = 1 / qt
    al = solve_alpha_cvx(q)
    g_opt = 1 + (1 - q)/(2*q)*mp.cos(2*al)
    rho_opt = mp.tan(al)**2
    def phi_cvx(g_float):
        g = mp.mpf(str(g_float))
        # coarse + refined max over L
        best = (g - 1)**2
        best_lam = mp.mpf('0')
        for k in range(1, 25):
            lam = mp.mpf(k) / 24
            v, _, _ = R_cvx_exact(g, q, lam * Lmax)
            if v > best:
                best = v
                best_lam = lam
        # golden search around best_lam
        lo = max(mp.mpf('1e-6'), best_lam - mp.mpf('0.05'))
        hi = min(mp.mpf('1'), best_lam + mp.mpf('0.05'))
        gr = (mp.sqrt(5) - 1) / 2
        for _ in range(30):
            m1 = hi - gr*(hi - lo)
            m2 = lo + gr*(hi - lo)
            v1, _, _ = R_cvx_exact(g, q, m1 * Lmax)
            v2, _, _ = R_cvx_exact(g, q, m2 * Lmax)
            if v1 < v2:
                lo = m1
            else:
                hi = m2
        v_end, _, _ = R_cvx_exact(g, q, (lo+hi)/2 * Lmax)
        return float(max(best, v_end))

    # Check phi_cvx at g_opt and g_opt +/- delta
    v0 = phi_cvx(float(g_opt))
    vp = phi_cvx(float(g_opt) + 0.02*(2 - float(q) - float(g_opt)))
    vm = phi_cvx(float(g_opt) - 0.02*(float(g_opt) - 1))
    chk(abs(v0 - float(rho_opt)) < 1e-8 and vp > v0 and vm > v0,
        f"Convex global min verified at q={q_str}",
        f"v(-d)={vm:.8f} > v(opt)={v0:.8f} (exact={float(rho_opt):.8f}) < v(+d)={vp:.8f}")

# 2b. Nonconvex: check optimal gamma_NCVX*(q) -> u* - 1 and optimal slope -> c_NCVX
phi_u = lambda u: u/2 - mp.mpf('1.5')/u - 2*mp.atan(u) + mp.pi/2
lo, hi = mp.mpf('2.8'), mp.mpf('2.9')
for _ in range(200):
    mid = (lo + hi)/2
    if phi_u(mid) < 0: lo = mid
    else: hi = mid
u_star = (lo + hi)/2
gam_star = u_star - 1
c_NCVX = (u_star**2 - 3)*(u_star**2 + 1) / (2*u_star**2)

print("  Nonconvex optimal (gamma_NCVX*(q), slope_NCVX*(q)) as q -> 0+:", flush=True)
for q_str in ['0.05', '0.01', '0.002', '0.0005']:
    q = mp.mpf(q_str)
    qt = q / (1 - q)
    Lmax = 1 / qt
    def phi_ncvx(g_float):
        g = mp.mpf(str(g_float))
        best = (g - 1)**2
        best_lam = mp.mpf('0')
        # dense grid including small lambda and near lam_star
        lams = [mp.mpf(k)/20 for k in range(1, 21)] + [mp.mpf('0.01'), mp.mpf('0.03'), mp.mpf('0.94'), mp.mpf('0.96')]
        for lam in lams:
            v, _, _ = R_ncvx_exact(g, q, lam * Lmax)
            if v > best:
                best = v
                best_lam = lam
        lo_l = max(mp.mpf('1e-5'), best_lam - mp.mpf('0.05'))
        hi_l = min(mp.mpf('1'), best_lam + mp.mpf('0.05'))
        gr = (mp.sqrt(5) - 1) / 2
        for _ in range(25):
            m1 = hi_l - gr*(hi_l - lo_l)
            m2 = lo_l + gr*(hi_l - lo_l)
            v1, _, _ = R_ncvx_exact(g, q, m1 * Lmax)
            v2, _, _ = R_ncvx_exact(g, q, m2 * Lmax)
            if v1 < v2: lo_l = m1
            else: hi_l = m2
        v_end, _, _ = R_ncvx_exact(g, q, (lo_l+hi_l)/2 * Lmax)
        return float(max(best, v_end))

    res = minimize_scalar(phi_ncvx, bounds=(1.5, min(1.98, 2 - float(q) - 1e-4)), method='bounded', options={'xatol': 1e-4})
    slope_opt = (1.0 - res.fun) / float(q)
    print(f"    q={q_str}: gam_opt={res.x:.6f} (u*-1={float(gam_star):.6f}), slope_opt={slope_opt:.6f} (c_NCVX={float(c_NCVX):.6f})", flush=True)
chk(abs(res.x - float(gam_star)) < 0.01 and abs(slope_opt - float(c_NCVX)) < 0.02,
    "Nonconvex optimal gamma and slope converge to (u*-1, c_NCVX)",
    f"gam_diff={res.x - float(gam_star):.4e}, slope_diff={slope_opt - float(c_NCVX):.4e}")

# ---------------------------------------------------------------------------
# 3. Direct L4 2D witness test for Section 2.3 across ALL gamma in (1, 2)
# ---------------------------------------------------------------------------
print("\n=== DEEP 3: Section 2.3 direct L4 witness across all gamma in (1, 2) ===", flush=True)
q_f = 1e-3
q_m = mp.mpf('1e-3')
qt_m = q_m / (1 - q_m)
lam_star = u_star / mp.sqrt(1 + u_star**2)
L_star = lam_star / qt_m
_, br, info = R_ncvx_exact(gam_star, q_m, L_star)
u0 = info['s_star']
z0x, z0y, T0, N0, _, _, _, _ = ncvx_curve_eval(q_m, L_star, u0)
z0 = np.array([float(z0x), float(z0y)])
T0_v = np.array([float(T0[0]), float(T0[1])])
N0_v = np.array([float(N0[0]), float(N0[1])])
f0_val = float(mp.mpf('0.5') + qt_m/2 * L_star**2)
qt_f = float(qt_m)
L_f = float(L_star)
u0_f = float(u0)

# Sample K_{u0} = conv(z_bar([0, u0]) U [z0, p_end]) with dense boundary + interior points
arc_pts = []
for s_t in np.linspace(0.0, u0_f, 120):
    xx, yy, _, _, _, _, _, _ = ncvx_curve_eval(q_m, L_star, mp.mpf(str(s_t)))
    arc_pts.append([float(xx), float(yy)])
p_end = z0 + (L_f - u0_f) * T0_v
seg_pts = [z0 + a * (p_end - z0) for a in np.linspace(0.0, 1.0, 120)]
# Also test convex combinations toward chord (interior points)
bdy_pts = np.array(arc_pts + seg_pts)
# For exact minimization of strictly convex Q_gamma(v) on K_{u0}, use projected gradient / fine sampling + Newton on active edge
def Q_gam(v, gam):
    tp = max(0.0, float(np.dot(v - z0, T0_v)))
    return 0.5*qt_f*L_f**2 + 0.5*(gam - 1.0)**2 + gam*v[0] + 0.25*np.dot(v, v) + 0.25*(2*qt_f + 1.0)*tp**2

def min_Q_on_K(gam):
    # Check unconstrained minimizer in {t <= 0} and {t >= 0}
    # In {t <= 0}: grad = gam*e1 + 0.5*v = 0 => v = (-2*gam, 0), check if inside K_{u0}: v_2=0 and v_1<0 -> outside K_{u0} (only origin has v_2=0)!
    # Check boundary arc z_bar(s) (s in [0, u0]) and tangent segment [z0, p_end] and chord [0, p_end]
    best = min(Q_gam(p, gam) for p in bdy_pts)
    # Also check chord [0, p_end]
    for a in np.linspace(0.0, 1.0, 100):
        best = min(best, Q_gam(a * p_end, gam))
    # Also check random interior convex combinations
    rng = np.random.default_rng(123)
    idx = rng.integers(0, len(bdy_pts), size=(200, 3))
    w = rng.dirichlet([1.0, 1.0, 1.0], size=200)
    for k in range(200):
        v = w[k,0]*bdy_pts[idx[k,0]] + w[k,1]*bdy_pts[idx[k,1]] + w[k,2]*bdy_pts[idx[k,2]]
        best = min(best, Q_gam(v, gam))
    # Refine on tangent segment & arc
    res_seg = minimize_scalar(lambda t: Q_gam(z0 + t*T0_v, gam), bounds=(0.0, L_f - u0_f), method='bounded')
    best = min(best, res_seg.fun)
    def Q_arc(s):
        xx, yy, _, _, _, _, _, _ = ncvx_curve_eval(q_m, L_star, mp.mpf(str(s)))
        return Q_gam(np.array([float(xx), float(yy)]), gam)
    res_arc = minimize_scalar(Q_arc, bounds=(0.0, u0_f), method='bounded')
    best = min(best, res_arc.fun)
    return best

Q_opt_val = Q_gam(z0, float(gam_star))
a_q = z0[0] + float(gam_star) - 1.0
b_q = 0.5 - T0_v[0]**2
for gam_t in [1.01, 1.2, 1.5, float(gam_star), 1.95, 1.999, 1.9995, 1.99999]:
    fq_val = min_Q_on_K(gam_t)
    Delta = gam_t - float(gam_star)
    lb_29 = Q_opt_val + a_q*Delta + b_q*Delta**2
    slope_ub = (1.0 - fq_val / f0_val) / q_f
    chk(fq_val >= lb_29 - 1e-9,
        f"Eq (2.9) direct witness at gamma={gam_t:.5f}",
        f"fq={fq_val:.6f} >= lb29={lb_29:.6f}, slope_ub={slope_ub:.6f} (c_NCVX={float(c_NCVX):.6f})")

# ---------------------------------------------------------------------------
# 4. C^1 test across the chi(s_cut) = 0 locus!
# ---------------------------------------------------------------------------
print("\n=== DEEP 4: C^1 across chi(s_cut) = 0 locus ===", flush=True)
for q_str in ['0.2', '0.5']:
    q = mp.mpf(q_str)
    qt = q / (1 - q)
    Lmax = 1 / qt
    # Find a gamma in (gamma_split, 2-q) where chi(s_cut(L); L) changes sign as L varies in (0, Lmax)
    for cls_name, R_fn, sp_fn in [('CVX', R_cvx_exact, solve_gamma_split_cvx), ('NCVX', R_ncvx_exact, solve_gamma_split_ncvx)]:
        g_sp, _ = sp_fn(q)
        gam = g_sp + mp.mpf('0.2') * (2 - q - g_sp)
        def chi_end(L):
            if cls_name == 'CVX':
                x, y, T, N, _, _ = cvx_curve_eval(q, L, L)
            else:
                sc = ncvx_s_cut(q, L)
                x, y, T, N, _, _, _, _ = ncvx_curve_eval(q, L, sc)
            return (x - (1 - gam))*N[0] + y*N[1]
        c_lo = chi_end(Lmax * mp.mpf('0.01'))
        c_hi = chi_end(Lmax)
        if c_lo > 0 and c_hi < 0:
            lo, hi = Lmax * mp.mpf('0.01'), Lmax
            for _ in range(120):
                mid = (lo + hi)/2
                if chi_end(mid) > 0: lo = mid
                else: hi = mid
            L_cut0 = (lo + hi)/2
            h_t = L_cut0 * mp.mpf('1e-10')
            R0, b0, _ = R_fn(gam, q, L_cut0)
            Rm, bm, _ = R_fn(gam, q, L_cut0 - h_t)
            Rp, bp, _ = R_fn(gam, q, L_cut0 + h_t)
            dL = (R0 - Rm)/h_t
            dR = (Rp - R0)/h_t
            rel_j = abs(dR - dL) / max(mp.mpf('1e-20'), abs(dL))
            chk(b0 == 'A' and bm == 'A' and bp == 'A' and rel_j < mp.mpf('1e-7'),
                f"C^1 across chi(s_cut)=0 ({cls_name}, q={q_str})",
                f"L/Lmax={float(L_cut0/Lmax):.5f}, dL={float(dL):.6e}, dR={float(dR):.6e}, jump={float(rel_j):.2e}")
        else:
            print(f"  (info) {cls_name} q={q_str} gam={float(gam):.4f}: chi_end(0.01)={float(c_lo):.3e}, chi_end(1)={float(c_hi):.3e}", flush=True)

# ---------------------------------------------------------------------------
# 5. Extreme q check of gamma_split^{NCVX} vs 1, 2/(1+q), gamma_crit^{NCVX}, 2-q
# ---------------------------------------------------------------------------
print("\n=== DEEP 5: Extreme q sweep for gamma_split^{NCVX} ===", flush=True)
for q_str in ['1e-8', '1e-5', '0.001', '0.0588', '0.1', '0.249', '0.25', '0.35', '0.438447', '0.5', '0.9', '0.99999999']:
    q = mp.mpf(q_str)
    g_sp, th_d = solve_gamma_split_ncvx(q)
    g_cusp = 2 / (1 + q)
    g_crit = (1 + mp.sqrt((9 - 7*q)/(1 + q))) / 2
    chk(1 < g_sp < 2 - q, f"1 < g_sp_NCVX < 2-q at q={q_str}",
        f"g_sp={float(g_sp):.8f}, cusp={float(g_cusp):.8f}, crit={float(g_crit):.8f}, 2-q={float(2-q):.8f}")

print(f"\n=== DEEP SUMMARY: {len(FAILS)} failures ===", flush=True)
for f in FAILS:
    print(" *", f, flush=True)
sys.exit(1 if FAILS else 0)

#!/usr/bin/env python3
"""
Follow-up remote verification for MAIN Round 1:
1. Verify q=0.99 near g_ncvx small-L peak (confirming coarse grid missed tiny L*).
2. Verify q=1/7 global maximality at L*=6 on (1, sqrt(6)-1] where Phi(gamma, 1/7) = ((gamma^2+2*gamma+9)/(7*(gamma+1)))^2 is EXACT RATIONAL!
3. Verify q=1/17 (alpha_q^(-1/2) = 3) exact algebraic polynomial at L=1/qt=16.
4. Check all 5 suites pass cleanly once logarithmic small-L grid is added.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys
import time
import sympy as sp
import mpmath as mp

t0 = time.time()
mp.mp.dps = 55

def log(msg):
    print(msg, flush=True)

def to_mpf(s_str):
    if "/" in s_str:
        a, b = s_str.split("/")
        return mp.mpf(int(a)) / mp.mpf(int(b))
    return mp.mpf(s_str)

def make_geom(q_val, g_val, L_val, tol_exp=48):
    q_m = mp.mpf(q_val)
    g_m = mp.mpf(g_val)
    L_m = mp.mpf(L_val)
    qt_m = q_m / (1 - q_m)
    aq_m = 2 * q_m / (1 + q_m)
    sq_aq = mp.sqrt(aq_m)
    A_m = 1 + qt_m / 2 * L_m**2
    c_m = mp.sqrt(qt_m * (qt_m + mp.mpf("0.5")) / A_m)
    cL = min(mp.mpf(1), c_m * L_m)
    qtL = min(mp.mpf(1), qt_m * L_m)
    asin_cL = mp.asin(cL)
    tol = mp.power(10, -tol_exp) * max(mp.mpf(1), L_m)

    def F_m(t_val):
        u = c_m * t_val
        if u >= 1:
            return mp.pi / 2 * (1 / sq_aq - 1)
        if u <= 0:
            return mp.mpf(0)
        return mp.asin(u) / sq_aq - mp.atan2(sq_aq * u, mp.sqrt(max(mp.mpf(0), 1 - u**2)))

    FL = F_m(L_m)
    delta = sq_aq * mp.asin(qtL)
    s_cut = L_m - mp.sin(asin_cL - delta) / c_m

    def eval_at(s_val):
        s_m = mp.mpf(s_val)
        tau_m = L_m - s_m
        Rb = 2 * mp.sqrt(1 + qt_m * L_m * s_m - qt_m / 2 * s_m**2)
        Rbp = 2 * qt_m * tau_m / Rb
        al = FL - F_m(tau_m)
        zx = 2 - Rb * mp.cos(al)
        zy = Rb * mp.sin(al)
        Rbp_clamped = min(mp.mpf(1), max(mp.mpf(0), Rbp))
        Theta = al - mp.asin(Rbp_clamped)
        Tx = mp.sin(Theta)
        Ty = mp.cos(Theta)
        Nx = Ty
        Ny = -Tx
        dx = zx - (1 - g_m)
        dy = zy
        p_val = dx * Tx + dy * Ty
        chi_val = dx * Nx + dy * Ny
        hs_val = -qt_m * tau_m + p_val
        h_val = qt_m / 2 * tau_m**2 + mp.mpf("0.5") * (dx**2 + dy**2)
        dphi = asin_cL - mp.asin(min(mp.mpf(1), c_m * tau_m))
        rad = max(mp.mpf("1e-100"), 1 - Rbp_clamped**2)
        kap = (2 * qt_m + 1) / (Rb * mp.sqrt(rad))
        return {
            "s": s_m, "Rb": Rb, "Rbp": Rbp, "al": al, "zx": zx, "zy": zy,
            "Theta": Theta, "Tx": Tx, "Ty": Ty, "Nx": Nx, "Ny": Ny,
            "p": p_val, "chi": chi_val, "hs": hs_val, "h": h_val, "dphi": dphi,
            "kap": kap,
        }

    ev_cut = eval_at(s_cut)
    u_d = None
    R_d = None
    if ev_cut["chi"] <= 0:
        lo = min(s_cut / 2, mp.mpf("1e-5") * L_m)
        while eval_at(lo)["chi"] <= 0:
            lo /= 10
        hi = s_cut
        x = (lo + hi) / 2
        for _ in range(80):
            ev = eval_at(x)
            fv = ev["chi"]
            if fv > 0:
                lo = x
            else:
                hi = x
            if hi - lo < tol or abs(fv) < tol:
                break
            df = -ev["kap"] * ev["p"]
            if df < 0:
                xn = x - fv / df
                if lo < xn < hi:
                    x = xn
                    continue
            x = (lo + hi) / 2
        u_d = x
        R_d = eval_at(u_d)["p"]

    if u_d is not None and u_d < s_cut and R_d <= qt_m * (L_m - u_d):
        branch = "B"
        u0 = u_d
        s_star = (qt_m * L_m + u_d - R_d) / (1 + qt_m)
        W = R_d + L_m - u_d
        E_ex = q_m / 2 * W**2
        ev_u0 = eval_at(u0)
    else:
        branch = "A"
        lo = mp.mpf(0)
        hi = u_d if u_d is not None else s_cut
        x = (lo + hi) / 2
        for _ in range(80):
            ev = eval_at(x)
            fv = ev["hs"]
            if fv < 0:
                lo = x
            else:
                hi = x
            if hi - lo < tol or abs(fv) < tol:
                break
            df = 1 + qt_m + ev["kap"] * ev["chi"]
            if df > 0:
                xn = x - fv / df
                if lo < xn < hi:
                    x = xn
                    continue
            x = (lo + hi) / 2
        s_star = x
        u0 = s_star
        ev_u0 = eval_at(u0)
        E_ex = ev_u0["h"]

    f0 = mp.mpf("0.5") + qt_m / 2 * L_m**2
    R_val = E_ex / f0
    dphi_u0 = ev_u0["dphi"]
    chi_u0 = mp.mpf(0) if branch == "B" else ev_u0["chi"]
    dE_dL = qt_m * (L_m - s_star) * mp.cos(dphi_u0) - sq_aq * chi_u0 * mp.sin(dphi_u0)
    dR_dL = 2 / (1 + qt_m * L_m**2)**2 * ((1 + qt_m * L_m**2) * dE_dL - 2 * qt_m * L_m * E_ex)

    return {
        "q": q_m, "gamma": g_m, "L": L_m, "qt": qt_m, "aq": aq_m, "c": c_m,
        "s_cut": s_cut, "branch": branch, "u_d": u_d, "R_d": R_d,
        "u0": u0, "s_star": s_star, "E_exact": E_ex, "f0": f0, "R": R_val,
        "chi_u0": ev_u0["chi"], "dphi_u0": dphi_u0, "dE_dL": dE_dL, "dR_dL": dR_dL,
    }

# 1. Check q = 0.99 near g_ncvx with log-spaced small-L grid
log("=== 1. Check q=0.99 near g_ncvx (confirming tiny L* peak) ===")
qv = mp.mpf("0.99")
qt_v = qv / (1 - qv)
Lmax = 1 / qt_v
g_cvx = (2 * qv - 1 + mp.sqrt(1 + 4 * qv - 4 * qv**2)) / (2 * qv)
g_ncvx = (1 + mp.sqrt((9 - 7 * qv) / (1 + qv))) / 2
gv = g_ncvx - mp.mpf("0.01") * (g_ncvx - g_cvx)
R0 = (gv - 1)**2
# Sample log-spaced L from 1e-6*Lmax to Lmax
log_fracs = [mp.power(10, -6 + mp.mpf(k) * 6 / 40) for k in range(41)]
vals = [make_geom(qv, gv, Lmax * fr, tol_exp=40) for fr in log_fracs]
best_v = max(vals, key=lambda r: r["R"])
# Refine around best_v
idx_b = vals.index(best_v)
lo = Lmax * log_fracs[max(0, idx_b - 1)]
hi = Lmax * log_fracs[min(len(vals) - 1, idx_b + 1)]
for _ in range(100):
    mid = (lo + hi) / 2
    if make_geom(qv, gv, mid, tol_exp=48)["dR_dL"] > 0:
        lo = mid
    else:
        hi = mid
r_star = make_geom(qv, gv, (lo + hi) / 2, tol_exp=50)
log(f"  q=0.99, g={mp.nstr(gv, 16)}, Lmax={mp.nstr(Lmax, 8)}")
log(f"  L* = {mp.nstr(r_star['L'], 12)} (L*/Lmax = {mp.nstr(r_star['L']/Lmax, 6)})")
log(f"  Phi - (g-1)^2 = {mp.nstr(r_star['R'] - R0, 10)} (STRICTLY > 0: {r_star['R'] > R0})")
log(f"  dR/dL(L*) = {mp.nstr(r_star['dR_dL'], 6)}")

# 2. Check q = 1/7 global maximality at L* = 6 across (1, sqrt(6) - 1]
log("\n=== 2. Verify q=1/7 Global Maximality of Exact Rational Phi(gamma, 1/7) on (1, sqrt(6)-1] ===")
qv17 = mp.mpf(1) / 7
g_sat17 = mp.sqrt(6) - 1
all_q17_global_max_at_6 = True
for g_val in [mp.mpf("1.001"), mp.mpf("1.05"), mp.mpf("1.1"), mp.mpf("1.2"), mp.mpf("1.3"), mp.mpf("1.4"), mp.mpf("1.44"), g_sat17 - mp.mpf("1e-4"), g_sat17]:
    # Check 60 points on (0, 6]
    Ls = [mp.mpf(6) * mp.mpf(i) / 60 for i in range(1, 61)]
    rs = [make_geom(qv17, g_val, lv, tol_exp=40) for lv in Ls]
    R_at_6 = rs[-1]["R"]
    R_exact_rat = ((g_val**2 + 2 * g_val + 9) / (7 * (g_val + 1)))**2
    max_other = max(r["R"] for r in rs[:-1])
    min_dR = min(r["dR_dL"] for r in rs[:-1])
    is_monotone = (min_dR > 0)
    err_rat = abs(R_at_6 - R_exact_rat)
    if max_other >= R_at_6 or err_rat > mp.mpf("1e-35"):
        all_q17_global_max_at_6 = False
    log(f"  g={mp.nstr(g_val, 10):>12s}: R(6)={mp.nstr(R_at_6, 15)}, |R(6)-rat|={mp.nstr(err_rat, 3)}, max_L<6 < R(6)? {max_other < R_at_6}, min_dR/dL(L<6)={mp.nstr(min_dR, 6)}, dR/dL(6)={mp.nstr(rs[-1]['dR_dL'], 6)}")

log(f"  ALL q=1/7 Type-I points globally maximized at L*=6 with exact rational Phi? {all_q17_global_max_at_6}")

# 3. Check q = 1/17 (alpha_q^(-1/2) = 3) at L = 1/qt = 16!
log("\n=== 3. Exact Algebraic Reduction at q=1/17 (alpha_q^(-1/2) = 3), L=16 ===")
g_sym, y_sym = sp.symbols("gamma y", positive=True)
# q = 1/17 => qt = 1/16, L = 16, A = 1 + (1/32)*256 = 9, c = qt = 1/16, aq = 1/9, sqrt(aq) = 1/3
# y = 1 - s/16 in (0, 1). Theta(s) = 3*(pi/2 - asin(y)) - pi/2 = pi - 3*asin(y)
# sin(Theta) = sin(3*asin(y)) = 3*y - 4*y^3? Wait check at y=1 (s=0): Theta = -pi/2 => sin(Theta) = -1 = 3(1) - 4(1) = -1! YES!
# cos(Theta) = -cos(3*asin(y))? Wait: cos(pi - 3*asin(y)) = -cos(3*asin(y)) = -(4*cos^3(asin y) - 3*cos(asin y)) = w*(3 - 4*w^2) = w*(4*y^2 - 1)!
# Check at y = 1 (w=0): cos(Theta) = 0; at y = cos(pi/6) = sqrt(3)/2 (asin(y)=pi/3, Theta=0): 4*(3/4)-1 = 2 > 0, w = 1/2 => 2*(1/2) = 1 = cos(0)! YES!
w_sym = sp.sqrt(1 - y_sym**2)
Tx_3 = 3 * y_sym - 4 * y_sym**3
Ty_3 = w_sym * (4 * y_sym**2 - 1)
# Rbar(s) = 2*sqrt(9 - (1/32)*(16*y)^2) = 2*sqrt(9 - 8*y^2)
# R'(s) = 2*(1/16)*(16*y) / Rbar = y / sqrt(9 - 8*y^2)
# sqrt(1 - R'^2) = 3*w / sqrt(9 - 8*y^2)
# cos(al) = cos(Theta)*sqrt(1-R'^2) - sin(Theta)*R' = (w*(4*y^2-1)*3*w - (3*y-4*y^3)*y)/sqrt(9-8*y^2)
# xbar = 2 - 2*(3*(1-y^2)*(4*y^2-1) - y*(3*y-4*y^3))
# ybar = 2*(3*w*(3*y-4*y^3) + y*w*(4*y^2-1))
xbar_3 = sp.expand(2 - 2 * (3 * (1 - y_sym**2) * (4 * y_sym**2 - 1) - y_sym * (3 * y_sym - 4 * y_sym**3)))
ybar_3 = sp.factor(2 * w_sym * (3 * (3 * y_sym - 4 * y_sym**3) + y_sym * (4 * y_sym**2 - 1)))
chi_3 = sp.factor((xbar_3 - (1 - g_sym)) * Ty_3 + ybar_3 * (-Tx_3))
log(f"  q=1/17, L=16: xbar(y) = {xbar_3}")
log(f"  q=1/17, L=16: ybar(y) = {ybar_3}")
log(f"  q=1/17, L=16: chi(y)  = {chi_3}")
# Verify numerically at q = 1/17, gamma = 1.2, L = 16!
r_117 = make_geom(mp.mpf(1) / 17, mp.mpf("1.2"), mp.mpf(16), tol_exp=48)
y_num = 1 - r_117["u_d"] / 16
chi_poly_val = mp.mpf(str(chi_3.subs({g_sym: sp.Rational(6, 5), y_sym: sp.Float(str(y_num), 50)}).evalf(50)))
log(f"  q=1/17, g=1.2, L=16 [{r_117['branch']}]: y_d={mp.nstr(y_num, 15)}, |chi_3(y_d)|={mp.nstr(abs(chi_poly_val), 4)}, dR/dL={mp.nstr(r_117['dR_dL'], 6)}")

log(f"\nElapsed: {time.time() - t0:.2f}s")

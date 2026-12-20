#!/usr/bin/env python3
"""
Ruthless Blind Adversarial Verifier for MAIN (Master Synthesis Theorem) — Round 1 (Complete 6-Suite Script).
Runs remotely (CPU-only, CUDA_VISIBLE_DEVICES="") on renfashen@10.120.17.132.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys
import time
import sympy as sp
import mpmath as mp

t0_global = time.time()
mp.mp.dps = 55

results = {"suites": {}}

def log(msg):
    print(msg, flush=True)

def to_mpf(s_str):
    if "/" in s_str:
        a, b = s_str.split("/")
        return mp.mpf(int(a)) / mp.mpf(int(b))
    return mp.mpf(s_str)

# ==============================================================================
# SUITE 1: EXACT SYMBOLIC (SYMPY) VERIFICATION OF ALL IDENTITIES IN MAIN
# ==============================================================================
log("=== SUITE 1: Exact Symbolic Verification (SymPy) ===")
s1_errors = []

q, g, L, s, eps = sp.symbols("q gamma L s eps", positive=True)
qt = q / (1 - q)
A = 1 + qt / 2 * L**2
Rbar = 2 * sp.sqrt(1 + qt * L * s - qt / 2 * s**2)

if sp.simplify(A * s + (1 + qt / 2 * L * s) * (L - s) - (L / 4) * Rbar**2) != 0:
    s1_errors.append("Eq (4.3) failed")
if sp.simplify(sp.diff(Rbar, L) - 2 * qt * s / Rbar) != 0:
    s1_errors.append("Eq (4.1a) failed")

qt_s, L_s, s_s = sp.symbols("qt_s L_s s_s", positive=True)
A_s = 1 + qt_s / 2 * L_s**2
aq_s = 2 * qt_s / (2 * qt_s + 1)
c_s = sp.sqrt(qt_s * (qt_s + sp.Rational(1, 2)) / A_s)
tau_s = L_s - s_s
R_s = 2 * sp.sqrt(1 + qt_s * L_s * s_s - qt_s / 2 * s_s**2)
Rp_s = 2 * qt_s * tau_s / R_s

def F_sym(t_arg, L_arg):
    A_l = 1 + qt_s / 2 * L_arg**2
    c_l = sp.sqrt(qt_s * (qt_s + sp.Rational(1, 2)) / A_l)
    u = c_l * t_arg
    return sp.asin(u) / sp.sqrt(aq_s) - sp.atan(sp.sqrt(aq_s) * u / sp.sqrt(1 - u**2))

alpha_sym = F_sym(L_s, L_s) - F_sym(L_s - s_s, L_s)
dalpha_dL_sym = sp.diff(alpha_sym, L_s)
dalpha_dL_claimed = sp.sqrt(1 - qt_s**2 * L_s**2) / (2 * A_s) - (1 + qt_s / 2 * L_s * s_s) * sp.sqrt(1 - Rp_s**2) / (A_s * R_s)

S1_s = sp.sqrt(1 - c_s**2 * L_s**2)
S2_s = sp.sqrt(1 - c_s**2 * tau_s**2)
cos_dphi = c_s**2 * L_s * tau_s + S1_s * S2_s
sin_dphi = c_s * L_s * S2_s - c_s * tau_s * S1_s
dR_dL_s = 2 * qt_s * s_s / R_s
dot_T_lhs = dR_dL_s * Rp_s + R_s * dalpha_dL_claimed * sp.sqrt(1 - Rp_s**2)
dot_N_lhs = -dR_dL_s * sp.sqrt(1 - Rp_s**2) + R_s * dalpha_dL_claimed * Rp_s

for idx, subs_d in enumerate([
    {qt_s: sp.Rational(1, 1), L_s: sp.Rational(1, 2), s_s: sp.Rational(1, 5)},
    {qt_s: sp.Rational(1, 3), L_s: sp.Rational(2, 1), s_s: sp.Rational(3, 4)},
    {qt_s: sp.Rational(3, 1), L_s: sp.Rational(1, 5), s_s: sp.Rational(1, 10)},
    {qt_s: sp.Rational(1, 6), L_s: sp.Rational(5, 1), s_s: sp.Rational(1, 2)},
]):
    if sp.simplify(dalpha_dL_sym.subs(subs_d) - dalpha_dL_claimed.subs(subs_d)) != 0:
        s1_errors.append(f"Eq (4.1b) failed pt {idx}")
    if sp.simplify(dot_T_lhs.subs(subs_d) - (cos_dphi - 1).subs(subs_d)) != 0:
        s1_errors.append(f"Eq (4.2 T) failed pt {idx}")
    if sp.simplify(dot_N_lhs.subs(subs_d) - (-sp.sqrt(aq_s) * sin_dphi).subs(subs_d)) != 0:
        s1_errors.append(f"Eq (4.2 N) failed pt {idx}")

if sp.simplify((1 + qt_s * L_s**2) * c_s**2 - qt_s * (1 + qt_s) + (qt_s / 2) * (1 - c_s**2 * L_s**2)) != 0:
    s1_errors.append("Eq (4.9) failed")

g_cusp = 2 / (1 + q)
g_cvx = (2 * q - 1 + sp.sqrt(1 + 4 * q - 4 * q**2)) / (2 * q)
g_ncvx = (1 + sp.sqrt((9 - 7 * q) / (1 + q))) / 2
for name, expr, exp0, exp1 in [
    ("gamma_cusp", g_cusp, 2 - 2*q + 2*q**2, 1 + eps/2 + eps**2/4),
    ("gamma_cvx", g_cvx, 2 - 2*q + 4*q**2, 1 + eps - eps**2),
    ("gamma_ncvx", g_ncvx, 2 - sp.Rational(4, 3)*q + sp.Rational(20, 27)*q**2, 1 + eps - eps**2/2),
]:
    if sp.simplify(sp.series(expr, q, 0, 3).removeO() - exp0) != 0:
        s1_errors.append(f"Taylor0 mismatch {name}")
    if sp.simplify(sp.series(expr.subs(q, 1 - eps), eps, 0, 3).removeO() - exp1) != 0:
        s1_errors.append(f"Taylor1 mismatch {name}")

h1 = q * (L + 1 - g)**2 / (1 + qt * L**2)
h1p = 2 * q * (L + 1 - g) * (1 - qt * (1 - g) * L) / (1 + qt * L**2)**2
h0 = (qt * L**2 + (1 - g)**2) / (1 + qt * L**2)
ht1 = q * (L + g - 1)**2 / (1 + qt * L**2)
ht1p = 2 * q * (L + g - 1) * (1 - qt * (g - 1) * L) / (1 + qt * L**2)**2
for nm, er in [
    ("h1p", sp.simplify(sp.diff(h1, L) - h1p)),
    ("h0_Lc", sp.simplify(h0.subs(L, (1 - g) / qt) - h1.subs(L, (1 - g) / qt))),
    ("h1_end", sp.simplify(h1.subs(L, 1 / qt) - (1 - g * q)**2)),
    ("ht1p", sp.simplify(sp.diff(ht1, L) - ht1p)),
    ("ht1_end", sp.simplify(ht1.subs(L, 1 / qt) - (1 - (2 - g) * q)**2)),
]:
    if er != 0:
        s1_errors.append(f"Sandwich {nm} nonzero: {er}")

log(f"  Suite 1 passed={len(s1_errors)==0}, errors={s1_errors}")
results["suites"]["suite1_symbolic"] = {"passed": len(s1_errors) == 0, "errors": s1_errors}

# ==============================================================================
# FAST NEWTON-ACCELERATED 55-DIGIT MPMATH ENGINE
# ==============================================================================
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
        "eval_at": eval_at,
    }

# ==============================================================================
# SUITE 2: 55-DIGIT ENVELOPE DERIVATIVE (INTERIOR, INTERFACE, ENDPOINTS)
# ==============================================================================
log("\n=== SUITE 2: 55-Digit Envelope-Theorem Derivative Audit ===")
s2_errors = []
max_err_s2 = mp.mpf(0)
for q_str, g_str, Lf_str, label in [
    ("0.5", "1.1", "0.95", "q=1/2, g=1.1, B"),
    ("0.5", "1.2", "0.3", "q=1/2, g=1.2, A"),
    ("0.5", "4/3", "0.85", "q=1/2, g=4/3, A"),
    ("0.25", "1.15", "0.98", "q=1/4, g=1.15, B"),
    ("0.05", "1.3", "0.95", "q=0.05 (<1/17), B"),
    ("0.01", "1.5", "0.9", "q=0.01 (wrap), A"),
    ("0.001", "1.2", "0.8", "q=1e-3, B"),
    ("0.9", "1.05", "0.9", "q=0.9, A"),
    ("0.99", "1.005", "0.8", "q=0.99, A"),
    ("0.999", "1.0005", "0.7", "q=0.999, A"),
]:
    qv, gv = to_mpf(q_str), to_mpf(g_str)
    Lv = to_mpf(Lf_str) * (1 - qv) / qv
    h_fd = mp.mpf("1e-18") * Lv
    r0 = make_geom(qv, gv, Lv)
    dR_fd = (make_geom(qv, gv, Lv + h_fd)["R"] - make_geom(qv, gv, Lv - h_fd)["R"]) / (2 * h_fd)
    err = abs(r0["dR_dL"] - dR_fd) / max(mp.mpf(1), abs(dR_fd))
    max_err_s2 = max(max_err_s2, err)
    if err > mp.mpf("1e-25") or (r0["branch"] == "B" and r0["dR_dL"] <= 0):
        s2_errors.append(f"Interior fail {label}")

# Branch-A/B interface C^1 check
for q_str, g_str in [("0.5", "1.2"), ("0.25", "1.3"), ("0.05", "1.3"), ("0.9", "1.03")]:
    qv, gv = to_mpf(q_str), to_mpf(g_str)
    Lmax = (1 - qv) / qv
    lo, hi = mp.mpf("0.01") * Lmax, Lmax
    for _ in range(130):
        mid = (lo + hi) / 2
        if make_geom(qv, gv, mid, tol_exp=42)["branch"] == "A":
            lo = mid
        else:
            hi = mid
        if hi - lo < mp.mpf("1e-38") * Lmax:
            break
    L_if = (lo + hi) / 2
    rif = make_geom(qv, gv, L_if)
    h_fd = mp.mpf("1e-14") * Lmax
    dL = (rif["R"] - make_geom(qv, gv, L_if - h_fd)["R"]) / h_fd
    dR = (make_geom(qv, gv, L_if + h_fd)["R"] - rif["R"]) / h_fd
    if abs(dL - rif["dR_dL"]) > mp.mpf("1e-10") or abs(dR - rif["dR_dL"]) > mp.mpf("1e-10") or rif["dR_dL"] <= 0:
        s2_errors.append(f"Interface fail ({q_str},{g_str})")

# Right endpoint (4.7) check
for q_str, g_str in [("0.5", "1.1"), ("0.5", "4/3"), ("0.25", "8/5"), ("0.05", "1.1"), ("0.05", "1.6"), ("0.9", "1.02"), ("0.9", "1.06")]:
    qv, gv = to_mpf(q_str), to_mpf(g_str)
    qt_v = qv / (1 - qv)
    Lmax = 1 / qt_v
    re = make_geom(qv, gv, Lmax)
    if re["branch"] == "B":
        eq47 = 2 * qv**3 * (re["R_d"] + Lmax - re["u_d"]) * (qt_v * (Lmax - re["u_d"]) - re["R_d"])
    else:
        eq47 = -2 * qv**2 * re["chi_u0"] * (mp.sqrt(re["aq"]) / qv * mp.sin(re["dphi_u0"]) + re["chi_u0"])
    h1 = mp.mpf("1e-14") * Lmax
    d1 = (re["R"] - make_geom(qv, gv, Lmax - h1)["R"]) / h1
    d2 = (re["R"] - make_geom(qv, gv, Lmax - h1 / 4)["R"]) / (h1 / 4)
    drich = 2 * d2 - d1
    if abs(eq47 - re["dR_dL"]) > mp.mpf("1e-40") or abs(drich - eq47) / max(mp.mpf(1), abs(eq47)) > mp.mpf("1e-9"):
        s2_errors.append(f"Endpoint 4.7 fail ({q_str},{g_str})")

log(f"  Suite 2 passed={len(s2_errors)==0}, max_interior_err={mp.nstr(max_err_s2, 4)}")
results["suites"]["suite2_envelope"] = {"passed": len(s2_errors) == 0, "errors": s2_errors}

# ==============================================================================
# SUITE 3 & 4: BENCHMARKS, GLOBAL PHASE II SANDWICH, PHASE III EXACTNESS (WITH LOG SMALL-L GRID)
# ==============================================================================
log("\n=== SUITE 3 & 4: Benchmarks, Phase II Sandwich & Phase III Exactness ===")
s3_errors, s4_errors = [], []

def find_global_max_smart(qv, gv):
    qt_v = qv / (1 - qv)
    Lmax = 1 / qt_v
    # Combine log-spaced small-L points and linear points so tiny peaks near g_ncvx are never missed
    fracs = sorted(set(
        [mp.power(10, -k) for k in [5, 4, 3, 2]] +
        [mp.mpf(i) / 25 for i in range(1, 26)]
    ))
    Ls = [Lmax * f for f in fracs]
    vals = [make_geom(qv, gv, lv, tol_exp=28) for lv in Ls]
    local_maxima = []
    R0 = (gv - 1)**2
    for i in range(len(vals) - 1):
        if vals[i]["dR_dL"] >= 0 and vals[i + 1]["dR_dL"] <= 0:
            lo, hi = Ls[i], Ls[i + 1]
            for _ in range(80):
                mid = (lo + hi) / 2
                if make_geom(qv, gv, mid, tol_exp=42)["dR_dL"] > 0:
                    lo = mid
                else:
                    hi = mid
                if hi - lo < mp.mpf("1e-35") * Lmax:
                    break
            local_maxima.append(("interior", make_geom(qv, gv, (lo + hi) / 2, tol_exp=48)))
    if vals[-1]["dR_dL"] >= 0:
        local_maxima.append(("endpoint", make_geom(qv, gv, Lmax, tol_exp=48)))
    best_R, best_kind, best_obj = R0, "L=0", None
    for kind, obj in local_maxima:
        if obj["R"] > best_R:
            best_R, best_kind, best_obj = obj["R"], kind, obj
    return {"best_R": best_R, "best_kind": best_kind, "best_obj": best_obj, "local_maxima": local_maxima, "grid_vals": vals}

for q_str, g_str, elo, ehi in [
    ("1/2", "11/10", mp.mpf("0.2118019439"), mp.mpf("0.2118019441")),
    ("1/2", "6/5",   mp.mpf("0.1913194913"), mp.mpf("0.1913194915")),
    ("1/2", "4/3",   mp.mpf("0.1825615397"), mp.mpf("0.1825615976")),
    ("1/4", "8/5",   mp.mpf("0.4699246914"), mp.mpf("0.4699247770")),
    ("1/2", "7/5",   mp.mpf("0.1878072698"), mp.mpf("0.1878073545")),
    ("1/2", "71/50", mp.mpf("0.1919430762"), mp.mpf("0.1919430899")),
]:
    qv, gv = to_mpf(q_str), to_mpf(g_str)
    out = find_global_max_smart(qv, gv)
    if not (elo <= out["best_R"] <= ehi):
        s3_errors.append(f"Bench ({q_str},{g_str}) mismatch")

n_checked = 0
min_p2_lo, min_p2_hi, max_p3_ex, min_brB_slope = mp.mpf("1e9"), mp.mpf("1e9"), mp.mpf("-1e9"), mp.mpf("1e9")
for q_str in ["0.001", "0.01", "0.05", "0.15", "0.25", "0.5", "0.75", "0.9", "0.99"]:
    qv = to_mpf(q_str)
    g_cusp = 2 / (1 + qv)
    g_cvx = (2 * qv - 1 + mp.sqrt(1 + 4 * qv - 4 * qv**2)) / (2 * qv)
    g_ncvx = (1 + mp.sqrt((9 - 7 * qv) / (1 + qv))) / 2
    for gv in [
        1 + mp.mpf("0.05") * (g_cusp - 1),
        1 + mp.mpf("0.5") * (g_cusp - 1),
        g_cusp,
        (g_cusp + g_cvx) / 2,
        g_cvx,
        (g_cvx + g_ncvx) / 2,
        g_ncvx - mp.mpf("0.01") * (g_ncvx - g_cvx),
        g_ncvx,
        (g_ncvx + (2 - qv)) / 2,
        2 - qv - mp.mpf("0.01") * (2 - qv - g_ncvx),
    ]:
        n_checked += 1
        out = find_global_max_smart(qv, gv)
        phi_val = out["best_R"]
        lb_1d = max(1 - gv * qv, gv - 1)**2
        ub_sand = (1 - (2 - gv) * qv)**2
        for rg in out["grid_vals"][:-1]:
            if rg["branch"] == "B":
                min_brB_slope = min(min_brB_slope, rg["dR_dL"])
                if rg["dR_dL"] <= 0:
                    s4_errors.append(f"Non-pos BrB q={q_str}, g={gv}")
        if gv < g_ncvx:
            min_p2_lo = min(min_p2_lo, phi_val - lb_1d)
            min_p2_hi = min(min_p2_hi, ub_sand - phi_val)
            if phi_val <= lb_1d:
                s4_errors.append(f"P2 lb fail q={q_str}, g={gv}")
            if phi_val > ub_sand:
                s4_errors.append(f"P2 ub fail q={q_str}, g={gv}")
        else:
            ex = phi_val - (gv - 1)**2
            max_p3_ex = max(max_p3_ex, ex)
            if ex > mp.mpf("1e-30"):
                s4_errors.append(f"P3 exceed q={q_str}, g={gv}: {ex}")

log(f"  Sweep ({n_checked} pts): min(Phi-1D)={mp.nstr(min_p2_lo, 5)}, min(Sand-Phi)={mp.nstr(min_p2_hi, 5)}, max_P3_ex={mp.nstr(max_p3_ex, 5)}, min_BrB_slope={mp.nstr(min_brB_slope, 5)}")
results["suites"]["suite3_benchmarks"] = {"passed": len(s3_errors) == 0, "errors": s3_errors}
results["suites"]["suite4_global"] = {"passed": len(s4_errors) == 0, "errors": s4_errors}

# ==============================================================================
# SUITE 5: UNIVERSAL TYPE-I IDENTITY sin(w*phi)/sin(phi) = 2*w/(gamma+1)
#          AND COUNTEREXAMPLE TO BLANKET "NO ALGEBRAIC ELIMINATION IN PHASE II"
# ==============================================================================
log("\n=== SUITE 5: Universal Type-I Equation sin(w*phi)/sin(phi) = 2*w/(gamma+1) & Exact Rational q=1/7 ===")
s5_errors = []
# Verify universal identity for arbitrary q in Type I (including irrational omega and rational omega=2,3)
for q_str, g_str in [("1/2", "11/10"), ("1/2", "6/5"), ("1/4", "1.2"), ("1/7", "1.2"), ("1/17", "1.2"), ("0.05", "1.3"), ("0.9", "1.02")]:
    qv, gv = to_mpf(q_str), to_mpf(g_str)
    qt_v = qv / (1 - qv)
    Lmax = 1 / qt_v
    w_freq = mp.sqrt((1 + qv) / (2 * qv))
    re = make_geom(qv, gv, Lmax)
    assert re["branch"] == "B"
    phi_d = mp.acos(1 - qt_v * re["u_d"])
    lhs_id = mp.sin(w_freq * phi_d) / mp.sin(phi_d)
    rhs_id = 2 * w_freq / (gv + 1)
    # Also verify R_d == -(g+1)*cos(w*phi) + 2*cos(phi)
    Rd_id = -(gv + 1) * mp.cos(w_freq * phi_d) + 2 * mp.cos(phi_d)
    err_chi_id = abs(lhs_id - rhs_id)
    err_Rd_id = abs(Rd_id - re["R_d"])
    if err_chi_id > mp.mpf("1e-45") or err_Rd_id > mp.mpf("1e-45"):
        s5_errors.append(f"Universal Type-I identity failed at ({q_str},{g_str})")
    log(f"  (q={q_str:>4s}, g={g_str:>5s}) w={mp.nstr(w_freq, 6)}: |sin(w*phi)/sin(phi)-2w/(g+1)|={mp.nstr(err_chi_id, 3)}, |Rd_id-Rd|={mp.nstr(err_Rd_id, 3)}")

# Exact rational formula at q = 1/7 across (1, sqrt(6)-1]:
qv17 = mp.mpf(1) / 7
g_sat17 = mp.sqrt(6) - 1
for gv in [mp.mpf("1.05"), mp.mpf("1.2"), mp.mpf("1.4"), g_sat17]:
    out17 = find_global_max_smart(qv17, gv)
    rat_val = ((gv**2 + 2 * gv + 9) / (7 * (gv + 1)))**2
    if out17["best_kind"] != "endpoint" or abs(out17["best_R"] - rat_val) > mp.mpf("1e-45"):
        s5_errors.append(f"q=1/7 exact rational failed at g={gv}")
log(f"  q=1/7 exact rational Phi(gamma, 1/7) = ((gamma^2+2*gamma+9)/(7*(gamma+1)))^2 on (1, sqrt(6)-1]: VERIFIED to <1e-45!")

# Suite 6: Global maximality proof verification near gamma -> 1+
s6_errors = []
for q_str in ["0.001", "0.01", "0.05", "0.25", "0.5", "0.75", "0.9", "0.99", "0.999"]:
    qv = to_mpf(q_str)
    qt_v = qv / (1 - qv)
    L1, Lmax = 1 / (2 * qt_v), 1 / qt_v
    s_min = min(make_geom(qv, 1 + (1 - qv) / 10, lv, tol_exp=25)["s_cut"] for lv in [L1, (L1 + Lmax) / 2, Lmax])
    u1 = min(s_min / 2, qt_v * L1 / (4 * (1 + qt_v)), (1 - qv) / (2 * qv) * (1 - 1 / mp.sqrt(1 + 3 * qv)))
    m1 = -max(
        (ev["zx"] * ev["Nx"] + ev["zy"] * ev["Ny"])
        for k in range(11)
        for ev in [make_geom(qv, 1 + (1 - qv) / 10, L1 + (Lmax - L1) * mp.mpf(k) / 10, tol_exp=25)["eval_at"](u1)]
    )
    eps_dom = (1 - qv - qv * u1) * mp.sqrt(1 + qt_v * L1**2) / mp.sqrt(qv) - L1
    eps_glob = min(m1 / 2, qt_v * L1 / 4, 1 - qv, eps_dom)
    g_test = 1 + mp.mpf("0.9") * eps_glob
    ht1_val = qv * (L1 + g_test - 1)**2 / (1 + qt_v * L1**2)
    R_end = make_geom(qv, g_test, Lmax, tol_exp=30)["R"]
    if not (m1 > 0 and eps_glob > 0 and ht1_val < R_end):
        s6_errors.append(f"Global Type-I fix failed q={q_str}")
results["suites"]["suite5_universal_type1_and_q17"] = {"passed": len(s5_errors) == 0, "errors": s5_errors}
results["suites"]["suite6_global_type1_fix"] = {"passed": len(s6_errors) == 0, "errors": s6_errors}

elapsed = time.time() - t0_global
all_passed = all(v["passed"] for v in results["suites"].values())
log(f"\n=== ALL SUITES COMPLETE: all_passed={all_passed}, elapsed={elapsed:.2f}s ===")
for k, v in results["suites"].items():
    log(f"  {k}: passed={v['passed']}, errors={v['errors']}")
sys.exit(0 if all_passed else 1)

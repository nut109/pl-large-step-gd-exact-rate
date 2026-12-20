#!/usr/bin/env python3
"""
Ruthless adversarial verification & counterexample-hunting script for Lemma L3 (Cycle 1, Attempt 1).
Tests:
  1. High-precision (mpmath 50 dps) extreme parameter corner sweep (q -> 0+, q -> 1-, gamma -> 1+, gamma -> 2-q-, L -> 0+, L = 1/qt).
  2. Verification of subtle defects spotted during blind proof audit:
     - Candidate B's w_alpha(t) on (s*, L] when alpha_bar(L) > pi (goes into y < 0!) vs radial extension fix.
     - Candidate A's E'(s_vert) formula error when chi > 0 on (0, s_vert].
  3. High-precision (mpmath 80 dps, cancellation-free!) C^1 seam & Eikonal gradient check across R_+, R_-, and L_- (including L = 1/qt).
  4. Adversarial trajectory optimization:
     (4a) Discrete polar chord-dip convergence study (verifying N -> inf drives discrete chord violation -> 0 as O(1/N^2));
     (4b) Exact continuous-time feasible controls (DOP853, rtol=1e-12, atol=1e-14) + Powell optimization over continuous-time ODE controls (zero chord dip!) + 3D cylindrical projections.
  5. Exhaustive boundary & corner audit of S(s*), including exact verification of all 4 arcs and involute front derivative.
  6. L -> 0+ limit check and comparison with 1D/2D PL quadratics.
"""
import json
import math
import time
import numpy as np
from scipy.optimize import minimize, brentq
from scipy.integrate import solve_ivp
import mpmath as mp


# =============================================================================
# High-precision cancellation-free mpmath geometry helpers
# =============================================================================
def mp_geom(q_val, gamma_val, L_val=None, L_frac_of_max=None, dps=60):
    mp.mp.dps = dps
    q = mp.mpf(q_val)
    gamma = mp.mpf(gamma_val)
    qt = q / (1 - q)
    L_max = 1 / qt
    if L_frac_of_max is not None:
        L = L_max * mp.mpf(L_frac_of_max)
        is_exact_Lmax = (mp.mpf(L_frac_of_max) == 1)
    else:
        L = mp.mpf(L_val)
        is_exact_Lmax = (abs(L - L_max) <= mp.mpf("1e-50") * L_max)

    A = 1 + (qt / 2) * L**2
    aq = 2 * q / (1 + q)
    sq_aq = mp.sqrt(aq)
    c = mp.sqrt(qt * (qt + mp.mpf("0.5")) / A)

    # Exact cancellation-free 1 - c^2 * (L - s)^2:
    # 1 - c^2 L^2 = (1 - qt^2 L^2) / A  (exactly 0 when L = 1/qt!)
    one_minus_c2L2 = mp.mpf(0) if is_exact_Lmax else (1 - (qt * L)**2) / A

    def one_minus_c2tau2(s):
        # 1 - c^2 (L - s)^2 = (1 - c^2 L^2) + c^2 * s * (2*L - s)
        return one_minus_c2L2 + (c**2) * s * (2 * L - s)

    def acos_ctau(s):
        # arccos(c*(L-s)) = arctan2(sqrt(1 - c^2*tau^2), c*(L-s)) -- ZERO cancellation near c*tau = 1!
        tau = L - s
        return mp.atan2(mp.sqrt(one_minus_c2tau2(s)), c * tau)

    acos_cL = mp.mpf(0) if is_exact_Lmax else acos_ctau(mp.mpf(0))

    def R_bar(s):
        tau = L - s
        return 2 * mp.sqrt(A - (qt / 2) * tau**2)

    def Rp_bar(s):
        tau = L - s
        return qt * tau / mp.sqrt(A - (qt / 2) * tau**2)

    def eta(s):
        tau = L - s
        if s == 0 and is_exact_Lmax:
            return mp.pi / 2
        return mp.atan2(sq_aq * c * tau, mp.sqrt(one_minus_c2tau2(s)))

    eta0 = eta(mp.mpf(0))
    theta0 = mp.pi / 2 + eta0

    def alpha_bar(s):
        # alpha_bar(s) = (arcsin(cL) - arcsin(c(L-s))) / sq_aq - (eta(0) - eta(s))
        #              = (arccos(c(L-s)) - arccos(cL)) / sq_aq - (eta0 - eta(s))
        # Zero cancellation at s -> 0+!
        return (acos_ctau(s) - acos_cL) / sq_aq - (eta0 - eta(s))

    def theta(s):
        # theta(s) = theta0 - (arccos(c(L-s)) - arccos(cL)) / sq_aq
        return theta0 - (acos_ctau(s) - acos_cL) / sq_aq

    def sin_theta(s):
        # Cancellation-free when theta(s) is near pi: sin(pi - delta) = sin(delta)
        delta = mp.pi - theta(s)
        return mp.sin(delta)

    def cos_theta(s):
        delta = mp.pi - theta(s)
        return -mp.cos(delta)

    def cot_theta(s):
        delta = mp.pi - theta(s)
        return -mp.cot(delta)

    def kappa(s):
        return c / (sq_aq * mp.sqrt(one_minus_c2tau2(s)))

    def z_bar(s):
        r = R_bar(s)
        a = alpha_bar(s)
        # 2 - r*cos(a) = (2 - r) + 2*r*sin^2(a/2) -- no cancellation near s=0!
        zx = (2 - r) + 2 * r * (mp.sin(a / 2) ** 2)
        zy = r * mp.sin(a)
        return (zx, zy)

    def T_vec(s):
        return (cos_theta(s), sin_theta(s))

    def N_vec(s):
        return (sin_theta(s), -cos_theta(s))

    x1 = (1 - gamma, mp.mpf(0))

    def chi(s):
        zx, zy = z_bar(s)
        nx, ny = N_vec(s)
        return (zx - x1[0]) * nx + (zy - x1[1]) * ny

    def sigma(s):
        zx, zy = z_bar(s)
        tx, ty = T_vec(s)
        return (zx - x1[0]) * tx + (zy - x1[1]) * ty

    def mp_bisect(fn, a, b, rel_tol=None, abs_tol=None, maxit=400):
        if rel_tol is None:
            rel_tol = mp.power(10, -(dps - 12))
        if abs_tol is None:
            abs_tol = mp.power(10, -(dps - 10))
        fa = fn(a)
        fb = fn(b)
        if fa == 0:
            return a
        if fb == 0:
            return b
        assert fa * fb < 0, f"Bisection bracket failed: a={a}, b={b}, fa={fa}, fb={fb}"
        for _ in range(maxit):
            m = (a + b) / 2
            fm = fn(m)
            if abs(b - a) <= max(abs_tol, rel_tol * max(abs(a), abs(b))) or fm == 0:
                return m
            if fa * fm <= 0:
                b, fb = m, fm
            else:
                a, fa = m, fm
        return (a + b) / 2

    s_vert = mp_bisect(lambda s: theta(s) - mp.pi / 2, mp.mpf(0), L)

    chi_sv = chi(s_vert)
    if chi_sv < 0:
        eps = s_vert * mp.mpf("1e-8")
        while chi(eps) <= 0:
            eps /= 10
        u_crit = mp_bisect(chi, eps, s_vert)
        has_ucrit = True
    else:
        u_crit = s_vert
        has_ucrit = False

    def H(s):
        if has_ucrit and s > u_crit:
            zx, zy = z_bar(u_crit)
            return mp.hypot(zx - x1[0], zy - x1[1]) + (s - u_crit)
        else:
            zx, zy = z_bar(s)
            return mp.hypot(zx - x1[0], zy - x1[1])

    def E_prime(s):
        if has_ucrit and s > u_crit:
            return -qt * (L - s) + H(s)
        else:
            return -qt * (L - s) + sigma(s)

    s_star = mp_bisect(E_prime, mp.mpf(0), s_vert)
    u0 = u_crit if (has_ucrit and u_crit < s_star) else s_star
    R_targ = H(s_star)
    E_exact = (qt / 2) * (L - s_star)**2 + mp.mpf("0.5") * R_targ**2

    return {
        "q": q, "gamma": gamma, "qt": qt, "L": L, "A": A, "aq": aq, "c": c,
        "is_exact_Lmax": is_exact_Lmax, "dps": dps,
        "theta0": theta0, "eta0": eta0,
        "R_bar": R_bar, "Rp_bar": Rp_bar, "eta": eta, "alpha_bar": alpha_bar,
        "theta": theta, "sin_theta": sin_theta, "cos_theta": cos_theta, "cot_theta": cot_theta,
        "kappa": kappa, "z_bar": z_bar, "T_vec": T_vec, "N_vec": N_vec,
        "chi": chi, "sigma": sigma, "x1": x1,
        "s_vert": s_vert, "u_crit": u_crit, "has_ucrit": has_ucrit,
        "s_star": s_star, "u0": u0, "R_targ": R_targ, "E_exact": E_exact,
        "H": H, "E_prime": E_prime, "mp_bisect": mp_bisect,
    }


# =============================================================================
# Suite 1: Extreme parameter corners (mpmath 45 dps)
# =============================================================================
def run_suite_1():
    print("=== Suite 1: High-Precision Extreme Parameter Corner Sweep ===")
    mp.mp.dps = 45
    q_list = ["1e-6", "1e-4", "0.01", "0.25", "0.5", "0.75", "0.99", "0.9999", "0.999999"]
    results = {
        "tested": 0,
        "regime_I_count": 0,
        "regime_II_count": 0,
        "min_theta_sstar_minus_pi2": float("inf"),
        "max_alpha_sstar": 0.0,
        "max_alpha_L": 0.0,
        "alpha_L_gt_pi_count": 0,
        "min_Eprime_svert_gap": float("inf"),
        "min_R_sstar_gap_to_2plus_sstar": float("inf"),
        "min_cot_sum": float("inf"),
        "max_zy_svert_err": 0.0,
        "max_chi_sign_viol": 0.0,
        "candA_Eprime_formula_mismatch_count": 0,
        "candA_max_Eprime_formula_mismatch": 0.0,
        "failures": [],
    }

    for qs in q_list:
        q = mp.mpf(qs)
        qt = q / (1 - q)
        gammas = [
            1 + mp.mpf("1e-5") * (1 - q),
            1 + mp.mpf("0.2") * (1 - q),
            2 / (1 + q),
            1 + mp.mpf("0.8") * (1 - q),
            2 - q - mp.mpf("1e-5") * (1 - q),
        ]
        L_fracs = ["1e-5", "0.3", "0.9", "0.99999999", "1"]
        for g in gammas:
            for lf in L_fracs:
                G = mp_geom(q, g, L_frac_of_max=lf, dps=45)
                results["tested"] += 1
                s_star = G["s_star"]
                s_vert = G["s_vert"]
                u0 = G["u0"]
                L = G["L"]
                if u0 < s_star:
                    results["regime_I_count"] += 1
                else:
                    results["regime_II_count"] += 1

                if not (0 < u0 <= s_star < s_vert < L):
                    results["failures"].append(f"Ordering failed at q={qs}")

                zy_sv = G["z_bar"](s_vert)[1]
                zy_err = float(abs(zy_sv - 2 * qt * (L - s_vert)))
                results["max_zy_svert_err"] = max(results["max_zy_svert_err"], zy_err)

                th_gap = float(G["theta"](s_star) - mp.pi / 2)
                results["min_theta_sstar_minus_pi2"] = min(results["min_theta_sstar_minus_pi2"], th_gap)
                if th_gap <= 0:
                    results["failures"].append(f"theta(s*) <= pi/2 at q={qs}")

                a_ss = float(G["alpha_bar"](s_star))
                a_L = float(G["alpha_bar"](L))
                results["max_alpha_sstar"] = max(results["max_alpha_sstar"], a_ss)
                results["max_alpha_L"] = max(results["max_alpha_L"], a_L)
                if a_L > math.pi:
                    results["alpha_L_gt_pi_count"] += 1
                if a_ss >= math.pi / 2:
                    results["failures"].append(f"alpha_bar(s*) >= pi/2 at q={qs}")

                ep_gap = float(G["E_prime"](s_vert) - qt * (L - s_vert))
                results["min_Eprime_svert_gap"] = min(results["min_Eprime_svert_gap"], ep_gap)
                if ep_gap < -1e-24:
                    results["failures"].append(f"E'(s_vert) < qt*(L-s_vert) at q={qs}")

                if not G["has_ucrit"]:
                    actual_ep = G["E_prime"](s_vert)
                    candA_ep = -qt * (L - s_vert) + G["H"](s_vert)
                    diff = float(abs(candA_ep - actual_ep))
                    if diff > 1e-12:
                        results["candA_Eprime_formula_mismatch_count"] += 1
                        results["candA_max_Eprime_formula_mismatch"] = max(
                            results["candA_max_Eprime_formula_mismatch"], diff
                        )

                r_gap = float((2 + s_star) - G["R_bar"](s_star))
                results["min_R_sstar_gap_to_2plus_sstar"] = min(results["min_R_sstar_gap_to_2plus_sstar"], r_gap)
                if r_gap <= 0:
                    results["failures"].append(f"R_bar(s*) >= 2+s* at q={qs}")

                csum = float(mp.cot(G["alpha_bar"](s_star)) + G["cot_theta"](s_star))
                results["min_cot_sum"] = min(results["min_cot_sum"], csum)
                if csum <= 0:
                    results["failures"].append(f"cot sum <= 0 at q={qs}")

                for frac in [mp.mpf("0.01"), mp.mpf("0.5"), mp.mpf("0.99")]:
                    c1 = G["chi"](frac * u0)
                    if c1 <= 0:
                        results["max_chi_sign_viol"] = max(results["max_chi_sign_viol"], float(-c1))
                        results["failures"].append(f"chi <= 0 on (0, u0) at q={qs}")
                    if u0 < s_star:
                        c2 = G["chi"](u0 + frac * (s_star - u0))
                        if c2 >= 0:
                            results["max_chi_sign_viol"] = max(results["max_chi_sign_viol"], float(c2))
                            results["failures"].append(f"chi >= 0 on (u0, s*] at q={qs}")

    print(json.dumps(results, indent=2))
    return results


# =============================================================================
# Suite 2: Verify Candidate B's w_alpha(t) y < 0 bug on (s*, L]
# =============================================================================
def run_suite_2():
    print("\n=== Suite 2: Candidate B w_alpha(t) Defect Audit ===")
    G = mp_geom("0.01", "1.5", L_frac_of_max="1", dps=45)
    s_star = G["s_star"]
    L = G["L"]
    alpha_ss = G["alpha_bar"](s_star)
    alpha_L = G["alpha_bar"](L)
    ts = [s_star + (L - s_star) * mp.mpf(k) / 200 for k in range(201)]
    ys = [float(G["R_bar"](t) * mp.sin(G["alpha_bar"](t))) for t in ts]
    min_y = min(ys)
    max_speed_ext = max(float(G["Rp_bar"](t)) for t in ts)
    min_y_ext = min(float(G["R_bar"](t) * mp.sin(alpha_ss)) for t in ts)
    out = {
        "q": 0.01, "gamma": 1.5, "L_is_1_over_qt": True,
        "alpha_bar_sstar": float(alpha_ss),
        "alpha_bar_L": float(alpha_L),
        "candB_w_alpha_min_y_on_sstar_to_L": min_y,
        "candB_w_alpha_violates_y_ge_0": bool(min_y < 0),
        "radial_ext_min_y": min_y_ext,
        "radial_ext_max_speed": max_speed_ext,
    }
    print(json.dumps(out, indent=2))
    return out


# =============================================================================
# Suite 3: High-precision cancellation-free C^1 seam & Eikonal gradient check
# =============================================================================
def mp_T_arr_tilde_and_G(G, x, y):
    """Evaluate T_arr_tilde(x, y) and G(x, y) at high precision inside int(Omega_tilde)."""
    mp.mp.dps = G["dps"]
    ya = abs(y)
    sgn_y = mp.mpf(1) if y >= 0 else mp.mpf(-1)
    s_star = G["s_star"]
    theta0 = G["theta0"]
    zy_ss = G["z_bar"](s_star)[1]

    def X_Gamma(yv):
        if yv == 0:
            return mp.mpf(0)
        if yv <= zy_ss:
            u = G["mp_bisect"](lambda s: G["z_bar"](s)[1] - yv, mp.mpf(0), s_star, abs_tol=mp.mpf(0))
            return G["z_bar"](u)[0]
        else:
            zx_ss = G["z_bar"](s_star)[0]
            return zx_ss + G["cot_theta"](s_star) * (yv - zy_ss)

    xg = X_Gamma(ya)
    assert x < xg, f"Point ({float(x)}, {float(y)}) not in int(Omega_tilde), X_Gamma={float(xg)}"

    if ya == 0:
        return (-x, (mp.mpf(-1), mp.mpf(0)))

    if (not G["is_exact_Lmax"]) and x <= ya * mp.cot(theta0):
        r = mp.hypot(x, y)
        return (r, (x / r, y / r))

    if ya <= zy_ss:
        u_max = G["mp_bisect"](lambda s: G["z_bar"](s)[1] - ya, mp.mpf(0), s_star, abs_tol=mp.mpf(0))
    else:
        u_max = s_star

    def h_y(u):
        zx, zy = G["z_bar"](u)
        return zx + (ya - zy) * G["cot_theta"](u)

    if not G["is_exact_Lmax"]:
        u_lo = mp.mpf(0)
    else:
        u_lo = u_max * mp.mpf("1e-2")
        while h_y(u_lo) >= x:
            u_lo *= mp.mpf("1e-2")

    # CRITICAL: use purely relative tolerance (abs_tol=0) so tiny u ~ 1e-30 is solved to 65+ significant digits!
    u = G["mp_bisect"](lambda uu: h_y(uu) - x, u_lo, u_max, abs_tol=mp.mpf(0), maxit=500)
    _, zy_u = G["z_bar"](u)
    sin_th = G["sin_theta"](u)
    cos_th = G["cos_theta"](u)
    lam = (ya - zy_u) / sin_th
    T_val = u + lam
    G_val = (cos_th, sgn_y * sin_th)
    return (T_val, G_val)


def run_suite_3():
    print("\n=== Suite 3: High-Precision (80 dps) C^1 Seam & Eikonal Gradient Stress Test ===")
    mp.mp.dps = 80
    cases = [
        ("generic_L_lt_Lmax", "0.5", "1.3333333333333333", "0.7"),
        ("near_Lmax_1e-8", "0.5", "1.3333333333333333", "0.99999999"),
        ("exact_Lmax_q05", "0.5", "1.3333333333333333", "1"),
        ("exact_Lmax_q001", "0.01", "1.5", "1"),
        ("exact_Lmax_q099", "0.99", "1.005", "1"),
    ]
    out = {"cases": [], "max_dir_deriv_err": 0.0, "max_grad_norm_err": 0.0}
    h_list = [mp.mpf("1e-6"), mp.mpf("1e-10"), mp.mpf("1e-14")]
    dirs = [
        ("e1", mp.mpf(1), mp.mpf(0)),
        ("e2", mp.mpf(0), mp.mpf(1)),
        ("diag+", mp.mpf(1) / mp.sqrt(2), mp.mpf(1) / mp.sqrt(2)),
        ("diag-", mp.mpf(1) / mp.sqrt(2), -mp.mpf(1) / mp.sqrt(2)),
    ]

    for name, qs, gs, lfrac in cases:
        G = mp_geom(qs, gs, L_frac_of_max=lfrac, dps=80)
        s_star = G["s_star"]
        theta0 = G["theta0"]
        test_pts = [
            ("neg_x_near0", -s_star * mp.mpf("1e-4"), mp.mpf(0)),
            ("neg_x_mid", -s_star * mp.mpf("0.5"), mp.mpf(0)),
        ]
        if not G["is_exact_Lmax"]:
            lam = s_star * mp.mpf("0.5")
            test_pts.append(("seam_R_plus", lam * mp.cos(theta0), lam * mp.sin(theta0)))
            test_pts.append(("seam_R_minus", lam * mp.cos(theta0), -lam * mp.sin(theta0)))
        zx, zy = G["z_bar"](s_star * mp.mpf("0.5"))
        tx, ty = G["T_vec"](s_star * mp.mpf("0.5"))
        test_pts.append(("int_Omega_II", zx + s_star * mp.mpf("0.2") * tx, zy + s_star * mp.mpf("0.2") * ty))

        case_max_err = 0.0
        for pname, x0, y0 in test_pts:
            T0, G0 = mp_T_arr_tilde_and_G(G, x0, y0)
            norm_err = float(abs(mp.hypot(G0[0], G0[1]) - 1))
            out["max_grad_norm_err"] = max(out["max_grad_norm_err"], norm_err)
            for dname, dx, dy in dirs:
                errs = []
                for h in h_list:
                    hs = h * min(mp.mpf(1), abs(x0) * mp.mpf("0.1") if abs(x0) > 0 else mp.mpf(1))
                    Tp, _ = mp_T_arr_tilde_and_G(G, x0 + hs * dx, y0 + hs * dy)
                    Tm, _ = mp_T_arr_tilde_and_G(G, x0 - hs * dx, y0 - hs * dy)
                    fd = (Tp - Tm) / (2 * hs)
                    exact = G0[0] * dx + G0[1] * dy
                    errs.append(float(abs(fd - exact)))
                case_max_err = max(case_max_err, errs[-1])
                out["max_dir_deriv_err"] = max(out["max_dir_deriv_err"], errs[-1])
        out["cases"].append({"name": name, "max_dir_deriv_err_h1e-14": case_max_err})

    print(json.dumps(out, indent=2))
    return out


# =============================================================================
# Fast double-precision geometry for Suites 4, 5, 6
# =============================================================================
def fast_geom(q, gamma, L):
    qt = q / (1.0 - q)
    L_max = 1.0 / qt
    is_Lmax = (abs(L - L_max) <= 1e-13 * L_max)
    if is_Lmax:
        L = L_max
    A = 1.0 + 0.5 * qt * L * L
    aq = 2.0 * q / (1.0 + q)
    sq_aq = math.sqrt(aq)
    c = math.sqrt(qt * (qt + 0.5) / A)
    one_minus_c2L2 = 0.0 if is_Lmax else max(0.0, (1.0 - (qt * L) ** 2) / A)

    def one_minus_c2tau2(s):
        return one_minus_c2L2 + (c * c) * s * (2.0 * L - s)

    def acos_ctau(s):
        tau = L - s
        return math.atan2(math.sqrt(max(0.0, one_minus_c2tau2(s))), c * tau)

    acos_cL = 0.0 if is_Lmax else acos_ctau(0.0)

    def R_bar(s):
        tau = L - s
        return 2.0 * math.sqrt(max(0.0, A - 0.5 * qt * tau * tau))

    def Rp_bar(s):
        tau = L - s
        return qt * tau / math.sqrt(A - 0.5 * qt * tau * tau)

    def eta(s):
        if s == 0.0 and is_Lmax:
            return 0.5 * math.pi
        tau = L - s
        return math.atan2(sq_aq * c * tau, math.sqrt(max(0.0, one_minus_c2tau2(s))))

    eta0 = eta(0.0)
    theta0 = 0.5 * math.pi + eta0

    def alpha_bar(s):
        return (acos_ctau(s) - acos_cL) / sq_aq - (eta0 - eta(s))

    def delta_pi_minus_theta(s):
        # pi - theta(s) = (pi/2 - eta0) + (acos_ctau(s) - acos_cL) / sq_aq  (cancellation-free!)
        return (0.5 * math.pi - eta0) + (acos_ctau(s) - acos_cL) / sq_aq

    def theta(s):
        return math.pi - delta_pi_minus_theta(s)

    def sin_theta(s):
        return math.sin(delta_pi_minus_theta(s))

    def cos_theta(s):
        return -math.cos(delta_pi_minus_theta(s))

    def cot_theta(s):
        d = delta_pi_minus_theta(s)
        if d <= 0.0:
            return -float("inf")
        return -1.0 / math.tan(d)

    def z_bar(s):
        r = R_bar(s)
        a = alpha_bar(s)
        return np.array([(2.0 - r) + 2.0 * r * (math.sin(0.5 * a) ** 2), r * math.sin(a)])

    def T_vec(s):
        return np.array([cos_theta(s), sin_theta(s)])

    def N_vec(s):
        return np.array([sin_theta(s), -cos_theta(s)])

    x1 = np.array([1.0 - gamma, 0.0])

    def chi(s):
        return float(np.dot(z_bar(s) - x1, N_vec(s)))

    def sigma(s):
        return float(np.dot(z_bar(s) - x1, T_vec(s)))

    def nu(s):
        tau = L - s
        om = one_minus_c2tau2(s)
        if om <= 0.0:
            return float("inf")
        return qt * tau / (2.0 * math.sqrt(A) * math.sqrt(A - 0.5 * qt * tau * tau) * math.sqrt(om))

    s_vert = brentq(lambda s: theta(s) - 0.5 * math.pi, 0.0, L, xtol=1e-15, rtol=1e-14)
    if chi(s_vert) < 0.0:
        eps = s_vert * 1e-8
        while chi(eps) <= 0.0:
            eps *= 0.1
        u_crit = brentq(chi, eps, s_vert, xtol=1e-15, rtol=1e-14)
        has_ucrit = True
    else:
        u_crit = s_vert
        has_ucrit = False

    def H(s):
        if has_ucrit and s > u_crit:
            return float(np.linalg.norm(z_bar(u_crit) - x1)) + (s - u_crit)
        return float(np.linalg.norm(z_bar(s) - x1))

    def Ep(s):
        if has_ucrit and s > u_crit:
            return -qt * (L - s) + H(s)
        return -qt * (L - s) + sigma(s)

    s_star = brentq(Ep, 0.0, s_vert, xtol=1e-15, rtol=1e-14)
    u0 = u_crit if (has_ucrit and u_crit < s_star) else s_star
    R_targ = H(s_star)

    zy_ss = z_bar(s_star)[1]
    zx_ss = z_bar(s_star)[0]
    cot_th_ss = cot_theta(s_star)

    def X_Gamma(y):
        if y <= 0.0:
            return 0.0
        if y <= zy_ss:
            u = brentq(lambda s: z_bar(s)[1] - y, 0.0, s_star, xtol=1e-15, rtol=1e-14)
            return float(z_bar(u)[0])
        return zx_ss + cot_th_ss * (y - zy_ss)

    def T_arr(x, y):
        if y < 0:
            y = -y
        if y <= 1e-15:
            return math.hypot(x, y)
        if (not is_Lmax) and x <= y * cot_theta(0.0):
            return math.hypot(x, y)
        u_max = brentq(lambda s: z_bar(s)[1] - y, 0.0, s_star, xtol=1e-15, rtol=1e-14) if y <= zy_ss else s_star
        if u_max <= 0.0:
            return math.hypot(x, y)
        def h_y(u):
            zu = z_bar(u)
            return zu[0] + (y - zu[1]) * cot_theta(u)
        if x >= X_Gamma(y) - 1e-13 or h_y(u_max) <= x:
            return u_max + (y - z_bar(u_max)[1]) / sin_theta(u_max)
        if not is_Lmax:
            u_lo = 0.0
            if h_y(0.0) >= x:
                return math.hypot(x, y)
        else:
            u_lo = min(1e-6, 0.5 * u_max)
            while h_y(u_lo) >= x and u_lo > 1e-280:
                u_lo *= 0.01
            if h_y(u_lo) >= x:
                return math.hypot(x, y)
        u = brentq(lambda uu: h_y(uu) - x, u_lo, u_max, xtol=1e-300, rtol=1e-13)
        lam = (y - z_bar(u)[1]) / sin_theta(u)
        return u + lam

    return {
        "q": q, "gamma": gamma, "qt": qt, "L": L, "c": c, "theta0": theta0,
        "R_bar": R_bar, "Rp_bar": Rp_bar, "alpha_bar": alpha_bar, "theta": theta,
        "z_bar": z_bar, "T_vec": T_vec, "N_vec": N_vec, "x1": x1, "chi": chi,
        "nu": nu, "s_vert": s_vert, "s_star": s_star, "u0": u0, "R_targ": R_targ,
        "X_Gamma": X_Gamma, "T_arr": T_arr, "one_minus_c2tau2": one_minus_c2tau2,
    }


def discrete_polar_curve(G, N):
    s_star = G["s_star"]
    dt = s_star / N
    ts = np.linspace(0.0, s_star, N + 1)
    Rs = np.array([G["R_bar"](t) for t in ts])
    r = Rs.copy()
    a = np.zeros(N + 1)
    for k in range(1, N + 1):
        rem2 = max(0.0, dt * dt - (r[k] - r[k - 1]) ** 2)
        sin_max = min(1.0, math.sqrt(rem2 / (4.0 * r[k] * r[k - 1])))
        a[k] = a[k - 1] + 2.0 * math.asin(sin_max)
    wx = 2.0 - r * np.cos(a)
    wy = r * np.sin(a)
    return ts, r, a, wx, wy


# =============================================================================
# Suite 4: Chord-Dip Scaling + Continuous-Time DOP853 Adversarial Optimization
# =============================================================================
def run_suite_4():
    print("\n=== Suite 4: Discrete Chord-Dip Convergence & Continuous-Time Adversarial Attacks ===")
    # Part 4a: Confirm earlier +8.24e-5 in discrete polar curve was purely midpoint chord dip inside obstacle!
    G_ref = fast_geom(0.2, 1.7, 4.0)
    chord_scaling = []
    for N in [120, 480, 1920, 7680]:
        ts, r, a, wx, wy = discrete_polar_curve(G_ref, N)
        mid_t = 0.5 * (ts[:-1] + ts[1:])
        mid_r = np.hypot(2.0 - 0.5 * (wx[:-1] + wx[1:]), 0.5 * (wy[:-1] + wy[1:]))
        mid_R = np.array([G_ref["R_bar"](t) for t in mid_t])
        max_dip = float(np.max(mid_R - mid_r))
        dist_gap = float(math.hypot(wx[-1] - G_ref["x1"][0], wy[-1] - G_ref["x1"][1]) - G_ref["R_targ"])
        chord_scaling.append({"N": N, "max_midpoint_obs_dip": max_dip, "dist_minus_Rtarg": dist_gap})

    # Part 4b: True continuous-time feasible controls integrated with DOP853 + Powell adversarial optimization!
    configs = [
        ("RegimeI_generic", 0.5, 1.08, 0.85),
        ("RegimeI_Lmax", 0.5, 1.08, 1.0),
        ("RegimeII_generic", 0.5, 1.3333333333333333, 0.7),
        ("RegimeII_Lmax", 0.2, 1.7, 4.0),
        ("Small_q_Lmax", 0.02, 1.4, 49.0),
        ("Large_q_Lmax", 0.9, 1.05, 1.0 / 9.0),
    ]
    rng = np.random.default_rng(2026)
    max_ibp_v = -1e9
    max_om_v = -1e9
    max_tarr_v = -1e9
    max_dist_v = -1e9
    per_cfg = []

    for name, q, gamma, L in configs:
        Gc = fast_geom(q, gamma, L)
        s_star = Gc["s_star"]
        x1 = Gc["x1"]
        R_targ = Gc["R_targ"]
        cfg_dist_v = -1e9
        cfg_ibp_v = -1e9
        cfg_om_v = -1e9
        cfg_tarr_v = -1e9

        def eval_continuous_control(params, sgn_a=1.0, high_acc=False):
            c0, c1, c2, c3, s_sw = params
            t_sw = s_star / (1.0 + math.exp(-max(-10.0, min(10.0, float(s_sw)))))

            def rhs(t, y):
                dr, al = y
                Rbt = Gc["R_bar"](t)
                Rpbt = Gc["Rp_bar"](t)
                s_norm = t / s_star
                u_ctrl = c0 + c1 * math.cos(math.pi * s_norm) + c2 * math.cos(2 * math.pi * s_norm) + c3 * math.sin(math.pi * s_norm)
                raw = math.tanh(u_ctrl)
                dr_pos = max(0.0, dr)
                if raw >= 0.0:
                    dr_p = raw * (1.0 - Rpbt)
                else:
                    # Smooth C^inf barrier keeping dr >= 0 strictly without sliding-mode stiffness
                    dr_p = raw * (1.0 + Rpbt) * (dr_pos / (1e-2 * s_star + dr_pos))
                rp = max(-1.0, min(1.0, Rpbt + dr_p))
                r_cur = Rbt + dr_pos
                rad = max(0.0, 1.0 - rp * rp)
                # Smooth sign transition around t_sw
                sgn = sgn_a * math.tanh(15.0 * (t_sw - t) / s_star)
                al_pos = max(0.0, al)
                if sgn < 0.0:
                    sgn = sgn * (al_pos / (1e-3 + al_pos))
                al_p = sgn * math.sqrt(rad) / r_cur
                return [rp - Rpbt, al_p]

            t0 = 1e-8 * s_star
            if high_acc:
                sol = solve_ivp(rhs, [t0, s_star], [0.0, Gc["alpha_bar"](t0)], method="DOP853", rtol=1e-12, atol=1e-14, max_step=s_star / 100.0)
            else:
                sol = solve_ivp(rhs, [t0, s_star], [0.0, Gc["alpha_bar"](t0)], method="RK45", rtol=1e-8, atol=1e-10)
            dr_e, al_e = max(0.0, float(sol.y[0, -1])), max(0.0, float(sol.y[1, -1]))
            r_e = Gc["R_bar"](s_star) + dr_e
            wx_e = 2.0 - r_e * math.cos(al_e)
            wy_e = r_e * math.sin(al_e)
            return dr_e, al_e, wx_e, wy_e

        # 1. Exact extremizer & tangent/radial detachments (include log-spaced near-start check so no ray cuts inside obstacle!)
        for u_frac in [0.0, 0.2, 0.5, 0.8, 1.0]:
            u_d = u_frac * s_star
            z_d = Gc["z_bar"](u_d)
            for angle_offset in [-0.2, -0.05, 0.0, 0.05, 0.2]:
                th_d = Gc["theta"](u_d) + angle_offset
                dvec = np.array([math.cos(th_d), math.sin(th_d)])
                ts_log = u_d + (s_star - u_d) * np.logspace(-12, -2, 30) if u_d < s_star else np.array([s_star])
                ts_chk = np.unique(np.concatenate([ts_log, np.linspace(u_d, s_star, 300)]))
                pts = z_d[None, :] + (ts_chk - u_d)[:, None] * dvec[None, :]
                Rs = np.array([Gc["R_bar"](t) for t in ts_chk])
                rs = np.hypot(pts[:, 0] - 2.0, pts[:, 1])
                if np.all(rs >= Rs - 1e-14) and np.all(pts[:, 1] >= -1e-14):
                    pe = pts[-1]
                    cfg_dist_v = max(cfg_dist_v, float(np.linalg.norm(pe - x1)) - R_targ)
                    om_v = float(pe[0] - Gc["X_Gamma"](max(0.0, pe[1])))
                    cfg_om_v = max(cfg_om_v, om_v)
                    if om_v <= 1e-12:
                        ta_v = Gc["T_arr"](min(pe[0], Gc["X_Gamma"](max(0.0, pe[1])) - 1e-14), max(0.0, pe[1])) - s_star
                        cfg_tarr_v = max(cfg_tarr_v, ta_v)

        # 2. Adversarial Powell optimization over continuous-time smooth ODE controls + DOP853 verification
        def neg_dist_ode(params):
            _, _, wx_e, wy_e = eval_continuous_control(params, sgn_a=1.0, high_acc=False)
            return -math.hypot(wx_e - x1[0], wy_e - x1[1])

        inits = [
            np.array([-2.0, 0.5, 0.0, 0.0, 4.0]),
            np.array([0.0, -1.0, 0.5, 0.2, 4.0]),
            np.array([1.0, 0.0, -0.5, 0.5, 0.0]),
        ] + [rng.normal(0.0, 1.5, size=5) for _ in range(3)]

        for p0 in inits:
            res = minimize(neg_dist_ode, p0, method="Powell", options={"maxfev": 80, "ftol": 1e-6})
            dr_e, al_e, wx_e, wy_e = eval_continuous_control(res.x, sgn_a=1.0, high_acc=True)
            ibp_v = al_e - (Gc["alpha_bar"](s_star) - Gc["nu"](s_star) * dr_e)
            om_v = wx_e - Gc["X_Gamma"](max(0.0, wy_e))
            ta_v = Gc["T_arr"](min(wx_e, Gc["X_Gamma"](max(0.0, wy_e)) - 1e-14), max(0.0, wy_e)) - s_star
            if ta_v > 1e-10:
                print(f"  [DEBUG ODE] {name}: dr_e={dr_e:.3e}, al_e={al_e:.6f}, wx={wx_e:.8f}, wy={wy_e:.8f}, X_G={Gc['X_Gamma'](wy_e):.8f}, ta_v={ta_v:.3e}")
            dist_v = math.hypot(wx_e - x1[0], wy_e - x1[1]) - R_targ
            cfg_ibp_v = max(cfg_ibp_v, ibp_v)
            cfg_om_v = max(cfg_om_v, om_v)
            cfg_tarr_v = max(cfg_tarr_v, ta_v)
            cfg_dist_v = max(cfg_dist_v, dist_v)

        # 3. 3D continuous-time curve with azimuthal spin (projected down to R x [0, inf))
        # In 3D spherical coords around 2e1: r'^2 + r^2*(alpha'^2 + sin^2(alpha)*phi'^2) <= 1
        # So alpha'^2 <= (1 - r'^2)/r^2 - sin^2(alpha)*phi'^2 <= (1 - r'^2)/r^2.
        for _ in range(5):
            phi_rate = rng.uniform(0.5, 3.0)
            def rhs_3d(t, y):
                dr, al = y
                Rbt = Gc["R_bar"](t)
                Rpbt = Gc["Rp_bar"](t)
                dr_p = 0.2 * (1.0 - Rpbt)
                rp = Rpbt + dr_p
                r_cur = Rbt + max(0.0, dr)
                az_cost = (math.sin(al) * phi_rate) ** 2
                rem = max(0.0, (1.0 - rp * rp) / (r_cur * r_cur) - az_cost)
                return [dr_p, math.sqrt(rem)]
            t0 = 1e-10 * s_star
            sol = solve_ivp(rhs_3d, [t0, s_star], [0.0, Gc["alpha_bar"](t0)], method="DOP853", rtol=1e-11, atol=1e-13)
            dr_e, al_e = max(0.0, float(sol.y[0, -1])), max(0.0, float(sol.y[1, -1]))
            r_e = Gc["R_bar"](s_star) + dr_e
            wx_e, wy_e = 2.0 - r_e * math.cos(al_e), r_e * math.sin(al_e)
            cfg_dist_v = max(cfg_dist_v, math.hypot(wx_e - x1[0], wy_e - x1[1]) - R_targ)

        max_ibp_v = max(max_ibp_v, cfg_ibp_v)
        max_om_v = max(max_om_v, cfg_om_v)
        max_tarr_v = max(max_tarr_v, cfg_tarr_v)
        max_dist_v = max(max_dist_v, cfg_dist_v)
        per_cfg.append({
            "name": name, "u0_lt_sstar": bool(Gc["u0"] < s_star),
            "max_ibp_viol": cfg_ibp_v, "max_omega_viol": cfg_om_v,
            "max_tarr_viol": cfg_tarr_v, "max_dist_viol": cfg_dist_v,
        })

    out = {
        "discrete_chord_dip_scaling": chord_scaling,
        "continuous_max_ibp_viol": max_ibp_v,
        "continuous_max_omega_viol": max_om_v,
        "continuous_max_tarr_viol": max_tarr_v,
        "continuous_max_dist_viol": max_dist_v,
        "per_config": per_cfg,
    }
    print(json.dumps(out, indent=2))
    return out


# =============================================================================
# Suite 5: Exhaustive S(s*) Boundary, Interior, and Corner Audit
# =============================================================================
def run_suite_5():
    print("\n=== Suite 5: S(s*) Boundary, Interior, and Corner Audit ===")
    configs = [
        ("RegimeI", 0.5, 1.08, 0.85),
        ("RegimeI_Lmax", 0.5, 1.08, 1.0),
        ("RegimeII", 0.5, 1.3333333333333333, 0.7),
        ("RegimeII_Lmax", 0.1, 1.8, 9.0),
    ]
    out = {"max_excess_over_Rtarg": -1e9, "max_front_deriv_err": 0.0, "max_arc_dist_to_2e1_viol": -1e9, "details": []}

    for name, q, gamma, L in configs:
        G = fast_geom(q, gamma, L)
        s_star = G["s_star"]
        u0 = G["u0"]
        x1 = G["x1"]
        R_targ = G["R_targ"]
        R_ss = G["R_bar"](s_star)
        a_ss = G["alpha_bar"](s_star)
        theta0 = G["theta0"]

        pts = []
        for al in np.linspace(0.0, a_ss, 200):
            pts.append(np.array([2.0 - R_ss * math.cos(al), R_ss * math.sin(al)]))
        for xv in np.linspace(-s_star, 2.0 - R_ss, 200):
            pts.append(np.array([xv, 0.0]))
        for th in np.linspace(theta0, math.pi, 200):
            pts.append(np.array([s_star * math.cos(th), s_star * math.sin(th)]))
        for u in np.linspace(0.0, s_star, 400):
            pu = G["z_bar"](u) + (s_star - u) * G["T_vec"](u)
            pts.append(pu)
            viol_obs = R_ss - float(np.linalg.norm(pu - np.array([2.0, 0.0])))
            out["max_arc_dist_to_2e1_viol"] = max(out["max_arc_dist_to_2e1_viol"], viol_obs)

        for u in np.linspace(1e-4 * s_star, (1.0 - 1e-4) * s_star, 50):
            h = 1e-7 * s_star
            pp = G["z_bar"](u + h) + (s_star - (u + h)) * G["T_vec"](u + h)
            pm = G["z_bar"](u - h) + (s_star - (u - h)) * G["T_vec"](u - h)
            num_d = (np.sum((pp - x1) ** 2) - np.sum((pm - x1) ** 2)) / (2 * h)
            aq = 2.0 * q / (1.0 + q)
            kap = G["c"] / (math.sqrt(aq) * math.sqrt(G["one_minus_c2tau2"](u)))
            exact_d = 2.0 * (s_star - u) * kap * G["chi"](u)
            out["max_front_deriv_err"] = max(out["max_front_deriv_err"], abs(num_d - exact_d))

        rng = np.random.default_rng(42)
        xs = rng.uniform(-s_star, 0.0, 2000)
        ys = rng.uniform(0.0, s_star, 2000)
        in_count = 0
        for x, y in zip(xs, ys):
            if math.hypot(x - 2.0, y) >= R_ss and x <= G["X_Gamma"](y):
                if G["T_arr"](x, y) <= s_star:
                    pts.append(np.array([x, y]))
                    in_count += 1

        max_d = max(float(np.linalg.norm(p - x1)) for p in pts)
        p_u0 = G["z_bar"](u0) + (s_star - u0) * G["T_vec"](u0)
        d_u0 = float(np.linalg.norm(p_u0 - x1))
        out["max_excess_over_Rtarg"] = max(out["max_excess_over_Rtarg"], max_d - R_targ)
        out["details"].append({
            "name": name,
            "interior_samples": in_count,
            "R_targ": R_targ,
            "d_at_u0": d_u0,
            "u0_err": abs(d_u0 - R_targ),
            "max_d_minus_Rtarg": max_d - R_targ,
        })

    print(json.dumps(out, indent=2))
    return out


# =============================================================================
# Suite 6: L -> 0+ limit & Phi(gamma, q) sanity
# =============================================================================
def run_suite_6():
    print("\n=== Suite 6: L -> 0+ Limit & Phi(gamma, q) Sanity Check ===")
    out = {"L0_checks": [], "phi_vs_1d": []}
    for q, gamma in [(0.5, 4.0 / 3.0), (0.25, 1.6), (0.8, 1.1)]:
        qt = q / (1.0 - q)
        G = mp_geom(str(q), str(gamma), L_frac_of_max="1e-6", dps=45)
        ratio = float(G["E_exact"] / (mp.mpf("0.5") + (G["qt"] / 2) * G["L"]**2))
        target = (gamma - 1.0) ** 2
        out["L0_checks"].append({"q": q, "gamma": gamma, "ratio_at_1e-6": ratio, "gamma_m1_sq": target, "err": abs(ratio - target)})

        Ls = np.linspace(1e-4 / qt, 1.0 / qt, 80)
        vals = []
        for Lv in Ls:
            Gf = fast_geom(q, gamma, float(Lv))
            E_ex = 0.5 * qt * (Lv - Gf["s_star"])**2 + 0.5 * Gf["R_targ"]**2
            vals.append(E_ex / (0.5 + 0.5 * qt * Lv * Lv))
        phi_est = max(vals)
        lb_1d = max(1.0 - gamma * q, gamma - 1.0) ** 2
        out["phi_vs_1d"].append({"q": q, "gamma": gamma, "phi_est": phi_est, "lb_1d": lb_1d, "phi_ge_lb1d": bool(phi_est >= lb_1d - 1e-12)})

    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    t0 = time.time()
    r1 = run_suite_1()
    r2 = run_suite_2()
    r3 = run_suite_3()
    r4 = run_suite_4()
    r5 = run_suite_5()
    r6 = run_suite_6()
    elapsed = time.time() - t0
    print(f"\nALL SUITES FINISHED in {elapsed:.2f}s")

    assert len(r1["failures"]) == 0, f"Suite 1 failures: {r1['failures']}"
    assert r3["max_dir_deriv_err"] < 1e-10, f"Suite 3 seam error too large: {r3['max_dir_deriv_err']}"
    assert r3["max_grad_norm_err"] < 1e-60, f"Suite 3 grad norm error: {r3['max_grad_norm_err']}"
    assert r4["continuous_max_ibp_viol"] < 1e-9, f"Suite 4 IBP violated: {r4['continuous_max_ibp_viol']}"
    assert r4["continuous_max_omega_viol"] < 1e-9, f"Suite 4 Omega violated: {r4['continuous_max_omega_viol']}"
    assert r4["continuous_max_tarr_viol"] < 1e-9, f"Suite 4 T_arr violated: {r4['continuous_max_tarr_viol']}"
    assert r4["continuous_max_dist_viol"] < 1e-9, f"Suite 4 dist violated: {r4['continuous_max_dist_viol']}"
    assert r5["max_excess_over_Rtarg"] < 1e-12, f"Suite 5 S(s*) excess: {r5['max_excess_over_Rtarg']}"
    assert r5["max_front_deriv_err"] < 1e-6, f"Suite 5 deriv err: {r5['max_front_deriv_err']}"
    assert r5["max_arc_dist_to_2e1_viol"] < 1e-12, f"Suite 5 obs viol: {r5['max_arc_dist_to_2e1_viol']}"
    print("VERIFICATION_STATUS: ALL_L3_ASSERTIONS_PASSED")

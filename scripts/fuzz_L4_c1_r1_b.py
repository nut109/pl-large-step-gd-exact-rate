#!/usr/bin/env python3
"""
Comprehensive high-precision fuzz & geometry verification for Blueprint Lemma L4
(Unified 2D Closed-Form Extremizer Family).
Runs strictly on the remote server.
"""
import math
import sys
import numpy as np
import mpmath as mp
from scipy.optimize import brentq, minimize


def l2_params(q: float, L: float):
    qt = q / (1.0 - q)
    A = 1.0 + 0.5 * qt * L * L
    alpha_q = 2.0 * q / (1.0 + q)
    c = math.sqrt(qt * (qt + 0.5) / A)
    return qt, A, alpha_q, c


def one_minus_c2_tau2(s: float, q: float, L: float) -> float:
    qt, A, _, _ = l2_params(q, L)
    rem0 = max(0.0, (1.0 - qt * L) * (1.0 + qt * L))
    return (rem0 + qt * (qt + 0.5) * s * (2.0 * L - s)) / A


def R_bar(s: float, q: float, L: float) -> float:
    qt, A, _, _ = l2_params(q, L)
    tau = L - s
    # Cancellation-free: A - 0.5*qt*(L-s)^2 = 1 + 0.5*qt*s*(2*L - s)
    return 2.0 * math.sqrt(1.0 + 0.5 * qt * s * (2.0 * L - s))


def R_bar_prime(s: float, q: float, L: float) -> float:
    qt, _, _, _ = l2_params(q, L)
    tau = L - s
    return 2.0 * qt * tau / R_bar(s, q, L)


def beta_func(s: float, q: float, L: float) -> float:
    qt, A, _, _ = l2_params(q, L)
    tau = L - s
    num = qt * tau
    den = math.sqrt(max(0.0, A * one_minus_c2_tau2(s, q, L)))
    return math.atan2(num, den)


def psi_tan(s: float, q: float, L: float) -> float:
    qt, _, alpha_q, c = l2_params(q, L)
    # Singularity-free across BOTH c*L -> 0 and c*L -> 1:
    # asin(c*L) - asin(c*(L-s)) = atan2(c*L*y_s - c*(L-s)*y_0, y_0*y_s + c^2*L*(L-s))
    x0 = c * L
    xs = c * (L - s)
    y_0 = math.sqrt(max(0.0, one_minus_c2_tau2(0.0, q, L)))
    y_s = math.sqrt(max(0.0, one_minus_c2_tau2(s, q, L)))
    d_asin = math.atan2(x0 * y_s - xs * y_0, y_0 * y_s + x0 * xs)
    b0 = beta_func(0.0, q, L)
    return d_asin / math.sqrt(alpha_q) - b0


def theta_func(s: float, q: float, L: float) -> float:
    return psi_tan(s, q, L) + beta_func(s, q, L)


def z_bar(s: float, q: float, L: float) -> np.ndarray:
    R = R_bar(s, q, L)
    th = theta_func(s, q, L)
    return np.array([2.0 - R * math.cos(th), R * math.sin(th)], dtype=float)


def T_vec(s: float, q: float, L: float) -> np.ndarray:
    pt = psi_tan(s, q, L)
    return np.array([math.sin(pt), math.cos(pt)], dtype=float)


def N_vec(s: float, q: float, L: float) -> np.ndarray:
    pt = psi_tan(s, q, L)
    return np.array([math.cos(pt), -math.sin(pt)], dtype=float)


def rho_perp(s: float, q: float, L: float) -> float:
    _, A, _, _ = l2_params(q, L)
    return 2.0 * math.sqrt(max(0.0, A * one_minus_c2_tau2(s, q, L)))


def s_vert_closed_form(q: float, L: float) -> float:
    qt, _, alpha_q, c = l2_params(q, L)
    # Exact cancellation-free closed form:
    # s_vert = L - (1/c)*sin(asin(c*L) - delta) = 2*L*sin^2(delta/2) + (sqrt(1 - c^2*L^2)/c)*sin(delta)
    # where delta = sqrt(alpha_q) * arcsin(qt * L).
    y0 = math.sqrt(min(1.0, max(0.0, one_minus_c2_tau2(0.0, q, L))))
    delta = math.sqrt(alpha_q) * beta_func(0.0, q, L)
    return 2.0 * L * (math.sin(0.5 * delta) ** 2) + (y0 / c) * math.sin(delta)


def g_T(s: float, q: float, gamma: float, L: float) -> float:
    qt, _, _, _ = l2_params(q, L)
    T = T_vec(s, q, L)
    return (gamma + 1.0) * T[0] + qt * (L - s)


def h_T(s: float, q: float, gamma: float, L: float) -> float:
    qt, _, _, _ = l2_params(q, L)
    T = T_vec(s, q, L)
    return (gamma + 1.0) * T[0] + 2.0 * qt * (L - s)


def g_N(s: float, q: float, gamma: float, L: float) -> float:
    N = N_vec(s, q, L)
    return (gamma + 1.0) * N[0] - rho_perp(s, q, L)


def solve_l2_critical(q: float, gamma: float, L: float):
    qt, _, _, _ = l2_params(q, L)
    s_vert = s_vert_closed_form(q, L)
    # Verify closed-form s_vert against root of psi_tan
    assert abs(psi_tan(s_vert, q, L)) < 1e-11, f"psi_tan(s_vert)={psi_tan(s_vert, q, L)}"

    u_T = brentq(lambda s: g_T(s, q, gamma, L), 0.0, s_vert, xtol=1e-14, rtol=1e-14)
    u_peak = brentq(lambda s: h_T(s, q, gamma, L), 0.0, u_T, xtol=1e-14, rtol=1e-14)

    gN_at_uT = g_N(u_T, q, gamma, L)
    if gN_at_uT >= 0.0:
        u0 = u_T
        s_star = u0
        regime = "arc"
    else:
        assert g_N(u_peak, q, gamma, L) > 0.0
        u0 = brentq(lambda s: g_N(s, q, gamma, L), u_peak, u_T, xtol=1e-14, rtol=1e-14)
        s_star = u0 - g_T(u0, q, gamma, L) / (qt + 1.0)
        regime = "tangent"

    z0 = z_bar(u0, q, L)
    T0 = T_vec(u0, q, L)
    x1 = np.array([1.0 - gamma, 0.0])
    v_star = z0 + (s_star - u0) * T0
    E_exact = 0.5 * qt * (L - s_star) ** 2 + 0.5 * float(np.dot(v_star - x1, v_star - x1))
    return s_vert, u_peak, u_T, u0, s_star, E_exact, regime


def psi_val_stable(v: np.ndarray, q: float, L: float, u0: float, z0: np.ndarray, T0: np.ndarray, N0: np.ndarray, rho0: float) -> float:
    """Cancellation-free exact evaluation of psi_{q, L, u0}(v) using (t, sigma) identity."""
    qt = q / (1.0 - q)
    t = float(np.dot(v - z0, T0))
    sig = float(np.dot(v - z0, N0))
    if t >= 0.0:
        return 0.5 * qt * (L - u0 - t) ** 2 + 0.25 * sig * (2.0 * rho0 - sig)
    return 0.5 * qt * (L - u0) ** 2 - qt * (L - u0) * t - 0.25 * t * t + 0.25 * sig * (2.0 * rho0 - sig)


def psi_val_raw(v: np.ndarray, q: float, L: float, z0: np.ndarray, T0: np.ndarray) -> float:
    qt = q / (1.0 - q)
    tp = max(0.0, float(np.dot(v - z0, T0)))
    return 0.5 * qt * L * L + float(v[0]) + 0.25 * (2.0 * qt + 1.0) * tp * tp - 0.25 * float(np.dot(v, v))


def w0_vec(v: np.ndarray, q: float, z0: np.ndarray, T0: np.ndarray) -> np.ndarray:
    qt = q / (1.0 - q)
    tp = max(0.0, float(np.dot(v - z0, T0)))
    return np.array([1.0, 0.0]) + 0.5 * (2.0 * qt + 1.0) * tp * T0


def mpmath_verify_extreme_cases():
    """Verify extreme boundary cases to 50 decimal digits using mpmath (zero float64 cancellation)."""
    mp.mp.dps = 50
    cases = [
        (mp.mpf("0.001"), mp.mpf("1.0001"), None),  # L = 1/qt
        (mp.mpf("0.001"), mp.mpf("1.5"), None),     # L = 1/qt
        (mp.mpf("0.001"), mp.mpf("1.998"), None),   # L = 1/qt
        (mp.mpf("0.5"), mp.mpf("4") / mp.mpf("3"), None),
        (mp.mpf("0.999"), mp.mpf("1.0005"), None),
    ]
    max_mp_psi_end = mp.mpf("0")
    max_mp_cancel = mp.mpf("0")
    max_mp_gradQT = mp.mpf("0")
    min_mp_gradQN = mp.mpf("1e9")
    for (q, gamma, L_opt) in cases:
        qt = q / (1 - q)
        L = (1 / qt) if L_opt is None else L_opt
        A = 1 + mp.mpf("0.5") * qt * L * L
        alpha_q = 2 * q / (1 + q)
        c = mp.sqrt(qt * (qt + mp.mpf("0.5")) / A)

        def om_c2_tau2(s):
            return (1 - (qt * L) ** 2 + qt * (qt + mp.mpf("0.5")) * s * (2 * L - s)) / A

        def R_m(s):
            return 2 * mp.sqrt(1 + mp.mpf("0.5") * qt * s * (2 * L - s))

        def beta_m(s):
            return mp.atan2(qt * (L - s), mp.sqrt(A * om_c2_tau2(s)))

        def ptan_m(s):
            y_s = mp.sqrt(om_c2_tau2(s))
            y_0 = mp.sqrt(om_c2_tau2(mp.mpf("0")))
            return (mp.asin(y_s) - mp.asin(y_0)) / mp.sqrt(alpha_q) - beta_m(mp.mpf("0"))

        def z_m(s):
            R = R_m(s)
            th = ptan_m(s) + beta_m(s)
            return (2 - R * mp.cos(th), R * mp.sin(th))

        def T_m(s):
            pt = ptan_m(s)
            return (mp.sin(pt), mp.cos(pt))

        def N_m(s):
            pt = ptan_m(s)
            return (mp.cos(pt), -mp.sin(pt))

        def rho_m(s):
            return 2 * mp.sqrt(A * om_c2_tau2(s))

        # Solve s_vert, u_T, u_0 in 50-digit arithmetic
        asin_cL = mp.pi / 2 - mp.asin(mp.sqrt(om_c2_tau2(mp.mpf("0"))))
        s_vert = L - mp.sin(asin_cL - mp.sqrt(alpha_q) * beta_m(mp.mpf("0"))) / c
        assert abs(ptan_m(s_vert)) < mp.mpf("1e-45")

        def gT_m(s):
            return (gamma + 1) * T_m(s)[0] + qt * (L - s)

        def hT_m(s):
            return (gamma + 1) * T_m(s)[0] + 2 * qt * (L - s)

        def gN_m(s):
            return (gamma + 1) * N_m(s)[0] - rho_m(s)

        # Bisect u_T, u_peak, u_0 to 45 digits
        def bisect(fn, lo, hi):
            flo = fn(lo)
            for _ in range(160):
                mid = (lo + hi) / 2
                fmid = fn(mid)
                if (flo <= 0 and fmid <= 0) or (flo >= 0 and fmid >= 0):
                    lo, flo = mid, fmid
                else:
                    hi = mid
            return (lo + hi) / 2

        u_T = bisect(gT_m, mp.mpf("0"), s_vert)
        u_peak = bisect(hT_m, mp.mpf("0"), u_T)
        if gN_m(u_T) >= 0:
            u0 = u_T
            s_star = u0
        else:
            u0 = bisect(gN_m, u_peak, u_T)
            s_star = u0 - gT_m(u0) / (qt + 1)

        z0 = z_m(u0)
        T0 = T_m(u0)
        N0 = N_m(u0)
        p_end = (z0[0] + (L - u0) * T0[0], z0[1] + (L - u0) * T0[1])

        def psi_raw_m(v):
            tp = max(mp.mpf("0"), (v[0] - z0[0]) * T0[0] + (v[1] - z0[1]) * T0[1])
            return mp.mpf("0.5") * qt * L * L + v[0] + mp.mpf("0.25") * (2 * qt + 1) * tp * tp - mp.mpf("0.25") * (v[0] ** 2 + v[1] ** 2)

        def pl_margin_m(v):
            tp = max(mp.mpf("0"), (v[0] - z0[0]) * T0[0] + (v[1] - z0[1]) * T0[1])
            w0 = (1 + mp.mpf("0.5") * (2 * qt + 1) * tp * T0[0], mp.mpf("0.5") * (2 * qt + 1) * tp * T0[1])
            d0 = w0[0] - mp.mpf("0.5") * v[0]
            d1 = w0[1] - mp.mpf("0.5") * v[1]
            return d0 * d0 + d1 * d1 - 2 * qt * psi_raw_m(v)

        max_mp_psi_end = max(max_mp_psi_end, abs(psi_raw_m(p_end)))

        # Test interior t > 0 exact cancellation to 45 digits
        # q0 on closing chord where <lam*p_end - z0, T0> = 0
        lam0 = (z0[0] * T0[0] + z0[1] * T0[1]) / (p_end[0] * T0[0] + p_end[1] * T0[1])
        q0 = (lam0 * p_end[0], lam0 * p_end[1])
        # interior point in triangle(z0, q0, p_end)
        v_in = ((z0[0] + q0[0] + p_end[0]) / 3, (z0[1] + q0[1] + p_end[1]) / 3)
        sig_in = (v_in[0] - z0[0]) * N0[0] + (v_in[1] - z0[1]) * N0[1]
        v_hat = (z0[0] + sig_in * N0[0], z0[1] + sig_in * N0[1])
        max_mp_cancel = max(max_mp_cancel, abs(pl_margin_m(v_in) - pl_margin_m(v_hat)))
        assert pl_margin_m(v_in) >= 0

        # Test gradQ at v* to 45 digits
        gradQ = (
            gamma + mp.mpf("0.5") * z0[0] + (qt + 1) * (s_star - u0) * T0[0],
            mp.mpf("0.5") * z0[1] + (qt + 1) * (s_star - u0) * T0[1],
        )
        gQT = gradQ[0] * T0[0] + gradQ[1] * T0[1]
        gQN = gradQ[0] * N0[0] + gradQ[1] * N0[1]
        max_mp_gradQT = max(max_mp_gradQT, abs(gQT))
        min_mp_gradQN = min(min_mp_gradQN, gQN)
        assert abs(gQT) < mp.mpf("1e-40") and gQN > 0

    return float(max_mp_psi_end), float(max_mp_cancel), float(max_mp_gradQT), float(min_mp_gradQN)


def main():
    rng = np.random.default_rng(20260401)

    test_cases = []
    q_grid = [1e-3, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 0.999]
    for q in q_grid:
        qt = q / (1.0 - q)
        gammas = [
            1.0 + 1e-4 * (1.0 - q),
            1.0 + 0.2 * (1.0 - q),
            2.0 / (1.0 + q),
            1.0 + 0.8 * (1.0 - q),
            2.0 - q - 1e-4 * (1.0 - q),
        ]
        Ls = [1e-3 / qt, 0.1 / qt, 0.5 / qt, 0.9 / qt, 1.0 / qt]
        for gamma in gammas:
            for L in Ls:
                test_cases.append((q, gamma, L))

    for _ in range(250):
        q = float(rng.uniform(1e-3, 1.0 - 1e-3))
        qt = q / (1.0 - q)
        gamma = float(rng.uniform(1.0 + 1e-4 * (1.0 - q), 2.0 - q - 1e-4 * (1.0 - q)))
        L = float(rng.uniform(1e-4 / qt, 1.0 / qt))
        test_cases.append((q, gamma, L))

    max_psi_end_err = 0.0
    max_psi_raw_vs_stable_rel = 0.0
    min_psi_K = float("inf")
    min_sigma_margin = float("inf")
    min_2N01_gap = float("inf")
    min_pl_int_t0 = float("inf")
    max_cancel_err = 0.0
    min_pl_int_tpos = float("inf")
    max_arc_proj_err = 0.0
    max_seg_proj_err = 0.0
    min_chord_dot = float("inf")
    min_T0_nc = float("inf")
    min_N0_nc = float("inf")
    min_pend_N0 = float("inf")
    min_pend_y = float("inf")
    max_pend_x = -float("inf")
    max_gradQ_T0 = 0.0
    min_gradQ_N0 = float("inf")
    max_E_formula_err = 0.0
    max_minimax_err = 0.0
    min_hT_prime_at_peak = float("inf")
    min_gT_prime_at_uT = float("inf")
    s_star_max_ratio_to_uT = 0.0
    regimes = {"arc": 0, "tangent": 0}
    failures = []

    for idx, (q, gamma, L) in enumerate(test_cases):
        qt, A, alpha_q, c = l2_params(q, L)
        s_vert, u_peak, u_T, u0, s_star, E_exact, regime = solve_l2_critical(q, gamma, L)
        regimes[regime] += 1

        if not (0.0 < u_peak < u_T < s_vert < L):
            failures.append(f"Case {idx}: ordering failed: u_peak={u_peak}, u_T={u_T}, s_vert={s_vert}, L={L}")
        if not (0.0 < u0 <= s_star <= u_T + 1e-12):
            failures.append(f"Case {idx}: u0/s_star/u_T ordering failed: u0={u0}, s_star={s_star}, u_T={u_T}")
        s_star_max_ratio_to_uT = max(s_star_max_ratio_to_uT, s_star / u_T)

        # Verify analytic derivatives h_T'(u_peak) > 0 and g_T'(u_T) > 0
        kap_peak = (1.0 + 2.0 * qt) / rho_perp(u_peak, q, L)
        hTp = (gamma + 1.0) * kap_peak * N_vec(u_peak, q, L)[0] - 2.0 * qt
        min_hT_prime_at_peak = min(min_hT_prime_at_peak, hTp)
        kap_uT = (1.0 + 2.0 * qt) / rho_perp(u_T, q, L)
        gTp = (gamma + 1.0) * kap_uT * N_vec(u_T, q, L)[0] - qt
        min_gT_prime_at_uT = min(min_gT_prime_at_uT, gTp)

        z0 = z_bar(u0, q, L)
        T0 = T_vec(u0, q, L)
        N0 = N_vec(u0, q, L)
        T_init = T_vec(0.0, q, L)
        N_init = N_vec(0.0, q, L)
        p_end = z0 + (L - u0) * T0
        rho0 = rho_perp(u0, q, L)
        e1 = np.array([1.0, 0.0])

        max_pend_x = max(max_pend_x, float(p_end[0]))
        min_pend_y = min(min_pend_y, float(p_end[1]))
        ell_c = float(np.linalg.norm(p_end))
        n_c = np.array([p_end[1], -p_end[0]]) / ell_c
        T0_nc = float(np.dot(T0, n_c))
        N0_nc = float(np.dot(N0, n_c))
        pend_N0 = float(np.dot(p_end, N_init))
        min_T0_nc = min(min_T0_nc, T0_nc)
        min_N0_nc = min(min_N0_nc, N0_nc)
        min_pend_N0 = min(min_pend_N0, pend_N0)

        # Compute q0 = lam0 * p_end on closing chord with <q0 - z0, T0> = 0
        lam0 = float(np.dot(z0, T0) / np.dot(p_end, T0))
        if not (0.0 < lam0 < 1.0):
            failures.append(f"Case {idx}: bad lam0={lam0}")
        q0 = lam0 * p_end
        sig0 = float(np.dot(q0 - z0, N0))

        # Check rho0 - sigma(0) == 2*N_{0,1} > 0
        sig_at_0 = float(np.dot(-z0, N0))
        min_2N01_gap = min(min_2N01_gap, rho0 - sig_at_0)
        assert abs((rho0 - sig_at_0) - 2.0 * N0[0]) < 1e-10 * max(1.0, rho0)

        # Sample points in K_{u0}
        arc_s = np.linspace(0.0, u0, 21)
        arc_pts = np.array([z_bar(s, q, L) for s in arc_s])
        seg_t = np.linspace(0.0, L - u0, 15)
        seg_pts = np.array([z0 + t * T0 for t in seg_t])
        int_pts = []
        for _ in range(30):
            k = rng.integers(0, len(arc_pts))
            w_bary = rng.dirichlet([1.0, 1.0, 1.0])
            int_pts.append(w_bary[1] * arc_pts[k] + w_bary[2] * p_end)
        # Also sample specifically inside triangle(z0, q0, p_end) (the t > 0 region)
        for _ in range(15):
            w_bary = rng.dirichlet([1.0, 1.0, 1.0])
            int_pts.append(w_bary[0] * z0 + w_bary[1] * q0 + w_bary[2] * p_end)
        int_pts = np.array(int_pts)

        all_pts = np.vstack([arc_pts, seg_pts, int_pts])
        for v in all_pts:
            sig = float(np.dot(v - z0, N0))
            if sig < -1e-10 * max(1.0, rho0) or sig > sig_at_0 + 1e-10 * max(1.0, rho0):
                failures.append(f"Case {idx}: sigma out of [0, sigma(0)]: {sig} vs {sig_at_0}")
            min_sigma_margin = min(min_sigma_margin, rho0 - sig)
            pv = psi_val_stable(v, q, L, u0, z0, T0, N0, rho0)
            pv_raw = psi_val_raw(v, q, L, z0, T0)
            scale = max(1.0, 0.5 * qt * L * L, float(np.dot(v, v)))
            max_psi_raw_vs_stable_rel = max(max_psi_raw_vs_stable_rel, abs(pv - pv_raw) / scale)
            min_psi_K = min(min_psi_K, pv)
            if pv < -1e-12:
                failures.append(f"Case {idx}: stable psi < 0: {pv}")

        max_psi_end_err = max(max_psi_end_err, abs(psi_val_stable(p_end, q, L, u0, z0, T0, N0, rho0)))

        # L4(2a) & (2b)
        for v in int_pts:
            t_val = float(np.dot(v - z0, T0))
            sig = float(np.dot(v - z0, N0))
            w = w0_vec(v, q, z0, T0)
            pv = psi_val_stable(v, q, L, u0, z0, T0, N0, rho0)
            pl_margin = float(np.dot(w - 0.5 * v, w - 0.5 * v)) - 2.0 * qt * pv
            if t_val <= 0.0:
                min_pl_int_t0 = min(min_pl_int_t0, pl_margin)
                if pl_margin < 1.0 - (qt * L) ** 2 - 1e-9 * max(1.0, abs(pl_margin)):
                    failures.append(f"Case {idx}: 2a failed")
            else:
                if sig > sig0 + 1e-10 * max(1.0, sig0):
                    failures.append(f"Case {idx}: t>0 point has sigma > sigma0: {sig} > {sig0}")
                v_hat = z0 + sig * N0
                w_hat = w0_vec(v_hat, q, z0, T0)
                pv_hat = psi_val_stable(v_hat, q, L, u0, z0, T0, N0, rho0)
                pl_margin_hat = float(np.dot(w_hat - 0.5 * v_hat, w_hat - 0.5 * v_hat)) - 2.0 * qt * pv_hat
                scale = max(1.0, abs(pl_margin_hat))
                max_cancel_err = max(max_cancel_err, abs(pl_margin - pl_margin_hat) / scale)
                min_pl_int_tpos = min(min_pl_int_tpos, pl_margin)
                if pl_margin < 1.0 - (qt * L) ** 2 - 1e-9 * max(1.0, abs(pl_margin)):
                    failures.append(f"Case {idx}: 2b failed")

        # L4(2c)
        for s in arc_s[1:-1]:
            v = z_bar(s, q, L)
            Tu = T_vec(s, q, L)
            Nu = N_vec(s, q, L)
            pv = psi_val_stable(v, q, L, u0, z0, T0, N0, rho0)
            for a in [0.0, 1.0]:
                w = e1 - a * Nu
                proj = float(np.dot(w - 0.5 * v, -Tu))
                target = qt * (L - s)
                max_arc_proj_err = max(max_arc_proj_err, abs(proj - target), abs(target - math.sqrt(max(0.0, 2.0 * qt * pv))))

        for t in seg_t:
            v = z0 + t * T0
            s = u0 + t
            pv = psi_val_stable(v, q, L, u0, z0, T0, N0, rho0)
            w0 = w0_vec(v, q, z0, T0)
            for a in [0.0, 0.5 * rho0, 2.0]:
                w = w0 - a * N0
                proj = float(np.dot(w - 0.5 * v, -T0))
                target = qt * (L - s)
                max_seg_proj_err = max(max_seg_proj_err, abs(proj - target), abs(target - math.sqrt(max(0.0, 2.0 * qt * pv))))

        # L4(2d)
        for lam in [0.1, 0.5, 0.9]:
            v = lam * p_end
            w0 = w0_vec(v, q, z0, T0)
            min_chord_dot = min(min_chord_dot, float(np.dot(w0 - 0.5 * v, n_c)))

        # L4(3)
        gradQ = gamma * e1 + 0.5 * z0 + (qt + 1.0) * (s_star - u0) * T0
        max_gradQ_T0 = max(max_gradQ_T0, abs(float(np.dot(gradQ, T0))))
        min_gradQ_N0 = min(min_gradQ_N0, float(np.dot(gradQ, N0)))
        E_alt = 0.5 * qt * (qt + 1.0) * (L - s_star) ** 2 + 0.5 * (g_N(u0, q, gamma, L)) ** 2
        max_E_formula_err = max(max_E_formula_err, abs(E_exact - E_alt))

        # Check minimax identity E_exact = max_{u in [0, s_vert]} min_{s in [0, L]} Q(Gamma_u(s)) on a subset
        if idx < 40:
            x1 = np.array([1.0 - gamma, 0.0])
            u_grid = np.unique(np.concatenate([np.linspace(0.0, s_vert, 60), [u0, u_T]]))
            best_H = -float("inf")
            for u_try in u_grid:
                zu = z_bar(u_try, q, L)
                Tu = T_vec(u_try, q, L)
                # min over [0, u_try] along curve + min over [u_try, L] along tangent ray
                s_cand = min(L, max(u_try, u_try - g_T(u_try, q, gamma, L) / (qt + 1.0)))
                v_ray = zu + (s_cand - u_try) * Tu
                val_ray = 0.5 * qt * (L - s_cand) ** 2 + 0.5 * float(np.dot(v_ray - x1, v_ray - x1))
                # curve minimum on [0, u_try] is at min(u_try, u_T)
                s_c_opt = min(u_try, u_T)
                v_curv = z_bar(s_c_opt, q, L)
                val_curv = 0.5 * qt * (L - s_c_opt) ** 2 + 0.5 * float(np.dot(v_curv - x1, v_curv - x1))
                best_H = max(best_H, min(val_ray, val_curv))
            max_minimax_err = max(max_minimax_err, abs(best_H - E_exact))

    # High-precision 50-digit mpmath check on extreme boundary cases
    mp_psi_end, mp_cancel, mp_gradQT, mp_gradQN = mpmath_verify_extreme_cases()

    # Direct 2D Moreau envelope f_{q, L, u0}(x) check on 6 representative cases (both regimes, L=1/qt, small L)
    rep_cases = [
        (0.5, 4.0 / 3.0, 1.0),
        (0.5, 4.0 / 3.0, 0.6),
        (0.25, 1.6, 1.0 / (0.25 / 0.75)),
        (0.25, 1.15, 0.9 / (0.25 / 0.75)),
        (0.75, 1.1, 0.5 / (0.75 / 0.25)),
        (0.1, 1.8, 0.2 / (0.1 / 0.9)),
    ]
    direct_pl_viol = 0.0
    direct_lip = 0.0
    direct_f0_err = 0.0
    direct_g0_err = 0.0
    direct_f1_err = 0.0

    for (q, gamma, L) in rep_cases:
        qt = q / (1.0 - q)
        s_vert, _, _, u0, s_star, E_exact, _ = solve_l2_critical(q, gamma, L)
        z0 = z_bar(u0, q, L)
        T0 = T_vec(u0, q, L)
        N0 = N_vec(u0, q, L)
        rho0 = rho_perp(u0, q, L)
        p_end = z0 + (L - u0) * T0
        e_c = p_end / float(np.linalg.norm(p_end))

        def Gamma(s):
            return z_bar(s, q, L) if s <= u0 else z0 + (s - u0) * T0

        def Gamma_prime(s):
            return T_vec(s, q, L) if s <= u0 else T0

        def eval_f_and_grad(x):
            def obj_and_jac(params):
                s, lam = float(params[0]), float(params[1])
                g = Gamma(s)
                gp = Gamma_prime(s)
                xc = float(np.dot(g, e_c))
                xcp = float(np.dot(gp, e_c))
                v = (1.0 - lam) * g + lam * (xc * e_c)
                val = psi_val_stable(v, q, L, u0, z0, T0, N0, rho0) + 0.5 * float(np.dot(x - v, x - v))
                grad_v = w0_vec(v, q, z0, T0) + 0.5 * v - x
                dv_ds = (1.0 - lam) * gp + lam * (xcp * e_c)
                dv_dlam = xc * e_c - g
                return val, np.array([float(np.dot(grad_v, dv_ds)), float(np.dot(grad_v, dv_dlam))])

            best_val = float("inf")
            best_p = (0.0, 0.0)
            for s_try in np.linspace(0.0, L, 25):
                for l_try in [0.0, 0.35, 0.7, 1.0]:
                    val, _ = obj_and_jac((s_try, l_try))
                    if val < best_val:
                        best_val = val
                        best_p = (s_try, l_try)
            res = minimize(
                obj_and_jac,
                best_p,
                jac=True,
                method="L-BFGS-B",
                bounds=[(0.0, L), (0.0, 1.0)],
                options={"ftol": 0.0, "gtol": 1e-14},
            )
            s_opt, lam_opt = float(res.x[0]), float(res.x[1])
            g = Gamma(s_opt)
            xc = float(np.dot(g, e_c))
            v_opt = (1.0 - lam_opt) * g + lam_opt * (xc * e_c)
            return float(res.fun), x - v_opt

        e1 = np.array([1.0, 0.0])
        x1 = np.array([1.0 - gamma, 0.0])
        f0, g0 = eval_f_and_grad(e1)
        f1, _ = eval_f_and_grad(x1)
        direct_f0_err = max(direct_f0_err, abs(f0 - (0.5 + 0.5 * qt * L * L)))
        direct_g0_err = max(direct_g0_err, float(np.linalg.norm(g0 - e1)))
        direct_f1_err = max(direct_f1_err, abs(f1 - E_exact))

        xs = rng.uniform(-3.5, 3.5, size=(60, 2))
        gs = []
        for x in xs:
            fx, gx = eval_f_and_grad(x)
            gs.append(gx)
            direct_pl_viol = max(direct_pl_viol, 2.0 * q * fx - float(np.dot(gx, gx)))
        gs = np.array(gs)
        for i in range(len(xs)):
            for j in range(i + 1, len(xs)):
                dx = float(np.linalg.norm(xs[i] - xs[j]))
                dg = float(np.linalg.norm(gs[i] - gs[j]))
                if dx > 1e-9:
                    direct_lip = max(direct_lip, dg / dx)

    # Check continuity & L->0+ limit on several (q, gamma) pairs
    max_lim_err = 0.0
    max_step_jump = 0.0
    for (qt_q, qt_g) in [(0.5, 4.0 / 3.0), (0.2, 1.3), (0.8, 1.15)]:
        qt_val = qt_q / (1.0 - qt_q)
        Ls = np.linspace(1e-5 / qt_val, 1.0 / qt_val, 300)
        Rs = [solve_l2_critical(qt_q, qt_g, L)[5] / (0.5 + 0.5 * qt_val * L * L) for L in Ls]
        max_lim_err = max(max_lim_err, abs(Rs[0] - (qt_g - 1.0) ** 2))
        max_step_jump = max(max_step_jump, float(np.max(np.abs(np.diff(Rs)))))

    print("=== L4 COMPREHENSIVE FUZZ & HIGH-PRECISION VERIFICATION ===")
    print(f"Total parameter triples:  {len(test_cases)} (regimes: {regimes})")
    print(f"Failures count:           {len(failures)}")
    for f in failures[:10]:
        print("  FAILURE:", f)
    print(f"max(s_star / u_T):        {s_star_max_ratio_to_uT:.6f} (must be <= 1)")
    print(f"min h_T'(u_peak):         {min_hT_prime_at_peak:.3e} (> 0)")
    print(f"min g_T'(u_T):            {min_gT_prime_at_uT:.3e} (> 0)")
    print(f"max p_end_x / min p_end_y:{max_pend_x:.3e} / {min_pend_y:.3e}")
    print(f"min (rho0 - sigma):       {min_sigma_margin:.3e} (min 2*N01={min_2N01_gap:.3e})")
    print(f"min psi on K_u0:          {min_psi_K:.3e}")
    print(f"max |psi(p_end)|:         {max_psi_end_err:.3e}")
    print(f"max rel |raw - stable|:   {max_psi_raw_vs_stable_rel:.3e}")
    print(f"min PL margin 2a / 2b:    {min_pl_int_t0:.3e} / {min_pl_int_tpos:.3e}")
    print(f"max rel 2b cancel err:    {max_cancel_err:.3e}")
    print(f"max 2c arc / seg err:     {max_arc_proj_err:.3e} / {max_seg_proj_err:.3e}")
    print(f"min 2d <T0,n_c> / <N0,n_c> / dot: {min_T0_nc:.3e} / {min_N0_nc:.3e} / {min_chord_dot:.3e}")
    print(f"min 2e <p_end, N(0)>:     {min_pend_N0:.3e}")
    print(f"max |<gradQ,T0>| / min <gradQ,N0>: {max_gradQ_T0:.3e} / {min_gradQ_N0:.3e}")
    print(f"max |E_exact - E_alt|:    {max_E_formula_err:.3e}")
    print(f"max minimax identity err: {max_minimax_err:.3e}")
    print(f"50-digit mpmath extreme:  |psi(p_end)|={mp_psi_end:.2e}, cancel={mp_cancel:.2e}, |gQT|={mp_gradQT:.2e}, min gQN={mp_gradQN:.2e}")
    print(f"Direct 2D Moreau (6 cases): f0_err={direct_f0_err:.2e}, g0_err={direct_g0_err:.2e}, f1_err={direct_f1_err:.2e}, pl_viol={direct_pl_viol:.2e}, lip={direct_lip:.6f}")
    print(f"L4(4) continuity checks:  max L->0+ err={max_lim_err:.2e}, max adjacent diff={max_step_jump:.2e}")

    assert not failures
    assert mp_psi_end < 1e-40 and mp_cancel < 1e-40 and mp_gradQT < 1e-40 and mp_gradQN > 0
    assert direct_pl_viol <= 1e-7 and direct_lip <= 1.0 + 1e-6
    assert direct_f0_err < 1e-10 and direct_g0_err < 1e-10 and direct_f1_err < 1e-10
    assert max_minimax_err < 1e-10 and max_lim_err < 1e-8
    print("ALL L4 FUZZ & HIGH-PRECISION CHECKS PASSED!")


if __name__ == "__main__":
    main()

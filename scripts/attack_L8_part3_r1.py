import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import mpmath as mp
import numpy as np

mp.mp.dps = 45

def cvx_curve(q_val, L_val, s_val):
    q = mp.mpf(q_val)
    qt = q / (1 - q)
    L = mp.mpf(L_val)
    s = mp.mpf(s_val)
    aL = mp.asin(min(mp.mpf(1), qt * L))
    th = mp.asin(min(mp.mpf(1), max(mp.mpf(0), qt * (L - s))))
    x = -qt * L * s + qt * s * s / 2
    y = ((aL + mp.sin(aL) * mp.cos(aL)) - (th + mp.sin(th) * mp.cos(th))) / (2 * qt)
    Tx = -mp.sin(th)
    Ty = mp.cos(th)
    Nx = Ty
    Ny = -Tx
    kappa = qt / mp.cos(th) if mp.cos(th) > 0 else mp.inf
    return x, y, Tx, Ty, Nx, Ny, kappa, th

def eval_R_cvx(gamma_val, q_val, L_val):
    g = mp.mpf(gamma_val)
    q = mp.mpf(q_val)
    qt = q / (1 - q)
    L = mp.mpf(L_val)
    f0 = mp.mpf("0.5") + qt * L * L / 2
    if L == 0:
        return (g - 1) ** 2, "L0", mp.mpf(0), mp.mpf(0), mp.mpf(0), mp.mpf(0)

    def chi(s):
        x, y, Tx, Ty, Nx, Ny, _, _ = cvx_curve(q, L, s)
        return (x - (1 - g)) * Nx + y * Ny

    def hp(s):
        x, y, Tx, Ty, Nx, Ny, _, _ = cvx_curve(q, L, s)
        return -qt * (L - s) + (x - (1 - g)) * Tx + y * Ty

    if chi(L) >= 0:
        u_d = None
        u_max = L
    else:
        eps = L * mp.mpf("1e-12")
        while chi(eps) <= 0:
            eps /= 10
        lo, hi = eps, L
        for _ in range(145):
            mid = (lo + hi) / 2
            if chi(mid) > 0:
                lo = mid
            else:
                hi = mid
        u_d = (lo + hi) / 2
        u_max = u_d

    if u_d is not None:
        x, y, Tx, Ty, Nx, Ny, _, _ = cvx_curve(q, L, u_d)
        Rd = (x - (1 - g)) * Tx + y * Ty
        w_d = qt * (L - u_d)
        if Rd <= w_d:
            D = Rd + (L - u_d)
            E = q * D * D / 2
            return E / f0, "B", u_d, Rd, w_d, D

    lo, hi = mp.mpf(0), u_max
    for _ in range(145):
        mid = (lo + hi) / 2
        if hp(mid) < 0:
            lo = mid
        else:
            hi = mid
    s_star = (lo + hi) / 2
    x, y, Tx, Ty, Nx, Ny, kappa, _ = cvx_curve(q, L, s_star)
    E = qt * (L - s_star) ** 2 / 2 + ((x - (1 - g)) ** 2 + y ** 2) / 2
    chi_s = (x - (1 - g)) * Nx + y * Ny
    return E / f0, "A", s_star, chi_s, kappa, qt * (L - s_star)

def ncvx_F(aq, c_tau):
    x = min(mp.mpf(1), max(mp.mpf(0), c_tau))
    sa = mp.sqrt(aq)
    if x == 1:
        return mp.pi / (2 * sa) - mp.pi / 2
    omx2 = mp.sqrt(1 - x * x)
    return mp.asin(x) / sa - mp.atan2(sa * x, omx2)

def ncvx_curve(q_val, L_val, s_val):
    q = mp.mpf(q_val)
    qt = q / (1 - q)
    aq = 2 * q / (1 + q)
    L = mp.mpf(L_val)
    s = mp.mpf(s_val)
    A = 1 + qt * L * L / 2
    c = mp.sqrt(qt * (qt + mp.mpf("0.5")) / A)
    tau = L - s
    R = 2 * mp.sqrt(1 + qt * s * (2 * L - s) / 2)
    Rp = 2 * qt * tau / R
    omRp2 = mp.sqrt(max(mp.mpf(0), 4 * A * max(mp.mpf(0), 1 - (c * tau) ** 2)) / (R * R))
    alpha = ncvx_F(aq, c * L) - ncvx_F(aq, c * tau)
    x = 2 - R * mp.cos(alpha)
    y = R * mp.sin(alpha)
    Tx = -Rp * mp.cos(alpha) + omRp2 * mp.sin(alpha)
    Ty = Rp * mp.sin(alpha) + omRp2 * mp.cos(alpha)
    Nx = Ty
    Ny = -Tx
    kappa = (2 * qt + 1) / (R * omRp2) if omRp2 > 0 else mp.inf
    return x, y, Tx, Ty, Nx, Ny, kappa

def ncvx_s_cut(q_val, L_val):
    q = mp.mpf(q_val)
    qt = q / (1 - q)
    aq = 2 * q / (1 + q)
    L = mp.mpf(L_val)
    A = 1 + qt * L * L / 2
    c = mp.sqrt(qt * (qt + mp.mpf("0.5")) / A)
    delta = mp.sqrt(aq) * mp.asin(min(mp.mpf(1), qt * L))
    cL = min(mp.mpf(1), c * L)
    return L - mp.sin(mp.asin(cL) - delta) / c

def eval_R_ncvx(gamma_val, q_val, L_val):
    g = mp.mpf(gamma_val)
    q = mp.mpf(q_val)
    qt = q / (1 - q)
    L = mp.mpf(L_val)
    f0 = mp.mpf("0.5") + qt * L * L / 2
    if L == 0:
        return (g - 1) ** 2, "L0", mp.mpf(0), mp.mpf(0), mp.mpf(0), mp.mpf(0)
    s_cut = ncvx_s_cut(q, L)

    def chi(s):
        x, y, Tx, Ty, Nx, Ny, _ = ncvx_curve(q, L, s)
        return (x - (1 - g)) * Nx + y * Ny

    def hp(s):
        x, y, Tx, Ty, Nx, Ny, _ = ncvx_curve(q, L, s)
        return -qt * (L - s) + (x - (1 - g)) * Tx + y * Ty

    if chi(s_cut) >= 0:
        u_d = None
        u_max = s_cut
    else:
        eps = s_cut * mp.mpf("1e-12")
        while chi(eps) <= 0:
            eps /= 10
        lo, hi = eps, s_cut
        for _ in range(145):
            mid = (lo + hi) / 2
            if chi(mid) > 0:
                lo = mid
            else:
                hi = mid
        u_d = (lo + hi) / 2
        u_max = u_d

    if u_d is not None:
        x, y, Tx, Ty, Nx, Ny, _ = ncvx_curve(q, L, u_d)
        Rd = (x - (1 - g)) * Tx + y * Ty
        w_d = qt * (L - u_d)
        if Rd <= w_d:
            D = Rd + (L - u_d)
            E = q * D * D / 2
            return E / f0, "B", u_d, Rd, w_d, D

    lo, hi = mp.mpf(0), u_max
    for _ in range(145):
        mid = (lo + hi) / 2
        if hp(mid) < 0:
            lo = mid
        else:
            hi = mid
    s_star = (lo + hi) / 2
    x, y, Tx, Ty, Nx, Ny, kappa = ncvx_curve(q, L, s_star)
    E = qt * (L - s_star) ** 2 / 2 + ((x - (1 - g)) ** 2 + y ** 2) / 2
    chi_s = (x - (1 - g)) * Nx + y * Ny
    return E / f0, "A", s_star, chi_s, kappa, qt * (L - s_star)

q_test_list = [mp.mpf("0.001"), mp.mpf("0.01"), mp.mpf("0.05"), mp.mpf("0.1"),
               mp.mpf("0.25"), mp.mpf("0.5"), mp.mpf("0.75"), mp.mpf("0.9"), mp.mpf("0.99")]

for cls in ["CVX", "NCVX"]:
    print(f"\n==================== CLASS: {cls} ====================")
    for q in q_test_list:
        qt = q / (1 - q)
        aq = 2 * q / (1 + q)
        L_max = 1 / qt
        if cls == "CVX":
            psi_d = mp.findroot(lambda psi: mp.sin(2 * psi) / (2 * psi) - (1 - q) / (1 + q),
                                (mp.mpf("1e-12"), mp.pi / 2 - mp.mpf("1e-12")), solver="bisect")
            g_split = 1 + mp.sin(psi_d) ** 2 / (2 * qt) - mp.cos(psi_d) ** 2
            g_crit = (2 * q - 1 + mp.sqrt(1 + 4 * q - 4 * q * q)) / (2 * q)
            eval_R = eval_R_cvx
        else:
            th_cut = mp.pi / 2 * mp.sqrt(aq)
            th_d = mp.findroot(lambda th: th / mp.sqrt(aq) - mp.atan(2 * mp.tan(th) / mp.sqrt(aq)),
                               (mp.mpf("1e-12"), th_cut - mp.mpf("1e-12")), solver="bisect")
            g_split = mp.sqrt(4 + 2 / qt - (3 + 2 / qt) * mp.cos(th_d) ** 2) - 1
            g_crit = (1 + mp.sqrt((9 - 7 * q) / (1 + q))) / 2
            eval_R = eval_R_ncvx

        assert 1 < g_split < g_crit < 2 - q, f"Ordering failed {cls} q={q}"

        # 1. Verify left-hand derivative formula with h = L_max * 1e-18 (since error is O(sqrt(h)))
        h = L_max * mp.mpf("1e-18")
        errs = {}
        for tag, g_val in [("B", (1 + g_split) / 2), ("S", g_split), ("A", (g_split + g_crit) / 2)]:
            R0, reg0, a0, b0, c0, d0 = eval_R(g_val, q, L_max)
            Rh, reg_h, *_ = eval_R(g_val, q, L_max - h)
            fd = (R0 - Rh) / h
            if tag == "B":
                assert reg0 == "B"
                exact_d = 2 * q**3 * d0 * (c0 - b0)
                errs["B"] = abs(fd - exact_d) / abs(exact_d)
                assert errs["B"] < mp.mpf("1e-5"), f"B deriv mismatch {cls} q={q}: fd={fd}, ex={exact_d}"
            elif tag == "A":
                assert reg0 == "A"
                exact_d = -2 * q * b0 * (qt / c0 + q * b0)
                errs["A"] = abs(fd - exact_d) / abs(exact_d)
                assert errs["A"] < mp.mpf("1e-5"), f"A deriv mismatch {cls} q={q}: fd={fd}, ex={exact_d}"
            else:
                errs["S_fd"] = fd
                errs["S_reg_h"] = reg_h

        # 2. CRITICAL GLOBAL DETACHMENT ATTACK AT g = g_split!
        R_end, *_ = eval_R(g_split, q, L_max)
        R_n1, reg_n1, *_ = eval_R(g_split, q, L_max * (1 - mp.mpf("1e-4")))
        R_n2, reg_n2, *_ = eval_R(g_split, q, L_max * (1 - mp.mpf("1e-8")))
        max_int_exc = mp.mpf("-inf")
        best_lam = mp.mpf(0)
        best_reg = ""
        for lam_f in [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 0.99, 0.999, 0.9999]:
            R_l, reg_l, *_ = eval_R(g_split, q, mp.mpf(str(lam_f)) * L_max)
            exc = R_l - R_end
            if exc > max_int_exc:
                max_int_exc = exc
                best_lam = mp.mpf(str(lam_f))
                best_reg = reg_l

        # Also check at g_below = g_split - 0.005*(g_split - 1) and g_below2 = g_split - 0.05*(g_split - 1)
        g_b = g_split - mp.mpf("0.005") * (g_split - 1)
        R_end_b, *_ = eval_R(g_b, q, L_max)
        max_exc_b = mp.mpf("-inf")
        best_lam_b = mp.mpf(0)
        for lam_f in [0.1, 0.3, 0.5, 0.7, 0.85, 0.9, 0.95, 0.98, 0.99, 0.999]:
            R_l, *_ = eval_R(g_b, q, mp.mpf(str(lam_f)) * L_max)
            if R_l - R_end_b > max_exc_b:
                max_exc_b = R_l - R_end_b
                best_lam_b = mp.mpf(str(lam_f))

        print(f"q={mp.nstr(q,4):>5}: g_split={mp.nstr(g_split,7)} | errB={mp.nstr(errs['B'],3)} errA={mp.nstr(errs['A'],3)} "
              f"S_fd={mp.nstr(errs['S_fd'],3)}({errs['S_reg_h']}) | "
              f"@g_split: n1({reg_n1})={mp.nstr(R_n1-R_end,4)}, n2({reg_n2})={mp.nstr(R_n2-R_end,4)}, "
              f"max_exc={mp.nstr(max_int_exc,4)}@{mp.nstr(best_lam,4)}({best_reg}) | "
              f"@g_b: max_exc={mp.nstr(max_exc_b,4)}@{mp.nstr(best_lam_b,4)}")

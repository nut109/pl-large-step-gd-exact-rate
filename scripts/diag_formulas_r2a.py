import mpmath as mp

mp.mp.dps = 50


def parse_mp(s):
    if "/" in s:
        a, b = s.split("/")
        return mp.mpf(a) / mp.mpf(b)
    return mp.mpf(s)


def eval_ncvx(q_str, gamma_str, L_str):
    q = parse_mp(q_str)
    gamma = parse_mp(gamma_str)
    L = parse_mp(L_str)
    qt = q / (1 - q)
    A = 1 + (qt / 2) * L * L
    alpha_q = 2 * q / (1 + q)
    c = mp.sqrt(qt * (qt + mp.mpf("0.5")) / A)

    def F(tau):
        u = c * tau
        return mp.asin(u) / mp.sqrt(alpha_q) - mp.atan(
            mp.sqrt(alpha_q) * u / mp.sqrt(1 - u * u)
        )

    FL = F(L)

    def geom(s):
        tau = L - s
        R = 2 * mp.sqrt(A - (qt / 2) * tau * tau)
        th = FL - F(tau)
        zx = 2 - R * mp.cos(th)
        zy = R * mp.sin(th)
        dR = 2 * qt * tau / R
        sq = mp.sqrt(max(mp.mpf(0), 1 - dR * dR))
        tx = -dR * mp.cos(th) + sq * mp.sin(th)
        ty = dR * mp.sin(th) + sq * mp.cos(th)
        return zx, zy, tx, ty, th, R

    # Test x1 = (1 - gamma, 0) vs x1 = (2*(1-gamma), 0) etc.
    for name, x1 in [
        ("x1=1-gamma, f0=(1+qt*L^2)/2, E=qt/2*tau^2+1/2*d^2", 1 - gamma),
        ("x1=-gamma, f0=(1+qt*L^2)/2", -gamma),
        ("x1=2-2*gamma, f0=1+qt*L^2", 2 - 2 * gamma),
    ]:
        # find s_cut where ty = 0 or s = L
        # Check gN(s) = (zx - x1)*ty - zy*tx
        def gN(s):
            zx, zy, tx, ty, th, R = geom(s)
            return (zx - x1) * ty - zy * tx

        def E_curve(s):
            zx, zy, tx, ty, th, R = geom(s)
            tau = L - s
            return (qt / 2) * tau * tau + mp.mpf("0.5") * (
                (zx - x1) ** 2 + zy ** 2
            )

        def E_curve_p(s):
            zx, zy, tx, ty, th, R = geom(s)
            tau = L - s
            return -qt * tau + (zx - x1) * tx + zy * ty

        f0 = mp.mpf("0.5") * (1 + qt * L * L)
        # Find min of E_curve on [0, L]
        best_s = mp.mpf(0)
        best_val = E_curve(mp.mpf(0))
        N = 400
        for i in range(N + 1):
            s = L * i / N
            v = E_curve(s)
            if v < best_val:
                best_val = v
                best_s = s
        # refine minimum
        lo = max(mp.mpf(0), best_s - L / N)
        hi = min(L, best_s + L / N)
        if E_curve_p(lo) < 0 and E_curve_p(hi) > 0:
            for _ in range(120):
                mid = (lo + hi) / 2
                if E_curve_p(mid) < 0:
                    lo = mid
                else:
                    hi = mid
            best_s = (lo + hi) / 2
            best_val = E_curve(best_s)
        # check gN sign
        g0 = gN(mp.mpf(0))
        gL = gN(L)
        zxL, zyL, txL, tyL, thL, RL = geom(L)
        print(
            f"[{name}] q={q_str}, g={gamma_str}, L={L_str}: "
            f"min_E/f0={mp.nstr(best_val/f0, 15)} at s*={mp.nstr(best_s, 10)}, "
            f"gN(0)={mp.nstr(g0, 6)}, gN(L)={mp.nstr(gL, 6)}, ty(L)={mp.nstr(tyL, 6)}, th(L)={mp.nstr(thL, 6)}"
        )


def eval_ncvx_v2(q_str, gamma_str, L_str):
    # Wait: check if x_0 = 0, z_0 = -1 vs x_0 = 1, z_0 = 0, OR scaled by 2!
    # Wait: in Moreau equivalence with f(x) = inf_z (psi(z) + 1/2 ||x-z||^2):
    # Check if x_1 = (1-gamma, 0) OR (2 - 2*gamma, 0) OR if z_bar is in y-space (2x)!
    # Wait: if w(s) = 2*z(s)? No, R_bar(0) = 2 = ||0 - 2*e1||!
    # Wait: check what happens if x1 = (1 - 2*gamma, 0) or (2 - gamma, 0) or (-gamma, 0) or (2*(1-gamma), 0)!
    q = parse_mp(q_str)
    gamma = parse_mp(gamma_str)
    L = parse_mp(L_str)
    qt = q / (1 - q)
    A = 1 + (qt / 2) * L * L
    alpha_q = 2 * q / (1 + q)
    c = mp.sqrt(qt * (qt + mp.mpf("0.5")) / A)

    def F(tau):
        u = c * tau
        return mp.asin(u) / mp.sqrt(alpha_q) - mp.atan(
            mp.sqrt(alpha_q) * u / mp.sqrt(1 - u * u)
        )

    FL = F(L)

    def geom(s):
        tau = L - s
        R = 2 * mp.sqrt(A - (qt / 2) * tau * tau)
        th = FL - F(tau)
        zx = 2 - R * mp.cos(th)
        zy = R * mp.sin(th)
        dR = 2 * qt * tau / R
        sq = mp.sqrt(max(mp.mpf(0), 1 - dR * dR))
        tx = -dR * mp.cos(th) + sq * mp.sin(th)
        ty = dR * mp.sin(th) + sq * mp.cos(th)
        return zx, zy, tx, ty, th, R

    # Wait: what if w(s) is z_bar(s) with f0 = 1/2 + qt/2*L^2, and x1 = (1 - gamma, 0) AND we compute u0 and E_ray(u0) too?
    x1 = 1 - gamma
    f0 = mp.mpf("0.5") * (1 + qt * L * L)

    def gN(s):
        zx, zy, tx, ty, th, R = geom(s)
        return (zx - x1) * ty - zy * tx

    def E_curve(s):
        zx, zy, tx, ty, th, R = geom(s)
        tau = L - s
        return (qt / 2) * tau * tau + mp.mpf("0.5") * ((zx - x1) ** 2 + zy ** 2)

    def E_curve_p(s):
        zx, zy, tx, ty, th, R = geom(s)
        tau = L - s
        return -qt * tau + (zx - x1) * tx + zy * ty

    # Wait: check if s can exceed L or if u0 in (0, L)!
    # Scan gN on [0, L]
    for i in range(11):
        s = L * i / 10
        zx, zy, tx, ty, th, R = geom(s)
        print(
            f"  s={mp.nstr(s,6)}: z=({mp.nstr(zx,6)},{mp.nstr(zy,6)}), "
            f"T=({mp.nstr(tx,6)},{mp.nstr(ty,6)}), gN={mp.nstr(gN(s),6)}, "
            f"E/f0={mp.nstr(E_curve(s)/f0, 12)}, Ep={mp.nstr(E_curve_p(s),6)}"
        )


print("=== Test 1: (q=1/2, gamma=4/3, L=0.9775) ===")
eval_ncvx("0.5", "4/3", "0.9775")
print("--- Detail ---")
eval_ncvx_v2("0.5", "4/3", "0.9775")
print("=== Test 2: (q=1/2, gamma=71/50, L=0.7990055788774998) ===")
eval_ncvx("0.5", "71/50", "0.7990055788774998")
print("=== Test 3: (q=1/2, gamma=71/50, L=0.8) ===")
eval_ncvx("0.5", "71/50", "0.8")

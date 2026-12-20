import mpmath as mp

mp.mp.dps = 50


def parse_mp(s):
    if "/" in s:
        a, b = s.split("/")
        return mp.mpf(a) / mp.mpf(b)
    return mp.mpf(s)


def ncvx_R(q, gamma, L):
    qt = q / (1 - q)
    A = 1 + (qt / 2) * L * L
    alpha_q = 2 * q / (1 + q)
    c = mp.sqrt(qt * (qt + mp.mpf("0.5")) / A)

    def F(tau):
        u = c * tau
        w = mp.sqrt(max(mp.mpf(0), 1 - u * u))
        if u <= mp.mpf("0.7"):
            return mp.asin(u) / mp.sqrt(alpha_q) - mp.atan(mp.sqrt(alpha_q) * u / w)
        else:
            return (mp.pi / 2 - mp.atan(w / u)) / mp.sqrt(alpha_q) - (
                mp.pi / 2 - mp.atan(w / (mp.sqrt(alpha_q) * u))
            )

    FL = F(L)
    x1 = 1 - gamma
    f0 = mp.mpf("0.5") * (1 + qt * L * L)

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

    # Find s_cut: first s in (0, L] where ty(s) = 0, or L if ty > 0 on [0, L]
    # Check ty(L)
    zxL, zyL, txL, tyL, thL, RL = geom(L)
    s_cut = L
    if tyL <= 0:
        lo, hi = mp.mpf(0), L
        for _ in range(100):
            mid = (lo + hi) / 2
            if geom(mid)[3] > 0:
                lo = mid
            else:
                hi = mid
        s_cut = lo

    g_end = gN(s_cut)
    if g_end < 0:
        # Find u0 in (0, s_cut) where gN(u0) = 0
        # Note gN(0) >= 0, gN increases then decreases
        # Scan to find bracket
        lo, hi = mp.mpf(0), s_cut
        # find max of gN or first negative
        N = 40
        for i in range(1, N + 1):
            si = s_cut * i / N
            if gN(si) < 0:
                lo = s_cut * (i - 1) / N
                hi = si
                break
        for _ in range(120):
            mid = (lo + hi) / 2
            if gN(mid) > 0:
                lo = mid
            else:
                hi = mid
        u0 = (lo + hi) / 2
        Ep_u0 = E_curve_p(u0)
        zx0, zy0, tx0, ty0, th0, R0 = geom(u0)
        d0 = (zx0 - x1) * tx0 + zy0 * ty0
        if Ep_u0 <= 0:
            # Subcase 1: ray
            E_val = (q / 2) * (d0 + L - u0) ** 2
            s_star = u0 + (qt * (L - u0) - d0) / (1 + qt)
            return E_val / f0, "ray", u0, s_star, Ep_u0
        else:
            # Subcase 2: arc on [0, u0]
            lo2, hi2 = mp.mpf(0), u0
            for _ in range(120):
                mid = (lo2 + hi2) / 2
                if E_curve_p(mid) < 0:
                    lo2 = mid
                else:
                    hi2 = mid
            s_star = (lo2 + hi2) / 2
            return E_curve(s_star) / f0, "arc", u0, s_star, Ep_u0
    else:
        # No u0 in (0, s_cut]: E_curve on [0, L]
        if E_curve_p(L) <= 0:
            return E_curve(L) / f0, "end_L", None, L, E_curve_p(L)
        lo2, hi2 = mp.mpf(0), L
        for _ in range(120):
            mid = (lo2 + hi2) / 2
            if E_curve_p(mid) < 0:
                lo2 = mid
            else:
                hi2 = mid
        s_star = (lo2 + hi2) / 2
        return E_curve(s_star) / f0, "arc_no_u0", None, s_star, E_curve_p(L)


def cvx_R(q, gamma, L):
    qt = q / (1 - q)
    x1 = 1 - gamma
    f0 = mp.mpf("0.5") * (1 + qt * L * L)

    def y_int(u):
        # integral_0^u sqrt(1 - t^2) dt = 0.5*(asin(u) + u*sqrt(1-u^2))
        return mp.mpf("0.5") * (mp.asin(u) + u * mp.sqrt(max(mp.mpf(0), 1 - u * u)))

    yL = y_int(qt * L)

    def geom(s):
        tau = L - s
        zx = -(qt / 2) * (L * L - tau * tau)
        zy = (yL - y_int(qt * tau)) / qt
        tx = -qt * tau
        ty = mp.sqrt(max(mp.mpf(0), 1 - tx * tx))
        return zx, zy, tx, ty

    def gN(s):
        zx, zy, tx, ty = geom(s)
        return (zx - x1) * ty - zy * tx

    def E_curve(s):
        zx, zy, tx, ty = geom(s)
        tau = L - s
        return (qt / 2) * tau * tau + mp.mpf("0.5") * ((zx - x1) ** 2 + zy ** 2)

    def E_curve_p(s):
        zx, zy, tx, ty = geom(s)
        tau = L - s
        return -qt * tau + (zx - x1) * tx + zy * ty

    # Note ty >= 0 always, tx <= 0 always, curve bends clockwise from T(0)=(-qt*L, sqrt) to T(L)=(0, 1)
    if gN(L) < 0:
        lo, hi = mp.mpf(0), L
        N = 40
        for i in range(1, N + 1):
            si = L * i / N
            if gN(si) < 0:
                lo = L * (i - 1) / N
                hi = si
                break
        for _ in range(120):
            mid = (lo + hi) / 2
            if gN(mid) > 0:
                lo = mid
            else:
                hi = mid
        u0 = (lo + hi) / 2
        Ep_u0 = E_curve_p(u0)
        zx0, zy0, tx0, ty0 = geom(u0)
        d0 = (zx0 - x1) * tx0 + zy0 * ty0
        if Ep_u0 <= 0:
            E_val = (q / 2) * (d0 + L - u0) ** 2
            s_star = u0 + (qt * (L - u0) - d0) / (1 + qt)
            return E_val / f0, "ray", u0, s_star
        else:
            lo2, hi2 = mp.mpf(0), u0
            for _ in range(120):
                mid = (lo2 + hi2) / 2
                if E_curve_p(mid) < 0:
                    lo2 = mid
                else:
                    hi2 = mid
            s_star = (lo2 + hi2) / 2
            return E_curve(s_star) / f0, "arc", u0, s_star
    else:
        lo2, hi2 = mp.mpf(0), L
        for _ in range(120):
            mid = (lo2 + hi2) / 2
            if E_curve_p(mid) < 0:
                lo2 = mid
            else:
                hi2 = mid
        s_star = (lo2 + hi2) / 2
        return E_curve(s_star) / f0, "arc_no_u0", None, s_star


def sweep_max(fn, q_s, g_s, label):
    q = parse_mp(q_s)
    g = parse_mp(g_s)
    qt = q / (1 - q)
    Lmax = 1 / qt
    best_R = mp.mpf(-1)
    best_L = None
    best_info = None
    M = 200
    modes = {}
    for i in range(1, M + 1):
        L = Lmax * i / M
        res = fn(q, g, L)
        R = res[0]
        m = res[1]
        modes[m] = modes.get(m, 0) + 1
        if R > best_R:
            best_R = R
            best_L = L
            best_info = res
    # Golden section refine around best_L
    a = max(mp.mpf("1e-9"), best_L - Lmax / M)
    b = min(Lmax, best_L + Lmax / M)
    phi = (mp.sqrt(5) - 1) / 2
    for _ in range(80):
        c1 = b - phi * (b - a)
        c2 = a + phi * (b - a)
        if fn(q, g, c1)[0] < fn(q, g, c2)[0]:
            a = c1
        else:
            b = c2
    Lstar = (a + b) / 2
    res_star = fn(q, g, Lstar)
    # Also check L = Lmax
    res_end = fn(q, g, Lmax)
    if res_end[0] > res_star[0]:
        Lstar = Lmax
        res_star = res_end
    quad = max(1 - g * q, g - 1) ** 2
    print(
        f"{label:22s} q={q_s:4s} g={g_s:5s}: sup={mp.nstr(res_star[0], 14)} at L*={mp.nstr(Lstar, 12)} "
        f"mode={res_star[1]:9s} (1D={mp.nstr(quad, 10)}, modes={modes})"
    )


print("=== NONCONVEX ===")
for q_s, g_s in [
    ("1/2", "11/10"),
    ("1/2", "6/5"),
    ("1/2", "4/3"),
    ("1/4", "8/5"),
    ("1/2", "7/5"),
    ("1/2", "71/50"),
    ("1/2", "3/2"),
    ("1/4", "17/10"),
]:
    sweep_max(ncvx_R, q_s, g_s, "NCVX")

print("\n=== CONVEX ===")
for q_s, g_s in [
    ("1/2", "11/10"),
    ("1/2", "6/5"),
    ("1/2", "4/3"),
    ("1/4", "8/5"),
    ("1/2", "7/5"),
    ("1/2", "71/50"),
]:
    sweep_max(cvx_R, q_s, g_s, "CVX")

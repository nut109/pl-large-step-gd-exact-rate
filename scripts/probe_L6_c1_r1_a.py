import mpmath as mp

mp.mp.dps = 40

def eval_ncvx_exact(gamma, q, L):
    gamma = mp.mpf(gamma)
    q = mp.mpf(q)
    L = mp.mpf(L)
    qt = q / (1 - q)
    A = 1 + (qt / 2) * L**2
    alpha_q = 2 * q / (1 + q)
    sa = mp.sqrt(alpha_q)
    c = mp.sqrt(qt * (qt + mp.mpf('0.5')) / A)

    def F(tau):
        ct = c * tau
        if ct >= 1:
            return mp.pi / (2 * sa) - mp.pi / 2
        return mp.asin(ct) / sa - mp.atan2(sa * ct, mp.sqrt(1 - ct**2))

    FL = F(L)
    def state(s):
        tau = L - s
        R = 2 * mp.sqrt(A - (qt / 2) * tau**2)
        th = FL - F(tau)
        cth, sth = mp.cos(th), mp.sin(th)
        zx, zy = 2 - R * cth, R * sth
        Rp = 2 * qt * tau / R
        Rthp = mp.sqrt(max(mp.mpf(0), 1 - Rp**2))
        tx = -Rp * cth + Rthp * sth
        ty = Rp * sth + Rthp * cth
        nx, ny = ty, -tx
        return zx, zy, tx, ty, nx, ny

    x1 = 1 - gamma
    # 1. Check E_curve'(s) = -qt*(L-s) + <z_bar(s) - x1, T(s)>
    # 2. Check g_N(u) = <z_bar(u) - x1, N(u)>
    # Notice at s=0: zx=0, zy=0, tx=-qt*L, ty=sqrt(1-qt^2 L^2), nx=ty>0, ny=-tx>0
    # So g_N(0) = (gamma-1)*ty > 0, and E_curve'(0) = -gamma*qt*L < 0.
    def Eprime(s):
        zx, zy, tx, ty, nx, ny = state(s)
        return -qt * (L - s) + (zx - x1) * tx + zy * ty

    def gN(u):
        zx, zy, tx, ty, nx, ny = state(u)
        return (zx - x1) * nx + zy * ny

    # Find root of gN in [0, L] (if any) and root of Eprime in [0, L] (if any)
    def find_first_root(fn, a, b, nscan=40):
        prev_x, prev_v = a, fn(a)
        for i in range(1, nscan + 1):
            x = a + (b - a) * i / nscan
            v = fn(x)
            if prev_v * v <= 0:
                lo, hi, flo = prev_x, x, prev_v
                for _ in range(130):
                    mid = (lo + hi) / 2
                    fm = fn(mid)
                    if flo * fm <= 0:
                        hi = mid
                    else:
                        lo, flo = mid, fm
                return (lo + hi) / 2
            prev_x, prev_v = x, v
        return None

    u_tan = find_first_root(gN, mp.mpf(0), L)
    s_stat = find_first_root(Eprime, mp.mpf(0), L)

    f0 = mp.mpf('0.5') * (1 + qt * L**2)

    if u_tan is not None and (s_stat is None or u_tan < s_stat):
        # Subcase 1: detach at u0 = u_tan, s* > u0
        zx, zy, tx, ty, nx, ny = state(u_tan)
        d0 = (zx - x1) * tx + zy * ty
        s_star = u_tan + (qt * (L - u_tan) - d0) / (1 + qt)
        E = (q / 2) * (d0 + L - u_tan)**2
        return E / f0, u_tan, s_star, 'subcase1_detach'
    elif s_stat is not None:
        # Subcase 2: stationary on curve, u0 = s* = s_stat
        zx, zy, tx, ty, nx, ny = state(s_stat)
        E = (qt / 2) * (L - s_stat)**2 + mp.mpf('0.5') * ((zx - x1)**2 + zy**2)
        return E / f0, s_stat, s_stat, 'subcase2_curve'
    else:
        # Neither root on [0, L]: min at s = L
        zx, zy, tx, ty, nx, ny = state(L)
        E = mp.mpf('0.5') * ((zx - x1)**2 + zy**2)
        return E / f0, L, L, 'endpoint_L'

def eval_cvx_exact(gamma, q, L):
    gamma = mp.mpf(gamma)
    q = mp.mpf(q)
    L = mp.mpf(L)
    qt = q / (1 - q)
    def G(tau):
        t = qt * tau
        if t >= 1:
            return mp.pi / (4 * qt)
        return (tau / 2) * mp.sqrt(1 - t**2) + mp.asin(t) / (2 * qt)
    GL = G(L)
    def state(s):
        tau = L - s
        zx = -(qt / 2) * L**2 + (qt / 2) * tau**2
        zy = GL - G(tau)
        tx = -qt * tau
        ty = mp.sqrt(max(mp.mpf(0), 1 - tx**2))
        nx, ny = ty, -tx
        return zx, zy, tx, ty, nx, ny
    x1 = 1 - gamma
    def Eprime(s):
        zx, zy, tx, ty, nx, ny = state(s)
        return -qt * (L - s) + (zx - x1) * tx + zy * ty
    def gN(u):
        zx, zy, tx, ty, nx, ny = state(u)
        return (zx - x1) * nx + zy * ny
    def find_first_root(fn, a, b, nscan=40):
        prev_x, prev_v = a, fn(a)
        for i in range(1, nscan + 1):
            x = a + (b - a) * i / nscan
            v = fn(x)
            if prev_v * v <= 0:
                lo, hi, flo = prev_x, x, prev_v
                for _ in range(130):
                    mid = (lo + hi) / 2
                    fm = fn(mid)
                    if flo * fm <= 0:
                        hi = mid
                    else:
                        lo, flo = mid, fm
                return (lo + hi) / 2
            prev_x, prev_v = x, v
        return None
    u_tan = find_first_root(gN, mp.mpf(0), L)
    s_stat = find_first_root(Eprime, mp.mpf(0), L)
    f0 = mp.mpf('0.5') * (1 + qt * L**2)
    if u_tan is not None and (s_stat is None or u_tan < s_stat):
        zx, zy, tx, ty, nx, ny = state(u_tan)
        d0 = (zx - x1) * tx + zy * ty
        s_star = u_tan + (qt * (L - u_tan) - d0) / (1 + qt)
        E = (q / 2) * (d0 + L - u_tan)**2
        return E / f0, u_tan, s_star, 'subcase1_detach'
    elif s_stat is not None:
        zx, zy, tx, ty, nx, ny = state(s_stat)
        E = (qt / 2) * (L - s_stat)**2 + mp.mpf('0.5') * ((zx - x1)**2 + zy**2)
        return E / f0, s_stat, s_stat, 'subcase2_curve'
    else:
        zx, zy, tx, ty, nx, ny = state(L)
        E = mp.mpf('0.5') * ((zx - x1)**2 + zy**2)
        return E / f0, L, L, 'endpoint_L'

def opt_L_mp(fn, gamma, q):
    qt = mp.mpf(q) / (1 - mp.mpf(q))
    Lmax = 1 / qt
    # Coarse scan
    best = (mp.mpf(-1), mp.mpf(0), None)
    for k in range(1, 51):
        L = Lmax * k / 50
        r = fn(gamma, q, L)
        if r[0] > best[0]:
            best = (r[0], L, r)
    L0 = best[1]
    a = max(Lmax * mp.mpf('1e-6'), L0 - Lmax / 25)
    b = min(Lmax, L0 + Lmax / 25)
    gr = (mp.sqrt(5) - 1) / 2
    for _ in range(90):
        c1 = b - gr * (b - a)
        c2 = a + gr * (b - a)
        if fn(gamma, q, c1)[0] < fn(gamma, q, c2)[0]:
            a = c1
        else:
            b = c2
    Lopt = (a + b) / 2
    ropt = fn(gamma, q, Lopt)
    if ropt[0] > best[0]:
        best = (ropt[0], Lopt, ropt)
    rmax = fn(gamma, q, Lmax)
    if rmax[0] > best[0]:
        best = (rmax[0], Lmax, rmax)
    return best

cases = [
    (mp.mpf(4)/3, mp.mpf(1)/2, "cusp (1/2, 4/3)"),
    (mp.mpf(8)/5, mp.mpf(1)/4, "cusp (1/4, 8/5)"),
    (mp.mpf(71)/50, mp.mpf(1)/2, "above cvx crit (1/2, 71/50)"),
    (mp.mpf(11)/10, mp.mpf(1)/2, "below cusp (1/2, 11/10)"),
    (mp.mpf(6)/5, mp.mpf(1)/2, "below cusp (1/2, 6/5)"),
    (mp.mpf(7)/5, mp.mpf(1)/2, "above cusp (1/2, 7/5)"),
]

for gamma, q, label in cases:
    nc = opt_L_mp(eval_ncvx_exact, gamma, q)
    cv = opt_L_mp(eval_cvx_exact, gamma, q)
    print(f"=== {label} ===")
    print(f"  NCVX: Phi = {mp.nstr(nc[0], 18)}, L = {mp.nstr(nc[1], 14)}, u0 = {mp.nstr(nc[2][1], 12)}, s* = {mp.nstr(nc[2][2], 12)}, reg = {nc[2][3]}")
    print(f"  CVX : Phi = {mp.nstr(cv[0], 18)}, L = {mp.nstr(cv[1], 14)}, u0 = {mp.nstr(cv[2][1], 12)}, s* = {mp.nstr(cv[2][2], 12)}, reg = {cv[2][3]}")

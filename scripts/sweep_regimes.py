import mpmath as mp
mp.mp.dps = 30

def check_gamma_sweep(q_val):
    q = mp.mpf(q_val)
    qt = q / (1 - q)
    Lmax = 1 / qt
    alpha_q = 2 * q / (1 + q)
    sa = mp.sqrt(alpha_q)
    g_crit_ncvx = (1 + mp.sqrt((9 - 7*q)/(1 + q))) / 2
    g_crit_cvx = (2*q - 1 + mp.sqrt(1 + 4*q - 4*q**2)) / (2*q)
    print(f"q={mp.nstr(q,5)}, g_cusp={mp.nstr(2/(1+q),8)}, g_crit_cvx={mp.nstr(g_crit_cvx,10)}, g_crit_ncvx={mp.nstr(g_crit_ncvx,10)}")

    def eval_ncvx(gamma, L):
        A = 1 + (qt / 2) * L**2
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
        def Eprime(s):
            zx, zy, tx, ty, nx, ny = state(s)
            return -qt * (L - s) + (zx - x1) * tx + zy * ty
        def gN(u):
            zx, zy, tx, ty, nx, ny = state(u)
            return (zx - x1) * nx + zy * ny
        def find_root(fn, a, b, nscan=30):
            px, pv = a, fn(a)
            for i in range(1, nscan + 1):
                x = a + (b - a) * i / nscan
                v = fn(x)
                if pv * v <= 0:
                    lo, hi, flo = px, x, pv
                    for _ in range(80):
                        mid = (lo + hi) / 2
                        fm = fn(mid)
                        if flo * fm <= 0:
                            hi = mid
                        else:
                            lo, flo = mid, fm
                    return (lo + hi) / 2
                px, pv = x, v
            return None
        u_tan = find_root(gN, mp.mpf(0), L)
        s_stat = find_root(Eprime, mp.mpf(0), L)
        f0 = mp.mpf('0.5') * (1 + qt * L**2)
        if u_tan is not None and (s_stat is None or u_tan < s_stat):
            zx, zy, tx, ty, nx, ny = state(u_tan)
            d0 = (zx - x1) * tx + zy * ty
            E = (q / 2) * (d0 + L - u_tan)**2
            return E / f0, u_tan, 'detach'
        elif s_stat is not None:
            zx, zy, tx, ty, nx, ny = state(s_stat)
            E = (qt / 2) * (L - s_stat)**2 + mp.mpf('0.5') * ((zx - x1)**2 + zy**2)
            return E / f0, s_stat, 'curve'
        else:
            zx, zy, tx, ty, nx, ny = state(L)
            E = mp.mpf('0.5') * ((zx - x1)**2 + zy**2)
            return E / f0, L, 'end'

    for g_str in ['1.01', '1.05', '1.10', '1.20', '1.25', '1.30', '1.3333333333333333', '1.40', '1.42', '1.45', '1.457', '1.46', '1.48']:
        g = mp.mpf(g_str)
        # Check Lmax and scan L
        best = (-1, 0, '')
        for k in range(1, 21):
            L = Lmax * k / 20
            r = eval_ncvx(g, L)
            if r[0] > best[0]:
                best = (r[0], L, r[2])
        quad = max(1 - g*q, g - 1)**2
        print(f"  g={g_str:>7s}: Phi~{mp.nstr(best[0],10)} (quad={mp.nstr(quad,10)}, diff={mp.nstr(best[0]-quad,5)}) L~{mp.nstr(best[1],6)} mode={best[2]}")

check_gamma_sweep('0.5')

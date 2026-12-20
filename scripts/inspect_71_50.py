import mpmath as mp
mp.mp.dps = 40

def inspect_point(gamma, q):
    gamma = mp.mpf(gamma)
    q = mp.mpf(q)
    qt = q / (1 - q)
    Lmax = 1 / qt
    alpha_q = 2 * q / (1 + q)
    sa = mp.sqrt(alpha_q)
    x1 = 1 - gamma

    def eval_L(L):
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
            return zx, zy, tx, ty, nx, ny, th

        def Eprime(s):
            zx, zy, tx, ty, nx, ny, th = state(s)
            return -qt * (L - s) + (zx - x1) * tx + zy * ty
        def gN(u):
            zx, zy, tx, ty, nx, ny, th = state(u)
            return (zx - x1) * nx + zy * ny
        def gN_psi1(u):
            zx, zy, tx, ty, nx, ny, th = state(u)
            return (zx + 2 * gamma) * nx + zy * ny

        def find_root(fn, a, b, nscan=50):
            px, pv = a, fn(a)
            for i in range(1, nscan + 1):
                x = a + (b - a) * i / nscan
                v = fn(x)
                if pv * v <= 0:
                    lo, hi, flo = px, x, pv
                    for _ in range(120):
                        mid = (lo + hi) / 2
                        fm = fn(mid)
                        if flo * fm <= 0:
                            hi = mid
                        else:
                            lo, flo = mid, fm
                    return (lo + hi) / 2
                px, pv = x, v
            return None

        s_stat = find_root(Eprime, mp.mpf(0), L)
        u_tan = find_root(gN, mp.mpf(0), L)
        f0 = mp.mpf('0.5') * (1 + qt * L**2)
        if s_stat is not None:
            zx, zy, tx, ty, nx, ny, th = state(s_stat)
            E = (qt / 2) * (L - s_stat)**2 + mp.mpf('0.5') * ((zx - x1)**2 + zy**2)
            val_curve = E / f0
            inward_psi1 = gN_psi1(s_stat)
            inward_dist = gN(s_stat)
            # Check distance from (-2*gamma, 0) to chord [0, z_bar(s_stat)] or [z_bar(0), z_bar(L)]
            # Wait: check psi1 + 0.5*||x1 - y||^2 = 0.25*||y + 2*gamma*e1||^2 + const
            # What is const?
            # psi1(y) + 0.5*||x1-y||^2 = (qt/2)L^2 + y_x - 0.25||y||^2 + 0.5(x1^2 - 2*x1*y_x + ||y||^2)
            # = 0.25*||y||^2 + (1 - x1)*y_x + (qt/2)L^2 + 0.5*x1^2
            # = 0.25*||y + 2*gamma*e1||^2 - gamma^2 + (qt/2)L^2 + 0.5*(gamma-1)^2
            # WAIT: CHECK!
            E_check = mp.mpf('0.25') * ((zx + 2*gamma)**2 + zy**2) - gamma**2 + (qt/2)*L**2 + mp.mpf('0.5')*(gamma-1)**2
            return val_curve, s_stat, u_tan, inward_psi1, inward_dist, th, E - E_check
        return None

    print(f"=== Inspect (q={mp.nstr(q,5)}, gamma={mp.nstr(gamma,6)}) ===")
    for L_str in ['0.70', '0.75', '0.78', '0.79', '0.795', '0.7990055788775', '0.80', '0.81', '0.85', '0.90', '0.97750769826885', '1.0']:
        L = mp.mpf(L_str)
        if L > Lmax:
            continue
        r = eval_L(L)
        if r:
            print(f"  L={L_str:>16s}: ratio={mp.nstr(r[0], 14)} s*={mp.nstr(r[1],8)} u_tan={mp.nstr(r[2],8) if r[2] else 'None':>10s} gN_psi1={mp.nstr(r[3],8)} gN_x1={mp.nstr(r[4],8)} th={mp.nstr(r[5],7)} err={mp.nstr(r[6],3)}")

inspect_point(mp.mpf(71)/50, mp.mpf(1)/2)
inspect_point(mp.mpf(4)/3, mp.mpf(1)/2)

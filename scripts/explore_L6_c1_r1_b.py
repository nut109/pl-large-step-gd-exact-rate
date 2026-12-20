import mpmath as mp

mp.mp.dps = 50

def eval_ncvx_L(gamma, q, L):
    gamma = mp.mpf(gamma)
    q = mp.mpf(q)
    L = mp.mpf(L)
    qt = q / (1 - q)
    A = 1 + (qt / 2) * L**2
    alpha_q = 2 * q / (1 + q)
    c = mp.sqrt(qt * (qt + mp.mpf('0.5')) / A)
    
    def R_bar(s):
        tau = L - s
        return 2 * mp.sqrt(A - (qt / 2) * tau**2)
    
    def F(tau):
        ct = c * tau
        rad = mp.sqrt(max(mp.mpf(0), 1 - ct**2))
        return mp.asin(min(mp.mpf(1), ct)) / mp.sqrt(alpha_q) - mp.atan2(mp.sqrt(alpha_q) * ct, rad)
    
    FL = F(L)
    def theta(s):
        return FL - F(L - s)
    
    def z_bar(s):
        r = R_bar(s)
        th = theta(s)
        return (2 - r * mp.cos(th), r * mp.sin(th))
    
    def T_vec(s):
        tau = L - s
        r = R_bar(s)
        dr = 2 * qt * tau / r
        dth = mp.sqrt(max(mp.mpf(0), 1 - dr**2)) / r
        th = theta(s)
        # z = (2 - r cos th, r sin th)
        # z' = (-dr cos th + r sin th * dth, dr sin th + r cos th * dth)
        tx = -dr * mp.cos(th) + r * dth * mp.sin(th)
        ty = dr * mp.sin(th) + r * dth * mp.cos(th)
        return (tx, ty)
    
    def N_vec(s):
        # inward normal pointing toward (2,0)
        tx, ty = T_vec(s)
        return (ty, -tx)
    
    x1 = (1 - gamma, mp.mpf(0))
    
    def g_tan(u):
        zx, zy = z_bar(u)
        nx, ny = N_vec(u)
        return (zx - x1[0]) * nx + (zy - x1[1]) * ny
    
    def E_bar(s):
        zx, zy = z_bar(s)
        return qt * (L - s)**2 + (zx - x1[0])**2 + (zy - x1[1])**2
    
    # Find bracket for u0 where g_tan crosses from + to - (using bisection safely)
    def bisect_root(fn, a, b):
        fa = fn(a)
        fb = fn(b)
        for _ in range(160):
            m = (a + b) / 2
            fm = fn(m)
            if (fa >= 0 and fm >= 0) or (fa <= 0 and fm <= 0):
                a, fa = m, fm
            else:
                b, fb = m, fm
        return (a + b) / 2
    
    gL = g_tan(L)
    eps = L * mp.mpf('1e-10')
    if gL <= 0 and g_tan(eps) > 0:
        u0 = bisect_root(g_tan, eps, L)
        zx, zy = z_bar(u0)
        tx, ty = T_vec(u0)
        D0 = (zx - x1[0]) * tx + (zy - x1[1]) * ty
        s_star = (qt * L + u0 - D0) / (1 + qt)
        if s_star >= u0:
            E_min = q * (D0 + L - u0)**2
            regime = "ray_interior"
        else:
            def dE_bar(s):
                zx, zy = z_bar(s)
                tx, ty = T_vec(s)
                return -2 * qt * (L - s) + 2 * ((zx - x1[0]) * tx + (zy - x1[1]) * ty)
            if dE_bar(mp.mpf(0)) >= 0:
                E_min = E_bar(mp.mpf(0))
                s_star = mp.mpf(0)
                regime = "s0"
            else:
                s_star = bisect_root(dE_bar, mp.mpf(0), u0)
                E_min = E_bar(s_star)
                regime = "arc_interior"
    else:
        def dE_bar(s):
            zx, zy = z_bar(s)
            tx, ty = T_vec(s)
            return -2 * qt * (L - s) + 2 * ((zx - x1[0]) * tx + (zy - x1[1]) * ty)
        if dE_bar(mp.mpf(0)) >= 0:
            E_min = E_bar(mp.mpf(0))
            s_star = mp.mpf(0)
            regime = "no_u0_s0"
        elif dE_bar(L) <= 0:
            E_min = E_bar(L)
            s_star = L
            regime = "no_u0_sL"
        else:
            s_star = bisect_root(dE_bar, mp.mpf(0), L)
            E_min = E_bar(s_star)
            regime = "no_u0_arc"
        u0 = None
    
    ratio = E_min / (1 + qt * L**2)
    return ratio, regime, u0, s_star

def max_ncvx(gamma, q):
    qt = mp.mpf(q) / (1 - mp.mpf(q))
    Lmax = 1 / qt
    # First check L = Lmax and grid search over L in (0, Lmax]
    best_r = mp.mpf(0)
    best_L = None
    best_info = None
    for i in range(1, 201):
        L = Lmax * i / 200
        r, reg, u0, s_star = eval_ncvx_L(gamma, q, L)
        if r > best_r:
            best_r = r
            best_L = L
            best_info = (reg, u0, s_star)
    # Refine around best_L using golden section if interior
    if best_L < Lmax:
        a = max(mp.mpf('1e-12'), best_L - Lmax / 100)
        b = min(Lmax, best_L + Lmax / 100)
        gr = (mp.sqrt(5) - 1) / 2
        for _ in range(100):
            c1 = b - gr * (b - a)
            c2 = a + gr * (b - a)
            r1 = eval_ncvx_L(gamma, q, c1)[0]
            r2 = eval_ncvx_L(gamma, q, c2)[0]
            if r1 < r2:
                a = c1
            else:
                b = c2
        best_L = (a + b) / 2
        best_r, reg, u0, s_star = eval_ncvx_L(gamma, q, best_L)
        best_info = (reg, u0, s_star)
    return best_r, best_L, best_info

def eval_cvx_L(gamma, q, L):
    gamma = mp.mpf(gamma)
    q = mp.mpf(q)
    L = mp.mpf(L)
    qt = q / (1 - q)
    # Convex boundary: wx(s) = -qt/2 * s * (2L - s) = -qt/2 * (L^2 - tau^2)
    # wx'(s) = -qt * tau, wy'(s) = sqrt(1 - qt^2 * tau^2)
    # wy(s) = G(L) - G(L - s) where G(tau) = (asin(qt*tau) + qt*tau*sqrt(1 - qt^2*tau^2)) / (2*qt)
    def G(tau):
        u = min(mp.mpf(1), qt * tau)
        return (mp.asin(u) + u * mp.sqrt(max(mp.mpf(0), 1 - u**2))) / (2 * qt)
    GL = G(L)
    def z_bar(s):
        tau = L - s
        return (-qt/2 * (L**2 - tau**2), GL - G(tau))
    def T_vec(s):
        tau = L - s
        u = min(mp.mpf(1), qt * tau)
        return (-u, mp.sqrt(max(mp.mpf(0), 1 - u**2)))
    def N_vec(s):
        tx, ty = T_vec(s)
        return (ty, -tx)
    x1 = (1 - gamma, mp.mpf(0))
    def g_tan(u):
        zx, zy = z_bar(u)
        nx, ny = N_vec(u)
        return (zx - x1[0]) * nx + (zy - x1[1]) * ny
    def E_bar(s):
        zx, zy = z_bar(s)
        return qt * (L - s)**2 + (zx - x1[0])**2 + (zy - x1[1])**2
    def bisect_root(fn, a, b):
        fa = fn(a)
        fb = fn(b)
        for _ in range(160):
            m = (a + b) / 2
            fm = fn(m)
            if (fa >= 0 and fm >= 0) or (fa <= 0 and fm <= 0):
                a, fa = m, fm
            else:
                b, fb = m, fm
        return (a + b) / 2
    eps = L * mp.mpf('1e-10')
    if g_tan(L) <= 0 and g_tan(eps) > 0:
        u0 = bisect_root(g_tan, eps, L)
        zx, zy = z_bar(u0)
        tx, ty = T_vec(u0)
        D0 = (zx - x1[0]) * tx + (zy - x1[1]) * ty
        s_star = (qt * L + u0 - D0) / (1 + qt)
        if s_star >= u0:
            E_min = q * (D0 + L - u0)**2
            regime = "ray_interior"
        else:
            def dE_bar(s):
                zx, zy = z_bar(s)
                tx, ty = T_vec(s)
                return -2 * qt * (L - s) + 2 * ((zx - x1[0]) * tx + (zy - x1[1]) * ty)
            if dE_bar(mp.mpf(0)) >= 0:
                E_min = E_bar(mp.mpf(0))
                s_star = mp.mpf(0)
                regime = "s0"
            else:
                s_star = bisect_root(dE_bar, mp.mpf(0), u0)
                E_min = E_bar(s_star)
                regime = "arc_interior"
    else:
        def dE_bar(s):
            zx, zy = z_bar(s)
            tx, ty = T_vec(s)
            return -2 * qt * (L - s) + 2 * ((zx - x1[0]) * tx + (zy - x1[1]) * ty)
        if dE_bar(mp.mpf(0)) >= 0:
            E_min = E_bar(mp.mpf(0))
            s_star = mp.mpf(0)
            regime = "no_u0_s0"
        elif dE_bar(L) <= 0:
            E_min = E_bar(L)
            s_star = L
            regime = "no_u0_sL"
        else:
            s_star = bisect_root(dE_bar, mp.mpf(0), L)
            E_min = E_bar(s_star)
            regime = "no_u0_arc"
        u0 = None
    return E_min / (1 + qt * L**2), regime, u0, s_star

def max_cvx(gamma, q):
    qt = mp.mpf(q) / (1 - mp.mpf(q))
    Lmax = 1 / qt
    best_r = mp.mpf(0)
    best_L = None
    best_info = None
    for i in range(1, 201):
        L = Lmax * i / 200
        r, reg, u0, s_star = eval_cvx_L(gamma, q, L)
        if r > best_r:
            best_r = r
            best_L = L
            best_info = (reg, u0, s_star)
    if best_L < Lmax:
        a = max(mp.mpf('1e-12'), best_L - Lmax / 100)
        b = min(Lmax, best_L + Lmax / 100)
        gr = (mp.sqrt(5) - 1) / 2
        for _ in range(100):
            c1 = b - gr * (b - a)
            c2 = a + gr * (b - a)
            r1 = eval_cvx_L(gamma, q, c1)[0]
            r2 = eval_cvx_L(gamma, q, c2)[0]
            if r1 < r2:
                a = c1
            else:
                b = c2
        best_L = (a + b) / 2
        best_r, reg, u0, s_star = eval_cvx_L(gamma, q, best_L)
        best_info = (reg, u0, s_star)
    return best_r, best_L, best_info

tests = [
    ("4/3", "1/2", mp.mpf(4)/3, mp.mpf(1)/2),
    ("8/5", "1/4", mp.mpf(8)/5, mp.mpf(1)/4),
    ("71/50", "1/2", mp.mpf(71)/50, mp.mpf(1)/2),
    ("11/10", "1/2", mp.mpf(11)/10, mp.mpf(1)/2),
    ("6/5", "1/2", mp.mpf(6)/5, mp.mpf(1)/2),
    ("7/5", "1/2", mp.mpf(7)/5, mp.mpf(1)/2),
]

for gs, qs, g, q in tests:
    r_nc, L_nc, info_nc = max_ncvx(g, q)
    r_nc_max, info_nc_max = eval_ncvx_L(g, q, (1-q)/q)[0], eval_ncvx_L(g, q, (1-q)/q)[1:]
    r_cv, L_cv, info_cv = max_cvx(g, q)
    print(f"=== (gamma={gs}, q={qs}) ===")
    print(f"  NCVX max:   {mp.nstr(r_nc, 15)} at L={mp.nstr(L_nc, 12)} (Lmax={mp.nstr((1-q)/q, 6)}) info={info_nc[0]} u0={info_nc[1] and mp.nstr(info_nc[1], 8)} s*={mp.nstr(info_nc[2], 8)}")
    print(f"  NCVX Lmax:  {mp.nstr(r_nc_max, 15)} info={info_nc_max[0]} u0={info_nc_max[1] and mp.nstr(info_nc_max[1], 8)} s*={mp.nstr(info_nc_max[2], 8)}")
    print(f"  CVX  max:   {mp.nstr(r_cv, 15)} at L={mp.nstr(L_cv, 12)} info={info_cv[0]} u0={info_cv[1] and mp.nstr(info_cv[1], 8)} s*={mp.nstr(info_cv[2], 8)}")

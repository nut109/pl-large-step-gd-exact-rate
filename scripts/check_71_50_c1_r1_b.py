import mpmath as mp
mp.mp.dps = 50

def inspect_point(gamma, q, L):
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
        return (-dr * mp.cos(th) + r * dth * mp.sin(th), dr * mp.sin(th) + r * dth * mp.cos(th))
    def N_vec(s):
        tx, ty = T_vec(s)
        return (ty, -tx)
    
    # For a given u0 in [0, L], define the tangent-leave curve w(s):
    # s <= u0: z_bar(s)
    # s >= u0: z_bar(u0) + (s - u0)*T(u0)
    # Compute BOTH:
    # (A) min_{s in [0, L]} [qt*(L-s)^2 + ||w(s) - x1||^2] / (1 + qt*L^2)
    # (B) min_{s in [0, L]} [max(0, 2*A - 0.5*||w(s) - 2*e1||^2) + ||w(s) - x1||^2] / (1 + qt*L^2)
    x1 = (1 - gamma, mp.mpf(0))
    
    def eval_u0(u0):
        z0 = z_bar(u0)
        T0 = T_vec(u0)
        # On [0, u0]: min of qt*(L-s)^2 + ||z_bar(s) - x1||^2
        # Check dE_bar(s) = <z_bar(s) + 2*gamma*e1, T(s)>
        def dE(s):
            zx, zy = z_bar(s)
            tx, ty = T_vec(s)
            return (zx + 2*gamma)*tx + zy*ty
        # On [u0, L]:
        # E_A(s) = qt*(L-s)^2 + ||z0 - x1 + (s-u0)*T0||^2
        #        = (1+qt)*s^2 + ...
        dx = z0[0] - x1[0]
        dy = z0[1] - x1[1]
        dot_T = dx * T0[0] + dy * T0[1]
        s_star_A = (qt * L + u0 - dot_T) / (1 + qt)
        s_star_A_clamped = min(L, max(u0, s_star_A))
        wsx = z0[0] + (s_star_A_clamped - u0) * T0[0]
        wsy = z0[1] + (s_star_A_clamped - u0) * T0[1]
        EA_ray = qt * (L - s_star_A_clamped)**2 + (wsx - x1[0])**2 + (wsy - x1[1])**2
        
        # Also evaluate E_B(s) = max(0, 2*A - 0.5*||w(s)-2e1||^2) + ||w(s)-x1||^2 on [u0, L]
        # Where does 2*A - 0.5*||w(s) - 2e1||^2 = 0?
        # ||w(s) - 2e1||^2 = ||z0 - 2e1||^2 + 2*(s-u0)*<z0-2e1, T0> + (s-u0)^2
        # = R_bar(u0)^2 + 4*qt*(L-u0)*(s-u0) + (s-u0)^2 = 4*A - 2*qt*(L-u0)^2 + 4*qt*(L-u0)*t + t^2
        # Set = 4*A: t^2 + 4*qt*(L-u0)*t - 2*qt*(L-u0)^2 = 0
        # t_zero = (L - u0) * (-2*qt + sqrt(4*qt^2 + 2*qt))
        t_zero = (L - u0) * (-2*qt + mp.sqrt(4*qt**2 + 2*qt))
        s_zero = u0 + t_zero
        # On [u0, s_zero]: E_B(s) = 0.5*||w(s) + 2*gamma*e1||^2 + qt*L^2 - gamma^2 - 2*gamma + 1
        # Minimizer on [u0, s_zero]:
        dot_c = (z0[0] + 2*gamma)*T0[0] + z0[1]*T0[1]
        t_B1 = min(t_zero, max(mp.mpf(0), -dot_c))
        w1x = z0[0] + t_B1 * T0[0]
        w1y = z0[1] + t_B1 * T0[1]
        EB1 = mp.mpf('0.5')*((w1x + 2*gamma)**2 + w1y**2) + qt*L**2 - gamma**2 - 2*gamma + 1
        # On [s_zero, L]: E_B(s) = ||w(s) - x1||^2
        t_B2 = min(L - u0, max(t_zero, -dot_T))
        w2x = z0[0] + t_B2 * T0[0]
        w2y = z0[1] + t_B2 * T0[1]
        EB2 = (w2x - x1[0])**2 + (w2y - x1[1])**2
        EB_ray = min(EB1, EB2)
        
        # Minimum on arc [0, u0]:
        # find min of E_bar(s) on [0, u0]
        E_arc_0 = qt*L**2 + (gamma-1)**2
        E_arc_u = qt*(L-u0)**2 + dx**2 + dy**2
        E_arc = min(E_arc_0, E_arc_u)
        if dE(mp.mpf(0)) < 0 and dE(u0) > 0:
            a, b = mp.mpf(0), u0
            for _ in range(100):
                m = (a+b)/2
                if dE(m) < 0: a = m
                else: b = m
            sm = (a+b)/2
            zmx, zmy = z_bar(sm)
            E_arc = min(E_arc, qt*(L-sm)**2 + (zmx - x1[0])**2 + zmy**2)
        
        denom = 1 + qt * L**2
        return min(E_arc, EA_ray)/denom, min(E_arc, EB_ray)/denom, s_star_A, s_zero

    print(f"Inspecting (gamma={mp.nstr(gamma,6)}, q={mp.nstr(q,6)}, L={mp.nstr(L,10)}):")
    # Check dE(s) = <z_bar(s) + 2*gamma*e1, T(s)> along [0, L]
    for frac in [0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        u = L * mp.mpf(frac)
        rA, rB, sA, sz = eval_u0(u)
        print(f"  u0/L={frac:.1f} (u0={mp.nstr(u,6)}): rA={mp.nstr(rA,12)}, rB={mp.nstr(rB,12)}, sA={mp.nstr(sA,6)}, sz={mp.nstr(sz,6)}")

inspect_point(mp.mpf(71)/50, mp.mpf(1)/2, mp.mpf('0.799005578877'))
inspect_point(mp.mpf(4)/3, mp.mpf(1)/2, mp.mpf('0.977507698269'))
inspect_point(mp.mpf(11)/10, mp.mpf(1)/2, mp.mpf('1.0'))

# Also scan L around 0.799 for (71/50, 1/2) with maximizing over u0 for BOTH rA and rB!
print("\nScanning L for (71/50, 1/2) on E_bar(s*) directly:")
gamma = mp.mpf(71)/50
q = mp.mpf(1)/2
qt = q / (1 - q)
for i in range(70, 91):
    L = mp.mpf(i) / 100
    A = 1 + (qt / 2) * L**2
    alpha_q = 2 * q / (1 + q)
    c = mp.sqrt(qt * (qt + mp.mpf('0.5')) / A)
    def F(tau):
        ct = c * tau
        rad = mp.sqrt(max(mp.mpf(0), 1 - ct**2))
        return mp.asin(min(mp.mpf(1), ct)) / mp.sqrt(alpha_q) - mp.atan2(mp.sqrt(alpha_q) * ct, rad)
    FL = F(L)
    def z_bar(s):
        tau = L - s
        r = 2 * mp.sqrt(A - (qt / 2) * tau**2)
        th = FL - F(tau)
        return (2 - r * mp.cos(th), r * mp.sin(th))
    def T_vec(s):
        tau = L - s
        r = 2 * mp.sqrt(A - (qt / 2) * tau**2)
        dr = 2 * qt * tau / r
        dth = mp.sqrt(max(mp.mpf(0), 1 - dr**2)) / r
        th = FL - F(tau)
        return (-dr * mp.cos(th) + r * dth * mp.sin(th), dr * mp.sin(th) + r * dth * mp.cos(th))
    def dE(s):
        zx, zy = z_bar(s)
        tx, ty = T_vec(s)
        return (zx + 2*gamma)*tx + zy*ty
    a, b = mp.mpf(0), L
    if dE(a) < 0 and dE(b) > 0:
        for _ in range(80):
            m = (a+b)/2
            if dE(m) < 0: a = m
            else: b = m
        sm = (a+b)/2
        zx, zy = z_bar(sm)
        val = (qt*(L-sm)**2 + (zx - (1-gamma))**2 + zy**2) / (1 + qt*L**2)
        # Also check tangency condition at sm: is <z_bar(sm) - x1, N(sm)> > 0?
        tx, ty = T_vec(sm)
        g_tan_sm = (zx - (1-gamma))*ty - zy*tx
        print(f"  L={mp.nstr(L,4)}: s*={mp.nstr(sm,8)}, val={mp.nstr(val,12)}, g_tan(s*)={mp.nstr(g_tan_sm,6)}")
    else:
        print(f"  L={mp.nstr(L,4)}: dE(0)={mp.nstr(dE(a),6)}, dE(L)={mp.nstr(dE(b),6)}")

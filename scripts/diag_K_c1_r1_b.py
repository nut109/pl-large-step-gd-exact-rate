import mpmath as mp
mp.mp.dps = 50

def full_diag(gamma, q, L):
    gamma, q, L = mp.mpf(gamma), mp.mpf(q), mp.mpf(L)
    qt = q / (1 - q)
    A = 1 + (qt / 2) * L**2
    alpha_q = 2 * q / (1 + q)
    c = mp.sqrt(qt * (qt + mp.mpf('0.5')) / A)
    def R_bar(s):
        return 2 * mp.sqrt(A - (qt / 2) * (L - s)**2)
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
    
    # Curvature kappa(s) = <T'(s), N(s)> (clockwise turning rate)
    # Using finite difference with h = 1e-12
    def kappa(s):
        h = mp.mpf('1e-12')
        t1 = T_vec(s - h)
        t2 = T_vec(s + h)
        nx, ny = N_vec(s)
        return ((t2[0] - t1[0])*nx + (t2[1] - t1[1])*ny) / (2 * h)

    # Check E_bar(s) and its minimizer s*
    def dE(s):
        zx, zy = z_bar(s)
        tx, ty = T_vec(s)
        return (zx + 2*gamma)*tx + zy*ty
    a, b = mp.mpf(0), L
    for _ in range(120):
        m = (a+b)/2
        if dE(m) < 0: a = m
        else: b = m
    s_star = (a+b)/2
    
    print(f"=== (gamma={mp.nstr(gamma,6)}, q={mp.nstr(q,6)}, L={mp.nstr(L,10)}) ===")
    for s in [mp.mpf(0), s_star/2, s_star, (s_star+L)/2, L]:
        z = z_bar(s)
        T = T_vec(s)
        N = N_vec(s)
        k = kappa(max(mp.mpf('1e-9'), min(L - mp.mpf('1e-9'), s)))
        R = R_bar(s)
        # Check psi_min along chord [0, z] and tangent [z, z + (L-s)*T]
        print(f"  s={mp.nstr(s,6)}: z=({mp.nstr(z[0],6)},{mp.nstr(z[1],6)}), T=({mp.nstr(T[0],6)},{mp.nstr(T[1],6)}), kappa={mp.nstr(k,6)}, th={mp.nstr(theta(s),6)}, R={mp.nstr(R,6)}")
    
    # Check psi(y) = A - 0.25*||y-2e1||^2 + (2qt+1)/4 * t_+^2 on K_{u0} with u0 = s_star!
    u0 = s_star
    z0 = z_bar(u0)
    T0 = T_vec(u0)
    N0 = N_vec(u0)
    pend = (z0[0] + (L - u0)*T0[0], z0[1] + (L - u0)*T0[1])
    print(f"  u0=s*={mp.nstr(u0,10)}, pend=({mp.nstr(pend[0],8)}, {mp.nstr(pend[1],8)})")
    # Check chord [0, pend]: does 0.25*||y - 2e1||^2 >= 1 everywhere on [0, pend]?
    # For y = lam * pend, ||lam*pend - 2e1||^2 = 4 - 4*lam*pend[0] + lam^2*||pend||^2
    # Wait: if pend[0] > 0, then for small lam > 0, ||lam*pend - 2e1||^2 < 4!!
    print(f"  pend_x = {mp.nstr(pend[0],10)} (if > 0, chord [0, pend] enters disk ||y-2e1|| < 2!!)")
    
    # Check psi + 0.5*||y - x1||^2 along [0, pend] and [z0, pend] and interior!
    x1 = (1 - gamma, mp.mpf(0))
    def psi_K(y):
        t = (y[0] - z0[0])*T0[0] + (y[1] - z0[1])*T0[1]
        tp = max(mp.mpf(0), t)
        return A - mp.mpf('0.25')*((y[0]-2)**2 + y[1]**2) + (2*qt + 1)/4 * tp**2
    def g_K(y):
        return psi_K(y) + mp.mpf('0.5')*((y[0] - x1[0])**2 + (y[1] - x1[1])**2)
    
    f0 = (1 + qt*L**2)/2
    min_chord = mp.mpf('inf')
    min_lam = None
    min_psi_chord = mp.mpf('inf')
    for i in range(101):
        lam = mp.mpf(i)/100
        y = (lam*pend[0], lam*pend[1])
        val = g_K(y) / f0
        p = psi_K(y)
        if val < min_chord:
            min_chord = val
            min_lam = lam
        if p < min_psi_chord:
            min_psi_chord = p
    print(f"  g(z0)/f0 = {mp.nstr(g_K(z0)/f0, 14)}")
    print(f"  min on chord [0, pend]: {mp.nstr(min_chord, 14)} at lam={mp.nstr(min_lam,4)}, min psi on chord={mp.nstr(min_psi_chord, 6)}")
    # Check PL inequality on chord [0, pend] and interior!
    # Interior: ||grad psi||^2 / (2*qt*psi)
    # Wait: grad psi(y) = -0.5*(y - 2e1) + (2qt+1)/2 * tp * T0
    # Check at y = lam * z0 (interior of K_{u0} for lam in (0,1))
    min_pl_ratio = mp.mpf('inf')
    for i in range(1, 100):
        lam = mp.mpf(i)/100
        for j in range(0, 101):
            mu = mp.mpf(j)/100
            y = (lam*(mu*z0[0] + (1-mu)*pend[0]), lam*(mu*z0[1] + (1-mu)*pend[1]))
            t = (y[0] - z0[0])*T0[0] + (y[1] - z0[1])*T0[1]
            tp = max(mp.mpf(0), t)
            p = psi_K(y)
            if p > mp.mpf('1e-12'):
                gx = -mp.mpf('0.5')*(y[0]-2) + (2*qt+1)/2 * tp * T0[0]
                gy = -mp.mpf('0.5')*y[1] + (2*qt+1)/2 * tp * T0[1]
                r = (gx**2 + gy**2) / (2*qt*p)
                if r < min_pl_ratio:
                    min_pl_ratio = r
    print(f"  min interior PL ratio ||grad psi||^2/(2*qt*psi) on triangle (0,z0,pend): {mp.nstr(min_pl_ratio, 8)}")

full_diag(mp.mpf(71)/50, mp.mpf(1)/2, mp.mpf('0.799005578877'))
full_diag(mp.mpf(4)/3, mp.mpf(1)/2, mp.mpf('0.977507698269'))
full_diag(mp.mpf(8)/5, mp.mpf(1)/4, mp.mpf('2.77551131261'))

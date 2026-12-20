import mpmath as mp
mp.mp.dps = 50

def verify_extremizer(gamma, q, L):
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
    def dE(s):
        zx, zy = z_bar(s)
        tx, ty = T_vec(s)
        return (zx + 2*gamma)*tx + zy*ty
    a, b = mp.mpf(0), L
    for _ in range(120):
        m = (a+b)/2
        if dE(m) < 0: a = m
        else: b = m
    u0 = (a+b)/2
    z0 = z_bar(u0)
    T0 = T_vec(u0)
    N0 = N_vec(u0)
    pend = (z0[0] + (L - u0)*T0[0], z0[1] + (L - u0)*T0[1])

    def psi(y):
        t = (y[0] - z0[0])*T0[0] + (y[1] - z0[1])*T0[1]
        tp = max(mp.mpf(0), t)
        return A - mp.mpf('0.25')*((y[0]-2)**2 + y[1]**2) + (2*qt + 1)/4 * tp**2
    def grad_psi(y):
        t = (y[0] - z0[0])*T0[0] + (y[1] - z0[1])*T0[1]
        tp = max(mp.mpf(0), t)
        return (-mp.mpf('0.5')*(y[0]-2) + (2*qt+1)/2 * tp * T0[0],
                -mp.mpf('0.5')*y[1] + (2*qt+1)/2 * tp * T0[1])

    # Check ALL 3 boundary pieces + 3 vertices for:
    # min_{v in grad_psi(y) + N_K(y)} ||v||^2 - 2*qt*psi(y) >= 0
    # 1) Curved boundary z_bar(s), s in (0, u0): outward normal is -N(s).
    #    N_K(y) = {lam * (-N(s)) : lam >= 0}.
    #    grad_psi(y) = -0.5*(y - 2e1) (since t <= 0 on z_bar([0, u0])).
    #    Check t(z_bar(s)) <= 0 for all s in [0, u0]!
    max_t_arc = max((z_bar(u0*i/50)[0]-z0[0])*T0[0] + (z_bar(u0*i/50)[1]-z0[1])*T0[1] for i in range(51))
    min_pl_arc = mp.mpf('inf')
    for i in range(1, 50):
        s = u0 * i / 50
        y = z_bar(s)
        g = grad_psi(y)
        Ns = N_vec(s)
        # outward normal n_out = -Ns
        # min_{lam >= 0} ||g + lam*n_out||^2:
        dot_out = g[0]*(-Ns[0]) + g[1]*(-Ns[1])
        if dot_out < 0:
            # projection removes normal component, leaving tangential component!
            Ts = T_vec(s)
            v2 = (g[0]*Ts[0] + g[1]*Ts[1])**2
        else:
            v2 = g[0]**2 + g[1]**2
        margin = v2 - 2*qt*psi(y)
        if margin < min_pl_arc:
            min_pl_arc = margin

    # 2) Tangent segment [z0, pend]: outward normal is -N0.
    min_pl_tan = mp.mpf('inf')
    for i in range(1, 50):
        t = (L - u0) * i / 50
        y = (z0[0] + t*T0[0], z0[1] + t*T0[1])
        g = grad_psi(y)
        dot_out = g[0]*(-N0[0]) + g[1]*(-N0[1])
        if dot_out < 0:
            v2 = (g[0]*T0[0] + g[1]*T0[1])**2
        else:
            v2 = g[0]**2 + g[1]**2
        margin = v2 - 2*qt*psi(y)
        if margin < min_pl_tan:
            min_pl_tan = margin

    # 3) Chord [0, pend]: direction d = pend / ||pend||, inward normal points toward z0.
    #    Check orientation of chord: pend x z0
    plen = mp.sqrt(pend[0]**2 + pend[1]**2)
    dx, dy = pend[0]/plen, pend[1]/plen
    # Rotate d by -pi/2: (dy, -dx) points RIGHT (outward if pend x z0 > 0)
    cross = pend[0]*z0[1] - pend[1]*z0[0]
    n_out_chord = (dy, -dx) if cross > 0 else (-dy, dx)
    min_pl_chord = mp.mpf('inf')
    min_dot_chord = mp.mpf('inf')
    for i in range(1, 50):
        lam = mp.mpf(i)/50
        y = (lam*pend[0], lam*pend[1])
        g = grad_psi(y)
        dot_out = g[0]*n_out_chord[0] + g[1]*n_out_chord[1]
        if dot_out < min_dot_chord:
            min_dot_chord = dot_out
        if dot_out < 0:
            v2 = (g[0]*dx + g[1]*dy)**2
        else:
            v2 = g[0]**2 + g[1]**2
        margin = v2 - 2*qt*psi(y)
        if margin < min_pl_chord:
            min_pl_chord = margin

    # 4) Vertex y = 0: N_K(0) is cone spanned by -N(0) and n_out_chord!
    #    Check min_{a,b >= 0} ||g(0) + a*(-N(0)) + b*n_out_chord||^2 vs 2*qt*psi(0) = qt^2*L^2!
    g0 = grad_psi((mp.mpf(0), mp.mpf(0))) # = (1, 0)
    N00 = N_vec(mp.mpf(0))
    n1 = (-N00[0], -N00[1])
    n2 = n_out_chord
    # Check dots with g0=(1,0):
    print(f"Check at (gamma={mp.nstr(gamma,6)}, q={mp.nstr(q,6)}, L={mp.nstr(L,10)}):")
    print(f"  max t on arc [0,u0]: {mp.nstr(max_t_arc, 6)}")
    print(f"  min PL margin on arc:   {mp.nstr(min_pl_arc, 6)}")
    print(f"  min PL margin on tan:   {mp.nstr(min_pl_tan, 6)}")
    print(f"  min PL margin on chord: {mp.nstr(min_pl_chord, 6)} (min <g, n_out_chord> = {mp.nstr(min_dot_chord, 6)})")
    print(f"  At vertex 0: g0={g0}, n1=(-N(0))=({mp.nstr(n1[0],6)},{mp.nstr(n1[1],6)}), n2=n_out_chord=({mp.nstr(n2[0],6)},{mp.nstr(n2[1],6)})")
    print(f"  <g0, n1> = {mp.nstr(g0[0]*n1[0]+g0[1]*n1[1], 6)}, <g0, n2> = {mp.nstr(g0[0]*n2[0]+g0[1]*n2[1], 6)}")
    # Solve min_{a,b>=0} ||g0 + a*n1 + b*n2||^2:
    # Since <g0, n1> = -sqrt(1-qt^2 L^2) < 0 and <g0, n2> = dy = pend_y/plen > 0:
    # Check if projecting onto span{n1} gives b=0:
    a_opt = -(g0[0]*n1[0] + g0[1]*n1[1]) # > 0
    v_a = (g0[0] + a_opt*n1[0], g0[1] + a_opt*n1[1])
    print(f"  At vertex 0, proj onto ray n1: ||v||^2 = {mp.nstr(v_a[0]**2+v_a[1]**2, 10)}, 2*qt*psi(0) = {mp.nstr(qt**2*L**2, 10)}, <v_a, n2> = {mp.nstr(v_a[0]*n2[0]+v_a[1]*n2[1], 6)}")
    # Wait! What if <v_a, n2> < 0?! Then adding b*n2 REDUCES ||v||^2!!
    if v_a[0]*n2[0] + v_a[1]*n2[1] < 0:
        # Both a>0 and b>0 active -> v = 0 is in g0 + cone(n1, n2)!! WAIT A SECOND!!
        # Check if -g0 is in cone(n1, n2)!
        # Solve a*n1 + b*n2 = -g0:
        det = n1[0]*n2[1] - n1[1]*n2[0]
        a_z = (-g0[0]*n2[1] + g0[1]*n2[0]) / det
        b_z = (n1[0]*(-g0[1]) - n1[1]*(-g0[0])) / det
        print(f"  WARNING!! <v_a, n2> < 0! Solving a*n1 + b*n2 = -g0 gives a={mp.nstr(a_z,6)}, b={mp.nstr(b_z,6)}")
    
    # Also check f(x1)/f(x0) exact value:
    x1 = (1 - gamma, mp.mpf(0))
    val = (psi(z0) + mp.mpf('0.5')*((z0[0]-x1[0])**2 + z0[1]**2)) / ((1 + qt*L**2)/2)
    print(f"  f(x1)/f(x0) = {mp.nstr(val, 18)}")

verify_extremizer(mp.mpf(71)/50, mp.mpf(1)/2, mp.mpf('0.799005578877'))
verify_extremizer(mp.mpf(71)/50, mp.mpf(1)/2, mp.mpf('0.8'))
verify_extremizer(mp.mpf(4)/3, mp.mpf(1)/2, mp.mpf('0.977507698269'))
verify_extremizer(mp.mpf(8)/5, mp.mpf(1)/4, mp.mpf('2.77551131261'))

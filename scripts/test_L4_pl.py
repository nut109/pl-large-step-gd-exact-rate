import mpmath as mp
import numpy as np

mp.mp.dps = 40

def verify_L4_construction(gamma, q, L_val):
    gamma_m = mp.mpf(gamma)
    q_m = mp.mpf(q)
    L_m = mp.mpf(L_val)
    qt_m = q_m / (1 - q_m)
    A = 1 + (qt_m / 2) * L_m**2
    alpha_q = 2 * q_m / (1 + q_m)
    sa = mp.sqrt(alpha_q)
    c = mp.sqrt(qt_m * (qt_m + mp.mpf('0.5')) / A)
    def F(tau):
        ct = c * tau
        if ct >= 1:
            return mp.pi / (2 * sa) - mp.pi / 2
        return mp.asin(ct) / sa - mp.atan2(sa * ct, mp.sqrt(1 - ct**2))
    FL = F(L_m)
    def state(s):
        tau = L_m - s
        R = 2 * mp.sqrt(A - (qt_m / 2) * tau**2)
        th = FL - F(tau)
        cth, sth = mp.cos(th), mp.sin(th)
        zx, zy = 2 - R * cth, R * sth
        Rp = 2 * qt_m * tau / R
        Rthp = mp.sqrt(max(mp.mpf(0), 1 - Rp**2))
        tx = -Rp * cth + Rthp * sth
        ty = Rp * sth + Rthp * cth
        nx, ny = ty, -tx
        return zx, zy, tx, ty, nx, ny
    x1 = 1 - gamma_m
    def Eprime(s):
        zx, zy, tx, ty, nx, ny = state(s)
        return -qt_m * (L_m - s) + (zx - x1) * tx + zy * ty
    # Bisection for s*
    lo, hi = mp.mpf(0), L_m
    flo = Eprime(lo)
    for _ in range(130):
        mid = (lo + hi) / 2
        if flo * Eprime(mid) <= 0:
            hi = mid
        else:
            lo = mid
            flo = Eprime(lo)
    s_star = (lo + hi) / 2
    u0 = s_star
    z0x, z0y, T0x, T0y, N0x, N0y = state(u0)
    pend_x = z0x + (L_m - u0) * T0x
    pend_y = z0y + (L_m - u0) * T0y

    # Test phi(y) = (qt/2)*L^2 + y_x + (qt/2 + 1/4)*max(0, <y - z0, T0>)^2 on K_{u0}
    # Sample boundary and interior points of K_{u0} in float64 to check psi >= 0 and ||grad psi||^2 >= 2*qt*psi
    qt = float(qt_m)
    L = float(L_m)
    u0f = float(u0)
    z0 = np.array([float(z0x), float(z0y)])
    T0 = np.array([float(T0x), float(T0y)])
    pend = np.array([float(pend_x), float(pend_y)])
    x1v = np.array([float(x1), 0.0])

    # Boundary points of K_{u0}
    s_grid = np.linspace(0.0, u0f, 300)
    arc = np.array([[float(state(mp.mpf(s))[0]), float(state(mp.mpf(s))[1])] for s in s_grid])
    t_grid = np.linspace(0.0, L - u0f, 200)
    seg = z0[None, :] + t_grid[:, None] * T0[None, :]
    bdy = np.vstack([arc, seg])

    # Sample interior points by convex combinations of arc/seg points
    pts = [bdy]
    for lam in np.linspace(0.05, 0.95, 19):
        # chords from (0,0) to seg
        pts.append(lam * seg)
        # chords from pend to arc
        pts.append(lam * arc + (1 - lam) * pend[None, :])
    pts = np.vstack(pts)

    a = np.dot(pts - z0[None, :], T0)
    ap = np.maximum(0.0, a)
    psi = 0.5 * qt * L * L + pts[:, 0] + (0.5 * qt + 0.25) * ap * ap - 0.25 * (pts[:, 0]**2 + pts[:, 1]**2)
    # Gradient of psi (interior / unconstrained; normal cone can only increase min-norm? Wait: no, boundary normal cone points outward so could cancel grad psi!)
    # WAIT A SECOND! CHECK NORMAL CONE OF K_{u0} AT BOUNDARY!!
    gpsi_x = 1.0 + (qt + 0.5) * ap * T0[0] - 0.5 * pts[:, 0]
    gpsi_y = (qt + 0.5) * ap * T0[1] - 0.5 * pts[:, 1]
    gnorm2 = gpsi_x**2 + gpsi_y**2
    pl_margin = gnorm2 - 2.0 * qt * psi

    # Also check objective psi(y) + 0.5*||y - x1||^2
    obj = psi + 0.5 * ((pts[:, 0] - x1v[0])**2 + pts[:, 1]**2)
    f0 = 0.5 * (1.0 + qt * L * L)
    exact_E = float((qt_m / 2) * (L_m - s_star)**2 + mp.mpf('0.5') * ((z0x - x1)**2 + z0y**2))
    print(f"L={L_val}, s*={float(s_star):.8f}, exact_ratio={exact_E/f0:.12f}")
    print(f"  min(psi) = {psi.min():.10e}, max(psi) = {psi.max():.10f} (psi(0)={0.5*qt*L*L:.10f})")
    print(f"  min(gnorm2 - 2*qt*psi) [unconstrained grad] = {pl_margin.min():.10e}")
    print(f"  min_K(obj)/f0 = {obj.min()/f0:.12f} vs exact = {exact_E/f0:.12f}")

    # Check normal cone cancellation along boundary!
    # At chord from (0,0) to pend: outward normal points DOWN-RIGHT (away from z0)
    chord = pend - np.array([0.0, 0.0])
    # Outward normal to chord [0, pend] (assuming z0 is above chord):
    n_out = np.array([chord[1], -chord[0]])
    if np.dot(n_out, z0) > 0:
        n_out = -n_out
    n_out = n_out / np.linalg.norm(n_out)
    # Check min_{t >= 0} ||grad psi(y) + t n_out||^2 - 2*qt*psi(y) along chord [0, pend]
    ch_pts = np.linspace(0, 1, 200)[:, None] * pend[None, :]
    a_c = np.dot(ch_pts - z0[None, :], T0)
    ap_c = np.maximum(0.0, a_c)
    psi_c = 0.5 * qt * L * L + ch_pts[:, 0] + (0.5 * qt + 0.25) * ap_c**2 - 0.25 * (ch_pts[:, 0]**2 + ch_pts[:, 1]**2)
    gx_c = 1.0 + (qt + 0.5) * ap_c * T0[0] - 0.5 * ch_pts[:, 0]
    gy_c = (qt + 0.5) * ap_c * T0[1] - 0.5 * ch_pts[:, 1]
    dot_n = gx_c * n_out[0] + gy_c * n_out[1]
    # min_{t >= 0} ||g + t n_out||^2 = ||g||^2 if dot_n >= 0 else ||g||^2 - dot_n^2
    min_subg2 = (gx_c**2 + gy_c**2) - np.minimum(0.0, dot_n)**2
    print(f"  chord [0, pend]: min(psi)={psi_c.min():.6e}, min(dot_n)={dot_n.min():.6e}, min(subg^2 - 2*qt*psi)={np.min(min_subg2 - 2*qt*psi_c):.6e}")

    # Check along arc z_bar([0, u0]): outward normal is -N(s)
    arc_margins = []
    for s in np.linspace(0.0, u0f, 200):
        zx, zy, tx, ty, nx, ny = [float(v) for v in state(mp.mpf(s))]
        # inward N = (ty, -tx), outward = (-ty, tx)
        ox, oy = -nx, -ny
        gx, gy = 1.0 - 0.5 * zx, -0.5 * zy
        dn = gx * ox + gy * oy
        ps = 0.5 * qt * (L - s)**2
        ms2 = (gx*gx + gy*gy) - min(0.0, dn)**2
        arc_margins.append(ms2 - 2.0 * qt * ps)
    print(f"  arc z_bar: min(subg^2 - 2*qt*psi) = {min(arc_margins):.6e}")

    # Check along seg [z0, pend]: outward normal is -N0
    seg_margins = []
    for t in np.linspace(0.0, L - u0f, 200):
        p = z0 + t * T0
        ox, oy = -float(N0x), -float(N0y)
        gx = 1.0 + (qt + 0.5) * t * T0[0] - 0.5 * p[0]
        gy = (qt + 0.5) * t * T0[1] - 0.5 * p[1]
        dn = gx * ox + gy * oy
        ps = 0.5 * qt * (L - u0f - t)**2
        ms2 = (gx*gx + gy*gy) - min(0.0, dn)**2
        seg_margins.append(ms2 - 2.0 * qt * ps)
    print(f"  seg [z0, pend]: min(subg^2 - 2*qt*psi) = {min(seg_margins):.6e}")

verify_L4_construction(mp.mpf(71)/50, mp.mpf(1)/2, '0.7990055788775')
verify_L4_construction(mp.mpf(4)/3, mp.mpf(1)/2, '0.97750769826885')

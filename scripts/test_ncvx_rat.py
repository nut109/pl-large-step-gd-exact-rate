import math
from fractions import Fraction
import mpmath as mp

mp.mp.dps = 40

def quad_min_on_01(A, B, C):
    """Exact rational minimum of A*s^2 + B*s + C on s in [0, 1]."""
    vals = [C, A + B + C]
    if A > 0:
        # vertex at s = -B / (2*A)
        if B < 0 and -B < 2 * A:
            s = -B / (2 * A)
            vals.append(A * s * s + B * s + C)
    return min(vals)

def quad_min_on_interval(A, B, C, lo, hi):
    """Exact rational minimum of A*b^2 + B*b + C on b in [lo, hi]."""
    vals = [A * lo * lo + B * lo + C, A * hi * hi + B * hi + C]
    if A > 0:
        b = -B / (2 * A)
        if lo < b < hi:
            vals.append(A * b * b + B * b + C)
    return min(vals)

def min_norm2_in_cone(g, n1, n2):
    """
    Exact rational minimum of ||g + lam1*n1 + lam2*n2||^2 over lam1 >= 0, lam2 >= 0.
    Returns exact Fraction.
    """
    gx, gy = g
    n1x, n1y = n1
    n2x, n2y = n2
    g2 = gx * gx + gy * gy
    best = g2
    # Face lam1 > 0, lam2 = 0
    gn1 = gx * n1x + gy * n1y
    n1_2 = n1x * n1x + n1y * n1y
    if gn1 < 0:
        best = min(best, g2 - (gn1 * gn1) / n1_2)
    # Face lam1 = 0, lam2 > 0
    gn2 = gx * n2x + gy * n2y
    n2_2 = n2x * n2x + n2y * n2y
    if gn2 < 0:
        best = min(best, g2 - (gn2 * gn2) / n2_2)
    # Interior lam1 > 0, lam2 > 0: solve lam1*n1 + lam2*n2 = -g
    det = n1x * n2y - n1y * n2x
    if det != 0:
        lam1 = ((-gx) * n2y - (-gy) * n2x) / det
        lam2 = (n1x * (-gy) - n1y * (-gx)) / det
        if lam1 > 0 and lam2 > 0:
            best = Fraction(0)
    return best

def pythagorean_unit(tx_f, ty_f, max_den=100000):
    """Find exact rational unit vector (Tx, Ty) close to (tx_f, ty_f) with Tx^2 + Ty^2 = 1."""
    # Angle theta = atan2(ty, tx), half-angle tan(theta/2) = ty / (1 + tx) if tx != -1
    norm = math.hypot(tx_f, ty_f)
    tx_f /= norm
    ty_f /= norm
    if tx_f < -0.9:
        # swap to (-tx, ty)
        u = ty_f / (1.0 - tx_f)
        fr = Fraction(u).limit_denominator(int(math.sqrt(max_den)))
        p, q = fr.numerator, fr.denominator
        # cos = -(q^2-p^2)/(q^2+p^2), sin = 2pq/(q^2+p^2)
        Tx = Fraction(-(q * q - p * p), q * q + p * p)
        Ty = Fraction(2 * p * q, q * q + p * p)
    else:
        u = ty_f / (1.0 + tx_f)
        fr = Fraction(u).limit_denominator(int(math.sqrt(max_den)))
        p, q = fr.numerator, fr.denominator
        Tx = Fraction(q * q - p * p, q * q + p * p)
        Ty = Fraction(2 * p * q, q * q + p * p)
    assert Tx * Tx + Ty * Ty == 1
    return Tx, Ty

def build_and_verify_ncvx(q_frac, gamma_frac, L_frac, q_eff_frac, n_arc=40, v_den=100000, detach_u0=None):
    """
    Build a rational convex polygon K = conv{p_0, ..., p_r, p_end} from the exact obstacle curve
    for q_eff > q (slightly larger q creates positive PL margin at polygon vertices!),
    and certify ALL hypotheses of F_q^{PL}(R^2) purely in fractions.Fraction!
    """
    qt = q_frac / (1 - q_frac)
    qt_eff = q_eff_frac / (1 - q_eff_frac)
    assert qt_eff > qt

    # Compute exact smooth curve for (q_eff, L) in mpmath
    qm = mp.mpf(q_eff_frac.numerator) / q_eff_frac.denominator
    qtm = qm / (1 - qm)
    Lm = mp.mpf(L_frac.numerator) / L_frac.denominator
    gm = mp.mpf(gamma_frac.numerator) / gamma_frac.denominator
    A = 1 + (qtm / 2) * Lm**2
    alpha_q = 2 * qm / (1 + qm)
    sa = mp.sqrt(alpha_q)
    c = mp.sqrt(qtm * (qtm + mp.mpf('0.5')) / A)

    def F(tau):
        ct = c * tau
        if ct >= 1:
            return mp.pi / (2 * sa) - mp.pi / 2
        return mp.asin(ct) / sa - mp.atan2(sa * ct, mp.sqrt(1 - ct**2))
    FL = F(Lm)

    def state(s):
        tau = Lm - s
        R = 2 * mp.sqrt(A - (qtm / 2) * tau**2)
        th = FL - F(tau)
        cth, sth = mp.cos(th), mp.sin(th)
        zx, zy = 2 - R * cth, R * sth
        Rp = 2 * qtm * tau / R
        Rthp = mp.sqrt(max(mp.mpf(0), 1 - Rp**2))
        tx = -Rp * cth + Rthp * sth
        ty = Rp * sth + Rthp * cth
        return zx, zy, tx, ty

    x1m = 1 - gm
    if detach_u0 is None:
        # Find u0 = min(u_tan, s_stat)
        def Eprime(s):
            zx, zy, tx, ty = state(s)
            return -qtm * (Lm - s) + (zx - x1m) * tx + zy * ty
        def gN(s):
            zx, zy, tx, ty = state(s)
            return (zx - x1m) * ty - zy * tx
        # Scan for roots (skipping s=0)
        def find_r(fn):
            px = Lm / 1000
            pv = fn(px)
            for i in range(1, 101):
                x = Lm * i / 100
                v = fn(x)
                if pv * v <= 0:
                    lo, hi, flo = px, x, pv
                    for _ in range(90):
                        mid = (lo + hi) / 2
                        if flo * fn(mid) <= 0:
                            hi = mid
                        else:
                            lo, flo = mid, fn(mid)
                    return (lo + hi) / 2
                px, pv = x, v
            return None
        ut = find_r(gN)
        ss = find_r(Eprime)
        if ut is not None and (ss is None or ut < ss):
            u0 = ut
        elif ss is not None:
            u0 = ss
        else:
            u0 = Lm * mp.mpf('0.8')
    else:
        u0 = mp.mpf(detach_u0)

    # Sample n_arc + 1 points along z_bar([0, u0]) and rationalize them via high-precision Decimal string
    pts = [(Fraction(0), Fraction(0))]
    for i in range(1, n_arc + 1):
        s = u0 * i / n_arc
        zx, zy, _, _ = state(s)
        zx_f = Fraction(mp.nstr(zx, 25)).limit_denominator(v_den)
        zy_f = Fraction(mp.nstr(zy, 25)).limit_denominator(v_den)
        pts.append((zx_f, zy_f))

    z0 = pts[-1]
    _, _, T0xf, T0yf = state(u0)
    T0 = pythagorean_unit(float(T0xf), float(T0yf), max_den=v_den * 10)
    N0 = (T0[1], -T0[0])  # inward normal (since T0 turns clockwise)

    # Exact rational segment parameters so psi(z0 + a*T0) = (qt_eff/2)*(L_seg - a)^2!
    # gT0 = <e_1 - 0.5*z0, T0>
    gT0 = (1 - Fraction(1, 2) * z0[0]) * T0[0] + (-Fraction(1, 2) * z0[1]) * T0[1]
    assert gT0 < 0, f"gT0={float(gT0)} must be negative"
    L_seg = -gT0 / qt_eff
    p_end = (z0[0] + L_seg * T0[0], z0[1] + L_seg * T0[1])
    psi0 = (qt_eff / 2) * L_seg * L_seg + Fraction(1, 4) * (z0[0]**2 + z0[1]**2) - z0[0]
    c2 = qt_eff / 2 + Fraction(1, 4)

    verts = pts + [p_end]  # r = n_arc, total m+1 = n_arc + 2 vertices, ordered clockwise
    NV = len(verts)

    # ==========================================================
    # PURE FRACTION ZERO-FLOAT VERIFICATION
    # ==========================================================
    # 1. Verify strict convexity (all turns clockwise: cross((v_{k+1}-v_k), (v_{k+2}-v_{k+1})) < 0)
    for k in range(NV):
        v0 = verts[k]
        v1 = verts[(k + 1) % NV]
        v2 = verts[(k + 2) % NV]
        dx1, dy1 = v1[0] - v0[0], v1[1] - v0[1]
        dx2, dy2 = v2[0] - v1[0], v2[1] - v1[1]
        cross = dx1 * dy2 - dy1 * dx2
        assert cross < 0, f"Convexity failed at vertex {k}: cross={float(cross)}"

    # 2. Verify K_- / K_+ separation: <p_k - z0, T0> <= 0 for k <= n_arc, and = L_seg > 0 for p_end
    for k in range(n_arc + 1):
        ak = (verts[k][0] - z0[0]) * T0[0] + (verts[k][1] - z0[1]) * T0[1]
        assert ak <= 0, f"Separation failed at arc vertex {k}: a={float(ak)}"
    a0 = (verts[0][0] - z0[0]) * T0[0] + (verts[0][1] - z0[1]) * T0[1]
    assert a0 < 0
    # Split point on chord [p0=(0,0), p_end]: y = lam * p_end, <lam*p_end - z0, T0> = 0
    # lam * <p_end, T0> = <z0, T0>  =>  Wait: <p_end - z0, T0> = L_seg, <0 - z0, T0> = a0 < 0
    lam_split = (-a0) / (L_seg - a0)
    assert 0 < lam_split < 1
    p_split = (lam_split * p_end[0], lam_split * p_end[1])
    assert (p_split[0] - z0[0]) * T0[0] + (p_split[1] - z0[1]) * T0[1] == 0

    def psi_fn(y):
        a = (y[0] - z0[0]) * T0[0] + (y[1] - z0[1]) * T0[1]
        ap = a if a > 0 else Fraction(0)
        return psi0 + y[0] + c2 * ap * ap - Fraction(1, 4) * (y[0]**2 + y[1]**2)

    def grad_psi(y):
        a = (y[0] - z0[0]) * T0[0] + (y[1] - z0[1]) * T0[1]
        ap = a if a > 0 else Fraction(0)
        return (1 + 2 * c2 * ap * T0[0] - Fraction(1, 2) * y[0],
                2 * c2 * ap * T0[1] - Fraction(1, 2) * y[1])

    # 3. Verify psi(p_end) == 0 and psi >= 0 everywhere on K
    assert psi_fn(p_end) == 0
    for k in range(n_arc + 1):
        assert psi_fn(verts[k]) >= 0, f"psi < 0 at arc vertex {k}"
    assert psi_fn(p_split) >= 0, "psi < 0 at p_split"
    # On chord segment [p_split, p_end], y(t) = p_split + t*(p_end - p_split), a(t) = t*L_seg >= 0
    # psi(y(t)) is a 1D quadratic in t in [0, 1]
    dcx, dcy = p_end[0] - p_split[0], p_end[1] - p_split[1]
    A_ch = c2 * L_seg * L_seg - Fraction(1, 4) * (dcx * dcx + dcy * dcy)
    B_ch = dcx - Fraction(1, 2) * (p_split[0] * dcx + p_split[1] * dcy)
    C_ch = psi_fn(p_split)
    assert A_ch + B_ch + C_ch == 0  # sanity: equals psi(p_end) = 0
    assert quad_min_on_01(A_ch, B_ch, C_ch) >= 0, "psi < 0 on chord [p_split, p_end]"

    # 4. Global qt-PL on ALL of K:
    # 4A. Interior of K_-: need ||y - 2*e1||^2 >= 8*qt/(1+2*qt)*(1 + psi0) on K_-
    # Outward normal of chord [p_end -> p0]: d = p0 - p_end = (-p_end[0], -p_end[1])
    # Wait: clockwise edge is p_end -> p0, so inward is (d_y, -d_x), outward is (-d_y, d_x) = (p_end[1], -p_end[0])!
    n_chord = (p_end[1], -p_end[0])
    # Check centroid is inside (<v - p0, n_chord> <= 0 for all v in K)
    assert z0[0] * n_chord[0] + z0[1] * n_chord[1] < 0
    # Check 2*e1 is strictly outside chord (<2*e1, n_chord> > 0)
    assert 2 * n_chord[0] > 0, "2*e1 not outside chord"
    thresh_R2 = (8 * qt / (1 + 2 * qt)) * (1 + psi0)
    # Edges of K_-: [p_k, p_{k+1}] for k=0..n_arc-1, [z0, p_split], [p_split, p0]
    kminus_edges = [(verts[k], verts[k+1]) for k in range(n_arc)] + [(z0, p_split), (p_split, verts[0])]
    for u, v in kminus_edges:
        dx, dy = v[0] - u[0], v[1] - u[1]
        # ||u + s*d - (2,0)||^2 = (dx^2+dy^2)s^2 + 2*((u0-2)dx + u1*dy)s + ((u0-2)^2 + u1^2)
        Ae = dx * dx + dy * dy
        Be = 2 * ((u[0] - 2) * dx + u[1] * dy)
        Ce = (u[0] - 2)**2 + u[1]**2
        assert quad_min_on_01(Ae, Be, Ce) >= thresh_R2, "Interior K_- PL failed"

    # 4B. Interior of K_+: separable in (a, b), a-part >= 0 automatically (qt_eff > qt);
    # Check b-part Q_N(b) = (1/4 + qt/2)b^2 - alpha*(1 + 2*qt)*b + alpha^2 on [0, b_max]
    alpha_N = (1 - Fraction(1, 2) * z0[0]) * N0[0] + (-Fraction(1, 2) * z0[1]) * N0[1]
    b_max = (p_split[0] - z0[0]) * N0[0] + (p_split[1] - z0[1]) * N0[1]
    assert b_max > 0
    min_QN = quad_min_on_interval(Fraction(1, 4) + qt / 2, -alpha_N * (1 + 2 * qt), alpha_N * alpha_N, Fraction(0), b_max)
    assert min_QN >= 0, f"Interior K_+ PL failed: min_QN={float(min_QN)}"

    # 4C. Arc edges [p_k, p_{k+1}] (k = 0..n_arc-1):
    # Check <e_1 - 0.5*(p_k + s*t_k), t_k>^2 - 2*qt*||t_k||^2 * psi(p_k + s*t_k) >= 0 on [0, 1]
    min_arc_edge = None
    for k in range(n_arc):
        pk = verts[k]
        tk = (verts[k+1][0] - pk[0], verts[k+1][1] - pk[1])
        t2 = tk[0]**2 + tk[1]**2
        # <e_1 - 0.5*pk, tk> - 0.5*t2*s = c0 + c1*s
        c0 = (1 - Fraction(1, 2) * pk[0]) * tk[0] + (-Fraction(1, 2) * pk[1]) * tk[1]
        c1 = -Fraction(1, 2) * t2
        # psi(pk + s*tk) = psi(pk) + c0*s - (1/4)*t2*s^2
        pA = c1 * c1 - 2 * qt * t2 * (-Fraction(1, 4) * t2)
        pB = 2 * c0 * c1 - 2 * qt * t2 * c0
        pC = c0 * c0 - 2 * qt * t2 * psi_fn(pk)
        mv = quad_min_on_01(pA, pB, pC)
        if min_arc_edge is None or mv < min_arc_edge:
            min_arc_edge = mv
        assert mv >= 0, f"Arc edge PL failed at k={k}: mv={float(mv)}"

    # 4D. Chord edge [p_end, p0]: check <grad_psi(y), n_chord> >= 0 at p0, p_split, p_end
    for pt_name, pt in [("p0", verts[0]), ("p_split", p_split), ("p_end", p_end)]:
        gp = grad_psi(pt)
        dn = gp[0] * n_chord[0] + gp[1] * n_chord[1]
        assert dn >= 0, f"Chord outward normal dot < 0 at {pt_name}: {float(dn)}"

    # 4E. Every vertex p_k (k = 0..n_arc): check exact 2-variable QP min_norm2_in_cone >= 2*qt*psi(p_k)!
    # Outward normal of edge k (v_k -> v_{k+1}): d = v_{k+1} - v_k, clockwise => outward = (-d_y, d_x)
    out_normals = []
    for k in range(NV):
        v0 = verts[k]
        v1 = verts[(k + 1) % NV]
        d = (v1[0] - v0[0], v1[1] - v0[1])
        out_normals.append((-d[1], d[0]))
    min_vert_margin = None
    for k in range(n_arc + 1):
        n_prev = out_normals[(k - 1) % NV]
        n_next = out_normals[k]
        gp = grad_psi(verts[k])
        mn2 = min_norm2_in_cone(gp, n_prev, n_next)
        margin = mn2 - 2 * qt * psi_fn(verts[k])
        if min_vert_margin is None or margin < min_vert_margin:
            min_vert_margin = margin
        assert margin >= 0, f"Vertex PL failed at k={k}: margin={float(margin)}"

    # 5. Dual lower bound on f(x1) at x1 = (1 - gamma, 0):
    # Find approximate minimizer y* of psi(y) + 0.5*||x1 - y||^2 over K (on arc or segment)
    x1f = float(1 - gamma_frac)
    # Candidate y* on arc/seg:
    # psi(y) + 0.5*||x1-y||^2 = psi0 + 0.5*(1-gamma)^2 - gamma^2 + c2*a_+^2 + 0.25*||y + 2*gamma*e1||^2
    # Check vertices and edges for best y*
    best_y = (float(z0[0]), float(z0[1]))
    best_J = 1e100
    def J_f(yx, yy):
        a = max(0.0, (yx - float(z0[0])) * float(T0[0]) + (yy - float(z0[1])) * float(T0[1]))
        return float(psi0) + yx + float(c2) * a * a - 0.25 * (yx*yx + yy*yy) + 0.5 * ((yx - x1f)**2 + yy*yy)
    # Check arc edges
    for k in range(n_arc):
        v0x, v0y = float(verts[k][0]), float(verts[k][1])
        v1x, v1y = float(verts[k+1][0]), float(verts[k+1][1])
        dx, dy = v1x - v0x, v1y - v0y
        # min 0.25*||v0 + s*d + 2*gamma*e1||^2
        t = max(0.0, min(1.0, -((v0x + 2*float(gamma_frac))*dx + v0y*dy) / (dx*dx + dy*dy)))
        yx, yy = v0x + t*dx, v0y + t*dy
        jv = J_f(yx, yy)
        if jv < best_J:
            best_J, best_y = jv, (yx, yy)
    # Check tangent segment [z0, p_end]: y = z0 + a*T0, a in [0, L_seg]
    # J(a) = (qt_eff/2)*(L_seg - a)^2 + 0.5*||z0 + a*T0 - x1||^2
    # deriv: -qt_eff*(L_seg - a) + <z0 - x1, T0> + a = 0 => a = (qt_eff*L_seg - <z0 - x1, T0>)/(1 + qt_eff)
    dT_f = (float(z0[0]) - x1f) * float(T0[0]) + float(z0[1]) * float(T0[1])
    a_seg = max(0.0, min(float(L_seg), (float(qt_eff) * float(L_seg) - dT_f) / (1.0 + float(qt_eff))))
    yx, yy = float(z0[0]) + a_seg * float(T0[0]), float(z0[1]) + a_seg * float(T0[1])
    if J_f(yx, yy) < best_J:
        best_J, best_y = J_f(yx, yy), (yx, yy)

    ystar = (Fraction(best_y[0]).limit_denominator(v_den * 10), Fraction(best_y[1]).limit_denominator(v_den * 10))
    astar = (ystar[0] - z0[0]) * T0[0] + (ystar[1] - z0[1]) * T0[1]
    if astar < 0:
        astar = Fraction(0)
    # Exact affine lower bound L_{y*}(y) for psi(y) + 0.5*||x1 - y||^2:
    # const_term = psi0 + 0.5*(1 - gamma)^2 - gamma^2 + c2*astar^2 + 0.25*||ystar + 2*gamma*e1||^2
    const_term = (psi0 + Fraction(1, 2) * (1 - gamma_frac)**2 - gamma_frac**2
                  + c2 * astar * astar + Fraction(1, 4) * ((ystar[0] + 2 * gamma_frac)**2 + ystar[1]**2))
    lx = 2 * c2 * astar * T0[0] + Fraction(1, 2) * (ystar[0] + 2 * gamma_frac)
    ly = 2 * c2 * astar * T0[1] + Fraction(1, 2) * ystar[1]
    E_cert = min(const_term + lx * (v[0] - ystar[0]) + ly * (v[1] - ystar[1]) for v in verts)
    f0 = psi0 + Fraction(1, 2)
    ratio_cert = E_cert / f0
    return ratio_cert, NV, float(min_vert_margin), float(min_arc_edge)

tests = [
    ("NCVX (1/2, 4/3) target > 0.180", Fraction(1, 2), Fraction(4, 3), Fraction(977, 1000), Fraction(503, 1000), 260, 10**10),
    ("NCVX (1/4, 8/5) target > 0.465", Fraction(1, 4), Fraction(8, 5), Fraction(2775, 1000), Fraction(2515, 10000), 260, 10**10),
    ("NCVX (1/2, 7/5) target > 0.160", Fraction(1, 2), Fraction(7, 5), Fraction(877, 1000), Fraction(503, 1000), 260, 10**10),
    ("NCVX (1/2, 71/50) target > 0.1764", Fraction(1, 2), Fraction(71, 50), Fraction(799, 1000), Fraction(503, 1000), 260, 10**10),
    ("NCVX (1/2, 6/5) target > 0.160", Fraction(1, 2), Fraction(6, 5), Fraction(99, 100), Fraction(503, 1000), 200, 10**10),
]

for label, qf, gf, Lf, qeff, narc, vd in tests:
    try:
        r, nv, mv, me = build_and_verify_ncvx(qf, gf, Lf, qeff, n_arc=narc, v_den=vd)
        print(f"{label}: PASS! cert_ratio = {float(r):.12f}, verts={nv}, min_vert={mv:.3e}, min_edge={me:.3e}")
    except AssertionError as e:
        print(f"{label}: ASSERTION FAILED -> {e}")

from fractions import Fraction
import mpmath as mp

mp.mp.dps = 40

# ============================================================
# Helper: Exact rational verification of Polygon Theorems A & B
# ============================================================
def cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

def dot(a, b):
    return a[0] * b[0] + a[1] * b[1]

def norm2(a):
    return a[0] * a[0] + a[1] * a[1]

def sub(a, b):
    return (a[0] - b[0], a[1] - b[1])

def dist2_pt_seg(p, a, b):
    d = sub(b, a)
    d2 = norm2(d)
    t = dot(sub(p, a), d) / d2
    if t < 0:
        t = Fraction(0)
    elif t > 1:
        t = Fraction(1)
    proj = (a[0] + t * d[0], a[1] + t * d[1])
    return norm2(sub(p, proj)), proj

def check_all_pairs_cw_convex(V):
    N = len(V)
    if N < 3:
        return False, "N < 3"
    for k in range(N):
        vk = V[k]
        vk1 = V[(k + 1) % N]
        for j in range(N):
            if j == k or j == (k + 1) % N:
                continue
            c = cross(vk, vk1, V[j])
            if c >= 0:
                return False, f"non-strict cw at edge {k}, vertex {j}: cross={float(c)}"
    return True, "OK"

def project_poly_exact(y, V):
    N = len(V)
    # Check if inside
    inside = True
    for k in range(N):
        if cross(V[k], V[(k + 1) % N], y) > 0:
            inside = False
            break
    if inside:
        z_star = y
        d2_best = Fraction(0)
    else:
        d2_best = None
        z_star = None
        for k in range(N):
            d2, proj = dist2_pt_seg(y, V[k], V[(k + 1) % N])
            if d2_best is None or d2 < d2_best:
                d2_best = d2
                z_star = proj
    # Certify variational inequality: <y - z_star, v_j - z_star> <= 0 for all j
    for j, vj in enumerate(V):
        vi = dot(sub(y, z_star), sub(vj, z_star))
        if vi > 0:
            raise AssertionError(f"VI failed at j={j}: {vi}")
    return d2_best, z_star

def verify_cvx_polygon(q, gamma, V, c0):
    qt = q / (1 - q)
    ok, msg = check_all_pairs_cw_convex(V)
    if not ok:
        return False, f"convexity: {msg}", None
    if V[0] != (Fraction(0), Fraction(0)):
        return False, "V[0] != (0,0)", None
    # Nonnegativity & inf=0
    vals = [c0 + v[0] for v in V]
    if min(vals) != 0:
        return False, f"min(c0 + x_k) = {float(min(vals))} != 0", None
    # Stratum 1: 2*qt*(c0 + x_k) <= 1
    for k, v in enumerate(V):
        if 2 * qt * (c0 + v[0]) > 1:
            return False, f"Stratum 1 fail at k={k}", None
    N = len(V)
    # Stratum 2: edges with dy_k > 0
    for k in range(N):
        vk = V[k]
        vk1 = V[(k + 1) % N]
        dx = vk1[0] - vk[0]
        dy = vk1[1] - vk[1]
        if dy > 0:
            lhs = dx * dx
            rhs = 2 * qt * (c0 + max(vk[0], vk1[0])) * (dx * dx + dy * dy)
            if lhs < rhs:
                return False, f"Stratum 2 fail at edge {k}: lhs={float(lhs)}, rhs={float(rhs)}", None
    # Stratum 3: vertices
    for k in range(N):
        vk = V[k]
        vprev = V[(k - 1) % N]
        vnext = V[(k + 1) % N]
        dx_k = vnext[0] - vk[0]
        dy_k = vnext[1] - vk[1]
        dx_p = vk[0] - vprev[0]
        dy_p = vk[1] - vprev[1]
        if dy_k <= 0 and dy_p <= 0:
            mk = Fraction(1)
        else:
            t1 = Fraction(0)
            if -dx_k > 0:
                t1 = (dx_k * dx_k) / (dx_k * dx_k + dy_k * dy_k)
            t2 = Fraction(0)
            if dx_p > 0:
                t2 = (dx_p * dx_p) / (dx_p * dx_p + dy_p * dy_p)
            mk = max(t1, t2)
        if mk < 2 * qt * (c0 + vk[0]):
            return False, f"Stratum 3 fail at v_{k}: mk={float(mk)}, req={float(2*qt*(c0+vk[0]))}", None
    # Evaluate f(x0) and f(x1)
    f0 = c0 + Fraction(1, 2)
    y1 = (-gamma, Fraction(0))
    d2, z_star = project_poly_exact(y1, V)
    f1 = c0 + (1 - gamma) - Fraction(1, 2) + Fraction(1, 2) * d2
    ratio = f1 / f0
    return True, "OK", ratio

def verify_ncvx_polygon(q, gamma, V):
    qt = q / (1 - q)
    alpha_q = (2 * q) / (1 + q)
    zc = (Fraction(2), Fraction(0))
    ok, msg = check_all_pairs_cw_convex(V)
    if not ok:
        return False, f"convexity: {msg}", None
    if V[0] != (Fraction(0), Fraction(0)):
        return False, "V[0] != (0,0)", None
    r2s = [norm2(sub(v, zc)) for v in V]
    A = max(r2s) / 4
    N = len(V)
    # Check zc not in K
    zc_in = all(cross(V[k], V[(k + 1) % N], zc) <= 0 for k in range(N))
    if zc_in:
        return False, "zc in K", None
    # Stratum 1: dist(zc, edge_k)^2 >= 4 * alpha_q * A
    req1 = 4 * alpha_q * A
    for k in range(N):
        d2, _ = dist2_pt_seg(zc, V[k], V[(k + 1) % N])
        if d2 < req1:
            return False, f"Stratum 1 fail at edge {k}: d2={float(d2)}, req={float(req1)}", None
    # Stratum 2: edges with H_k > 0
    for k in range(N):
        vk = V[k]
        vk1 = V[(k + 1) % N]
        d = sub(vk1, vk)
        d2 = norm2(d)
        nu = (-d[1], d[0])
        Hk = dot(sub(vk, zc), nu)
        if Hk > 0:
            pk = dot(sub(vk, zc), d)
            pk1 = dot(sub(vk1, zc), d)
            if pk < 0 < pk1:
                mproj2 = Fraction(0)
            else:
                mproj2 = min(pk * pk, pk1 * pk1)
            lhs = (1 + 2 * qt) * mproj2 + 2 * qt * Hk * Hk
            rhs = 8 * qt * A * d2
            if lhs < rhs:
                return False, f"Stratum 2 fail at edge {k}: lhs={float(lhs/d2)}, rhs={float(rhs/d2)}", None
    # Stratum 3: vertices
    for k in range(N):
        vk = V[k]
        vprev = V[(k - 1) % N]
        vnext = V[(k + 1) % N]
        wk = sub(vk, zc)
        u_plus = sub(vnext, vk)
        u_minus = sub(vprev, vk)
        nu_k = (-u_plus[1], u_plus[0])
        d_prev = sub(vk, vprev)
        nu_prev = (-d_prev[1], d_prev[0])
        if dot(wk, nu_k) <= 0 and dot(wk, nu_prev) <= 0:
            proj2 = norm2(wk)
        else:
            p1 = Fraction(0)
            dp = dot(wk, u_plus)
            if dp > 0:
                p1 = (dp * dp) / norm2(u_plus)
            p2 = Fraction(0)
            dm = dot(wk, u_minus)
            if dm > 0:
                p2 = (dm * dm) / norm2(u_minus)
            proj2 = max(p1, p2)
        lhs = proj2 + 2 * qt * norm2(wk)
        rhs = 8 * qt * A
        if lhs < rhs:
            return False, f"Stratum 3 fail at v_{k}: lhs={float(lhs)}, rhs={float(rhs)}", None
    # Evaluate f(x0) and f(x1)
    f0 = A - Fraction(1, 2)
    y1 = (-2 * gamma, Fraction(0))
    d2, z_star = project_poly_exact(y1, V)
    f1 = A - Fraction(1, 2) * (gamma + 1) ** 2 + Fraction(1, 4) * d2
    ratio = f1 / f0
    return True, "OK", ratio

# ============================================================
# Generator 1: Pythagorean-Arc Convex Polygon Witness
# ============================================================
def build_cvx_pythagorean(q, gamma, L_frac, M, eps_cos=mp.mpf("0.0002"), denom_t=2000):
    qt = q / (1 - q)
    c0 = (qt / 2) * L_frac * L_frac
    V = [(Fraction(0), Fraction(0))]
    x, y = Fraction(0), Fraction(0)
    ds_base = L_frac / M
    prev_t = Fraction(0)
    for k in range(M * 2):
        rem = c0 + x
        if rem <= 0:
            break
        req_cos2 = 2 * qt * rem
        req_cos = mp.sqrt(mp.mpf(req_cos2.numerator) / mp.mpf(req_cos2.denominator))
        if req_cos >= 1:
            raise ValueError(f"req_cos >= 1 at k={k}")
        target_cos = min(mp.mpf("0.999999"), req_cos + eps_cos)
        t_target = mp.sqrt((1 - target_cos) / (1 + target_cos))
        num = int(mp.floor(t_target * denom_t))
        t_q = Fraction(max(1, num), denom_t)
        if t_q <= prev_t:
            t_q = prev_t + Fraction(1, denom_t)
        cos_k = (1 - t_q * t_q) / (1 + t_q * t_q)
        sin_k = (2 * t_q) / (1 + t_q * t_q)
        if cos_k * cos_k < req_cos2:
            # use exact floor without bump
            t_max = mp.sqrt((1 - req_cos) / (1 + req_cos))
            t_q = Fraction(int(mp.floor(t_max * denom_t)), denom_t)
            cos_k = (1 - t_q * t_q) / (1 + t_q * t_q)
            sin_k = (2 * t_q) / (1 + t_q * t_q)
        prev_t = t_q
        if x - ds_base * cos_k <= -c0:
            ds = (c0 + x) / cos_k
            x = -c0
            y = y + ds * sin_k
            V.append((x, y))
            break
        else:
            x = x - ds_base * cos_k
            y = y + ds_base * sin_k
            V.append((x, y))
    return V, c0

print("=== Testing Convex Pythagorean-Arc Polygons ===")
for label, q, gamma, L_f, M in [
    ("CVX (1/2, 4/3)", Fraction(1, 2), Fraction(4, 3), Fraction(967, 1000), 60),
    ("CVX (1/4, 8/5)", Fraction(1, 4), Fraction(8, 5), Fraction(2739, 1000), 60),
]:
    V, c0 = build_cvx_pythagorean(q, gamma, L_f, M)
    ok, msg, ratio = verify_cvx_polygon(q, gamma, V, c0)
    r_s = f"{float(ratio):.8f}" if ratio is not None else "None"
    print(f"{label}: N={len(V)}, ok={ok}, msg={msg}, ratio={r_s}")

# ============================================================
# Generator 2: Single-Piece Concave-Quadratic Nonconvex Polygon
# ============================================================
def build_ncvx_polygon(q, gamma, L_f, M, pad=mp.mpf("0.004")):
    qt = q / (1 - q)
    q_mp = mp.mpf(q.numerator) / q.denominator
    qt_mp = mp.mpf(qt.numerator) / qt.denominator
    L_mp = mp.mpf(L_f.numerator) / L_f.denominator
    A_mp = 1 + (qt_mp / 2) * L_mp * L_mp
    alpha_mp = 2 * q_mp / (1 + q_mp)
    c_mp = mp.sqrt(qt_mp * (qt_mp + mp.mpf("0.5")) / A_mp)

    def F(tau):
        u = c_mp * tau
        w = mp.sqrt(max(mp.mpf(0), 1 - u * u))
        if u <= mp.mpf("0.7"):
            return mp.asin(u) / mp.sqrt(alpha_mp) - mp.atan(mp.sqrt(alpha_mp) * u / w)
        return (mp.pi / 2 - mp.atan(w / u)) / mp.sqrt(alpha_mp) - (
            mp.pi / 2 - mp.atan(w / (mp.sqrt(alpha_mp) * u))
        )

    FL = F(L_mp)

    def zbar(s):
        tau = L_mp - s
        R = 2 * mp.sqrt(A_mp - (qt_mp / 2) * tau * tau)
        th = FL - F(tau)
        return 2 - R * mp.cos(th), R * mp.sin(th)

    # Sample M+1 points along zbar, pushing slightly outward radially for s > 0?
    # WAIT: Look closely at Stratum 2 for an inscribed vs circumscribed polygon of zbar!
    # zbar(s) satisfies (1+2*qt)*dot(z-zc, T)^2 + 2*qt*H^2 = 8*qt*A!
    # Wait: if we sample chords of zbar, the chord lies INSIDE the convex curve zbar,
    # so H_chord < H_tangent, while R_chord is slightly smaller -> let's check if taking
    # a slightly SMALLER L_eff (or slightly pushing intermediate points outward by a tiny amount,
    # or simply sampling zbar(s) with slightly LARGER R(s) than R_bar(s) for the same A!) works!
    # YES!! If we evaluate zbar for L_mp, and then define A_actual = max ||v_k - zc||^2 / 4:
    # Actually, at the exact curve for (A_mp, L_mp), at s < L_mp we have R(s)^2 < 4*A_mp.
    # If we instead sample zbar(s) up to s_end = L_mp * (1 - eps) with tiny eps (say 0.01),
    # NO: at s_end, ||v_M - zc||^2 / 4 = A_actual < A_mp!!
    # HOLD EVERYTHING!! STOP AND THINK ABOUT THAT!!
    # Along the exact curve zbar(s) for parameter A_mp, the PL functional satisfies:
    # (1 + 2*qt) * (r * r')^2 + 2*qt * r^2 * (1 - r'^2) = 8 * qt * A_mp > 8 * qt * A_actual!!
    # BECAUSE A_actual = R_bar(s_end)^2 / 4 = A_mp - (qt/2)*(L_mp - s_end)^2 < A_mp STRICTLY!!
    # THAT GIVES A STRICT, UNIFORM POSITIVE MARGIN 8*qt*(A_mp - A_actual) > 0 ON EVERY SINGLE EDGE AND VERTEX!!
    s_end = L_mp * (1 - pad)
    V = [(Fraction(0), Fraction(0))]
    denom = 10000
    for i in range(1, M + 1):
        s = s_end * i / M
        zx, zy = zbar(s)
        V.append((Fraction(int(mp.nint(zx * denom)), denom), Fraction(int(mp.nint(zy * denom)), denom)))
    return V

print("\n=== Testing Single-Piece Concave-Quadratic Nonconvex Polygons ===")
for label, q, gamma, L_f, M, pad in [
    ("NCVX (1/2, 4/3)", Fraction(1, 2), Fraction(4, 3), Fraction(9775, 10000), 20, mp.mpf("0.04")),
    ("NCVX (1/4, 8/5)", Fraction(1, 4), Fraction(8, 5), Fraction(2775, 1000), 24, mp.mpf("0.04")),
    ("NCVX (1/2, 7/5)", Fraction(1, 2), Fraction(7, 5), Fraction(877, 1000), 20, mp.mpf("0.04")),
    ("NCVX (1/2, 71/50)", Fraction(1, 2), Fraction(71, 50), Fraction(799, 1000), 20, mp.mpf("0.04")),
]:
    V = build_ncvx_polygon(q, gamma, L_f, M, pad)
    ok, msg, ratio = verify_ncvx_polygon(q, gamma, V)
    r_s = f"{float(ratio):.8f}" if ratio is not None else "None"
    print(f"{label:18s}: N={len(V)}, ok={ok}, msg={msg}, ratio={r_s}")

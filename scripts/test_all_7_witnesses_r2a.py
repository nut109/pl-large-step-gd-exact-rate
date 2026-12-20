from fractions import Fraction
import mpmath as mp

mp.mp.dps = 40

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
    inside = all(cross(V[k], V[(k + 1) % N], y) <= 0 for k in range(N))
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
    for j, vj in enumerate(V):
        if dot(sub(y, z_star), sub(vj, z_star)) > 0:
            raise AssertionError(f"VI failed at j={j}")
    return d2_best, z_star

def verify_cvx_polygon(q, gamma, V, c0):
    qt = q / (1 - q)
    ok, msg = check_all_pairs_cw_convex(V)
    if not ok:
        return False, f"convexity: {msg}", None
    if V[0] != (Fraction(0), Fraction(0)):
        return False, "V[0] != (0,0)", None
    vals = [c0 + v[0] for v in V]
    if min(vals) != 0:
        return False, f"min(c0 + x_k) = {float(min(vals))} != 0", None
    for k, v in enumerate(V):
        if 2 * qt * (c0 + v[0]) > 1:
            return False, f"Stratum 1 fail at k={k}", None
    N = len(V)
    for k in range(N):
        vk, vk1 = V[k], V[(k + 1) % N]
        dx, dy = vk1[0] - vk[0], vk1[1] - vk[1]
        if dy > 0:
            lhs = dx * dx
            rhs = 2 * qt * (c0 + max(vk[0], vk1[0])) * (dx * dx + dy * dy)
            if lhs < rhs:
                return False, f"Stratum 2 fail at edge {k}", None
    for k in range(N):
        vk, vprev, vnext = V[k], V[(k - 1) % N], V[(k + 1) % N]
        dx_k, dy_k = vnext[0] - vk[0], vnext[1] - vk[1]
        dx_p, dy_p = vk[0] - vprev[0], vk[1] - vprev[1]
        if dy_k <= 0 and dy_p <= 0:
            mk = Fraction(1)
        else:
            t1 = (dx_k * dx_k) / (dx_k * dx_k + dy_k * dy_k) if -dx_k > 0 else Fraction(0)
            t2 = (dx_p * dx_p) / (dx_p * dx_p + dy_p * dy_p) if dx_p > 0 else Fraction(0)
            mk = max(t1, t2)
        if mk < 2 * qt * (c0 + vk[0]):
            return False, f"Stratum 3 fail at v_{k}", None
    f0 = c0 + Fraction(1, 2)
    y1 = (-gamma, Fraction(0))
    d2, _ = project_poly_exact(y1, V)
    f1 = c0 + (1 - gamma) - Fraction(1, 2) + Fraction(1, 2) * d2
    return True, "OK", f1 / f0

def verify_ncvx_polygon(q, gamma, V):
    qt = q / (1 - q)
    alpha_q = (2 * q) / (1 + q)
    zc = (Fraction(2), Fraction(0))
    ok, msg = check_all_pairs_cw_convex(V)
    if not ok:
        return False, f"convexity: {msg}", None
    if V[0] != (Fraction(0), Fraction(0)):
        return False, "V[0] != (0,0)", None
    A = max(norm2(sub(v, zc)) for v in V) / 4
    N = len(V)
    if all(cross(V[k], V[(k + 1) % N], zc) <= 0 for k in range(N)):
        return False, "zc in K", None
    req1 = 4 * alpha_q * A
    for k in range(N):
        d2, _ = dist2_pt_seg(zc, V[k], V[(k + 1) % N])
        if d2 < req1:
            return False, f"Stratum 1 fail at edge {k}: d2={float(d2)}, req={float(req1)}", None
    for k in range(N):
        vk, vk1 = V[k], V[(k + 1) % N]
        d = sub(vk1, vk)
        d2 = norm2(d)
        nu = (-d[1], d[0])
        Hk = dot(sub(vk, zc), nu)
        if Hk > 0:
            pk = dot(sub(vk, zc), d)
            pk1 = dot(sub(vk1, zc), d)
            mproj2 = Fraction(0) if (pk < 0 < pk1) else min(pk * pk, pk1 * pk1)
            if (1 + 2 * qt) * mproj2 + 2 * qt * Hk * Hk < 8 * qt * A * d2:
                return False, f"Stratum 2 fail at edge {k}", None
    for k in range(N):
        vk, vprev, vnext = V[k], V[(k - 1) % N], V[(k + 1) % N]
        wk = sub(vk, zc)
        u_plus = sub(vnext, vk)
        u_minus = sub(vprev, vk)
        nu_k = (-u_plus[1], u_plus[0])
        d_prev = sub(vk, vprev)
        nu_prev = (-d_prev[1], d_prev[0])
        if dot(wk, nu_k) <= 0 and dot(wk, nu_prev) <= 0:
            proj2 = norm2(wk)
        else:
            dp = dot(wk, u_plus)
            dm = dot(wk, u_minus)
            p1 = (dp * dp) / norm2(u_plus) if dp > 0 else Fraction(0)
            p2 = (dm * dm) / norm2(u_minus) if dm > 0 else Fraction(0)
            proj2 = max(p1, p2)
        if proj2 + 2 * qt * norm2(wk) < 8 * qt * A:
            return False, f"Stratum 3 fail at v_{k}", None
    f0 = A - Fraction(1, 2)
    y1 = (-2 * gamma, Fraction(0))
    d2, _ = project_poly_exact(y1, V)
    f1 = A - Fraction(1, 2) * (gamma + 1) ** 2 + Fraction(1, 4) * d2
    return True, "OK", f1 / f0

# ============================================================
# 1. Convex Pythagorean-Arc Generator (angular-spaced!)
# ============================================================
def build_cvx_pythagorean(q, gamma, L_frac, M):
    qt = q / (1 - q)
    c0 = (qt / 2) * L_frac * L_frac
    # Parameterize angle from vertical: cos(phi) = qt*(L - s) in [0, qt*L]
    # Uniformly space phi from phi0 = acos(qt*L) to pi/2!
    # At each vertex k, we know exact x_k; required cos_k >= sqrt(2*qt*(c0 + x_k)).
    # Choose Pythagorean rational t_k = tan(phi_k / 2) so cos_k = (1-t_k^2)/(1+t_k^2) >= req_cos!
    # Step to next x_{k+1} = -c0 + cos_{k+1}^2 / (2*qt)!!
    # WAIT A SECOND! Look how clean that is:
    # Choose a strictly increasing sequence of rational half-angle parameters 0 < t_0 < t_1 < ... < t_{M-1} < 1
    # with cos_0 = (1-t_0^2)/(1+t_0^2) >= qt*L (so c0 = cos_0^2/(2*qt) or slightly less!).
    # Better: define c0 := cos_0^2 / (2*qt) EXACTLY!
    # Then define x_k := -c0 + cos_k^2 / (2*qt) for k = 0..M (with cos_M := 0, so x_M = -c0)!
    #Wait: along edge k from x_k to x_{k+1}: dx_k = x_{k+1} - x_k = -(cos_k^2 - cos_{k+1}^2)/(2*qt) < 0!
    # And set dy_k := (-dx_k) * (sin_k / cos_k) so edge k has EXACT Pythagorean direction (-cos_k, sin_k)!!
    # CHECK STRATUM 2 ON EDGE k:
    # dx_k^2 / (dx_k^2 + dy_k^2) = cos_k^2 = 2*qt*(c0 + x_k) = 2*qt*(c0 + max(x_k, x_{k+1})) EXACTLY WITH ZERO SLACK LOSS!!
    # OH!! MY!! GOD!! ZERO SLACK LOSS AND EXACTLY PYTHAGOREAN!!
    q_mp = mp.mpf(q.numerator) / q.denominator
    qt_mp = mp.mpf(qt.numerator) / qt.denominator
    L_mp = mp.mpf(L_frac.numerator) / L_frac.denominator
    cos0_mp = qt_mp * L_mp
    t0_mp = mp.sqrt((1 - cos0_mp) / (1 + cos0_mp))
    # Choose M clean rationals t_0 < t_1 < ... < t_{M-1} < 1 (and cos_M = 0)
    # Uniformly in t from t0_mp to 1!
    denom = 1000
    t_list = []
    for k in range(M):
        tk_mp = t0_mp + (1 - t0_mp) * k / M
        tk = Fraction(int(mp.nint(tk_mp * denom)), denom)
        if k == 0 and tk <= 0:
            tk = Fraction(1, denom)
        if t_list and tk <= t_list[-1]:
            tk = t_list[-1] + Fraction(1, denom)
        if tk >= 1:
            break
        t_list.append(tk)
    cos_list = [(1 - t * t) / (1 + t * t) for t in t_list] + [Fraction(0)]
    sin_list = [(2 * t) / (1 + t * t) for t in t_list]
    c0 = (cos_list[0] ** 2) / (2 * qt)
    V = [(Fraction(0), Fraction(0))]
    x, y = Fraction(0), Fraction(0)
    for k in range(len(t_list)):
        x_next = -c0 + (cos_list[k + 1] ** 2) / (2 * qt)
        dx = x_next - x  # negative
        dy = (-dx) * sin_list[k] / cos_list[k]  # positive, edge dir is (-cos_k, sin_k)
        x, y = x_next, y + dy
        V.append((x, y))
    return V, c0

print("=== 1. Convex Pythagorean-Arc Polygons (Exact Zero-Slack Formula!) ===")
for label, q, gamma, L_f, M in [
    ("CVX (1/2, 4/3)", Fraction(1, 2), Fraction(4, 3), Fraction(967, 1000), 25),
    ("CVX (1/4, 8/5)", Fraction(1, 4), Fraction(8, 5), Fraction(2739, 1000), 25),
]:
    V, c0 = build_cvx_pythagorean(q, gamma, L_f, M)
    ok, msg, ratio = verify_cvx_polygon(q, gamma, V, c0)
    print(f"{label}: N={len(V)}, ok={ok}, msg={msg}, ratio={float(ratio):.8f}")

# ============================================================
# 2. Nonconvex Single-Piece Concave-Quadratic Polygon Generator (Circumscribed Euler!)
# ============================================================
def build_ncvx_euler(q, gamma, L_f, M, denom=10000):
    qt = q / (1 - q)
    alpha_q = (2 * q) / (1 + q)
    A_target = Fraction(1) + (qt / 2) * L_f * L_f
    zc = (Fraction(2), Fraction(0))
    # Start at v_0 = (0, 0), w_0 = (-2, 0), r_0^2 = 4.
    # At step k, given v_k and w_k = v_k - zc with r_k^2 = ||w_k||^2 < 4*A_target:
    # We need unit-like rational direction d_k (pointing clockwise from w_k) with:
    #   H_k = w_k x d_k? Careful! Our outward normal is nu_k = (-dy, dx),
    #   so H_k = <w_k, nu_k> = -w_kx * dy + w_ky * dx = d_k x w_k (Wait: check!
    #   At w_0 = (-2, 0), d_0 = (-c, s) with c,s > 0: nu_0 = (-s, -c), <w_0, nu_0> = 2*s > 0! YES!)
    # Condition for Stratum 2 on edge k with target A_target:
    #   H_k^2 <= (1 + 2*qt) * (r_k^2 - 4*alpha_q*A_target) * ||d_k||^2!
    # Notice: as long as the polygon stays inside r^2 <= 4*A_target (so A_actual <= A_target),
    # this condition with A_target AUTOMATICALLY implies the condition with A_actual!!
    # Let's step from v_k in direction d_k = cos(beta_k)*w_hat + sin(beta_k)*w_hat_cw
    # where w_hat_cw = (w_y, -w_x)/r (clockwise 90 deg from w: at w=(-2,0), w_hat=(-1,0), w_hat_cw=(0,1)!)
    # Check: d = a*w_k + b*(w_ky, -w_kx) with a, b > 0!
    # Then <w_k, d> = a * r_k^2 > 0, and H_k = <w_k, (-dy, dx)> = b * r_k^2 > 0!
    # AND ||d||^2 = (a^2 + b^2) * r_k^2!
    # PLUG INTO STRATUM 2 AT v_k:
    #   H_k^2 / ||d||^2 = (b^2 / (a^2 + b^2)) * r_k^2 <= (1 + 2*qt)*(r_k^2 - 4*alpha_q*A_target)
    #   <=> b^2 / a^2 <= (1 + 2*qt)*(r_k^2 - 4*alpha_q*A_target) / (8*qt*A_target - 2*qt*r_k^2)!!
    # WAIT A SECOND!! LOOK HOW CLEAN THAT IS!!
    #   b / a <= sqrt( (1 + 2*qt)*(r_k^2 - 4*alpha_q*A_target) / (2*qt*(4*A_target - r_k^2)) )!!
    # AND IT'S EXACTLY RATIONALIZABLE BY PICKING RATIONAL b/a SLIGHTLY BELOW THAT BOUND!!
    V = [(Fraction(0), Fraction(0))]
    v = (Fraction(0), Fraction(0))
    # We want ~M steps reaching r^2 close to 4*A_target (say stopping when r^2 >= 4*A_target - eps)
    # Step length ds ~ L_f / M
    ds_mp = (mp.mpf(L_f.numerator) / L_f.denominator) / M
    qt_mp = mp.mpf(qt.numerator) / qt.denominator
    A_mp = mp.mpf(A_target.numerator) / A_target.denominator
    alpha_mp = mp.mpf(alpha_q.numerator) / alpha_q.denominator
    prev_dir = None
    for k in range(M * 2):
        w = sub(v, zc)
        r2 = norm2(w)
        rem = 4 * A_target - r2
        if rem <= Fraction(1, 10000):
            break
        num_ba2 = (1 + 2 * qt) * (r2 - 4 * alpha_q * A_target)
        den_ba2 = 2 * qt * rem
        if num_ba2 <= 0:
            raise ValueError(f"r2 <= 4*alpha_q*A at k={k}")
        ba_max = mp.sqrt((mp.mpf(num_ba2.numerator) / num_ba2.denominator) / (mp.mpf(den_ba2.numerator) / den_ba2.denominator))
        # Take clean rational b/a slightly below ba_max (99.8% of max for margin)
        ba_q = Fraction(int(mp.floor(ba_max * mp.mpf("0.998") * 500)), 500)
        if ba_q <= 0:
            ba_q = Fraction(int(mp.floor(ba_max * mp.mpf("0.998") * 5000)), 5000)
        # Direction d = w + ba_q * (w[1], -w[0])
        d = (w[0] + ba_q * w[1], w[1] - ba_q * w[0])
        # Compute scale so step length ~ ds_mp, and keep r_next^2 <= 4*A_target!
        # Note ||w + t*d||^2 = r2 + 2*t*<w,d> + t^2*||d||^2 <= 4*A_target
        d2 = norm2(d)
        wd = dot(w, d)
        d_norm_mp = mp.sqrt(mp.mpf(d2.numerator) / d2.denominator)
        t_step = ds_mp / d_norm_mp
        # Check max t allowed so r_next^2 <= 4*A_target:
        # d2 * t^2 + 2*wd*t - rem = 0 => t_max = (-wd + sqrt(wd^2 + d2*rem)) / d2
        wd_mp = mp.mpf(wd.numerator) / wd.denominator
        d2_mp = mp.mpf(d2.numerator) / d2.denominator
        rem_mp = mp.mpf(rem.numerator) / rem.denominator
        t_max = (-wd_mp + mp.sqrt(wd_mp * wd_mp + d2_mp * rem_mp)) / d2_mp
        final = False
        if t_step >= t_max * mp.mpf("0.95"):
            t_step = t_max * mp.mpf("0.995")
            final = True
        # Quantize t_step to clean fraction and round v_next? Better: keep t_q exact so d is EXACT!
        t_q = Fraction(int(mp.floor(t_step * denom)), denom)
        if t_q <= 0:
            t_q = Fraction(int(mp.floor(t_step * denom * 10)), denom * 10)
        if t_q <= 0:
            break
        v_next = (v[0] + t_q * d[0], v[1] + t_q * d[1])
        # Check r_next^2 <= 4*A_target
        if norm2(sub(v_next, zc)) > 4 * A_target:
            break
        # Check clockwise turn from prev_dir
        if prev_dir is not None and (prev_dir[0] * d[1] - prev_dir[1] * d[0]) >= 0:
            break
        V.append(v_next)
        v = v_next
        prev_dir = d
        if final:
            break
    return V

print("\n=== 2. Nonconvex Single-Piece Concave-Quadratic Polygons (Circumscribed Euler!) ===")
for label, q, gamma, L_f, M in [
    ("NCVX (1/2, 4/3)", Fraction(1, 2), Fraction(4, 3), Fraction(9775, 10000), 40),
    ("NCVX (1/4, 8/5)", Fraction(1, 4), Fraction(8, 5), Fraction(2775, 1000), 40),
    ("NCVX (1/2, 7/5)", Fraction(1, 2), Fraction(7, 5), Fraction(877, 1000), 40),
    ("NCVX (1/2, 71/50)", Fraction(1, 2), Fraction(71, 50), Fraction(799, 1000), 40),
]:
    V = build_ncvx_euler(q, gamma, L_f, M)
    ok, msg, ratio = verify_ncvx_polygon(q, gamma, V)
    r_s = f"{float(ratio):.8f}" if ratio is not None else "None"
    print(f"{label:18s}: N={len(V)}, ok={ok}, msg={msg}, ratio={r_s}")

# ============================================================
# 3. C^3 Rational Ramp Witness at (q=1/2, gamma=6/5)
# ============================================================
# f(x, y) = g(x) + (c/2) * (y - phi(x)*chi(y))^2
# c = 19/20, H = 1/200, rho(x) C^3 trapezoidal ramp on [2/5, 1] with corners [2/5, 1/2] and [9/10, 1]
c_ramp = Fraction(19, 20)
H_ramp = Fraction(1, 200)
I_rho2 = Fraction(442, 231)  # exact int_{2/5}^1 rho'(x)^2 dx
Delta = (c_ramp / (2 * c_ramp - 1)) * H_ramp * H_ramp * I_rho2
f0_ramp = Fraction(1, 4)
f1_ramp = Fraction(1, 4) * (Fraction(2, 5) - Delta) ** 2 + (c_ramp / 2) * H_ramp * H_ramp
ratio_ramp = f1_ramp / f0_ramp
print(f"\n=== 3. C^3 Rational Ramp at (1/2, 6/5) ===")
print(f"Delta = {Delta} ({float(Delta):.10e})")
print(f"ratio = {ratio_ramp} = {float(ratio_ramp):.12f} > 4/25 = 0.16 (excess = +{float(ratio_ramp - Fraction(4, 25)):.3e})")

from fractions import Fraction
import math
import mpmath as mp
mp.mp.dps = 40

# ==============================================================================
# PART 1: C^3 rational ramp at (q=1/2, gamma=6/5) strictly > 4/25 = 0.16
# ==============================================================================
# For convex f = e_1 psi with psi(x, y) = 1/2 + x + iota_K(x, y),
# where K = conv({(x, phi(x)) : x in [-1/2, 0]}):
# Conditions for exact global 1-smoothness, inf f = 0, global 1/2-PL (qt=1):
#   1) phi(0) = 0, phi is convex (phi''(x) >= 0 on [-1/2, 0]) and decreasing (phi'(x) <= 0).
#   2) On [-1/2, 0]: phi'(x)^2 * (1 + 2*x) <= -2*x.
#   3) At vertex (0, 0): phi'(0) = 0 => normal to curve at 0 is (0, -1), <e1, (0,-1)> = 0,
#      chord normal is (phi(-1/2), 1/2) => <e1, chord_n> > 0 => vertex (0,0) EXACTLY PL!
#   4) f(x0) = 1, f(x1) = 1 - gamma + 0.5 * min_{x in [-1/2, 0]} [(x + gamma)^2 + phi(x)^2]
#      (since for any (x, y) in K, y >= phi(x) >= 0 => (x+gamma)^2 + y^2 >= (x+gamma)^2 + phi(x)^2!)
# Test C^3 rational ramp phi(u) for u = -x in [0, 1/2]:
#   phi(0) = phi'(0) = phi''(0) = phi'''(0) = 0  (so extended by 0 for x >= 0, phi is globally C^3!)
#   Try phi(u) = a * u^4 + b * u^6 + c * u^8 (or just a * u^4 + b * u^6)!
#   Condition: phi'(u)^2 * (1 - 2*u) <= 2*u on u in [0, 1/2].
print("=== PART 1: Testing C^3 rational ramp phi(-x) at (q=1/2, gamma=6/5) ===")
best_c3 = (0.0, None)
us = [i / 2000.0 for i in range(1, 1001)] # u in (0, 0.5]
for a in [2.0, 4.0, 5.0, 6.0, 6.5, 7.0]:
    for b in [0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0]:
        for c in [0.0, 50.0, 100.0, 150.0, 200.0, 300.0]:
            # Check PL: (4*a*u^3 + 6*b*u^5 + 8*c*u^7)^2 * (1 - 2*u) <= 2*u
            ok = True
            for u in us:
                dp = 4*a*u**3 + 6*b*u**5 + 8*c*u**7
                if dp*dp*(1 - 2*u) > 2*u:
                    ok = False
                    break
            if not ok:
                continue
            # Compute min_{u in [0, 0.5]} ((6/5 - u)^2 + (a*u^4 + b*u^6 + c*u^8)^2)
            mval = min((1.2 - u)**2 + (a*u**4 + b*u**6 + c*u**8)**2 for u in us)
            ratio = 1.0 - 1.2 + 0.5 * mval
            if ratio > best_c3[0]:
                best_c3 = (ratio, (a, b, c, mval))
print("Best C^3 rational ramp (a*u^4 + b*u^6 + c*u^8):", best_c3)

# Wait! Also check phi(u) = 2*u^2 (quadratic, C^inf on [-1/2,0]) and what if u has a C^3 ramp starting at u=0
# Wait: what if we use a C^3 ramp with u^4 terms AND a linear tangent tail on [u0, 1/2]?
# No, wait: check if a*u^4 + b*u^6 + c*u^8 already beats 0.16!

# ==============================================================================
# PART 2: Exact Rational Pythagorean-Arc Convex Polygon Witness
# ==============================================================================
# Given q, gamma, we discretize the exact convex curve z_bar_CVX(s) using
# rational Pythagorean steps!
# Recall for convex boundary curve:
#   psi(y) = psi0 + y_x, with y_0 = (0,0), y_m = (-psi0, b_m), psi0 <= 1/(2*qt).
#   On edge k from p_k = (a_k, b_k) to p_{k+1} = (a_{k+1}, b_{k+1}) with
#   dx = a_{k+1} - a_k < 0, dy = b_{k+1} - b_k > 0:
#   Exact PL condition on edge k:
#     dx^2 / (dx^2 + dy^2) >= 2 * qt * (psi0 + a_k)
#   Notice if (|dx|, dy, ds) is a rational Pythagorean triple with dx/ds = -c_k, dy/ds = s_k,
#   then dx^2/(dx^2 + dy^2) = c_k^2!
#   We just need:
#     (1) Convexity: slopes dy_k / |dx_k| = s_k / c_k strictly INCREASING in k!
#     (2) PL on edge k: c_k^2 >= 2 * qt * (psi0 + a_k)
#     (3) Interior PL: 2 * qt * psi0 <= 1
#     (4) Vertex (0,0) check: <v_0, n_chord> >= 0 where v_0 = (-c_0)*( -c_0, s_0 ) = (c_0^2, -c_0*s_0),
#         n_chord = (b_m, -a_m) = (b_m, psi0) => c_0^2 * b_m - c_0 * s_0 * psi0 >= 0
#         <=> c_0 * b_m >= s_0 * psi0!
#   Exact rational ratio:
#     f(x0) = psi0 + 1/2
#     f(x1) = psi0 + 1/2 - gamma + 1/2 * dist((-gamma, 0), P)^2!

def rational_pyth_cos_ge(target_cos):
    """Find a rational Pythagorean pair (c, s) with c^2 + s^2 = 1, c >= target_cos, s > 0,
    using t = (1 - c)/(s) rational: c = (1 - t^2)/(1 + t^2), s = 2t/(1 + t^2)."""
    # We need (1 - t^2)/(1 + t^2) >= target_cos <=> t^2 <= (1 - target_cos)/(1 + target_cos)
    t_max = math.sqrt(max(0.0, (1.0 - target_cos) / (1.0 + target_cos)))
    # Choose a nice rational t slightly <= t_max (e.g. denominator 200)
    denom = 200
    num = int(math.floor(t_max * denom))
    if num <= 0:
        num = 1
        denom = max(2, int(math.ceil(1.0 / t_max)))
    t = Fraction(num, denom)
    c = (1 - t*t) / (1 + t*t)
    s = (2*t) / (1 + t*t)
    return c, s

def build_cvx_pyth_polygon(q_frac, gam_frac, L_frac, m_steps=25):
    qt = q_frac / (1 - q_frac)
    psi0 = qt * L_frac * L_frac / 2
    assert 2 * qt * psi0 <= 1
    # Walk from p_0 = (0, 0) to x = -psi0 in m_steps steps of arc-like parameter
    # At step k, current a_k has required cos^2 >= 2 * qt * (psi0 + a_k).
    # We want to reach a_m = -psi0!
    # Pick x_k = -psi0 * (1 - (1 - k/m)^2) (matches exact x(s) = -qt/2*(L^2 - (L-s)^2)!)
    pts = [ (Fraction(0), Fraction(0)) ]
    prev_slope = Fraction(-1)
    for k in range(m_steps):
        ak = pts[-1][0]
        ak_next = -psi0 * (1 - Fraction(m_steps - (k + 1), m_steps)**2)
        dx = ak_next - ak # < 0
        # Need c_k^2 >= 2 * qt * (psi0 + ak)
        req_c2 = 2 * qt * (psi0 + ak)
        req_c = math.sqrt(float(req_c2))
        c_k, s_k = rational_pyth_cos_ge(req_c)
        assert c_k * c_k >= req_c2
        slope = s_k / c_k
        assert slope > prev_slope, f"Not convex at k={k}: {slope} <= {prev_slope}"
        prev_slope = slope
        dy = (-dx) * slope
        pts.append((ak_next, pts[-1][1] + dy))
    # Verify ALL conditions in exact Fraction!
    assert pts[-1][0] == -psi0
    bm = pts[-1][1]
    # Check vertex 0 condition: c0*bm >= s0*psi0
    dx0 = pts[1][0] - pts[0][0]
    dy0 = pts[1][1] - pts[0][1]
    # v0 = (dx0^2 / L0^2, dx0*dy0 / L0^2), n_chord = (bm, psi0)
    assert dx0*dx0*bm + dx0*dy0*psi0 >= 0
    # Compute exact rational dist^2 from (-gamma, 0) to polygon P
    qx, qy = -gam_frac, Fraction(0)
    min_d2 = None
    for k in range(len(pts)):
        p1 = pts[k]
        p2 = pts[(k + 1) % len(pts)]
        ex, ey = p2[0] - p1[0], p2[1] - p1[1]
        e2 = ex*ex + ey*ey
        t = ((qx - p1[0])*ex + (qy - p1[1])*ey) / e2
        t = max(Fraction(0), min(Fraction(1), t))
        px, py = p1[0] + t*ex, p1[1] + t*ey
        d2 = (qx - px)**2 + (qy - py)**2
        if min_d2 is None or d2 < min_d2:
            min_d2 = d2
    f0 = psi0 + Fraction(1, 2)
    f1 = psi0 + Fraction(1, 2) - gam_frac + min_d2 / 2
    ratio = f1 / f0
    return ratio, pts

print("\n=== PART 2: Exact Rational Pythagorean-Arc Convex Polygons ===")
for name, qf, gf, Lf, m in [
    ("4/3, 1/2", Fraction(1,2), Fraction(4,3), Fraction(97, 100), 24),
    ("8/5, 1/4", Fraction(1,4), Fraction(8,5), Fraction(274, 100), 24),
    ("6/5, 1/2", Fraction(1,2), Fraction(6,5), Fraction(99, 100), 24),
]:
    r, pts = build_cvx_pyth_polygon(qf, gf, Lf, m)
    print(f"  CVX Pyth ({name}, m={m}): exact ratio = {float(r):.10f} (num bits={r.numerator.bit_length()})")

# ==============================================================================
# PART 3: Exact Rational NONCONVEX Polygon Witness
# ==============================================================================
# psi(y) = A - 0.25*||y - 2e1||^2 + iota_P(y), where A = 0.25 * ||p_m - 2e1||^2.
# We trace z_bar_NCVX(s) with a small safety margin (slightly LARGER R or slightly SMALLER A_eff),
# round vertices to clean rationals, and verify EVERY EXACT RATIONAL CONDITION:
#   1) Strict convexity of polygon P (cross products all same sign)
#   2) max_{k} ||p_k - 2e1||^2 = ||p_m - 2e1||^2 = 4*A
#   3) Interior PL: dist(2e1, P)^2 >= 8*qt*A / (1 + 2*qt)
#   4) Edge PL: for EVERY edge (including chord!), exact quadratic min Q_k(t_k*) >= 0
#   5) Vertex PL: for EVERY vertex p_k, exact 2-var cone QP min >= 2*qt*psi(p_k)
#   6) Exact rational ratio f(x1)/f(x0)!

def verify_ncvx_polygon_exact(pts, q_frac, gam_frac):
    """100% pure-Fraction verifier for nonconvex Moreau polygon P."""
    qt = q_frac / (1 - q_frac)
    m = len(pts) - 1
    assert pts[0] == (Fraction(0), Fraction(0))
    # 1) Check convexity (clockwise order: cross(e_k, e_{k+1}) < 0)
    # Wait: p_0=(0,0), p_1=(-a, +b), curving clockwise -> cross(p1-p0, p2-p1) < 0!
    for k in range(len(pts)):
        p0 = pts[k]
        p1 = pts[(k + 1) % len(pts)]
        p2 = pts[(k + 2) % len(pts)]
        cr = (p1[0] - p0[0])*(p2[1] - p1[1]) - (p1[1] - p0[1])*(p2[0] - p1[0])
        if cr >= 0:
            return False, f"non-convex at vertex {(k+1)%len(pts)}: cross={float(cr)}"
    # 2) Compute A = max_k ||p_k - 2e1||^2 / 4
    R2s = [((p[0] - 2)**2 + p[1]**2) for p in pts]
    R2_max = max(R2s)
    A = R2_max / 4
    # 3) Interior PL: min_{y in P} ||y - 2e1||^2 >= 8*qt*A / (1 + 2*qt)
    # Compute exact dist^2 from (2, 0) to boundary of P (and check (2,0) not in P: e.g. all x <= 0 or cross check)
    # Check (2,0) is strictly outside P via edge normals!
    min_R2 = None
    out_normals = []
    for k in range(len(pts)):
        p1 = pts[k]
        p2 = pts[(k + 1) % len(pts)]
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        # Clockwise polygon => outward normal is (-dy, dx)!
        # Check with interior point (e.g. centroid):
        nx, ny = -dy, dx
        out_normals.append((nx, ny))
        # dist^2 from (2,0) to segment [p1, p2]
        e2 = dx*dx + dy*dy
        t = ((2 - p1[0])*dx + (0 - p1[1])*dy) / e2
        t = max(Fraction(0), min(Fraction(1), t))
        px, py = p1[0] + t*dx, p1[1] + t*dy
        d2 = (2 - px)**2 + py**2
        if min_R2 is None or d2 < min_R2:
            min_R2 = d2
    # Check (2, 0) is strictly outside at least one edge (i.e. < (2,0) - p1, n_out > > 0 for some edge)
    assert any((2 - pts[k][0])*out_normals[k][0] + (0 - pts[k][1])*out_normals[k][1] > 0 for k in range(len(pts)))
    req_R2 = 8 * qt * A / (1 + 2 * qt)
    if min_R2 < req_R2:
        return False, f"interior PL fail: min_R2={float(min_R2)} < req={float(req_R2)}"
    # 4) Edge PL on every edge k
    for k in range(len(pts)):
        p1 = pts[k]
        p2 = pts[(k + 1) % len(pts)]
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        L2 = dx*dx + dy*dy
        nx, ny = out_normals[k]
        # g(y) = -0.5*(y - 2e1). Check <g(p1), n> and <g(p2), n>
        gn1 = (-Fraction(1,2)*(p1[0]-2))*nx + (-Fraction(1,2)*p1[1])*ny
        gn2 = (-Fraction(1,2)*(p2[0]-2))*nx + (-Fraction(1,2)*p2[1])*ny
        if gn1 >= 0 and gn2 >= 0:
            continue # adding lambda*n only increases ||g||^2 >= 2*qt*psi by interior PL!
        # Otherwise check tangential quadratic Q_k(t) on t in [0, 1]:
        # g(p1 + t*d) . d = -0.5 * ((p1 - 2e1) . d + t * L2) = u0 + u1 * t
        u0 = -Fraction(1,2)*((p1[0] - 2)*dx + p1[1]*dy)
        u1 = -Fraction(1,2)*L2
        # ||v_tan(t)||^2 = (u0 + u1*t)^2 / L2
        # 2*qt*psi(y(t)) = 2*qt*A - (qt/2) * (||p1-2e1||^2 + 2*t*(p1-2e1).d + t^2*L2)
        r0_2 = (p1[0] - 2)**2 + p1[1]**2
        r0d = (p1[0] - 2)*dx + p1[1]*dy
        # Q(t) = alpha*t^2 + beta*t + gamma_c
        alpha = u1*u1 / L2 + (qt / 2) * L2
        beta = 2 * u0 * u1 / L2 + qt * r0d
        gamma_c = u0*u0 / L2 - 2 * qt * A + (qt / 2) * r0_2
        assert alpha > 0
        t_star = max(Fraction(0), min(Fraction(1), -beta / (2 * alpha)))
        Q_min = alpha * t_star**2 + beta * t_star + gamma_c
        if Q_min < 0:
            return False, f"edge {k} PL fail: Q_min={float(Q_min)} at t*={float(t_star)}"
    # 5) Vertex PL on every vertex k
    for k in range(len(pts)):
        pk = pts[k]
        psi_k = A - ((pk[0] - 2)**2 + pk[1]**2) / 4
        if psi_k == 0:
            continue
        gx, gy = -Fraction(1,2)*(pk[0] - 2), -Fraction(1,2)*pk[1]
        n1 = out_normals[(k - 1) % len(pts)]
        n2 = out_normals[k]
        # Exact 2-var QP min_{a,b >= 0} ||g + a*n1 + b*n2||^2
        # Check KKT candidates:
        candidates = []
        # (a) a=0, b=0
        candidates.append(gx*gx + gy*gy)
        # (b) b=0, a = max(0, -<g,n1>/||n1||^2)
        n1_2 = n1[0]**2 + n1[1]**2
        a1 = max(Fraction(0), -(gx*n1[0] + gy*n1[1]) / n1_2)
        vx, vy = gx + a1*n1[0], gy + a1*n1[1]
        candidates.append(vx*vx + vy*vy)
        # (c) a=0, b = max(0, -<g,n2>/||n2||^2)
        n2_2 = n2[0]**2 + n2[1]**2
        b2 = max(Fraction(0), -(gx*n2[0] + gy*n2[1]) / n2_2)
        vx, vy = gx + b2*n2[0], gy + b2*n2[1]
        candidates.append(vx*vx + vy*vy)
        # (d) interior: g + a*n1 + b*n2 = 0 (2x2 linear system)
        det = n1[0]*n2[1] - n1[1]*n2[0]
        if det != 0:
            a_int = (-gx*n2[1] + gy*n2[0]) / det
            b_int = (n1[0]*(-gy) - n1[1]*(-gx)) / det
            if a_int >= 0 and b_int >= 0:
                candidates.append(Fraction(0))
        v2_min = min(candidates)
        if v2_min < 2 * qt * psi_k:
            return False, f"vertex {k} PL fail: v2_min={float(v2_min)} < 2*qt*psi={float(2*qt*psi_k)}"
    # 6) Compute exact rational f(x1)/f(x0)
    cx, cy = -2 * gam_frac, Fraction(0)
    min_d2 = None
    for k in range(len(pts)):
        p1 = pts[k]
        p2 = pts[(k + 1) % len(pts)]
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        e2 = dx*dx + dy*dy
        t = ((cx - p1[0])*dx + (cy - p1[1])*dy) / e2
        t = max(Fraction(0), min(Fraction(1), t))
        px, py = p1[0] + t*dx, p1[1] + t*dy
        d2 = (cx - px)**2 + (cy - py)**2
        if min_d2 is None or d2 < min_d2:
            min_d2 = d2
    f0 = A - Fraction(1, 2)
    f1 = A - 1 + (gam_frac - 1)**2 / 2 - gam_frac**2 + min_d2 / 4
    return True, f1 / f0

def build_ncvx_polygon(q_frac, gam_frac, L_val, m_steps=28, q_safety=1.003, denom=10000):
    """Build a rational polygon following z_bar_NCVX at slightly larger qt_eff = q_safety * qt
    so every rationalized edge has a strict PL safety margin!"""
    q_eff = float(q_frac)
    qt = q_eff / (1.0 - q_eff)
    # Wait: if we construct z_bar using qt_build = qt * q_safety (so R' is slightly LARGER -> steeper radial increase ->
    # tangential projection <grad psi, T>^2 is STRICTLY LARGER than 2*qt*psi!!):
    qt_b = qt * q_safety
    L = float(L_val)
    if qt_b * L >= 0.999:
        L = 0.995 / qt_b
    q_b = qt_b / (1.0 + qt_b)
    A_b = 1.0 + 0.5 * qt_b * L * L
    aq = 2.0 * q_b / (1.0 + q_b)
    c_b = math.sqrt(qt_b * (qt_b + 0.5) / A_b)
    def F_b(tau):
        ct = min(1.0, c_b * tau)
        return math.asin(ct) / math.sqrt(aq) - math.atan2(math.sqrt(aq)*ct, math.sqrt(max(0.0, 1.0 - ct*ct)))
    FL = F_b(L)
    pts = [(Fraction(0), Fraction(0))]
    # Sample along [0, L] (Wait: stop before x > 0 so interior PL is guaranteed!)
    for k in range(1, m_steps + 1):
        # Slightly denser near s=0 where curvature is larger: s = L * (k/m)^1.2
        s = L * (k / m_steps)**1.15
        tau = L - s
        r = 2.0 * math.sqrt(A_b - 0.5 * qt_b * tau * tau)
        th = FL - F_b(tau)
        zx = 2.0 - r * math.cos(th)
        zy = r * math.sin(th)
        px = Fraction(int(round(zx * denom)), denom)
        py = Fraction(int(round(zy * denom)), denom)
        pts.append((px, py))
    ok, res = verify_ncvx_polygon_exact(pts, q_frac, gam_frac)
    return ok, res, pts

print("\n=== PART 3: Exact Rational NONCONVEX Polygons ===")
for name, qf, gf, Lv, m, qs in [
    ("4/3, 1/2", Fraction(1,2), Fraction(4,3), 0.96, 30, 1.015),
    ("8/5, 1/4", Fraction(1,4), Fraction(8,5), 2.75, 36, 1.015),
    ("7/5, 1/2", Fraction(1,2), Fraction(7,5), 0.87, 30, 1.015),
    ("71/50, 1/2", Fraction(1,2), Fraction(71,50), 0.80, 30, 1.015),
    ("6/5, 1/2", Fraction(1,2), Fraction(6,5), 0.96, 30, 1.015),
]:
    ok, res, pts = build_ncvx_polygon(qf, gf, Lv, m, qs, denom=10000)
    print(f"  NCVX Poly ({name}): ok={ok}, res={float(res) if ok else res}")

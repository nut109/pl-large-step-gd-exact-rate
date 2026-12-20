from fractions import Fraction
import math

# ==============================================================================
# 1. Exact Rational Pythagorean-Arc Convex Polygons (CVX)
# ==============================================================================
def rational_pyth_cos_ge(target_cos, denom=2000):
    t_max = math.sqrt(max(0.0, (1.0 - target_cos) / (1.0 + target_cos)))
    num = int(math.floor(t_max * denom))
    if num <= 0:
        num = 1
        denom = max(2, int(math.ceil(1.0 / t_max)))
    t = Fraction(num, denom)
    c = (1 - t*t) / (1 + t*t)
    s = (2*t) / (1 + t*t)
    return c, s

def build_cvx_pyth_polygon(q_frac, gam_frac, L_frac, m_steps=64, denom=4000):
    qt = q_frac / (1 - q_frac)
    psi0 = qt * L_frac * L_frac / 2
    assert 2 * qt * psi0 <= 1
    pts = [(Fraction(0), Fraction(0))]
    prev_slope = Fraction(-1)
    for k in range(m_steps):
        ak = pts[-1][0]
        ak_next = -psi0 * (1 - Fraction(m_steps - (k + 1), m_steps)**2)
        dx = ak_next - ak
        req_c2 = 2 * qt * (psi0 + ak)
        req_c = math.sqrt(float(req_c2))
        c_k, s_k = rational_pyth_cos_ge(req_c, denom=denom)
        assert c_k * c_k >= req_c2
        slope = s_k / c_k
        assert slope > prev_slope, f"Not convex at k={k}"
        prev_slope = slope
        dy = (-dx) * slope
        pts.append((ak_next, pts[-1][1] + dy))
    assert pts[-1][0] == -psi0
    bm = pts[-1][1]
    dx0 = pts[1][0] - pts[0][0]
    dy0 = pts[1][1] - pts[0][1]
    assert dx0*dx0*bm + dx0*dy0*psi0 >= 0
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
    return f1 / f0, pts

print("=== 1. CVX Pythagorean-Arc Polygons ===")
for name, qf, gf, Lf, m in [
    ("4/3, 1/2", Fraction(1,2), Fraction(4,3), Fraction(97, 100), 60),
    ("8/5, 1/4", Fraction(1,4), Fraction(8,5), Fraction(274, 100), 60),
]:
    r, pts = build_cvx_pyth_polygon(qf, gf, Lf, m_steps=m, denom=2000)
    print(f"  CVX Pyth ({name}, m={m}): exact = {float(r):.10f}")

# ==============================================================================
# 2. Exact Rational NONCONVEX Forward-Euler (Circumscribed) Polygons
# ==============================================================================
def verify_ncvx_polygon_exact(pts, q_frac, gam_frac):
    qt = q_frac / (1 - q_frac)
    assert pts[0] == (Fraction(0), Fraction(0))
    for k in range(len(pts)):
        p0 = pts[k]
        p1 = pts[(k + 1) % len(pts)]
        p2 = pts[(k + 2) % len(pts)]
        cr = (p1[0] - p0[0])*(p2[1] - p1[1]) - (p1[1] - p0[1])*(p2[0] - p1[0])
        if cr >= 0:
            return False, f"non-convex at vertex {(k+1)%len(pts)}: cross={float(cr)}"
    R2s = [((p[0] - 2)**2 + p[1]**2) for p in pts]
    R2_max = max(R2s)
    A = R2_max / 4
    min_R2 = None
    out_normals = []
    for k in range(len(pts)):
        p1 = pts[k]
        p2 = pts[(k + 1) % len(pts)]
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        nx, ny = -dy, dx
        out_normals.append((nx, ny))
        e2 = dx*dx + dy*dy
        t = ((2 - p1[0])*dx + (0 - p1[1])*dy) / e2
        t = max(Fraction(0), min(Fraction(1), t))
        px, py = p1[0] + t*dx, p1[1] + t*dy
        d2 = (2 - px)**2 + py**2
        if min_R2 is None or d2 < min_R2:
            min_R2 = d2
    assert any((2 - pts[k][0])*out_normals[k][0] + (0 - pts[k][1])*out_normals[k][1] > 0 for k in range(len(pts)))
    req_R2 = 8 * qt * A / (1 + 2 * qt)
    if min_R2 < req_R2:
        return False, f"interior PL fail: min_R2={float(min_R2)} < req={float(req_R2)}"
    for k in range(len(pts)):
        p1 = pts[k]
        p2 = pts[(k + 1) % len(pts)]
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        L2 = dx*dx + dy*dy
        nx, ny = out_normals[k]
        gn1 = (-Fraction(1,2)*(p1[0]-2))*nx + (-Fraction(1,2)*p1[1])*ny
        gn2 = (-Fraction(1,2)*(p2[0]-2))*nx + (-Fraction(1,2)*p2[1])*ny
        if gn1 >= 0 and gn2 >= 0:
            continue
        u0 = -Fraction(1,2)*((p1[0] - 2)*dx + p1[1]*dy)
        u1 = -Fraction(1,2)*L2
        r0_2 = (p1[0] - 2)**2 + p1[1]**2
        r0d = (p1[0] - 2)*dx + p1[1]*dy
        alpha = u1*u1 / L2 + (qt / 2) * L2
        beta = 2 * u0 * u1 / L2 + qt * r0d
        gamma_c = u0*u0 / L2 - 2 * qt * A + (qt / 2) * r0_2
        assert alpha > 0
        t_star = max(Fraction(0), min(Fraction(1), -beta / (2 * alpha)))
        Q_min = alpha * t_star**2 + beta * t_star + gamma_c
        if Q_min < 0:
            return False, f"edge {k} PL fail: Q_min={float(Q_min)} at t*={float(t_star)}"
    for k in range(len(pts)):
        pk = pts[k]
        psi_k = A - ((pk[0] - 2)**2 + pk[1]**2) / 4
        if psi_k == 0:
            continue
        gx, gy = -Fraction(1,2)*(pk[0] - 2), -Fraction(1,2)*pk[1]
        n1 = out_normals[(k - 1) % len(pts)]
        n2 = out_normals[k]
        candidates = [gx*gx + gy*gy]
        n1_2 = n1[0]**2 + n1[1]**2
        a1 = max(Fraction(0), -(gx*n1[0] + gy*n1[1]) / n1_2)
        candidates.append((gx + a1*n1[0])**2 + (gy + a1*n1[1])**2)
        n2_2 = n2[0]**2 + n2[1]**2
        b2 = max(Fraction(0), -(gx*n2[0] + gy*n2[1]) / n2_2)
        candidates.append((gx + b2*n2[0])**2 + (gy + b2*n2[1])**2)
        det = n1[0]*n2[1] - n1[1]*n2[0]
        if det != 0:
            a_int = (-gx*n2[1] + gy*n2[0]) / det
            b_int = (n1[0]*(-gy) - n1[1]*(-gx)) / det
            if a_int >= 0 and b_int >= 0:
                candidates.append(Fraction(0))
        if min(candidates) < 2 * qt * psi_k:
            return False, f"vertex {k} PL fail"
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

def build_ncvx_forward_polygon(q_frac, gam_frac, A_target_frac, m_steps=40, ds_scale=1.0, denom=10000):
    """Build a circumscribed rational polygon step-by-step from (0,0) until ||p - 2e1||^2 >= 4*A_target!
    At current point p = (x, y) with R^2 = (x-2)^2 + y^2 < 4*A_target:
    Required radial unit component of step direction T:
      <(p - 2e1)/R, T> >= sqrt(2*qt*(A_target - R^2/4)) / (R/2) = 2*sqrt(2*qt*(A_target - R^2/4)) / R!
    Pick unit vector T turning clockwise from radial vector u_r = (p - 2e1)/R by angle beta
    with cos(beta) slightly > req_cos, step by ds, round to clean rational!
    Final step hits R^2 <= 4*A_target (actually sets A = R_m^2 / 4 automatically, so we check with final A!)."""
    qt = float(q_frac / (1 - q_frac))
    A_t = float(A_target_frac)
    L_approx = math.sqrt(2.0 * (A_t - 1.0) / qt)
    ds = (L_approx / m_steps) * ds_scale
    pts = [(Fraction(0), Fraction(0))]
    for k in range(m_steps * 2):
        px, py = float(pts[-1][0]), float(pts[-1][1])
        rx, ry = px - 2.0, py
        R2 = rx*rx + ry*ry
        if R2 >= 4.0 * A_t:
            break
        R = math.sqrt(R2)
        psi_rem = A_t - R2 / 4.0
        # Need (<-(p-2e1)/2, T>)^2 >= 2*qt*psi_rem <=> (<u_r, T>)^2 >= 8*qt*psi_rem / R2
        req_cos = math.sqrt(max(0.0, 8.0 * qt * psi_rem / R2))
        # Add tiny safety margin so rounding preserves PL!
        cos_b = min(0.999999, req_cos + 0.0008)
        sin_b = math.sqrt(max(0.0, 1.0 - cos_b*cos_b))
        # u_r = (rx/R, ry/R) points outward from (2,0) (initially (-1, 0)).
        # Turning clockwise around (2,0) means tangential direction u_th = (-ry/R, rx/R)??
        # Wait: at (0,0), u_r = (-1, 0), we want u_th = (0, +1) = (ry/R, -rx/R)!
        urx, ury = rx / R, ry / R
        utx, uty = ury, -urx # at (-1,0) -> (0, +1)!
        tx = cos_b * urx + sin_b * utx
        ty = cos_b * ury + sin_b * uty
        # Limit step so last step doesn't wildly overshoot 4*A_t!
        # d(R^2)/ds = 2 * R * cos_b
        step_ds = ds
        if R2 + 2.0 * R * cos_b * step_ds + step_ds**2 > 4.0 * A_t:
            # Solve R2 + 2*R*cos_b*h + h^2 = 4*A_t for h > 0
            disc = (2*R*cos_b)**2 + 4*(4*A_t - R2)
            step_ds = (-2*R*cos_b + math.sqrt(disc)) / 2.0
            nx = Fraction(int(round((px + step_ds * tx) * denom)), denom)
            ny = Fraction(int(round((py + step_ds * ty) * denom)), denom)
            # Ensure final R_m^2 <= 4*A_t (or just accept whatever A = R_m^2/4 is, wait: if R_m^2 > 4*A_t slightly, earlier steps used A_t < A so PL could fail! So nudge inward slightly so R_m^2 <= 4*A_t!)
            while float((nx - 2)**2 + ny**2) > 4.0 * A_t:
                step_ds *= 0.999
                nx = Fraction(int(round((px + step_ds * tx) * denom)), denom)
                ny = Fraction(int(round((py + step_ds * ty) * denom)), denom)
            pts.append((nx, ny))
            break
        nx = Fraction(int(round((px + step_ds * tx) * denom)), denom)
        ny = Fraction(int(round((py + step_ds * ty) * denom)), denom)
        pts.append((nx, ny))
    ok, res = verify_ncvx_polygon_exact(pts, q_frac, gam_frac)
    return ok, res, pts

print("\n=== 2. NCVX Forward-Euler Rational Polygons ===")
for name, qf, gf, L_val, m in [
    ("4/3, 1/2", Fraction(1,2), Fraction(4,3), 0.977, 45),
    ("8/5, 1/4", Fraction(1,4), Fraction(8,5), 2.775, 55),
    ("7/5, 1/2", Fraction(1,2), Fraction(7,5), 0.876, 45),
    ("71/50, 1/2", Fraction(1,2), Fraction(71,50), 0.799, 45),
    ("71/50, 1/2 (fine)", Fraction(1,2), Fraction(71,50), 0.799005, 160),
    ("6/5, 1/2", Fraction(1,2), Fraction(6,5), 0.985, 45),
]:
    qt_f = float(qf / (1 - qf))
    A_t = Fraction(int(round((1.0 + 0.5*qt_f*L_val**2) * 100000)), 100000)
    ok, res, pts = build_ncvx_forward_polygon(qf, gf, A_t, m_steps=m, denom=100000 if m > 100 else 10000)
    print(f"  NCVX Fwd ({name}, npts={len(pts)}): ok={ok}, res={float(res) if ok else res}")

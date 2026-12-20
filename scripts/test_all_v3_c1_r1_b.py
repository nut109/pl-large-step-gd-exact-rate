from fractions import Fraction
import math

# ==============================================================================
# 1. Exact Rational Pythagorean-Arc Convex Polygons (CVX)
#    Targets: (1/2, 4/3) > 0.160 ; (1/4, 8/5) > 0.409
# ==============================================================================
def rational_pyth_cos_ge(target_cos, denom=20000):
    t_max = math.sqrt(max(0.0, (1.0 - target_cos) / (1.0 + target_cos)))
    num = int(math.floor(t_max * denom))
    if num <= 0:
        num = 1
        denom = max(2, int(math.ceil(1.0 / t_max)))
    t = Fraction(num, denom)
    c = (1 - t*t) / (1 + t*t)
    s = (2*t) / (1 + t*t)
    return c, s

def verify_cvx_polygon_exact(pts, q_frac, gam_frac):
    qt = q_frac / (1 - q_frac)
    assert pts[0] == (Fraction(0), Fraction(0))
    # Verify strict convexity (clockwise: cross(p_{k+1}-p_k, p_{k+2}-p_{k+1}) < 0)
    for k in range(len(pts)):
        p0, p1, p2 = pts[k], pts[(k+1)%len(pts)], pts[(k+2)%len(pts)]
        cr = (p1[0]-p0[0])*(p2[1]-p1[1]) - (p1[1]-p0[1])*(p2[0]-p1[0])
        assert cr < 0, f"non-convex at {k}"
    # psi0 = -min_k x_k = -pts[-1][0]
    psi0 = -pts[-1][0]
    assert all(p[0] >= -psi0 for p in pts)
    assert all(p[0] <= 0 for p in pts)
    # Interior PL: 2*qt*psi0 <= 1
    assert 2 * qt * psi0 <= 1
    # Edge PL for all edges:
    for k in range(len(pts)):
        p1, p2 = pts[k], pts[(k+1)%len(pts)]
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        nx, ny = -dy, dx # outward normal for clockwise polygon
        if nx >= 0: # <e1, n_out> >= 0 -> automatically PL!
            continue
        L2 = dx*dx + dy*dy
        max_x = max(p1[0], p2[0])
        assert dx*dx >= 2 * qt * (psi0 + max_x) * L2, f"edge {k} PL fail"
    # Vertex PL for all vertices:
    out_normals = [(-(pts[(k+1)%len(pts)][1]-pts[k][1]), pts[(k+1)%len(pts)][0]-pts[k][0]) for k in range(len(pts))]
    for k in range(len(pts)):
        pk = pts[k]
        psi_k = psi0 + pk[0]
        if psi_k == 0:
            continue
        n1 = out_normals[(k-1)%len(pts)]
        n2 = out_normals[k]
        gx, gy = Fraction(1), Fraction(0)
        cands = [Fraction(1)]
        a1 = max(Fraction(0), -(gx*n1[0] + gy*n1[1]) / (n1[0]**2 + n1[1]**2))
        cands.append((gx + a1*n1[0])**2 + (gy + a1*n1[1])**2)
        b2 = max(Fraction(0), -(gx*n2[0] + gy*n2[1]) / (n2[0]**2 + n2[1]**2))
        cands.append((gx + b2*n2[0])**2 + (gy + b2*n2[1])**2)
        det = n1[0]*n2[1] - n1[1]*n2[0]
        if det != 0:
            ai = (-gx*n2[1] + gy*n2[0]) / det
            bi = (n1[0]*(-gy) - n1[1]*(-gx)) / det
            if ai >= 0 and bi >= 0:
                cands.append(Fraction(0))
        assert min(cands) >= 2 * qt * psi_k, f"vertex {k} PL fail"
    # Exact rational ratio:
    qx, qy = -gam_frac, Fraction(0)
    min_d2 = None
    for k in range(len(pts)):
        p1, p2 = pts[k], pts[(k+1)%len(pts)]
        ex, ey = p2[0] - p1[0], p2[1] - p1[1]
        e2 = ex*ex + ey*ey
        t = max(Fraction(0), min(Fraction(1), ((qx-p1[0])*ex + (qy-p1[1])*ey)/e2))
        d2 = (qx - (p1[0]+t*ex))**2 + (qy - (p1[1]+t*ey))**2
        if min_d2 is None or d2 < min_d2:
            min_d2 = d2
    f0 = psi0 + Fraction(1, 2)
    f1 = psi0 + Fraction(1, 2) - gam_frac + min_d2 / 2
    return f1 / f0

def build_cvx_pyth_polygon(q_frac, gam_frac, L_frac, m_steps=40, denom=5000):
    qt = q_frac / (1 - q_frac)
    psi0 = qt * L_frac * L_frac / 2
    assert 2 * qt * psi0 <= 1
    # Use non-uniform grid clustered near s=0 where sin(alpha) changes rapidly!
    # s_k / L = (k / m)^1.5 -> x_k = -psi0 * (1 - (1 - (k/m)^1.5)^2)
    pts = [(Fraction(0), Fraction(0))]
    prev_slope = Fraction(-1)
    # Build grid of rational u_k = 1 - s_k/L decreasing from 1 to 0
    us = [Fraction(1)]
    for k in range(1, m_steps + 1):
        # Simple rational non-uniform spacing: u_k = (1 - k/m) except split first intervals
        # Even simpler: u_k = 1 - (k/m)^2? No, near s=0 we want small steps in s => u_k = 1 - (k/m)^2!
        # Let's check: when k=1, s_1/L = 1/m^2 (very fine near s=0!), when k=m, s_m/L = 1!
        u_k = 1 - Fraction(k, m_steps)**2
        us.append(u_k)
    for k in range(m_steps):
        ak = pts[-1][0]
        ak_next = -psi0 * (1 - us[k+1]**2)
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
    r = verify_cvx_polygon_exact(pts, q_frac, gam_frac)
    return r, pts

print("=== 1. CVX Pythagorean-Arc Polygons (clustered near s=0) ===")
for name, qf, gf, Lf, m in [
    ("4/3, 1/2", Fraction(1,2), Fraction(4,3), Fraction(967, 1000), 40),
    ("8/5, 1/4", Fraction(1,4), Fraction(8,5), Fraction(2739, 1000), 40),
]:
    r, pts = build_cvx_pyth_polygon(qf, gf, Lf, m_steps=m, denom=5000)
    print(f"  CVX Pyth ({name}, m={m}): exact = {float(r):.10f} (num_bits={r.numerator.bit_length()})")

# ==============================================================================
# 2. Exact Rational NONCONVEX Forward-Euler Polygons (EXACT direction check!)
# ==============================================================================
def verify_ncvx_polygon_exact(pts, q_frac, gam_frac):
    qt = q_frac / (1 - q_frac)
    assert pts[0] == (Fraction(0), Fraction(0))
    for k in range(len(pts)):
        p0, p1, p2 = pts[k], pts[(k+1)%len(pts)], pts[(k+2)%len(pts)]
        cr = (p1[0]-p0[0])*(p2[1]-p1[1]) - (p1[1]-p0[1])*(p2[0]-p1[0])
        if cr >= 0:
            return False, f"non-convex at {(k+1)%len(pts)}: cross={float(cr)}"
    R2s = [((p[0]-2)**2 + p[1]**2) for p in pts]
    A = max(R2s) / 4
    min_R2 = None
    out_normals = []
    for k in range(len(pts)):
        p1, p2 = pts[k], pts[(k+1)%len(pts)]
        dx, dy = p2[0]-p1[0], p2[1]-p1[1]
        out_normals.append((-dy, dx))
        e2 = dx*dx + dy*dy
        t = max(Fraction(0), min(Fraction(1), ((2-p1[0])*dx + (-p1[1])*dy)/e2))
        d2 = (2 - (p1[0]+t*dx))**2 + (p1[1]+t*dy)**2
        if min_R2 is None or d2 < min_R2:
            min_R2 = d2
    assert any((2-pts[k][0])*out_normals[k][0] + (-pts[k][1])*out_normals[k][1] > 0 for k in range(len(pts)))
    if min_R2 < 8 * qt * A / (1 + 2 * qt):
        return False, f"interior PL fail: {float(min_R2)} < {float(8*qt*A/(1+2*qt))}"
    for k in range(len(pts)):
        p1, p2 = pts[k], pts[(k+1)%len(pts)]
        dx, dy = p2[0]-p1[0], p2[1]-p1[1]
        L2 = dx*dx + dy*dy
        nx, ny = out_normals[k]
        gn1 = (-Fraction(1,2)*(p1[0]-2))*nx + (-Fraction(1,2)*p1[1])*ny
        gn2 = (-Fraction(1,2)*(p2[0]-2))*nx + (-Fraction(1,2)*p2[1])*ny
        if gn1 >= 0 and gn2 >= 0:
            continue
        u0 = -Fraction(1,2)*((p1[0]-2)*dx + p1[1]*dy)
        u1 = -Fraction(1,2)*L2
        r0_2 = (p1[0]-2)**2 + p1[1]**2
        r0d = (p1[0]-2)*dx + p1[1]*dy
        alpha = u1*u1 / L2 + (qt / 2) * L2
        beta = 2 * u0 * u1 / L2 + qt * r0d
        gamma_c = u0*u0 / L2 - 2 * qt * A + (qt / 2) * r0_2
        t_star = max(Fraction(0), min(Fraction(1), -beta / (2 * alpha)))
        Q_min = alpha * t_star**2 + beta * t_star + gamma_c
        if Q_min < 0:
            return False, f"edge {k} PL fail: Q_min={float(Q_min)} at t*={float(t_star)}"
    for k in range(len(pts)):
        pk = pts[k]
        psi_k = A - ((pk[0]-2)**2 + pk[1]**2)/4
        if psi_k == 0:
            continue
        gx, gy = -Fraction(1,2)*(pk[0]-2), -Fraction(1,2)*pk[1]
        n1 = out_normals[(k-1)%len(pts)]
        n2 = out_normals[k]
        cands = [gx*gx + gy*gy]
        a1 = max(Fraction(0), -(gx*n1[0]+gy*n1[1])/(n1[0]**2+n1[1]**2))
        cands.append((gx+a1*n1[0])**2 + (gy+a1*n1[1])**2)
        b2 = max(Fraction(0), -(gx*n2[0]+gy*n2[1])/(n2[0]**2+n2[1]**2))
        cands.append((gx+b2*n2[0])**2 + (gy+b2*n2[1])**2)
        det = n1[0]*n2[1] - n1[1]*n2[0]
        if det != 0:
            ai = (-gx*n2[1] + gy*n2[0]) / det
            bi = (n1[0]*(-gy) - n1[1]*(-gx)) / det
            if ai >= 0 and bi >= 0:
                cands.append(Fraction(0))
        if min(cands) < 2 * qt * psi_k:
            return False, f"vertex {k} PL fail"
    cx, cy = -2 * gam_frac, Fraction(0)
    min_d2 = None
    for k in range(len(pts)):
        p1, p2 = pts[k], pts[(k+1)%len(pts)]
        dx, dy = p2[0]-p1[0], p2[1]-p1[1]
        e2 = dx*dx + dy*dy
        t = max(Fraction(0), min(Fraction(1), ((cx-p1[0])*dx + (cy-p1[1])*dy)/e2))
        d2 = (cx - (p1[0]+t*dx))**2 + (cy - (p1[1]+t*dy))**2
        if min_d2 is None or d2 < min_d2:
            min_d2 = d2
    f0 = A - Fraction(1, 2)
    f1 = A - 1 + (gam_frac - 1)**2 / 2 - gam_frac**2 + min_d2 / 4
    return True, f1 / f0

def build_ncvx_exact_polygon(q_frac, gam_frac, A_target, m_steps=45, dir_denom=5000, margin=1e-4):
    """Build exact rational polygon with guaranteed Q_k(0) >= 0 at EVERY step!"""
    qt = q_frac / (1 - q_frac)
    A_t = A_target
    L_approx = math.sqrt(2.0 * float(A_t - 1) / float(qt))
    pts = [(Fraction(0), Fraction(0))]
    # Non-uniform step sizes: smaller near s=0 where curvature is largest!
    weights = [(k + 1)**0.5 for k in range(m_steps)]
    w_sum = sum(weights)
    step_lengths = [L_approx * w / w_sum for w in weights]
    for k in range(m_steps * 2):
        px, py = pts[-1]
        rx, ry = px - 2, py
        R2 = rx*rx + ry*ry
        if R2 >= 4 * A_t:
            break
        R = math.sqrt(float(R2))
        psi_rem = A_t - R2 / 4
        req_cos = math.sqrt(max(0.0, float(8 * qt * psi_rem / R2)))
        cos_b = min(0.999999, req_cos + margin)
        sin_b = math.sqrt(max(0.0, 1.0 - cos_b*cos_b))
        urx, ury = float(rx) / R, float(ry) / R
        utx, uty = ury, -urx
        tx_f = cos_b * urx + sin_b * utx
        ty_f = cos_b * ury + sin_b * uty
        # Round DIRECTION to rational (dx_d, dy_d) and verify exact PL condition at startpoint!
        # Need: (-(rx*dx + ry*dy)/2)^2 >= 2*qt*psi_rem*(dx^2 + dy^2)
        dx_d = Fraction(int(round(tx_f * dir_denom)), dir_denom)
        dy_d = Fraction(int(round(ty_f * dir_denom)), dir_denom)
        # Ensure exact inequality holds; if not, nudge cos_b upward
        bump = 0
        while True:
            dot = rx*dx_d + ry*dy_d
            L2d = dx_d*dx_d + dy_d*dy_d
            if dot > 0 and dot*dot >= 8 * qt * psi_rem * L2d:
                break
            bump += 1
            cb2 = min(0.9999999, cos_b + bump * 0.0005)
            sb2 = math.sqrt(max(0.0, 1.0 - cb2*cb2))
            dx_d = Fraction(int(round((cb2*urx + sb2*utx) * dir_denom)), dir_denom)
            dy_d = Fraction(int(round((cb2*ury + sb2*uty) * dir_denom)), dir_denom)
        # Choose rational step scalar h so we move along EXACT direction (dx_d, dy_d)!
        # Check if stepping by h overshoots R2 = 4*A_t:
        ds_want = step_lengths[k] if k < len(step_lengths) else step_lengths[-1]
        dnorm = math.sqrt(float(L2d))
        h_f = ds_want / dnorm
        # Check R2(p + h*d) = R2 + 2*h*(rx*dx + ry*dy) + h^2*L2d <= 4*A_t
        h_frac = Fraction(int(round(h_f * 10000)), 10000)
        if h_frac <= 0:
            h_frac = Fraction(1, 10000)
        R2_next = R2 + 2*h_frac*dot + h_frac*h_frac*L2d
        if R2_next >= 4 * A_t:
            # Solve quadratic R2 + 2*dot*h + L2d*h^2 = 4*A_t for positive root h_max
            disc = float(4*dot*dot + 4*L2d*(4*A_t - R2))
            h_max_f = (-2*float(dot) + math.sqrt(disc)) / (2*float(L2d))
            # Floor slightly so R2_next <= 4*A_t STRICTLY (so actual A <= A_t, keeping all earlier PL checks valid!)
            h_frac = Fraction(int(math.floor(h_max_f * 100000)), 100000)
            while R2 + 2*h_frac*dot + h_frac*h_frac*L2d > 4 * A_t:
                h_frac -= Fraction(1, 100000)
            if h_frac > 0:
                pts.append((px + h_frac*dx_d, py + h_frac*dy_d))
            break
        pts.append((px + h_frac*dx_d, py + h_frac*dy_d))
    ok, res = verify_ncvx_polygon_exact(pts, q_frac, gam_frac)
    return ok, res, pts

print("\n=== 2. NCVX Forward-Euler Rational Polygons (EXACT) ===")
for name, qf, gf, L_val, m, dd, mg in [
    ("4/3, 1/2", Fraction(1,2), Fraction(4,3), 0.977, 45, 5000, 2e-4),
    ("8/5, 1/4", Fraction(1,4), Fraction(8,5), 2.775, 55, 5000, 2e-4),
    ("7/5, 1/2", Fraction(1,2), Fraction(7,5), 0.876, 40, 5000, 2e-4),
    ("71/50, 1/2 (compact)", Fraction(1,2), Fraction(71,50), 0.799, 40, 5000, 2e-4),
    ("71/50, 1/2 (ultra-fine > 0.1919430!)", Fraction(1,2), Fraction(71,50), 0.7990055, 400, 2000000, 2e-7),
    ("6/5, 1/2", Fraction(1,2), Fraction(6,5), 0.990, 45, 5000, 2e-4),
]:
    qt_f = float(qf / (1 - qf))
    A_t = Fraction(int(round((1.0 + 0.5*qt_f*L_val**2) * 1000000)), 1000000)
    ok, res, pts = build_ncvx_exact_polygon(qf, gf, A_t, m_steps=m, dir_denom=dd, margin=mg)
    print(f"  NCVX ({name}, npts={len(pts)}): ok={ok}, res={float(res):.12f}" if ok else f"  NCVX ({name}): ok=False, {res}")

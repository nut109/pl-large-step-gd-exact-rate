import math
import numpy as np

# 1) Test SINGLE-ARC DISK convex witness:
# Disk B(C, R) with C = (cx, cy), cx^2 + cy^2 = R^2, cx > 0, cy > 0.
# Set K = conv(arc of circle from (0,0) to (cx - R, cy)) (a circular segment!).
# psi(y) = psi0 + y_x on K, where psi0 = R - cx.
# Conditions:
#   (1) 2*qt*psi0 <= 1  <=>  2*qt*(R - cx) <= 1
#   (2) 1 - cos(theta0) >= 2*qt*R  <=>  1 + cx/R >= 2*qt*R  <=>  R + cx >= 2*qt*R^2
# Wait: what about the chord from (0,0) to (cx - R, cy)?
# Direction d = (cx - R, cy), outward normal n_out = (cy, R - cx) (both > 0!).
# Since <e1, n_out> = cy > 0, chord automatically satisfies PL!
# Vertex (0,0): n1 = (-cx/R, -cy/R) (circle outward normal at 0), n2 = (cy, R-cx) (chord normal).
# Proj of e1=(1,0) onto ray n1: a = cx/R > 0, v_a = (1 - cx^2/R^2, -cx*cy/R^2) = (cy^2/R^2, -cx*cy/R^2).
# Check <v_a, n2> = (cy^3 - cx*cy*(R-cx))/R^2 = cy*(cy^2 - cx*R + cx^2)/R^2 = cy*(R^2 - cx*R)/R^2 = cy*(R - cx)/R > 0 ALWAYS!!
# Vertex (cx-R, cy): psi = 0, trivial!
# So ANY (cx, cy, R) with cx^2 + cy^2 = R^2, cx > 0, cy > 0 satisfying:
#   2*qt*(R - cx) <= 1   AND   R + cx >= 2*qt*R^2
# gives a 100% VALID CONVEX 1-smooth q-PL function f = e_1 psi!!
# Let's optimize over R, cx for (q=1/2, gamma=4/3), (q=1/4, gamma=8/5), and (q=1/2, gamma=6/5)!

def best_single_disk_cvx(q, gamma):
    qt = q / (1 - q)
    best = (0.0, None)
    # Also allow K to include a tangent segment at the top? First test pure circular segment!
    for R in np.linspace(0.05, 5.0 / qt, 2000):
        # cx must satisfy: R - 1/(2*qt) <= cx <= R, and cx >= 2*qt*R^2 - R
        cx_min = max(1e-6, R - 1.0 / (2 * qt), 2 * qt * R**2 - R)
        if cx_min >= R:
            continue
        for cx in np.linspace(cx_min, R - 1e-6, 50):
            cy = math.sqrt(max(0.0, R**2 - cx**2))
            psi0 = R - cx
            # f(x0) = psi0 + 0.5
            # f(x1) = psi0 + 0.5 - gamma + 0.5 * dist((-gamma, 0), K)^2
            # Since (-gamma, 0) has x = -gamma < cx - R? Check whether projection onto K hits arc!
            # Vector from C to (-gamma, 0) is (-gamma - cx, -cy): angle in (pi, 3pi/2),
            # wait: compare slope (-cy)/(-gamma - cx) = cy/(gamma + cx) vs slope at (0,0) = cy/cx!
            # Since gamma > 0, cy/(gamma+cx) < cy/cx, so the ray from C to (-gamma, 0) ALWAYS hits the arc between (0,0) and (cx-R, cy)!!
            dist_C = math.hypot(cx + gamma, cy)
            d = max(0.0, dist_C - R)
            f0 = psi0 + 0.5
            f1 = psi0 + 0.5 - gamma + 0.5 * d**2
            r = f1 / f0
            if r > best[0]:
                best = (r, (R, cx, cy, psi0, d))
    return best

for name, q, gam in [("4/3, 1/2", 0.5, 4/3), ("8/5, 1/4", 0.25, 8/5), ("6/5, 1/2", 0.5, 6/5), ("11/10, 1/2", 0.5, 11/10)]:
    r, info = best_single_disk_cvx(q, gam)
    lb1d = max(1 - gam*q, gam - 1)**2
    print(f"Single-disk CVX at ({name}): best={r:.10f} (1D={lb1d:.6f}), R={info[0]:.6f}, cx={info[1]:.6f}, cy={info[2]:.6f}")

# WAIT A SECOND! What if we allow psi(y) = psi0 + y_x on a disk B(C, R) where the top is NOT at theta=pi,
# i.e. we ALSO check a SINGLE-DISK NONCONVEX witness?
# Wait: for NONCONVEX, psi(y) = A - 0.25*||y - 2e1||^2 on a disk B(C, R) passing through 0!
# Let's check what a SINGLE-DISK NONCONVEX witness achieves!
def best_single_disk_ncvx(q, gamma):
    qt = q / (1 - q)
    best = (0.0, None)
    # Disk B(C, R) with C = (cx, cy), cx^2 + cy^2 = R^2, cx > 0, cy > 0.
    # Let p_end be on the arc at angle theta_end in [pi/2, theta0], where R_bar^2 = ||p_end - 2e1||^2 = 4*A.
    # Wait: even simpler, take full circular segment from (0,0) to p_end on circle B(C, R)!
    # Check PL along circle y(th) = C + R*(cos th, sin th):
    # tangent T(th) = (-sin th, cos th), grad psi = -0.5*(y - 2e1)
    # <grad psi, T>^2 >= 2*qt*(A - 0.25*||y - 2e1||^2)
    for R in np.linspace(0.3, 4.0 / qt, 400):
        for ang0_deg in np.linspace(185, 265, 80):
            th0 = math.radians(ang0_deg)
            cx = -R * math.cos(th0)
            cy = -R * math.sin(th0)
            # Scan theta_end < th0
            ths = np.linspace(th0 - 0.05, th0 - 1.5, 60)
            # Vector from C to 2e1: (2 - cx, -cy)
            # Check on grid along arc [th_end, th0]
            for th_end in ths:
                # point at th_end
                px = cx + R * math.cos(th_end)
                py = cy + R * math.sin(th_end)
                if px > 0:
                    continue
                A = 0.25 * ((px - 2)**2 + py**2)
                if 2 * qt * (A - 1) > 1.0:
                    continue
                # Quick check PL at 20 points on arc
                ok = True
                for t in np.linspace(th_end, th0, 20):
                    yx = cx + R * math.cos(t)
                    yy = cy + R * math.sin(t)
                    tx = -math.sin(t)
                    ty = math.cos(t)
                    gx = -0.5 * (yx - 2)
                    gy = -0.5 * yy
                    v2 = (gx*tx + gy*ty)**2
                    psi_v = A - 0.25 * ((yx - 2)**2 + yy**2)
                    if v2 < 2 * qt * psi_v - 1e-12:
                        ok = False
                        break
                if not ok:
                    continue
                # Compute f(x1)/f(x0):
                # dist from (-2*gamma, 0) to arc [th_end, th0]
                vx = -2*gamma - cx
                vy = -cy
                ang_p = math.atan2(vy, vx)
                if ang_p < 0:
                    ang_p += 2 * math.pi
                th_clamped = min(th0, max(th_end, ang_p))
                zx = cx + R * math.cos(th_clamped)
                zy = cy + R * math.sin(th_clamped)
                d2 = (zx + 2*gamma)**2 + zy**2
                f0 = A - 0.5
                f1 = A - 1 + 0.5*(gamma - 1)**2 - gamma**2 + 0.25*d2
                r = f1 / f0
                if r > best[0]:
                    best = (r, (R, cx, cy, th0, th_end, A))
    return best

print("\nTesting single-disk NONCONVEX:")
for name, q, gam in [("4/3, 1/2", 0.5, 4/3), ("8/5, 1/4", 0.25, 8/5), ("7/5, 1/2", 0.5, 7/5), ("71/50, 1/2", 0.5, 71/50), ("6/5, 1/2", 0.5, 6/5)]:
    r, info = best_single_disk_ncvx(q, gam)
    lb1d = max(1 - gam*q, gam - 1)**2
    print(f"Single-disk NCVX at ({name}): best={r:.10f} (1D={lb1d:.6f}), info={info and [round(x,4) for x in info]}")

import numpy as np
import mpmath as mp
mp.mp.dps = 50

# 1) Direct independent check of f(x) = inf_{y in K} (psi(y) + 0.5*||x-y||^2)
# at (gamma = 71/50, q = 1/2, L = 0.799005578877) using a fine polygonal approximation
# AND exact analytical verification of the true K_{u0}.
gamma = mp.mpf(71)/50
q = mp.mpf(1)/2
qt = q / (1 - q) # = 1
L = mp.mpf('0.799005578877')
A = 1 + (qt/2)*L**2
alpha_q = 2*q/(1+q)
c = mp.sqrt(qt*(qt + mp.mpf('0.5'))/A)

def R_bar(s):
    return 2*mp.sqrt(A - (qt/2)*(L-s)**2)
def F(tau):
    ct = c*tau
    rad = mp.sqrt(max(mp.mpf(0), 1 - ct**2))
    return mp.asin(min(mp.mpf(1), ct))/mp.sqrt(alpha_q) - mp.atan2(mp.sqrt(alpha_q)*ct, rad)
FL = F(L)
def z_bar(s):
    r = R_bar(s)
    th = FL - F(L-s)
    return (2 - r*mp.cos(th), r*mp.sin(th))
def T_vec(s):
    tau = L - s
    r = R_bar(s)
    dr = 2*qt*tau/r
    dth = mp.sqrt(max(mp.mpf(0), 1 - dr**2))/r
    th = FL - F(tau)
    return (-dr*mp.cos(th) + r*dth*mp.sin(th), dr*mp.sin(th) + r*dth*mp.cos(th))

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
pend = (z0[0] + (L - u0)*T0[0], z0[1] + (L - u0)*T0[1])

# Discretize K_{u0} densely as a cloud of points (for brute-force independent check of f(x) and grad f(x))
# Actually, let's build the exact convex polygon K_poly with M=400 points on z_bar([0, u0]) + pend!
# Even better: check with a finite set of points S in K_{u0} via exact QP/brute-force!
# Wait: for a finite convex polygon P = conv(v_0, ..., v_M), f_P(x) = min_{y in P} (psi(y) + 0.5*||x-y||^2)
# is STILL globally 1-smooth (since psi + 0.25*||.||^2 is convex on the convex set P)!
# Let's check exact global 1-smoothness and q-PL of f_P on a fine grid of x in [-3, 3]^2!
from scipy.optimize import minimize

M = 200
arc_pts = [z_bar(u0 * i / M) for i in range(M + 1)]
arc_np = np.array([[float(p[0]), float(p[1])] for p in arc_pts])
pend_np = np.array([float(pend[0]), float(pend[1])])
z0_np = np.array([float(z0[0]), float(z0[1])])
T0_np = np.array([float(T0[0]), float(T0[1])])
A_f = float(A)
qt_f = float(qt)

# Build dense sample of points inside K_{u0} (boundary + interior)
pts = []
# boundary arc
for p in arc_np:
    pts.append(p)
# tangent segment
for j in range(1, 101):
    pts.append(z0_np + (j/100.0) * (pend_np - z0_np))
# chord
for j in range(1, 101):
    pts.append((j/100.0) * pend_np)
# interior rays from 0
for i in range(1, M + 1, 5):
    for j in range(1, 20):
        pts.append((j/20.0) * arc_np[i])
for k in range(1, 20):
    p = z0_np + (k/20.0) * (pend_np - z0_np)
    for j in range(1, 20):
        pts.append((j/20.0) * p)
pts = np.array(pts)

t_vals = (pts[:, 0] - z0_np[0])*T0_np[0] + (pts[:, 1] - z0_np[1])*T0_np[1]
tp_vals = np.maximum(0.0, t_vals)
psi_vals = A_f - 0.25*((pts[:, 0] - 2.0)**2 + pts[:, 1]**2) + 0.25*(2*qt_f + 1)*tp_vals**2
print(f"min psi on K_sample: {psi_vals.min():.3e} (at point {pts[np.argmin(psi_vals)]})")

def eval_f_and_g(x):
    # Approximate Moreau envelope over K_sample (upper bound on true f, exact at x0, x1 up to O(h^2))
    diffs = x[None, :] - pts
    vals = psi_vals + 0.5*np.sum(diffs**2, axis=1)
    idx = np.argmin(vals)
    return vals[idx], x - pts[idx], pts[idx]

x0 = np.array([1.0, 0.0])
x1 = np.array([1.0 - 71.0/50.0, 0.0])
f0, g0, p0 = eval_f_and_g(x0)
f1, g1, p1 = eval_f_and_g(x1)
print(f"x0={x0}: f0={f0:.12f}, g0={g0}, p0={p0}")
print(f"x1={x1}: f1={f1:.12f}, g1={g1}, p1={p1}")
print(f"f1/f0 = {f1/f0:.12f}")

# Check PL on 40x40 grid of x in [-3, 3]^2
xs = np.linspace(-3, 3, 41)
min_pl = 1e9
worst_x = None
for xx in xs:
    for yy in xs:
        x = np.array([xx, yy])
        fx, gx, px = eval_f_and_g(x)
        if fx > 1e-8:
            r = np.dot(gx, gx) / (2 * 0.5 * fx)
            if r < min_pl:
                min_pl = r
                worst_x = (x, fx, gx, px)
print(f"Grid min ||g||^2 / (2 q f) = {min_pl:.10f} at x={worst_x[0]}, p={worst_x[3]}")

# Check smoothness on 1000 random pairs
rng = np.random.default_rng(42)
X = rng.uniform(-3, 3, size=(500, 2))
G = np.array([eval_f_and_g(x)[1] for x in X])
max_lip = 0.0
for i in range(500):
    dx = np.linalg.norm(X[i+1:] - X[i], axis=1)
    dg = np.linalg.norm(G[i+1:] - G[i], axis=1)
    if len(dx) > 0:
        max_lip = max(max_lip, float(np.max(dg / np.maximum(dx, 1e-12))))
print(f"Max Lip ||g(x)-g(y)||/||x-y|| = {max_lip:.10f}")

# 2) Also check coarse grid values of L for the 3 interior-L benchmarks!
print("\nChecking L grid values (step 0.01 and exact):")
for name, gam, qq in [("4/3, 1/2", mp.mpf(4)/3, mp.mpf(1)/2), ("8/5, 1/4", mp.mpf(8)/5, mp.mpf(1)/4), ("71/50, 1/2", mp.mpf(71)/50, mp.mpf(1)/2)]:
    qtv = qq/(1-qq)
    Lmax = 1/qtv
    def eval_L(Lv):
        Av = 1 + (qtv/2)*Lv**2
        aq = 2*qq/(1+qq)
        cv = mp.sqrt(qtv*(qtv + mp.mpf('0.5'))/Av)
        def Fv(tau):
            ct = cv*tau
            return mp.asin(min(mp.mpf(1), ct))/mp.sqrt(aq) - mp.atan2(mp.sqrt(aq)*ct, mp.sqrt(max(mp.mpf(0), 1-ct**2)))
        FLv = Fv(Lv)
        def zv(s):
            r = 2*mp.sqrt(Av - (qtv/2)*(Lv-s)**2)
            th = FLv - Fv(Lv-s)
            return (2 - r*mp.cos(th), r*mp.sin(th))
        def Tv(s):
            tau = Lv - s
            r = 2*mp.sqrt(Av - (qtv/2)*tau**2)
            dr = 2*qtv*tau/r
            dth = mp.sqrt(max(mp.mpf(0), 1-dr**2))/r
            th = FLv - Fv(tau)
            return (-dr*mp.cos(th) + r*dth*mp.sin(th), dr*mp.sin(th) + r*dth*mp.cos(th))
        def dEv(s):
            zx, zy = zv(s)
            tx, ty = Tv(s)
            return (zx + 2*gam)*tx + zy*ty
        a0, b0 = mp.mpf(0), Lv
        for _ in range(100):
            m0 = (a0+b0)/2
            if dEv(m0) < 0: a0 = m0
            else: b0 = m0
        sm = (a0+b0)/2
        zx, zy = zv(sm)
        return (qtv*(Lv-sm)**2 + (zx-(1-gam))**2 + zy**2)/(1+qtv*Lv**2)
    # Check 100-step grid vs exact golden section
    best_grid = max((eval_L(Lmax*k/100), Lmax*k/100) for k in range(1, 101))
    print(f"  {name}: 100-grid max = {mp.nstr(best_grid[0], 12)} at L={mp.nstr(best_grid[1], 6)}")

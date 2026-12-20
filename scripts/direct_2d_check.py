import numpy as np
import mpmath as mp

mp.mp.dps = 40

q = mp.mpf(1) / 2
qt = mp.mpf(1)
gamma = mp.mpf(71) / 50
L = mp.mpf(799) / 1000
A = 1 + (qt / 2) * L**2
alpha_q = 2 * q / (1 + q)
sa = mp.sqrt(alpha_q)
c = mp.sqrt(qt * (qt + mp.mpf('0.5')) / A)

def F(tau):
    ct = c * tau
    return mp.asin(ct) / sa - mp.atan2(sa * ct, mp.sqrt(1 - ct**2))
FL = F(L)

def state(s):
    tau = L - s
    R = 2 * mp.sqrt(A - (qt / 2) * tau**2)
    th = FL - F(tau)
    cth, sth = mp.cos(th), mp.sin(th)
    zx, zy = 2 - R * cth, R * sth
    Rp = 2 * qt * tau / R
    Rthp = mp.sqrt(1 - Rp**2)
    tx = -Rp * cth + Rthp * sth
    ty = Rp * sth + Rthp * cth
    return zx, zy, tx, ty

x1_m = 1 - gamma
def Eprime(s):
    zx, zy, tx, ty = state(s)
    return -qt * (L - s) + (zx - x1_m) * tx + zy * ty

lo, hi = mp.mpf(0), L
for _ in range(130):
    mid = (lo + hi) / 2
    if Eprime(mid) < 0:
        lo = mid
    else:
        hi = mid
u0 = (lo + hi) / 2
z0x, z0y, T0x, T0y = state(u0)
E_val = (qt / 2) * (L - u0)**2 + mp.mpf('0.5') * ((z0x - x1_m)**2 + z0y**2)
f0_val = mp.mpf('0.5') * (1 + qt * L**2)
print("Exact L=799/1000 ratio:", mp.nstr(E_val / f0_val, 20))

# Build fine polygonal inner approximation of K_{u0} and verify f(x) directly on 2000 random x in R^2
# Actually, let's build an exact 2D convex hull of M=200 points on arc + pend, and solve the strictly convex QP
# min_{y in K} phi(y) + 0.25*||y||^2 - <x, y> + 0.5*||x||^2 = min_{y in K} [psi(y) + 0.5*||x - y||^2]
M = 4000
s_arr = [u0 * i / M for i in range(M + 1)]
arc = np.array([[float(state(s)[0]), float(state(s)[1])] for s in s_arr])
T0 = np.array([float(T0x), float(T0y)])
z0 = np.array([float(z0x), float(z0y)])
pend = z0 + float(L - u0) * T0
verts = np.vstack([arc, pend[None, :]])

# Verify convexity of phi(y) on K: phi(y) = 0.5*L^2 + y_x + 0.75*max(0, <y - z0, T0>)^2
# For any x in R^2, objective in y is:
# J_x(y) = 0.5*L^2 + y_x + 0.75*max(0, <y - z0, T0>)^2 - 0.25*||y||^2 + 0.5*||x - y||^2
#        = 0.25*||y||^2 + <(1,0) - x, y> + 0.75*max(0, <y - z0, T0>)^2 + 0.5*L^2 + 0.5*||x||^2
# Notice J_x(y) is 0.5-strongly convex in y!
# Let's check psi(y) = 0.5*L^2 + y_x + 0.75*max(0, <y-z0,T0>)^2 - 0.25*||y||^2
# and solve min_{y in conv(verts)} J_x(y) via projected gradient / Frank-Wolfe / scipy.optimize
from scipy.optimize import minimize

# Precompute inward halfspace inequalities for K = conv(verts)
# verts are ordered clockwise: arc[0]=(0,0) -> ... -> arc[M]=z0 -> pend -> back to (0,0)
edges_A = []
edges_b = []
N_v = len(verts)
for i in range(N_v):
    p1 = verts[i]
    p2 = verts[(i + 1) % N_v]
    d = p2 - p1
    dn = np.linalg.norm(d)
    if dn < 1e-14:
        continue
    # clockwise boundary => inward normal is (d_y, -d_x) / dn
    n_in = np.array([d[1], -d[0]]) / dn
    # check centroid is inside
    edges_A.append(n_in)
    edges_b.append(np.dot(n_in, p1))
edges_A = np.array(edges_A)
edges_b = np.array(edges_b)
centroid = verts.mean(axis=0)
assert np.all(edges_A @ centroid >= edges_b - 1e-12), "Orientation check failed!"

# Check EVERY vertex is on boundary and verify PL on dense grid of x via direct evaluation of f(x) and grad f(x) = x - y*(x)
# Even faster: sample 20000 candidate y in K to get initial guess, then refine with SLSQP on halfspace constraints?
# Wait: easier! Since K is convex 2D polygon with ~400 edges, projecting onto K or minimizing strictly convex J_x(y) over 2D polygon:
# Check unconstrained minimum first; if outside K, minimum lies on boundary of K (which is 1D, parameterized by edges!).
def eval_f_and_grad(x):
    # Check unconstrained min in region a <= 0:
    # grad J_x = 0.5*y + (1,0) - x = 0 => y = 2*(x - (1,0))
    y_unc1 = 2.0 * (x - np.array([1.0, 0.0]))
    cands = []
    if np.dot(y_unc1 - z0, T0) <= 0 and np.all(edges_A @ y_unc1 >= edges_b - 1e-12):
        cands.append(y_unc1)
    # Check unconstrained min in region a >= 0:
    # 0.5*y + 1.5*<y - z0, T0>*T0 = x - (1,0)
    # Decompose along T0 and N0:
    # Along T0: (0.5 + 1.5)*a = <x - (1,0) - 0.5*z0, T0> => a = 0.5*<x - (1,0) - 0.5*z0, T0>
    # Along N0: 0.5*b = <x - (1,0) - 0.5*z0, N0> => b = 2*<x - (1,0) - 0.5*z0, N0>
    N0 = np.array([T0[1], -T0[0]])
    rhs = x - np.array([1.0, 0.0]) - 0.5 * z0
    a_u = 0.5 * np.dot(rhs, T0)
    b_u = 2.0 * np.dot(rhs, N0)
    if a_u >= 0:
        y_unc2 = z0 + a_u * T0 + b_u * N0
        if np.all(edges_A @ y_unc2 >= edges_b - 1e-12):
            cands.append(y_unc2)
    # Check all polygon edges exactly! Each edge is y(t) = p1 + t*(p2 - p1), t in [0, 1]
    # Note: along every edge of arc, a <= 0; along seg [z0, pend], a >= 0; along chord [pend, 0], a changes sign once.
    # For simplicity, evaluate exact quadratic min on each edge (splitting chord at a=0):
    def J_val(y):
        a = max(0.0, np.dot(y - z0, T0))
        return 0.5 * float(L)**2 + y[0] + 0.75 * a * a - 0.25 * (y[0]**2 + y[1]**2) + 0.5 * np.sum((x - y)**2)
    best_J = 1e100
    best_y = None
    for y in cands:
        v = J_val(y)
        if v < best_J:
            best_J, best_y = v, y
    # Vectorized check over vertices + edge exact mins
    p1s = verts
    p2s = np.roll(verts, -1, axis=0)
    ds = p2s - p1s
    # For all arc edges (i < M): a <= 0 everywhere, J(p1 + t d) = 0.25||p1+td||^2 + <(1,0)-x, p1+td> + C
    # deriv = 0.5*<p1+td, d> + <(1,0)-x, d> = 0 => t = -(<0.5*p1 + (1,0) - x, d>) / (0.5*||d||^2)
    d2 = np.sum(ds * ds, axis=1)
    # Avoid zero edges
    valid = d2 > 1e-24
    # On arc edges (0..M-1):
    t_arc = -np.sum((0.5 * p1s[:M] + np.array([1.0, 0.0]) - x) * ds[:M], axis=1) / (0.5 * d2[:M])
    t_arc = np.clip(t_arc, 0.0, 1.0)
    y_arc = p1s[:M] + t_arc[:, None] * ds[:M]
    J_arc = 0.5 * float(L)**2 + y_arc[:, 0] - 0.25 * np.sum(y_arc**2, axis=1) + 0.5 * np.sum((x - y_arc)**2, axis=1)
    idx = np.argmin(J_arc)
    if J_arc[idx] < best_J:
        best_J, best_y = J_arc[idx], y_arc[idx]
    # On seg [z0, pend] (edge M): a = t * (L - u0) >= 0
    # J(z0 + t*d) with d = pend - z0 = (L-u0)*T0:
    # 0.25||z0 + td||^2 + <(1,0)-x, z0 + td> + 0.75*(t*(L-u0))^2 + C
    # coeff of t^2: 0.25*||d||^2 + 0.75*||d||^2 = ||d||^2
    # coeff of t: 0.5*<z0, d> + <(1,0)-x, d>
    d_seg = pend - z0
    t_seg = np.clip(-(0.5 * np.dot(z0, d_seg) + np.dot(np.array([1.0, 0.0]) - x, d_seg)) / (2.0 * np.dot(d_seg, d_seg)), 0.0, 1.0)
    y_seg = z0 + t_seg * d_seg
    v_seg = J_val(y_seg)
    if v_seg < best_J:
        best_J, best_y = v_seg, y_seg
    # On chord [pend, 0] (edge M+1): split where <y - z0, T0> = 0
    a_pend = np.dot(pend - z0, T0)
    a_zero = np.dot(-z0, T0)
    t_split = a_pend / (a_pend - a_zero)  # point where a = 0 along pend -> 0
    p_split = (1.0 - t_split) * pend
    # Segment 1: pend -> p_split (a >= 0)
    for pa, pb, pos in [(pend, p_split, True), (p_split, np.array([0.0, 0.0]), False)]:
        d = pb - pa
        if pos:
            # 0.25||pa+td||^2 + <(1,0)-x, pa+td> + 0.75*(<pa-z0,T0> + t<d,T0>)^2
            dT = np.dot(d, T0)
            a0 = np.dot(pa - z0, T0)
            c2 = 0.25 * np.dot(d, d) + 0.75 * dT * dT
            c1 = 0.5 * np.dot(pa, d) + np.dot(np.array([1.0, 0.0]) - x, d) + 1.5 * a0 * dT
            t = np.clip(-c1 / (2.0 * c2), 0.0, 1.0)
        else:
            c2 = 0.25 * np.dot(d, d)
            c1 = 0.5 * np.dot(pa, d) + np.dot(np.array([1.0, 0.0]) - x, d)
            t = np.clip(-c1 / (2.0 * c2), 0.0, 1.0)
        yc = pa + t * d
        vc = J_val(yc)
        if vc < best_J:
            best_J, best_y = vc, yc
    return best_J, x - best_y, best_y

f0, g0, y0 = eval_f_and_grad(np.array([1.0, 0.0]))
x1 = np.array([1.0, 0.0]) - (71.0 / 50.0) * g0
f1, g1, y1 = eval_f_and_grad(x1)
print(f"Direct 2D f(x0)={f0:.14f}, g0={g0}, y0={y0}")
print(f"Direct 2D f(x1)={f1:.14f}, ratio={f1/f0:.14f}, y1={y1}")

# Stress test PL and 1-smoothness on 5000 random points in [-4, 4]^2!
rng = np.random.default_rng(42)
Xs = rng.uniform(-4.0, 4.0, size=(5000, 2))
# Also add dense points near x0, x1, K_{u0}, and boundary
Xs = np.vstack([Xs, rng.normal(loc=0.5, scale=0.8, size=(3000, 2))])
min_pl = 1e100
min_f = 1e100
gs = np.zeros_like(Xs)
for i, x in enumerate(Xs):
    fx, gx, _ = eval_f_and_grad(x)
    gs[i] = gx
    min_f = min(min_f, fx)
    pl = np.dot(gx, gx) - fx  # 2*q = 1
    if pl < min_pl:
        min_pl = pl

# Check pairwise 1-smoothness on 2000 random pairs
idx1 = rng.integers(0, len(Xs), size=5000)
idx2 = rng.integers(0, len(Xs), size=5000)
dx = np.linalg.norm(Xs[idx1] - Xs[idx2], axis=1)
dg = np.linalg.norm(gs[idx1] - gs[idx2], axis=1)
mask = dx > 1e-12
max_lip = np.max(dg[mask] / dx[mask])
print(f"Direct 2D verification over {len(Xs)} points:")
print(f"  min f(x) = {min_f:.12e}")
print(f"  min (||grad f||^2 - 2*q*f) = {min_pl:.12e}")
print(f"  max Lipschitz ||dg||/||dx|| = {max_lip:.12f}")

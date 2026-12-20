"""Brute-force checks: (1) extremizer of Thm 5.1 is really 1-smooth + q-PL and attains E_exact;
(2) Thm 7.1 rational convex witness; (3) Thm 8.x / 10.1 constants."""
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from check_main import Geo, GeoCvx, E_exact, Rratio, Phi

rng = np.random.default_rng(0)

# ---------------------------------------------------------------- (1) extremizer
def extremizer(q, gamma, L, cvx=False):
    g = (GeoCvx if cvx else Geo)(q, L)
    qt = g.qt
    E, br, u0, ss = E_exact(g, gamma, True)
    z0, T0, N0 = g.z(u0), g.T(u0), g.N(u0)
    pend = z0 + (L - u0) * T0
    ccoef = qt / 2 if cvx else (2 * qt + 1) / 4          # coefficient of t_+^2 in psi-tilde / psi
    def psi(V):                                          # V: (...,2)
        t = np.maximum(0.0, (V - z0) @ T0)
        base = qt / 2 * L * L + V[..., 0] + ccoef * t * t
        return base if cvx else base - 0.25 * np.sum(V * V, axis=-1)
    us = np.linspace(0, u0, 6001)
    arc = np.array([g.z(u) for u in us])
    lam = np.linspace(0, 1, 3001)[:, None]
    seg = z0 + lam * (pend - z0)
    chord = pend + lam * (0 - pend)
    bd = np.vstack([arc, seg, chord])
    poly = np.vstack([arc, pend[None, :]])               # CCW or CW polygon vertices
    e = np.roll(poly, -1, axis=0) - poly
    def inside(v):
        cr = e[:, 0] * (v[1] - poly[:, 1]) - e[:, 1] * (v[0] - poly[:, 0])
        return np.all(cr <= 1e-12) or np.all(cr >= -1e-12)
    psib = psi(bd)
    def prox(x):
        cands = []
        if cvx:
            v = x - np.array([1.0, 0.0])
            if (v - z0) @ T0 <= 0 and inside(v): cands.append(v)
            M = np.eye(2) + 2 * ccoef * np.outer(T0, T0)
            v = np.linalg.solve(M, x - np.array([1.0, 0]) + 2 * ccoef * (z0 @ T0) * T0)
            if (v - z0) @ T0 > 0 and inside(v): cands.append(v)
        else:
            v = 2 * (x - np.array([1.0, 0.0]))
            if (v - z0) @ T0 <= 0 and inside(v): cands.append(v)
            M = 0.5 * np.eye(2) + 2 * ccoef * np.outer(T0, T0)
            v = np.linalg.solve(M, x - np.array([1.0, 0]) + 2 * ccoef * (z0 @ T0) * T0)
            if (v - z0) @ T0 > 0 and inside(v): cands.append(v)
        Qb = psib + 0.5 * np.sum((bd - x) ** 2, axis=1)
        i = int(np.argmin(Qb))
        # local refinement on the boundary piece containing i
        def refine(par, lo, hi):
            r = minimize_scalar(lambda s: float(psi(par(s)) + 0.5 * np.sum((par(s) - x) ** 2)),
                                bounds=(lo, hi), method='bounded', options={'xatol': 1e-14})
            return par(r.x)
        if i < len(arc):
            lo, hi = us[max(i - 1, 0)], us[min(i + 1, len(us) - 1)]
            cands.append(refine(lambda s: g.z(s), lo, hi) if hi > lo else arc[i])
        elif i < len(arc) + len(seg):
            j = i - len(arc); lo, hi = max(j - 1, 0) / 3000, min(j + 1, 3000) / 3000
            cands.append(refine(lambda s: z0 + s * (pend - z0), lo, hi))
        else:
            j = i - len(arc) - len(seg); lo, hi = max(j - 1, 0) / 3000, min(j + 1, 3000) / 3000
            cands.append(refine(lambda s: pend + s * (0 - pend), lo, hi))
        cands.append(bd[i])
        vals = [float(psi(v) + 0.5 * np.sum((v - x) ** 2)) for v in cands]
        k = int(np.argmin(vals))
        return vals[k], cands[k]
    return g, E, br, prox

for (q, gm, L, cvx) in [(.5, 4/3, 0.977508, False), (.5, 1.1, 0.9, False), (.5, 1.2, 1.0, False),
                        (.25, 1.6, 2.775511, False), (.5, 4/3, 0.967310, True), (.5, 1.12, 1.0, True)]:
    g, E, br, prox = extremizer(q, gm, L, cvx)
    f0 = 0.5 + g.qt / 2 * L * L
    fx0, v0 = prox(np.array([1.0, 0.0]))
    fx1, v1 = prox(np.array([1 - gm, 0.0]))
    worst, worst_x, nneg = np.inf, None, 0
    pts = [np.array([a, b]) for a in np.linspace(-4, 4, 41) for b in np.linspace(-4, 4, 41)]
    pts += list(rng.normal(size=(1500, 2)) * 1.0)
    grads = []
    for x in pts:
        fx, v = prox(x)
        gr = x - v
        grads.append(gr)
        m = gr @ gr - 2 * q * fx
        rel = m / max(fx, 1e-12)
        if rel < worst: worst, worst_x = rel, x
    grads = np.array(grads); P = np.array(pts)
    idx = rng.integers(0, len(pts), size=(20000, 2))
    dn = np.linalg.norm(P[idx[:, 0]] - P[idx[:, 1]], axis=1)
    gn = np.linalg.norm(grads[idx[:, 0]] - grads[idx[:, 1]], axis=1)
    lip = np.max(gn[dn > 1e-9] / dn[dn > 1e-9])
    print('%s q=%.2f g=%.4f L=%.4f br=%s | f(x0)=%.10f (f0=%.10f) u(x0)=%s | f(x1)/f(x0)=%.10f  E/f0=%.10f | '
          'min rel PL margin=%.2e at %s | max grad-Lip ratio=%.6f' % (
              'CVX ' if cvx else 'NCVX', q, gm, L, br, fx0, f0, np.round(v0, 9), fx1 / fx0, E / f0,
              worst, np.round(worst_x, 2), lip))

# ---------------------------------------------------------------- (2) Theorem 7.1 witness
from numpy.polynomial import Polynomial as Pl
S2 = Pl([0, 0, 0, 10, -15, 6]); S3 = Pl([0, 0, 0, 0, 35, -84, 70, -20])
t = Pl([0, 1])
rp1 = 2 * S2(10 * (t - 0.4)); rp2 = Pl([2.0]); rp3 = 2 * (1 - S2(10 * (t - 0.9)))
pieces = [(0.4, 0.5, rp1), (0.5, 0.9, rp2), (0.9, 1.0, rp3)]
def piece_eval(x, fn_list):
    out = np.zeros_like(x)
    for (a, b, _), fn in zip(pieces, fn_list):
        m = (x >= a) & (x <= b); out[m] = fn(x[m])
    return out
rp_fns = [p for _, _, p in pieces]
rpp_fns = [p.deriv() for p in rp_fns]
sq_int = [(p * p).integ() for p in rp_fns]
tot = sum(I(b) - I(a) for (a, b, _), I in zip(pieces, sq_int))
print('\nint rho\'^2 = %.12f  (paper 442/231 = %.12f)' % (tot, 442 / 231))
def Ptail(x):                                    # int_x^1 rho'^2
    out = np.zeros_like(x)
    for (a, b, _), I in zip(pieces, sq_int):
        xa = np.clip(x, a, b); out += I(b) - I(xa)
    return out
H, c = 1 / 500, 19 / 20
def rho(x):
    out = np.zeros_like(x)
    for (a, b, p) in pieces:
        I = p.integ(); xa = np.clip(x, a, b); out += I(xa) - I(a)
    return out
def f_all(x, y):
    ph, php, phpp = H * rho(x), H * piece_eval(x, rp_fns), H * piece_eval(x, rpp_fns)
    r = x - 19 / 18 * H * H * Ptail(x); r1 = 1 + 19 / 18 * php ** 2; r2 = 19 / 9 * php * phpp
    g, g1, g2 = r * r / 4, r * r1 / 2, (r1 * r1 + r * r2) / 2
    ay = np.abs(y); sg = np.sign(y); u = np.clip((ay - 1) / 4, 0, 1)
    z = 1 - S3(u); z1 = -S3.deriv()(u) / 4 * sg; z2 = -S3.deriv(2)(u) / 16
    e = y - ph * z
    f = g + c / 2 * e * e
    fx = g1 - c * e * php * z; fy = c * e * (1 - ph * z1)
    fxx = g2 + c * (php * z) ** 2 - c * e * phpp * z
    fxy = -c * php * z * (1 - ph * z1) - c * e * php * z1
    fyy = c * (1 - ph * z1) ** 2 - c * e * ph * z2
    return f, fx, fy, fxx, fxy, fyy
X, Y = np.meshgrid(np.linspace(-2, 3, 2001), np.linspace(-9, 9, 1441))
f, fx, fy, fxx, fxy, fyy = f_all(X, Y)
pl = fx ** 2 + fy ** 2 - f
tr, det = fxx + fyy, fxx * fyy - fxy ** 2
lmin = tr / 2 - np.sqrt(np.maximum(tr * tr / 4 - det, 0)); lmax = tr - lmin
print('Thm 7.1: min PL margin |grad|^2-f = %.3e (min relative %.3e); Hessian eig range [%.6f, %.6f]; min f=%.2e' % (
    pl.min(), (pl / np.maximum(f, 1e-14)).min(), lmin.min(), lmax.max(), f.min()))
# finer check near the ramp where the margin is tight
X, Y = np.meshgrid(np.linspace(0.35, 1.05, 2801), np.linspace(-0.05, 0.05, 2001))
f, fx, fy, *_ = f_all(X, Y)
pl = fx ** 2 + fy ** 2 - f
print('   near-ramp zoom: min margin %.3e, min relative %.3e' % (pl.min(), (pl / np.maximum(f, 1e-14)).min()))
a = np.array([1.0]); b = np.array([H])
f0_, fx0_, fy0_, *_ = f_all(a, b)
f1_, *_ = f_all(a - 1.2 * fx0_, b - 1.2 * fy0_)
print('   f(x0)=%.12f grad=(%.12f,%.3e) ratio=%.15f  vs 4/25' % (f0_[0], fx0_[0], fy0_[0], f1_[0] / f0_[0]))

# ---------------------------------------------------------------- (3) constants
print('\n--- q=1/7 closed form (Type I, L=1/qt=6) ---')
for gm in (1.1, 1.3, 1.44):
    print(gm, Rratio(1 / 7, gm, 6.0), ((gm * gm + 2 * gm + 9) / (7 * (gm + 1))) ** 2,
          'branch', E_exact(Geo(1 / 7, 6.0), gm, True)[1])
print('branch at L=6 for gamma=1.46 (> sqrt6-1=1.4495):', E_exact(Geo(1 / 7, 6.0), 1.46, True)[1])

print('\n--- dR/dL: formula (8.5)-(8.6) vs finite differences ---')
for (q, gm, L) in [(.5, 4/3, .7), (.5, 1.1, .9), (.25, 1.6, 2.0)]:
    g = Geo(q, L); E, br, u0, ss = E_exact(g, gm, True)
    x1 = np.array([1 - gm, 0.0]); chi = float((g.z(u0) - x1) @ g.N(u0))
    dE = g.qt * (L - ss) * np.cos(g.dphi(u0)) - np.sqrt(g.al) * chi * np.sin(g.dphi(u0))
    dR = 2 * ((1 + g.qt * L * L) * dE - 2 * g.qt * L * E) / (1 + g.qt * L * L) ** 2
    h = 1e-6
    fd = (Rratio(q, gm, L + h) - Rratio(q, gm, L - h)) / (2 * h)
    print('q=%.2f g=%.3f L=%.2f branch %s: formula %.9f  FD %.9f' % (q, gm, L, br, dR, fd))

print('\n--- convex optimal stepsize (Thm 10.1(1)) ---')
for q, a_ref, g_ref, r_ref in [(.5, 0.38276998920933, 1.36050414862614, 0.16210944665005),
                               (.25, 0.57118450615643, 1.62316115532428, 0.41298741853714)]:
    qt = q / (1 - q)
    a = brentq(lambda a: np.pi / 4 - a - qt * np.tan(a), 0, np.pi / 4)
    gs = 1 + (1 - q) / (2 * q) * np.cos(2 * a)
    r = minimize_scalar(lambda gm: Phi(q, gm, True, 1500)[0], bounds=(gs - 0.15, gs + 0.15), method='bounded',
                        options={'xatol': 1e-7})
    print('q=%.2f alpha*=%.12f gamma*=%.12f tan^2=%.12f | numeric argmin gamma=%.6f min Phi_cvx=%.10f | Phi_cvx(gamma*)=%.10f' % (
        q, a, gs, np.tan(a) ** 2, r.x, r.fun, Phi(q, gs, True, 3000)[0]))

print('\n--- q->0 nonconvex speed limit c_NCVX=2.85866750732 at gamma=1.84398377618 ---')
for q in (1e-2, 1e-3):
    r = minimize_scalar(lambda gm: Phi(q, gm, False, 3000)[0], bounds=(1.6, 1.99), method='bounded',
                        options={'xatol': 1e-5})
    gc = 2 / (1 + q)
    print('q=%g: argmin gamma=%.5f, (1-min Phi)/q=%.5f ; cusp: (1-Phi(gamma_cusp))/q=%.5f (limit 8/3) ; SC value %.5f' % (
        q, r.x, (1 - r.fun) / q, (1 - Phi(q, gc, False, 3000)[0]) / q, (1 - ((1 - q) / (1 + q)) ** 2) / q))

print('\n--- q->1 limit pi^2/4 = %.6f ---' % (np.pi ** 2 / 4))
for eps in (0.1, 0.01, 0.001):
    q = 1 - eps; gc = 2 / (2 - eps)
    print('eps=%g: NCVX %.6f  CVX %.6f' % (eps, Phi(q, gc, False, 3000)[0] / (eps / 2) ** 2,
                                           Phi(q, gc, True, 3000)[0] / (eps / 2) ** 2))

print('\n--- phase boundary: sign of Phi-(g-1)^2 around gamma_crit ---')
for q in (.5, .25):
    gn = (1 + np.sqrt((9 - 7 * q) / (1 + q))) / 2
    gcx = (2 * q - 1 + np.sqrt(1 + 4 * q - 4 * q * q)) / (2 * q)
    for nm, gcrit, cv in (('NCVX', gn, False), ('CVX', gcx, True)):
        for d in (-0.01, 0.01):
            gm = gcrit + d
            print('q=%.2f %s gamma_crit%+.2f: Phi-(g-1)^2 = %.3e' % (q, nm, d, Phi(q, gm, cv, 3000)[0] - (gm - 1) ** 2))

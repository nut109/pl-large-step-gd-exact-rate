#!/usr/bin/env python3
"""
Rigorous global cover certificate for Witness 1 (Theorem thm:L6-ramp, the C^3 convex
rational ramp at (q, gamma) = (1/2, 6/5)).            code/certify_ramp_cover.py
======================================================================================
Proves, on ALL of R^2, with exact rational arithmetic (fractions.Fraction), exact
polynomial identities in Q[x], Q[x,y], rational Sturm sequences and outward-rounded
rational intervals (QInterval) -- no IEEE-754 floats anywhere:

  (a)  0 < Hess f(x,y) < L*I   (both strict, L = 1)        for every (x,y) in R^2,
  (b)  (1/2)|grad f|^2 - q f >= 0  (q = 1/2, non-strict)   for every (x,y) in R^2,
       together with f >= 0 and f(Delta, 0) = 0  (so inf f = 0, attained),
  (c)  f(x0) = 1/4, grad f(x0) = (1/2, 0) at x0 = (1, H), x1 = x0 - gamma*grad f(x0)
       = (2/5, H), and the exact ratio f(x1)/f(x0) with its decimal enclosure.

The function (Theorem thm:L6-ramp):
    c = 19/20, H = 1/500, kappa = 19/18 (= c/(2c-1)),
    S2(t) = 10t^3 - 15t^4 + 6t^5,  S3(t) = 35t^4 - 84t^5 + 70t^6 - 20t^7,
    rho'(x) = 0 (x <= 2/5), 2*S2(10(x-2/5)) (2/5 <= x <= 1/2), 2 (1/2 <= x <= 9/10),
              2*(1 - S2(10(x-9/10))) (9/10 <= x <= 1), 0 (x >= 1),
    rho(x) = int_{2/5}^x rho',  phi = H*rho,
    rt(x) = x - kappa * int_x^1 phi'(t)^2 dt,   g = rt^2/4,
    zeta(y) = 1 (|y| <= 1), 1 - S3((|y|-1)/4) (1 <= |y| <= 5), 0 (|y| >= 5),
    f(x,y) = g(x) + (c/2) * (y - phi(x)*zeta(y))^2.

f is a polynomial in (x,y) on each of the 5 x 5 closed patches X_i x Y_j,
    X_0 = (-inf, 2/5], X_1 = [2/5, 1/2], X_2 = [1/2, 9/10], X_3 = [9/10, 1], X_4 = [1, inf),
    Y_0 = (-inf, -5],  Y_1 = [-5, -1],   Y_2 = [-1, 1],     Y_3 = [1, 5],    Y_4 = [5, inf),
whose union is R^2.  The script builds the 25 patch polynomials from the definition,
checks C^3 gluing, and covers the plane by five zones:

  Zone A  x <= 2/5, all y          (patches X_0 x Y_j): exact polynomial identities
                                    (f is an explicit quadratic there).
  Zone B  x >= 1,   all y          (patches X_4 x Y_j): exact identities (f = x^2/4 +
                                    (c/2)E(y)^2) + univariate positivity in y on
                                    [-5,-1], [-1,1], [1,5]; constants for |y| >= 5.
  Zone C  2/5 <= x <= 1, |y| >= 5  (X_1..3 x Y_0,Y_4): exact identities (f = g(x) +
                                    (c/2)y^2) + univariate positivity in x.
  Zone D  2/5 <= x <= 1, |y| <= 1  (X_1..3 x Y_2): PL by an exact sum-of-squares
                                    polynomial identity (PL is tight here, so no interval
                                    evaluation is used); the two Hessian determinants are
                                    of degree <= 1 in y (checked), so univariate positivity
                                    in x at y = -1 and y = +1 suffices.
  Zone E  2/5 <= x <= 1, 1 <= |y| <= 5 (X_1..3 x Y_1,Y_3; compact): outward-interval
                                    branch-and-bound; the closed leaf boxes tile each
                                    patch exactly (leaf areas sum to the patch area) and on
                                    every leaf all five strict inequalities
                                    f_yy > 0, det Hess f > 0, L - f_yy > 0,
                                    det(L*I - Hess f) > 0, (1/2)|grad f|^2 - q f > 0 hold.

Every univariate positivity claim ("p > 0 on [a,b]") is certified twice: by a rational
Sturm sequence (certify_exact.certify_poly_positive_on) and, independently, by a 1D
outward-interval cover.  Polynomial ranges are enclosed by exact midpoint Taylor
expansions (poly_range); the Zone E interval evaluation runs the function derived_fields,
whose output on exact polynomial arguments is checked to coincide with the exact partial
derivatives of f on all 25 patches.

Standard facts used and NOT re-derived by the script: Sylvester's criterion for 2 x 2
symmetric matrices; a function of degree <= 1 in y is minimised over an interval at an
endpoint; sums of squares with non-negative coefficients are >= 0; inclusion isotonicity
of interval arithmetic; a C^2 piecewise-polynomial function has, on each closed patch, the
gradient and Hessian of its patch polynomial; 0 < Hess f < I everywhere implies convexity
and 1-Lipschitz gradient.

Exit status is non-zero if any check fails or anything is left uncovered
(uncovered patches are printed as "[NOT COVERED] ...").
"""

import ast
import os
import sys
from fractions import Fraction
from time import monotonic_ns

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from certify_exact import (  # noqa: E402  (exact machinery only; main() there is guarded)
    CheckLedger,
    MPoly,
    Poly,
    QInterval,
    certify_poly_positive_on,
    fmt_frac_dec,
    fmt_ms,
)

F0 = Fraction(0)
F1 = Fraction(1)

# ------------------------------------------------------------------------------
# Constants of Theorem thm:L6-ramp
# ------------------------------------------------------------------------------
Q_PL = Fraction(1, 2)        # PL constant q
L_SMOOTH = Fraction(1)       # smoothness constant
GAMMA = Fraction(6, 5)       # step size
C = Fraction(19, 20)
H = Fraction(1, 500)
KAPPA = Fraction(19, 18)     # coefficient in rt(x) = x - kappa * int_x^1 phi'^2
XB = [Fraction(2, 5), Fraction(1, 2), Fraction(9, 10), Fraction(1)]     # x breakpoints
YB = [Fraction(-5), Fraction(-1), Fraction(1), Fraction(5)]             # y breakpoints
RAMP_SCALE = Fraction(10)    # rho' uses S2(10(x - 2/5)) and S2(10(x - 9/10))
CUT_SCALE = Fraction(1, 4)   # zeta uses S3((|y| - 1)/4)
RATIO_TARGET = Fraction(160001136958, 10**12)

S2 = Poly([0, 0, 0, 10, -15, 6])
S3 = Poly([0, 0, 0, 0, 35, -84, 70, -20])
P_ONE = Poly([F1])
P_ID = Poly([F0, F1])

NX = 5
NY = 5
LI = "I" if L_SMOOTH == 1 else f"({L_SMOOTH})*I"          # for printed statements
HESS_STMT = f"0 < Hess f < {LI} (both strict)"
X_NAMES = ["x<=2/5", "2/5<=x<=1/2", "1/2<=x<=9/10", "9/10<=x<=1", "x>=1"]
Y_NAMES = ["y<=-5", "-5<=y<=-1", "-1<=y<=1", "1<=y<=5", "y>=5"]


# ------------------------------------------------------------------------------
# Small exact helpers
# ------------------------------------------------------------------------------

def self_audit(path: str) -> tuple[bool, str]:
    """AST audit of this file: no float literals, no float(), no int/int true division,
    imports restricted to ast/os/sys/fractions/time/certify_exact."""
    with open(path, "r", encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    allowed = {"ast", "os", "sys", "fractions", "time", "certify_exact"}
    bad: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and type(node.value).__name__ in ("float", "complex"):
            bad.append(f"float literal line {node.lineno}")
        elif isinstance(node, ast.Name) and node.id == "float":
            bad.append(f"float identifier line {node.lineno}")
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            if isinstance(node.left, ast.Constant) and isinstance(node.right, ast.Constant):
                bad.append(f"constant/constant true division line {node.lineno}")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in allowed:
                    bad.append(f"import {alias.name} line {node.lineno}")
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in allowed:
                bad.append(f"from-import {node.module} line {node.lineno}")
    return (not bad), ("; ".join(bad[:5]) if bad else "no float literals, no float(), stdlib + certify_exact only")


def compose_affine(p: Poly, a0: Fraction, a1: Fraction) -> Poly:
    """Exact p(a0 + a1*x)."""
    lin = Poly([a0, a1])
    acc = Poly(())
    for coef in reversed(p.c):
        acc = acc * lin + Poly([coef])
    return acc


def antideriv(p: Poly) -> Poly:
    return Poly([F0] + [p.c[i] / (i + 1) for i in range(len(p.c))])


def nth_deriv(p: Poly, n: int) -> Poly:
    for _ in range(n):
        p = p.deriv()
    return p


def mp_x(p: Poly) -> MPoly:
    return MPoly(2, {(k, 0): v for k, v in enumerate(p.c)})


def mp_y(p: Poly) -> MPoly:
    return MPoly(2, {(0, k): v for k, v in enumerate(p.c)})


def mp_diff(m: MPoly, idx: int) -> MPoly:
    out: dict[tuple[int, ...], Fraction] = {}
    for e, v in m.terms.items():
        if e[idx] > 0:
            e2 = list(e)
            e2[idx] -= 1
            out[tuple(e2)] = v * e[idx]
    return MPoly(2, out)


def mp_deg(m: MPoly, idx: int) -> int:
    return max((e[idx] for e in m.terms), default=-1)


def mp_fix_y(m: MPoly, yv: Fraction) -> Poly:
    """Exact univariate polynomial x -> m(x, yv)."""
    n = mp_deg(m, 0) + 1
    out = [F0] * max(n, 0)
    for (ex, ey), v in m.terms.items():
        out[ex] += v * (yv ** ey)
    return Poly(out)


def mp_as_poly(m: MPoly, idx: int) -> Poly | None:
    """m as univariate polynomial in variable idx; None if it depends on the other variable."""
    if mp_deg(m, 1 - idx) > 0:
        return None
    n = mp_deg(m, idx) + 1
    out = [F0] * max(n, 0)
    for e, v in m.terms.items():
        out[e[idx]] += v
    return Poly(out)


def mp_const(m: MPoly) -> Fraction | None:
    """Value of m if it is a constant polynomial, else None."""
    if mp_deg(m, 0) > 0 or mp_deg(m, 1) > 0:
        return None
    return m.terms.get((0, 0), F0)


def mp_eval(m: MPoly, xv: Fraction, yv: Fraction) -> Fraction:
    acc = F0
    for (ex, ey), v in m.terms.items():
        acc += v * (xv ** ex) * (yv ** ey)
    return acc


def poly_range(p: Poly, t0: Fraction, t1: Fraction) -> QInterval:
    """Outward enclosure of p over [t0, t1] by the exact Taylor expansion at the midpoint m:
    p(m + d) = sum_k a_k d^k exactly (a_k rational, computed by an exact Taylor shift), and for
    |d| <= h = (t1 - t0)/2:  a_k d^k in [-|a_k| h^k, |a_k| h^k] (k odd),  a_k d^k in [min(0, a_k h^k),
    max(0, a_k h^k)] (k even, k >= 2).  The final endpoints are rounded outward by QInterval."""
    if p.is_zero():
        return QInterval.pt(F0)
    m = (t0 + t1) / 2
    h = (t1 - t0) / 2
    a = list(p.c)
    n = len(a)
    for i in range(n - 1):                      # exact Taylor shift: a becomes the coefficients of p(m + d)
        for k in range(n - 2, i - 1, -1):
            a[k] += m * a[k + 1]
    lo = a[0]
    hi = a[0]
    hk = F1
    for k in range(1, n):
        hk *= h
        term = a[k] * hk
        if k % 2 == 1:
            lo -= abs(term)
            hi += abs(term)
        elif term > 0:
            hi += term
        else:
            lo += term
    return QInterval(lo, hi)


def interval_cover_positive(
    p: Poly, a: Fraction, b: Fraction, min_depth: int = 6, max_depth: int = 40
) -> tuple[bool, Fraction]:
    """Independent of Sturm: prove p > 0 on [a, b] by a 1D outward-interval bisection cover.
    Returns (ok, certified lower bound of p on [a, b]). Every leaf has depth >= min_depth
    (this only tightens the reported lower bound; it is not needed for soundness)."""
    loc = compose_affine(p, a, b - a)
    stack = [(F0, F1, 0)]
    best: Fraction | None = None
    while stack:
        t0, t1, d = stack.pop()
        iv = poly_range(loc, t0, t1)
        if iv.lo > 0 and d >= min_depth:
            best = iv.lo if best is None else min(best, iv.lo)
        elif d >= max_depth:
            return False, F0
        else:
            m = (t0 + t1) / 2
            stack.append((t0, m, d + 1))
            stack.append((m, t1, d + 1))
    assert best is not None
    return True, best


def certify_pos(p: Poly, a: Fraction, b: Fraction) -> tuple[bool, Fraction]:
    """p > 0 on the closed interval [a, b]: rational Sturm AND independent interval cover."""
    ok_sturm = certify_poly_positive_on(p, a, b, True, True)
    ok_iv, lb = interval_cover_positive(p, a, b)
    return (ok_sturm and ok_iv), lb


def sq(v):
    return v.sqr() if isinstance(v, QInterval) else v * v


def derived_fields(phi, p1, p2, r, r1, r2, z, z1, z2, y):
    """f and its first/second partial derivatives written through the building blocks
    phi, phi', phi'', rt, rt', rt'' (functions of x) and zeta, zeta', zeta'' (functions of y).
    The SAME code is run (i) on exact MPoly arguments, where its output is compared with the
    exact polynomial partial derivatives of f on each patch, and (ii) on QInterval arguments
    in the Zone E branch-and-bound."""
    e = y - phi * z
    w = F1 - phi * z1
    g = sq(r) * Fraction(1, 4)
    g1 = (r * r1) * Fraction(1, 2)
    g2 = (sq(r1) + r * r2) * Fraction(1, 2)
    f = g + sq(e) * (C / 2)
    fx = g1 - (e * p1 * z) * C
    fy = (e * w) * C
    fxx = g2 + sq(p1 * z) * C - (e * z * p2) * C
    fxy = -((p1 * (z * w + e * z1)) * C)
    fyy = sq(w) * C - (e * phi * z2) * C
    return f, fx, fy, fxx, fxy, fyy


def dec(v: Fraction, digits: int = 6) -> str:
    return fmt_frac_dec(v, digits, "floor")


def record(led: CheckLedger, check_id: str, ok: bool, statement: str) -> bool:
    """[PASS] id | statement proved   or   [FAIL] id | NOT ESTABLISHED: statement."""
    return led.record(check_id, ok, statement if ok else "NOT ESTABLISHED: " + statement)


# ------------------------------------------------------------------------------
# Construction of the piecewise polynomials from the definition
# ------------------------------------------------------------------------------

class Ramp:
    def __init__(self) -> None:
        # rho' on the five x-pieces (global variable x)
        self.rhop = [
            Poly(()),
            compose_affine(S2, -RAMP_SCALE * XB[0], RAMP_SCALE).scale(Fraction(2)),
            Poly([Fraction(2)]),
            (P_ONE - compose_affine(S2, -RAMP_SCALE * XB[2], RAMP_SCALE)).scale(Fraction(2)),
            Poly(()),
        ]
        # rho(x) = int_{2/5}^x rho'
        self.rho = [Poly(())]
        for k in range(1, NX):
            a = XB[k - 1]
            A = antideriv(self.rhop[k])
            self.rho.append(A + Poly([self.rho[k - 1].eval(a) - A.eval(a)]))
        self.phi = [p.scale(H) for p in self.rho]
        self.phi1 = [p.deriv() for p in self.phi]
        self.phi2 = [p.deriv() for p in self.phi1]
        # T(x) = int_x^1 phi'^2, built from the right
        T = [Poly(())] * NX
        for k in range(NX - 2, -1, -1):
            b = XB[k]
            B = antideriv(self.phi1[k] * self.phi1[k])
            T[k] = Poly([T[k + 1].eval(b) + B.eval(b)]) - B
        self.T = T
        self.rt = [P_ID - T[k].scale(KAPPA) for k in range(NX)]
        self.rt1 = [p.deriv() for p in self.rt]
        self.rt2 = [p.deriv() for p in self.rt1]
        # zeta on the five y-pieces (global variable y)
        self.zeta = [
            Poly(()),
            P_ONE - compose_affine(S3, -CUT_SCALE * YB[2], -CUT_SCALE),   # 1 - S3((-y-1)/4)
            P_ONE,
            P_ONE - compose_affine(S3, -CUT_SCALE * YB[2], CUT_SCALE),    # 1 - S3((y-1)/4)
            Poly(()),
        ]
        self.zeta1 = [p.deriv() for p in self.zeta]
        self.zeta2 = [p.deriv() for p in self.zeta1]
        self.Delta = self.T[0].scale(KAPPA).eval(F0)   # T[0] is constant (checked later)

        # exact patch polynomials: f and its partial derivatives by exact differentiation
        Y = MPoly.var(2, 1)
        self.f: dict[tuple[int, int], MPoly] = {}
        self.fx: dict[tuple[int, int], MPoly] = {}
        self.fy: dict[tuple[int, int], MPoly] = {}
        self.fxx: dict[tuple[int, int], MPoly] = {}
        self.fxy: dict[tuple[int, int], MPoly] = {}
        self.fyy: dict[tuple[int, int], MPoly] = {}
        for i in range(NX):
            for j in range(NY):
                e = Y - mp_x(self.phi[i]) * mp_y(self.zeta[j])
                half_r = mp_x(self.rt[i]) * Fraction(1, 2)
                f = half_r * half_r + (e * e) * (C / 2)      # = rt^2/4 + (c/2) e^2
                self.f[i, j] = f
                self.fx[i, j] = mp_diff(f, 0)
                self.fy[i, j] = mp_diff(f, 1)
                self.fxx[i, j] = mp_diff(self.fx[i, j], 0)
                self.fxy[i, j] = mp_diff(self.fx[i, j], 1)
                self.fyy[i, j] = mp_diff(self.fy[i, j], 1)

    def x_interval(self, i: int) -> tuple[Fraction, Fraction]:
        assert 1 <= i <= 3
        return XB[i - 1], XB[i]

    def y_interval(self, j: int) -> tuple[Fraction, Fraction]:
        assert 1 <= j <= 3
        return YB[j - 1], YB[j]

    def pl_margin(self, i: int, j: int) -> MPoly:
        """(1/2)|grad f|^2 - q f as an exact polynomial on patch (i, j)."""
        return (self.fx[i, j] * self.fx[i, j] + self.fy[i, j] * self.fy[i, j]) * Fraction(1, 2) - self.f[i, j] * Q_PL

    def patches_at(self, xv: Fraction, yv: Fraction) -> list[tuple[int, int]]:
        xs = [i for i in range(NX) if (i == 0 or XB[i - 1] <= xv) and (i == NX - 1 or xv <= XB[i])]
        ys = [j for j in range(NY) if (j == 0 or YB[j - 1] <= yv) and (j == NY - 1 or yv <= YB[j])]
        return [(i, j) for i in xs for j in ys]


# ------------------------------------------------------------------------------
# Definition-level checks
# ------------------------------------------------------------------------------

def check_definition(R: Ramp, led: CheckLedger) -> None:
    ok = (
        R.rho[4] == P_ONE
        and R.T[0] == Poly([H * H * Fraction(442, 231)])
        and KAPPA == C / (2 * C - 1)
        and R.Delta == Fraction(4199, 519750000)
        and F0 < R.Delta < XB[0]
        and R.rt[0] == Poly([-R.Delta, F1])
        and R.rt[4] == P_ID
        and R.phi[0].is_zero()
        and R.phi[4] == Poly([H])
        and all(XB[k] < XB[k + 1] for k in range(len(XB) - 1))
        and all(YB[k] < YB[k + 1] for k in range(len(YB) - 1))
        and len(XB) == NX - 1 and len(YB) == NY - 1
    )
    record(
        led, "RAMP_DEF_CONSTANTS",
        ok,
        "rho(x)=1 for x>=1; int_{2/5}^1 rho'^2 = 442/231; kappa = 19/18 = c/(2c-1); "
        "Delta = kappa*H^2*442/231 = 4199/519750000 in (0, 2/5); rt(x) = x - Delta for x<=2/5, rt(x) = x for x>=1; "
        "phi = 0 for x<=2/5, phi = H for x>=1; breakpoints strictly increasing, so the 25 closed patches cover R^2",
    )

    ok = True
    for k in range(NX - 1):
        b = XB[k]
        for d in range(4):
            ok = ok and nth_deriv(R.phi[k], d).eval(b) == nth_deriv(R.phi[k + 1], d).eval(b)
            ok = ok and nth_deriv(R.rt[k], d).eval(b) == nth_deriv(R.rt[k + 1], d).eval(b)
    for k in range(NY - 1):
        b = YB[k]
        for d in range(4):
            ok = ok and nth_deriv(R.zeta[k], d).eval(b) == nth_deriv(R.zeta[k + 1], d).eval(b)
    ok = ok and compose_affine(R.zeta[1], F0, Fraction(-1)) == R.zeta[3]
    record(
        led, "RAMP_DEF_C3_GLUING",
        ok,
        "adjacent polynomial pieces of phi and rt agree in value and derivatives of order 1,2,3 at x = 2/5, 1/2, 9/10, 1; "
        "pieces of zeta agree to order 3 at y = -5, -1, 1, 5; zeta is even. Hence phi, rt, zeta in C^3(R), f in C^3(R^2), "
        "and on each CLOSED patch the gradient and Hessian of f equal those of the patch polynomial",
    )

    ok = all(R.rt1[k] == P_ONE + (R.phi1[k] * R.phi1[k]).scale(KAPPA) for k in range(NX))
    record(
        led, "RAMP_DEF_RT_DERIVATIVE",
        ok,
        "rt'(x) = 1 + kappa*phi'(x)^2 as an exact polynomial identity on each of the 5 x-pieces",
    )

    ok = True
    Y = MPoly.var(2, 1)
    for i in range(NX):
        for j in range(NY):
            vals = derived_fields(
                mp_x(R.phi[i]), mp_x(R.phi1[i]), mp_x(R.phi2[i]),
                mp_x(R.rt[i]), mp_x(R.rt1[i]), mp_x(R.rt2[i]),
                mp_y(R.zeta[j]), mp_y(R.zeta1[j]), mp_y(R.zeta2[j]), Y,
            )
            exact = (R.f[i, j], R.fx[i, j], R.fy[i, j], R.fxx[i, j], R.fxy[i, j], R.fyy[i, j])
            ok = ok and all(a == b for a, b in zip(vals, exact))
    record(
        led, "RAMP_DEF_DERIVATIVE_FORMULAS",
        ok,
        "on all 25 patches the building-block formulas for f, f_x, f_y, f_xx, f_xy, f_yy (function derived_fields, "
        "reused verbatim in the Zone E interval cover) equal the exact polynomial partial derivatives of the patch polynomial of f",
    )

    pts = R.patches_at(R.Delta, F0)
    ok = C > 0 and len(pts) == 1 and all(mp_eval(R.f[p], R.Delta, F0) == 0 for p in pts)
    record(
        led, "RAMP_INF_F_ZERO",
        ok,
        "f = (rt/2)^2 + (c/2)*(y - phi*zeta)^2 >= 0 on R^2 (sum of squares by construction, c > 0) and "
        "f(Delta, 0) = 0 exactly, so inf f = 0 and it is attained",
    )


# ------------------------------------------------------------------------------
# Zones A-D: exact algebra
# ------------------------------------------------------------------------------

def zone_A(R: Ramp, led: CheckLedger, cert: dict) -> None:
    X, Y = MPoly.vars(2)
    XD = X - R.Delta
    ok_h = True
    ok_p = True
    a_coef = (1 - 2 * Q_PL) / 8
    b_coef = C * (C - Q_PL) / 2
    for j in range(NY):
        ok_form = R.f[0, j] == XD * XD * Fraction(1, 4) + Y * Y * (C / 2)
        hxx, hxy, hyy = mp_const(R.fxx[0, j]), mp_const(R.fxy[0, j]), mp_const(R.fyy[0, j])
        h = (
            ok_form and hxx is not None and hyy is not None and hxy == 0
            and F0 < hxx < L_SMOOTH and F0 < hyy < L_SMOOTH
        )
        p = ok_form and R.pl_margin(0, j) == XD * XD * a_coef + Y * Y * b_coef and a_coef >= 0 and b_coef >= 0
        if h:
            cert[0, j].add("HESS")
        if p:
            cert[0, j].add("PL")
        ok_h = ok_h and h
        ok_p = ok_p and p
    record(
        led, "RAMP_ZONE_A_HESSIAN",
        ok_h,
        f"x <= 2/5, all y: f = (x-Delta)^2/4 + (c/2)y^2 exactly, Hess f = diag(1/2, {C}) (constant), so {HESS_STMT}",
    )
    record(
        led, "RAMP_ZONE_A_PL",
        ok_p,
        f"x <= 2/5, all y: (1/2)|grad f|^2 - q f = ({a_coef})*(x-Delta)^2 + ({b_coef})*y^2 (exact identity, q = {Q_PL}), "
        "both coefficients >= 0, hence >= 0 (non-strict: for q = 1/2 the first coefficient is 0 and equality holds exactly on y = 0)",
    )


def zone_B(R: Ramp, led: CheckLedger, cert: dict) -> None:
    X, Y = MPoly.vars(2)
    ok_h = True
    ok_p = True
    a_coef = (1 - 2 * Q_PL) / 8
    lb_h: list[Fraction] = []
    lb_p: list[Fraction] = []
    for j in range(NY):
        E = P_ID - R.zeta[j].scale(H)                # E(y) = y - H*zeta(y)
        E1 = E.deriv()
        ok_form = R.f[4, j] == X * X * Fraction(1, 4) + mp_y(E * E) * (C / 2)
        hxx, hxy = mp_const(R.fxx[4, j]), mp_const(R.fxy[4, j])
        fyy_p = mp_as_poly(R.fyy[4, j], 1)
        K = (E1 * E1).scale(C) - Poly([Q_PL])         # c*E'^2 - q
        h = ok_form and hxx is not None and F0 < hxx < L_SMOOTH and hxy == 0 and fyy_p is not None
        p = ok_form and a_coef >= 0 and R.pl_margin(4, j) == X * X * a_coef + mp_y(E * E * K) * (C / 2)
        if 1 <= j <= 3:
            ya, yb = R.y_interval(j)
            if h:
                o1, l1 = certify_pos(fyy_p, ya, yb)
                o2, l2 = certify_pos(Poly([L_SMOOTH]) - fyy_p, ya, yb)
                h = o1 and o2
                lb_h += [l1, l2]
            o3, l3 = certify_pos(K, ya, yb)
            p = p and o3
            lb_p.append(l3)
        else:
            h = h and fyy_p.deg <= 0 and F0 < fyy_p.eval(F0) < L_SMOOTH
            p = p and K.deg <= 0 and K.eval(F0) > 0
        if h:
            cert[4, j].add("HESS")
        if p:
            cert[4, j].add("PL")
        ok_h = ok_h and h
        ok_p = ok_p and p
    record(
        led, "RAMP_ZONE_B_HESSIAN",
        ok_h,
        "x >= 1, all y: f = x^2/4 + (c/2)E(y)^2 with E = y - H*zeta(y) exactly; Hess f = diag(1/2, f_yy(y)); "
        f"f_yy = {C} (constant) for y <= -5 and y >= 5; on each of [-5,-1], [-1,1], [1,5]: f_yy > 0 and L - f_yy > 0 by Sturm + "
        f"interval cover (certified: min(f_yy, L - f_yy) >= {dec(min(lb_h)) if lb_h else 'n/a'}); so {HESS_STMT}",
    )
    record(
        led, "RAMP_ZONE_B_PL",
        ok_p,
        f"x >= 1, all y: (1/2)|grad f|^2 - q f = ({a_coef})*x^2 + (c/2)*E(y)^2*(c*E'(y)^2 - q) (exact identity, q = {Q_PL}), "
        "first coefficient >= 0; c*E'^2 - q = c - q > 0 (constant) for y <= -5 and y >= 5, and c*E'^2 - q > 0 on each of "
        f"[-5,-1], [-1,1], [1,5] by Sturm + interval cover (certified >= {dec(min(lb_p)) if lb_p else 'n/a'}); "
        "hence >= 0 (non-strict: equality where E(y) = 0, e.g. at y = H)",
    )


def zone_C(R: Ramp, led: CheckLedger, cert: dict) -> None:
    X, Y = MPoly.vars(2)
    ok_h = True
    ok_p = True
    b_coef = C * (C - Q_PL) / 2
    lbs: list[Fraction] = []
    for i in (1, 2, 3):
        xa, xb = R.x_interval(i)
        kp2 = (R.phi1[i] * R.phi1[i]).scale(KAPPA)               # kappa*phi'^2
        W = R.rt1[i] * R.rt1[i] - Poly([2 * Q_PL])               # rt'^2 - 2q
        ok_W = (W == Poly([1 - 2 * Q_PL]) + kp2 * (Poly([Fraction(2)]) + kp2)) and (1 - 2 * Q_PL) >= 0 and KAPPA > 0
        for j in (0, 4):
            ok_form = R.f[i, j] == mp_x(R.rt[i] * R.rt[i]) * Fraction(1, 4) + Y * Y * (C / 2)
            gpp = mp_as_poly(R.fxx[i, j], 0)
            hyy = mp_const(R.fyy[i, j])
            h = ok_form and gpp is not None and mp_const(R.fxy[i, j]) == 0 and hyy is not None and F0 < hyy < L_SMOOTH
            if h:
                o1, l1 = certify_pos(gpp, xa, xb)
                o2, l2 = certify_pos(Poly([L_SMOOTH]) - gpp, xa, xb)
                h = o1 and o2
                lbs += [l1, l2]
            p = (
                ok_form and ok_W and b_coef >= 0
                and R.pl_margin(i, j) == mp_x(R.rt[i] * R.rt[i] * W) * Fraction(1, 8) + Y * Y * b_coef
            )
            if h:
                cert[i, j].add("HESS")
            if p:
                cert[i, j].add("PL")
            ok_h = ok_h and h
            ok_p = ok_p and p
    record(
        led, "RAMP_ZONE_C_HESSIAN",
        ok_h,
        f"2/5 <= x <= 1, |y| >= 5: f = g(x) + (c/2)y^2 exactly, Hess f = diag(g''(x), {C}); g'' > 0 and L - g'' > 0 on each of "
        "[2/5,1/2], [1/2,9/10], [9/10,1] by Sturm + interval cover "
        f"(certified: min(g'', L - g'') >= {dec(min(lbs)) if lbs else 'n/a'}); so {HESS_STMT}",
    )
    record(
        led, "RAMP_ZONE_C_PL",
        ok_p,
        f"2/5 <= x <= 1, |y| >= 5: (1/2)|grad f|^2 - q f = (1/8)*rt^2*(rt'^2 - 2q) + ({b_coef})*y^2 and "
        f"rt'^2 - 2q = (1-2q) + kappa*phi'^2*(2 + kappa*phi'^2) (exact identities, q = {Q_PL}; 1-2q >= 0, kappa > 0, "
        "c(c-q)/2 >= 0), hence >= 0 (non-strict)",
    )


def zone_D(R: Ramp, led: CheckLedger, cert: dict) -> None:
    Y = MPoly.var(2, 1)
    ok_h = True
    ok_p = True
    lbs: list[Fraction] = []
    j = 2
    ya, yb = R.y_interval(j)
    for i in (1, 2, 3):
        xa, xb = R.x_interval(i)
        fxx, fxy, fyy = R.fxx[i, j], R.fxy[i, j], R.fyy[i, j]
        hyy = mp_const(fyy)
        det_lo = fxx * fyy - fxy * fxy                               # det Hess f
        det_hi = (L_SMOOTH - fxx) * (L_SMOOTH - fyy) - fxy * fxy     # det (L*I - Hess f)
        h = (
            hyy is not None and F0 < hyy < L_SMOOTH
            and mp_deg(det_lo, 1) <= 1 and mp_deg(det_hi, 1) <= 1    # affine in y
        )
        if h:
            for m in (det_lo, det_hi):
                for yv in (ya, yb):
                    o, lb = certify_pos(mp_fix_y(m, yv), xa, xb)
                    h = h and o
                    lbs.append(lb)
        # PL: exact sum-of-squares identity (specific to q = 1/2, kappa = c/(2c-1))
        N = R.fx[i, j] * R.fx[i, j] + R.fy[i, j] * R.fy[i, j] - R.f[i, j] * (2 * Q_PL)   # |grad f|^2 - 2q f
        p1 = mp_x(R.phi1[i])
        u = Y - mp_x(R.phi[i])
        rt = mp_x(R.rt[i])
        g1 = rt * mp_x(R.rt1[i]) * Fraction(1, 2)
        d0 = C * C - C / 2
        D = p1 * p1 * (C * C) + d0                                   # D(x) = c^2 phi'^2 + c^2 - c/2
        sos = (D * u - g1 * p1 * C) * (D * u - g1 * p1 * C) \
            + (rt * Fraction(1, 2)) * (rt * Fraction(1, 2)) * (p1 * p1) * (p1 * p1) * (C * C * KAPPA / 2)
        p = (
            Q_PL == Fraction(1, 2) and d0 > 0 and KAPPA > 0
            and R.zeta[j] == P_ONE
            and D * N == sos
        )
        if h:
            cert[i, j].add("HESS")
        if p:
            cert[i, j].add("PL")
        ok_h = ok_h and h
        ok_p = ok_p and p
    record(
        led, "RAMP_ZONE_D_HESSIAN",
        ok_h,
        f"2/5 <= x <= 1, |y| <= 1: f_yy = {C} in (0, L); det Hess f and det(L*I - Hess f) are polynomials of degree <= 1 in y, "
        "and both are > 0 at y = -1 and at y = +1 for all x in each of [2/5,1/2], [1/2,9/10], [9/10,1] (Sturm + interval cover; "
        f"certified >= {dec(min(lbs)) if lbs else 'n/a'}), hence > 0 for all |y| <= 1; by Sylvester {HESS_STMT}",
    )
    record(
        led, "RAMP_ZONE_D_PL",
        ok_p,
        "2/5 <= x <= 1, |y| <= 1 (zeta = 1, u = y - phi): exact polynomial identity "
        "D*(|grad f|^2 - f) = (D*u - c*g'*phi')^2 + (c^2*kappa/2)*(rt/2)^2*(phi'^2)^2 with D = c^2*phi'^2 + c^2 - c/2 > 0, "
        "hence (1/2)|grad f|^2 - (1/2) f >= 0 (non-strict)",
    )


# ------------------------------------------------------------------------------
# Zone E: adaptive outward-interval branch-and-bound on the compact strips
# ------------------------------------------------------------------------------

E_NAMES = ["f_yy", "det Hess f", "L - f_yy", "det(L*I - Hess f)", "(1/2)|grad f|^2 - q f"]
E_CLAIM = ["HESS", "HESS", "HESS", "HESS", "PL"]
E_MIN_DEPTH = 8    # every leaf is at least this deep (tightens the reported bounds only)
E_MAX_DEPTH = 30


def cover_patch_E(R: Ramp, i: int, j: int) -> tuple[set[str], int, Fraction, list[Fraction | None], dict[str, str]]:
    """Cover X_i x Y_j (local coordinates (t, s) in [0,1]^2) by closed boxes on each of which the
    strict inequalities of every still-active claim hold. A claim ("HESS": the four Sylvester
    inequalities, "PL": the PL margin) is dropped, with the offending box recorded, as soon as a box
    of maximal depth fails it; the cover then continues for the other claim only.
    Returns (claims certified on the whole patch, #leaves, total leaf area, min lower bounds, failures)."""
    xa, xb = R.x_interval(i)
    ya, yb = R.y_interval(j)
    loc_x = [compose_affine(p, xa, xb - xa) for p in (R.phi[i], R.phi1[i], R.phi2[i], R.rt[i], R.rt1[i], R.rt2[i])]
    loc_y = [compose_affine(p, ya, yb - ya) for p in (R.zeta[j], R.zeta1[j], R.zeta2[j])]
    half = Fraction(1, 2)
    mins: list[Fraction | None] = [None] * 5
    active = {"HESS", "PL"}
    failures: dict[str, str] = {}
    leaves = 0
    area = F0
    stack = [(F0, F1, F0, F1, 0)]
    while stack and active:
        t0, t1, s0, s1, d = stack.pop()
        bx = [poly_range(p, t0, t1) for p in loc_x]
        by = [poly_range(p, s0, s1) for p in loc_y]
        yiv = QInterval(ya + (yb - ya) * s0, ya + (yb - ya) * s1)
        f, fx, fy, fxx, fxy, fyy = derived_fields(*bx, *by, yiv)
        fxy2 = sq(fxy)
        lows = [
            fyy.lo,
            (fxx * fyy - fxy2).lo,
            (L_SMOOTH - fyy).lo,
            ((L_SMOOTH - fxx) * (L_SMOOTH - fyy) - fxy2).lo,
            ((sq(fx) + sq(fy)) * half - f * Q_PL).lo,
        ]
        bad = [k for k in range(5) if E_CLAIM[k] in active and lows[k] <= 0]
        if not bad and d >= E_MIN_DEPTH:
            leaves += 1
            area += (t1 - t0) * (s1 - s0)
            for k in range(5):
                mins[k] = lows[k] if mins[k] is None else min(mins[k], lows[k])
            continue
        if bad and d >= E_MAX_DEPTH:
            for claim in sorted({E_CLAIM[k] for k in bad}):
                active.discard(claim)
                failures[claim] = (
                    f"no certificate on box x in [{xa + (xb - xa) * t0}, {xa + (xb - xa) * t1}], "
                    f"y in [{yiv.lo}, {yiv.hi}] for: {', '.join(E_NAMES[k] for k in bad if E_CLAIM[k] == claim)}"
                )
            stack.append((t0, t1, s0, s1, d))     # re-test this box for the remaining claim (if any)
            continue
        # bisect the longer side in physical units
        if (yb - ya) * (s1 - s0) >= (xb - xa) * (t1 - t0):
            m = (s0 + s1) / 2
            stack.append((t0, t1, s0, m, d + 1))
            stack.append((t0, t1, m, s1, d + 1))
        else:
            m = (t0 + t1) / 2
            stack.append((t0, m, s0, s1, d + 1))
            stack.append((m, t1, s0, s1, d + 1))
    if stack or area != 1:          # incomplete tiling: nothing is certified on this patch
        for claim in sorted(active):
            failures.setdefault(claim, "leaf boxes do not tile the patch")
        active = set()
    return active, leaves, area, mins, failures


def zone_E(R: Ramp, led: CheckLedger, cert: dict) -> None:
    total_leaves = 0
    gmins: list[Fraction | None] = [None] * 5
    msgs: dict[str, list[str]] = {"HESS": [], "PL": []}
    for i in (1, 2, 3):
        for j in (1, 3):
            good, leaves, _area, mins, failures = cover_patch_E(R, i, j)
            total_leaves += leaves
            for claim in ("HESS", "PL"):
                if claim in good:
                    cert[i, j].add(claim)
                else:
                    msgs[claim].append(f"patch ({X_NAMES[i]}, {Y_NAMES[j]}): {failures.get(claim, 'not certified')}")
            for k in range(5):
                if E_CLAIM[k] in good and mins[k] is not None:
                    gmins[k] = mins[k] if gmins[k] is None else min(gmins[k], mins[k])
    if not msgs["HESS"]:
        bounds = "; ".join(f"{E_NAMES[k]} >= {dec(gmins[k])}" for k in range(4))
        record(
            led, "RAMP_ZONE_E_HESSIAN", True,
            f"2/5 <= x <= 1, 1 <= |y| <= 5: {total_leaves} closed boxes tiling the 6 patches exactly (leaf areas sum to the patch "
            "area); on every box the outward enclosures give f_yy > 0, det Hess f > 0, L - f_yy > 0, det(L*I - Hess f) > 0; "
            f"by Sylvester {HESS_STMT}. Certified lower bounds: {bounds}",
        )
    else:
        record(led, "RAMP_ZONE_E_HESSIAN", False, "2/5 <= x <= 1, 1 <= |y| <= 5: 0 < Hess f < L*I: " + " || ".join(msgs["HESS"]))
    if not msgs["PL"]:
        record(
            led, "RAMP_ZONE_E_PL", True,
            f"2/5 <= x <= 1, 1 <= |y| <= 5: on every one of {total_leaves} closed boxes tiling the 6 patches exactly the outward "
            f"enclosure gives (1/2)|grad f|^2 - q f >= {dec(gmins[4])} > 0 (strict, q = {Q_PL})",
        )
    else:
        record(led, "RAMP_ZONE_E_PL", False, "2/5 <= x <= 1, 1 <= |y| <= 5: (1/2)|grad f|^2 - q f > 0: " + " || ".join(msgs["PL"]))


# ------------------------------------------------------------------------------
# (c) Starting point and ratio
# ------------------------------------------------------------------------------

def check_start_point(R: Ramp, led: CheckLedger) -> None:
    x0 = (XB[3], H)
    p0 = R.patches_at(*x0)
    f0s = {mp_eval(R.f[p], *x0) for p in p0}
    g0s = {(mp_eval(R.fx[p], *x0), mp_eval(R.fy[p], *x0)) for p in p0}
    ok = len(p0) == 2 and f0s == {Fraction(1, 4)} and g0s == {(Fraction(1, 2), F0)}
    record(
        led, "RAMP_START_POINT",
        ok,
        "x0 = (1, H) = (1, 1/500): f(x0) = 1/4 and grad f(x0) = (1/2, 0) exactly (evaluated on both patches containing x0)",
    )
    if not ok:
        record(led, "RAMP_RATIO", False, "ratio (start point check failed)")
        return
    gx, gy = next(iter(g0s))
    x1 = (x0[0] - GAMMA * gx, x0[1] - GAMMA * gy)
    p1 = R.patches_at(*x1)
    f1s = {mp_eval(R.f[p], *x1) for p in p1}
    ok = x1 == (XB[0], H) and len(p1) == 2 and len(f1s) == 1
    f1 = next(iter(f1s))
    ratio = f1 / Fraction(1, 4)
    closed = (Fraction(2, 5) - R.Delta) ** 2 + Fraction(19, 10) * H * H
    cusp = (1 - GAMMA * Q_PL) ** 2
    ok = ok and ratio == closed and ratio > RATIO_TARGET and RATIO_TARGET > cusp and cusp == Fraction(4, 25)
    record(
        led, "RAMP_RATIO",
        ok,
        f"x1 = x0 - (6/5)*grad f(x0) = (2/5, H); f(x1)/f(x0) = (2/5 - Delta)^2 + (19/10)H^2 = {ratio.numerator}/{ratio.denominator} "
        f"in [{fmt_frac_dec(ratio, 18, 'floor')}, {fmt_frac_dec(ratio, 18, 'ceil')}] > 0.160001136958 > 4/25 = (1 - gamma*q)^2",
    )


# ------------------------------------------------------------------------------
# main
# ------------------------------------------------------------------------------

def main() -> int:
    t_start = monotonic_ns()
    print("=" * 78)
    print("RAMP COVER — global interval/algebraic cover for Witness 1 (Theorem thm:L6-ramp)")
    print(f"constants: q = {Q_PL}, L = {L_SMOOTH}, gamma = {GAMMA}, c = {C}, H = {H}, kappa = {KAPPA}")
    print("=" * 78, flush=True)
    led = CheckLedger()

    ok_audit, detail = self_audit(os.path.abspath(__file__))
    record(led, "RAMP_SELF_AUDIT_ZERO_FLOAT", ok_audit, detail)

    R = Ramp()
    cert: dict[tuple[int, int], set[str]] = {(i, j): set() for i in range(NX) for j in range(NY)}

    check_definition(R, led)
    zone_A(R, led, cert)
    zone_B(R, led, cert)
    zone_C(R, led, cert)
    zone_D(R, led, cert)
    zone_E(R, led, cert)

    missing = [
        (i, j, need)
        for i in range(NX) for j in range(NY) for need in ("HESS", "PL")
        if need not in cert[i, j]
    ]
    for i, j, need in missing:
        what = "0 < Hess f < L*I" if need == "HESS" else "(1/2)|grad f|^2 >= q f"
        print(f"[NOT COVERED] patch {{{X_NAMES[i]}}} x {{{Y_NAMES[j]}}}: {what}", flush=True)
    record(
        led, "RAMP_COVER_COMPLETE",
        not missing,
        "each of the 25 closed patches {x<=2/5, [2/5,1/2], [1/2,9/10], [9/10,1], x>=1} x {y<=-5, [-5,-1], [-1,1], [1,5], y>=5}, "
        f"whose union is R^2, carries both a Hessian certificate ({HESS_STMT}) and a PL certificate "
        f"((1/2)|grad f|^2 - q f >= 0, q = {Q_PL})" if not missing else f"{len(missing)} patch claims not covered",
    )

    check_start_point(R, led)

    passed, total = led.summary()
    print("-" * 78)
    print(f"elapsed: {fmt_ms(monotonic_ns() - t_start)}")
    print(f"RAMP COVER SUMMARY: {passed}/{total} PASSED")
    return 0 if (passed == total and not missing) else 1


if __name__ == "__main__":
    sys.exit(main())

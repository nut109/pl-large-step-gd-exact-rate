#!/usr/bin/env python3
"""
Function-level certificate for ALL polygon witnesses of BOTH Stack A and Stack B (plus the
two Stack A convex Moreau-polyline witnesses and the Stack B ArcPlusRay convex polygon
witness).                                                   code/certify_polygon_function.py
============================================================================================
The verifiers code/certify_exact.py, code/certify_exact_ext.py, code/verify_cross_check.py,
and code/verify_cross_check_ext.py check, for each polygon witness, the HYPOTHESES of
Theorem thm:L6-cvx-poly / Theorem thm:L6-ncvx-poly / L7 Part (3) and then evaluate a
closed-form ratio.  That those hypotheses imply 1-smoothness, (convexity) and the q-PL
inequality is the content of the theorems and is not re-checked there.

This script verifies ALL 18 witness FUNCTIONS themselves on all of R^2, in exact rational
arithmetic (fractions.Fraction and int only; no IEEE-754 float anywhere; Stack B's finite
Decimal vertices are converted losslessly via Fraction(d)).  It does NOT use conditions
(2)-(4) of the theorems, nor their closed forms m_k, P_k, m_proj, nor the 6-stratum
ArcPlusRay bounds.

The functions (K = conv(V), V = (v_0, ..., v_{N-1}) rational, v_0 = (0,0), clockwise,
d_k = v_{k+1} - v_k, nu_k = (-d_k[2], d_k[1]) the outward normal of e_k = [v_k, v_{k+1}]):

  convex witness     f(x) = c0 + x_1 - 1/2 + (1/2) dist(x - e1, K)^2,            y := x - e1
  nonconvex witness  f(x) = A - (1/2)|x - zc|^2 + (1/4) dist(2x - zc, K)^2,      y := 2x - zc
                     zc = (2,0),  A = (1/4) max_k |v_k - zc|^2.

Regions (in the variable y), 2N+1 closed convex sets:
  interior   K itself                                         nearest point z(y) = y
  edge k     { v_k + a d_k + b nu_k : 0 <= a <= 1, b >= 0 }   z(y) = v_k + a d_k
  vertex k   { v_k + l1 nu_{k-1} + l2 nu_k : l1, l2 >= 0 }    z(y) = v_k
On each region f is ONE rational quadratic polynomial in x, built here from the definition
as  f = base(x) + coef * |y - z(y)|^2  with the affine nearest-point map z of that region.

Machine-checked per witness (all exact):
  POLYGON     all-pairs strict convexity (the hypothesis of Lemma lem:L6-poly), re-derived.
  PROJECTION  on every region the claimed nearest point is Pi_K(y): z(y) in K, the residual
              y - z(y) equals b*nu_k (edge) resp. l1*nu_{k-1} + l2*nu_k (vertex) as an
              identity in the region coordinates, and <y - z, v_j - z> <= 0 for all j
              (reduced, with <nu_k, d_k> = 0 checked, to sign conditions on N^2 numbers).
  DEFINITION  the region polynomials agree with a direct evaluation of the definition
              (segment-by-segment distance) at sample points in the regions.
  GLUE_C1     value and gradient of the two polynomials coincide identically along every
              shared boundary line (interior/edge k along e_k; edge k / vertex k and
              edge k / vertex k+1 along the rays), and at every vertex for all four regions
              that meet there.
  HESSIAN     the constant Hessian of every region polynomial satisfies 0 <= H <= I (convex
              witness) resp. -I <= H <= I (nonconvex witness).
  PL          exact minimum of (1/2)|grad f|^2 - q f over every region (see below) is >= 0.
              (The minimum over R^2 is necessarily 0: the margin vanishes at the minimiser
              of f.  The log therefore also reports on how many regions the region minimum
              is exactly 0 and the least non-zero region minimum.)
  INF_ZERO    exact minimum of f over every region is >= 0 and the value 0 is attained.
  START/RATIO f(x0), grad f(x0) = e1, x1 = x0 - gamma*grad f(x0), f(x1) and f(x1)/f(x0),
              from the polynomial of every region containing the point (regions located by
              exact inequalities), compared for exact equality with the ratio returned by
              the existing verifier for the same polygon.

Exact minimisation of a bivariate rational quadratic G over a region:
  * interior K (compact): the minimum is the least of the exact 1-D minima on the N edges
    and, when the quadratic form is positive definite, of the stationary point if it lies
    in K;
  * edge region (a,b) in [0,1] x [0,inf): G is bounded below when the coefficient of b^2
    is > 0 (checked; or = 0 with a non-negative b-slope on [0,1]); the minimum is the least
    of the exact 1-D minima on the segment b = 0 and on the rays a = 0, a = 1 and, when the
    form is positive definite, of the stationary point if it lies in the open region;
  * vertex region (l1,l2) in the closed quadrant: G is coercive when its quadratic form is
    strictly copositive (checked); the minimum is the least of the exact 1-D minima on the
    two rays and of the stationary point as above.
  If the form is not positive definite, no interior minimiser needs to be examined: an
  interior minimiser has zero gradient and a positive semidefinite Hessian; if the Hessian
  is singular G is constant on a line through that point, and none of the regions contains
  a full line, so the same value occurs on the boundary.

Standard facts used and NOT machine-checked (printed again in the log):
  (T1) Structure of a convex polygon: for V passing the all-pairs test, the boundary of
       K = conv(V) is the union of the edges e_k, and the normal cone of K is {0} in the
       interior, R_{>=0} nu_k on relint(e_k), cone{nu_{k-1}, nu_k} at v_k (the conclusion
       of Lemma lem:L6-poly).  With existence of the nearest point of a closed convex set
       and y - Pi_K(y) in N_K(Pi_K(y)), every y lies in one of the 2N+1 regions.
  (T2) z in K and <y - z, w - z> <= 0 for all w in K imply z = Pi_K(y) (unique); by
       linearity it suffices to test the vertices w = v_j.
  (T3) A function equal to a polynomial on each of finitely many closed convex sets
       covering R^2, with equal gradients wherever two of the sets meet, is C^1; a segment
       [x, x+h] meets each piece in an interval, so grad f(x+h) - grad f(x) is the sum of
       the integrals of H_piece*h over these intervals.  If all piece Hessians satisfy
       m*I <= H <= M*I this gives <grad f(x+h) - grad f(x), h> >= m|h|^2 and
       |grad f(x+h) - grad f(x)| <= max(|m|,|M|)*|h|.  Hence 0 <= H <= I gives a convex
       function with 1-Lipschitz gradient and -I <= H <= I gives a 1-Lipschitz gradient.
       (Two regions can only meet on the checked lines/points: their nearest points
       coincide by (T2), and the strict all-pairs inequalities make non-adjacent faces
       disjoint.  For the Moreau polylines: the pair (g, z) of a point x is unique by
       (T6), so two regions meet only where their dual faces and their simplices meet.)
  (T4) Weierstrass / coercivity (a continuous function that is coercive on a closed set
       attains its minimum; Frank-Wolfe theorem for the degenerate case), the second-order
       necessary condition at an interior minimiser, and minimisation of a univariate
       quadratic on an interval or a ray.
  (T5) A symmetric 2x2 matrix is positive semidefinite iff its diagonal entries and its
       determinant are >= 0.

Third form: the two convex "Moreau polyline" witnesses of code/certify_exact_ext.py
---------------------------------------------------------------------------------
(certify_convex_moreau_witness_zero_float; 4097 points each).  These are NOT of the two
polygon forms: the potential is not c0 + z_1 but a piecewise-linear convex function,
    f(x) = sup_g [ <x,g> - |g|^2/2 - h(g) ],   h(g) = max_j ( <V_j, g> - P_j ),
         = min over the simplex of  sum_j l_j P_j + |x - sum_j l_j V_j|^2 / 2,
and the existing verifier certifies them by a different argument (a step recurrence
dp_k^2 >= 2*qt*ds_k^2*P_k for PL and a Fenchel-dual LOWER bound for f(x1)); the points V_j
are not even in convex position.  They are verified here as functions as well:

  COMPLEX   The cells C_j = {g : j attains the max in h(g)} form the power diagram of the
            lifted points; its dual is the lower convex hull of the points (V_j, P_j) in
            R^3.  A candidate triangulation T is produced by an UNTRUSTED incremental hull
            routine and then certified from scratch: (i) every triangle F is counter-
            clockwise and its plane (gradient g_F) lies on or below ALL lifted points, with
            exactly its 3 vertices on it (exact evaluation at all points; a bounding-box
            tree skips a block of points only when an exact upper bound proves all of them
            strictly below); so F's vertices are exactly the active set at g_F; (ii) every
            edge {i,j} of T lies in two triangles with third vertices on opposite sides, and
            then C_i n C_j is exactly the segment [g_F', g_F] of the bisector (the third
            vertices cut the bisector off on both sides; convexity of cells gives the
            segment), or in one triangle, and then C_i n C_j is exactly the ray g_F + R>=0*w,
            w the outward normal (all points are checked to lie on the inner side);
            (iii) the triangles around every vertex j form one closed cycle winding exactly
            once, or one fan spanning an angle <= pi; by (T7) C_j is then the convex polygon
            with vertices g_F (F around j), plus the two end rays in the fan case;
            (iv) every point that is not a vertex of T lies in a triangle of T (it then
            never is the only maximiser).
            Elementary consequences used: in the interior of C_j only j is active (another
            active i would put g on the bisector of i and j, a supporting line of C_j); in
            the relative interior of a dual segment/ray exactly {i,j} are active (an index
            active there is active at the end point(s), where the active set is known).
  DUALITY   On every region  x = z + g  with
              cell  j     : z = V_j,              g in C_j              f = P_j + |x-V_j|^2/2
              edge {i,j}  : z in [V_i, V_j],      g in C_i n C_j
              face  F     : z in the triangle F,  g = g_F               f affine
            the primal value at the region's convex combination and the dual value at the
            region's g are the same polynomial in x (checked as a polynomial identity); by
            weak duality (T6) f equals it there.  By (T6) the regions cover R^2.
  then DEFINITION_SAMPLES (primal value = dual value with h evaluated over all points),
  GLUE_C1, HESSIAN (0 <= H <= I), PL and INF_ZERO (exact minimum over every region: cells
  are convex polygons, possibly unbounded with a positive definite form; edge regions are
  parallelograms or half-strips; face regions carry an affine function), START/RATIO exactly
  as for the polygons.  Here x0 = V_N + (g0x, 0) with g0x as in the existing verifier, and
  the EXACT ratio f(x1)/f(x0) is compared with the existing Fenchel lower bound ratio_lb
  (required: exact >= ratio_lb; they cannot be equal in general because ratio_lb is
  evaluated at a rounded dual vector).

  Additional standard facts for this form, NOT machine-checked:
  (T6) for every x the strictly concave, coercive function g -> <x,g> - |g|^2/2 - h(g) has
       a unique maximiser g, and x - g belongs to the subdifferential of h at g, which is
       conv{V_j : j active at g}; weak duality: sum l_j P_j + |x - sum l_j V_j|^2/2 >=
       <x,g> - |g|^2/2 - h(g) for every l in the simplex and every g.
  (T7) if the inward normals of half-planes H_1..H_m are in strictly increasing angular
       order and wind once around the origin (resp. span an angle <= pi), and the
       intersection points w_a of consecutive boundary lines all lie in Q = H_1 n ... n H_m,
       then Q is the convex polygon with vertices w_a (resp. the unbounded convex polygon
       bounded by the chain of the w_a and the two end rays).

Fourth form: Stack B's ArcPlusRay convex polygon witness (code/verify_cross_check_ext.py)
-----------------------------------------------------------------------------------------
(certify_arc_plus_ray_convex_polygon; N = 162 vertices).  Here the potential on K = conv(V) is
    psi(v) = c0 + v_1 + (qt / (2*|d_m|^2)) (<v - v_m, d_m>_+)^2 + iota_K(v),
    c0 = -v_{m+1,1} - (qt/2) |d_m|^2,   m = N - 2,   d_m = v_{m+1} - v_m,
which is EXACTLY rational (no square roots).  With y = x - e1,
    f(x) = c0 + x_1 - 1/2 + min_{v in K} [ (qt/(2*|d_m|^2))(<v - v_m, d_m>_+)^2 + |y - v|^2/2 ].
Splitting K along the exact rational line <v - v_m, d_m> = 0 at the closing-chord cut point
v_cut in relint([v_{m+1}, v_0]) partitions K into K_- (alpha <= 0) and triangle K_+ (alpha >= 0).
With the piecewise-affine map M(v) = v + qt * (<v - v_m, d_m>_+ / |d_m|^2) * d_m, the KKT
condition y - M(v*) in N_K(v*) partitions R^2 into 2N+3 closed convex regions (K_-, M(K_+),
N+1 edge half-strips, N vertex quadrants) on each of which v*(y) is exact affine and f(x) is
one exact rational quadratic polynomial.  All 2N+3 regions are certified for KKT optimality,
direct-definition agreement, C^1 gluing, 0 <= Hess f <= I, global q-PL, inf f = 0, and exact
ratio inside Stack B's 85-digit outward enclosure.

Witness set: every witness passed by BOTH Stack A drivers (certify_exact.run_all_7_rational_witnesses,
certify_exact_ext.run_ncvx_vs_cvx_witness, certify_exact_ext.run_L7_convex_witnesses: 9 witnesses)
AND Stack B drivers (verify_cross_check.verify_all_7_rational_witnesses,
verify_cross_check_ext.run_ext_b_suite_1_l7_witnesses: 9 witnesses) to one of their witness
certify functions (18 witnesses total).  Stack A polygons are rebuilt from the parameter table AND
captured from the drivers (both must coincide); Stack A Moreau polylines and all 9 Stack B
polygons are captured directly from the drivers (finite Decimals converted losslessly to Fraction).
A captured witness that is of none of the four forms, or that cannot be certified, is reported as
"[NOT COVERED] ..." (never skipped silently) and makes the exit status non-zero.  Witness 1
(the C^3 ramp) is covered by code/certify_ramp_cover.py and is not treated here.

Exit status 0 only if every check passed and nothing is [NOT COVERED].
"""

import ast
import contextlib
import io
import os
import sys
from decimal import Decimal
from fractions import Fraction
from time import monotonic_ns

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import certify_exact as stack_a              # noqa: E402  (builders + driver; main() there is guarded)
import certify_exact_ext as stack_a_ext      # noqa: E402
import verify_cross_check as stack_b         # noqa: E402
import verify_cross_check_ext as stack_b_ext # noqa: E402

F0 = Fraction(0)
F1 = Fraction(1)
F2 = Fraction(2)
HALF = Fraction(1, 2)
QUARTER = Fraction(1, 4)
ZC = (F2, F0)                 # centre z_c of the nonconvex witness
E1 = (F1, F0)                 # x0 = e1 and claimed gradient at x0

TRUSTED_FACTS = [
    "(T1) convex-polygon structure: for V passing the all-pairs test, bd K = union of the edges e_k and "
    "N_K = {0} / R>=0*nu_k / cone{nu_{k-1},nu_k} (conclusion of Lemma lem:L6-poly); with existence of "
    "Pi_K(y) and y - Pi_K(y) in N_K(Pi_K(y)) every y lies in one of the 2N+1 regions",
    "(T2) z in K and <y - z, v_j - z> <= 0 for all vertices v_j imply z = Pi_K(y), and Pi_K(y) is unique",
    "(T3) finitely many closed convex pieces covering R^2, polynomial on each, gradients equal where pieces "
    "meet => f in C^1 and grad f(x+h) - grad f(x) = sum of integrals of H_piece*h along the segment; piece Hessians "
    "in [m*I, M*I] => <grad f(x+h) - grad f(x), h> >= m|h|^2 and |grad f(x+h) - grad f(x)| <= max(|m|,|M|)|h| "
    "(so 0 <= H <= I: convex with 1-Lipschitz gradient; -I <= H <= I: 1-Lipschitz gradient)",
    "(T4) Weierstrass / coercivity (Frank-Wolfe in the degenerate case), second-order necessary condition "
    "at an interior minimiser, minimisation of a univariate quadratic on an interval or ray",
    "(T5) a symmetric 2x2 matrix is PSD iff both diagonal entries and the determinant are >= 0",
    "(T6) [Moreau polylines] for every x the strictly concave coercive g -> <x,g> - |g|^2/2 - h(g) has a unique "
    "maximiser g and x - g lies in conv{V_j : j active at g} (subdifferential of a finite max of affine functions); "
    "weak duality sum l_j P_j + |x - sum l_j V_j|^2/2 >= <x,g> - |g|^2/2 - h(g)",
    "(T7) [Moreau polylines] half-planes whose inward normals are in increasing angular order winding once (resp. "
    "spanning <= pi) and whose consecutive boundary lines meet at points of the intersection Q: Q is the convex polygon "
    "with exactly those vertices (resp. bounded by that chain and the two end rays)",
    "(T8) [ArcPlusRay] for the 1-strongly convex C^1 objective Phi_y(v) = (qt/(2|d_m|^2))(<v - v_m, d_m>_+)^2 + "
    "|y - v|^2/2 on the compact convex polygon K, v* in K is the unique minimiser iff <y - M(v*), v_j - v*> <= 0 for "
    "all vertices v_j (first-order optimality grad Phi_y(v*) = M(v*) - y), and every y has a unique minimiser v* in K "
    "with y - M(v*) in N_K(v*) (so the 2N+3 closed convex regions cover R^2)",
]


# ------------------------------------------------------------------------------
# Exact helpers
# ------------------------------------------------------------------------------

def div(a, b) -> Fraction:
    """The ONLY true division in this file: Fraction / Fraction (never int / int)."""
    return Fraction(a) / Fraction(b)


def self_audit(path: str) -> tuple[bool, str]:
    """AST audit of this file: no non-integer numeric literal, no use of the builtin
    binary-floating type, true division only inside div() (Fraction/Fraction), powers only
    with an integer-literal base, no assert, imports restricted to a whitelist."""
    with open(path, "r", encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    allowed = {
        "ast", "contextlib", "decimal", "io", "os", "sys", "fractions", "time",
        "certify_exact", "certify_exact_ext", "verify_cross_check", "verify_cross_check_ext",
    }
    banned_names = {"float", "complex", "eval", "exec", "round"}
    bad: list[str] = []
    div_lines: list[int] = []
    div_body: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "div":
            for sub in ast.walk(node):
                if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Div):
                    div_body.add(sub.lineno)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and type(node.value).__name__ in ("float", "complex"):
            bad.append(f"non-integer numeric literal line {node.lineno}")
        elif isinstance(node, ast.Name) and node.id in banned_names:
            bad.append(f"banned identifier {node.id} line {node.lineno}")
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            div_lines.append(node.lineno)
            if node.lineno not in div_body:
                bad.append(f"true division outside div() line {node.lineno}")
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if not (isinstance(node.left, ast.Constant) and type(node.left.value).__name__ == "int"):
                bad.append(f"power with non-literal base line {node.lineno}")
        elif isinstance(node, ast.AugAssign) and isinstance(node.op, (ast.Div, ast.Pow)):
            bad.append(f"augmented division/power line {node.lineno}")
        elif isinstance(node, ast.Assert):
            bad.append(f"assert statement line {node.lineno}")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in allowed:
                    bad.append(f"import {alias.name} line {node.lineno}")
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in allowed:
                bad.append(f"from-import {node.module} line {node.lineno}")
    if len(div_lines) != 1:
        bad.append(f"expected exactly one true division (inside div()), found {len(div_lines)}")
    detail = (
        "no non-integer literal, no float/complex/round/eval/exec, the single true division is Fraction/Fraction "
        "inside div(), powers only of integer literals, no assert, imports: stdlib + certify_exact(_ext) + "
        "verify_cross_check(_ext) only"
    )
    return (not bad), ("; ".join(bad[:5]) if bad else detail)


def dec_to_frac(v) -> Fraction:
    """Lossless conversion of a finite decimal.Decimal to an exact Fraction (no Decimal arithmetic)."""
    if not (isinstance(v, Decimal) and v.is_finite()):
        raise TypeError(f"expected finite Decimal, got {type(v).__name__}")
    return Fraction(v)


def is_exact(v) -> bool:
    return type(v) is Fraction or type(v) is int


def dec(v: Fraction, digits: int = 12) -> str:
    """Decimal expansion of v rounded towards -infinity (pure integer arithmetic)."""
    v = Fraction(v)
    scale = 10 ** digits
    n = (v.numerator * scale) // v.denominator
    sign = "-" if n < 0 else ""
    n = -n if n < 0 else n
    whole, frac = divmod(n, scale)
    return f"{sign}{whole}.{frac:0{digits}d}"


def sci(v: Fraction, sig: int = 6) -> str:
    """Leading digits of v in scientific notation, truncated towards zero (display only)."""
    v = Fraction(v)
    if v == 0:
        return "0"
    a = -v if v < 0 else v
    e = 0
    tenth = Fraction(1, 10)
    while a >= 10:
        a = a * tenth
        e += 1
    while a < 1:
        a = a * 10
        e -= 1
    m = str((a * 10 ** (sig - 1)).numerator // (a * 10 ** (sig - 1)).denominator)
    return f"{'-' if v < 0 else ''}{m[0]}.{m[1:]}e{e}"


def show(v: Fraction, digits: int = 12) -> str:
    """Exact p/q if short, else leading decimal digits plus the size of the exact rational."""
    v = Fraction(v)
    if v.numerator.bit_length() + v.denominator.bit_length() <= 140:
        s = str(v)
        if len(s) <= 44:
            return s
    if -Fraction(1, 10000) < v < Fraction(1, 10000):
        return f"{sci(v)}.. (truncated; exact rational, {v.denominator.bit_length()}-bit denominator)"
    return f"{dec(v, digits)}.. (exact rational, {v.denominator.bit_length()}-bit denominator)"


def show_pt(p) -> str:
    return "(" + ", ".join(show(c, 10) for c in p) + ")"


def fmt_ms(ns: int) -> str:
    ms = ns // 1_000_000
    sec, rem = divmod(ms, 1000)
    return f"{sec}.{rem:03d}s"


def cross(a, b) -> Fraction:
    return a[0] * b[1] - a[1] * b[0]


def dot(a, b) -> Fraction:
    return a[0] * b[0] + a[1] * b[1]


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1])


def lcm(a: int, b: int) -> int:
    return a * Fraction(b, a).numerator


class Ledger:
    def __init__(self) -> None:
        self.records: list[tuple[str, bool]] = []

    def record(self, check_id: str, ok: bool, statement: str) -> bool:
        ok = bool(ok)
        self.records.append((check_id, ok))
        if ok:
            print(f"[PASS] {check_id} | {statement}", flush=True)
        else:
            print(f"[FAIL] {check_id} | NOT ESTABLISHED: {statement}", flush=True)
        return ok

    def summary(self) -> tuple[int, int]:
        return sum(1 for _, ok in self.records if ok), len(self.records)


# ------------------------------------------------------------------------------
# Affine and quadratic polynomials in two variables over Q
# ------------------------------------------------------------------------------

class Aff:
    """u*s + v*t + c  (s, t the two variables)."""
    __slots__ = ("u", "v", "c")

    def __init__(self, u, v, c) -> None:
        self.u = u if type(u) is Fraction else Fraction(u)
        self.v = v if type(v) is Fraction else Fraction(v)
        self.c = c if type(c) is Fraction else Fraction(c)

    def __add__(self, o):
        if isinstance(o, Aff):
            return Aff(self.u + o.u, self.v + o.v, self.c + o.c)
        return Aff(self.u, self.v, self.c + o)

    def __sub__(self, o):
        if isinstance(o, Aff):
            return Aff(self.u - o.u, self.v - o.v, self.c - o.c)
        return Aff(self.u, self.v, self.c - o)

    def scale(self, k):
        return Aff(self.u * k, self.v * k, self.c * k)

    def __mul__(self, o: "Aff") -> "Quad":
        return Quad(
            self.u * o.u, self.u * o.v + self.v * o.u, self.v * o.v,
            self.u * o.c + self.c * o.u, self.v * o.c + self.c * o.v, self.c * o.c,
        )

    def same(self, o: "Aff") -> bool:
        return self.u == o.u and self.v == o.v and self.c == o.c

    def at(self, p) -> Fraction:
        return self.u * p[0] + self.v * p[1] + self.c

    def compose(self, a: "Aff", b: "Aff") -> "Aff":
        return a.scale(self.u) + b.scale(self.v) + self.c

    def on_line(self, p, r) -> tuple[Fraction, Fraction]:
        """coefficients (c1, c0) of tau -> self(p + tau*r)."""
        return (self.u * r[0] + self.v * r[1], self.at(p))


class Quad:
    """ss*s^2 + st*s*t + tt*t^2 + s1*s + t1*t + c."""
    __slots__ = ("ss", "st", "tt", "s1", "t1", "c")

    def __init__(self, ss, st, tt, s1, t1, c) -> None:
        self.ss = ss if type(ss) is Fraction else Fraction(ss)
        self.st = st if type(st) is Fraction else Fraction(st)
        self.tt = tt if type(tt) is Fraction else Fraction(tt)
        self.s1 = s1 if type(s1) is Fraction else Fraction(s1)
        self.t1 = t1 if type(t1) is Fraction else Fraction(t1)
        self.c = c if type(c) is Fraction else Fraction(c)

    @staticmethod
    def of_aff(a: Aff) -> "Quad":
        return Quad(0, 0, 0, a.u, a.v, a.c)

    def coeffs(self):
        return (self.ss, self.st, self.tt, self.s1, self.t1, self.c)

    def __add__(self, o: "Quad") -> "Quad":
        return Quad(*[x + y for x, y in zip(self.coeffs(), o.coeffs())])

    def __sub__(self, o: "Quad") -> "Quad":
        return Quad(*[x - y for x, y in zip(self.coeffs(), o.coeffs())])

    def scale(self, k) -> "Quad":
        return Quad(*[x * k for x in self.coeffs()])

    def same(self, o: "Quad") -> bool:
        return self.coeffs() == o.coeffs()

    def at(self, p) -> Fraction:
        s, t = p
        return self.ss * s * s + self.st * s * t + self.tt * t * t + self.s1 * s + self.t1 * t + self.c

    def grad(self) -> tuple[Aff, Aff]:
        """exact partial derivatives (d/ds, d/dt)."""
        return (Aff(2 * self.ss, self.st, self.s1), Aff(self.st, 2 * self.tt, self.t1))

    def hess(self) -> tuple[Fraction, Fraction, Fraction]:
        """(H11, H12, H22) of the constant Hessian."""
        return (2 * self.ss, self.st, 2 * self.tt)

    def compose(self, a: Aff, b: Aff) -> "Quad":
        return (
            (a * a).scale(self.ss) + (a * b).scale(self.st) + (b * b).scale(self.tt)
            + Quad.of_aff(a.scale(self.s1) + b.scale(self.t1) + self.c)
        )

    def on_line(self, p, r) -> tuple[Fraction, Fraction, Fraction]:
        """coefficients (c2, c1, c0) of tau -> self(p + tau*r)."""
        c2 = self.ss * r[0] * r[0] + self.st * r[0] * r[1] + self.tt * r[1] * r[1]
        gs, gt = self.grad()
        c1 = gs.at(p) * r[0] + gt.at(p) * r[1]
        return (c2, c1, self.at(p))


def psd2(h11: Fraction, h12: Fraction, h22: Fraction) -> bool:
    """(T5) symmetric 2x2 positive semidefinite."""
    return h11 >= 0 and h22 >= 0 and h11 * h22 - h12 * h12 >= 0


# ------------------------------------------------------------------------------
# Exact minimisation of quadratics on intervals, rays, half-strips, quadrants, polygons
# ------------------------------------------------------------------------------

def min_on_unit_interval(c2: Fraction, c1: Fraction, c0: Fraction) -> tuple[Fraction, Fraction]:
    """min over tau in [0,1] of c2*tau^2 + c1*tau + c0  ->  (value, tau)."""
    best_v, best_t = c0, F0
    v1 = c2 + c1 + c0
    if v1 < best_v:
        best_v, best_t = v1, F1
    if c2 > 0:
        ts = div(-c1, 2 * c2)
        if 0 < ts < 1:
            vs = c2 * ts * ts + c1 * ts + c0
            if vs < best_v:
                best_v, best_t = vs, ts
    return best_v, best_t


def min_on_ray(c2: Fraction, c1: Fraction, c0: Fraction):
    """min over tau >= 0  ->  (value, tau), or None if unbounded below."""
    if c2 > 0:
        ts = div(-c1, 2 * c2)
        if ts <= 0:
            return c0, F0
        return c2 * ts * ts + c1 * ts + c0, ts
    if c2 == 0 and c1 >= 0:
        return c0, F0
    return None


def interior_stationary(g: Quad):
    """the unique stationary point if the quadratic form of g is positive definite, else None."""
    a, b, c = g.ss, g.st, g.tt
    det = 4 * a * c - b * b
    if not (a > 0 and det > 0):
        return None
    s = div(b * g.t1 - 2 * c * g.s1, det)
    t = div(b * g.s1 - 2 * a * g.t1, det)
    return (s, t)


def min_on_half_strip(g: Quad):
    """exact min of g(a,b) over [0,1] x [0,inf)  ->  (value, (a,b)), or None if g is not
    certified bounded below there."""
    bounded = g.tt > 0 or (g.tt == 0 and g.t1 >= 0 and g.t1 + g.st >= 0)
    if not bounded:
        return None
    cands = []
    v, t = min_on_unit_interval(g.ss, g.s1, g.c)                     # b = 0
    cands.append((v, (t, F0)))
    r0 = min_on_ray(g.tt, g.t1, g.c)                                 # a = 0
    r1 = min_on_ray(g.tt, g.t1 + g.st, g.ss + g.s1 + g.c)            # a = 1
    if r0 is None or r1 is None:
        return None
    cands.append((r0[0], (F0, r0[1])))
    cands.append((r1[0], (F1, r1[1])))
    sp = interior_stationary(g)
    if sp is not None and 0 < sp[0] < 1 and sp[1] > 0:
        cands.append((g.at(sp), sp))
    return min(cands, key=lambda c: c[0])


def min_on_quadrant(g: Quad):
    """exact min of g(l1,l2) over [0,inf)^2  ->  (value, (l1,l2)), or None if the quadratic
    form is not strictly copositive (coercivity on the quadrant not certified)."""
    a, b, c = g.ss, g.st, g.tt
    if not (a > 0 and c > 0 and (b >= 0 or 4 * a * c - b * b > 0)):
        return None
    cands = []
    r0 = min_on_ray(a, g.s1, g.c)                                    # l2 = 0
    r1 = min_on_ray(c, g.t1, g.c)                                    # l1 = 0
    if r0 is None or r1 is None:
        return None
    cands.append((r0[0], (r0[1], F0)))
    cands.append((r1[0], (F0, r1[1])))
    sp = interior_stationary(g)
    if sp is not None and sp[0] > 0 and sp[1] > 0:
        cands.append((g.at(sp), sp))
    return min(cands, key=lambda c: c[0])


def min_on_polygon(g: Quad, pts: list, inside) -> tuple[Fraction, tuple]:
    """exact min of g over the compact convex polygon with vertex cycle pts (same variables
    as g); inside(p) tests membership of a stationary point (non-strict half-planes)."""
    n = len(pts)
    best = None
    for k in range(n):
        p = pts[k]
        r = sub(pts[(k + 1) % n], p)
        v, t = min_on_unit_interval(*g.on_line(p, r))
        if best is None or v < best[0]:
            best = (v, (p[0] + t * r[0], p[1] + t * r[1]))
    sp = interior_stationary(g)
    if sp is not None and inside(sp):
        v = g.at(sp)
        if v < best[0]:
            best = (v, sp)
    return best


def min_on_unit_square(g: Quad):
    """exact min of g(a,t) over [0,1]^2  ->  (value, (a,t))  (compact)."""
    cands = []
    v, t = min_on_unit_interval(g.ss, g.s1, g.c)                                   # t = 0
    cands.append((v, (t, F0)))
    v, t = min_on_unit_interval(g.ss, g.s1 + g.st, g.tt + g.t1 + g.c)              # t = 1
    cands.append((v, (t, F1)))
    v, t = min_on_unit_interval(g.tt, g.t1, g.c)                                   # a = 0
    cands.append((v, (F0, t)))
    v, t = min_on_unit_interval(g.tt, g.t1 + g.st, g.ss + g.s1 + g.c)              # a = 1
    cands.append((v, (F1, t)))
    sp = interior_stationary(g)
    if sp is not None and 0 < sp[0] < 1 and 0 < sp[1] < 1:
        cands.append((g.at(sp), sp))
    return min(cands, key=lambda c: c[0])


def min_on_open_chain(g: Quad, pts: list, r0, r1, inside):
    """exact min of g over the unbounded convex polygon whose boundary is the ray
    pts[0] + R>=0*r0, the segments pts[0..m-1], and the ray pts[-1] + R>=0*r1.
    Requires a positive definite quadratic form (coercive); else None."""
    if not (g.ss > 0 and 4 * g.ss * g.tt - g.st * g.st > 0):
        return None
    best = None
    for p, r in ((pts[0], r0), (pts[-1], r1)):
        res = min_on_ray(*g.on_line(p, r))
        if res is None:
            return None
        if best is None or res[0] < best[0]:
            best = (res[0], (p[0] + res[1] * r[0], p[1] + res[1] * r[1]))
    for k in range(len(pts) - 1):
        p = pts[k]
        r = sub(pts[k + 1], p)
        v, t = min_on_unit_interval(*g.on_line(p, r))
        if v < best[0]:
            best = (v, (p[0] + t * r[0], p[1] + t * r[1]))
    sp = interior_stationary(g)
    if sp is not None and inside(sp):
        v = g.at(sp)
        if v < best[0]:
            best = (v, sp)
    return best


# ------------------------------------------------------------------------------
# Integer sign engine for the O(N^2) passes
# ------------------------------------------------------------------------------

def int_rows(V: list) -> list:
    return [(x.numerator, x.denominator, y.numerator, y.denominator, x.denominator * y.denominator) for x, y in V]


def signs_of_affine(n, base, rows: list) -> list[int]:
    """signs of <n, v_j - base> for all j, by exact integer arithmetic."""
    m = lcm(n[0].denominator, n[1].denominator)
    nx = n[0].numerator * (m // n[0].denominator)
    ny = n[1].numerator * (m // n[1].denominator)
    c = nx * base[0] + ny * base[1]
    cn, cd = c.numerator, c.denominator
    out = []
    for xn, xd, yn, yd, xy in rows:
        val = cd * (nx * xn * yd + ny * yn * xd) - cn * xy
        out.append((val > 0) - (val < 0))
    return out


# ------------------------------------------------------------------------------
# The witness function as a piecewise quadratic
# ------------------------------------------------------------------------------

class PolygonFunction:
    """f on the 2N+1 regions, built from the definition; y = sigma*x - tau."""

    def __init__(self, kind: str, V: list, c0) -> None:
        self.kind = kind
        self.V = [(Fraction(a), Fraction(b)) for a, b in V]
        self.N = len(self.V)
        N = self.N
        self.d = [sub(self.V[(k + 1) % N], self.V[k]) for k in range(N)]
        self.nu = [(-dk[1], dk[0]) for dk in self.d]
        self.dd = [dot(dk, dk) for dk in self.d]
        x1 = Aff(1, 0, 0)
        x2 = Aff(0, 1, 0)
        if kind == "cvx":
            # f(x) = c0 + x_1 - 1/2 + (1/2) dist(x - e1, K)^2
            self.c0 = Fraction(c0)
            self.sigma = F1
            self.tau = E1
            self.base = Quad.of_aff(x1 + (self.c0 - HALF))
            self.coef = HALF
            self.A = None
        else:
            # f(x) = A - (1/2)|x - zc|^2 + (1/4) dist(2x - zc, K)^2
            self.c0 = None
            self.sigma = F2
            self.tau = ZC
            self.A = max(dot(sub(v, ZC), sub(v, ZC)) for v in self.V) * QUARTER
            xc1 = x1 - ZC[0]
            xc2 = x2 - ZC[1]
            self.base = Quad(0, 0, 0, 0, 0, self.A) - (xc1 * xc1 + xc2 * xc2).scale(HALF)
            self.coef = QUARTER
        self.Y = (x1.scale(self.sigma) - self.tau[0], x2.scale(self.sigma) - self.tau[1])
        self.p_int = self.build_poly("int", 0)
        self.p_edge = [self.build_poly("edge", k) for k in range(N)]
        self.p_vert = [self.build_poly("vert", k) for k in range(N)]

    # --- definition ------------------------------------------------------------
    def residual(self, region: str, k: int) -> tuple[Aff, Aff]:
        """y - z(y) as affine functions of x, z the claimed nearest-point map of the region."""
        y1, y2 = self.Y
        if region == "int":
            return (Aff(0, 0, 0), Aff(0, 0, 0))                       # z(y) = y
        vk = self.V[k]
        if region == "vert":
            return (y1 - vk[0], y2 - vk[1])                           # z(y) = v_k
        dk = self.d[k]
        a = ((y1 - vk[0]).scale(dk[0]) + (y2 - vk[1]).scale(dk[1])).scale(div(1, self.dd[k]))
        z1 = a.scale(dk[0]) + vk[0]                                   # z(y) = v_k + a(y) d_k
        z2 = a.scale(dk[1]) + vk[1]
        return (y1 - z1, y2 - z2)

    def build_poly(self, region: str, k: int) -> Quad:
        r1, r2 = self.residual(region, k)
        return self.base + (r1 * r1 + r2 * r2).scale(self.coef)

    def poly(self, region: str, k: int) -> Quad:
        if region == "int":
            return self.p_int
        return self.p_edge[k] if region == "edge" else self.p_vert[k]

    # --- coordinates -----------------------------------------------------------
    def y_of_x(self, x):
        return (self.sigma * x[0] - self.tau[0], self.sigma * x[1] - self.tau[1])

    def x_of_y(self, y):
        return (div(y[0] + self.tau[0], self.sigma), div(y[1] + self.tau[1], self.sigma))

    def x_dir(self, r):
        return (div(r[0], self.sigma), div(r[1], self.sigma))

    def param(self, region: str, k: int) -> tuple[Aff, Aff]:
        """x as affine functions of the region coordinates: (a,b) for an edge region,
        (l1,l2) for a vertex region."""
        p = self.x_of_y(self.V[k])
        if region == "edge":
            u, w = self.x_dir(self.d[k]), self.x_dir(self.nu[k])
        else:
            u, w = self.x_dir(self.nu[(k - 1) % self.N]), self.x_dir(self.nu[k])
        return (Aff(u[0], w[0], p[0]), Aff(u[1], w[1], p[1]))

    def in_all_half_planes(self, y) -> bool:
        return all(dot(self.nu[k], sub(y, self.V[k])) <= 0 for k in range(self.N))

    def in_K_by_convex_combination(self, y) -> bool:
        """explicit certificate y in conv{v_0, v_k, v_{k+1}} (no trusted fact needed)."""
        v0 = self.V[0]
        w = sub(y, v0)
        for k in range(1, self.N - 1):
            p = sub(self.V[k], v0)
            r = sub(self.V[k + 1], v0)
            det = cross(p, r)
            if det == 0:
                continue
            al = div(cross(w, r), det)
            be = div(cross(p, w), det)
            if al >= 0 and be >= 0 and al + be <= 1:
                return True
        return False

    def locate(self, y) -> list[tuple[str, int]]:
        """all regions containing y, by exact inequalities."""
        found: list[tuple[str, int]] = []
        if self.in_K_by_convex_combination(y):
            found.append(("int", 0))
        N = self.N
        for k in range(N):
            w = sub(y, self.V[k])
            a = div(dot(w, self.d[k]), self.dd[k])
            b = div(dot(w, self.nu[k]), self.dd[k])
            if 0 <= a <= 1 and b >= 0:
                found.append(("edge", k))
            np_, nk = self.nu[(k - 1) % N], self.nu[k]
            det = cross(np_, nk)
            l1 = div(cross(w, nk), det)
            l2 = div(cross(np_, w), det)
            if l1 >= 0 and l2 >= 0:
                found.append(("vert", k))
        return found

    # --- direct evaluation of the definition (independent of the region polynomials) ---
    def dist2_direct(self, y) -> Fraction:
        if self.in_all_half_planes(y):
            return F0
        best = None
        for k in range(self.N):
            w = sub(y, self.V[k])
            t = div(dot(w, self.d[k]), self.dd[k])
            t = F0 if t < 0 else (F1 if t > 1 else t)
            r = (w[0] - t * self.d[k][0], w[1] - t * self.d[k][1])
            v = dot(r, r)
            if best is None or v < best:
                best = v
        return best

    def f_direct(self, x) -> Fraction:
        d2 = self.dist2_direct(self.y_of_x(x))
        if self.kind == "cvx":
            return self.c0 + x[0] - HALF + HALF * d2
        xc = sub(x, ZC)
        return self.A - HALF * dot(xc, xc) + QUARTER * d2


def region_name(region: str, k: int) -> str:
    if region == "int":
        return "interior region"
    return f"{'edge' if region == 'edge' else 'vertex'} region {k}"


def pl_margin(p: Quad, q: Fraction) -> Quad:
    """(1/2)|grad p|^2 - q*p as an exact quadratic."""
    gs, gt = p.grad()
    return (gs * gs + gt * gt).scale(HALF) - p.scale(q)


def minimise_over_regions(pf: PolygonFunction, fn) -> tuple[list, list[str]]:
    """exact minimum of fn(region polynomial) over each of the 2N+1 regions.
    Returns ([(value, x_point, region, k)], [regions where boundedness below failed])."""
    N = pf.N
    out = []
    unbounded: list[str] = []
    xs = [pf.x_of_y(v) for v in pf.V]
    g = fn(pf.p_int)
    v, x = min_on_polygon(g, xs, lambda p: pf.in_all_half_planes(pf.y_of_x(p)))
    out.append((v, x, "int", 0))
    for k in range(N):
        for region, minimiser in (("edge", min_on_half_strip), ("vert", min_on_quadrant)):
            px1, px2 = pf.param(region, k)
            res = minimiser(fn(pf.poly(region, k)).compose(px1, px2))
            if res is None:
                unbounded.append(region_name(region, k))
                continue
            out.append((res[0], (px1.at(res[1]), px2.at(res[1])), region, k))
    return out, unbounded


# ------------------------------------------------------------------------------
# Verification of one polygon witness
# ------------------------------------------------------------------------------

class Witness:
    def __init__(self, wid: str, kind: str, q, gamma, V, c0, params: str) -> None:
        self.wid = wid
        self.kind = kind            # "cvx" | "ncvx" | "moreau" | "arc_ray"
        self.q = q
        self.gamma = gamma
        self.V = V
        self.c0 = c0
        self.P = None               # heights (Moreau polyline witnesses only)
        self.params = params
        self.ref_ratio = None       # exact rational ratio returned by Stack A
        self.ref_ratio_iv = None    # (lo, hi) exact Fraction enclosure returned by Stack B
        self.ref_ok = None
        self.ref_fn = None


def verify_polygon_witness(w: Witness, led: Ledger) -> dict:
    pid = "PF_" + w.wid
    q, gamma, kind = w.q, w.gamma, w.kind
    V = [(Fraction(a), Fraction(b)) for a, b in w.V]
    N = len(V)
    info: dict = {"N": N}
    cls = "convex, 1-smooth, q-PL" if kind == "cvx" else "1-smooth, q-PL"
    fdef = (
        "f(x) = c0 + x_1 - 1/2 + (1/2) dist(x - e1, K)^2" if kind == "cvx"
        else "f(x) = A - (1/2)|x - zc|^2 + (1/4) dist(2x - zc, K)^2"
    )
    print(f"--- {w.wid}: {fdef}, class: {cls}; q = {q}, gamma = {gamma}, N = {N}; {w.params}", flush=True)

    ok_par = (
        N >= 3 and V[0] == (F0, F0) and 0 < q < 1 and 1 < gamma < 2 - q
        and all(is_exact(c) for v in w.V for c in v) and is_exact(q) and is_exact(gamma)
        and (kind != "cvx" or (is_exact(w.c0) and w.c0 > 0))
    )
    led.record(
        f"{pid}_PARAMETERS", ok_par,
        f"v_0 = (0,0), N = {N} >= 3, 0 < q < 1, 1 < gamma < 2 - q, all data exact rationals"
        + (f", c0 = {show(w.c0)} > 0" if kind == "cvx" else ", zc = (2,0)"),
    )
    if not ok_par:
        return info

    pf = PolygonFunction(kind, V, w.c0)
    d, nu, dd = pf.d, pf.nu, pf.dd
    rows = int_rows(V)

    # ---- two O(N^2) passes of exact signs -------------------------------------
    # S[k][j] = sign <nu_k, v_j - v_k> = sign d_k x (v_j - v_k);  U[k][j] = sign <nu_{k-1}, v_j - v_k>
    S = [signs_of_affine(nu[k], V[k], rows) for k in range(N)]
    U = [signs_of_affine(nu[(k - 1) % N], V[k], rows) for k in range(N)]

    # ---- 1. polygon -----------------------------------------------------------
    ok_poly = all(dd[k] > 0 for k in range(N))
    for k in range(N):
        k1 = (k + 1) % N
        for j in range(N):
            if j == k or j == k1:
                ok_poly = ok_poly and S[k][j] == 0
            else:
                ok_poly = ok_poly and S[k][j] < 0
    ok_turn = all(cross(nu[(k - 1) % N], nu[k]) < 0 for k in range(N))
    led.record(
        f"{pid}_POLYGON", ok_poly and ok_turn,
        f"all-pairs strict convexity (hypothesis of Lemma lem:L6-poly): d_k x (v_j - v_k) < 0 for all {N} edges k and all "
        f"j not in {{k, k+1}} ({N * (N - 2)} strict inequalities), d_k != 0, and nu_{{k-1}} x nu_k < 0 at every vertex "
        "(the normal cones are pointed, so the vertex-region coordinates (l1,l2) are well defined)",
    )
    if not (ok_poly and ok_turn):
        return info

    # ---- 2. projection certificate -------------------------------------------
    ok_proj = True
    for k in range(N):
        km = (k - 1) % N
        # edge region: y = v_k + a d_k + b nu_k
        px1, px2 = pf.param("edge", k)
        y1 = pf.Y[0].compose(px1, px2)
        y2 = pf.Y[1].compose(px1, px2)
        ok_proj = ok_proj and y1.same(Aff(d[k][0], nu[k][0], V[k][0])) and y2.same(Aff(d[k][1], nu[k][1], V[k][1]))
        r1, r2 = pf.residual("edge", k)
        ok_proj = ok_proj and r1.compose(px1, px2).same(Aff(0, nu[k][0], 0)) and r2.compose(px1, px2).same(Aff(0, nu[k][1], 0))
        # <y - z, v_j - z> = b * (<nu_k, v_j - v_k> - a <nu_k, d_k>)
        ok_proj = ok_proj and dot(nu[k], d[k]) == 0 and all(s <= 0 for s in S[k])
        # vertex region: y = v_k + l1 nu_{k-1} + l2 nu_k
        px1, px2 = pf.param("vert", k)
        y1 = pf.Y[0].compose(px1, px2)
        y2 = pf.Y[1].compose(px1, px2)
        ok_proj = ok_proj and y1.same(Aff(nu[km][0], nu[k][0], V[k][0])) and y2.same(Aff(nu[km][1], nu[k][1], V[k][1]))
        r1, r2 = pf.residual("vert", k)
        ok_proj = ok_proj and r1.compose(px1, px2).same(Aff(nu[km][0], nu[k][0], 0))
        ok_proj = ok_proj and r2.compose(px1, px2).same(Aff(nu[km][1], nu[k][1], 0))
        # <y - z, v_j - z> = l1 <nu_{k-1}, v_j - v_k> + l2 <nu_k, v_j - v_k>
        ok_proj = ok_proj and all(s <= 0 for s in U[k]) and all(s <= 0 for s in S[k])
    led.record(
        f"{pid}_PROJECTION", ok_proj,
        f"on each of the {N} edge regions y - z(y) = b*nu_k with z(y) = v_k + a*d_k in e_k (identities in (a,b)), "
        f"<nu_k, d_k> = 0 and <nu_k, v_j - v_k> <= 0 for all j; on each of the {N} vertex regions y - v_k = "
        "l1*nu_{k-1} + l2*nu_k and <nu_{k-1}, v_j - v_k> <= 0, <nu_k, v_j - v_k> <= 0 for all j; hence "
        "<y - z(y), v_j - z(y)> <= 0 for all j on the whole region and z(y) = Pi_K(y) by (T2); on K, z(y) = y. "
        f"So f equals its region polynomial on each of the {2 * N + 1} regions (cover of R^2: (T1))",
    )

    # ---- definition cross-check at sample points -------------------------------
    step = max(1, N // 6)
    samples: list[tuple[str, int, tuple]] = []
    for k in range(0, N, step):
        beta = div(1, abs(nu[k][0]) + abs(nu[k][1]))
        samples.append(("edge", k, (Fraction(1, 3), beta)))
        km = (k - 1) % N
        samples.append(("vert", k, (div(1, abs(nu[km][0]) + abs(nu[km][1])), 2 * beta)))
    ok_def = True
    n_s = 0
    for region, k, st in samples:
        px1, px2 = pf.param(region, k)
        x = (px1.at(st), px2.at(st))
        ok_def = ok_def and (region, k) in pf.locate(pf.y_of_x(x)) and pf.poly(region, k).at(x) == pf.f_direct(x)
        n_s += 1
    for k in range(1, N - 1, step):
        yc = (div(V[0][0] + V[k][0] + V[k + 1][0], 3), div(V[0][1] + V[k][1] + V[k + 1][1], 3))
        x = pf.x_of_y(yc)
        ok_def = ok_def and pf.in_all_half_planes(yc) and pf.p_int.at(x) == pf.f_direct(x)
        n_s += 1
    led.record(
        f"{pid}_DEFINITION_SAMPLES", ok_def,
        f"at {n_s} rational sample points (edge, vertex and interior regions) the region polynomial equals the "
        "definition evaluated directly (base(x) + coef * min over all N segments of the squared distance, 0 inside K)",
    )

    # ---- 4. C^1 gluing -----------------------------------------------------------
    def c1_equal_on_line(pa: Quad, pb: Quad, p, r) -> bool:
        if pa.on_line(p, r) != pb.on_line(p, r):
            return False
        ga, gb = pa.grad(), pb.grad()
        return ga[0].on_line(p, r) == gb[0].on_line(p, r) and ga[1].on_line(p, r) == gb[1].on_line(p, r)

    def c1_equal_at(pa: Quad, pb: Quad, p) -> bool:
        ga, gb = pa.grad(), pb.grad()
        return pa.at(p) == pb.at(p) and ga[0].at(p) == gb[0].at(p) and ga[1].at(p) == gb[1].at(p)

    ok_glue = True
    for k in range(N):
        k1 = (k + 1) % N
        xk, xk1 = pf.x_of_y(V[k]), pf.x_of_y(V[k1])
        ok_glue = ok_glue and c1_equal_on_line(pf.p_int, pf.p_edge[k], xk, pf.x_dir(d[k]))        # along e_k
        ok_glue = ok_glue and c1_equal_on_line(pf.p_edge[k], pf.p_vert[k], xk, pf.x_dir(nu[k]))   # ray at v_k
        ok_glue = ok_glue and c1_equal_on_line(pf.p_edge[k], pf.p_vert[k1], xk1, pf.x_dir(nu[k]))  # ray at v_{k+1}
        for other in (pf.p_vert[k], pf.p_edge[k], pf.p_edge[(k - 1) % N]):                        # the point v_k
            ok_glue = ok_glue and c1_equal_at(pf.p_int, other, xk)
    led.record(
        f"{pid}_GLUE_C1", ok_glue,
        f"value and gradient of the two region polynomials coincide identically (as polynomials in the line "
        f"parameter) along the {N} lines through the edges (interior | edge k) and along the {2 * N} boundary rays "
        "(edge k | vertex k, edge k | vertex k+1); at every vertex all four regions agree in value and gradient",
    )

    # ---- 5. Hessian bounds ---------------------------------------------------------
    lo = F0 if kind == "cvx" else -F1
    ok_hess = True
    hs = set()
    for region, k in [("int", 0)] + [(r, k) for k in range(N) for r in ("edge", "vert")]:
        h11, h12, h22 = pf.poly(region, k).hess()
        ok_hess = ok_hess and psd2(h11 - lo, h12, h22 - lo) and psd2(F1 - h11, -h12, F1 - h22)
        hs.add((region, h11 + h22, h11 * h22 - h12 * h12))
    tr_det = {r: sorted({(t, dt) for rr, t, dt in hs if rr == r}) for r in ("int", "edge", "vert")}
    hdesc = "; ".join(
        f"{name}: (trace, det) = " + ", ".join(f"({show(t)}, {show(dt)})" for t, dt in tr_det[r][:4])
        + (" ..." if len(tr_det[r]) > 4 else "")
        for r, name in (("int", "interior"), ("edge", "edge regions"), ("vert", "vertex regions"))
    )
    hess_stmt = "0 <= Hess f <= I" if kind == "cvx" else "-I <= Hess f <= I"
    concl = (
        "f is convex with 1-Lipschitz gradient on R^2" if kind == "cvx"
        else "grad f is 1-Lipschitz on R^2 (f is 1-smooth; f is not convex)"
    )
    led.record(
        f"{pid}_HESSIAN", ok_hess,
        f"{hess_stmt} (non-strict, exact 2x2 tests (T5)) for the constant Hessian of each of the {2 * N + 1} region "
        f"polynomials [{hdesc}]; with GLUE_C1 and (T3): {concl}",
    )

    # ---- 6. PL inequality ---------------------------------------------------------
    res_pl, unb_pl = minimise_over_regions(pf, lambda p: pl_margin(p, q))
    ok_pl = not unb_pl and len(res_pl) == 2 * N + 1 and all(r[0] >= 0 for r in res_pl)
    if res_pl:
        mn = min(res_pl, key=lambda r: r[0])
        zero = [r for r in res_pl if r[0] == 0]
        pos = [r for r in res_pl if r[0] > 0]
        nz = {t: sum(1 for r in zero if r[2] == t) for t in ("int", "edge", "vert")}
        tight = (
            f"the region minimum is exactly 0 on {len(zero)} of the {2 * N + 1} regions ({nz['int']} interior, "
            f"{nz['edge']} edge, {nz['vert']} vertex)"
        )
        if pos:
            mp = min(pos, key=lambda r: r[0])
            tight += f"; least non-zero region minimum = {show(mp[0])} ({region_name(mp[2], mp[3])})"
        info["pl_min"] = mn[0]
        info["pl_at"] = mn[1]
        info["pl_zero_regions"] = len(zero)
        stmt = (
            f"(1/2)|grad f|^2 - q f >= 0 on R^2 (q = {q}): exact minimum over each of the {2 * N + 1} regions "
            f"(boundedness below certified on all {N} half-strips and {N} cones); global minimum = {show(mn[0])}, "
            f"attained at x = {show_pt(mn[1])} ({region_name(mn[2], mn[3])}); {tight}"
        )
    else:
        stmt = "(1/2)|grad f|^2 - q f >= 0 on R^2"
    if unb_pl:
        stmt += f" [boundedness below NOT certified on: {', '.join(unb_pl[:4])}]"
    led.record(f"{pid}_PL", ok_pl, stmt)

    # ---- 7. inf f = 0 ---------------------------------------------------------------
    res_f, unb_f = minimise_over_regions(pf, lambda p: p)
    ok_inf = not unb_f and len(res_f) == 2 * N + 1 and all(r[0] >= 0 for r in res_f)
    stmt = "f >= 0 on R^2 with f = 0 attained"
    if res_f:
        mf = min(res_f, key=lambda r: r[0])
        x_min = mf[1]
        regs = pf.locate(pf.y_of_x(x_min))
        vals = {pf.poly(r, k).at(x_min) for r, k in regs}
        ok_inf = ok_inf and mf[0] == 0 and len(regs) > 0 and vals == {F0} and pf.f_direct(x_min) == 0
        info["argmin"] = x_min
        stmt = (
            f"exact minimum of f over each of the {2 * N + 1} regions is >= 0; the global minimum is {show(mf[0])}, "
            f"attained at x* = {show_pt(x_min)} ({region_name(mf[2], mf[3])}; f(x*) = 0 also by direct evaluation "
            "of the definition); hence inf f = 0"
        )
    if unb_f:
        stmt += f" [boundedness below NOT certified on: {', '.join(unb_f[:4])}]"
    led.record(f"{pid}_INF_ZERO", ok_inf, stmt)

    # ---- 8. start point, step, ratio -----------------------------------------------
    def evaluate(x):
        regs = pf.locate(pf.y_of_x(x))
        vals = set()
        for r, k in regs:
            p = pf.poly(r, k)
            gs, gt = p.grad()
            vals.add((p.at(x), gs.at(x), gt.at(x)))
        return regs, vals

    x0 = E1
    regs0, vals0 = evaluate(x0)
    ok0 = len(regs0) > 0 and len(vals0) == 1
    f0 = g0 = None
    if ok0:
        f0, g01, g02 = next(iter(vals0))
        g0 = (g01, g02)
        claim0 = (w.c0 + HALF) if kind == "cvx" else (pf.A - HALF)
        ok0 = g0 == E1 and f0 > 0 and f0 == claim0 and f0 == pf.f_direct(x0)
    led.record(
        f"{pid}_START_POINT", ok0,
        f"x0 = e1 lies in {len(regs0)} regions ({', '.join(region_name(r, k) for r, k in regs0[:4])}), all giving "
        f"f(x0) = {show(f0) if f0 is not None else '?'} (= {'c0 + 1/2' if kind == 'cvx' else 'A - 1/2'}, the value "
        "stated in the theorem; also by direct evaluation of the definition) and grad f(x0) = (1, 0) = e1",
    )
    if not ok0:
        return info
    x1 = (x0[0] - gamma * g0[0], x0[1] - gamma * g0[1])
    regs1, vals1 = evaluate(x1)
    ok1 = len(regs1) > 0 and len(vals1) == 1
    if not ok1:
        led.record(f"{pid}_RATIO", False, "x1 lies in a region and all regions containing it agree")
        return info
    f1 = next(iter(vals1))[0]
    ratio = div(f1, f0)
    rate_1d = max(F1 - gamma * q, gamma - F1)
    rate_1d = rate_1d * rate_1d
    info.update({"f0": f0, "f1": f1, "ratio": ratio})
    if w.ref_ratio_iv is not None:
        lo_ref, hi_ref = w.ref_ratio_iv
        same = is_exact(lo_ref) and is_exact(hi_ref) and lo_ref <= ratio <= hi_ref
        ref_cmp = (
            f"lies inside the 85-digit outward interval returned by {w.ref_fn} "
            f"([{dec(lo_ref, 14)}, {dec(hi_ref, 14)}]): " + ("yes" if same else "NO")
        )
    else:
        same = w.ref_ratio is not None and is_exact(w.ref_ratio) and ratio == w.ref_ratio
        ref_cmp = (
            f"EXACTLY equal (as rationals) to the ratio returned by {w.ref_fn}: "
            + ("yes" if same else f"NO (existing verifier: {show(w.ref_ratio) if w.ref_ratio is not None else 'n/a'})")
        )
    ok_ratio = (
        ok1 and x1 == (F1 - gamma, F0) and f1 == pf.f_direct(x1) and is_exact(ratio)
        and same and w.ref_ok is True and ratio > rate_1d
    )
    led.record(
        f"{pid}_RATIO", ok_ratio,
        f"x1 = x0 - gamma*grad f(x0) = ({F1 - gamma}, 0) lies in {', '.join(region_name(r, k) for r, k in regs1[:3])}; "
        f"f(x1) = {show(f1)}; f(x1)/f(x0) = {show(ratio)} = {dec(ratio, 12)}.. (floor) > max(1 - gamma*q, gamma - 1)^2 "
        f"= {rate_1d}; {ref_cmp}",
    )
    return info


# ------------------------------------------------------------------------------
# Convex "Moreau polyline" witnesses of certify_exact_ext:
#   f(x) = sup_g [ <x,g> - |g|^2/2 - h(g) ],   h(g) = max_j ( <V_j, g> - P_j )
#        = min over the simplex of  sum_j l_j P_j + |x - sum_j l_j V_j|^2 / 2
# ------------------------------------------------------------------------------

def perp(d):
    return (-d[1], d[0])


def lower_hull_candidate(pts: list) -> list:
    """UNTRUSTED candidate generator: incremental convex hull of the integer points
    pts[j] = (X_j, Y_j, Z_j) in R^3; returns the facets (a, b, c) whose outward normal
    points strictly downwards.  Nothing proved below relies on this routine being correct:
    every triangle it returns is re-verified from scratch."""
    n = len(pts)

    def plane(a, b, c):
        ax, ay, az = pts[a]
        bx, by, bz = pts[b]
        cx, cy, cz = pts[c]
        ux, uy, uz = bx - ax, by - ay, bz - az
        vx, vy, vz = cx - ax, cy - ay, cz - az
        nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        return nx, ny, nz, nx * ax + ny * ay + nz * az

    i0, i1, i2, i3 = 0, n - 1, None, None
    for k in range(1, n - 1):
        nx, ny, nz, off = plane(i0, i1, k)
        if nx or ny or nz:
            i2 = k
            break
    if i2 is None:
        raise ValueError("all lifted points collinear")
    side = 0
    for k in range(1, n - 1):
        if k == i2:
            continue
        side = nx * pts[k][0] + ny * pts[k][1] + nz * pts[k][2] - off
        if side:
            i3 = k
            break
    if i3 is None:
        raise ValueError("all lifted points coplanar")
    facets: dict = {}          # id -> (a, b, c, nx, ny, nz, off), outward normal
    owner: dict = {}           # directed edge (a, b) -> facet id
    at_vertex: dict = {}       # vertex -> set of facet ids
    counter = [0]

    def add(a, b, c):
        nx_, ny_, nz_, off_ = plane(a, b, c)
        if not (nx_ or ny_ or nz_):
            raise ValueError("degenerate (collinear) facet in the candidate hull")
        fid = counter[0]
        counter[0] += 1
        facets[fid] = (a, b, c, nx_, ny_, nz_, off_)
        owner[(a, b)] = fid
        owner[(b, c)] = fid
        owner[(c, a)] = fid
        for v in (a, b, c):
            at_vertex.setdefault(v, set()).add(fid)

    def remove(fid):
        a, b, c = facets[fid][:3]
        del facets[fid]
        for e in ((a, b), (b, c), (c, a)):
            if owner.get(e) == fid:
                del owner[e]
        for v in (a, b, c):
            at_vertex[v].discard(fid)

    def sees(fid, p):
        f = facets[fid]
        return f[3] * p[0] + f[4] * p[1] + f[5] * p[2] - f[6] > 0

    a, b, c = (i0, i2, i1) if side > 0 else (i0, i1, i2)
    add(a, b, c)
    add(b, a, i3)
    add(c, b, i3)
    add(a, c, i3)
    done = {i0, i1, i2, i3}
    prev = i3
    for p in range(n):
        if p in done:
            continue
        pt = pts[p]
        seed = None
        for fid in at_vertex.get(prev, ()):
            if sees(fid, pt):
                seed = fid
                break
        if seed is None:
            for fid in facets:
                if sees(fid, pt):
                    seed = fid
                    break
        if seed is None:
            continue                       # inside the current hull
        visible = {seed}
        stack = [seed]
        while stack:
            a, b, c = facets[stack.pop()][:3]
            for e in ((b, a), (c, b), (a, c)):
                nb = owner[e]
                if nb not in visible and sees(nb, pt):
                    visible.add(nb)
                    stack.append(nb)
        horizon = []
        for fid in visible:
            a, b, c = facets[fid][:3]
            for e in ((a, b), (b, c), (c, a)):
                if owner[(e[1], e[0])] not in visible:
                    horizon.append(e)
        for fid in visible:
            remove(fid)
        for a, b in horizon:
            add(a, b, p)
        prev = p
    return [f[:3] for f in facets.values() if f[5] < 0]


class PointTree:
    """Bounding-box tree over the index range of the integer points (X_m, Y_m, Z_m), used
    to evaluate  val_m = a1*X_m + a2*Y_m - a3*Z_m - h  (a3 >= 0)  for ALL m rigorously:
    a subtree is skipped only when the exact upper bound of val over its box is < 0."""

    def __init__(self, X: list, Y: list, Z: list, leaf: int = 8) -> None:
        self.X, self.Y, self.Z = X, Y, Z
        self.nodes: list = []
        self.root = self._build(0, len(X), leaf)

    def _build(self, lo: int, hi: int, leaf: int) -> int:
        if hi - lo <= leaf:
            left = right = -1
        else:
            mid = (lo + hi) // 2
            left = self._build(lo, mid, leaf)
            right = self._build(mid, hi, leaf)
        xs, ys, zs = self.X[lo:hi], self.Y[lo:hi], self.Z[lo:hi]
        self.nodes.append((lo, hi, min(xs), max(xs), min(ys), max(ys), min(zs), left, right))
        return len(self.nodes) - 1

    def scan(self, a1: int, a2: int, a3: int, h: int) -> tuple[int, list]:
        """(number of m with val_m > 0, list of all m with val_m == 0)."""
        X, Y, Z = self.X, self.Y, self.Z
        positive = 0
        zero: list = []
        stack = [self.root]
        while stack:
            lo, hi, xmin, xmax, ymin, ymax, zmin, left, right = self.nodes[stack.pop()]
            ub = a1 * (xmax if a1 >= 0 else xmin) + a2 * (ymax if a2 >= 0 else ymin) - a3 * zmin - h
            if ub < 0:
                continue
            if left < 0:
                for m in range(lo, hi):
                    val = a1 * X[m] + a2 * Y[m] - a3 * Z[m] - h
                    if val > 0:
                        positive += 1
                    elif val == 0:
                        zero.append(m)
            else:
                stack.append(left)
                stack.append(right)
        return positive, zero


def int_scale(w) -> tuple[int, int, int]:
    """(W1, W2, D) with w = (W1, W2)/D, D > 0."""
    m = lcm(w[0].denominator, w[1].denominator)
    return (w[0].numerator * (m // w[0].denominator), w[1].numerator * (m // w[1].denominator), m)


class MoreauFunction:
    """The lifted points (V_j, P_j) and the certified cell complex of f."""

    def __init__(self, V: list, P: list) -> None:
        self.V = [(Fraction(a), Fraction(b)) for a, b in V]
        self.P = [Fraction(p) for p in P]
        self.n = len(self.V)
        dx = 1
        for a, b in self.V:
            dx = lcm(lcm(dx, a.denominator), b.denominator)
        dz = 1
        for p in self.P:
            dz = lcm(dz, p.denominator)
        self.DX, self.DZ = dx, dz
        self.X = [(a * dx).numerator for a, _ in self.V]
        self.Y = [(b * dx).numerator for _, b in self.V]
        self.Z = [(p * dz).numerator for p in self.P]
        self.tree = PointTree(self.X, self.Y, self.Z)
        self.problems: list[str] = []
        self.x1 = Aff(1, 0, 0)
        self.x2 = Aff(0, 1, 0)

    # --- exact scans over all points ---------------------------------------------
    def support_scan(self, g, a: int) -> tuple[int, list]:
        """val_m = <V_m, g> - P_m - (<V_a, g> - P_a) for all m: (#positive, zero set)."""
        g1, g2, dg = int_scale(g)
        a1, a2, a3 = self.DZ * g1, self.DZ * g2, self.DX * dg
        h = a1 * self.X[a] + a2 * self.Y[a] - a3 * self.Z[a]
        return self.tree.scan(a1, a2, a3, h)

    def half_plane_scan(self, w, i: int) -> tuple[int, list]:
        """val_m = <V_m - V_i, w> for all m: (#positive, zero set)."""
        w1, w2, _ = int_scale(w)
        return self.tree.scan(w1, w2, 0, w1 * self.X[i] + w2 * self.Y[i])

    def h_direct(self, g) -> Fraction:
        return max(self.V[m][0] * g[0] + self.V[m][1] * g[1] - self.P[m] for m in range(self.n))

    def dual_value(self, x, g) -> Fraction:
        """<x,g> - |g|^2/2 - h(g) with h evaluated over all points (a lower bound of f(x))."""
        return dot(x, g) - HALF * dot(g, g) - self.h_direct(g)

    # --- region polynomials from the definition -----------------------------------
    def cell_maps(self, j: int):
        """(primal, dual, g1, g2) on the cell region of V_j: l = e_j, z = V_j, g = x - V_j."""
        vj, pj = self.V[j], self.P[j]
        g1, g2 = self.x1 - vj[0], self.x2 - vj[1]
        half_g2 = (g1 * g1 + g2 * g2).scale(HALF)
        primal = Quad(0, 0, 0, 0, 0, pj) + half_g2
        dual = self.x1 * g1 + self.x2 * g2 - half_g2 - Quad.of_aff(g1.scale(vj[0]) + g2.scale(vj[1]) - pj)
        return primal, dual, g1, g2

    def edge_maps(self, i: int, j: int):
        """(primal, dual, a, g1, g2) on the edge region of [V_i, V_j]: z = V_i + a d,
        l = (1-a) e_i + a e_j, g = x - z with <d, g> = P_j - P_i."""
        vi, d = self.V[i], sub(self.V[j], self.V[i])
        dp = self.P[j] - self.P[i]
        a = ((self.x1 - vi[0]).scale(d[0]) + (self.x2 - vi[1]).scale(d[1]) - dp).scale(div(1, dot(d, d)))
        g1 = self.x1 - (a.scale(d[0]) + vi[0])
        g2 = self.x2 - (a.scale(d[1]) + vi[1])
        half_g2 = (g1 * g1 + g2 * g2).scale(HALF)
        primal = Quad.of_aff(a.scale(dp) + self.P[i]) + half_g2
        dual = self.x1 * g1 + self.x2 * g2 - half_g2 - Quad.of_aff(g1.scale(vi[0]) + g2.scale(vi[1]) - self.P[i])
        return primal, dual, a, g1, g2

    def face_maps(self, tri, g):
        """(primal, dual, (la, lb, lc)) on the face region of the triangle: z = x - g,
        l = barycentric coordinates of z."""
        a, b, c = tri
        va = self.V[a]
        d1, d2 = sub(self.V[b], va), sub(self.V[c], va)
        det = cross(d1, d2)
        z1, z2 = self.x1 - g[0] - va[0], self.x2 - g[1] - va[1]
        lb = (z1.scale(d2[1]) - z2.scale(d2[0])).scale(div(1, det))
        lc = (z2.scale(d1[0]) - z1.scale(d1[1])).scale(div(1, det))
        la = Aff(0, 0, 1) - lb - lc
        primal = Quad.of_aff(la.scale(self.P[a]) + lb.scale(self.P[b]) + lc.scale(self.P[c]) + HALF * dot(g, g))
        dual = Quad.of_aff(self.x1.scale(g[0]) + self.x2.scale(g[1]) - (HALF * dot(g, g) + dot(va, g) - self.P[a]))
        return primal, dual, (la, lb, lc)

    # --- certified complex -----------------------------------------------------------
    def build_complex(self) -> None:
        V, P, n, bad = self.V, self.P, self.n, self.problems
        self.tris = [(a, c, b) for a, b, c in lower_hull_candidate(list(zip(self.X, self.Y, self.Z)))]
        self.gF: list = []
        self.SF: list = []
        for a, b, c in self.tris:
            d1, d2 = sub(V[b], V[a]), sub(V[c], V[a])
            det = cross(d1, d2)
            if det <= 0:
                bad.append(f"triangle ({a},{b},{c}) not counter-clockwise")
                self.gF.append((F0, F0))
                self.SF.append(frozenset())
                continue
            p1, p2 = P[b] - P[a], P[c] - P[a]
            g = (div(p1 * d2[1] - p2 * d1[1], det), div(d1[0] * p2 - d2[0] * p1, det))
            positive, zero = self.support_scan(g, a)
            if positive or not {a, b, c} <= set(zero):
                bad.append(f"plane of triangle ({a},{b},{c}) does not support the lifted points")
            if len(zero) != 3:
                bad.append(f"plane of triangle ({a},{b},{c}) contains {len(zero)} lifted points (degenerate case not handled)")
            self.gF.append(g)
            self.SF.append(frozenset(zero))
        # edges
        emap: dict = {}
        for fi, (a, b, c) in enumerate(self.tris):
            for i, j, k in ((a, b, c), (b, c, a), (c, a, b)):
                emap.setdefault((i, j) if i < j else (j, i), []).append((fi, k))
        self.edges: dict = {}
        for (i, j), lst in emap.items():
            d = sub(V[j], V[i])
            u = perp(d)
            if len(lst) == 2:
                (f1, k1), (f2, k2) = lst
                s1, s2 = cross(d, sub(V[k1], V[i])), cross(d, sub(V[k2], V[i]))
                if not s1 * s2 < 0:
                    bad.append(f"edge ({i},{j}): third vertices not on opposite sides")
                    continue
                fl, fr = (f1, f2) if s1 > 0 else (f2, f1)
                delta = sub(self.gF[fl], self.gF[fr])
                s = div(dot(delta, u), dot(u, u))
                if not (delta == (s * u[0], s * u[1]) and s >= 0):
                    bad.append(f"edge ({i},{j}): dual segment not along the bisector")
                    continue
                kind = "seg" if s > 0 else "point"
                if kind == "seg" and (self.SF[fl] & self.SF[fr]) != {i, j}:
                    bad.append(f"edge ({i},{j}): active set on the dual segment is not {{i,j}}")
                self.edges[(i, j)] = (kind, self.gF[fr], delta, (fl, fr))
            elif len(lst) == 1:
                f1, k1 = lst[0]
                w = (-u[0], -u[1]) if cross(d, sub(V[k1], V[i])) > 0 else u
                positive, _zero = self.half_plane_scan(w, i)
                if positive:
                    bad.append(f"boundary edge ({i},{j}): a point lies strictly outside")
                if {m for m in self.SF[f1] if dot(sub(V[m], V[i]), w) == 0} != {i, j}:
                    bad.append(f"boundary edge ({i},{j}): active set on the dual ray is not {{i,j}}")
                self.edges[(i, j)] = ("ray", self.gF[f1], w, (f1,))
            else:
                bad.append(f"edge ({i},{j}) lies in {len(lst)} triangles")
        # vertex stars -> cells
        star: dict = {}
        for fi, (a, b, c) in enumerate(self.tris):
            for j, p, r in ((a, b, c), (b, c, a), (c, a, b)):
                star.setdefault(j, []).append((p, r, fi))
        self.cells: dict = {}
        for j, lst in star.items():
            nxt = {p: (r, fi) for p, r, fi in lst}
            preds = {r for _, r, _ in lst}
            starts = [p for p in nxt if p not in preds]
            if len(nxt) != len(lst) or len(starts) > 1:
                bad.append(f"star of vertex {j} is not a fan or a cycle")
                continue
            bounded = not starts
            p0 = starts[0] if starts else lst[0][0]
            nbrs, faces, cur = [p0], [], p0
            while cur in nxt and len(faces) < len(lst):
                cur, fi = nxt[cur]
                faces.append(fi)
                nbrs.append(cur)
                if bounded and cur == p0:
                    break
            if len(faces) != len(lst) or (bounded and nbrs[-1] != p0):
                bad.append(f"star of vertex {j} is not a single fan or cycle")
                continue
            dirs = [sub(V[i], V[j]) for i in nbrs]
            pts = [self.gF[fi] for fi in faces]
            if bounded:
                dirs = dirs[:-1]
                halves = [0 if (e[1] > 0 or (e[1] == 0 and e[0] > 0)) else 1 for e in dirs]
                wraps = sum(1 for t in range(len(dirs)) if halves[t] == 1 and halves[(t + 1) % len(dirs)] == 0)
                if wraps != 1:
                    bad.append(f"star of vertex {j} winds {wraps} times")
                    continue
                self.cells[j] = (True, nbrs[:-1], pts, None, None)
            else:
                e0 = self.edges.get((min(j, nbrs[0]), max(j, nbrs[0])))
                e1 = self.edges.get((min(j, nbrs[-1]), max(j, nbrs[-1])))
                if any(cross(dirs[0], e) < 0 for e in dirs[1:]) or e0 is None or e1 is None or e0[0] != "ray" or e1[0] != "ray":
                    bad.append(f"boundary fan of vertex {j} is not convex")
                    continue
                self.cells[j] = (False, nbrs, pts, e0[2], e1[2])
        # points that are not vertices of the triangulation
        self.others = [m for m in range(n) if m not in star]
        X, Y = self.X, self.Y
        boxes = [
            (min(X[a], X[b], X[c]), max(X[a], X[b], X[c]), min(Y[a], Y[b], Y[c]), max(Y[a], Y[b], Y[c]))
            for a, b, c in self.tris
        ]
        for m in self.others:
            xm, ym = X[m], Y[m]
            located = False
            for fi, (x_lo, x_hi, y_lo, y_hi) in enumerate(boxes):
                if x_lo <= xm <= x_hi and y_lo <= ym <= y_hi:
                    a, b, c = self.tris[fi]
                    if (
                        (X[b] - X[a]) * (ym - Y[a]) - (Y[b] - Y[a]) * (xm - X[a]) >= 0
                        and (X[c] - X[b]) * (ym - Y[b]) - (Y[c] - Y[b]) * (xm - X[b]) >= 0
                        and (X[a] - X[c]) * (ym - Y[c]) - (Y[a] - Y[c]) * (xm - X[c]) >= 0
                    ):
                        located = True
                        break
            if not located:
                bad.append(f"point {m} is neither a vertex of the triangulation nor inside one of its triangles")

    def in_cell(self, j: int, g) -> bool:
        vj, pj = self.V[j], self.P[j]
        return all(dot(sub(vj, self.V[i]), g) >= pj - self.P[i] for i in self.cells[j][1])

    def edge_param(self, key) -> tuple[Aff, Aff]:
        """x = V_i + a*d + base + t*dir as affine functions of (a, t)."""
        i, j = key
        _kind, base, dirv, _faces = self.edges[key]
        vi, d = self.V[i], sub(self.V[j], self.V[i])
        return (Aff(d[0], dirv[0], vi[0] + base[0]), Aff(d[1], dirv[1], vi[1] + base[1]))


def moreau_region_name(kind: str, key) -> str:
    if kind == "cell":
        return f"cell region of V_{key}"
    if kind == "edge":
        return f"edge region of [V_{key[0]}, V_{key[1]}]"
    return f"face region {key}"


def verify_moreau_witness(w: Witness, led: Ledger) -> dict:
    pid = "PF_" + w.wid
    q, gamma = w.q, w.gamma
    n = len(w.V)
    info: dict = {"N": n}
    print(
        f"--- {w.wid}: f = (|.|^2/2 + h)^*, h(g) = max_j(<V_j, g> - P_j) (Moreau envelope of the lower convex envelope "
        f"of the lifted points), class: convex, 1-smooth, q-PL; q = {q}, gamma = {gamma}, {n} points; {w.params}",
        flush=True,
    )
    ok_par = (
        n >= 3 and len(w.P) == n and 0 < q < 1 and 1 < gamma < 2 - q and is_exact(q) and is_exact(gamma)
        and all(is_exact(c) for v in w.V for c in v) and all(is_exact(p) for p in w.P)
        and tuple(w.V[0]) == (F0, F0) and w.P[0] == 0 and min(w.P) == 0
        and len({(Fraction(a), Fraction(b)) for a, b in w.V}) == n
    )
    led.record(
        f"{pid}_PARAMETERS", ok_par,
        f"{n} pairwise distinct points V_j, V_0 = (0,0), P_0 = 0 = min_j P_j, 0 < q < 1, 1 < gamma < 2 - q, "
        "all data exact rationals",
    )
    if not ok_par:
        return info
    mf = MoreauFunction(w.V, w.P)
    V, P = mf.V, mf.P
    try:
        mf.build_complex()
    except ValueError as exc:
        led.record(f"{pid}_COMPLEX", False, f"candidate lower-hull triangulation could not be generated ({exc})")
        return info
    n_seg = sum(1 for e in mf.edges.values() if e[0] == "seg")
    n_ray = sum(1 for e in mf.edges.values() if e[0] == "ray")
    n_pt = sum(1 for e in mf.edges.values() if e[0] == "point")
    n_bd = sum(1 for c in mf.cells.values() if c[0])
    n_big = sum(1 for s in mf.SF if len(s) > 3)
    n_regions = len(mf.cells) + n_seg + n_ray + len(mf.tris)
    ok_cx = not mf.problems
    led.record(
        f"{pid}_COMPLEX", ok_cx,
        f"certified cell complex of h: {len(mf.tris)} counter-clockwise triangles (candidate from an untrusted hull "
        "routine, each re-verified) whose planes lie on or below ALL lifted points (exact, bounding-box tree over all "
        f"{n} points) and contain exactly the 3 lifted vertices ({n_big} degenerate); every edge in 1 or 2 triangles: "
        f"{n_seg} dual segments [g_F', g_F] with third vertices on opposite sides and active set {{i,j}}, {n_pt} of zero "
        f"length, {n_ray} boundary edges whose outward normal ray keeps all points on the inner side; {len(mf.cells)} vertex "
        f"stars: {n_bd} closed cycles winding exactly once, {len(mf.cells) - n_bd} convex boundary fans; {len(mf.others)} "
        "points that are not vertices lie in a triangle. By (T6),(T7): every x lies in one of "
        f"{n_regions} regions ({len(mf.cells)} cells V_j + C_j, {n_seg + n_ray} edge regions, {len(mf.tris)} face regions)"
        + (f" [{'; '.join(mf.problems[:3])}]" if mf.problems else ""),
    )
    if not ok_cx:
        return info

    cellp = {j: mf.cell_maps(j) for j in mf.cells}
    edgep = {key: mf.edge_maps(*key) for key, e in mf.edges.items() if e[0] != "point"}
    facep = [mf.face_maps(tri, g) for tri, g in zip(mf.tris, mf.gF)]

    def poly(kind: str, key) -> Quad:
        if kind == "cell":
            return cellp[key][0]
        return edgep[key][0] if kind == "edge" else facep[key][0]

    # ---- f equals the region polynomial (weak duality) --------------------------------
    ok_dual = all(m[0].same(m[1]) for m in cellp.values()) and all(m[0].same(m[1]) for m in facep)
    for key, (primal, dual, a, g1, g2) in edgep.items():
        _kind, base, dirv, _faces = mf.edges[key]
        px1, px2 = mf.edge_param(key)
        ok_dual = ok_dual and primal.same(dual) and a.compose(px1, px2).same(Aff(1, 0, 0))
        ok_dual = ok_dual and g1.compose(px1, px2).same(Aff(0, dirv[0], base[0]))
        ok_dual = ok_dual and g2.compose(px1, px2).same(Aff(0, dirv[1], base[1]))
    for (a, b, c), g, (_p, _d, (la, lb, lc)) in zip(mf.tris, mf.gF, facep):
        z1 = la.scale(V[a][0]) + lb.scale(V[b][0]) + lc.scale(V[c][0])
        z2 = la.scale(V[a][1]) + lb.scale(V[b][1]) + lc.scale(V[c][1])
        ok_dual = ok_dual and z1.same(mf.x1 - g[0]) and z2.same(mf.x2 - g[1])
    led.record(
        f"{pid}_DUALITY", ok_dual,
        f"on each of the {n_regions} regions the primal value sum l_j P_j + |x - z|^2/2 at the region's (l, z) and the "
        "dual value <x,g> - |g|^2/2 - (<V_i, g> - P_i) at g = x - z (i a vertex of the region's simplex, active there "
        "by COMPLEX) are the SAME polynomial in x (exact identity; edge coordinates (a,t) and barycentric coordinates "
        "checked as identities); by weak duality f equals that polynomial on the region",
    )

    # ---- definition cross-check at sample points ----------------------------------------
    def contains(kind: str, key, x) -> bool:
        """exact membership of x in the region."""
        if kind == "cell":
            return mf.in_cell(key, sub(x, V[key]))
        if kind == "edge":
            _p, _d, a, g1, g2 = edgep[key]
            ekind, base, dirv, _faces = mf.edges[key]
            if not 0 <= a.at(x) <= 1:
                return False
            t = div(dot(sub((g1.at(x), g2.at(x)), base), dirv), dot(dirv, dirv))
            return t >= 0 and (ekind == "ray" or t <= 1)
        la, lb, lc = facep[key][2]
        return la.at(x) >= 0 and lb.at(x) >= 0 and lc.at(x) >= 0

    def locate(x) -> list:
        """all regions containing x."""
        return (
            [("cell", j) for j in mf.cells if contains("cell", j, x)]
            + [("edge", key) for key in edgep if contains("edge", key, x)]
            + [("face", fi) for fi in range(len(facep)) if contains("face", fi, x)]
        )

    def grad_at(p: Quad, x):
        gs, gt = p.grad()
        return (gs.at(x), gt.at(x))

    ok_def = True
    n_s = 0
    cell_ids = sorted(mf.cells)
    for j in cell_ids[::max(1, len(cell_ids) // 8)]:
        bounded, _nbrs, pts, r0, r1 = mf.cells[j]
        if bounded:
            g = (div(sum(p[0] for p in pts), len(pts)), div(sum(p[1] for p in pts), len(pts)))
        else:
            g = (pts[0][0] + r0[0] + r1[0], pts[0][1] + r0[1] + r1[1])
        x = (V[j][0] + g[0], V[j][1] + g[1])
        val = cellp[j][0].at(x)
        ok_def = ok_def and val == P[j] + HALF * dot(g, g) and val == mf.dual_value(x, g) and contains("cell", j, x)
        n_s += 1
    edge_ids = sorted(edgep)
    for key in edge_ids[::max(1, len(edge_ids) // 8)]:
        px1, px2 = mf.edge_param(key)
        st = (Fraction(1, 3), HALF)
        x = (px1.at(st), px2.at(st))
        primal, _d, a, g1, g2 = edgep[key]
        g = (g1.at(x), g2.at(x))
        val = primal.at(x)
        direct = P[key[0]] + a.at(x) * (P[key[1]] - P[key[0]]) + HALF * dot(g, g)
        ok_def = ok_def and val == direct and val == mf.dual_value(x, g) and contains("edge", key, x)
        n_s += 1
    for fi in range(0, len(mf.tris), max(1, len(mf.tris) // 8)):
        a, b, c = mf.tris[fi]
        g = mf.gF[fi]
        x = (div(V[a][0] + V[b][0] + V[c][0], 3) + g[0], div(V[a][1] + V[b][1] + V[c][1], 3) + g[1])
        val = facep[fi][0].at(x)
        direct = div(P[a] + P[b] + P[c], 3) + HALF * dot(g, g)
        ok_def = ok_def and val == direct and val == mf.dual_value(x, g) and contains("face", fi, x)
        n_s += 1
    led.record(
        f"{pid}_DEFINITION_SAMPLES", ok_def,
        f"at {n_s} rational sample points (cell, edge and face regions) the region polynomial equals both the primal "
        f"value at an explicit convex combination and the dual value <x,g> - |g|^2/2 - max over ALL {n} points of "
        "(<V_m, g> - P_m), i.e. f evaluated directly from its definition",
    )

    # ---- C^1 gluing ------------------------------------------------------------------------
    def c1_equal_on_line(pa: Quad, pb: Quad, p, r) -> bool:
        if pa.on_line(p, r) != pb.on_line(p, r):
            return False
        ga, gb = pa.grad(), pb.grad()
        return ga[0].on_line(p, r) == gb[0].on_line(p, r) and ga[1].on_line(p, r) == gb[1].on_line(p, r)

    ok_glue = True
    n_lines = 0
    for key, m in edgep.items():
        i, j = key
        _kind, base, dirv, faces = mf.edges[key]
        for v in (i, j):                                     # cell of V_v | edge region
            ok_glue = ok_glue and c1_equal_on_line(cellp[v][0], m[0], (V[v][0] + base[0], V[v][1] + base[1]), dirv)
            n_lines += 1
        d = sub(V[j], V[i])
        for fi in faces:                                     # edge region | face region
            g = mf.gF[fi]
            ok_glue = ok_glue and c1_equal_on_line(m[0], facep[fi][0], (V[i][0] + g[0], V[i][1] + g[1]), d)
            n_lines += 1
    n_corner = 0
    for fi, tri in enumerate(mf.tris):                       # cell of V_v | face region at the corner V_v + g_F
        g = mf.gF[fi]
        for v in tri:
            x = (V[v][0] + g[0], V[v][1] + g[1])
            ok_glue = ok_glue and cellp[v][0].at(x) == facep[fi][0].at(x) and grad_at(cellp[v][0], x) == grad_at(facep[fi][0], x)
            n_corner += 1
    led.record(
        f"{pid}_GLUE_C1", ok_glue,
        f"value and gradient of the two region polynomials coincide identically along the {n_lines} lines carrying the "
        f"common boundaries (cell | edge region, edge region | face region) and at the {n_corner} corners (cell | face)",
    )

    # ---- Hessian bounds ----------------------------------------------------------------------
    ok_hess = True
    kinds = {"cell": set(), "edge": set(), "face": set()}
    for kind, polys in (("cell", [m[0] for m in cellp.values()]), ("edge", [m[0] for m in edgep.values()]),
                        ("face", [m[0] for m in facep])):
        for p in polys:
            h11, h12, h22 = p.hess()
            ok_hess = ok_hess and psd2(h11, h12, h22) and psd2(F1 - h11, -h12, F1 - h22)
            kinds[kind].add((h11 + h22, h11 * h22 - h12 * h12))
    hdesc = "; ".join(
        f"{k} regions: (trace, det) = " + ", ".join(f"({show(t)}, {show(dt)})" for t, dt in sorted(v)[:4])
        + (" ..." if len(v) > 4 else "")
        for k, v in kinds.items()
    )
    led.record(
        f"{pid}_HESSIAN", ok_hess,
        f"0 <= Hess f <= I (non-strict, exact 2x2 tests (T5)) for the constant Hessian of each of the {n_regions} region "
        f"polynomials [{hdesc}]; with GLUE_C1 and (T3): f is convex with 1-Lipschitz gradient on R^2",
    )

    # ---- exact minimisation over all regions ---------------------------------------------------
    def minimise(fn) -> tuple[list, list[str]]:
        out, unbounded = [], []
        for j, (bounded, _nbrs, pts, r0, r1) in mf.cells.items():
            g = fn(cellp[j][0])
            vj = V[j]
            xs = [(vj[0] + p[0], vj[1] + p[1]) for p in pts]

            def inside(x, j=j, vj=vj) -> bool:
                return mf.in_cell(j, sub(x, vj))

            res = min_on_polygon(g, xs, inside) if bounded else min_on_open_chain(g, xs, r0, r1, inside)
            if res is None:
                unbounded.append(moreau_region_name("cell", j))
            else:
                out.append((res[0], res[1], "cell", j))
        for key, m in edgep.items():
            px1, px2 = mf.edge_param(key)
            g = fn(m[0]).compose(px1, px2)
            res = min_on_unit_square(g) if mf.edges[key][0] == "seg" else min_on_half_strip(g)
            if res is None:
                unbounded.append(moreau_region_name("edge", key))
            else:
                out.append((res[0], (px1.at(res[1]), px2.at(res[1])), "edge", key))
        for fi, m in enumerate(facep):
            g = fn(m[0])
            if not (g.ss == 0 and g.st == 0 and g.tt == 0):
                unbounded.append(moreau_region_name("face", fi))
                continue
            gf = mf.gF[fi]
            best = None
            for v in sorted(mf.SF[fi]):                      # affine: minimum over conv{V_m + g_F : m in S_F}
                x = (V[v][0] + gf[0], V[v][1] + gf[1])
                val = g.at(x)
                if best is None or val < best[0]:
                    best = (val, x)
            out.append((best[0], best[1], "face", fi))
        return out, unbounded

    res_pl, unb_pl = minimise(lambda p: pl_margin(p, q))
    ok_pl = not unb_pl and len(res_pl) == n_regions and all(r[0] >= 0 for r in res_pl)
    stmt = "(1/2)|grad f|^2 - q f >= 0 on R^2"
    if res_pl:
        mn = min(res_pl, key=lambda r: r[0])
        zero = [r for r in res_pl if r[0] == 0]
        pos = [r for r in res_pl if r[0] > 0]
        nz = {t: sum(1 for r in zero if r[2] == t) for t in ("cell", "edge", "face")}
        tight = (
            f"the region minimum is exactly 0 on {len(zero)} of the {n_regions} regions ({nz['cell']} cell, "
            f"{nz['edge']} edge, {nz['face']} face)"
        )
        if pos:
            mp = min(pos, key=lambda r: r[0])
            tight += f"; least non-zero region minimum = {show(mp[0])} ({moreau_region_name(mp[2], mp[3])})"
        info["pl_min"] = mn[0]
        info["pl_zero_regions"] = len(zero)
        stmt = (
            f"(1/2)|grad f|^2 - q f >= 0 on R^2 (q = {q}): exact minimum over each of the {n_regions} regions "
            f"(unbounded cells: positive definite form; boundary edge regions: half-strips with positive b^2 coefficient); "
            f"global minimum = {show(mn[0])}, attained at x = {show_pt(mn[1])} ({moreau_region_name(mn[2], mn[3])}); {tight}"
        )
    if unb_pl:
        stmt += f" [boundedness below NOT certified on: {', '.join(unb_pl[:4])}]"
    led.record(f"{pid}_PL", ok_pl, stmt)

    res_f, unb_f = minimise(lambda p: p)
    ok_inf = not unb_f and len(res_f) == n_regions and all(r[0] >= 0 for r in res_f)
    stmt = "f >= 0 on R^2 with f = 0 attained"
    if res_f:
        mfm = min(res_f, key=lambda r: r[0])
        x_min = mfm[1]
        regs = locate(x_min)
        ok_inf = ok_inf and mfm[0] == 0 and len(regs) > 0 and {poly(k, key).at(x_min) for k, key in regs} == {F0}
        ok_inf = ok_inf and mf.dual_value(x_min, (F0, F0)) == 0
        stmt = (
            f"exact minimum of f over each of the {n_regions} regions is >= 0; the global minimum is {show(mfm[0])}, attained "
            f"at x* = {show_pt(x_min)} ({moreau_region_name(mfm[2], mfm[3])}; the dual value at g = 0 is 0 = -h(0) by direct "
            "evaluation); hence inf f = 0"
        )
    if unb_f:
        stmt += f" [boundedness below NOT certified on: {', '.join(unb_f[:4])}]"
    led.record(f"{pid}_INF_ZERO", ok_inf, stmt)

    # ---- start point, step, ratio ---------------------------------------------------------------
    def evaluate(x):
        regs = locate(x)
        return regs, {(poly(k, key).at(x),) + grad_at(poly(k, key), x) for k, key in regs}

    last = n - 1
    if not all(V[last][0] > V[i][0] for i in range(last)):
        led.record(f"{pid}_START_POINT", False, "V_N has the strictly largest first coordinate")
        return info
    g0x = max(div(P[last] - P[i], V[last][0] - V[i][0]) for i in range(last))
    x0 = (V[last][0] + g0x, V[last][1])
    regs0, vals0 = evaluate(x0)
    ok0 = len(regs0) > 0 and len(vals0) == 1
    f0 = g0 = None
    if ok0:
        f0, g01, g02 = next(iter(vals0))
        g0 = (g01, g02)
        ok0 = g0 == (g0x, F0) and f0 > 0 and f0 == P[last] + HALF * g0x * g0x and f0 == mf.dual_value(x0, g0)
    led.record(
        f"{pid}_START_POINT", ok0,
        f"x0 = V_N + (g0x, 0) with g0x = max_i (P_N - P_i)/(V_N[1] - V_i[1]) = {show(g0x)} (the start point of the "
        f"existing verifier) lies in {len(regs0)} region(s) ({', '.join(moreau_region_name(k, key) for k, key in regs0[:3])}), "
        f"all giving f(x0) = {show(f0) if f0 is not None else '?'} (= P_N + g0x^2/2; equal to the dual value over all points) "
        "and grad f(x0) = (g0x, 0)",
    )
    if not ok0:
        return info
    x1 = (x0[0] - gamma * g0[0], x0[1] - gamma * g0[1])
    regs1, vals1 = evaluate(x1)
    if not (len(regs1) > 0 and len(vals1) == 1):
        led.record(f"{pid}_RATIO", False, "x1 lies in a region and all regions containing it agree")
        return info
    f1, g11, g12 = next(iter(vals1))
    ratio = div(f1, f0)
    rate_1d = max(F1 - gamma * q, gamma - F1)
    rate_1d = rate_1d * rate_1d
    info.update({"f0": f0, "f1": f1, "ratio": ratio})
    ref = w.ref_ratio
    consistent = ref is not None and is_exact(ref) and ratio >= ref
    ok_ratio = (
        f1 == mf.dual_value(x1, (g11, g12)) and is_exact(ratio) and consistent and w.ref_ok is True and ratio > rate_1d
    )
    led.record(
        f"{pid}_RATIO", ok_ratio,
        f"x1 = x0 - gamma*grad f(x0) = {show_pt(x1)} lies in {', '.join(moreau_region_name(k, key) for k, key in regs1[:3])}; "
        f"f(x1) = {show(f1)} (equal to the dual value over all points at g = grad f(x1)); EXACT f(x1)/f(x0) = "
        f"{dec(ratio, 14)}.. (floor; exact rational with {ratio.denominator.bit_length()}-bit denominator) > "
        f"max(1 - gamma*q, gamma - 1)^2 = {rate_1d}; the existing verifier ({w.ref_fn}) returns only a Fenchel LOWER bound "
        f"ratio_lb = {dec(ref, 14) if ref is not None else 'n/a'}..; exact - ratio_lb = "
        f"{sci(ratio - ref) if ref is not None else 'n/a'}.. "
        + (">= 0 (consistent)" if consistent else "< 0: INCONSISTENT"),
    )
    return info


# ------------------------------------------------------------------------------
# Fourth form: Stack B's ArcPlusRay convex polygon witness (verify_cross_check_ext)
#   psi(v) = c0 + v_1 + (qt / (2*|d_m|^2)) (<v - v_m, d_m>_+)^2 + iota_K(v)
#   f(x)   = c0 + x_1 - 1/2 + min_{v in K} [ (qt/(2*|d_m|^2))(<v - v_m, d_m>_+)^2 + |y - v|^2/2 ], y = x - e1
# ------------------------------------------------------------------------------

def ar_region_name(region: str, k: int) -> str:
    if region == "int_neg":
        return "interior-minus region K_-"
    if region == "int_pos":
        return "interior-plus region M(K_+)"
    if region == "edge_cpos":
        return "closing-chord-plus edge region"
    if region == "edge_cneg":
        return "closing-chord-minus edge region"
    return f"{'edge' if region == 'edge' else 'vertex'} region {k}"


def in_convex_poly_cc(pts: list, y) -> bool:
    """Explicit certificate y in conv(pts) via fan triangulation from pts[0]."""
    v0 = pts[0]
    w = sub(y, v0)
    for k in range(1, len(pts) - 1):
        p = sub(pts[k], v0)
        r = sub(pts[k + 1], v0)
        det = cross(p, r)
        if det == 0:
            continue
        al = div(cross(w, r), det)
        be = div(cross(p, w), det)
        if al >= 0 and be >= 0 and al + be <= 1:
            return True
    return False


class ArcPlusRayFunction:
    """Exact 2N+3 region piecewise-quadratic Moreau envelope of the ArcPlusRay potential."""

    def __init__(self, V: list, q: Fraction) -> None:
        self.V = [(Fraction(a), Fraction(b)) for a, b in V]
        self.N = len(self.V)
        N = self.N
        self.m = N - 2
        m = self.m
        self.q = Fraction(q)
        self.qt = div(self.q, F1 - self.q)
        self.one_p_qt = F1 + self.qt
        self.d = [sub(self.V[(k + 1) % N], self.V[k]) for k in range(N)]
        self.nu = [(-dk[1], dk[0]) for dk in self.d]
        self.dd = [dot(dk, dk) for dk in self.d]

        self.vm = self.V[m]
        self.v_end = self.V[m + 1]
        self.dm = self.d[m]
        self.ddm = self.dd[m]
        self.c0 = -self.v_end[0] - HALF * self.qt * self.ddm

        # Split closing chord [v_{m+1}, v_0] at exact rational v_cut where <v - v_m, d_m> = 0
        self.alpha_0 = self.alpha_of(self.V[0])
        self.lam_cut = div(F1, F1 - self.alpha_0)
        dc = self.d[m + 1]
        self.v_cut = (self.v_end[0] + self.lam_cut * dc[0], self.v_end[1] + self.lam_cut * dc[1])
        self.v_end_M = (self.vm[0] + self.one_p_qt * self.dm[0], self.vm[1] + self.one_p_qt * self.dm[1])

        self.V_neg = self.V[:m + 1] + [self.v_cut]
        self.V_pos = [self.vm, self.v_end_M, self.v_cut]
        self.V_Kpos = [self.vm, self.v_end, self.v_cut]
        self.nu_neg = [perp(sub(self.V_neg[(k + 1) % len(self.V_neg)], self.V_neg[k])) for k in range(len(self.V_neg))]
        self.nu_pos = [perp(sub(self.V_pos[(k + 1) % 3], self.V_pos[k])) for k in range(3)]
        self.nu_Kpos = [perp(sub(self.V_Kpos[(k + 1) % 3], self.V_Kpos[k])) for k in range(3)]

        self.r_cpos = sub(self.v_cut, self.v_end_M)
        self.det_cpos = cross(self.r_cpos, self.nu[m + 1])
        self.d_v_cpos = sub(self.v_cut, self.v_end)
        self.r_cneg = sub(self.V[0], self.v_cut)
        self.dd_cneg = dot(self.r_cneg, self.r_cneg)

        x1 = Aff(1, 0, 0)
        x2 = Aff(0, 1, 0)
        self.Y = (x1 - F1, x2)
        self.base = Quad.of_aff(x1 + (self.c0 - HALF))

        self.region_keys: list[tuple[str, int]] = (
            [("int_neg", 0), ("int_pos", 0)]
            + [("edge", k) for k in range(m + 1)]
            + [("edge_cpos", 0), ("edge_cneg", 0)]
            + [("vert", k) for k in range(N)]
        )
        self.polys: dict[tuple[str, int], Quad] = {rk: self.build_poly(rk[0], rk[1]) for rk in self.region_keys}

    def alpha_of(self, v) -> Fraction:
        return div(dot(sub(v, self.vm), self.dm), self.ddm)

    def y_of_x(self, x):
        return (x[0] - F1, x[1])

    def x_of_y(self, y):
        return (y[0] + F1, y[1])

    def v_star_aff(self, region: str, k: int) -> tuple[Aff, Aff, str]:
        y1, y2 = self.Y
        m = self.m
        if region == "int_neg":
            return (y1, y2, "neg")
        if region == "int_pos":
            ay = ((y1 - self.vm[0]).scale(self.dm[0]) + (y2 - self.vm[1]).scale(self.dm[1])).scale(div(F1, self.ddm))
            return (y1 - ay.scale(self.q * self.dm[0]), y2 - ay.scale(self.q * self.dm[1]), "pos")
        if region == "edge":
            if k < m:
                vk, dk = self.V[k], self.d[k]
                a = ((y1 - vk[0]).scale(dk[0]) + (y2 - vk[1]).scale(dk[1])).scale(div(F1, self.dd[k]))
                return (a.scale(dk[0]) + vk[0], a.scale(dk[1]) + vk[1], "neg")
            a = ((y1 - self.vm[0]).scale(self.dm[0]) + (y2 - self.vm[1]).scale(self.dm[1])).scale(
                div(F1, self.one_p_qt * self.ddm)
            )
            return (a.scale(self.dm[0]) + self.vm[0], a.scale(self.dm[1]) + self.vm[1], "pos")
        if region == "edge_cpos":
            dy1 = y1 - self.v_end_M[0]
            dy2 = y2 - self.v_end_M[1]
            nm1 = self.nu[m + 1]
            a = (dy1.scale(nm1[1]) - dy2.scale(nm1[0])).scale(div(F1, self.det_cpos))
            return (a.scale(self.d_v_cpos[0]) + self.v_end[0], a.scale(self.d_v_cpos[1]) + self.v_end[1], "pos")
        if region == "edge_cneg":
            a = ((y1 - self.v_cut[0]).scale(self.r_cneg[0]) + (y2 - self.v_cut[1]).scale(self.r_cneg[1])).scale(
                div(F1, self.dd_cneg)
            )
            return (a.scale(self.r_cneg[0]) + self.v_cut[0], a.scale(self.r_cneg[1]) + self.v_cut[1], "neg")
        # vertex region
        vk = self.V[k]
        return (Aff(0, 0, vk[0]), Aff(0, 0, vk[1]), "pos" if k == m + 1 else "neg")

    def m_of_aff(self, v1: Aff, v2: Aff, sign: str) -> tuple[Aff, Aff]:
        if sign == "neg":
            return (v1, v2)
        al = ((v1 - self.vm[0]).scale(self.dm[0]) + (v2 - self.vm[1]).scale(self.dm[1])).scale(div(F1, self.ddm))
        return (v1 + al.scale(self.qt * self.dm[0]), v2 + al.scale(self.qt * self.dm[1]))

    def build_poly(self, region: str, k: int) -> Quad:
        y1, y2 = self.Y
        v1, v2, sign = self.v_star_aff(region, k)
        r1, r2 = y1 - v1, y2 - v2
        p = self.base + (r1 * r1 + r2 * r2).scale(HALF)
        if sign == "pos":
            tdot = (v1 - self.vm[0]).scale(self.dm[0]) + (v2 - self.vm[1]).scale(self.dm[1])
            p = p + (tdot * tdot).scale(div(self.qt, F2 * self.ddm))
        return p

    def poly(self, region: str, k: int) -> Quad:
        return self.polys[(region, k)]

    def param(self, region: str, k: int) -> tuple[Aff, Aff]:
        m = self.m
        if region == "edge":
            if k < m:
                p, u, w = self.x_of_y(self.V[k]), self.d[k], self.nu[k]
            else:
                p = self.x_of_y(self.vm)
                u = (self.one_p_qt * self.dm[0], self.one_p_qt * self.dm[1])
                w = self.nu[m]
        elif region == "edge_cpos":
            p, u, w = self.x_of_y(self.v_end_M), self.r_cpos, self.nu[m + 1]
        elif region == "edge_cneg":
            p, u, w = self.x_of_y(self.v_cut), self.r_cneg, self.nu[m + 1]
        else:
            p = self.x_of_y(self.v_end_M if k == m + 1 else self.V[k])
            u, w = self.nu[(k - 1) % self.N], self.nu[k]
        return (Aff(u[0], w[0], p[0]), Aff(u[1], w[1], p[1]))

    def in_neg_hp(self, y) -> bool:
        return all(dot(self.nu_neg[k], sub(y, self.V_neg[k])) <= 0 for k in range(len(self.V_neg)))

    def in_pos_hp(self, y) -> bool:
        return all(dot(self.nu_pos[k], sub(y, self.V_pos[k])) <= 0 for k in range(3))

    def in_Kpos_hp(self, v) -> bool:
        return all(dot(self.nu_Kpos[k], sub(v, self.V_Kpos[k])) <= 0 for k in range(3))

    def locate(self, y) -> list[tuple[str, int]]:
        found: list[tuple[str, int]] = []
        N, m = self.N, self.m
        if in_convex_poly_cc(self.V_neg, y):
            found.append(("int_neg", 0))
        if in_convex_poly_cc(self.V_pos, y):
            found.append(("int_pos", 0))
        for k in range(m):
            w = sub(y, self.V[k])
            a = div(dot(w, self.d[k]), self.dd[k])
            b = div(dot(w, self.nu[k]), self.dd[k])
            if 0 <= a <= 1 and b >= 0:
                found.append(("edge", k))
        wm = sub(y, self.vm)
        am = div(dot(wm, self.dm), self.one_p_qt * self.ddm)
        bm = div(dot(wm, self.nu[m]), self.ddm)
        if 0 <= am <= 1 and bm >= 0:
            found.append(("edge", m))
        wcp = sub(y, self.v_end_M)
        acp = div(cross(wcp, self.nu[m + 1]), self.det_cpos)
        bcp = div(cross(self.r_cpos, wcp), self.det_cpos)
        if 0 <= acp <= 1 and bcp >= 0:
            found.append(("edge_cpos", 0))
        wcn = sub(y, self.v_cut)
        acn = div(dot(wcn, self.r_cneg), self.dd_cneg)
        bcn = div(dot(wcn, self.nu[m + 1]), self.dd[m + 1])
        if 0 <= acn <= 1 and bcn >= 0:
            found.append(("edge_cneg", 0))
        for k in range(N):
            base_v = self.v_end_M if k == m + 1 else self.V[k]
            w = sub(y, base_v)
            np_, nk = self.nu[(k - 1) % N], self.nu[k]
            det = cross(np_, nk)
            l1 = div(cross(w, nk), det)
            l2 = div(cross(np_, w), det)
            if l1 >= 0 and l2 >= 0:
                found.append(("vert", k))
        return found

    def f_direct(self, x) -> Fraction:
        """Independent direct evaluation of f(x) = c0 + x_1 - 1/2 + min(min_{K_-} Phi_y, min_{K_+} Phi_y)."""
        y = self.y_of_x(x)
        if self.in_neg_hp(y):
            phi_neg = F0
        else:
            best = None
            n_neg = len(self.V_neg)
            for k in range(n_neg):
                vk = self.V_neg[k]
                dk = sub(self.V_neg[(k + 1) % n_neg], vk)
                w = sub(y, vk)
                t = div(dot(w, dk), dot(dk, dk))
                t = F0 if t < 0 else (F1 if t > 1 else t)
                r = (w[0] - t * dk[0], w[1] - t * dk[1])
                v2 = dot(r, r)
                if best is None or v2 < best:
                    best = v2
            phi_neg = HALF * best
        v1 = Aff(1, 0, 0)
        v2 = Aff(0, 1, 0)
        dv1, dv2 = v1 - y[0], v2 - y[1]
        tdot = (v1 - self.vm[0]).scale(self.dm[0]) + (v2 - self.vm[1]).scale(self.dm[1])
        phi_pos_q = (dv1 * dv1 + dv2 * dv2).scale(HALF) + (tdot * tdot).scale(div(self.qt, F2 * self.ddm))
        phi_pos, _ = min_on_polygon(phi_pos_q, self.V_Kpos, self.in_Kpos_hp)
        return self.c0 + x[0] - HALF + (phi_neg if phi_neg <= phi_pos else phi_pos)


def minimise_arc_ray(af: ArcPlusRayFunction, fn) -> tuple[list, list[str]]:
    out = []
    unbounded: list[str] = []
    xs_neg = [af.x_of_y(v) for v in af.V_neg]
    v, x = min_on_polygon(fn(af.poly("int_neg", 0)), xs_neg, lambda p: af.in_neg_hp(af.y_of_x(p)))
    out.append((v, x, "int_neg", 0))
    xs_pos = [af.x_of_y(v) for v in af.V_pos]
    v, x = min_on_polygon(fn(af.poly("int_pos", 0)), xs_pos, lambda p: af.in_pos_hp(af.y_of_x(p)))
    out.append((v, x, "int_pos", 0))
    for rk in af.region_keys:
        region, k = rk
        if region in ("int_neg", "int_pos"):
            continue
        minimiser = min_on_quadrant if region == "vert" else min_on_half_strip
        px1, px2 = af.param(region, k)
        res = minimiser(fn(af.poly(region, k)).compose(px1, px2))
        if res is None:
            unbounded.append(ar_region_name(region, k))
            continue
        out.append((res[0], (px1.at(res[1]), px2.at(res[1])), region, k))
    return out, unbounded


def verify_arc_plus_ray_witness(w: Witness, led: Ledger) -> dict:
    pid = "PF_" + w.wid
    q, gamma = w.q, w.gamma
    V = [(Fraction(a), Fraction(b)) for a, b in w.V]
    N = len(V)
    m = N - 2
    n_reg = 2 * N + 3
    info: dict = {"N": N}
    print(
        f"--- {w.wid}: ArcPlusRay convex Moreau witness on R^2; q = {q}, gamma = {gamma}, N = {N}; {w.params}",
        flush=True,
    )

    ok_par = (
        N >= 4 and V[0] == (F0, F0) and 0 < q < 1 and 1 < gamma < 2 - q
        and all(is_exact(c) for v in w.V for c in v) and is_exact(q) and is_exact(gamma)
    )
    af = ArcPlusRayFunction(V, q) if ok_par else None
    if af is not None:
        ok_par = (
            af.c0 > 0
            and all(af.alpha_of(V[j]) < 0 for j in range(m))
            and af.alpha_of(af.vm) == 0 and af.alpha_of(af.v_end) == 1
            and 0 < af.lam_cut < 1 and dot(sub(af.v_cut, af.vm), af.dm) == 0
            and af.det_cpos > 0 and af.dd_cneg > 0
        )
    led.record(
        f"{pid}_PARAMETERS", ok_par,
        f"v_0 = (0,0), N = {N} >= 4, 0 < q < 1, 1 < gamma < 2 - q, all data exact rationals, "
        f"c0 = {show(af.c0) if af is not None else '?'} > 0, exact rational split v_cut on closing chord with "
        "<v_cut - v_m, d_m> = 0, arc vertices strictly in {alpha < 0}, v_{m+1} in {alpha > 0}",
    )
    if not ok_par:
        return info

    d, nu, dd = af.d, af.nu, af.dd
    rows = int_rows(V)
    S = [signs_of_affine(nu[k], V[k], rows) for k in range(N)]
    U = [signs_of_affine(nu[(k - 1) % N], V[k], rows) for k in range(N)]

    ok_poly = all(dd[k] > 0 for k in range(N))
    for k in range(N):
        k1 = (k + 1) % N
        for j in range(N):
            if j == k or j == k1:
                ok_poly = ok_poly and S[k][j] == 0
            else:
                ok_poly = ok_poly and S[k][j] < 0
    ok_turn = all(cross(nu[(k - 1) % N], nu[k]) < 0 for k in range(N))
    # Also check strict clockwise orientation of sub-polygons K_- and M(K_+)
    ok_sub = (
        all(cross(sub(af.V_neg[(k + 1) % N], af.V_neg[k]), sub(af.V_neg[(k + 2) % N], af.V_neg[(k + 1) % N])) < 0
            for k in range(N))
        and cross(sub(af.V_pos[1], af.V_pos[0]), sub(af.V_pos[2], af.V_pos[1])) < 0
        and cross(sub(af.V_Kpos[1], af.V_Kpos[0]), sub(af.V_Kpos[2], af.V_Kpos[1])) < 0
    )
    led.record(
        f"{pid}_POLYGON", ok_poly and ok_turn and ok_sub,
        f"all-pairs strict convexity on {N} vertices ({N * (N - 2)} strict inequalities), pointed normal cones, "
        "and strict clockwise orientation of K_-, K_+, and M(K_+)",
    )
    if not (ok_poly and ok_turn and ok_sub):
        return info

    # ---- KKT optimality certificate across all 2N+3 regions -------------------
    ok_kkt = True
    # Interior regions: y - M(v*(y)) == 0 identically, vertices map into K with matching alpha sign
    for reg, poly_y, expect_v, expect_sign in (
        ("int_neg", af.V_neg, af.V_neg, "neg"),
        ("int_pos", af.V_pos, af.V_Kpos, "pos"),
    ):
        v1, v2, sgn = af.v_star_aff(reg, 0)
        m1, m2 = af.m_of_aff(v1, v2, sgn)
        ok_kkt = ok_kkt and sgn == expect_sign and (af.Y[0] - m1).same(Aff(0, 0, 0)) and (af.Y[1] - m2).same(Aff(0, 0, 0))
        for vy, v_exp in zip(poly_y, expect_v):
            xy = af.x_of_y(vy)
            vp = (v1.at(xy), v2.at(xy))
            al = af.alpha_of(vp)
            ok_kkt = ok_kkt and vp == v_exp and (al <= 0 if sgn == "neg" else al >= 0)
    # Edge half-strips: residual y - M(v*) == b * nu_face identically in (a,b), endpoints on face with matching sign
    edge_specs = (
        [(("edge", k), k, V[k], V[(k + 1) % N], "neg") for k in range(m)]
        + [(("edge", m), m, af.vm, af.v_end, "pos")]
        + [(("edge_cpos", 0), m + 1, af.v_end, af.v_cut, "pos")]
        + [(("edge_cneg", 0), m + 1, af.v_cut, V[0], "neg")]
    )
    for (reg, k), face_idx, v_a0, v_a1, expect_sign in edge_specs:
        px1, px2 = af.param(reg, k)
        v1, v2, sgn = af.v_star_aff(reg, k)
        m1, m2 = af.m_of_aff(v1, v2, sgn)
        r1 = (af.Y[0] - m1).compose(px1, px2)
        r2 = (af.Y[1] - m2).compose(px1, px2)
        nf = nu[face_idx]
        ok_kkt = ok_kkt and sgn == expect_sign and r1.same(Aff(0, nf[0], 0)) and r2.same(Aff(0, nf[1], 0))
        v1c, v2c = v1.compose(px1, px2), v2.compose(px1, px2)
        ok_kkt = (
            ok_kkt
            and v1c.v == 0 and v2c.v == 0
            and (v1c.at((F0, F0)), v2c.at((F0, F0))) == v_a0
            and (v1c.at((F1, F0)), v2c.at((F1, F0))) == v_a1
            and (af.alpha_of(v_a0) <= 0 and af.alpha_of(v_a1) <= 0 if sgn == "neg"
                 else af.alpha_of(v_a0) >= 0 and af.alpha_of(v_a1) >= 0)
            and dot(nf, d[face_idx]) == 0 and all(s <= 0 for s in S[face_idx])
        )
    # Vertex quadrants: residual y - M(v_k) == l1*nu_{k-1} + l2*nu_k identically
    for k in range(N):
        km = (k - 1) % N
        px1, px2 = af.param("vert", k)
        v1, v2, sgn = af.v_star_aff("vert", k)
        m1, m2 = af.m_of_aff(v1, v2, sgn)
        r1 = (af.Y[0] - m1).compose(px1, px2)
        r2 = (af.Y[1] - m2).compose(px1, px2)
        ok_kkt = (
            ok_kkt
            and r1.same(Aff(nu[km][0], nu[k][0], 0)) and r2.same(Aff(nu[km][1], nu[k][1], 0))
            and (af.alpha_of(V[k]) <= 0 if sgn == "neg" else af.alpha_of(V[k]) >= 0)
            and all(s <= 0 for s in U[k]) and all(s <= 0 for s in S[k])
        )
    led.record(
        f"{pid}_PROJECTION", ok_kkt,
        f"on all {n_reg} regions (2 interior polygons, {N + 1} edge half-strips, {N} vertex quadrants), v*(y) lies in K "
        "with constant alpha-sign, y - M(v*(y)) equals 0 / b*nu_face / l1*nu_{k-1} + l2*nu_k as an exact affine identity "
        "in the region coordinates, and <y - M(v*), v_j - v*> <= 0 for all j; hence f equals its region polynomial on "
        "every region by (T8)",
    )

    # ---- direct-definition sample cross-check across all region kinds ----------
    step = max(1, m // 6)
    samples: list[tuple[str, int, tuple]] = []
    for k in range(0, m, step):
        beta = div(1, abs(nu[k][0]) + abs(nu[k][1]))
        samples.append(("edge", k, (Fraction(1, 3), beta)))
        km = (k - 1) % N
        samples.append(("vert", k, (div(1, abs(nu[km][0]) + abs(nu[km][1])), F2 * beta)))
    for rk in (("edge", m), ("edge_cpos", 0), ("edge_cneg", 0), ("vert", m), ("vert", m + 1)):
        samples.append((rk[0], rk[1], (Fraction(1, 3), Fraction(1, 5))))
    ok_def = True
    n_s = 0
    for region, k, st in samples:
        px1, px2 = af.param(region, k)
        x = (px1.at(st), px2.at(st))
        ok_def = ok_def and (region, k) in af.locate(af.y_of_x(x)) and af.poly(region, k).at(x) == af.f_direct(x)
        n_s += 1
    # Interior samples in K_- and M(K_+)
    for k in range(1, m, step):
        yc = (div(V[0][0] + V[k][0] + V[k + 1][0], 3), div(V[0][1] + V[k][1] + V[k + 1][1], 3))
        x = af.x_of_y(yc)
        ok_def = ok_def and ("int_neg", 0) in af.locate(yc) and af.poly("int_neg", 0).at(x) == af.f_direct(x)
        n_s += 1
    yc_pos = (
        div(af.V_pos[0][0] + af.V_pos[1][0] + af.V_pos[2][0], 3),
        div(af.V_pos[0][1] + af.V_pos[1][1] + af.V_pos[2][1], 3),
    )
    x_pos = af.x_of_y(yc_pos)
    ok_def = ok_def and ("int_pos", 0) in af.locate(yc_pos) and af.poly("int_pos", 0).at(x_pos) == af.f_direct(x_pos)
    n_s += 1
    led.record(
        f"{pid}_DEFINITION_SAMPLES", ok_def,
        f"at {n_s} rational sample points covering K_-, M(K_+), arc/ray/closing edges and vertices, the region "
        "polynomial equals f_direct(x) computed independently by minimising Phi_y over K_- and K_+",
    )

    # ---- C^1 gluing across all shared boundaries and vertices ------------------
    def c1_line(pa: Quad, pb: Quad, p, r) -> bool:
        if pa.on_line(p, r) != pb.on_line(p, r):
            return False
        ga, gb = pa.grad(), pb.grad()
        return ga[0].on_line(p, r) == gb[0].on_line(p, r) and ga[1].on_line(p, r) == gb[1].on_line(p, r)

    def c1_pt(pa: Quad, pb: Quad, p) -> bool:
        ga, gb = pa.grad(), pb.grad()
        return pa.at(p) == pb.at(p) and ga[0].at(p) == gb[0].at(p) and ga[1].at(p) == gb[1].at(p)

    p_in = af.poly("int_neg", 0)
    p_ip = af.poly("int_pos", 0)
    p_cp = af.poly("edge_cpos", 0)
    p_cn = af.poly("edge_cneg", 0)
    x_vm = af.x_of_y(af.vm)
    x_vm1 = af.x_of_y(af.v_end_M)
    x_vc = af.x_of_y(af.v_cut)
    ok_glue = (
        c1_line(p_in, p_ip, x_vm, sub(af.v_cut, af.vm))
        and c1_line(p_in, p_cn, x_vc, af.r_cneg)
        and c1_line(p_ip, af.poly("edge", m), x_vm, (af.one_p_qt * af.dm[0], af.one_p_qt * af.dm[1]))
        and c1_line(p_ip, p_cp, x_vm1, af.r_cpos)
        and c1_line(p_cp, p_cn, x_vc, nu[m + 1])
        and c1_line(af.poly("edge", m), af.poly("vert", m), x_vm, nu[m])
        and c1_line(af.poly("edge", m), af.poly("vert", m + 1), x_vm1, nu[m])
        and c1_line(p_cp, af.poly("vert", m + 1), x_vm1, nu[m + 1])
        and c1_line(p_cn, af.poly("vert", 0), af.x_of_y(V[0]), nu[m + 1])
    )
    for k in range(m):
        xk, xk1 = af.x_of_y(V[k]), af.x_of_y(V[k + 1])
        ok_glue = ok_glue and c1_line(p_in, af.poly("edge", k), xk, d[k])
        ok_glue = ok_glue and c1_line(af.poly("edge", k), af.poly("vert", k), xk, nu[k])
        ok_glue = ok_glue and c1_line(af.poly("edge", k), af.poly("vert", k + 1), xk1, nu[k])
    for other in (af.poly("vert", 0), af.poly("edge", 0), p_cn):
        ok_glue = ok_glue and c1_pt(p_in, other, af.x_of_y(V[0]))
    for k in range(1, m):
        xk = af.x_of_y(V[k])
        for other in (af.poly("vert", k), af.poly("edge", k), af.poly("edge", k - 1)):
            ok_glue = ok_glue and c1_pt(p_in, other, xk)
    for other in (p_ip, af.poly("vert", m), af.poly("edge", m - 1), af.poly("edge", m)):
        ok_glue = ok_glue and c1_pt(p_in, other, x_vm)
    for other in (af.poly("vert", m + 1), af.poly("edge", m), p_cp):
        ok_glue = ok_glue and c1_pt(p_ip, other, x_vm1)
    for other in (p_ip, p_cp, p_cn):
        ok_glue = ok_glue and c1_pt(p_in, other, x_vc)
    led.record(
        f"{pid}_GLUE_C1", ok_glue,
        f"value and gradient agree identically along all {N + 2} segment interfaces (including the K_- | M(K_+) cut) "
        f"and all {2 * N + 1} boundary rays (including the closing-chord cut ray), and across all regions meeting at "
        "every vertex and at v_cut",
    )

    # ---- Hessian bounds: 0 <= H <= I on all 2N+3 regions -----------------------
    ok_hess = True
    for rk in af.region_keys:
        h11, h12, h22 = af.poly(rk[0], rk[1]).hess()
        ok_hess = ok_hess and psd2(h11, h12, h22) and psd2(F1 - h11, -h12, F1 - h22)
    led.record(
        f"{pid}_HESSIAN", ok_hess,
        f"0 <= Hess f <= I (exact 2x2 tests (T5)) on all {n_reg} region polynomials; with GLUE_C1 and (T3): "
        "f is convex with 1-Lipschitz gradient on R^2",
    )

    # ---- PL inequality across all 2N+3 regions ---------------------------------
    res_pl, unb_pl = minimise_arc_ray(af, lambda p: pl_margin(p, q))
    ok_pl = not unb_pl and len(res_pl) == n_reg and all(r[0] >= 0 for r in res_pl)
    if res_pl:
        mn = min(res_pl, key=lambda r: r[0])
        zero = [r for r in res_pl if r[0] == 0]
        pos = [r for r in res_pl if r[0] > 0]
        tight = f"the region minimum is exactly 0 on {len(zero)} of the {n_reg} regions"
        if pos:
            mp = min(pos, key=lambda r: r[0])
            tight += f"; least non-zero region minimum = {show(mp[0])} ({ar_region_name(mp[2], mp[3])})"
        info["pl_min"] = mn[0]
        info["pl_at"] = mn[1]
        info["pl_zero_regions"] = len(zero)
        stmt = (
            f"(1/2)|grad f|^2 - q f >= 0 on R^2 (q = {q}): exact minimum over all {n_reg} regions; "
            f"global minimum = {show(mn[0])}, attained at x = {show_pt(mn[1])} ({ar_region_name(mn[2], mn[3])}); {tight}"
        )
    else:
        stmt = "(1/2)|grad f|^2 - q f >= 0 on R^2"
    if unb_pl:
        stmt += f" [boundedness below NOT certified on: {', '.join(unb_pl[:4])}]"
    led.record(f"{pid}_PL", ok_pl, stmt)

    # ---- inf f = 0 across all 2N+3 regions -------------------------------------
    res_f, unb_f = minimise_arc_ray(af, lambda p: p)
    ok_inf = not unb_f and len(res_f) == n_reg and all(r[0] >= 0 for r in res_f)
    stmt = "f >= 0 on R^2 with f = 0 attained"
    if res_f:
        mf = min(res_f, key=lambda r: r[0])
        x_min = mf[1]
        regs = af.locate(af.y_of_x(x_min))
        vals = {af.poly(r, k).at(x_min) for r, k in regs}
        ok_inf = ok_inf and mf[0] == 0 and len(regs) > 0 and vals == {F0} and af.f_direct(x_min) == 0
        info["argmin"] = x_min
        stmt = (
            f"exact minimum of f over all {n_reg} regions is >= 0; global minimum is {show(mf[0])}, "
            f"attained at x* = {show_pt(x_min)} ({ar_region_name(mf[2], mf[3])}; f(x*) = 0 also by direct evaluation); "
            "hence inf f = 0"
        )
    if unb_f:
        stmt += f" [boundedness below NOT certified on: {', '.join(unb_f[:4])}]"
    led.record(f"{pid}_INF_ZERO", ok_inf, stmt)

    # ---- start point, step, ratio ----------------------------------------------
    def evaluate(x):
        regs = af.locate(af.y_of_x(x))
        vals = set()
        for r, k in regs:
            p = af.poly(r, k)
            gs, gt = p.grad()
            vals.add((p.at(x), gs.at(x), gt.at(x)))
        return regs, vals

    x0 = E1
    regs0, vals0 = evaluate(x0)
    ok0 = len(regs0) > 0 and len(vals0) == 1
    f0 = g0 = None
    if ok0:
        f0, g01, g02 = next(iter(vals0))
        g0 = (g01, g02)
        ok0 = g0 == E1 and f0 > 0 and f0 == af.c0 + HALF and f0 == af.f_direct(x0)
    led.record(
        f"{pid}_START_POINT", ok0,
        f"x0 = e1 lies in {len(regs0)} regions ({', '.join(ar_region_name(r, k) for r, k in regs0[:4])}), all giving "
        f"f(x0) = {show(f0) if f0 is not None else '?'} (= c0 + 1/2; also by direct evaluation) and grad f(x0) = e1",
    )
    if not ok0:
        return info

    x1 = (x0[0] - gamma * g0[0], x0[1] - gamma * g0[1])
    regs1, vals1 = evaluate(x1)
    ok1 = len(regs1) > 0 and len(vals1) == 1
    if not ok1:
        led.record(f"{pid}_RATIO", False, "x1 lies in a region and all regions containing it agree")
        return info
    f1 = next(iter(vals1))[0]
    ratio = div(f1, f0)
    rate_1d = max(F1 - gamma * q, gamma - F1)
    rate_1d = rate_1d * rate_1d
    info.update({"f0": f0, "f1": f1, "ratio": ratio})
    lo_ref, hi_ref = w.ref_ratio_iv
    in_iv = is_exact(lo_ref) and is_exact(hi_ref) and lo_ref <= ratio <= hi_ref
    ok_ratio = (
        ok1 and x1 == (F1 - gamma, F0) and f1 == af.f_direct(x1) and is_exact(ratio)
        and in_iv and w.ref_ok is True and ratio > rate_1d and ratio > Fraction(2016991, 10000000)
    )
    led.record(
        f"{pid}_RATIO", ok_ratio,
        f"x1 = ({F1 - gamma}, 0) lies in {', '.join(ar_region_name(r, k) for r, k in regs1[:3])}; "
        f"f(x1) = {show(f1)}; f(x1)/f(x0) = {dec(ratio, 14)}.. (floor; exact rational) > 0.2016991 (PureArc) > "
        f"max(1 - gamma*q, gamma - 1)^2 = {rate_1d}; lies inside the 85-digit outward interval returned by {w.ref_fn} "
        f"([{dec(lo_ref, 14)}, {dec(hi_ref, 14)}]): " + ("yes" if in_iv else "NO"),
    )
    return info


# ------------------------------------------------------------------------------
# Witness set: Stack A parameter table + capture of ALL Stack A and Stack B drivers
# ------------------------------------------------------------------------------

def t_grid(t0: Fraction, m: int) -> list[Fraction]:
    return [t0 + (Fraction(99, 100) - t0) * Fraction(k, m - 1) for k in range(m)]


def parameter_table() -> list[Witness]:
    """The polygon witnesses of the Stack A drivers (ids as in their logs)."""
    out: list[Witness] = []

    def cvx(wid, q, gamma, t0, m):
        c0, V = stack_a.build_pythagorean_arc_convex_polygon(q, t_grid(t0, m))
        out.append(Witness(wid, "cvx", q, gamma, V, c0,
                           f"certify_exact.build_pythagorean_arc_convex_polygon(q, t_k = t0 + (99/100 - t0) k/(M-1)), t0 = {t0}, M = {m}"))

    def ncvx(wid, mod, mod_name, q, gamma, L, h, margin):
        V = mod.build_nonconvex_circumscribed_polygon(q=q, L_design=L, step_h=h, angle_margin=margin)
        out.append(Witness(wid, "ncvx", q, gamma, V, None,
                           f"{mod_name}.build_nonconvex_circumscribed_polygon(L_design = {L}, step_h = {h}, angle_margin = {margin})"))

    am = Fraction(4, 100000)
    cvx("L6_WITNESS_2_CVX_CUSP_1_2_4_3", Fraction(1, 2), Fraction(4, 3), Fraction(1, 7), 110)
    cvx("L6_WITNESS_3_CVX_CUSP_1_4_8_5", Fraction(1, 4), Fraction(8, 5), Fraction(1, 5), 110)
    ncvx("L6_WITNESS_4_NCVX_CUSP_1_2_4_3", stack_a, "certify_exact", Fraction(1, 2), Fraction(4, 3), Fraction(97, 100), Fraction(1, 200), am)
    ncvx("L6_WITNESS_5_NCVX_CUSP_1_4_8_5", stack_a, "certify_exact", Fraction(1, 4), Fraction(8, 5), Fraction(14, 5), Fraction(13, 1000), am)
    ncvx("L6_WITNESS_6_NCVX_ABOVE_CUSP_1_2_7_5", stack_a, "certify_exact", Fraction(1, 2), Fraction(7, 5), Fraction(85, 100), Fraction(8, 1000), am)
    ncvx("L6_WITNESS_7_NCVX_VS_CVX_1_2_71_50", stack_a, "certify_exact", Fraction(1, 2), Fraction(71, 50), Fraction(80, 100), Fraction(8, 1000), am)
    ncvx("EXT_A_WITNESS_NCVX_VS_CVX_1_4_167_100", stack_a_ext, "certify_exact_ext", Fraction(1, 4), Fraction(167, 100), Fraction(11, 5), Fraction(15, 1000), am)
    return out


CAPTURE_TARGETS = [
    # (module, module name, certify function, form, stack)
    (stack_a, "certify_exact", "certify_theorem_1_3_convex_witness", "cvx", "A"),
    (stack_a, "certify_exact", "certify_theorem_1_4_nonconvex_witness", "ncvx", "A"),
    (stack_a_ext, "certify_exact_ext", "certify_theorem_7_4_nonconvex_witness", "ncvx", "A"),
    (stack_a_ext, "certify_exact_ext", "certify_convex_moreau_witness_zero_float", "moreau", "A"),
    (stack_b, "verify_cross_check", "certify_convex_polygon_witness", "cvx", "B"),
    (stack_b, "verify_cross_check", "certify_nonconvex_polygon_witness", "ncvx", "B"),
    (stack_b_ext, "verify_cross_check_ext", "certify_convex_polygon_witness", "cvx", "B"),
    (stack_b_ext, "verify_cross_check_ext", "certify_arc_plus_ray_convex_polygon", "arc_ray", "B"),
    (stack_b_ext, "verify_cross_check_ext", "certify_nonconvex_polygon_witness", "ncvx", "B"),
]


def capture_existing() -> tuple[list[dict], str]:
    """Run all Stack A and Stack B witness drivers with recording wrappers around their certify
    functions (the originals are called unchanged and restored afterwards).  Returns the
    recorded calls and the drivers' own log lines."""
    calls: list[dict] = []
    originals = []
    for mod, mod_name, fname, form, stack_tag in CAPTURE_TARGETS:
        orig = getattr(mod, fname)

        def wrapped(*args, _orig=orig, _mn=mod_name, _fn=fname, _form=form, _st=stack_tag, **kwargs):
            res = _orig(*args, **kwargs)
            calls.append({
                "fn": f"{_mn}.{_fn}", "form": _form, "stack": _st,
                "args": args, "kwargs": kwargs, "result": res,
            })
            return res

        originals.append((mod, fname, orig))
        setattr(mod, fname, wrapped)
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            stack_a.run_all_7_rational_witnesses(stack_a.CheckLedger())
            stack_a_ext.run_ncvx_vs_cvx_witness(stack_a_ext.CheckLedger())
            stack_a_ext.run_L7_convex_witnesses(stack_a_ext.CheckLedger())
            stack_b.verify_all_7_rational_witnesses()
            stack_b_ext.run_ext_b_suite_1_l7_witnesses()
    finally:
        for mod, fname, orig in originals:
            setattr(mod, fname, orig)
    return calls, buf.getvalue()


def unpack_call(call: dict) -> dict:
    a = call["args"]
    if call["stack"] == "A":
        if call["form"] == "cvx":          # (q, gamma, c0, V, target_ratio)
            return {"q": a[0], "gamma": a[1], "c0": a[2], "V": a[3]}
        if call["form"] == "ncvx":         # (q, gamma, V, target_ratio)
            return {"q": a[0], "gamma": a[1], "c0": None, "V": a[2]}
        return {"q": a[0], "gamma": a[1], "c0": None, "V": a[2], "P": a[3]}   # moreau: (q, gamma, V, P, targets)
    # Stack B: finite Decimal vertices (and c0 for cvx), converted losslessly to exact Fraction
    V = [(dec_to_frac(vx), dec_to_frac(vy)) for vx, vy in a[0]]
    if call["form"] == "cvx":              # (verts, c0, q_num, q_den, g_num, g_den, target_lo, label)
        return {
            "q": Fraction(a[2], a[3]), "gamma": Fraction(a[4], a[5]),
            "c0": dec_to_frac(a[1]), "V": V, "label": a[7],
        }
    # ncvx or arc_ray: (verts, q_num, q_den, g_num, g_den, target_lo, label)
    return {
        "q": Fraction(a[1], a[2]), "gamma": Fraction(a[3], a[4]),
        "c0": None, "V": V, "label": a[6],
    }


MOREAU_IDS = {
    # (q, gamma) -> id of the existing ledger line
    (Fraction(1, 2), Fraction(2827, 2000)): "EXT_A_L7_WITNESS_DISCREPANCY_1_2_2827_2000",
    (Fraction(1, 2), Fraction(28, 25)): "EXT_A_L7_WITNESS_REGIME2_1_2_28_25",
}

STACK_B_IDS = {
    # (fn, form, q, gamma) -> witness id
    ("verify_cross_check.certify_convex_polygon_witness", "cvx", Fraction(1, 2), Fraction(4, 3)):
        "STACK_B_WITNESS_2_CVX_CUSP_1_2_4_3",
    ("verify_cross_check.certify_convex_polygon_witness", "cvx", Fraction(1, 4), Fraction(8, 5)):
        "STACK_B_WITNESS_3_CVX_CUSP_1_4_8_5",
    ("verify_cross_check.certify_nonconvex_polygon_witness", "ncvx", Fraction(1, 2), Fraction(4, 3)):
        "STACK_B_WITNESS_4_NCVX_CUSP_1_2_4_3",
    ("verify_cross_check.certify_nonconvex_polygon_witness", "ncvx", Fraction(1, 4), Fraction(8, 5)):
        "STACK_B_WITNESS_5_NCVX_CUSP_1_4_8_5",
    ("verify_cross_check.certify_nonconvex_polygon_witness", "ncvx", Fraction(1, 2), Fraction(7, 5)):
        "STACK_B_WITNESS_6_NCVX_ABOVE_CUSP_1_2_7_5",
    ("verify_cross_check.certify_nonconvex_polygon_witness", "ncvx", Fraction(1, 2), Fraction(71, 50)):
        "STACK_B_WITNESS_7_NCVX_VS_CVX_1_2_71_50",
    ("verify_cross_check_ext.certify_convex_polygon_witness", "cvx", Fraction(1, 2), Fraction(2827, 2000)):
        "STACK_B_EXT_CVX_DISCREPANCY_1_2_2827_2000",
    ("verify_cross_check_ext.certify_arc_plus_ray_convex_polygon", "arc_ray", Fraction(1, 2), Fraction(28, 25)):
        "STACK_B_EXT_CVX_ARCPLUSRAY_1_2_28_25",
    ("verify_cross_check_ext.certify_nonconvex_polygon_witness", "ncvx", Fraction(1, 4), Fraction(167, 100)):
        "STACK_B_EXT_NCVX_VS_CVX_1_4_167_100",
}


# ------------------------------------------------------------------------------
# main
# ------------------------------------------------------------------------------

def main() -> int:
    t_start = monotonic_ns()
    if sys.flags.optimize:
        print("refusing to run under python -O / -OO (the imported builders contain assert statements)")
        return 2
    print("=" * 78)
    print("POLYGON FUNCTION — exact piecewise-quadratic verification on R^2 of ALL polygon witnesses")
    print("(Stack A: 7 polygons + 2 Moreau polylines; Stack B: 8 polygons + 1 ArcPlusRay polygon)")
    print("Conditions (2)-(4) of Thms thm:L6-cvx-poly/ncvx-poly and L7(3) 6-stratum bounds are NOT used")
    print("=" * 78)
    print("standard facts used and not machine-checked:")
    for fact in TRUSTED_FACTS:
        print(f"  {fact}")
    print("-" * 78, flush=True)
    led = Ledger()

    ok_audit, detail = self_audit(os.path.abspath(__file__))
    led.record("PF_SELF_AUDIT_ZERO_FLOAT", ok_audit, detail)

    table = parameter_table()
    calls, _existing_log = capture_existing()
    not_covered: list[str] = []
    used = [False] * len(calls)
    ok_set = True
    notes: list[str] = []
    for w in table:
        match = [
            i for i, c in enumerate(calls)
            if c["stack"] == "A" and c["form"] == w.kind
            and unpack_call(c)["q"] == w.q and unpack_call(c)["gamma"] == w.gamma and not used[i]
        ]
        if len(match) != 1:
            ok_set = False
            notes.append(f"{w.wid}: {len(match)} matching calls of the Stack A verifier")
            continue
        c = calls[match[0]]
        u = unpack_call(c)
        used[match[0]] = True
        same_poly = list(u["V"]) == list(w.V) and u["c0"] == w.c0
        if not same_poly:
            ok_set = False
            notes.append(f"{w.wid}: polygon rebuilt from the parameter table differs from the one passed to {c['fn']}")
        res = c["result"]
        w.ref_ok, w.ref_ratio, w.ref_fn = res[0], res[1], c["fn"]
    extra_polygon_calls = 0
    moreau: list[Witness] = []
    stack_b_wits: list[Witness] = []
    for i, c in enumerate(calls):
        if used[i]:
            continue
        u = unpack_call(c)
        label = f"{c['fn']} at (q, gamma) = ({u['q']}, {u['gamma']}), {len(u['V'])} points"
        if c["stack"] == "A":
            wid = MOREAU_IDS.get((u["q"], u["gamma"])) if c["form"] == "moreau" else None
            if wid is not None and all(mw.wid != wid for mw in moreau):
                mw = Witness(wid, "moreau", u["q"], u["gamma"], list(u["V"]), None,
                             "points (V_j, P_j) exactly as passed by certify_exact_ext.run_L7_convex_witnesses to its certify function")
                mw.P = list(u["P"])
                mw.ref_ok, mw.ref_ratio, mw.ref_fn = c["result"][0], c["result"][1], c["fn"]
                moreau.append(mw)
                used[i] = True
            elif c["form"] == "moreau":
                not_covered.append(f"{label}: Stack A Moreau polyline witness missing from MOREAU_IDS")
            else:
                extra_polygon_calls += 1
                not_covered.append(f"{label}: Stack A polygon witness missing from parameter_table")
        else:
            wid = STACK_B_IDS.get((c["fn"], c["form"], u["q"], u["gamma"]))
            if wid is not None and all(bw.wid != wid for bw in stack_b_wits):
                bw = Witness(
                    wid, c["form"], u["q"], u["gamma"], list(u["V"]), u["c0"],
                    f"captured from {c['fn']} (label={u['label']}); finite Decimal data converted losslessly via Fraction(d)",
                )
                res_iv = c["result"]
                bw.ref_ok = True
                bw.ref_ratio_iv = (dec_to_frac(res_iv.lo), dec_to_frac(res_iv.hi))
                bw.ref_fn = c["fn"]
                stack_b_wits.append(bw)
                used[i] = True
            else:
                extra_polygon_calls += 1
                not_covered.append(f"{label}: Stack B polygon witness missing from STACK_B_IDS")
    if len(stack_b_wits) != len(STACK_B_IDS):
        ok_set = False
        notes.append(f"expected {len(STACK_B_IDS)} Stack B witnesses, captured {len(stack_b_wits)}")
    led.record(
        "PF_WITNESS_SET", ok_set and extra_polygon_calls == 0,
        f"Stack A + Stack B drivers made {len(calls)} calls to their witness certify functions: "
        f"{len(table)} Stack A polygons (matched identically to parameter_table), "
        f"{len(moreau)} Stack A convex Moreau-polyline witnesses, and "
        f"{len(stack_b_wits)} Stack B polygons (8 cvx/ncvx + 1 ArcPlusRay; finite Decimals converted losslessly "
        "to exact Fractions)"
        + (f" [{'; '.join(notes)}]" if notes else ""),
    )

    results: list[tuple[Witness, dict]] = []
    for w in table:
        if w.ref_fn is None:
            continue
        results.append((w, verify_polygon_witness(w, led)))
    for mw in moreau:
        results.append((mw, verify_moreau_witness(mw, led)))
    for bw in stack_b_wits:
        if bw.kind == "arc_ray":
            results.append((bw, verify_arc_plus_ray_witness(bw, led)))
        else:
            results.append((bw, verify_polygon_witness(bw, led)))

    print("-" * 78)
    for item in not_covered:
        print(f"[NOT COVERED] {item}", flush=True)
    led.record(
        "PF_COVER_COMPLETE", not not_covered,
        "every witness passed by Stack A and Stack B drivers to a witness certify function is verified here as a function"
        if not not_covered else f"{len(not_covered)} witness(es) of the drivers are not covered (listed above)",
    )

    print("-" * 78)
    print("witness                                     form    N     f(x1)/f(x0) (floor)   min PL margin   regions with min 0")
    for w, info in results:
        if "ratio" in info and "pl_min" in info:
            print(
                f"{w.wid:<43} {w.kind:<7} {info['N']:<5} {dec(info['ratio'], 14):<21} "
                f"{show(info['pl_min']):<15} {info['pl_zero_regions']}"
            )
        else:
            print(f"{w.wid:<43} {w.kind:<7} {info.get('N', '?'):<5} incomplete")
    passed, total = led.summary()
    print("-" * 78)
    print(f"elapsed: {fmt_ms(monotonic_ns() - t_start)}")
    print(f"POLYGON FUNCTION SUMMARY: {passed}/{total} PASSED")
    return 0 if (passed == total and not not_covered) else 1


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
Symbolic DERIVATION of the curve identities (code/derive_identities.py)
=======================================================================

Purpose.  certify_exact.py checks hand-transcribed polynomial identities (both
sides typed in).  This script instead starts from the DEFINITIONS of the objects
in the paper and derives the identities by exact symbolic differentiation and
exact reduction modulo the defining algebraic relations.

What "derived" means here
-------------------------
  * The obstacle curve is entered exactly as defined in Section 3 of the paper:
        Rbar(s)  = sqrt(4 + 2*qt*s*(2L - s)),
        F(tau)   = arcsin(c*tau)/sqrt(alpha_q) - atan2(sqrt(alpha_q)*c*tau, sqrt(1 - c^2 tau^2)),
        abar(s)  = F(L) - F(L - s),
        zbar(s)  = (2 - Rbar*cos(abar), Rbar*sin(abar)),
    and the convex curve exactly as defined in Section 9.
  * Derivatives are computed by the chain rule from those definitions
    (sympy.diff for arcsin / atan2 / arctan / sqrt; implicit differentiation
    g' = (radicand)'/(2g) for every square root g).
  * Equality tests are of two kinds (the summary line counts both):
      (i)  `Checks.zero`: a normal-form computation in the ring
               Q(parameters)[g_1, ..., g_k, C, S] / (g_i^2 - radicand_i,  C^2 + S^2 - 1)
           (each generator reduced to degree <= 1, then the numerator is expanded and
           compared with the zero polynomial), or, when no square root is involved, in the
           plain polynomial ring.  Under the kernel preconditions (P1)-(P4) listed in the
           docstring of class Tower - (P1)-(P3) are enforced by the code, (P4) "the base
           symbols are independent functions and each generator is the positive root" holds
           by construction of each tower and is not machine-checkable - this test can only
           err on the side of REJECTING a true identity; it cannot accept a false one.
      (ii) `Checks.true`: a minority of sub-checks (evaluations at a point, "the substitution
           left no function behind", Sturm root counts, radicand comparisons) are decided by
           sympy's exact structural equality after expand/cancel, or by sympy's automatic
           evaluation of elementary functions at exact arguments (e.g. sin(pi/2 - x) = cos x,
           asin(0) = 0).  These are exact but are NOT ring normal-form computations.
    No floating point, no numeric sampling, no sympy.simplify() is used as evidence.
  * Sign facts (e.g. "both sides are positive, and their squares agree") are
    stated in the item text; they are elementary and are NOT machine-checked
    unless the item says so.

Status labels
-------------
  [PASS]         the left-hand side of every headline identity is COMPUTED by this
                 script from a definition (differentiation, substitution of the
                 defined objects, evaluation at a point, discriminant, Taylor
                 coefficient) and then compared with the closed form claimed in the
                 paper / evaluated by the code.  Some items also contain an exact
                 sign certificate (e.g. 1/4 - t(1-t) = (t-1/2)^2).
  [ALGEBRAIC-IDENTITY]
                 an algebraic identity in free variables (or modulo one stated relation such
                 as cos^2 theta = 1 - t^2 sin^2 u) that the paper quotes as an elementary
                 step (e.g. (1-eta/2)(1+eta) - 1 = eta(1-eta)/2).  Nothing is computed from a
                 definition: it is verified by exact expansion, reported separately and NOT
                 counted as a derivation.  (A false one fails the run.)
  [CONTROL]      negative controls: deliberately false identities that the kernel must reject
                 and unsound constructions that the kernel must refuse.  Counted separately.
  [NOT DERIVED]  statements this script does not address at all (in particular every
                 sign / monotonicity / mean-value step that follows an identity).

Section L8-A (added): the "Step A" upper-bound argument of Theorem L8 at
gamma = gamma_CVX^*, for symbolic t = tan(alpha*) in (0,1), u = arcsin(qt L) in
(0, pi/2] and qt > 0, is derived from the convex curve of Section 9 (items L8A-*).

Scope.  The script proves identities (equalities).  It does not prove the
analytic statements of the paper (existence/uniqueness of roots, orderings,
regularity, containment arguments).

Exit status: 0 iff every item of the fixed list EXPECTED is reported exactly once and
passes (derivations, algebraic identities, negative controls), no unexpected item is
reported and no section aborts; non-zero otherwise.

Requires: Python 3, sympy (exact rational arithmetic only).
"""

from __future__ import annotations

import platform
import sys
import time

import sympy as sp
from sympy import Rational as Q

HALF = Q(1, 2)


# ==============================================================================
# 0. Kernel: differential tower with exact normal-form zero test
# ==============================================================================

class DerivationError(Exception):
    pass


class Tower:
    """
    Ring F[generators] modulo  g^2 = radicand(g)  and  S^2 = 1 - C^2, where the base field is
        F = Q(parameters, primitives, cosines C of the adjoined angles),
    together with the derivations d/dvar obtained from the definitions:
        d g / dvar = d(radicand)/dvar / (2 g)       (implicit differentiation; the radicand is differentiated
                                                      with THIS derivation, so the chain rule runs through
                                                      primitives and angles occurring in the radicand)
        d C / dvar = -S * d(angle)/dvar,  d S / dvar = C * d(angle)/dvar
        d X / dvar = declared closed-form derivative (primitive symbols)

    Preconditions under which `is_zero(expr) is True` proves expr == 0 as an identity of functions:
      (P1) [enforced by sqrt()]  every radicand lies in F: it contains no symbol that carries a relation.
      (P2) [enforced by _check_independent(), exact]  the generators are multiplicatively independent: no
           product of a non-empty subset of the radicands (1 - C^2 for an angle) is a square in F.  Then the
           quotient is a multiquadratic FIELD extension of F of degree 2^k (Kummer theory, characteristic 0),
           so a denominator that does not reduce to 0 is invertible.  Without (P2) the ring has zero divisors,
           and e.g. (g1^2 - g2^2)/(g1 - g2) with g1 = g2 = sqrt(x) would be accepted as 0.
      (P3) [enforced by d()]  every generator that carries a relation has a derivative rule created by a
           constructor (sqrt / angle); a relation appended to `rels` by hand makes d() raise instead of
           silently treating the generator as a constant.
      (P4) [NOT machine-checkable; holds by construction of each tower]  the symbols of F denote functions
           that are algebraically independent on the domain (a non-zero rational function of them is not
           identically zero), each sqrt generator denotes the POSITIVE root, and S is the sine of the angle
           whose cosine is C.
    Under (P1)-(P4) the zero test can only err by REJECTING a true identity.
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self.rels: list[tuple[sp.Symbol, sp.Expr, sp.Expr]] = []   # g**2 == num/den
        self.radicand: dict[sp.Symbol, sp.Expr] = {}
        self.angles: list[tuple[sp.Symbol, sp.Symbol, dict]] = []
        self.prims: dict[sp.Symbol, dict] = {}
        self._dcache: dict = {}
        self._indep_state: tuple = ()

    # --- construction -----------------------------------------------------
    def _rel_gens(self) -> set:
        """Generators that carry a relation (square roots and the sines of the angles)."""
        return {g for g, _, _ in self.rels}

    def _generators(self) -> set:
        gs = self._rel_gens()
        for c_sym, s_sym, _ in self.angles:
            gs.add(c_sym)
            gs.add(s_sym)
        return gs

    def sqrt(self, name: str, radicand: sp.Expr) -> sp.Symbol:
        """
        Adjoin the positive square root of `radicand`.  The radicand is first reduced modulo the existing
        relations and must then lie in the base field F (parameters, primitives, angle cosines): (P1).
        """
        rad = self.normal(radicand)
        g = sp.Symbol(name, positive=True)
        if g in self._generators() or g in self.prims or g in rad.free_symbols:
            raise DerivationError(f"symbol {name} is already in use in tower {self.name}")
        bad = rad.free_symbols & self._rel_gens()
        if bad:
            raise DerivationError(f"radicand of {name} contains generators carrying a relation: "
                                  f"{sorted(str(b) for b in bad)}")
        num, den = sp.fraction(rad)
        self.rels.append((g, sp.expand(num), sp.expand(den)))
        self.radicand[g] = rad
        self._check_independent()
        return g

    def angle(self, cname: str, sname: str) -> tuple[sp.Symbol, sp.Symbol]:
        """Adjoin C = cos(angle), S = sin(angle) with C^2 + S^2 = 1."""
        c_sym = sp.Symbol(cname, real=True)
        s_sym = sp.Symbol(sname, real=True)
        if {c_sym, s_sym} & (self._generators() | set(self.prims)):
            raise DerivationError(f"symbols {cname}, {sname} are already in use in tower {self.name}")
        self.angles.append((c_sym, s_sym, {}))
        self.rels.append((s_sym, 1 - c_sym ** 2, sp.Integer(1)))
        self._check_independent()
        return c_sym, s_sym

    def set_angle_derivative(self, c_sym: sp.Symbol, var: sp.Symbol, expr: sp.Expr) -> None:
        for cs, _, dd in self.angles:
            if cs == c_sym:
                dd[var] = expr
                return
        raise DerivationError("unknown angle")

    def primitive(self, name: str, derivs: dict) -> sp.Symbol:
        """Adjoin a (possibly transcendental) function known only through its derivatives."""
        x = sp.Symbol(name, real=True)
        if x in self._generators() or x in self.prims:
            raise DerivationError(f"symbol {name} is already in use in tower {self.name}")
        self.prims[x] = dict(derivs)
        return x

    # --- (P2): multiplicative independence of the radicands -------------------
    @staticmethod
    def _square_class(expr: sp.Expr) -> frozenset:
        """
        Class of a non-zero polynomial in F^* / (F^*)^2, as the set of its irreducible factors (and of -1 and
        the primes of its rational content) that occur to an odd power.  Exact (factorisation over Q).
        """
        content, factors = sp.factor_list(sp.expand(expr))
        content = sp.sympify(content)
        if not content.is_Rational or content == 0:
            raise DerivationError(f"cannot classify radicand content {content}")
        cls: set = set()

        def toggle(key) -> None:
            if key in cls:
                cls.remove(key)
            else:
                cls.add(key)

        if content < 0:
            toggle(("sign", "-1"))
        for part in (abs(content).p, abs(content).q):
            for prime, mult in sp.factorint(part).items():
                if mult % 2:
                    toggle(("prime", str(prime)))
        for fac, mult in factors:
            if mult % 2 == 0:
                continue
            gens = sorted(fac.free_symbols, key=str)
            if sp.Poly(fac, *gens).LC() < 0:            # canonical sign of the irreducible factor
                fac = -fac
                toggle(("sign", "-1"))
            toggle(("factor", sp.srepr(sp.expand(fac))))
        return frozenset(cls)

    def _check_independent(self) -> None:
        state = tuple((g, num, den) for g, num, den in self.rels)
        if state == self._indep_state:
            return
        seen = set()
        pivots: dict = {}                               # Gaussian elimination over GF(2)
        for g, num, den in self.rels:
            if g in seen:
                raise DerivationError(f"generator {g} carries two relations in tower {self.name}")
            seen.add(g)
            vec = set(self._square_class(num * den))
            while vec:
                piv = min(vec)
                if piv not in pivots:
                    pivots[piv] = frozenset(vec)
                    break
                vec ^= pivots[piv]
            if not vec:
                raise DerivationError(
                    f"tower {self.name}: the radicand of {g} times a product of earlier radicands is a square "
                    "in the base field, so the generators are algebraically dependent (precondition P2)")
        self._indep_state = state

    # --- differentiation --------------------------------------------------
    def d(self, expr: sp.Expr, var: sp.Symbol) -> sp.Expr:
        expr = sp.sympify(expr)
        fs = expr.free_symbols
        sines = {s_sym for _, s_sym, _ in self.angles}
        for g in fs & self._rel_gens():
            if g not in self.radicand and g not in sines:
                raise DerivationError(f"generator {g} carries a relation but has no derivative rule "
                                      "(relation not created by a constructor; precondition P3)")
        res = sp.diff(expr, var)
        for g in self.radicand:
            if g in fs:
                res += sp.diff(expr, g) * self._dgen(g, var)
        for c_sym, s_sym, dd in self.angles:
            if c_sym in fs or s_sym in fs:
                if var not in dd:
                    raise DerivationError(f"derivative of angle w.r.t. {var} not available")
                res += (-s_sym * sp.diff(expr, c_sym) + c_sym * sp.diff(expr, s_sym)) * dd[var]
        for x, dd in self.prims.items():
            if x in fs:
                if var not in dd:
                    raise DerivationError(f"derivative of {x} w.r.t. {var} not available")
                res += sp.diff(expr, x) * dd[var]
        return res

    def _dgen(self, g: sp.Symbol, var: sp.Symbol) -> sp.Expr:
        key = (g, var)
        if key not in self._dcache:
            # the radicand is differentiated with the tower's own derivation (chain rule through
            # primitives and angle cosines that occur in it), not with a bare sp.diff
            self._dcache[key] = sp.cancel(self.d(self.radicand[g], var) / (2 * g))
        return self._dcache[key]

    def dvec(self, vec, var):
        return tuple(self.d(comp, var) for comp in vec)

    # --- normal form ------------------------------------------------------
    def _reduce_poly(self, num: sp.Expr) -> tuple[sp.Expr, sp.Expr]:
        """
        Reduce a polynomial expression modulo the relations.  Returns (red, scale) with
        red == scale * num in the quotient ring, scale a product of radicand denominators
        (non-zero), and every generator with a relation appearing to degree <= 1 in red.
        """
        expr = sp.expand(num)
        scale = sp.Integer(1)
        gens = [g for g, _, _ in self.rels if expr.has(g)]
        if not gens:
            return expr, scale
        rel = {g: (rn, rd) for g, rn, rd in self.rels}
        poly = sp.Poly(expr, *gens)
        kmax = [max(m[i] for m in poly.monoms()) // 2 for i in range(len(gens))]
        new = sp.Integer(0)
        for monom, coeff in poly.terms():
            term = coeff
            for i, g in enumerate(gens):
                rn, rd = rel[g]
                e = monom[i]
                term = term * rn ** (e // 2) * rd ** (kmax[i] - e // 2) * g ** (e % 2)
            new += term
        for i, g in enumerate(gens):
            scale = scale * rel[g][1] ** kmax[i]
        red = sp.expand(new)
        if red != 0:
            for g in gens:
                if sp.degree(red, g) > 1:
                    raise DerivationError(f"internal: generator {g} not reduced")
        return red, scale

    def is_zero(self, expr: sp.Expr) -> bool:
        """True iff expr reduces to the zero polynomial modulo the relations (sound under P1-P4, exact)."""
        self._check_independent()
        num, den = sp.fraction(sp.together(sp.sympify(expr)))
        if not num.is_polynomial(*num.free_symbols) or not den.is_polynomial(*den.free_symbols):
            raise DerivationError("expression is not rational in its symbols")
        if self._reduce_poly(den)[0] == 0:
            raise DerivationError("denominator vanishes identically")
        return self._reduce_poly(num)[0] == 0

    def normal(self, expr: sp.Expr) -> sp.Expr:
        self._check_independent()
        num, den = sp.fraction(sp.together(sp.sympify(expr)))
        rn, sn = self._reduce_poly(num)
        rd, sd = self._reduce_poly(den)
        if rd == 0:
            raise DerivationError("denominator vanishes identically")
        return sp.cancel(rn * sd / (sn * rd))


def algebraize(expr: sp.Expr, radmap: list[tuple[sp.Expr, sp.Expr]]) -> sp.Expr:
    """
    Replace every half-integer power radicand**(k/2) by sym**k, for (radicand, sym) in radmap,
    and insist that the result is a rational expression (no functions, no radicals left).
    """
    def is_rad(e):
        return e.is_Pow and e.exp.is_Rational and e.exp.q != 1

    def repl(e):
        if e.exp.q != 2:
            raise DerivationError(f"unexpected radical {e}")
        for rad, sym in radmap:
            if sp.expand(e.base - rad) == 0:
                return sym ** e.exp.p
        raise DerivationError(f"unrecognised radical {e}")

    out = expr.replace(is_rad, repl)
    if out.atoms(sp.Function) or any(is_rad(e) for e in sp.preorder_traversal(out)):
        raise DerivationError(f"expression not algebraic after substitution: {out}")
    return out


def dot(x, y):
    return x[0] * y[0] + x[1] * y[1]


def vadd(x, y):
    return (x[0] + y[0], x[1] + y[1])


def vsub(x, y):
    return (x[0] - y[0], x[1] - y[1])


def smul(k, x):
    return (k * x[0], k * x[1])


def poly_zero(expr: sp.Expr) -> bool:
    """Exact zero test for a rational expression without square-root generators."""
    num, _ = sp.fraction(sp.together(sp.sympify(expr)))
    if not num.is_polynomial(*num.free_symbols):
        raise DerivationError("expression is not rational")
    return sp.expand(num) == 0


def positive_on_open_unit_interval(expr: sp.Expr, x: sp.Symbol) -> bool:
    """Exact (Sturm) certificate that the polynomial expr(x) is > 0 on the open interval (0, 1)."""
    p = sp.Poly(sp.expand(expr), x, domain="QQ")
    psf = p.sqf_part()
    n_closed = psf.count_roots(0, 1)
    n_end = (1 if psf.eval(0) == 0 else 0) + (1 if psf.eval(1) == 0 else 0)
    return n_closed - n_end == 0 and p.eval(HALF) > 0


def sign_on_open_unit_interval(expr: sp.Expr, x: sp.Symbol) -> int:
    """
    Exact sign (+1 or -1) of a rational function of x on the open interval (0, 1), from Sturm certificates for
    its numerator and denominator; 0 if a constant sign cannot be certified.
    """
    num, den = sp.fraction(sp.cancel(expr))

    def sgn(poly) -> int:
        if positive_on_open_unit_interval(poly, x):
            return 1
        if positive_on_open_unit_interval(-poly, x):
            return -1
        return 0

    return sgn(num) * sgn(den)


# ==============================================================================
# 1. Ledger
# ==============================================================================

class Ledger:
    """
    Records every reported item with its kind.  The run is judged against the fixed list EXPECTED
    (see section 9): every expected id must be reported exactly once, with the expected kind, and pass.
    """

    KINDS = ("derivation", "identity", "negative-control")

    def __init__(self) -> None:
        self.records: list[tuple[str, str, bool]] = []     # (kind, id, passed)
        self.crashes: list[str] = []

    def _report(self, kind: str, ident: str, desc: str, checks: list[tuple[str, bool]], ok_tag: str, tail: str) -> None:
        bad = [label for label, ok in checks if ok is not True]
        if not checks:
            bad = ["<no checks>"]
        self.records.append((kind, ident, not bad))
        if bad:
            print(f"[FAIL] {ident} | {desc} | FAILED sub-checks: {'; '.join(bad)}")
        else:
            print(f"[{ok_tag}] {ident} | {desc}{tail}")
        sys.stdout.flush()

    def item(self, ident: str, desc: str, checks: list[tuple[str, bool]]) -> None:
        """A derivation: the left-hand sides are computed from a definition."""
        self._report("derivation", ident, desc, checks, "PASS", "")

    def identity(self, ident: str, desc: str, checks: list[tuple[str, bool]]) -> None:
        """
        Algebraic identities with nothing computed from a definition: verified by exact expansion, reported
        separately, never counted as derivations (but a false one fails the run).
        """
        self._report("identity", ident, desc, checks, "ALGEBRAIC-IDENTITY",
                     " | algebraic identity verified by exact expansion; nothing is computed from a definition "
                     "(not counted as a derivation)")

    def control(self, ident: str, desc: str, checks: list[tuple[str, bool]]) -> None:
        """Negative controls: false identities must be rejected, unsound constructions refused."""
        self._report("negative-control", ident, desc, checks, "CONTROL", "")

    def crashed(self, section: str, exc: Exception) -> None:
        self.crashes.append(section)
        print(f"[FAIL] {section} | section aborted: {type(exc).__name__}: {exc}")
        sys.stdout.flush()

    def audit(self, expected: dict) -> tuple[dict, list[str]]:
        """Compare the reported items with the fixed expected list.  Returns (counts per kind, problems)."""
        problems: list[str] = []
        seen: dict = {}
        for kind, ident, ok in self.records:
            if ident in seen:
                problems.append(f"item id reported twice: {ident}")
            seen[ident] = (kind, ok)
        counts: dict = {}
        all_expected: set = set()
        for kind in self.KINDS:
            ids = expected[kind]
            if len(set(ids)) != len(ids) or all_expected & set(ids):
                problems.append(f"EXPECTED list has a duplicate id among the {kind} items")
            all_expected |= set(ids)
            n_ok = 0
            for ident in ids:
                if ident not in seen:
                    problems.append(f"expected {kind} item was NOT reported: {ident}")
                elif seen[ident][0] != kind:
                    problems.append(f"item {ident} reported as {seen[ident][0]}, expected {kind}")
                elif seen[ident][1]:
                    n_ok += 1
                else:
                    problems.append(f"{kind} item failed: {ident}")
            counts[kind] = (n_ok, len(ids))
        for ident in seen:
            if ident not in all_expected:
                problems.append(f"item not in the EXPECTED list: {ident}")
        for section in self.crashes:
            problems.append(f"section aborted: {section}")
        return counts, problems


class Checks:
    n_ring = 0          # sub-checks decided by a ring normal-form computation (Checks.zero)
    n_struct = 0        # sub-checks decided by exact sympy structural equality / evaluation (Checks.true)

    def __init__(self, tower: Tower | None = None) -> None:
        self.tower = tower
        self.list: list[tuple[str, bool]] = []

    def zero(self, label: str, expr, tower: Tower | None = None) -> None:
        t = tower if tower is not None else self.tower
        Checks.n_ring += 1
        try:
            ok = t.is_zero(expr) if t is not None else poly_zero(expr)
        except DerivationError as exc:
            ok = False
            label = f"{label} [{exc}]"
        self.list.append((label, ok))

    def vzero(self, label: str, vec, tower: Tower | None = None) -> None:
        for i, comp in enumerate(vec):
            self.zero(f"{label}[{i}]", comp, tower)

    def true(self, label: str, cond) -> None:
        Checks.n_struct += 1
        self.list.append((label, cond is True or cond == True))  # noqa: E712  (sympy booleans)


# ==============================================================================
# 2. Shared symbols
# ==============================================================================

qt, L, s, gam = sp.symbols("qt L s gamma", positive=True)       # qt = q/(1-q); 0 < s < L < 1/qt
q_of_qt = qt / (1 + qt)

LEDGER = Ledger()


# ==============================================================================
# 3. Section A/B/C/D: nonconvex obstacle curve (paper Section 3, Theorem 3.1; Section 8)
# ==============================================================================

def section_nonconvex() -> dict:
    out: dict = {}

    # ---- A1: derivative of the angle primitive G (paper eq. (F-def), with u = c*tau) ----------
    u, a_free = sp.symbols("u a_G", positive=True)         # a_G: free parameter of G (distinct from sqrt(alpha_q))
    TG = Tower("G")
    v = TG.sqrt("v", 1 - u ** 2)                           # v = sqrt(1 - u^2)
    sq = sp.sqrt(1 - u ** 2)
    G_paper = sp.asin(u) / a_free - sp.atan2(a_free * u, sq)
    dG = algebraize(sp.diff(G_paper, u), [(1 - u ** 2, v)])
    dG_closed = (1 - a_free ** 2) * v / (a_free * (1 - (1 - a_free ** 2) * u ** 2))
    ck = Checks(TG)
    ck.zero("G'(u) closed form", dG - dG_closed)
    LEDGER.item(
        "NC-ANGLE-G'",
        "d/du[arcsin(u)/a - atan2(a u, sqrt(1-u^2))] = (1-a^2) sqrt(1-u^2) / (a (1-(1-a^2)u^2)), "
        "by differentiating the definition (F-def) and reducing mod v^2 = 1-u^2 "
        "[= paper's G'(phi) after u = sin(phi)]",
        ck.list,
    )

    # ---- A2: the two branches coded in CurveGeom._G_point are the same function ---------------
    G_code_lo = sp.atan(u / sq) / a_free - sp.atan(a_free * u / sq)
    G_code_hi = (sp.pi / 2) * (1 / a_free - 1) - sp.atan(sq / u) / a_free + sp.atan(sq / (a_free * u))
    ck = Checks(TG)
    ck.zero("d/du branch u<=7/10", algebraize(sp.diff(G_code_lo, u), [(1 - u ** 2, v)]) - dG)
    ck.zero("d/du branch u>7/10", algebraize(sp.diff(G_code_hi, u), [(1 - u ** 2, v)]) - dG)
    ck.true("branch lo at u=0", sp.expand(G_code_lo.subs(u, 0) - G_paper.subs(u, 0)) == 0)
    ck.true("branch hi at u=1", sp.expand(G_code_hi.subs(u, 1) - G_paper.subs(u, 1)) == 0)
    ck.true("tan(arcsin u) = u/sqrt(1-u^2)", sp.expand(sp.tan(sp.asin(u)) - u / sq) == 0)
    LEDGER.item(
        "NC-ANGLE-GCODE",
        "both branches of code _G_point (arctan forms) equal the paper's G on [0,1]: "
        "same derivative on (0,1) (derived) and same value at u=0 resp. u=1 (exact evaluation)",
        ck.list,
    )

    # ---- main tower ---------------------------------------------------------------------------
    M = Tower("nonconvex")
    a = M.sqrt("a", 2 * qt / (2 * qt + 1))                 # a = sqrt(alpha_q)
    sA = M.sqrt("sA", 1 + qt * L ** 2 / 2)                 # sqrt(A)
    sL = M.sqrt("sL", 1 - qt ** 2 * L ** 2)                # W_L = sqrt(1 - (qt L)^2)
    R = M.sqrt("R", 4 + 2 * qt * s * (2 * L - s))          # Rbar(s)
    Rp = sp.cancel(M.d(R, s))                              # Rbar'(s)   (derived)
    w = M.sqrt("w", 1 - Rp ** 2)                           # sqrt(1 - Rbar'^2)
    C, S = M.angle("C", "S")                               # cos(abar), sin(abar)
    A = 1 + qt * L ** 2 / 2
    tau = L - s
    c = qt / (a * sA)                                      # claimed value of c (checked below)
    u1, u2 = c * L, c * tau
    v1, v2 = sL / sA, R * w / (2 * sA)                     # claimed sqrt(1-u1^2), sqrt(1-u2^2)

    ck = Checks(M)
    q = sp.Symbol("q", positive=True)
    ck.true("alpha_q: 2q/(1+q) = 2qt/(2qt+1)", sp.cancel((2 * q / (1 + q)).subs(q, q_of_qt) - 2 * qt / (2 * qt + 1)) == 0)
    ck.zero("c^2 = qt(qt+1/2)/A", c ** 2 - qt * (qt + HALF) / A)
    ck.zero("1 - c^2 L^2 = (W_L/sqrt A)^2", v1 ** 2 - (1 - u1 ** 2))
    ck.zero("1 - c^2 tau^2 = (R w/(2 sqrt A))^2", v2 ** 2 - (1 - u2 ** 2))
    ck.zero("1 - c^2 L^2 = (1 - qt^2 L^2)/A", (1 - u1 ** 2) - (1 - qt ** 2 * L ** 2) / A)
    ck.zero("Rbar^2 two forms", 4 * (A - qt / 2 * tau ** 2) - R ** 2)
    ck.zero("Rbar^2 as in (growing-sphere)", 4 * (1 + qt * L * s - qt / 2 * s ** 2) - R ** 2)
    LEDGER.item(
        "NC-RADICALS",
        "c = qt/(sqrt(alpha_q) sqrt(A)) > 0 has c^2 = qt(qt+1/2)/A; sqrt(1-c^2L^2) = W_L/sqrt(A); "
        "sqrt(1-c^2 tau^2) = Rbar sqrt(1-Rbar'^2)/(2 sqrt A), i.e. sigma_max = Rbar sqrt(1-Rbar'^2) "
        "= 2 sqrt(A) sqrt(1-c^2(L-s)^2) (squares derived equal; all quantities positive)",
        ck.list,
    )

    # ---- A4/A5: derivatives of abar(s; L) = G(c L) - G(c (L - s)) from the closed form ---------
    def dG_at(uu, vv):
        return dG.subs({u: uu, v: vv, a_free: a}, simultaneous=True)

    da_ds_def = -dG_at(u2, v2) * M.d(u2, s)
    da_dL_def = dG_at(u1, v1) * M.d(u1, L) - dG_at(u2, v2) * M.d(u2, L)
    da_ds = w / R
    da_dL = sL / (2 * A) - ((1 + L * s * qt / 2) * w) / (A * R)       # as coded in eval_curve
    ck = Checks(M)
    ck.zero("abar_s = w/R", da_ds_def - da_ds)
    ck.zero("(dF/dtau)^2 = (1-R'^2)/R^2", (c * dG_at(u2, v2)) ** 2 - (1 - Rp ** 2) / R ** 2)
    ck.zero("F'(tau) = 2 sqrt(A) sqrt(1-c^2 tau^2)/R^2", c * dG_at(u2, v2) - 2 * sA * v2 / R ** 2)
    LEDGER.item(
        "NC-ANGLE-ds",
        "abar'(s) = sqrt(1-Rbar'^2)/Rbar and (dF/dtau)^2 = (1-Rbar'^2)/Rbar^2, derived by "
        "differentiating the closed form abar = F(L) - F(L-s) of (F-def)/(zbar-def)",
        ck.list,
    )
    ck = Checks(M)
    ck.zero("c'(L) = -qt L c/(2A)", M.d(c, L) + qt * L * c / (2 * A))
    ck.zero("d(cL)/dL = c/A", M.d(u1, L) - c / A)
    ck.zero("d(c tau)/dL = c(1 + qt L s/2)/A", M.d(u2, L) - c * (1 + qt * L * s / 2) / A)
    ck.zero("G'(c tau) c = W_s/Rbar", dG_at(u2, v2) * c - w / R)
    ck.zero("G'(c L) c = W_L/2", dG_at(u1, v1) * c - sL / 2)
    ck.zero("abar_L = coded expression", da_dL_def - da_dL)
    LEDGER.item(
        "NC-ANGLE-dL",
        "d abar/dL = W_L/(2A) - (1 + qt L s/2) sqrt(1-Rbar'^2)/(A Rbar) [code eval_curve dalpha_dL; "
        "paper (MAIN-sens-Ra)], derived by differentiating abar(s;L) = G(c(L)L) - G(c(L)(L-s)) in L",
        ck.list,
    )
    M.set_angle_derivative(C, s, da_ds)
    M.set_angle_derivative(C, L, da_dL)

    # ---- B: Rbar, w ---------------------------------------------------------------------------
    Rpp = M.d(Rp, s)
    ck = Checks(M)
    ck.zero("Rbar' = 2 qt (L-s)/Rbar", Rp - 2 * qt * tau / R)
    ck.zero("Rbar Rbar'' - (1-Rbar'^2) = -(2qt+1)", R * Rpp - (1 - Rp ** 2) + (2 * qt + 1))
    ck.zero("Rbar'' = -(2qt + Rbar'^2)/Rbar", Rpp + (2 * qt + Rp ** 2) / R)
    ck.zero("Rbar'^2 + Rbar Rbar'' = -2qt", Rp ** 2 + R * Rpp + 2 * qt)
    LEDGER.item(
        "NC-R",
        "Rbar' = 2qt(L-s)/Rbar, Rbar Rbar'' - (1-Rbar'^2) = -(2qt+1), Rbar'' = -(2qt+Rbar'^2)/Rbar, "
        "derived by implicit differentiation of Rbar^2 = 4 + 2qt s(2L-s)",
        ck.list,
    )
    cfac = qt * (qt + HALF)
    w2_code = (1 - qt ** 2 * L ** 2 + cfac * s * (2 * L - s)) / (1 + HALF * qt * s * (2 * L - s))
    ck = Checks(M)
    ck.zero("w^2 = cancellation-free quotient in code", w ** 2 - w2_code)
    ck.zero("1 - Rbar'^2 = 4A(1 - c^2 tau^2)/Rbar^2", (1 - Rp ** 2) - 4 * A * (1 - u2 ** 2) / R ** 2)
    ck.zero("1 - Rbar'^2 = (4A - 4qt(qt+1/2)tau^2)/Rbar^2", (1 - Rp ** 2) - (4 * A - 4 * cfac * tau ** 2) / R ** 2)
    LEDGER.item(
        "NC-W",
        "1 - Rbar'^2 = 4A(1-c^2 tau^2)/Rbar^2 = [1 - qt^2L^2 + qt(qt+1/2)s(2L-s)] / [1 + (qt/2)s(2L-s)] "
        "(the cancellation-free form coded in eval_curve), derived from Rbar' above",
        ck.list,
    )

    # ---- B: tangent, frame, Frenet ------------------------------------------------------------
    z = (2 - R * C, R * S)
    T_def = M.dvec(z, s)
    T = (-Rp * C + w * S, Rp * S + w * C)                  # as coded in eval_curve
    N = (T[1], -T[0])
    kap = (2 * qt + 1) / (R * w)
    ck = Checks(M)
    ck.vzero("dz/ds = coded T", vsub(T_def, T))
    ck.zero("|T|^2 = 1", dot(T, T) - 1)
    ck.zero("|N|^2 = 1", dot(N, N) - 1)
    ck.zero("<T,N> = 0", dot(T, N))
    LEDGER.item(
        "NC-T",
        "T := dzbar/ds = (-Rbar' cos abar + w sin abar, Rbar' sin abar + w cos abar) [= code Tx, Ty] "
        "and |T| = 1 (unit speed), derived by differentiating zbar = (2 - Rbar cos abar, Rbar sin abar) "
        "with abar' from NC-ANGLE-ds",
        ck.list,
    )
    al, be, pp = sp.symbols("alpha beta p_", real=True)
    trig_sub = {sp.sin(al): S, sp.cos(al): C, sp.sin(be): Rp, sp.cos(be): w}
    sinTh = sp.expand_trig(sp.sin(al - be)).subs(trig_sub)
    cosTh = sp.expand_trig(sp.cos(al - be)).subs(trig_sub)
    dasin = algebraize(sp.diff(sp.asin(pp), pp), [(1 - pp ** 2, w)])      # 1/sqrt(1-p^2) at p = Rbar'
    Theta_s = da_ds - dasin * Rpp
    ck = Checks(M)
    ck.true("trig substitution complete", not (sinTh.atoms(sp.Function) or cosTh.atoms(sp.Function)))
    ck.zero("T_1 = sin Theta", T[0] - sinTh)
    ck.zero("T_2 = cos Theta", T[1] - cosTh)
    ck.zero("Theta' = kappa", Theta_s - kap)
    LEDGER.item(
        "NC-FRAME",
        "T = (sin Theta, cos Theta), N = (cos Theta, -sin Theta) for Theta = abar - arcsin(Rbar') "
        "(angle-difference formulas with sin beta = Rbar', cos beta = sqrt(1-Rbar'^2)), and "
        "Theta'(s) = abar' - Rbar''/sqrt(1-Rbar'^2) = (2qt+1)/(Rbar sqrt(1-Rbar'^2)) = kappa",
        ck.list,
    )
    ck = Checks(M)
    ck.vzero("dT/ds - kappa N", vsub(M.dvec(T, s), smul(kap, N)))
    ck.vzero("dN/ds + kappa T", vadd(M.dvec(N, s), smul(kap, T)))
    LEDGER.item(
        "NC-FRENET",
        "dT/ds = kappa N and dN/ds = -kappa T with kappa = (2qt+1)/(Rbar sqrt(1-Rbar'^2)) "
        "(> 0 since Rbar > 0 and sqrt(1-Rbar'^2) > 0 on the open domain), derived by differentiating T",
        ck.list,
    )
    e1x2 = (sp.Integer(2), sp.Integer(0))
    ck = Checks(M)
    ck.zero("<2e1 - z, T> = -Rbar Rbar'", dot(vsub(e1x2, z), T) + R * Rp)
    ck.zero("<2e1 - z, T> = -2qt(L-s)", dot(vsub(e1x2, z), T) + 2 * qt * tau)
    ck.zero("<2e1 - z, N> = Rbar w = sigma_max", dot(vsub(e1x2, z), N) - R * w)
    ck.zero("|z - 2e1|^2 = Rbar^2", dot(vsub(z, e1x2), vsub(z, e1x2)) - R ** 2)
    LEDGER.item(
        "NC-PROJ",
        "projection identities (proj-identities): <2e1 - zbar, T> = -Rbar Rbar' = -2qt(L-s), "
        "<2e1 - zbar, N> = sigma_max, derived from the definitions of zbar, T, N",
        ck.list,
    )

    # ---- B: chi, p (= xi), h (= H) -------------------------------------------------------------
    x1 = (1 - gam, sp.Integer(0))
    dz = vsub(z, x1)
    chi = dot(dz, N)
    p = dot(dz, T)
    h = qt / 2 * tau ** 2 + dot(dz, dz) / 2
    hp = p - qt * tau
    ck = Checks(M)
    # (the coded chi = dx*Ty - zy*Tx is <zbar - x1, N> with N = (T_y, -T_x) by definition: nothing to check)
    ck.zero("chi' = -kappa p", M.d(chi, s) + kap * p)
    ck.zero("p' = 1 + kappa chi", M.d(p, s) - (1 + kap * chi))
    ck.zero("h' = p - qt(L-s)", M.d(h, s) - hp)
    ck.zero("h'' = 1 + qt + kappa chi", M.d(M.d(h, s), s) - (1 + qt + kap * chi))
    ck.zero("|z - x1|^2 = p^2 + chi^2", dot(dz, dz) - p ** 2 - chi ** 2)
    LEDGER.item(
        "NC-ODE",
        "chi' = -kappa xi, xi' = 1 + kappa chi, H' = xi - qt(L-s), H'' = 1 + qt + kappa chi "
        "(xi = code p, H = code h; used by the Newton steps and by Thm 3.1(3)), derived by "
        "differentiating chi = <zbar - x1, N>, xi = <zbar - x1, T>, H = (qt/2)(L-s)^2 + |zbar - x1|^2/2",
        ck.list,
    )

    # ---- B: nu and the g'' remark --------------------------------------------------------------
    nu = Rp / (R * w)
    nu_num = 2 * qt + Rp ** 2 * (2 - Rp ** 2)
    ck = Checks(M)
    ck.zero("nu' = -(2qt + p^2(2-p^2))/(Rbar^2 w^3)", M.d(nu, s) * R ** 2 * w ** 3 + nu_num)
    ck.zero("numerator = 2qt + 1 - w^4", nu_num - (2 * qt + 1 - w ** 4))
    LEDGER.item(
        "NC-NU",
        "nu = Rbar'/sigma_max has nu' = -(2qt + Rbar'^2(2 - Rbar'^2))/(Rbar^2 w^3), and the numerator "
        "equals 2qt + 1 - w^4 with 0 < w <= 1, hence nu' < 0 (sign: 2qt > 0 and w^4 <= 1; stated, "
        "not machine-checked beyond the two identities)",
        ck.list,
    )
    gfun = S - Rp
    g2 = M.d(M.d(gfun, s), s).subs({S: Rp, C: -w}, simultaneous=True)
    ck = Checks(M)
    ck.zero("g'' at a root with cos abar = -w", g2 + 4 * (2 * qt + Rp ** 2) * Rp / R ** 2)
    LEDGER.item(
        "NC-GPP",
        "g(s) = sin abar - Rbar' has g'' = -4(2qt + Rbar'^2)Rbar'/Rbar^2 at any root with abar in "
        "(pi/2, pi) (i.e. sin abar = Rbar', cos abar = -sqrt(1-Rbar'^2)), derived by differentiating g twice",
        ck.list,
    )

    # ---- B: values at s = 0 --------------------------------------------------------------------
    at0 = {s: 0, R: 2, w: sL, C: 1, S: 0}
    ck = Checks(M)
    ck.true("Rbar(0)^2 = 4", sp.expand(M.radicand[R].subs(s, 0) - 4) == 0)
    ck.true("w(0)^2 = 1 - qt^2 L^2", sp.cancel(M.radicand[w].subs(s, 0) - (1 - qt ** 2 * L ** 2)) == 0)
    ck.zero("[definitional] abar(0) = G(cL) - G(c(L-0)) = 0: the two arguments coincide at s = 0", (u2 - u1).subs(s, 0))
    ck.zero("Rbar'(0) = qt L", Rp.subs(at0, simultaneous=True) - qt * L)
    ck.zero("T(0)_1 = -qt L", T[0].subs(at0, simultaneous=True) + qt * L)
    ck.zero("T(0)_2 = W_L", T[1].subs(at0, simultaneous=True) - sL)
    ck.zero("xi(0) = -(gamma-1) qt L", p.subs(at0, simultaneous=True) + (gam - 1) * qt * L)
    ck.zero("chi(0) = (gamma-1) W_L", chi.subs(at0, simultaneous=True) - (gam - 1) * sL)
    ck.zero("H'(0) = -gamma qt L", hp.subs(at0, simultaneous=True) + gam * qt * L)
    ck.zero("H(0) = qt L^2/2 + (gamma-1)^2/2", h.subs(at0, simultaneous=True) - (qt * L ** 2 / 2 + (gam - 1) ** 2 / 2))
    LEDGER.item(
        "NC-INIT",
        "values at s = 0: Rbar = 2, abar = 0, Rbar' = qt L, T(0) = (-qt L, sqrt(1-qt^2L^2)), "
        "xi(0) = -(gamma-1) qt L, chi(0) = (gamma-1) sqrt(1-qt^2L^2), H'(0) = -gamma qt L, "
        "derived by evaluating the definitions",
        ck.list,
    )

    # ---- C: L-derivatives used by the branch-and-bound -----------------------------------------
    RL = M.d(R, L)
    zL = M.dvec(z, L)
    zL_code = (-(2 * qt * s / R) * C + R * S * da_dL, (2 * qt * s / R) * S + R * C * da_dL)
    ck = Checks(M)
    ck.zero("dRbar/dL = 2 qt s/Rbar", RL - 2 * qt * s / R)
    ck.vzero("dz/dL = coded (dzx_dL, dzy_dL)", vsub(zL, zL_code))
    LEDGER.item(
        "NC-dL",
        "dRbar/dL = 2qt s/Rbar and dzbar/dL = (-Rbar_L cos abar + Rbar sin abar * abar_L, "
        "Rbar_L sin abar + Rbar cos abar * abar_L) [code eval_curve(need_dL=True), nonconvex], derived by "
        "differentiating Rbar^2 and zbar in L with abar_L from NC-ANGLE-dL",
        ck.list,
    )
    U1, U2, V1, V2 = sp.symbols("U1 U2 V1 V2", positive=True)
    dphi = sp.asin(U1) - sp.asin(U2)
    radmap12 = [(1 - U1 ** 2, V1), (1 - U2 ** 2, V2)]
    to_curve = {U1: u1, U2: u2, V1: v1, V2: v2}
    cosD = algebraize(sp.expand_trig(sp.cos(dphi)), radmap12).subs(to_curve, simultaneous=True)
    sinD = algebraize(sp.expand_trig(sp.sin(dphi)), radmap12).subs(to_curve, simultaneous=True)
    ck = Checks(M)
    ck.zero("<z_L, T> = cos(dphi) - 1", dot(zL, T) - (cosD - 1))
    ck.zero("<z_L, N> = -sqrt(alpha_q) sin(dphi)", dot(zL, N) + a * sinD)
    LEDGER.item(
        "NC-SENS-TN",
        "<dzbar/dL, T> = cos(Delta phi) - 1 and <dzbar/dL, N> = -sqrt(alpha_q) sin(Delta phi) with "
        "Delta phi = arcsin(cL) - arcsin(c(L-s)) [paper (MAIN-sens-TN)], derived from dzbar/dL above",
        ck.list,
    )
    TL = M.dvec(T, L)
    NL = M.dvec(N, L)
    ThL = sL / (2 * A) - (1 + qt * L * s / 2) * kap / A
    Theta_closed_dL = (
        algebraize(sp.diff(dphi, U1), radmap12).subs(to_curve, simultaneous=True) * M.d(u1, L)
        + algebraize(sp.diff(dphi, U2), radmap12).subs(to_curve, simultaneous=True) * M.d(u2, L)
    ) / a - dasin.subs(w, sL) * qt                         # d/dL[dphi/a - arcsin(qt L)]
    Theta_closed_ds = algebraize(sp.diff(dphi, U2), radmap12).subs(to_curve, simultaneous=True) * M.d(u2, s) / a
    ck = Checks(M)
    ck.vzero("dT/dL = Theta_L N", vsub(TL, smul(ThL, N)))
    ck.vzero("dN/dL = -Theta_L T", vadd(NL, smul(ThL, T)))
    ck.zero("d/dL of closed form Theta", Theta_closed_dL - ThL)
    ck.zero("d/ds of closed form Theta", Theta_closed_ds - kap)
    LEDGER.item(
        "NC-SENS-THETA",
        "dT/dL = Theta_L N, dN/dL = -Theta_L T with Theta_L = W_L/(2A) - (1 + qt L s/2) kappa/A "
        "[paper (MAIN-sens-Theta)], derived by differentiating T in L; the closed form "
        "Theta = Delta phi/sqrt(alpha_q) - arcsin(qt L) has the same s- and L-derivatives",
        ck.list,
    )

    # Intermediate steps quoted in the proof of Prop. 8.1, obtained from the derived objects
    # (they were only re-typed in the first version of this script, as "AUX-SENS").
    polar_T = Rp * RL + w * R * da_dL                      # <z_L, T> in the polar frame (u_r, u_theta)
    polar_N = -w * RL + Rp * R * da_dL                     # <z_L, N> in the polar frame
    coef_w = sp.diff(polar_N, w)                           # coefficient of W_s in <z_L, N>
    lever = -A * R / (2 * qt) * coef_w                     # = A s + (1 + qt L s/2)(L - s), computed
    pole_part = (algebraize(sp.diff(dphi, U1), radmap12).subs(to_curve, simultaneous=True) * M.d(u1, L) / a
                 - dasin.subs(w, sL) * qt)                 # d/dL[arcsin(cL)/sqrt(alpha_q) - arcsin(qt L)]
    ck = Checks(M)
    ck.zero("<z_L,T> = Rbar_s Rbar_L + W_s Rbar abar_L", dot(zL, T) - polar_T)
    ck.zero("<z_L,N> = -W_s Rbar_L + Rbar_s Rbar abar_L", dot(zL, N) - polar_N)
    ck.true("<z_L,N> is affine in W_s", sp.expand(sp.diff(polar_N, w, 2)) == 0 and w not in coef_w.free_symbols)
    ck.zero("W_s-coefficient of <z_L,N>: -(A Rbar/(2qt)) coef = A s + (1 + qt L s/2)(L-s)",
            lever - (A * s + (1 + qt * L * s / 2) * tau))
    ck.zero("A s + (1 + qt L s/2)(L-s) = L + (qt/2) L s (2L-s)", lever - (L + qt / 2 * L * s * (2 * L - s)))
    ck.zero("... = L Rbar^2/4", lever - L * R ** 2 / 4)
    ck.zero("paper's intermediate form of <z_L,T>",
            dot(zL, T) - (R * w * sL / (2 * A)
                          + (4 * qt ** 2 * tau * (L * R ** 2 / 4) - (1 + qt * L * s / 2) * R ** 2) / (A * R ** 2)))
    ck.zero("paper's intermediate form of <z_L,N>",
            dot(zL, N) - (qt * tau * sL / A - 2 * qt * w / (A * R) * (L * R ** 2 / 4)))
    ck.zero("pole part of Theta_L = [(qt+1/2)/A - qt]/W_L", pole_part - ((qt + HALF) / A - qt) / sL)
    ck.zero("pole part of Theta_L = W_L/(2A)  (the 1/W_L pole cancels)", pole_part - sL / (2 * A))
    LEDGER.item(
        "NC-SENS-STEPS",
        "intermediate steps of the proof of Prop. 8.1: the polar-frame expressions "
        "<z_L,T> = Rbar_s Rbar_L + W_s Rbar abar_L and <z_L,N> = -W_s Rbar_L + Rbar_s Rbar abar_L are checked against "
        "<dzbar/dL, T>, <dzbar/dL, N> computed from dzbar/dL, T, N; the W_s-coefficient of the second polar expression "
        "(taken by differentiating it in W_s) is -(2qt/(A Rbar)) [A s + (1 + qt L s/2)(L-s)] with "
        "A s + (1 + qt L s/2)(L-s) = L Rbar^2/4; the paper's two displayed intermediate forms of <z_L,T>, <z_L,N>; "
        "and d/dL[arcsin(cL)/sqrt(alpha_q) - arcsin(qt L)] = [(qt+1/2)/A - qt]/W_L = W_L/(2A), i.e. the 1/W_L pole "
        "of d Theta/dL cancels (derived by differentiating the closed form of Theta)",
        ck.list,
    )

    # ---- C: envelope formulas of eval_arc_ratio_and_deriv / eval_ray_ratio_and_deriv -----------
    f0 = (1 + qt * L ** 2) / 2
    dE_arc_code = tau * qt + dz[0] * zL_code[0] + z[1] * zL_code[1]
    ck = Checks(M)
    ck.zero("dH/dL at fixed s = coded dE_dL", M.d(h, L) - dE_arc_code)
    ck.zero("d(H/f0)/dL = coded dr_dL", M.d(h / f0, L) - (dE_arc_code * f0 - h * (L * qt)) / f0 ** 2)
    ck.zero(
        "dH/dL = qt(L-s)cos(dphi) - a chi sin(dphi) + H_s (cos(dphi) - 1)",
        M.d(h, L) - (qt * tau * cosD - a * chi * sinD + hp * (cosD - 1)),
    )
    LEDGER.item(
        "NC-ENV-ARC",
        "at fixed s0: dH(s0;L)/dL = qt(L-s0) + <zbar - x1, dzbar/dL> and d(H/f0)/dL = (dE f0 - H qt L)/f0^2 "
        "[code eval_arc_ratio_and_deriv]; and dH/dL = qt(L-s)cos(Delta phi) - sqrt(alpha_q) chi sin(Delta phi) "
        "+ H_s (cos(Delta phi) - 1), which is paper (MAIN-dEdL) when H_s = 0; derived by differentiating H in L",
        ck.list,
    )
    up = sp.Symbol("uprime", real=True)                    # u'(L) for an arbitrary C^1 path u(L)
    D = p + L - s
    D_total = M.d(D, s) * up + M.d(D, L)                   # d/dL [ xi(u(L); L) + L - u(L) ]
    dD_code = 1 + T[0] * zL_code[0] + T[1] * zL_code[1]
    ck = Checks(M)
    ck.zero("d/dL D(u(L);L) = coded dD_dL + chi (kappa u' + Theta_L)", D_total - (dD_code + chi * (kap * up + ThL)))
    ck.zero("d xi/dL at fixed s = <T, z_L> + Theta_L chi", M.d(p, L) - (dot(T, zL) + ThL * chi))
    ck.zero("d chi/dL at fixed s = <N, z_L> - Theta_L xi", M.d(chi, L) - (dot(N, zL) - ThL * p))
    ck.zero("coded dD_dL = cos(dphi)", dD_code - cosD)
    ck.zero("d/dL xi(u(L);L) = u' + cos(dphi) - 1 + chi (kappa u' + Theta_L)",
            M.d(p, s) * up + M.d(p, L) - (up + cosD - 1 + chi * (kap * up + ThL)))
    LEDGER.item(
        "NC-ENV-RAY",
        "for any C^1 path u(L): d/dL[xi(u(L);L) + L - u(L)] = 1 + <T, dzbar/dL> + chi (kappa u'(L) + Theta_L); "
        "hence on chi = 0 the u'(L) and dT/dL terms drop out and D'(L) = 1 + <T, dzbar/dL> = cos(Delta phi) "
        "[code eval_ray_ratio_and_deriv dD_dL; paper (MAIN-dRdL-B), R_d' = u_d' + cos(Delta phi) - 1], "
        "derived by differentiating xi in s and L",
        ck.list,
    )
    Dfun, Efun = sp.Function("D")(L), sp.Function("E")(L)
    D0, D1, E0, E1 = sp.symbols("D0 D1 E0 E1", real=True)
    ray_ratio = sp.diff(q_of_qt / 2 * Dfun ** 2 / f0, L).subs(sp.Derivative(Dfun, L), D1).subs(Dfun, D0)
    gen_ratio = sp.diff(Efun / f0, L).subs(sp.Derivative(Efun, L), E1).subs(Efun, E0)
    ck = Checks()
    ck.zero("f0' = qt L", sp.diff(f0, L) - qt * L)
    ck.zero("ray: d/dL[(q/2)D^2/f0] = coded dr_dL",
            ray_ratio - ((D0 * D1 * q_of_qt) * f0 - (q_of_qt / 2 * D0 ** 2) * (L * qt)) / f0 ** 2)
    ck.zero("d/dL[E/f0] = (E' f0 - E qt L)/f0^2", gen_ratio - (E1 * f0 - E0 * (L * qt)) / f0 ** 2)
    ck.zero("= paper (MAIN-dRdL)", gen_ratio - 2 * ((1 + qt * L ** 2) * E1 - 2 * qt * L * E0) / (1 + qt * L ** 2) ** 2)
    LEDGER.item(
        "ENV-RATIO",
        "with f0 = (1 + qt L^2)/2: d/dL[E/f0] = (E' f0 - E qt L)/f0^2 = 2[(1+qt L^2)E' - 2 qt L E]/(1+qt L^2)^2 "
        "[paper (MAIN-dRdL)] and, for E = (q/2)D^2, E' = q D D' [code eval_ray_ratio_and_deriv]; derived by "
        "differentiating the quotient",
        ck.list,
    )

    # ---- values at the right endpoint L = 1/qt (used in Thm 4.1(1) and Thm 8.2 Step 2) ----------
    dlt = sp.Symbol("delta_", positive=True)
    atE = {L: 1 / qt}
    EP = Tower("endpoint")                                 # the curve at L = 1/qt
    aE = EP.sqrt("a", M.radicand[a])                       # sqrt(alpha_q): the same quantity (independent of L)
    RE = EP.sqrt("R_E", M.radicand[R].subs(atE))           # Rbar(s; 1/qt)
    wE = EP.sqrt("w_E", sp.cancel(M.radicand[w].subs(atE)))    # sqrt(1 - Rbar_s^2) at L = 1/qt
    # At L = 1/qt: sqrt(A) = 1/sqrt(alpha_q) (equal squares, both positive: checked below) and W_L = 0.
    gens_E = {sA: 1 / aE, sL: sp.Integer(0), R: RE, w: wE}

    def at_end(expr):
        return sp.sympify(expr).subs(gens_E, simultaneous=True).subs(atE)

    ck = Checks(EP)
    ck.true("A(1/qt) = 1/alpha_q", sp.cancel(M.radicand[sA].subs(atE) - 1 / M.radicand[a]) == 0)
    ck.true("W_L(1/qt)^2 = 0", sp.cancel(M.radicand[sL].subs(atE)) == 0)
    ck.zero("A = (2qt+1)/(2qt)", A.subs(atE) - (2 * qt + 1) / (2 * qt))
    ck.zero("qt A = (2qt+1)/2", (qt * A).subs(atE) - (2 * qt + 1) / 2)
    ck.zero("c = qt (the value, from c = qt/(sqrt(alpha_q) sqrt(A)))", at_end(c) - qt)
    ck.zero("c L = 1", at_end(u1) - 1)
    ck.zero("1 - c^2(L-delta)^2 = qt delta (2 - qt delta)", (1 - at_end(c) ** 2 * (L - dlt) ** 2).subs(atE) - qt * dlt * (2 - qt * dlt))
    ck.zero("cos(dphi) = 1 - qt s  [NC-SENS-TN object evaluated at L = 1/qt]", at_end(cosD) - (1 - qt * s))
    ck.zero("sin(dphi) = sqrt(alpha_q) Rbar W_s/2  [NC-SENS-TN object evaluated at L = 1/qt]", at_end(sinD) - aE * RE * wE / 2)
    ck.zero("sin^2(dphi) = qt s (2 - qt s)", at_end(sinD) ** 2 - qt * s * (2 - qt * s))
    ck.zero("(2qt+1)/2 + Rbar'' = [(2qt+1)(Rbar - 2) + 2(1 - Rbar'^2)]/(2 Rbar)  (every L)",
            (2 * qt + 1) / 2 + Rpp - ((2 * qt + 1) * (R - 2) + 2 * w ** 2) / (2 * R), M)
    ck.zero("Rbar^2 - 4 = 2 qt s (2L - s)  (every L)", R ** 2 - 4 - 2 * qt * s * (2 * L - s), M)
    LEDGER.item(
        "NC-ENDPOINT",
        "at L = 1/qt, by evaluating the definitions in the endpoint tower (sqrt(A) = 1/sqrt(alpha_q), W_L = 0): "
        "A = (2qt+1)/(2qt), qt A = (2qt+1)/2, c = qt (as a value), cL = 1, 1 - c^2(L-delta)^2 = c delta(2 - c delta); "
        "the NC-SENS-TN objects evaluate to cos(Delta phi) = 1 - qt s and sin(Delta phi) = sqrt(alpha_q) Rbar W_s/2 >= 0 "
        "with sin^2(Delta phi) = qt s(2 - qt s). For every L: (2qt+1)/2 - (-Rbar'') = [(2qt+1)(Rbar-2) + 2(1-Rbar'^2)]/(2 Rbar) "
        "and Rbar^2 - 4 = 2qt s(2L-s); hence -Rbar'' <= (2qt+1)/2 = qt A at L = 1/qt (sign reading Rbar >= 2, "
        "Rbar'^2 <= 1: stated, not machine-checked)",
        ck.list,
    )

    # ---- D: closed form of Theta and of s_cut --------------------------------------------------
    ck = Checks(M)
    ck.zero("a c tau / sqrt(1-c^2 tau^2) = Rbar'/w", a * u2 / v2 - Rp / w)
    ck.zero("a c L / sqrt(1-c^2 L^2) = qt L / W_L", a * u1 / v1 - qt * L / sL)
    yy_, xx_, pq_ = sp.symbols("y_t x_t p_t", positive=True)
    ck.true("tan(atan2(y, x)) = y/x  [sympy evaluation]", sp.cancel(sp.tan(sp.atan2(yy_, xx_)) - yy_ / xx_) == 0)
    ck.true("tan(arcsin p) = p/sqrt(1-p^2)  [sympy evaluation]",
            sp.expand(sp.tan(sp.asin(pq_)) - pq_ / sp.sqrt(1 - pq_ ** 2)) == 0)
    LEDGER.item(
        "NC-THETA-CLOSED",
        "two tangent identities for the atan2 term of F: tan(atan2(sqrt(alpha_q) c tau, sqrt(1-c^2 tau^2))) "
        "= Rbar'/sqrt(1-Rbar'^2) = tan(arcsin Rbar'), and at tau = L it is qt L/sqrt(1-qt^2L^2) = tan(arcsin(qt L)). "
        "NOT machine-checked: the range argument (all four angles lie in [0, pi/2), where tan is injective) that turns "
        "these into atan2(...) = arcsin(Rbar') resp. arcsin(qt L) and hence into the closed form Theta = abar - arcsin(Rbar') "
        "= [arcsin(cL) - arcsin(c(L-s))]/sqrt(alpha_q) - arcsin(qt L). Independent support: NC-SENS-THETA checks that "
        "this closed form has the same s- and L-derivatives as Theta",
        ck.list,
    )
    hd = sp.Symbol("hdelta", real=True)                    # delta/2
    Sc = Tower("scut")
    ch, sh = Sc.angle("ch", "sh")                          # cos(delta/2), sin(delta/2)
    Uc, cc, Lc = sp.symbols("Uc cc Lc", positive=True)            # Uc = c L
    Vc = Sc.sqrt("Vc", 1 - (cc * Lc) ** 2)                        # Vc = sqrt(1 - c^2 L^2)
    half_sub = {sp.sin(hd): sh, sp.cos(hd): ch}
    sin_diff = algebraize(sp.expand_trig(sp.sin(sp.asin(Uc) - 2 * hd)).subs(half_sub), [(1 - Uc ** 2, Vc)])
    sin_diff = sin_diff.subs(Uc, cc * Lc)                         # sin(arcsin(cL) - delta), delta = 2*hd
    sin_d = sp.expand_trig(sp.sin(2 * hd)).subs(half_sub)
    scut_paper = 2 * Lc * sh ** 2 + (Vc / cc) * sin_d                       # eq. (scut-formula)
    scut_code = Lc - sin_diff / cc                                          # closed_form_s_cut_cap
    ck = Checks(Sc)
    ck.true("trig substitution complete", not (sin_diff.atoms(sp.Function) or sin_d.atoms(sp.Function)))
    ck.true("no stray symbol", Uc not in (scut_paper - scut_code).free_symbols)
    ck.zero("c(L - s_cut) = sin(arcsin(cL) - delta)", cc * (Lc - scut_paper) - sin_diff)
    ck.zero("paper formula = coded formula", scut_paper - scut_code)
    LEDGER.item(
        "NC-SCUT",
        "Theta(s_cut) = 0 <=> arcsin(c(L - s_cut)) = arcsin(cL) - delta, delta = sqrt(alpha_q) arcsin(qt L) "
        "(by NC-THETA-CLOSED); the unique solution of c(L - s) = sin(arcsin(cL) - delta) is "
        "s_cut = 2L sin^2(delta/2) + sqrt(1-c^2L^2) sin(delta)/c (scut-formula) = L - sin(arcsin(cL) - delta)/c "
        "[code closed_form_s_cut_cap]; derived with exact angle-addition expansion "
        "(requires 0 < delta < arcsin(cL), an analytic fact not checked here)",
        ck.list,
    )
    ck = Checks(M)
    ck.zero("sin abar = w T_1 + Rbar' T_2", S - (w * T[0] + Rp * T[1]))
    ck.zero("cos abar = -Rbar' T_1 + w T_2", C - (-Rp * T[0] + w * T[1]))
    ck.zero("z_2 = Rbar Rbar' when sin abar = Rbar'", z[1].subs(S, Rp) - 2 * qt * tau)
    LEDGER.item(
        "NC-SCUT-Z2",
        "sin abar = w T_1 + Rbar' T_2, so T = (0,1) forces sin abar = Rbar' and "
        "zbar_2(s_cut) = Rbar Rbar' = 2qt(L - s_cut), derived from the definition of T",
        ck.list,
    )

    out.update(
        dict(M=M, a=a, sA=sA, sL=sL, R=R, Rp=Rp, w=w, C=C, S=S, A=A, z=z, T=T, N=N, kap=kap,
             x1=x1, chi=chi, p=p, h=h, hp=hp, nu=nu, da_ds=da_ds, tau=tau)
    )
    return out


# ==============================================================================
# 4. Section E: convex obstacle curve (paper Section 9, Theorem 9.1)
# ==============================================================================

def section_convex() -> dict:
    u = sp.Symbol("u", positive=True)
    TJ = Tower("J")
    v = TJ.sqrt("v", 1 - u ** 2)
    sq = sp.sqrt(1 - u ** 2)
    J_code = (sp.asin(u) + sq * u) / 2
    dJ = algebraize(sp.diff(J_code, u), [(1 - u ** 2, v)])
    aL_, th_ = sp.asin(qt * L), sp.asin(qt * (L - s))
    y_paper = ((aL_ + sp.sin(aL_) * sp.cos(aL_)) - (th_ + sp.sin(th_) * sp.cos(th_))) / (2 * qt)
    y_code = (J_code.subs(u, qt * L) - J_code.subs(u, qt * (L - s))) / qt
    aa = sp.Symbol("aa", real=True)
    ck = Checks(TJ)
    ck.zero("J'(u) = sqrt(1-u^2)", dJ - v)
    ck.true("ybar: paper form = coded form", sp.expand(y_paper - y_code) == 0)
    ck.true("d/da (a + sin a cos a) = 2 cos^2 a",
            sp.expand(sp.expand_trig(sp.diff(aa + sp.sin(aa) * sp.cos(aa), aa)).subs(sp.sin(aa) ** 2, 1 - sp.cos(aa) ** 2)
                      - 2 * sp.cos(aa) ** 2) == 0)
    LEDGER.item(
        "CV-J",
        "J(u) = (arcsin u + u sqrt(1-u^2))/2 [code _J_point] has J'(u) = sqrt(1-u^2), and "
        "ybar_cvx of (L7-ybar) equals [J(qt L) - J(qt(L-s))]/qt [code]; derived by differentiating J",
        ck.list,
    )

    V = Tower("convex")
    sL = V.sqrt("sL", 1 - qt ** 2 * L ** 2)
    Y = V.sqrt("Y", 1 - qt ** 2 * (L - s) ** 2)             # cos(theta_cvx) = code Ty
    tau = L - s
    dzy_ds = -dJ.subs({u: qt * tau, v: Y}, simultaneous=True) * sp.diff(qt * tau, s) / qt
    dzy_dL = (dJ.subs({u: qt * L, v: sL}, simultaneous=True) * qt
              - dJ.subs({u: qt * tau, v: Y}, simultaneous=True) * sp.diff(qt * tau, L)) / qt
    zy = V.primitive("zy", {s: dzy_ds, L: dzy_dL})
    zx = -(qt / 2) * s * (2 * L - s)
    z = (zx, zy)
    T_def = V.dvec(z, s)
    T = (-qt * tau, Y)                                       # as coded
    N = (T[1], -T[0])
    kap = qt / Y
    ck = Checks(V)
    ck.zero("xbar two forms (L7-xbar)", zx - (-qt * L * s + qt / 2 * s ** 2))
    ck.zero("xbar = (sin^2 theta - sin^2 alpha_L)/(2qt)", zx - ((qt * tau) ** 2 - (qt * L) ** 2) / (2 * qt))
    ck.vzero("dz/ds = coded T", vsub(T_def, T))
    ck.zero("|T|^2 = 1", dot(T, T) - 1)
    ck.zero("<T,N> = 0", dot(T, N))
    LEDGER.item(
        "CV-T",
        "T_cvx := dzbar_cvx/ds = (-qt(L-s), sqrt(1-qt^2(L-s)^2)) [= code Tx, Ty; = (-sin theta, cos theta)] "
        "and |T_cvx| = 1, derived by differentiating (L7-xbar), (L7-ybar)",
        ck.list,
    )
    ck = Checks(V)
    ck.vzero("dT/ds - kappa N", vsub(V.dvec(T, s), smul(kap, N)))
    ck.vzero("dN/ds + kappa T", vadd(V.dvec(N, s), smul(kap, T)))
    mu = qt * tau / Y
    ck.zero("theta' = -qt/cos theta", sp.diff(qt * tau, s) / Y + kap)   # d/ds arcsin(qt(L-s)) = (qt tau)'/sqrt(1-(qt tau)^2)
    ck.zero("mu' = -qt/cos^3 theta", V.d(mu, s) + qt / Y ** 3)
    LEDGER.item(
        "CV-FRENET",
        "dT_cvx/ds = kappa_cvx N_cvx, dN_cvx/ds = -kappa_cvx T_cvx with kappa_cvx = qt/cos(theta_cvx) = qt/T_2 > 0, "
        "theta_cvx' = -kappa_cvx, and (tan theta_cvx)' = -qt/cos^3(theta_cvx), derived by differentiating T_cvx",
        ck.list,
    )
    x1 = (1 - gam, sp.Integer(0))
    dz = vsub(z, x1)
    chi = dot(dz, N)
    p = dot(dz, T)
    h = qt / 2 * tau ** 2 + dot(dz, dz) / 2
    hp = p - qt * tau
    ck = Checks(V)
    # (the coded chi = dx*Ty - zy*Tx is <zbar - x1, N> with N = (T_y, -T_x) by definition: nothing to check)
    ck.zero("chi' = -kappa p", V.d(chi, s) + kap * p)
    ck.zero("p' = 1 + kappa chi", V.d(p, s) - (1 + kap * chi))
    ck.zero("h' = p - qt(L-s)", V.d(h, s) - hp)
    ck.zero("h'' = 1 + qt + kappa chi", V.d(V.d(h, s), s) - (1 + qt + kap * chi))
    LEDGER.item(
        "CV-ODE",
        "chi_cvx' = -kappa_cvx xi_cvx, xi_cvx' = 1 + kappa_cvx chi_cvx, H_cvx' = xi_cvx - qt(L-s), "
        "H_cvx'' = 1 + qt + kappa_cvx chi_cvx, derived by differentiating the definitions",
        ck.list,
    )
    zL = V.dvec(z, L)
    zL_code = (-qt * s, sL - Y)
    TL = V.dvec(T, L)
    f0 = (1 + qt * L ** 2) / 2
    dE_arc_code = tau * qt + dz[0] * zL_code[0] + zy * zL_code[1]
    up = sp.Symbol("uprime", real=True)
    D = p + L - s
    D_total = V.d(D, s) * up + V.d(D, L)
    dD_code = 1 + T[0] * zL_code[0] + T[1] * zL_code[1]
    ck = Checks(V)
    ck.vzero("dz/dL = coded (-qt s, W_L - T_2)", vsub(zL, zL_code))
    ck.vzero("dT/dL = -kappa N", vadd(TL, smul(kap, N)))
    ck.zero("dH/dL at fixed s = coded dE_dL", V.d(h, L) - dE_arc_code)
    ck.zero("d(H/f0)/dL = coded dr_dL", V.d(h / f0, L) - (dE_arc_code * f0 - h * (L * qt)) / f0 ** 2)
    ck.zero("d/dL D(u(L);L) = coded dD_dL + chi kappa (u' - 1)", D_total - (dD_code + chi * kap * (up - 1)))
    LEDGER.item(
        "CV-dL-ENV",
        "dzbar_cvx/dL = (-qt s, sqrt(1-qt^2L^2) - T_2) [code eval_curve(need_dL=True), convex]; "
        "dH_cvx(s0;L)/dL and d(H_cvx/f0)/dL as coded in eval_arc_ratio_and_deriv; and for any C^1 path u(L): "
        "d/dL[xi(u(L);L) + L - u(L)] = 1 + <T, dz/dL> + chi kappa (u'(L) - 1), so the extra terms vanish on "
        "chi = 0 [code eval_ray_ratio_and_deriv]; derived by differentiating the definitions in L",
        ck.list,
    )
    at0 = {s: 0, Y: sL, zy: 0}
    atL = {s: L, Y: 1}
    ck = Checks(V)
    ck.true("T_2(0)^2 = 1 - qt^2L^2", sp.expand(V.radicand[Y].subs(s, 0) - (1 - qt ** 2 * L ** 2)) == 0)
    ck.true("T_2(L)^2 = 1", sp.expand(V.radicand[Y].subs(s, L) - 1) == 0)
    ck.true("ybar(0) = 0", sp.expand(y_code.subs(s, 0)) == 0)
    ck.zero("xi(0) = -(gamma-1) qt L", p.subs(at0, simultaneous=True) + (gam - 1) * qt * L)
    ck.zero("chi(0) = (gamma-1) W_L", chi.subs(at0, simultaneous=True) - (gam - 1) * sL)
    ck.zero("H'(0) = -gamma qt L", hp.subs(at0, simultaneous=True) + gam * qt * L)
    ck.zero("chi(L) = gamma - 1 - qt L^2/2", chi.subs(atL, simultaneous=True) - (gam - 1 - qt * L ** 2 / 2))
    ck.zero("H'(L) = ybar(L)", hp.subs(atL, simultaneous=True) - zy)
    LEDGER.item(
        "CV-INIT",
        "xi_cvx(0) = -(gamma-1) qt L, chi_cvx(0) = (gamma-1) sqrt(1-qt^2L^2), H_cvx'(0) = -gamma qt L, "
        "chi_cvx(L) = gamma - 1 - qt L^2/2, H_cvx'(L) = ybar_cvx(L), derived by evaluating the definitions",
        ck.list,
    )

    # ---- L7 items that are identities about the convex curve (best effort) ---------------------
    t, sig, lam, ss, yy = sp.symbols("t sigma lambda sstar y", real=True)
    vv = vadd(z, vadd(smul(t, T), smul(sig, N)))
    psi = qt / 2 * L ** 2 + vv[0] + qt / 2 * t ** 2          # psi_cvx on K for t_+ = t >= 0
    g0 = vadd((sp.Integer(1), sp.Integer(0)), smul(qt * t, T))
    v1s, v2s = sp.symbols("v1 v2", real=True)
    ck = Checks(V)
    ck.zero("t(v) = t", dot(vsub(vv, z), T) - t)
    ck.zero("psi_cvx(z0 + tT0 + sigma N0)", psi - (qt / 2 * (L - s - t) ** 2 + sig * Y))
    ck.zero("psi_cvx for t <= 0", (qt / 2 * L ** 2 + vv[0]) - (qt / 2 * (L - s) ** 2 + qt * (L - s) * (-t) + sig * Y))
    psi_gen = qt / 2 * L ** 2 + v1s + qt / 2 * dot(vsub((v1s, v2s), z), T) ** 2     # (L7-ext) where t(v) = <v - z0, T0> >= 0
    at_v = {v1s: vv[0], v2s: vv[1]}
    grad_psi = tuple(sp.diff(psi_gen, vs).subs(at_v, simultaneous=True) for vs in (v1s, v2s))
    ck.zero("psi_cvx(v) at v = z0 + tT0 + sigma N0", psi_gen.subs(at_v, simultaneous=True) - psi)
    ck.vzero("grad psi_cvx(v) = e1 + qt t T0 =: g0", vsub(grad_psi, g0))
    ck.vzero("g0 = -qt(L-u0-t)T0 + cos(alpha0) N0", vsub(g0, vadd(smul(-qt * (L - s - t), T), smul(Y, N))))
    ck.zero("M_cvx t-cancellation", dot(g0, g0) - 2 * qt * psi - (Y ** 2 - 2 * qt * sig * Y))
    ck.zero("M_cvx for t_+ = 0", 1 - 2 * qt * (qt / 2 * L ** 2 + v1s) - (1 - (qt * L) ** 2 - 2 * qt * v1s))
    LEDGER.item(
        "L7-EXTREMIZER",
        "psi_cvx(z0 + tT0 + sigma N0) = (qt/2)(L-u0-t)^2 + sigma cos(alpha0) (t >= 0), "
        "g0 := grad psi_cvx(v) = e1 + qt t T0 (computed by differentiating (L7-ext) with t(v) = <v - z0, T0>) "
        "= -qt(L-u0-t)T0 + cos(alpha0)N0, |g0|^2 - 2qt psi = cos^2(alpha0) - 2qt sigma cos(alpha0) (t cancels), "
        "and M_cvx = 1 - (qt L)^2 - 2qt v_1 when t_+ = 0; derived from (L7-ext) and the convex curve",
        ck.list,
    )
    Psi = vadd(z, smul(lam, T))
    Psi_u = V.dvec(Psi, s)
    xs = z[0] + (yy - z[1]) * T[0] / T[1]
    P = vadd(z, smul(ss - s, T))
    dP = vsub(P, x1)
    Q0 = qt / 2 * L ** 2 + v1s + qt / 2 * dot(vsub((v1s, v2s), z), T) ** 2 + ((v1s - x1[0]) ** 2 + v2s ** 2) / 2
    gradQ0 = tuple(sp.diff(Q0, vs).subs({v1s: z[0] + lam * T[0], v2s: z[1] + lam * T[1]}, simultaneous=True)
                   for vs in (v1s, v2s))
    ck = Checks(V)
    ck.zero("det DPsi = lambda kappa", Psi_u[0] * T[1] - Psi_u[1] * T[0] - lam * kap)
    ck.zero("d x(u;y)/du", V.d(xs, s) - (yy - z[1]) * kap / T[1] ** 2)
    ck.zero("d/du |p(u) - x1|^2 = 2(s*-u) kappa chi", V.d(dot(dP, dP), s) - 2 * (ss - s) * kap * chi)
    ck.zero("p_1(u) = xbar(s*) - (qt/2)(s*-u)^2", P[0] - (zx.subs(s, ss) - qt / 2 * (ss - s) ** 2))
    ck.zero("<grad Q0(v*), T0>", dot(gradQ0, T) - (hp + (1 + qt) * lam))
    ck.zero("<grad Q0(v*), N0>", dot(gradQ0, N) - (Y + chi))
    LEDGER.item(
        "L7-REACH",
        "convex involute map: det DPsi_cvx = lambda kappa_cvx, dx(u;y)/du = (y - ybar)kappa/cos^2 theta, "
        "d/du|p(u) - x1|^2 = 2(s*-u) kappa chi, p_1(u) = xbar(s*) - (qt/2)(s*-u)^2, and the projections "
        "<grad Q0_cvx(v*), T0> = H_cvx'(u0) + (1+qt)(s*-u0), <grad Q0_cvx(v*), N0> = cos(alpha0) + chi_cvx(u0); "
        "derived from the convex curve and (L7-ext)",
        ck.list,
    )
    return dict(V=V, z=z, T=T, N=N, kap=kap, h=h, zx=zx, zy=zy, sL=sL, Y=Y, x1=x1, chi=chi, p=p, f0=f0,
                y_paper=y_paper, dzy_ds=dzy_ds, dzy_dL=dzy_dL)


# ==============================================================================
# 5. Section F: Lemma L1 (best effort)
# ==============================================================================

class AVec:
    """Formal linear combination of abstract vectors; inner products through a Gram table."""

    def __init__(self, comps: dict) -> None:
        self.c = {k: sp.sympify(val) for k, val in comps.items()}

    def __add__(self, o: "AVec") -> "AVec":
        keys = set(self.c) | set(o.c)
        return AVec({k: self.c.get(k, 0) + o.c.get(k, 0) for k in keys})

    def __sub__(self, o: "AVec") -> "AVec":
        return self + o.scale(-1)

    def scale(self, k) -> "AVec":
        return AVec({n: k * val for n, val in self.c.items()})


def ip(x: AVec, y: AVec, gram: dict) -> sp.Expr:
    tot = sp.Integer(0)
    for i, ci in x.c.items():
        for j, cj in y.c.items():
            tot += ci * cj * gram[tuple(sorted((i, j)))]
    return sp.expand(tot)


def section_L1() -> None:
    eta, qv = sp.symbols("eta q", positive=True)
    ga, gb, gc = sp.symbols("n_uk1 n_uk ip_uk1_uk", real=True)       # |u_{k+1}|^2, |u_k|^2, <u_{k+1}, u_k>
    gram = {("uk", "uk"): gb, ("uk1", "uk1"): ga, ("uk", "uk1"): gc}
    uk, uk1 = AVec({"uk": 1}), AVec({"uk1": 1})
    dvec_ = uk - uk1
    wk1 = dvec_.scale(1 / eta) + uk1.scale(HALF)                      # (prox-subgrad) at tau = eta
    d2 = ip(dvec_, dvec_, gram)
    lower = ip(wk1, dvec_, gram) - gb / 4 + ga / 4                    # psi(u_k) - psi(u_{k+1}) >= lower
    ck = Checks()
    ck.zero("descent: <w_{k+1}, u_k - u_{k+1}> - |u_k|^2/4 + |u_{k+1}|^2/4 = (1 - eta/4)/eta |u_k - u_{k+1}|^2",
            lower - (1 - eta / 4) / eta * d2)
    ck.zero("identity used in Step 2.2", ga / 4 - gb / 4 + ip(uk1, dvec_, gram) / 2 + d2 / 4)
    ck.zero("identity used in Step 2.3", ga / 4 - gb / 4 + ip(uk, dvec_, gram) / 2 - d2 / 4)
    LEDGER.item(
        "L1-DESCENT",
        "descent inequality of Step 2.2: with w_{k+1} = (u_k - u_{k+1})/eta + u_{k+1}/2 in d psi~(u_{k+1}) and "
        "psi = psi~ - |.|^2/4, convexity of psi~ gives psi(u_k) - psi(u_{k+1}) >= (1 - eta/4)/eta |u_k - u_{k+1}|^2; "
        "the right-hand side is derived by bilinear expansion of abstract inner products (any dimension)",
        ck.list,
    )
    Gs, psis = sp.symbols("G psi", real=True)
    ck = Checks()
    ck.zero("G - 2q(psi + G/2) = (1-q)(G - 2 qt psi)", Gs - 2 * qv * (psis + Gs / 2) - (1 - qv) * (Gs - 2 * (qv / (1 - qv)) * psis))
    LEDGER.identity(
        "ALG-L1-PL",
        "G - 2q(psi + G/2) = (1-q)(G - 2 qt psi) in the free variables G, psi, q (qt = q/(1-q)) "
        "[it rewrites q-PL at x = w + u/2 as G >= 2 qt psi(u); the inputs f(x) = psi(u) + G/2 and "
        "|grad f(x)|^2 = G = |w - u/2|^2 (Moreau form of f) are quoted from the paper, not derived here]",
        ck.list,
    )
    nz, z1, psiz = sp.symbols("n_z ip_z_e1 psi_z", real=True)
    gram2 = {("z", "z"): nz, ("e1", "e1"): sp.Integer(1), ("e1", "z"): z1}
    zv, e1 = AVec({"z": 1}), AVec({"e1": 1})
    zm2 = zv - e1.scale(2)
    psi0 = qt / 2 * L ** 2
    slack_cvx = psiz + nz / 4 - psi0 - z1                       # >= 0: convexity of psi~ at 0 with e1 in d psi~(0)
    slack_lsc = qt / 2 * (L - s) ** 2 - psiz                    # >= 0: (lsc-energy)
    Rbar2 = 4 + 2 * qt * s * (2 * L - s)
    ck = Checks()
    ck.zero("|z - 2e1|^2 - Rbar(s)^2 = 4 slack_cvx + 4 slack_lsc", ip(zm2, zm2, gram2) - Rbar2 - 4 * slack_cvx - 4 * slack_lsc)
    ck.zero("4 + 2qt(L^2 - (L-s)^2) = Rbar^2", 4 + 2 * qt * (L ** 2 - (L - s) ** 2) - Rbar2)
    ck.zero("half-space: psi bound - psi0 = -qt L s + qt s^2/2", qt / 2 * (L - s) ** 2 - psi0 - (-qt * L * s + qt / 2 * s ** 2))
    LEDGER.item(
        "L1-OBSTACLE",
        "growing-sphere obstacle (growing-sphere): |z(s) - 2e1|^2 - Rbar(s)^2 = 4[psi(z) + |z|^2/4 - psi_0 - <e1,z>] "
        "+ 4[(qt/2)(L-s)^2 - psi(z)], a non-negative combination of the convexity slack and the energy slack "
        "(lsc-energy); and the half-space bound -qt L s + qt s^2/2; derived by abstract inner-product expansion",
        ck.list,
    )
    # (geom-decay), derived: psi(u_k) - (1 + 2 qt eta (1 - eta/4)) psi(u_{k+1}) is a non-negative combination
    # of the descent slack and the PL slack (prox-pl), the latter evaluated at the proximal subgradient.
    psik, psik1 = sp.symbols("psi_k psi_k1", real=True)
    half_uk1 = uk1.scale(HALF)
    G_prox = ip(wk1 - half_uk1, wk1 - half_uk1, gram)              # |w_{k+1} - u_{k+1}/2|^2, computed
    slack_descent = psik - psik1 - (1 - eta / 4) / eta * d2        # >= 0 by L1-DESCENT
    slack_pl = G_prox - 2 * qt * psik1                             # >= 0 by (prox-pl) [Part (1)(iv) at u_{k+1}]
    ck = Checks()
    ck.zero("|w_{k+1} - u_{k+1}/2|^2 = |u_k - u_{k+1}|^2/eta^2", G_prox - d2 / eta ** 2)
    ck.zero("psi_k - (1 + 2 qt eta(1 - eta/4)) psi_{k+1} = slack_descent + eta(1 - eta/4) slack_pl",
            psik - (1 + 2 * qt * eta * (1 - eta / 4)) * psik1 - slack_descent - eta * (1 - eta / 4) * slack_pl)
    LEDGER.item(
        "L1-GEOM-DECAY",
        "geometric decay (geom-decay): with w_{k+1} = (u_k - u_{k+1})/eta + u_{k+1}/2, the PL quantity is "
        "|w_{k+1} - u_{k+1}/2|^2 = |u_k - u_{k+1}|^2/eta^2 (computed), and psi(u_k) - (1 + 2 qt eta (1 - eta/4)) psi(u_{k+1}) "
        "= [descent slack] + eta (1 - eta/4) [PL slack], a combination with non-negative weights for eta in (0,1); "
        "derived by bilinear expansion from (prox-subgrad) (the two slacks are >= 0 by L1-DESCENT and (prox-pl): "
        "inequalities quoted, not checked)",
        ck.list,
    )
    ck = Checks()
    ck.zero("(1 - eta/2)(1 + eta) - 1 = eta(1 - eta)/2", (1 - eta / 2) * (1 + eta) - 1 - eta * (1 - eta) / 2)
    ck.zero("1 - eta/4 - 3/4 = (1 - eta)/4", 1 - eta / 4 - Q(3, 4) - (1 - eta) / 4)
    LEDGER.identity(
        "ALG-L1-ETA",
        "sign certificates in the free variable eta used in Steps 2.2-2.3: (1 - eta/2)(1 + eta) - 1 = eta(1 - eta)/2 "
        "[gives (1 - eta/2)^(-1) <= 1 + eta] and 1 - eta/4 - 3/4 = (1 - eta)/4 [gives 1 - eta/4 >= 3/4]",
        ck.list,
    )


# ==============================================================================
# 6. Section G: Lemmas L2(3), L3, L4 (best effort; identities about the curve)
# ==============================================================================

def section_L2_L3_L4(nc: dict) -> None:
    M, R, Rp, w, C, S, A = nc["M"], nc["R"], nc["Rp"], nc["w"], nc["C"], nc["S"], nc["A"]
    z, T, N, kap, x1, chi, p, h, hp, nu = (nc[k] for k in ("z", "T", "N", "kap", "x1", "chi", "p", "h", "hp", "nu"))
    da_ds = nc["da_ds"]
    smax = R * w

    # ---- L2(3) Branch B energy -----------------------------------------------------------------
    sv, ud, Rd = sp.symbols("s_ u_d R_d", real=True)
    Eray = qt / 2 * (L - sv) ** 2 + (Rd + sv - ud) ** 2 / 2
    s_star = (qt * L + ud - Rd) / (1 + qt)
    Dd = Rd + L - ud
    ck = Checks()
    ck.zero("stationarity at s*", sp.diff(Eray, sv).subs(sv, s_star))
    ck.zero("second derivative = 1 + qt", sp.diff(Eray, sv, 2) - (1 + qt))
    ck.zero("E(s*) = (q/2)(R_d + L - u_d)^2", Eray.subs(sv, s_star) - q_of_qt / 2 * Dd ** 2)
    ck.zero("L - s* = (1-q) D", (L - s_star) - (1 - q_of_qt) * Dd)
    ck.zero("R_d + s* - u_d = qt(L - s*) = q D", (Rd + s_star - ud) - q_of_qt * Dd)
    ck.zero("s* - u_d = (qt(L-u_d) - R_d)/(1+qt)", (s_star - ud) - (qt * (L - ud) - Rd) / (1 + qt))
    LEDGER.item(
        "L2-BRANCHB",
        "Branch B: s* = (qt L + u_d - R_d)/(1+qt) is the unique minimiser of s -> (qt/2)(L-s)^2 + (R_d + s - u_d)^2/2 "
        "and the minimum is (q/2)(R_d + L - u_d)^2 with q = qt/(1+qt); derived from the stationarity condition",
        ck.list,
    )

    # ---- L3 ------------------------------------------------------------------------------------
    vv, v0 = sp.symbols("v v0", real=True)
    TLn = Tower("lin")
    r0 = TLn.sqrt("r0", 1 - v0 ** 2)
    fdef = sp.sqrt(1 - vv ** 2)
    tangent = algebraize((fdef + sp.diff(fdef, vv) * (sp.Symbol("vx") - vv)).subs(vv, v0), [(1 - v0 ** 2, r0)]).subs(sp.Symbol("vx"), vv)
    ck = Checks(TLn)
    ck.zero("tangent line = (1 - v v0)/sqrt(1-v0^2)", tangent * r0 - (1 - vv * v0))
    ck.zero("tangent^2 - (1 - v^2) = (v - v0)^2/(1 - v0^2)", tangent ** 2 - (1 - vv ** 2) - (vv - v0) ** 2 / (1 - v0 ** 2))
    ck.zero("(1 - v0^2)[tangent^2 - (1 - v^2)] = (1 - v v0)^2 - (1-v^2)(1-v0^2) = (v - v0)^2  [form typed in Thm 4.1(1)]",
            r0 ** 2 * (tangent ** 2 - (1 - vv ** 2)) - ((1 - vv * v0) ** 2 - (1 - vv ** 2) * (1 - v0 ** 2)))
    ck.zero("(1 - v0^2)[tangent^2 - (1 - v^2)] = (v - v0)^2", r0 ** 2 * (tangent ** 2 - (1 - vv ** 2)) - (vv - v0) ** 2)
    ck.zero("at v0 = Rbar': tangent/Rbar = abar' - nu (v - Rbar')",
            tangent.subs({v0: Rp, r0: w}, simultaneous=True) / R - (da_ds - nu * (vv - Rp)), M)
    LEDGER.item(
        "L3-LINEARIZE",
        "concave linearisation: the tangent line of sqrt(1-v^2) at v0 is (1 - v v0)/sqrt(1-v0^2) > 0 and its square "
        "exceeds 1 - v^2 by (v - v0)^2/(1 - v0^2) >= 0, i.e. (1 - v v0)^2 - (1-v^2)(1-v0^2) = (v - v0)^2 as typed in "
        "the proof of Thm 4.1(1); at v0 = Rbar' it reads Rbar (abar' - nu (v - Rbar')) with "
        "nu = Rbar'/sigma_max; derived by differentiating sqrt(1-v^2)",
        ck.list,
    )
    lam, ss, yy = sp.symbols("lambda sstar y", real=True)
    Psi = vadd(z, smul(lam, T))
    Psi_u = M.dvec(Psi, s)
    xs = z[0] + (yy - z[1]) * T[0] / T[1]
    ck = Checks(M)
    ck.vzero("d_u Psi = T + lambda kappa N", vsub(Psi_u, vadd(T, smul(lam * kap, N))))
    ck.zero("det DPsi = lambda kappa", Psi_u[0] * T[1] - Psi_u[1] * T[0] - lam * kap)
    ck.zero("<T, d_u Psi> = 1", dot(T, Psi_u) - 1)
    ck.zero("d x(u;y)/du = (y - z_2) kappa/cos^2 Theta", M.d(xs, s) - (yy - z[1]) * kap / T[1] ** 2)
    ck.zero("cot abar + tan Theta = w/(sin abar cos Theta)", C / S + T[0] / T[1] - w / (S * T[1]))
    LEDGER.item(
        "L3-INVOLUTE-MAP",
        "Psi(u,lambda) = zbar(u) + lambda T(u): d_u Psi = T + lambda kappa N, det DPsi = lambda kappa, grad T_arr = T "
        "solves <g,T> = <g, d_u Psi> = 1, the slice x(u;y) = zbar_1 + (y - zbar_2) tan Theta has "
        "dx/du = (y - zbar_2) kappa/cos^2 Theta, and cot abar + tan Theta = sqrt(1-Rbar'^2)/(sin abar cos Theta); "
        "derived from the curve and the Frenet equations",
        ck.list,
    )
    P = vadd(z, smul(ss - s, T))
    e1x2 = (sp.Integer(2), sp.Integer(0))
    ck = Checks(M)
    ck.vzero("p'(u) = (s*-u) kappa N", vsub(M.dvec(P, s), smul((ss - s) * kap, N)))
    ck.zero("d/du |p(u) - 2e1|^2 = -2(s*-u) kappa sigma_max",
            M.d(dot(vsub(P, e1x2), vsub(P, e1x2)), s) + 2 * (ss - s) * kap * smax)
    ck.zero("d/du |p(u) - x1|^2 = 2(s*-u) kappa chi", M.d(dot(vsub(P, x1), vsub(P, x1)), s) - 2 * (ss - s) * kap * chi)
    ck.zero("|p(u) - x1|^2 = (xi + s* - u)^2 + chi^2", dot(vsub(P, x1), vsub(P, x1)) - ((p + ss - s) ** 2 + chi ** 2))
    LEDGER.item(
        "L3-INVOLUTE-FRONT",
        "involute front p(u) = zbar(u) + (s*-u)T(u): p' = (s*-u) kappa N, d/du|p - 2e1|^2 = -2(s*-u) kappa sigma_max, "
        "d/du|p - x1|^2 = 2(s*-u) kappa chi(u), |p - x1|^2 = (xi + s* - u)^2 + chi^2; derived from the curve",
        ck.list,
    )
    Tc = Tower("arc")
    ca, sa = Tc.angle("ca", "sa")
    rr = sp.Symbol("r", positive=True)
    ck = Checks(Tc)
    ck.zero("arc", (2 - rr * ca - (1 - gam)) ** 2 + (rr * sa) ** 2 - ((gam + 1) ** 2 + rr ** 2 - 2 * (gam + 1) * rr * ca))
    ck.zero("cap", (ss * ca - (1 - gam)) ** 2 + (ss * sa) ** 2 - (ss ** 2 + (gam - 1) ** 2 + 2 * ss * (gam - 1) * ca))
    LEDGER.item(
        "L3-ARC-CAP",
        "on Gamma_arc: |p - x1|^2 = (gamma+1)^2 + Rbar(s*)^2 - 2(gamma+1)Rbar(s*) cos(alpha); on Gamma_cap: "
        "|p - x1|^2 = s*^2 + (gamma-1)^2 + 2 s*(gamma-1) cos(vartheta); derived from the parametrisations",
        ck.list,
    )

    # ---- L4 ------------------------------------------------------------------------------------
    t, sig = sp.symbols("t sigma", real=True)
    v1s, v2s = sp.symbols("v1 v2", real=True)
    vgen = (v1s, v2s)
    c2 = (2 * qt + 1) / 4

    def psi_of(vec, tplus):
        return qt / 2 * L ** 2 + vec[0] + c2 * tplus ** 2 - dot(vec, vec) / 4      # (L4-psitilde), (L4-f)

    vv_ = vadd(z, vadd(smul(t, T), smul(sig, N)))
    psi_plus = psi_of(vv_, t)
    ck = Checks(M)
    ck.zero("t(v) = t", dot(vsub(vv_, z), T) - t)
    ck.zero("sigma(v) = sigma", dot(vsub(vv_, z), N) - sig)
    ck.zero("psi = A - |v - 2e1|^2/4 + (2qt+1)/4 t_+^2",
            psi_of(vgen, t) - (A - dot(vsub(vgen, e1x2), vsub(vgen, e1x2)) / 4 + c2 * t ** 2))
    ck.zero("(L4-psi-plus)", psi_plus - (qt / 2 * (L - s - t) ** 2 + sig * (2 * smax - sig) / 4))
    ck.zero("psi(zbar(u)) = (qt/2)(L-u)^2", psi_of(z, 0) - qt / 2 * (L - s) ** 2)
    ck.zero("sigma_max - sigma(0) = <2e1, N0> = 2 cos Theta", smax - dot(vsub((0, 0), z), N) - 2 * T[1])
    LEDGER.item(
        "L4-PSI",
        "psi_{q,L,u0}(z0 + tT0 + sigma N0) = (qt/2)(L-u0-t)^2 + sigma(2 sigma_max(u0) - sigma)/4 for t >= 0 "
        "(L4-psi-plus), psi(zbar(u)) = (qt/2)(L-u)^2, psi = A - |v-2e1|^2/4 + (2qt+1)/4 t_+^2; derived from "
        "(L4-psitilde), (L4-f) and the curve",
        ck.list,
    )
    w0 = vadd((sp.Integer(1), sp.Integer(0)), smul(2 * c2 * t, T))
    grad_b = vsub(w0, smul(HALF, vv_))
    M_b = dot(grad_b, grad_b) - 2 * qt * psi_plus
    grad_a = vsub((sp.Integer(1), sp.Integer(0)), smul(HALF, vgen))
    M_a = dot(grad_a, grad_a) - 2 * qt * psi_of(vgen, 0)
    n2 = dot(vsub(vgen, e1x2), vsub(vgen, e1x2))
    tv_b = dot(vsub(vgen, z), T)                                                    # t(v) = <v - z0, T0>
    at_vv = {v1s: vv_[0], v2s: vv_[1]}
    grad_psi_b = tuple(sp.diff(psi_of(vgen, tv_b), vs).subs(at_vv, simultaneous=True) for vs in vgen)
    grad_psi_a = tuple(sp.diff(psi_of(vgen, 0), vs) for vs in vgen)
    ck = Checks(M)
    ck.vzero("grad psi(v) = w0 - v/2 with w0 = e1 + (2qt+1)/2 t T0  (t > 0)", vsub(grad_psi_b, grad_b))
    ck.vzero("grad psi(v) = e1 - v/2  (t_+ = 0)", vsub(grad_psi_a, grad_a))
    ck.zero("(L4-margin-zero)", M_a - ((1 + 2 * qt) / 4 * n2 - 2 * qt * A))
    ck.zero("value at |v-2e1|^2 = 4 is 1 - (qt L)^2", (1 + 2 * qt) - 2 * qt * A - (1 - (qt * L) ** 2))
    ck.vzero("w0 - v/2 = -qt(L-u0-t)T0 + (sigma_max - sigma)/2 N0",
             vsub(grad_b, vadd(smul(-qt * (L - s - t), T), smul((smax - sig) / 2, N))))
    ck.zero("(L4-t-cancel)", M_b - ((smax - sig) ** 2 / 4 - qt / 2 * sig * (2 * smax - sig)))
    ck.zero("dM/dt = 0", sp.diff(M_b, t))
    ck.zero("arc stratum: <e1 - zbar/2, -T> = qt(L-u)", dot(vsub((sp.Integer(1), sp.Integer(0)), smul(HALF, z)), smul(-1, T)) - qt * (L - s))
    LEDGER.item(
        "L4-MARGIN",
        "PL margin M(v) = |w0(v) - v/2|^2 - 2qt psi(v), where w0(v) - v/2 = grad psi(v) with w0 = e1 + (2qt+1)/2 t_+ T0 "
        "(computed by differentiating (L4-psitilde)/(L4-f) with t(v) = <v - z0, T0>): "
        "(a) t_+ = 0: M = (1+2qt)/4 |v-2e1|^2 - 2qt A, equal to 1 - (qt L)^2 at |v-2e1|^2 = 4 "
        "(the bound M >= 1 - (qt L)^2 for |v-2e1| >= 2 is a sign reading, not checked); "
        "(b) t > 0: w0 - v/2 = -qt(L-u0-t)T0 + (sigma_max - sigma)/2 N0 and "
        "M = (sigma_max - sigma)^2/4 - (qt/2) sigma(2 sigma_max - sigma), independent of t (L4-t-cancel); "
        "(c) <e1 - zbar/2, -T> = qt(L-u); derived from the definitions and the curve",
        ck.list,
    )
    tv = dot(vsub(vgen, z), T)
    Q0 = psi_of(vgen, tv) + dot(vsub(vgen, x1), vsub(vgen, x1)) / 2
    Q0_paper = qt / 2 * L ** 2 + (gam - 1) ** 2 / 2 + gam * v1s + dot(vgen, vgen) / 4 + c2 * tv ** 2
    at_vstar = {v1s: z[0] + lam * T[0], v2s: z[1] + lam * T[1]}
    gradQ0 = tuple(sp.diff(Q0, vs).subs(at_vstar, simultaneous=True) for vs in vgen)
    grad_paper = vadd(vadd(vsub(z, x1), smul(HALF, vsub(e1x2, z))), smul((qt + 1) * lam, T))
    ck = Checks(M)
    ck.zero("Q0 = psi + |x1 - v|^2/2 as in the paper", Q0 - Q0_paper)
    ck.vzero("grad Q0(v*)", vsub(gradQ0, grad_paper))
    ck.zero("<grad Q0(v*), T0> = H'(u0) + (qt+1)(s*-u0)", dot(gradQ0, T) - (hp + (qt + 1) * lam))
    ck.zero("<grad Q0(v*), N0> = chi(u0) + sigma_max/2", dot(gradQ0, N) - (chi + smax / 2))
    ck.zero("Q0(v*) = (qt/2)(L-u0-lambda)^2 + ((xi+lambda)^2 + chi^2)/2",
            Q0.subs(at_vstar, simultaneous=True) - (qt / 2 * (L - s - lam) ** 2 + ((p + lam) ** 2 + chi ** 2) / 2))
    ck.zero("Q0(z0) = H(u0)", Q0.subs(at_vstar, simultaneous=True).subs(lam, 0) - h)
    LEDGER.item(
        "L4-ATTAIN",
        "at v* = z0 + (s*-u0)T0: grad Q0(v*) = (z0 - x1) + (2e1 - z0)/2 + (qt+1)(s*-u0)T0, "
        "<grad Q0, T0> = H'(u0) + (qt+1)(s*-u0), <grad Q0, N0> = chi(u0) + sigma_max(u0)/2, and "
        "Q0(v*) = (qt/2)(L-s*)^2 + ((xi(u0) + s* - u0)^2 + chi(u0)^2)/2 (= H(u0) in Branch A, "
        "= E_exact with chi = 0 in Branch B); derived by differentiating Q0 = psi + |x1 - .|^2/2",
        ck.list,
    )
    s2 = sp.Symbol("s2", real=True)
    gam_path = vadd(z, smul(s2 - s, T))
    Gmm = qt / 2 * (L - s2) ** 2 + dot(vsub(gam_path, x1), vsub(gam_path, x1)) / 2
    ck = Checks(M)
    ck.zero("d_s G = H'(u) + (qt+1)(s-u)", sp.diff(Gmm, s2) - (hp + (qt + 1) * (s2 - s)))
    ck.zero("d_u G = (s-u) kappa chi", M.d(Gmm, s) - (s2 - s) * kap * chi)
    LEDGER.item(
        "L4-MINIMAX",
        "for G(u,s) = (qt/2)(L-s)^2 + |zbar(u) + (s-u)T(u) - x1|^2/2 (s >= u): d_s G = H'(u) + (qt+1)(s-u) and "
        "d_u G = (s-u) kappa(u) chi(u); derived by differentiating G",
        ck.list,
    )


# ==============================================================================
# 7. Section H: Lemma L5 (best effort)
# ==============================================================================

def section_L5(nc: dict) -> None:
    # g, Lq, sq_ are the gamma, L, s of the five-line argument; they are deliberately symbols distinct from
    # the curve parameters gam, L, s used elsewhere in this script.
    q, g, Lq, sq_, W, w1 = sp.symbols("q gamma5 L5 s5 W w1", positive=True)
    qtq = q / (1 - q)
    P_ncvx = (1 + q) * g ** 2 - (1 + q) * g - 2 * (1 - q)          # eq. (P-polys), as defined in the paper
    P_cvx = q * g ** 2 + (1 - 2 * q) * g - 2 * (1 - q)

    # ---- five-line bounds: P_ncvx and P_cvx are DERIVED as the minimum of the bound -------------
    nw, w1i = sp.symbols("n_w ip_w_e1", real=True)
    gram = {("w", "w"): nw, ("e1", "e1"): sp.Integer(1), ("e1", "w"): w1i}
    wv, e1 = AVec({"w": 1}), AVec({"e1": 1})
    wm = wv - e1.scale(1 - g)
    wm2 = wv - e1.scale(2)
    upper = qtq / 2 * (Lq - sq_) ** 2 + (W + 2 * (g - 1) * w1 + (g - 1) ** 2) / 2      # (L5-moreau)
    f0 = HALF + qtq / 2 * Lq ** 2
    Rbar2 = 4 + 2 * qtq * sq_ * (2 * Lq - sq_)

    def five_line(w1max, s_claim, D, P_paper, coeffs, d2_claim):
        ck = Checks()
        bound_w1 = upper.subs(w1, w1max)
        bound = bound_w1.subs(W, sq_ ** 2)
        Qm = bound - (g - 1) ** 2 * f0
        ck.zero("d(upper)/d(w1) = gamma - 1 > 0", sp.diff(upper, w1) - (g - 1))
        ck.zero("Q(s) - (gamma-1)^2 f0 coefficients", Qm - (coeffs[0] * sq_ ** 2 - coeffs[1] * Lq * sq_ + coeffs[2] * Lq ** 2))
        ck.zero("stationarity at the evaluation point", sp.diff(Qm, sq_).subs(sq_, s_claim))
        ck.zero("second derivative > 0", sp.diff(Qm, sq_, 2) - d2_claim)
        P_derived = sp.cancel(-Qm.subs(sq_, s_claim) * 2 * (1 - q) * D / (g * q * Lq ** 2))
        ck.true("derived polynomial equals the paper's P", sp.expand(P_derived - P_paper) == 0)
        return ck, bound_w1

    ck0 = Checks()
    ck0.zero("(L5-moreau) from (L1-upper)", ip(wm, wm, gram) - (nw + 2 * (g - 1) * w1i + (g - 1) ** 2))
    ck0.zero("squaring (growing-sphere)", (ip(wm2, wm2, gram) - Rbar2).subs(w1i, nw / 4 - qtq * Lq * sq_ + qtq / 2 * sq_ ** 2))
    D_n = (1 + q) * g + 1 - q
    ck, bw = five_line(
        W / 4 - qtq * Lq * sq_ + qtq / 2 * sq_ ** 2, 2 * g * q * Lq / D_n, D_n, P_ncvx,
        (D_n / (4 * (1 - q)), g * q / (1 - q), g * q * (2 - g) / (2 * (1 - q))),
        D_n / (2 * (1 - q)),
    )
    ck.zero("coefficient of |w|^2 = (gamma+1)/4 > 0", sp.diff(bw, W) - (g + 1) / 4)
    ck.zero("L - s_ncvx = (1-q)(gamma+1)L/D_ncvx > 0", (Lq - 2 * g * q * Lq / D_n) - (1 - q) * (g + 1) * Lq / D_n)
    LEDGER.item(
        "L5-FIVELINE-NCVX",
        "P_ncvx is derived: inserting the squared growing-sphere obstacle w_1 <= |w|^2/4 - qt L s + qt s^2/2 and "
        "|w|^2 <= s^2 into the Moreau bound (L5-moreau) gives the quadratic (L5-Qs), whose minimiser is "
        "s_ncvx = 2 gamma q L/D_ncvx and whose minimum is -gamma q L^2 P/(2(1-q)D_ncvx) with "
        "P = (1+q)gamma^2 - (1+q)gamma - 2(1-q) = P_ncvx of (P-polys)  [eq. (5line-ncvx)]",
        ck0.list + ck.list,
    )
    D_c = 1 - q + g * q
    ck, bw = five_line(
        -qtq * Lq * sq_ + qtq / 2 * sq_ ** 2, g * q * Lq / D_c, D_c, P_cvx,
        (D_c / (2 * (1 - q)), g * q / (1 - q), g * q * (2 - g) / (2 * (1 - q))),
        D_c / (1 - q),
    )
    ck.zero("coefficient of |w|^2 = 1/2 > 0", sp.diff(bw, W) - HALF)
    ck.zero("L - s_cvx = (1-q)L/D_cvx > 0", (Lq - g * q * Lq / D_c) - (1 - q) * Lq / D_c)
    LEDGER.item(
        "L5-FIVELINE-CVX",
        "P_cvx is derived: inserting the half-space obstacle w_1 <= -qt L s + qt s^2/2 and |w|^2 <= s^2 into "
        "(L5-moreau) gives a quadratic in s with minimiser s_cvx = gamma q L/(1-q+gamma q) and minimum "
        "-gamma q L^2 P/(2(1-q)(1-q+gamma q)) with P = q gamma^2 + (1-2q)gamma - 2(1-q) = P_cvx  [eq. (5line-cvx)]",
        ck.list,
    )

    # ---- phase ordering, derived from the two polynomials --------------------------------------
    ck = Checks()
    disc_n = sp.discriminant(P_ncvx, g)
    disc_c = sp.discriminant(P_cvx, g)
    ck.zero("disc P_ncvx = (1+q)(9-7q)", disc_n - (1 + q) * (9 - 7 * q))
    ck.zero("disc P_cvx = 1 + 4q(1-q)", disc_c - (1 + 4 * q * (1 - q)))
    ck.true("disc P_ncvx > 0 on (0,1) [Sturm]", positive_on_open_unit_interval(disc_n, q))
    ck.true("disc P_cvx > 0 on (0,1) [Sturm]", positive_on_open_unit_interval(disc_c, q))
    ck.zero("P_ncvx(1) = -2(1-q)", P_ncvx.subs(g, 1) + 2 * (1 - q))
    ck.zero("P_cvx(1) = -(1-q)", P_cvx.subs(g, 1) + (1 - q))
    ck.zero("d_gamma P_ncvx = (1+q)(2 gamma - 1)", sp.diff(P_ncvx, g) - (1 + q) * (2 * g - 1))
    ck.zero("d_gamma P_cvx = 1 + 2q(gamma - 1)", sp.diff(P_cvx, g) - (1 + 2 * q * (g - 1)))
    ck.zero("P_cvx(2/(1+q)) = -2q^2(1-q)/(1+q)^2", P_cvx.subs(g, 2 / (1 + q)) + 2 * q ** 2 * (1 - q) / (1 + q) ** 2)
    ck.zero("q P_ncvx - (1+q) P_cvx = (q-1)((1+q)gamma - 2)", q * P_ncvx - (1 + q) * P_cvx - (q - 1) * ((1 + q) * g - 2))
    ck.zero("P_ncvx(2-q) = q(1-q)^2", P_ncvx.subs(g, 2 - q) - q * (1 - q) ** 2)
    ck.zero("P_ncvx(2/(1+q)) = -2q(1-q)/(1+q)", P_ncvx.subs(g, 2 / (1 + q)) + 2 * q * (1 - q) / (1 + q))
    ck.zero("-4(1+q) P_ncvx(2/(1+q)) = (9-7q)(1+q) - (3-q)^2  [the 'direct' identity of Part (1)]",
            -4 * (1 + q) * P_ncvx.subs(g, 2 / (1 + q)) - ((9 - 7 * q) * (1 + q) - (3 - q) ** 2))
    ck.zero("... = 8q(1-q)", -4 * (1 + q) * P_ncvx.subs(g, 2 / (1 + q)) - 8 * q * (1 - q))
    ck.zero("P_cvx(2-q) = q(1-q)^2", P_cvx.subs(g, 2 - q) - q * (1 - q) ** 2)
    xg = sp.Symbol("x_gamma", positive=True)                                    # gamma = 1 + x_gamma, x_gamma >= 0
    for name, P in (("P_ncvx", P_ncvx), ("P_cvx", P_cvx)):
        ck.true(f"{name}(1) < 0 on (0,1) [Sturm]", sign_on_open_unit_interval(P.subs(g, 1), q) == -1)
        ck.true(f"{name}(2-q) > 0 on (0,1) [Sturm]", sign_on_open_unit_interval(P.subs(g, 2 - q), q) == 1)
        ck.true(f"{name}(2/(1+q)) < 0 on (0,1) [Sturm]", sign_on_open_unit_interval(P.subs(g, 2 / (1 + q)), q) == -1)
        coeffs = sp.Poly(sp.expand(sp.diff(P, g).subs(g, 1 + xg)), xg).all_coeffs()
        ck.true(f"d_gamma {name} at gamma = 1 + x: every coefficient in x is > 0 on (0,1) [Sturm]",
                len(coeffs) == 2 and all(sign_on_open_unit_interval(cf, q) == 1 for cf in coeffs))
    ck.true("2/(1+q) - 1 > 0 on (0,1) [Sturm]", sign_on_open_unit_interval(2 / (1 + q) - 1, q) == 1)
    ck.true("(2-q) - 2/(1+q) > 0 on (0,1) [Sturm]", sign_on_open_unit_interval((2 - q) - 2 / (1 + q), q) == 1)
    ck.true("q - 1 < 0 on (0,1) [Sturm]", sign_on_open_unit_interval(q - 1, q) == -1)
    LEDGER.item(
        "L5-ORDER",
        "ingredients of the ordering 1 < 2/(1+q) < gamma_cvx < gamma_ncvx < 2-q, each computed from the definitions "
        "(P-polys) and sign-certified on q in (0,1) by Sturm sequences: P(1) < 0 [-2(1-q), -(1-q)]; d_gamma P > 0 on "
        "[1,inf) [(1+q)(2gamma-1), 1+2q(gamma-1): all coefficients in gamma-1 positive]; P(2-q) = q(1-q)^2 > 0 (both); "
        "P_cvx(2/(1+q)) = -2q^2(1-q)/(1+q)^2 < 0; P_ncvx(2/(1+q)) = -2q(1-q)/(1+q) < 0 [equivalently "
        "(9-7q)(1+q) - (3-q)^2 = 8q(1-q) > 0]; 1 < 2/(1+q) < 2-q; q P_ncvx - (1+q) P_cvx = (q-1)((1+q)gamma - 2) with "
        "q - 1 < 0. NOT machine-checked: the concluding elementary steps (a continuous strictly increasing function "
        "with P(a) < 0 < P(b) has exactly one root on [1,inf), and it lies in (a,b); the last identity is negative at "
        "gamma_cvx > 2/(1+q), so P_ncvx(gamma_cvx) < 0 and gamma_cvx < gamma_ncvx)",
        ck.list,
    )
    Tr = Tower("crit")
    qq = sp.Symbol("q", positive=True)
    rc = Tr.sqrt("rc", 1 + 4 * qq - 4 * qq ** 2)
    rn = Tr.sqrt("rn", (9 - 7 * qq) / (1 + qq))
    ck = Checks(Tr)
    ck.zero("P_cvx(gamma_cvx) = 0", P_cvx.subs(g, (2 * q - 1 + rc) / (2 * q)))
    ck.zero("P_ncvx(gamma_ncvx) = 0", P_ncvx.subs(g, (1 + rn) / 2))
    ck.zero("(2(2-q)-1)^2 - rn^2 = 4q(1-q)^2/(1+q)", (2 * (2 - q) - 1) ** 2 - rn ** 2 - 4 * q * (1 - q) ** 2 / (1 + q))
    ck.zero("rn^2 - (2*2/(1+q) - 1)^2 = 8q(1-q)/(1+q)^2",
            rn ** 2 - (2 * (2 / (1 + q)) - 1) ** 2 - 8 * q * (1 - q) / (1 + q) ** 2)
    ck.zero("rn^2 - 1 = 8(1-q)/(1+q)", rn ** 2 - 1 - 8 * (1 - q) / (1 + q))
    ck.zero("rc^2 - 1 = 4q(1-q)", rc ** 2 - 1 - 4 * q * (1 - q))
    for label, val in (("4q(1-q)^2/(1+q)", 4 * q * (1 - q) ** 2 / (1 + q)), ("8q(1-q)/(1+q)^2", 8 * q * (1 - q) / (1 + q) ** 2),
                       ("8(1-q)/(1+q)", 8 * (1 - q) / (1 + q)), ("4q(1-q)", 4 * q * (1 - q))):
        ck.true(f"{label} > 0 on (0,1) [Sturm]", sign_on_open_unit_interval(val, q) == 1)
    LEDGER.item(
        "L5-CRIT",
        "the closed forms (crit-def) gamma_cvx = (2q-1+sqrt(1+4q-4q^2))/(2q) and gamma_ncvx = (1+sqrt((9-7q)/(1+q)))/2 "
        "are roots of P_cvx resp. P_ncvx (substitution, reduced mod the radicals), and "
        "(3-2q)^2 - (9-7q)/(1+q) = 4q(1-q)^2/(1+q) > 0, (2 gamma_ncvx - 1)^2 - (2*2/(1+q) - 1)^2 = 8q(1-q)/(1+q)^2 > 0, "
        "(2 gamma_ncvx - 1)^2 - 1 = 8(1-q)/(1+q) > 0, (2q gamma_cvx - 2q + 1)^2 - 1 = 4q(1-q) > 0 (right-hand sides "
        "sign-certified on (0,1) by Sturm). Reading these as gamma_ncvx < 2-q, 2/(1+q) < gamma_ncvx and "
        "gamma_cvx, gamma_ncvx > 1 (comparison of positive numbers through their squares) is stated, not machine-checked",
        ck.list,
    )

    # ---- small-L sandwich identities about the curve -------------------------------------------
    M, z, h = nc["M"], nc["z"], nc["h"]
    Bn = qt / 2 * (L - s) ** 2 + (s ** 2 + 2 * (gam - 1) * (s ** 2 / 4 - qt * L * s + qt / 2 * s ** 2) + (gam - 1) ** 2) / 2
    ck = Checks(M)
    ck.zero("zbar_1 = |zbar|^2/4 - qt L s + qt s^2/2", z[0] - (dot(z, z) / 4 - qt * L * s + qt / 2 * s ** 2))
    ck.zero("H(s) = Q(s) - (gamma+1)/4 (s^2 - |zbar|^2)", h - (Bn - (gam + 1) / 4 * (s ** 2 - dot(z, z))))
    LEDGER.item(
        "L5-SMALL-L",
        "zbar_1 = |zbar|^2/4 - qt L s + qt s^2/2 and H(s) = Q(s) - (gamma+1)/4 (s^2 - |zbar(s)|^2) with Q the "
        "five-line quadratic; derived from |zbar - 2e1| = Rbar (the curve saturates the obstacle)",
        ck.list,
    )

    # ---- Part 3(b): C^3 perturbation ------------------------------------------------------------
    t = sp.Symbol("t", real=True)
    s3 = 35 * t ** 4 - 84 * t ** 5 + 70 * t ** 6 - 20 * t ** 7
    d1, d2, d3 = sp.diff(s3, t), sp.diff(s3, t, 2), sp.diff(s3, t, 3)
    m = t * (1 - t)
    ck = Checks()
    for k, dk in enumerate((s3, d1, d2, d3)):
        ck.true(f"s3^({k})(0) = 0", dk.subs(t, 0) == 0)
        ck.true(f"s3^({k})(1) = {1 if k == 0 else 0}", dk.subs(t, 1) == (1 if k == 0 else 0))
    ck.true("s3(1/2) = 1/2", s3.subs(t, HALF) == HALF)
    ck.zero("s3' = 140 t^3 (1-t)^3", d1 - 140 * m ** 3)
    ck.zero("1/4 - t(1-t) = (t - 1/2)^2", Q(1, 4) - m - (t - HALF) ** 2)
    ck.true("140/4^3 = 35/16", Q(140, 64) == Q(35, 16))
    ck.zero("s3'' = 420 t^2 (1-t)^2 (1-2t)", d2 - 420 * m ** 2 * (1 - 2 * t))
    ck.zero("7056/125 - s3''^2 = (7056/125)(5m-1)^2(500m^3+75m^2+10m+1), m = t(1-t)",
            Q(7056, 125) - d2 ** 2 - Q(7056, 125) * (5 * m - 1) ** 2 * (500 * m ** 3 + 75 * m ** 2 + 10 * m + 1))
    LEDGER.item(
        "L5-S3",
        "smoothstep s_3: s_3 and its first three derivatives vanish at 0, s_3(1) = 1 with vanishing derivatives "
        "at 1; s_3' = 140 t^3(1-t)^3 in [0, 35/16]; 7056/125 - (s_3'')^2 is a manifestly non-negative product on "
        "[0,1]; derived by differentiating the polynomial s_3",
        ck.list,
    )
    U = sp.Symbol("U", real=True)
    Phi0 = U ** 2 / (1 + U ** 2)
    P1, P2 = sp.diff(Phi0, U), sp.diff(Phi0, U, 2)
    ck = Checks()
    ck.zero("u^2 - Phi0 = u^4/(1+u^2)", U ** 2 - Phi0 - U ** 4 / (1 + U ** 2))
    ck.zero("2 Phi0 - u Phi0' = 2u^4/(1+u^2)^2", 2 * Phi0 - U * P1 - 2 * U ** 4 / (1 + U ** 2) ** 2)
    ck.zero("(1 - Phi0'^2)(1+u^2)^4 = (1+u^2)^2 u^2 (2+u^2) + (1-u^2)^2",
            (1 - P1 ** 2) * (1 + U ** 2) ** 4 - ((1 + U ** 2) ** 2 * U ** 2 * (2 + U ** 2) + (1 - U ** 2) ** 2))
    ck.zero("(Phi0'' + 1/2)(1+u^2)^3 = (u^2-1)^2(u^2+5)/2", (P2 + HALF) * (1 + U ** 2) ** 3 - (U ** 2 - 1) ** 2 * (U ** 2 + 5) / 2)
    ck.zero("(2 - Phi0'')(1+u^2)^3 = 2u^2(6+3u^2+u^4)", (2 - P2) * (1 + U ** 2) ** 3 - 2 * U ** 2 * (6 + 3 * U ** 2 + U ** 4))
    LEDGER.item(
        "L5-PHI0",
        "Phi_0(u) = u^2/(1+u^2): u^2 >= Phi_0, u Phi_0' <= 2 Phi_0, |Phi_0'| <= 1, -1/2 <= Phi_0'' <= 2, each as an "
        "identity with a manifestly non-negative right-hand side; derived by differentiating Phi_0",
        ck.list,
    )
    dl, r, xv, yv, E, E1 = sp.symbols("delta r x y eta eta1", real=True)
    etaF = sp.Function("eta")(yv)
    fd = (1 - dl) / 2 * xv ** 2 + q / 2 * yv ** 2 - dl * r ** 2 * Phi0.subs(U, xv / r) * etaF / 2     # f_delta
    margin = sp.diff(fd, xv) ** 2 + sp.diff(fd, yv) ** 2 - 2 * q * fd
    margin = margin.subs(sp.Derivative(etaF, yv), E1).subs(etaF, E).subs(xv, r * U)                # u = x/r
    phi, phip = dl * r ** 2 * Phi0, dl * r * P1                 # phi(x) = delta r^2 Phi0(x/r), phi'(x) = delta r Phi0'(x/r)
    Md_def = (1 - dl) * (1 - q - dl) - (2 - q - 2 * dl) * dl
    Md = (1 - q) - (4 - 2 * q) * dl + 3 * dl ** 2
    cert = (
        r ** 2 * (Md - q * yv * dl * E1) * Phi0
        + (1 - dl) * (1 - dl - q) * r ** 2 * (U ** 2 - Phi0)
        + (1 - dl) * E * dl * r ** 2 * (2 * Phi0 - U * P1)
        + (1 - E) * dl * (2 - 2 * dl - q) * r ** 2 * Phi0
        + (phip * E) ** 2 / 4 + (phi * E1) ** 2 / 4
    )
    ck = Checks()
    ck.true("substitution complete", not margin.atoms(sp.Function, sp.Derivative) and xv not in margin.free_symbols)
    ck.zero("|grad f|^2 - 2q f = r^2(M_delta - q y delta eta')Phi0 + non-negative slacks", margin - cert)
    margin_1 = margin.subs({E: 1, E1: 0}, simultaneous=True)       # eta == 1: no cut-off
    slacks_1 = ((1 - dl) * (1 - dl - q) * r ** 2 * (U ** 2 - Phi0) + (1 - dl) * dl * r ** 2 * (2 * Phi0 - U * P1)
                + phip ** 2 / 4)
    Md_derived = sp.cancel((margin_1 - slacks_1) / (r ** 2 * Phi0))
    ck.true("M_delta (computed) does not depend on u, r", not ({U, r} & Md_derived.free_symbols))
    ck.zero("M_delta (computed) = (1-delta)(1-q-delta) - (2-q-2delta)delta", Md_derived - Md_def)
    ck.zero("M_delta (computed) = (1-q) - (4-2q)delta + 3delta^2", Md_derived - Md)
    LEDGER.item(
        "L5-PLCERT",
        "f_delta: |grad f_delta|^2 - 2q f_delta = r^2(M_delta - q y delta eta'(y))Phi_0(x/r) "
        "+ (1-delta)(1-delta-q)(x^2 - r^2 Phi_0) + (1-delta) eta delta r^2 (2Phi_0 - u Phi_0') "
        "+ (1-eta) delta (2-2delta-q) r^2 Phi_0 + squares, with M_delta = (1-q) - (4-2q)delta + 3delta^2 "
        "= (1-delta)(1-q-delta) - (2-q-2delta)delta computed as the Phi_0-coefficient left at eta = 1 after removing "
        "the slacks; "
        "derived by differentiating f_delta = (1-delta)x^2/2 + q y^2/2 - delta r^2 Phi_0(x/r) eta(y)/2 with eta an "
        "arbitrary function (each slack is >= 0 by L5-PHI0, 0 <= eta <= 1, delta <= (1-q)/8: signs stated, not checked)",
        ck.list,
    )
    aa, b, ww, X, Yy = sp.symbols("a0 b w_ X Y_", positive=True)
    qb = 1 / b ** 2                                               # b = q^(-1/2)
    y0 = b - ww / 2
    s3f = lambda tt: s3.subs(t, tt)                              # noqa: E731
    fdel = (1 - dl) / 2 * X ** 2 + qb / 2 * Yy ** 2 - dl * r ** 2 * Phi0.subs(U, X / r) * s3f((Yy - y0) / ww) / 2
    at_x0 = {X: aa, Yy: b}
    gx = sp.diff(fdel, X).subs(at_x0, simultaneous=True)
    gy = sp.diff(fdel, Yy).subs(at_x0, simultaneous=True)
    x1x, x1y = aa - gam * gx, b - gam * gy
    f_x1 = (1 - dl) / 2 * x1x ** 2 + qb / 2 * x1y ** 2            # eta(x_{1,y}) = 0 (x_{1,y} < y_0 for small a)
    ratio = sp.cancel(f_x1 / fdel.subs(at_x0, simultaneous=True))
    c0 = ratio.subs(aa, 0)
    c1 = sp.diff(ratio, aa).subs(aa, 0)
    c2c = sp.diff(ratio, aa, 2).subs(aa, 0) / 2
    Mdb = Md.subs(q, qb)
    w_formula = 70 * dl / (b * (32 * Mdb - 35 * qb * dl))          # w = 70 sqrt(q) delta/(32 M_delta - 35 q delta)
    Delta_paper = ((1 - dl) * (1 - gam + Q(3, 2) * gam * dl) ** 2 - (1 - gam * qb) ** 2 * (1 - Q(3, 2) * dl)
                   + gam * (1 - gam * qb) * (Mdb - Q(35, 32) * qb * dl))
    ck = Checks()
    ck.zero("order a^0: (1 - gamma q)^2", c0 - (1 - gam * qb) ** 2)
    ck.zero("order a^1 vanishes", c1)
    ck.zero("order a^2 coefficient = Delta(delta)", c2c.subs(ww, w_formula) - Delta_paper)
    ck.zero("order a^3 vanishes", sp.diff(ratio, aa, 3).subs(aa, 0))
    ck.zero("the ratio is an even function of a (all odd orders vanish)", ratio - ratio.subs(aa, -aa))
    ck.zero("f_delta(x0) at a = 0 is 1/2 (the ratio is analytic at a = 0)", fdel.subs(at_x0, simultaneous=True).subs(aa, 0) - HALF)
    ck.zero("q(b + w/2) 35 delta/(16 w) = M_delta", (qb * (b + ww / 2) * 35 * dl / (16 * ww)).subs(ww, w_formula) - Mdb)
    ck.zero("Delta(0) = gamma(1-q)(gamma-1)", Delta_paper.subs(dl, 0) - gam * (1 - qb) * (gam - 1))
    LEDGER.item(
        "L5-DELTA",
        "f_delta(x0 - gamma grad f_delta(x0))/f_delta(x0) = (1-gamma q)^2 + Delta(delta) a^2 + O(a^4) at x0 = (a, q^(-1/2)) "
        "with the paper's Delta(delta), and Delta(0) = gamma(1-q)(gamma-1); derived by exact Taylor expansion in a of "
        "the rational function built from the definition of f_delta: the coefficients of a^0, a^1, a^2, a^3 are computed "
        "(a^1 and a^3 vanish; the ratio is even in a and its denominator is 1/2 at a = 0, which gives the O(a^4) remainder) "
        "(assuming eta(x_{1,y}) = 0, i.e. x_{1,y} < y_0, an analytic fact not checked here)",
        ck.list,
    )
    lhs = (1 - dl) * (1 - gam + Q(3, 2) * gam * dl) ** 2 - (1 - gam) ** 2
    rhs = -(gam - 1) * (4 * gam - 1) * dl + 3 * gam * (gam - 1) * dl ** 2 + Q(9, 4) * gam ** 2 * dl ** 2 * (1 - dl)
    ck = Checks()
    ck.zero("Delta-expansion", lhs - rhs)
    LEDGER.identity(
        "ALG-L5-DELTA",
        "expansion in the free variables (gamma, delta) of the first summand of Delta(delta): "
        "(1-delta)(1-gamma+3 gamma delta/2)^2 - (1-gamma)^2 = -(gamma-1)(4gamma-1)delta + 3gamma(gamma-1)delta^2 "
        "+ (9/4)gamma^2 delta^2(1-delta) [a step towards Delta(delta) >= Delta_max - 15 delta, which is NOT derived]",
        ck.list,
    )


# ==============================================================================
# 7b. Section L8-A: "Step A" of Theorem L8 (global upper bound at gamma = gamma_CVX^*)
# ==============================================================================

def section_L8_stepA(cv: dict) -> None:
    """
    Paper Section 10, proof of Theorem L8(1), paragraph "Global all-dimension upper bound at
    gamma = gamma_*" (ledger 01_ledger/VERIFIED_LEMMAS.md, section 1.3, Step A, eqs (1.9)-(1.12)).

    Everything is symbolic in  qt > 0,  t = tan(alpha*) in (0,1)  and  u = alpha_L = arcsin(qt L)
    in (0, pi/2]; no value of q is fixed.  The convex curve objects (xbar, ybar, T, N, chi, H, f0)
    are the ones built from the definitions in section_convex() and are specialised to
        L = sin(u)/qt,   s = s_F = (1 - t) L,   gamma = gamma_* = 1 + cos(2 alpha*)/(2 qt).
    """
    V, z, T, N, h, f0 = cv["V"], cv["z"], cv["T"], cv["N"], cv["h"], cv["f0"]
    sLc, Yc, zy_sym, chi_cv, y_paper = cv["sL"], cv["Y"], cv["zy"], cv["chi"], cv["y_paper"]

    t = sp.Symbol("t", positive=True)                    # t = tan(alpha*), 0 < t < 1
    u = sp.Symbol("u_alphaL", positive=True)             # u = alpha_L = arcsin(qt L)
    al = sp.Symbol("alpha", positive=True)               # alpha*
    K = Tower("L8-stepA")
    ca = K.sqrt("ca", 1 / (1 + t ** 2))                  # cos(alpha*) > 0, from tan(alpha*) = t
    sa = t * ca                                          # sin(alpha*) = tan * cos
    cu, su = K.angle("cu", "su")                         # cos u, sin u
    K.set_angle_derivative(cu, u, sp.Integer(1))
    rad_ct = 1 - t ** 2 + t ** 2 * cu ** 2               # = 1 - t^2 sin^2 u, written in cos u (checked below)
    ct = K.sqrt("ct", rad_ct)                            # cos(theta), theta = arcsin(t sin u) in [0, pi/2)
    dth_raw = sp.diff(sp.asin(t * sp.sin(u)), u).subs({sp.sin(u): su, sp.cos(u): cu}, simultaneous=True)
    if u in dth_raw.free_symbols:
        raise DerivationError("d theta/du: substitution of sin u, cos u incomplete")
    dth = algebraize(dth_raw, [(1 - t ** 2 * su ** 2, ct)])
    th = K.primitive("theta", {u: dth})                  # theta itself (enters linearly through ybar)
    sin_th = t * su                                      # sin(theta) by definition of theta

    cos2a = sp.expand_trig(sp.cos(2 * al)).subs({sp.cos(al): ca, sp.sin(al): sa}, simultaneous=True)
    if cos2a.atoms(sp.Function):
        raise DerivationError("cos(2 alpha) not reduced to cos(alpha), sin(alpha)")
    gstar = 1 + cos2a / (2 * qt)                         # gamma_CVX^* of Theorem L8(1)

    # ---- specialisation of the convex curve -----------------------------------------------------
    def asin_to_angle(arg):
        if sp.expand(arg - su) == 0:
            return u                                     # arcsin(qt L) = alpha_L =: u
        if sp.expand(arg - t * su) == 0:
            return th                                    # arcsin(qt (L - s_F)) = arcsin(t sin u) =: theta
        raise DerivationError(f"unexpected arcsin argument {arg}")

    def at_sF(expr):
        """L = sin(u)/qt, s = s_F = (1-t)L (definitions only; radicals and ybar are handled by the caller)."""
        return sp.sympify(expr).subs(s, (1 - t) * L).subs(L, su / qt)

    Yu = algebraize(at_sF(y_paper).replace(sp.asin, asin_to_angle),
                    [(1 - su ** 2, cu), (1 - t ** 2 * su ** 2, ct)])      # ybar_cvx(s_F), from (L7-ybar)
    gens_to_u = {sLc: cu, Yc: ct, zy_sym: Yu, gam: gstar}

    def spec(expr):
        return at_sF(expr).subs(gens_to_u, simultaneous=True)

    Xu = spec(z[0] - cv["x1"][0])                        # xbar_cvx(s_F) + gamma_* - 1
    Tu, Nu = tuple(spec(c_) for c_ in T), tuple(spec(c_) for c_ in N)
    dY_chain = (spec(cv["dzy_ds"]) * (1 - t) + spec(cv["dzy_dL"])) * cu / qt     # chain rule through (s_F(u), L(u))
    ck = Checks(K)
    ck.zero("cos^2 theta = 1 - sin^2 theta, sin theta = t sin u", ct ** 2 - (1 - sin_th ** 2))
    ck.zero("cos^2 alpha + sin^2 alpha = 1 with sin alpha = t cos alpha", ca ** 2 + sa ** 2 - 1)
    ck.zero("cos(2 alpha) = (1-t^2)/(1+t^2)", cos2a - (1 - t ** 2) / (1 + t ** 2))
    ck.zero("W_L^2 at qt L = sin u is cos^2 u", at_sF(V.radicand[sLc]) - cu ** 2)
    ck.zero("T_2^2 at s_F is cos^2 theta", at_sF(V.radicand[Yc]) - ct ** 2)
    ck.zero("d theta/du = t cos u/cos theta", dth - t * cu / ct)
    ck.zero("d cos(theta)/du = -sin(theta) d theta/du", K.d(ct, u) + sin_th * dth)
    ck.vzero("T_cvx(s_F) = (-sin theta, cos theta)", vsub(Tu, (-sin_th, ct)))
    ck.vzero("N_cvx(s_F) = (cos theta, sin theta)", vsub(Nu, (ct, sin_th)))
    ck.zero("d/du ybar(s_F(u); L(u)): chain rule from CV-T / CV-dL-ENV = derivative of the specialised closed form",
            K.d(Yu, u) - dY_chain)
    LEDGER.item(
        "L8A-SETUP",
        "Step A set-up at L = sin(u)/qt, s_F = (1-t)L, t = tan(alpha*): theta := theta_cvx(s_F) = arcsin(t sin u), "
        "d theta/du = t cos u/cos theta (differentiating arcsin), cos(2alpha*) = (1-t^2)/(1+t^2), "
        "T_cvx(s_F) = (-sin theta, cos theta), N_cvx(s_F) = (cos theta, sin theta), and the u-derivative of the "
        "specialised closed form ybar_cvx(s_F) agrees with the chain rule through the curve derivatives; "
        "derived by substituting into the Section 9 definitions (valid for all qt > 0, t in (0,1), u in (0,pi/2])",
        ck.list,
    )

    # ---- (a) X(u), Y(u) -------------------------------------------------------------------------
    ck = Checks(K)
    ck.zero("X = (sin^2 theta - sin^2 u + cos 2alpha)/(2qt)  [ledger (1.9), first form]",
            Xu - (sin_th ** 2 - su ** 2 + (1 - t ** 2) / (1 + t ** 2)) / (2 * qt))
    ck.zero("X = (1-t^2)/(2qt) (1/(1+t^2) - sin^2 u)", Xu - (1 - t ** 2) / (2 * qt) * (1 / (1 + t ** 2) - su ** 2))
    ck.zero("X = (cos^2 u - t^2 cos^2 theta)/(2qt(1+t^2))", Xu - (cu ** 2 - t ** 2 * ct ** 2) / (2 * qt * (1 + t ** 2)))
    ck.zero("Y = ((u + sin u cos u) - (theta + sin theta cos theta))/(2qt)",
            Yu - ((u + su * cu) - (th + sin_th * ct)) / (2 * qt))
    LEDGER.item(
        "L8A-XY",
        "X(u) := xbar_cvx(s_F) + gamma_* - 1 = (1-t^2)/(2qt) (1/(1+t^2) - sin^2 u) = (cos^2 u - t^2 cos^2 theta)/(2qt(1+t^2)) "
        "and Y(u) := ybar_cvx(s_F) = ((u + sin u cos u) - (theta + sin theta cos theta))/(2qt); derived by substituting "
        "s_F, L(u), gamma_* into (L7-xbar), (L7-ybar)",
        ck.list,
    )

    # ---- (b) potential terms cancel -------------------------------------------------------------
    Earc = spec(h)                                       # E_arc(L, s_F) = H_cvx(s_F; L)
    f0u = spec(f0)
    D = Earc - t ** 2 * f0u
    ck = Checks(K)
    ck.zero("potential terms: (qt/2)(L - s_F)^2 - t^2 (qt/2) L^2 = 0", spec(qt / 2 * (L - s) ** 2) - t ** 2 * spec(qt / 2 * L ** 2))
    ck.zero("D = (X^2 + Y^2 - t^2)/2", D - (Xu ** 2 + Yu ** 2 - t ** 2) / 2)
    LEDGER.item(
        "L8A-POTENTIAL",
        "D(u) := E_arc(L, s_F) - t^2 f_0(L) = (X(u)^2 + Y(u)^2 - t^2)/2: the potential terms (qt/2)(L - s_F)^2 and "
        "t^2 (qt/2) L^2 cancel; derived from H_cvx = (qt/2)(L-s)^2 + |zbar_cvx - x1|^2/2 and f_0 = 1/2 + (qt/2)L^2",
        ck.list,
    )

    # ---- (c) D(u_*) = 0 at u_* = pi/2 - alpha* ---------------------------------------------------
    su_star = sp.sin(sp.pi / 2 - al).subs({sp.cos(al): ca, sp.sin(al): sa}, simultaneous=True)     # = cos(alpha*)
    cu_star = sp.cos(sp.pi / 2 - al).subs({sp.cos(al): ca, sp.sin(al): sa}, simultaneous=True)     # = sin(alpha*)
    at_star = {su: su_star, cu: cu_star, ct: ca, u: sp.pi / 2 - al, th: al}
    X_star = Xu.subs(at_star, simultaneous=True)
    Y_star = Yu.subs(at_star, simultaneous=True)
    D_star = D.subs(at_star, simultaneous=True)
    alpha_eq = {al: sp.pi / 4 - qt * t}                  # defining equation (L8-alpha-eq): pi/4 - alpha* = qt tan(alpha*)
    ck = Checks(K)
    ck.true("sin(u_*), cos(u_*) reduced", not (su_star.atoms(sp.Function) or cu_star.atoms(sp.Function)))
    ck.zero("sin(u_*) = cos(alpha*)", su_star - ca)
    ck.zero("cos(u_*) = sin(alpha*)", cu_star - sa)
    ck.zero("sin(theta(u_*)) = t cos(alpha*) = sin(alpha*)", sin_th.subs(at_star, simultaneous=True) - sa)
    ck.zero("cos^2(theta(u_*)) = cos^2(alpha*)", rad_ct.subs(at_star, simultaneous=True) - ca ** 2)
    ck.zero("X(u_*) = 0", X_star)
    ck.zero("Y(u_*) = (pi/4 - alpha*)/qt   [no use of the defining equation]", Y_star - (sp.pi / 4 - al) / qt)
    ck.zero("D(u_*) = ((pi/4 - alpha*)^2/qt^2 - t^2)/2   [no use of the defining equation]",
            D_star - ((sp.pi / 4 - al) ** 2 / qt ** 2 - t ** 2) / 2)
    ck.zero("Y(u_*) = t   [defining equation used here]", Y_star.subs(alpha_eq) - t)
    ck.zero("D(u_*) = 0   [defining equation used here]", D_star.subs(alpha_eq))
    LEDGER.item(
        "L8A-USTAR",
        "at u_* = pi/2 - alpha* (i.e. L = L^* = cos(alpha*)/qt): theta(u_*) = alpha*, X(u_*) = 0, "
        "Y(u_*) = (pi/4 - alpha*)/qt and D(u_*) = ((pi/4 - alpha*)^2/qt^2 - t^2)/2 identically; the defining equation "
        "pi/4 - alpha* = qt tan(alpha*) (L8-alpha-eq) is used exactly once, to conclude Y(u_*) = t and D(u_*) = 0 "
        "(theta(u_*) = alpha* uses arcsin(sin alpha*) = alpha* for alpha* in (0, pi/4): stated)",
        ck.list,
    )

    # ---- (d) derivative and factorisation --------------------------------------------------------
    Xp, Yp, Dp = K.d(Xu, u), K.d(Yu, u), K.d(D, u)
    Wu = Yu - (1 - t ** 2) / (2 * qt * (1 + t ** 2)) * (su * cu + sin_th * ct)
    ck = Checks(K)
    ck.zero("X'(u) = -((1-t^2)/qt) sin u cos u", Xp + (1 - t ** 2) / qt * su * cu)
    ck.zero("Y'(u) = cos u (cos u - t cos theta)/qt", Yp - cu * (cu - t * ct) / qt)
    ck.zero("D' = X X' + Y Y'", Dp - (Xu * Xp + Yu * Yp))
    ck.zero("D'(u) = cos u (cos u - t cos theta)/qt * W(u)", Dp - cu * (cu - t * ct) / qt * Wu)
    ck.zero("2qt W = (u - theta) + 2t^2/(1+t^2) sin u cos u - 2/(1+t^2) sin theta cos theta",
            2 * qt * Wu - ((u - th) + 2 * t ** 2 / (1 + t ** 2) * su * cu - 2 / (1 + t ** 2) * sin_th * ct))
    LEDGER.item(
        "L8A-DPRIME",
        "X'(u) = -((1-t^2)/qt) sin u cos u, Y'(u) = cos u (cos u - t cos theta)/qt and the factorisation "
        "D'(u) = [cos u (cos u - t cos theta)/qt] W(u) with W := Y - (1-t^2)/(2qt(1+t^2)) (sin u cos u + sin theta cos theta), "
        "2qt W = (u - theta) + (2t^2/(1+t^2)) sin u cos u - (2/(1+t^2)) sin theta cos theta; derived by differentiating "
        "D(u) = E_arc - t^2 f_0 in u",
        ck.list,
    )

    # ---- (e), (f) W' and the cubic identity -------------------------------------------------------
    Wp = K.d(Wu, u)
    p_, q0 = sp.symbols("p_free q0_free", positive=True)          # free variables for the cubic identity
    A0 = (1 - t ** 2) + 4 * t ** 2 * cu ** 2
    B0 = -t * cu * (3 * (1 - t ** 2) + 4 * t ** 2 * cu ** 2)
    at_zero = {su: 0, cu: 1, ct: 1, u: 0, th: 0}
    ck = Checks(K)
    ck.zero("2qt W'(u) = (A0 cos theta + B0)/((1+t^2) cos theta)", 2 * qt * Wp - (A0 * ct + B0) / ((1 + t ** 2) * ct))
    ck.true("theta(0) = arcsin(0) = 0", sp.asin(t * sp.sin(sp.Integer(0))) == 0)
    ck.zero("cos^2 theta(0) = 1", rad_ct.subs(at_zero, simultaneous=True) - 1)
    ck.zero("W(0) = 0", Wu.subs(at_zero, simultaneous=True))
    ck.zero("2qt (1+t^2) cos theta (A0 cos theta - B0) W'(u) = (1-t^2)^3   [rationalised form]",
            2 * qt * (1 + t ** 2) * ct * (A0 * ct - B0) * Wp - (1 - t ** 2) ** 3)
    LEDGER.item(
        "L8A-WPRIME",
        "2qt W'(u) = (A0 cos theta + B0)/((1+t^2) cos theta) with A0 = (1-t^2) + 4t^2 cos^2 u, "
        "B0 = -t cos u (3(1-t^2) + 4t^2 cos^2 u), and W(0) = 0; equivalently "
        "W'(u) = (1-t^2)^3 / [2qt (1+t^2) cos theta (A0 cos theta - B0)], whose denominator is a product of terms that "
        "are positive for t in (0,1), u in [0, pi/2] (A0 > 0, -B0 >= 0, cos theta > 0: signs stated, not checked); "
        "derived by differentiating W",
        ck.list,
    )
    ck = Checks(K)
    ck.zero("A0^2 cos^2 theta - B0^2 = (1-t^2)^3", A0 ** 2 * ct ** 2 - B0 ** 2 - (1 - t ** 2) ** 3)
    ck.zero("(p + 4q0)^2 (p + q0) - q0 (3p + 4q0)^2 = p^3 in free p, q0", (p_ + 4 * q0) ** 2 * (p_ + q0) - q0 * (3 * p_ + 4 * q0) ** 2 - p_ ** 3)
    LEDGER.identity(
        "ALG-L8A-CUBIC",
        "cubic identity A0^2 cos^2 theta - B0^2 = (1-t^2)^3 for the typed A0 = (1-t^2) + 4t^2 cos^2 u, "
        "B0 = -t cos u (3(1-t^2) + 4t^2 cos^2 u), modulo the single relation cos^2 theta = (1-t^2) + t^2 cos^2 u; "
        "equivalently (p + 4q0)^2 (p + q0) - q0 (3p + 4q0)^2 = p^3 in free p, q0. Nothing is differentiated here: the link "
        "to the curve is L8A-WPRIME, where the same A0, B0 are obtained as the numerator of W'(u)",
        ck.list,
    )

    # ---- (f2) second derivative D''(u) and D'(u_*) = 0 (closes the u_* window in Stack B) --------
    Dpp = K.d(Dp, u)
    g_u = cu * (cu - t * ct)
    gp_u = su * (-2 * cu + t * ct + t ** 3 * cu ** 2 / ct)
    ck = Checks(K)
    ck.zero("D'(u_*) = 0   [no use of the defining equation]", Dp.subs(at_star, simultaneous=True))
    ck.zero("g'(u) = sin u (-2 cos u + t cos theta + t^3 cos^2 u / cos theta)", K.d(g_u, u) - gp_u)
    ck.zero("D''(u) = (g'(u) W(u) + g(u) W'(u))/qt", Dpp - (gp_u * Wu + g_u * Wp) / qt)
    ck.zero("g'(u_*) = -(1 - t^4) sin(alpha*) cos(alpha*)",
            gp_u.subs(at_star, simultaneous=True) + (1 - t ** 4) * sa * ca)
    LEDGER.item(
        "L8A-D2",
        "D'(u_*) = 0 identically (without the defining equation of alpha*) and "
        "D''(u) = [g'(u) W(u) + g(u) W'(u)]/qt with g(u) = cos u (cos u - t cos theta) and "
        "g'(u) = sin u (-2 cos u + t cos theta + t^3 cos^2 u / cos theta), evaluating at u_* to "
        "g'(u_*) = -(1 - t^4) sin(alpha*) cos(alpha*); derived by differentiating D'(u) in u",
        ck.list,
    )

    # ---- (g) sign factor --------------------------------------------------------------------------
    ck = Checks(K)
    ck.zero("cos^2 u - t^2 cos^2 theta = (1-t^4)(cos^2 alpha* - sin^2 u)",
            cu ** 2 - t ** 2 * ct ** 2 - (1 - t ** 4) * (ca ** 2 - su ** 2))
    ck.zero("... = 2 qt (1+t^2) X(u)", cu ** 2 - t ** 2 * ct ** 2 - 2 * qt * (1 + t ** 2) * Xu)
    LEDGER.item(
        "L8A-SIGNFACTOR",
        "cos^2 u - t^2 cos^2 theta = (1-t^4)(cos^2 alpha* - sin^2 u) = 2qt(1+t^2) X(u); since the left-hand side is the "
        "difference of squares (cos u - t cos theta)(cos u + t cos theta), the factor cos u - t cos theta of D' has the "
        "sign of cos(alpha*) - sin(u), i.e. of u_* - u (sign reading stated, not checked); derived from the definitions "
        "of theta, alpha* and X",
        ck.list,
    )

    # ---- (h) chi_cvx(s_F) ---------------------------------------------------------------------------
    chi_u = spec(chi_cv)                                 # <zbar_cvx(s_F) - x1, N_cvx(s_F)> at gamma = gamma_*
    bound = (1 - t ** 2) / (1 + t ** 2) * cu * (cu * ct + t * su ** 2)
    ck = Checks(K)
    ck.zero("chi_cvx(s_F) = X cos theta + Y sin theta", chi_u - (Xu * ct + Yu * sin_th))
    ck.zero("2qt chi_cvx(s_F) - (1-t^2)/(1+t^2) cos u (cos u cos theta + t sin^2 u) = 2qt W(u) sin theta",
            2 * qt * chi_u - bound - 2 * qt * Wu * sin_th)
    ck.zero("ledger (1.11) middle expression",
            (1 - t ** 2) * (1 / (1 + t ** 2) - su ** 2) * ct
            + (1 - t ** 2) / (1 + t ** 2) * (su * cu + sin_th * ct) * sin_th - bound)
    LEDGER.item(
        "L8A-CHI",
        "chi_cvx(s_F) = <zbar_cvx(s_F) - x1, N_cvx(s_F)> = X(u) cos theta + Y(u) sin theta and the exact identity "
        "2qt chi_cvx(s_F) = (1-t^2)/(1+t^2) cos u (cos u cos theta + t sin^2 u) + 2qt W(u) sin theta, sin theta = t sin u "
        "[the paper's inequality 2qt chi_cvx(s_F) > (1-t^2)/(1+t^2) cos u (...) is exactly W(u) sin(theta) > 0]; "
        "derived from the definition of chi_cvx",
        ck.list,
    )

    # ---- negative controls for this tower -------------------------------------------------------------
    A_bad = (1 - t ** 2) + 5 * t ** 2 * cu ** 2
    false_claims = [
        ("cubic identity with A0 = (1-t^2) + 5t^2 cos^2 u", A_bad ** 2 * ct ** 2 - B0 ** 2 - (1 - t ** 2) ** 3),
        ("W' numerator with A0 = (1-t^2) + 5t^2 cos^2 u", 2 * qt * Wp - (A_bad * ct + B0) / ((1 + t ** 2) * ct)),
        ("D' = cos u (cos u - t cos theta)/qt * Y   (W replaced by Y)", Dp - cu * (cu - t * ct) / qt * Yu),
        ("Y(u_*) = t WITHOUT the defining equation of alpha*", Y_star - t),
        ("D(u_*) = 0 WITHOUT the defining equation of alpha*", D_star),
        ("d theta/du = t cos u (cos theta dropped)", dth - t * cu),
        ("chi identity with factor sin u instead of sin theta", 2 * qt * chi_u - bound - 2 * qt * Wu * su),
        ("D'' = g'(u) W(u)/qt (g(u) W'(u) term dropped)", Dpp - gp_u * Wu / qt),
    ]
    accepted = []
    for label, expr in false_claims:
        try:
            if K.is_zero(expr):
                accepted.append(label)
        except DerivationError:
            accepted.append(label + " [not decided]")
    checks = [(f"false identity ACCEPTED: {label}", False) for label in accepted]
    checks.append(("kernel rejects all false Step A identities", not accepted))
    LEDGER.control(
        "L8A-NEGATIVE-CONTROLS",
        f"{len(false_claims)} deliberately false Step A statements are rejected by the zero test (wrong constant in A0, "
        "W replaced by Y, wrong theta', wrong factor in the chi identity), including Y(u_*) = t and D(u_*) = 0 WITHOUT the "
        "defining equation of alpha*, which confirms that the equation is genuinely needed there",
        checks,
    )


# ==============================================================================
# 8. Negative controls: the kernel must REJECT false identities
# ==============================================================================

def section_negative_controls(nc: dict) -> None:
    M, R, Rp, w, C, S = nc["M"], nc["R"], nc["Rp"], nc["w"], nc["C"], nc["S"]
    T, N, kap, chi, p, z = nc["T"], nc["N"], nc["kap"], nc["chi"], nc["p"], nc["z"]
    false_claims = [
        ("kappa numerator 2qt+2", M.d(T[0], s) - (2 * qt + 2) / (R * w) * N[0]),
        ("kappa numerator 2qt", M.d(T[1], s) - (2 * qt) / (R * w) * N[1]),
        ("chi' = +kappa xi", M.d(chi, s) - kap * p),
        ("xi' = 1 - kappa chi", M.d(p, s) - (1 - kap * chi)),
        ("|T|^2 = 2", dot(T, T) - 2),
        ("Rbar' = qt(L-s)/Rbar", Rp - qt * (L - s) / R),
        ("dz_x/dL without the abar_L term", M.d(z[0], L) + (2 * qt * s / R) * C),
        ("w = Rbar'", w - Rp),
        ("sin = cos", S - C),
    ]
    accepted = [label for label, expr in false_claims if M.is_zero(expr)]
    ok_alg = True
    try:
        algebraize(sp.sqrt(1 - s ** 2) + sp.sqrt(1 + s), [(1 - s ** 2, sp.Symbol("v"))])
        ok_alg = False
    except DerivationError:
        pass
    checks = [(f"false identity ACCEPTED: {label}", False) for label in accepted]
    checks.append(("kernel rejects all false identities", not accepted))
    checks.append(("algebraize refuses an unknown radical", ok_alg))
    LEDGER.control(
        "NEGATIVE-CONTROLS",
        f"{len(false_claims)} deliberately false identities (wrong curvature constant, wrong signs, wrong derivative) "
        "are all rejected by the zero test, and an unrecognised radical is refused",
        checks,
    )

    # ---- kernel guards: unsound constructions must be handled correctly or refused ----------------------
    def refused(build) -> bool:
        try:
            build()
        except DerivationError:
            return True
        return False

    vg, xg, yg = sp.symbols("v_guard x_guard y_guard", positive=True)
    checks = []
    # (D1) a radicand containing a primitive: the chain rule must run through the primitive
    T1 = Tower("guard-chain-rule")
    Xg = T1.primitive("X_guard", {vg: sp.Integer(1)})                 # X(v) with X' = 1
    g1 = T1.sqrt("g_guard", 1 + Xg ** 2)
    d1 = T1.d(g1, vg)
    checks.append(("d/dv sqrt(1 + X(v)^2) = X X'/sqrt(1 + X^2) (chain rule through a primitive in the radicand)",
                   T1.is_zero(d1 - Xg / g1)))
    checks.append(("the false claim d/dv sqrt(1 + X(v)^2) = 0 is rejected", not T1.is_zero(d1)))
    # (D2) a relation appended by hand has no derivative rule: d() must refuse instead of returning 0
    T2 = Tower("guard-hand-relation")
    g2 = sp.Symbol("g2_guard", positive=True)
    T2.rels.append((g2, 1 - vg ** 2, sp.Integer(1)))
    checks.append(("d() refuses a generator whose relation was appended by hand (it would return d/dv sqrt(1-v^2) = 0)",
                   refused(lambda: T2.d(g2, vg))))

    # (D3) algebraically dependent generators must be refused (zero divisors)
    def dup_same():
        tw = Tower("guard-dup")
        tw.sqrt("h1_guard", xg)
        tw.sqrt("h2_guard", xg)

    def dup_proportional():
        tw = Tower("guard-prop")
        tw.sqrt("h1_guard", xg)
        tw.sqrt("h2_guard", 4 * xg / 9)

    def dup_product():
        tw = Tower("guard-prod")
        tw.sqrt("h1_guard", xg)
        tw.sqrt("h2_guard", yg)
        tw.sqrt("h3_guard", xg * yg * (1 + xg) ** 2)

    def perfect_square():
        Tower("guard-square").sqrt("h1_guard", (1 + xg) ** 2 / 4)

    def dup_by_hand():
        tw = Tower("guard-hand-dup")
        h1 = tw.sqrt("h1_guard", xg)
        h2 = sp.Symbol("h2_guard", positive=True)
        tw.rels.append((h2, xg, sp.Integer(1)))
        return tw.is_zero((h1 ** 2 - h2 ** 2) / (h1 - h2))           # accepted as 0 by a kernel without (P2)

    def radicand_with_generator():
        tw = Tower("guard-P1")
        cg, sg = tw.angle("c_guard", "s_guard")
        tw.sqrt("h1_guard", 1 + sg)                                    # S carries a relation: not in the base field

    for label, build in (
        ("two generators with the same radicand are refused", dup_same),
        ("two generators with proportional radicands (ratio a rational square) are refused", dup_proportional),
        ("a generator whose radicand is (a square) x (product of earlier radicands) is refused", dup_product),
        ("the square root of a perfect square is refused as a generator", perfect_square),
        ("(g1^2 - g2^2)/(g1 - g2) = 0 with g1 = g2 = sqrt(x) adjoined by hand is refused", dup_by_hand),
        ("a radicand containing a generator that carries a relation is refused", radicand_with_generator),
    ):
        checks.append((label, refused(build)))
    tw = Tower("guard-independent")
    hx, hy, hz = tw.sqrt("h1_guard", xg), tw.sqrt("h2_guard", yg), tw.sqrt("h3_guard", xg + yg)
    checks.append(("independent generators sqrt(x), sqrt(y), sqrt(x+y) are accepted and reduce correctly",
                   tw.is_zero(hz ** 2 - hx ** 2 - hy ** 2) and not tw.is_zero(hz - hx - hy)))
    LEDGER.control(
        "KERNEL-GUARDS",
        "kernel preconditions: the derivative of a square root runs the chain rule through primitives in its radicand "
        "(P1); a hand-appended relation without derivative rule makes d() refuse (P3); algebraically dependent "
        "generators - equal, proportional or product-dependent radicands, perfect squares, also when appended by hand - "
        "and radicands outside the base field are refused (P1, P2)",
        checks,
    )


# ==============================================================================
# 9. Main
# ==============================================================================

# Fixed list of the items this script must report (exactly once each, with this kind).  A missing, duplicated or
# unexpected id fails the run, so a removed section or an early return cannot go unnoticed.
EXPECTED = {
    "derivation": (
        # nonconvex obstacle curve (Section 3, Section 8)
        "NC-ANGLE-G'", "NC-ANGLE-GCODE", "NC-RADICALS", "NC-ANGLE-ds", "NC-ANGLE-dL", "NC-R", "NC-W", "NC-T",
        "NC-FRAME", "NC-FRENET", "NC-PROJ", "NC-ODE", "NC-NU", "NC-GPP", "NC-INIT", "NC-dL", "NC-SENS-TN",
        "NC-SENS-THETA", "NC-SENS-STEPS", "NC-ENV-ARC", "NC-ENV-RAY", "ENV-RATIO", "NC-ENDPOINT",
        "NC-THETA-CLOSED", "NC-SCUT", "NC-SCUT-Z2",
        # convex obstacle curve (Section 9)
        "CV-J", "CV-T", "CV-FRENET", "CV-ODE", "CV-dL-ENV", "CV-INIT", "L7-EXTREMIZER", "L7-REACH",
        # L1
        "L1-DESCENT", "L1-OBSTACLE", "L1-GEOM-DECAY",
        # L2(3), L3, L4
        "L2-BRANCHB", "L3-LINEARIZE", "L3-INVOLUTE-MAP", "L3-INVOLUTE-FRONT", "L3-ARC-CAP", "L4-PSI", "L4-MARGIN",
        "L4-ATTAIN", "L4-MINIMAX",
        # L5
        "L5-FIVELINE-NCVX", "L5-FIVELINE-CVX", "L5-ORDER", "L5-CRIT", "L5-SMALL-L", "L5-S3", "L5-PHI0", "L5-PLCERT",
        "L5-DELTA",
        # L8 Step A
        "L8A-SETUP", "L8A-XY", "L8A-POTENTIAL", "L8A-USTAR", "L8A-DPRIME", "L8A-WPRIME", "L8A-D2",
        "L8A-SIGNFACTOR", "L8A-CHI",
    ),
    "identity": ("ALG-L1-PL", "ALG-L1-ETA", "ALG-L5-DELTA", "ALG-L8A-CUBIC"),
    "negative-control": ("L8A-NEGATIVE-CONTROLS", "NEGATIVE-CONTROLS", "KERNEL-GUARDS"),
}

NOT_DERIVED = [
    "All existence/uniqueness/ordering statements (unique s_cut, at most one root u_d of chi, Branch A/B "
    "dichotomy, 0 < u0 <= s* < s_cut < L, behaviour past s_cut, F(L) <= pi for q >= 1/17): analytic arguments "
    "in the proofs of Thm 3.1(2)-(3) and Thm 9.1(1); only the identities they use are derived here.",
    "Sign/range side conditions quoted in the items (positivity of square roots, 0 < delta < arcsin(cL), "
    "0 < w <= 1, eta(x_{1,y}) = 0 for small a, coefficient signs in L5-PLCERT, Rbar >= 2 and Rbar'^2 <= 1 in "
    "NC-ENDPOINT, M >= 1 - (qt L)^2 in L4-MARGIN) are stated, not machine-checked.",
    "Concluding steps that turn checked identities into the paper's statements are NOT machine-checked: the range "
    "argument (angles in [0, pi/2), tan injective) behind the closed form of Theta in NC-THETA-CLOSED; and in "
    "L5-ORDER / L5-CRIT the monotone-root argument that turns the Sturm-certified signs into the ordering chain "
    "1 < 2/(1+q) < gamma_cvx < gamma_ncvx < 2-q.",
    "L1: Lemma 2.1 (A)-(C), the Moreau equivalence itself, the sharp step bound (sharp-step), the mesh-size decay "
    "and the Arzela-Ascoli limit are analytic; only the algebra of Steps 2.2 and 2.4 is derived.",
    "L3: polar-IBP containment, the eikonal bound and the four-arc boundary decomposition are analytic; only the "
    "differential identities about Psi, x(u;y), p(u) are derived.",
    "L4: the normal-cone/stratum decomposition of K_{u0}, Slater condition and the minimax argument are analytic; "
    "only the identities on each stratum are derived.",
    "L5(3)(b): the Hessian bounds f_xx in [1-2delta, 1-3delta/4], |f_yy - q| <= m_q/4, f_xy^2 <= (9/64) delta m_q, "
    "the determinant bounds, the inequalities M_delta > (1-q)/2, w < (35/32) sqrt(q), and Delta(delta) >= "
    "Delta_max - 15 delta are NOT derived (ALG-L5-DELTA is only the polynomial expansion used in that bound).",
    "Section 8 beyond Prop. 8.1 and the interior envelope formulas: the endpoint derivative (MAIN-right-deriv), the "
    "L -> 0+ expansion of dR/dL, the maximizer dichotomy and the Type I collapse are NOT derived.",
    "certify_exact_ext.py identities (L7 'Step A/Step B' six-line bounds, L -> 0+ expansion to O(L^4), L8 other than "
    "Step A) are outside this script, apart from the convex-curve items CV-*, L7-* and the L8 Step A items L8A-*.",
    "L8 Step A (upper bound at gamma = gamma_CVX^*): the items L8A-* derive the identities only. The following "
    "elementary steps of the argument are NOT machine-checked here: "
    "(i) existence and uniqueness of the root alpha* in (0, pi/4) of pi/4 - alpha = qt tan(alpha), hence 0 < t < 1; "
    "(ii) the signs A0 > 0, B0 <= 0, cos(theta) > 0, 1 - t^2 > 0 on u in [0, pi/2], which with L8A-WPRIME / ALG-L8A-CUBIC "
    "give W'(u) > 0 on (0, pi/2) [equivalently: A0 cos(theta) > |B0| because A0^2 cos^2(theta) - B0^2 = (1-t^2)^3 > 0]; "
    "(iii) the monotonicity / mean-value step W(0) = 0 and W' > 0 imply W(u) > 0 on (0, pi/2]; "
    "(iv) cos u + t cos(theta) > 0 and monotonicity of sin on [0, pi/2], which with L8A-SIGNFACTOR give "
    "cos u - t cos(theta) > 0 on (0, u_*), = 0 at u_*, < 0 on (u_*, pi/2]; "
    "(v) the first-derivative test: D' >= 0 on (0, u_*], D' <= 0 on [u_*, pi/2] and D(u_*) = 0 (L8A-USTAR) imply "
    "D(u) <= 0, i.e. E_arc(L, s_F) <= t^2 f_0(L) for all L in (0, Lmax]; "
    "(vi) W > 0 and sin(theta) > 0 in L8A-CHI imply 2qt chi_cvx(s_F) > (1-t^2)/(1+t^2) cos u (cos u cos theta + t sin^2 u) >= 0; "
    "(vii) the remaining analytic part: chi_cvx > 0 on (0, s_F] from the single-root structure of chi_cvx, the involute "
    "reachability bound of Thm 9.1(2) giving f(x1)/f(x0) <= E_arc(L, s_F)/f_0(L), the case L = 0, and the conclusion "
    "gamma_* < gamma_cvx. The saddle-point lower bound (Step B), the ordering and the asymptotics of Theorem L8 are "
    "not addressed at all.",
    "The interval branch-and-bound itself (enclosures, monotonicity tightening, the claim that a fixed s0 gives a "
    "valid upper bound) is not addressed: this script only derives the formulas that code evaluates.",
]


def main() -> int:
    t0 = time.monotonic_ns()
    print("=" * 100)
    print("derive_identities.py: symbolic derivation of the obstacle-curve identities from their definitions")
    print(f"python {platform.python_version()}, sympy {sp.__version__}; exact rational arithmetic only")
    print("=" * 100)
    nc: dict = {}
    cv: dict = {}
    for name, fn in (
        ("SECTION-NONCONVEX", lambda: nc.update(section_nonconvex())),
        ("SECTION-CONVEX", lambda: cv.update(section_convex())),
        ("SECTION-L1", section_L1),
        ("SECTION-L2-L3-L4", lambda: section_L2_L3_L4(nc)),
        ("SECTION-L5", lambda: section_L5(nc)),
        ("SECTION-L8-STEP-A", lambda: section_L8_stepA(cv)),
        ("SECTION-NEGATIVE-CONTROLS", lambda: section_negative_controls(nc)),
    ):
        try:
            fn()
        except Exception as exc:  # any crash is a failure, reported loudly
            LEDGER.crashed(name, exc)
    print("-" * 100)
    print("NOT DERIVED by this script (stated explicitly; see also the module docstring):")
    for line in NOT_DERIVED:
        print(f"  [NOT DERIVED] {line}")
    print("-" * 100)
    counts, problems = LEDGER.audit(EXPECTED)
    for line in problems:
        print(f"[FAIL] LEDGER | {line}")
    elapsed_ds = (time.monotonic_ns() - t0) // 10 ** 8          # tenths of a second, integer
    d_ok, d_all = counts["derivation"]
    i_ok, i_all = counts["identity"]
    c_ok, c_all = counts["negative-control"]
    print(
        f"DERIVATION SUMMARY: {d_ok}/{d_all} PASSED (derivation items); "
        f"{i_ok}/{i_all} algebraic-identity items verified (not derivations); "
        f"{c_ok}/{c_all} negative-control items passed; "
        f"sub-checks: {Checks.n_ring} by ring normal form, {Checks.n_struct} by exact sympy evaluation; "
        f"{len(NOT_DERIVED)} NOT DERIVED notes; {elapsed_ds // 10}.{elapsed_ds % 10}s"
    )
    if problems:
        print(f"RESULT: FAILURE ({len(problems)} problem(s): failed, missing, duplicated or unexpected items, or aborted sections)")
        return 1
    print("RESULT: all expected items were reported exactly once and hold")
    return 0


if __name__ == "__main__":
    sys.exit(main())

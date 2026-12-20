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
  * Every equality test is a normal-form computation in the ring
        Q(parameters)[g_1, ..., g_k, C, S] / (g_i^2 - radicand_i,  C^2 + S^2 - 1)
    (each generator reduced to degree <= 1, then the numerator is expanded and
    compared with the zero polynomial).  The test can only err on the side of
    REJECTING a true identity; it cannot accept a false one.  No floating point,
    no numeric sampling, no sympy.simplify() is used as evidence.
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
  [TRANSCRIBED]  both sides are typed-in algebraic expressions and no operation is
                 applied to a definition (pure expansions used inside proofs).  They
                 are checked to hold but are NOT derivations and are not counted.
  [NOT DERIVED]  statements this script does not address at all.

Scope.  The script proves identities (equalities).  It does not prove the
analytic statements of the paper (existence/uniqueness of roots, orderings,
regularity, containment arguments).

Exit status: 0 iff every derivation item passes and every negative control is
rejected; non-zero otherwise.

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
    Ring Q(parameters)[generators] modulo  g^2 = radicand(g)  and  S^2 = 1 - C^2,
    together with the derivations d/dvar obtained from the definitions:
        d g / dvar = d(radicand)/dvar / (2 g)                (implicit differentiation)
        d C / dvar = -S * d(angle)/dvar,  d S / dvar = C * d(angle)/dvar
        d X / dvar = declared closed-form derivative          (primitive symbols)
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self.rels: list[tuple[sp.Symbol, sp.Expr, sp.Expr]] = []   # g**2 == num/den
        self.radicand: dict[sp.Symbol, sp.Expr] = {}
        self.angles: list[tuple[sp.Symbol, sp.Symbol, dict]] = []
        self.prims: dict[sp.Symbol, dict] = {}
        self._dcache: dict = {}

    # --- construction -----------------------------------------------------
    def _generators(self) -> set:
        gs = {g for g, _, _ in self.rels}
        for c_sym, s_sym, _ in self.angles:
            gs.add(c_sym)
            gs.add(s_sym)
        return gs

    def sqrt(self, name: str, radicand: sp.Expr) -> sp.Symbol:
        """Adjoin the positive square root of `radicand` (reduced to be generator-free)."""
        rad = self.normal(radicand)
        if rad.free_symbols & self._generators():
            raise DerivationError(f"radicand of {name} is not generator-free: {rad}")
        num, den = sp.fraction(rad)
        g = sp.Symbol(name, positive=True)
        self.rels.append((g, sp.expand(num), sp.expand(den)))
        self.radicand[g] = rad
        return g

    def angle(self, cname: str, sname: str) -> tuple[sp.Symbol, sp.Symbol]:
        """Adjoin C = cos(angle), S = sin(angle) with C^2 + S^2 = 1."""
        c_sym = sp.Symbol(cname, real=True)
        s_sym = sp.Symbol(sname, real=True)
        self.angles.append((c_sym, s_sym, {}))
        self.rels.append((s_sym, 1 - c_sym ** 2, sp.Integer(1)))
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
        self.prims[x] = dict(derivs)
        return x

    # --- differentiation --------------------------------------------------
    def d(self, expr: sp.Expr, var: sp.Symbol) -> sp.Expr:
        expr = sp.sympify(expr)
        fs = expr.free_symbols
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
            self._dcache[key] = sp.cancel(sp.diff(self.radicand[g], var) / (2 * g))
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
        """True iff expr reduces to the zero polynomial modulo the relations (sound, exact)."""
        num, den = sp.fraction(sp.together(sp.sympify(expr)))
        if not num.is_polynomial(*num.free_symbols) or not den.is_polynomial(*den.free_symbols):
            raise DerivationError("expression is not rational in its symbols")
        if self._reduce_poly(den)[0] == 0:
            raise DerivationError("denominator vanishes identically")
        return self._reduce_poly(num)[0] == 0

    def normal(self, expr: sp.Expr) -> sp.Expr:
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


# ==============================================================================
# 1. Ledger
# ==============================================================================

class Ledger:
    def __init__(self) -> None:
        self.n_pass = 0
        self.n_fail = 0
        self.n_transcribed = 0
        self.not_derived: list[str] = []

    def item(self, ident: str, desc: str, checks: list[tuple[str, bool]]) -> None:
        bad = [label for label, ok in checks if ok is not True]
        if not checks:
            bad = ["<no checks>"]
        if bad:
            self.n_fail += 1
            print(f"[FAIL] {ident} | {desc} | FAILED sub-identities: {'; '.join(bad)}")
        else:
            self.n_pass += 1
            print(f"[PASS] {ident} | {desc}")
        sys.stdout.flush()

    def transcribed(self, ident: str, desc: str, checks: list[tuple[str, bool]]) -> None:
        """Re-typed identities: reported separately, never counted as derivations (but a false one fails the run)."""
        self.n_transcribed += 1
        bad = [label for label, ok in checks if ok is not True]
        if bad or not checks:
            self.n_fail += 1
            print(f"[FAIL] {ident} | {desc} | re-typed identity DOES NOT HOLD: {'; '.join(bad)}")
        else:
            print(f"[TRANSCRIBED] {ident} | {desc} | re-typed, holds; NOT a derivation")
        sys.stdout.flush()

    def crashed(self, section: str, exc: Exception) -> None:
        self.n_fail += 1
        print(f"[FAIL] {section} | section aborted: {type(exc).__name__}: {exc}")
        sys.stdout.flush()


class Checks:
    def __init__(self, tower: Tower | None = None) -> None:
        self.tower = tower
        self.list: list[tuple[str, bool]] = []

    def zero(self, label: str, expr, tower: Tower | None = None) -> None:
        t = tower if tower is not None else self.tower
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
    u, v, a_free = sp.symbols("u v a", positive=True)
    TG = Tower("G")
    TG.rels.append((v, 1 - u ** 2, sp.Integer(1)))        # v = sqrt(1 - u^2)
    TG.radicand[v] = 1 - u ** 2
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
    ck.zero("chi as coded: dx*Ty - zy*Tx", chi - (dz[0] * T[1] - z[1] * T[0]))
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
    ck.zero("abar(0) = 0  (u2 = u1 at s = 0)", (u2 - u1).subs(s, 0))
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

    ck = Checks(M)
    ck.zero("A s + (1 + qt L s/2) tau = L Rbar^2/4", A * s + (1 + qt * L * s / 2) * tau - L * R ** 2 / 4)
    ck.zero("(qt+1/2)/A - qt = W_L^2/(2A)", (qt + HALF) / A - qt - sL ** 2 / (2 * A))
    LEDGER.transcribed(
        "AUX-SENS",
        "intermediate identities quoted in the proof of Prop. 8.1: A s + (1 + qt L s/2)(L-s) = L Rbar^2/4 and "
        "(qt+1/2)/A - qt = (1-(qt L)^2)/(2A) (not needed by the derivations above)",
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
    c2 = qt * (qt + HALF) / A                              # c^2 (NC-RADICALS)
    ck = Checks()
    ck.zero("A = (2qt+1)/(2qt)", A.subs(atE) - (2 * qt + 1) / (2 * qt))
    ck.zero("c^2 = qt^2, i.e. c = qt and cL = 1", c2.subs(atE) - qt ** 2)
    ck.zero("W_L^2 = 0", (1 - qt ** 2 * L ** 2).subs(atE))
    ck.zero("qt A = (2qt+1)/2", (qt * A).subs(atE) - (2 * qt + 1) / 2)
    ck.zero("1 - c^2(L-delta)^2 = qt delta (2 - qt delta)", (1 - c2 * (L - dlt) ** 2).subs(atE) - qt * dlt * (2 - qt * dlt))
    ck.zero("cos(dphi) = cL * c(L-s) = 1 - qt s", (c2 * L * (L - s)).subs(atE) - (1 - qt * s))
    ck.zero("sin^2(dphi) = 1 - c^2(L-s)^2 = qt s (2 - qt s)", (1 - c2 * (L - s) ** 2).subs(atE) - qt * s * (2 - qt * s))
    LEDGER.item(
        "NC-ENDPOINT",
        "at L = 1/qt: A = (2qt+1)/(2qt), c = qt, cL = 1, W_L = 0, qt A = (2qt+1)/2 (>= -Rbar'' = (2qt+Rbar'^2)/Rbar), "
        "1 - c^2(L-delta)^2 = c delta(2 - c delta), cos(Delta phi) = 1 - qt s, sin(Delta phi) = sqrt(qt s(2 - qt s)); "
        "derived by evaluating the definitions (with sqrt(1-c^2L^2) = 0 the formulas of NC-SENS-TN reduce to these)",
        ck.list,
    )

    # ---- D: closed form of Theta and of s_cut --------------------------------------------------
    ck = Checks(M)
    ck.zero("a c tau / sqrt(1-c^2 tau^2) = Rbar'/w", a * u2 / v2 - Rp / w)
    ck.zero("a c L / sqrt(1-c^2 L^2) = qt L / W_L", a * u1 / v1 - qt * L / sL)
    LEDGER.item(
        "NC-THETA-CLOSED",
        "tan of the atan2 term of F: sqrt(alpha_q) c tau/sqrt(1-c^2 tau^2) = Rbar'/sqrt(1-Rbar'^2) = tan(arcsin Rbar'), "
        "and at tau = L it is qt L/sqrt(1-qt^2L^2) = tan(arcsin(qt L)); both angles lie in [0, pi/2), so "
        "atan2(...) = arcsin(Rbar') resp. arcsin(qt L) and Theta = abar - arcsin(Rbar') "
        "= [arcsin(cL) - arcsin(c(L-s))]/sqrt(alpha_q) - arcsin(qt L) (derived; replaces 'compare derivatives')",
        ck.list,
    )
    hd = sp.Symbol("hdelta", real=True)                    # delta/2
    Sc = Tower("scut")
    ch, sh = Sc.angle("ch", "sh")                          # cos(delta/2), sin(delta/2)
    Uc, Vc, cc, Lc = sp.symbols("Uc Vc cc Lc", positive=True)     # Uc = c L, Vc = sqrt(1 - c^2 L^2)
    Sc.rels.append((Vc, 1 - (cc * Lc) ** 2, sp.Integer(1)))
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
    u, v = sp.symbols("u v", positive=True)
    TJ = Tower("J")
    TJ.rels.append((v, 1 - u ** 2, sp.Integer(1)))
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
    ck.zero("chi as coded", chi - (dz[0] * T[1] - zy * T[0]))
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
    ck.vzero("g0 = -qt(L-u0-t)T0 + cos(alpha0) N0", vsub(g0, vadd(smul(-qt * (L - s - t), T), smul(Y, N))))
    ck.zero("M_cvx t-cancellation", dot(g0, g0) - 2 * qt * psi - (Y ** 2 - 2 * qt * sig * Y))
    ck.zero("M_cvx for t_+ = 0", 1 - 2 * qt * (qt / 2 * L ** 2 + v1s) - (1 - (qt * L) ** 2 - 2 * qt * v1s))
    LEDGER.item(
        "L7-EXTREMIZER",
        "psi_cvx(z0 + tT0 + sigma N0) = (qt/2)(L-u0-t)^2 + sigma cos(alpha0) (t >= 0), "
        "g0 = -qt(L-u0-t)T0 + cos(alpha0)N0, |g0|^2 - 2qt psi = cos^2(alpha0) - 2qt sigma cos(alpha0) (t cancels), "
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
    return dict(V=V, z=z, T=T, N=N, kap=kap, h=h, zx=zx, zy=zy)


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
    LEDGER.item(
        "L1-PL",
        "q-PL at x = w + u/2 (f(x) = psi(u) + G/2, |grad f(x)|^2 = G = |w - u/2|^2) is "
        "G - 2q f = (1-q)(G - 2 qt psi(u)), i.e. equivalent to G >= 2 qt psi; derived from the Moreau form of f",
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
    ck = Checks()
    ck.zero("(1 - eta/2)(1 + eta) - 1 = eta(1 - eta)/2", (1 - eta / 2) * (1 + eta) - 1 - eta * (1 - eta) / 2)
    ck.zero("1 - eta/4 - 3/4 = (1 - eta)/4", 1 - eta / 4 - Q(3, 4) - (1 - eta) / 4)
    ck.zero("decay factor: (1 - eta/4)/eta * 2 qt eta^2 = 2 qt eta (1 - eta/4)",
            (1 - eta / 4) / eta * 2 * qt * eta ** 2 - 2 * qt * eta * (1 - eta / 4))
    LEDGER.transcribed(
        "AUX-L1-STEP",
        "elementary factorisations used in Steps 2.2-2.3: (1 - eta/2)(1 + eta) - 1 = eta(1 - eta)/2, "
        "1 - eta/4 - 3/4 = (1 - eta)/4, and the decay factor 2 qt eta (1 - eta/4) of (geom-decay)",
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
    r0 = sp.Symbol("r0", positive=True)
    TLn = Tower("lin")
    TLn.rels.append((r0, 1 - v0 ** 2, sp.Integer(1)))
    fdef = sp.sqrt(1 - vv ** 2)
    tangent = algebraize((fdef + sp.diff(fdef, vv) * (sp.Symbol("vx") - vv)).subs(vv, v0), [(1 - v0 ** 2, r0)]).subs(sp.Symbol("vx"), vv)
    ck = Checks(TLn)
    ck.zero("tangent line = (1 - v v0)/sqrt(1-v0^2)", tangent * r0 - (1 - vv * v0))
    ck.zero("tangent^2 - (1 - v^2) = (v - v0)^2/(1 - v0^2)", tangent ** 2 - (1 - vv ** 2) - (vv - v0) ** 2 / (1 - v0 ** 2))
    ck.zero("at v0 = Rbar': tangent/Rbar = abar' - nu (v - Rbar')",
            tangent.subs({v0: Rp, r0: w}, simultaneous=True) / R - (da_ds - nu * (vv - Rp)), M)
    LEDGER.item(
        "L3-LINEARIZE",
        "concave linearisation: the tangent line of sqrt(1-v^2) at v0 is (1 - v v0)/sqrt(1-v0^2) > 0 and its square "
        "exceeds 1 - v^2 by (v - v0)^2/(1 - v0^2) >= 0; at v0 = Rbar' it reads Rbar (abar' - nu (v - Rbar')) with "
        "nu = Rbar'/sigma_max; derived by differentiating sqrt(1-v^2)",
        ck.list,
    )
    ck = Checks()
    ck.zero("(1 - v v0)^2 - (1-v^2)(1-v0^2) = (v - v0)^2", (1 - vv * v0) ** 2 - (1 - vv ** 2) * (1 - v0 ** 2) - (vv - v0) ** 2)
    LEDGER.transcribed(
        "AUX-L3",
        "(1 - v v0)^2 - (1-v^2)(1-v0^2) = (v - v0)^2 as typed in the proof of Thm 4.1(1) "
        "(superseded by the tangent-line derivation L3-LINEARIZE)",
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
    ck = Checks(M)
    ck.zero("(L4-margin-zero)", M_a - ((1 + 2 * qt) / 4 * n2 - 2 * qt * A))
    ck.zero("value at |v-2e1|^2 = 4 is 1 - (qt L)^2", (1 + 2 * qt) - 2 * qt * A - (1 - (qt * L) ** 2))
    ck.vzero("w0 - v/2 = -qt(L-u0-t)T0 + (sigma_max - sigma)/2 N0",
             vsub(grad_b, vadd(smul(-qt * (L - s - t), T), smul((smax - sig) / 2, N))))
    ck.zero("(L4-t-cancel)", M_b - ((smax - sig) ** 2 / 4 - qt / 2 * sig * (2 * smax - sig)))
    ck.zero("dM/dt = 0", sp.diff(M_b, t))
    ck.zero("arc stratum: <e1 - zbar/2, -T> = qt(L-u)", dot(vsub((sp.Integer(1), sp.Integer(0)), smul(HALF, z)), smul(-1, T)) - qt * (L - s))
    LEDGER.item(
        "L4-MARGIN",
        "PL margin M(v) = |w0(v) - v/2|^2 - 2qt psi(v): (a) t_+ = 0: M = (1+2qt)/4 |v-2e1|^2 - 2qt A >= 1 - (qt L)^2; "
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
    q, g, Lq, sq_, W, w1 = sp.symbols("q gamma L s W w1", positive=True)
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
    ck.zero("P_cvx(2-q) = q(1-q)^2", P_cvx.subs(g, 2 - q) - q * (1 - q) ** 2)
    LEDGER.item(
        "L5-ORDER",
        "1 < 2/(1+q) < gamma_cvx < gamma_ncvx < 2-q: both P are negative at gamma = 1, increasing in gamma on "
        "[1,inf), positive at gamma = 2-q (value q(1-q)^2); P_cvx(2/(1+q)) = -2q^2(1-q)/(1+q)^2 < 0; and "
        "q P_ncvx - (1+q) P_cvx = (q-1)((1+q)gamma - 2) is negative at gamma_cvx; every value is computed from "
        "the definitions (P-polys) (signs on (0,1) manifest from the factored forms)",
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
    LEDGER.item(
        "L5-CRIT",
        "the closed forms (crit-def) gamma_cvx = (2q-1+sqrt(1+4q-4q^2))/(2q) and gamma_ncvx = (1+sqrt((9-7q)/(1+q)))/2 "
        "are roots of P_cvx resp. P_ncvx (substitution, reduced mod the radicals), and "
        "(3-2q)^2 - (9-7q)/(1+q) = 4q(1-q)^2/(1+q) > 0 re-derives gamma_ncvx < 2-q",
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
    LEDGER.item(
        "L5-PLCERT",
        "f_delta: |grad f_delta|^2 - 2q f_delta = r^2(M_delta - q y delta eta'(y))Phi_0(x/r) "
        "+ (1-delta)(1-delta-q)(x^2 - r^2 Phi_0) + (1-delta) eta delta r^2 (2Phi_0 - u Phi_0') "
        "+ (1-eta) delta (2-2delta-q) r^2 Phi_0 + squares, with M_delta = (1-q) - (4-2q)delta + 3delta^2; "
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
    ck.zero("q(b + w/2) 35 delta/(16 w) = M_delta", (qb * (b + ww / 2) * 35 * dl / (16 * ww)).subs(ww, w_formula) - Mdb)
    ck.zero("Delta(0) = gamma(1-q)(gamma-1)", Delta_paper.subs(dl, 0) - gam * (1 - qb) * (gam - 1))
    LEDGER.item(
        "L5-DELTA",
        "f_delta(x0 - gamma grad f_delta(x0))/f_delta(x0) = (1-gamma q)^2 + Delta(delta) a^2 + O(a^4) at x0 = (a, q^(-1/2)) "
        "with the paper's Delta(delta), and Delta(0) = gamma(1-q)(gamma-1); derived by exact Taylor expansion in a of "
        "the rational function built from the definition of f_delta (assuming eta(x_{1,y}) = 0, i.e. x_{1,y} < y_0, "
        "an analytic fact not checked here)",
        ck.list,
    )
    lhs = (1 - dl) * (1 - gam + Q(3, 2) * gam * dl) ** 2 - (1 - gam) ** 2
    rhs = -(gam - 1) * (4 * gam - 1) * dl + 3 * gam * (gam - 1) * dl ** 2 + Q(9, 4) * gam ** 2 * dl ** 2 * (1 - dl)
    ck = Checks()
    ck.zero("Delta-expansion", lhs - rhs)
    ck.zero("M_delta two forms", Md_def - Md)
    ck.zero("(9-7q)(1+q) - (3-q)^2 = 8q(1-q)", (9 - 7 * q) * (1 + q) - (3 - q) ** 2 - 8 * q * (1 - q))
    LEDGER.transcribed(
        "AUX-L5",
        "(1-delta)(1-gamma+3 gamma delta/2)^2 - (1-gamma)^2 = -(gamma-1)(4gamma-1)delta + 3gamma(gamma-1)delta^2 "
        "+ (9/4)gamma^2 delta^2(1-delta) [used for Delta(delta) >= Delta_max - 15 delta]; "
        "(1-delta)(1-q-delta) - (2-q-2delta)delta = (1-q) - (4-2q)delta + 3delta^2; "
        "(9-7q)(1+q) - (3-q)^2 = 8q(1-q)",
        ck.list,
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
    LEDGER.item(
        "NEGATIVE-CONTROLS",
        f"{len(false_claims)} deliberately false identities (wrong curvature constant, wrong signs, wrong derivative) "
        "are all rejected by the zero test, and an unrecognised radical is refused",
        checks,
    )


# ==============================================================================
# 9. Main
# ==============================================================================

NOT_DERIVED = [
    "All existence/uniqueness/ordering statements (unique s_cut, at most one root u_d of chi, Branch A/B "
    "dichotomy, 0 < u0 <= s* < s_cut < L, behaviour past s_cut, F(L) <= pi for q >= 1/17): analytic arguments "
    "in the proofs of Thm 3.1(2)-(3) and Thm 9.1(1); only the identities they use are derived here.",
    "Sign/range side conditions quoted in the items (positivity of square roots, 0 < delta < arcsin(cL), "
    "0 < w <= 1, eta(x_{1,y}) = 0 for small a, coefficient signs in L5-PLCERT) are stated, not machine-checked.",
    "L1: Lemma 2.1 (A)-(C), the Moreau equivalence itself, the sharp step bound (sharp-step), the mesh-size decay "
    "and the Arzela-Ascoli limit are analytic; only the algebra of Steps 2.2 and 2.4 is derived.",
    "L3: polar-IBP containment, the eikonal bound and the four-arc boundary decomposition are analytic; only the "
    "differential identities about Psi, x(u;y), p(u) are derived.",
    "L4: the normal-cone/stratum decomposition of K_{u0}, Slater condition and the minimax argument are analytic; "
    "only the identities on each stratum are derived.",
    "L5(3)(b): the Hessian bounds f_xx in [1-2delta, 1-3delta/4], |f_yy - q| <= m_q/4, f_xy^2 <= (9/64) delta m_q, "
    "the determinant bounds, the inequalities M_delta > (1-q)/2, w < (35/32) sqrt(q), and Delta(delta) >= "
    "Delta_max - 15 delta are NOT derived (AUX-L5 is only a re-typed expansion).",
    "Section 8 beyond Prop. 8.1 and the interior envelope formulas: the endpoint derivative (MAIN-right-deriv), the "
    "L -> 0+ expansion of dR/dL, the maximizer dichotomy and the Type I collapse are NOT derived.",
    "certify_exact_ext.py identities (L7 'Step A/Step B' six-line bounds, L -> 0+ expansion to O(L^4), L8) are "
    "outside this script, apart from the convex-curve items CV-* and L7-*.",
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
    for name, fn in (
        ("SECTION-NONCONVEX", lambda: nc.update(section_nonconvex())),
        ("SECTION-CONVEX", section_convex),
        ("SECTION-L1", section_L1),
        ("SECTION-L2-L3-L4", lambda: section_L2_L3_L4(nc)),
        ("SECTION-L5", lambda: section_L5(nc)),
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
    total = LEDGER.n_pass + LEDGER.n_fail
    elapsed_ds = (time.monotonic_ns() - t0) // 10 ** 8          # tenths of a second, integer
    print(
        f"DERIVATION SUMMARY: {LEDGER.n_pass}/{total} PASSED "
        f"({LEDGER.n_transcribed} further item(s) only TRANSCRIBED, not counted; {len(NOT_DERIVED)} NOT DERIVED notes; "
        f"{elapsed_ds // 10}.{elapsed_ds % 10}s)"
    )
    if LEDGER.n_fail:
        print("RESULT: FAILURE (at least one derivation did not go through)")
        return 1
    print("RESULT: all derivations hold")
    return 0


if __name__ == "__main__":
    sys.exit(main())

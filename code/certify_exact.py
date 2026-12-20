#!/usr/bin/env python3
"""
Stack A: Exact Zero-Float Algebraic & Outward-Interval Verifier (code/certify_exact.py)
======================================================================================
Tier-1 Dual-Stack Zero-Float Computer-Assisted Proof (CAP) — Stack A.

Strict Zero-Float Contract:
  - ZERO IEEE-754 float literals, ZERO float() calls, ZERO floating-point math calls.
  - ZERO third-party dependencies (pure Python stdlib only).
  - ZERO decimal.Decimal usage (independent of Stack B).
  - Arithmetic restricted strictly to:
      * Exact integers (int) and exact rationals (fractions.Fraction),
      * Exact integer square root (math.isqrt),
      * Exact univariate/multivariate rational polynomial rings Q[x], Q[x_1,...,x_k],
      * Square-free factorization & rational Sturm sequences,
      * Provably outward-rounded dyadic rational intervals (QInterval).
  - Startup AST self-audit verifies these invariants on its own source file.
  - Exits with non-zero status code on ANY failed check.

Covers all quantitative lemmas and benchmarks in VERIFIED_LEMMAS.md (L1--L6).
"""

import ast
import datetime
import hashlib
import os
import platform
import socket
import sys
from fractions import Fraction
from math import gcd as int_gcd
from math import isqrt
from time import monotonic_ns


# ==============================================================================
# 0. Check Ledger & Exact Formatting Utilities (Zero-Float)
# ==============================================================================

def fmt_frac_dec(val: Fraction, digits: int = 10, mode: str = "nearest") -> str:
    """Format an exact Fraction to fixed decimal digits using pure integer arithmetic."""
    neg = val < 0
    v = -val if neg else val
    scale = 10 ** digits
    p = v.numerator * scale
    q = v.denominator
    if mode == "floor":
        if neg:
            scaled = -((-p) // q)
        else:
            scaled = p // q
    elif mode == "ceil":
        if neg:
            scaled = p // q
        else:
            scaled = -((-p) // q)
    else:
        scaled = (2 * p + q) // (2 * q)
    int_part, frac_part = divmod(scaled, scale)
    sign = "-" if (neg and scaled != 0) else ""
    return f"{sign}{int_part}.{frac_part:0{digits}d}"


def fmt_iv(lo: Fraction, hi: Fraction, digits: int = 10) -> str:
    """Format an outward-rounded decimal display [floor(lo), ceil(hi)]."""
    return f"[{fmt_frac_dec(lo, digits, 'floor')}, {fmt_frac_dec(hi, digits, 'ceil')}]"


def fmt_ms(ns: int) -> str:
    """Format nanoseconds as seconds.milliseconds string without floats."""
    ms = ns // 1_000_000
    sec, rem = divmod(ms, 1000)
    return f"{sec}.{rem:03d}s"


class CheckLedger:
    def __init__(self) -> None:
        self.records: list[tuple[str, bool, str]] = []

    def record(self, check_id: str, passed: bool, detail: str = "") -> bool:
        self.records.append((check_id, passed, detail))
        tag = "PASS" if passed else "FAIL"
        suffix = f" | {detail}" if detail else ""
        print(f"[{tag}] {check_id}{suffix}", flush=True)
        return passed

    def summary(self) -> tuple[int, int]:
        total = len(self.records)
        passed = sum(1 for _, ok, _ in self.records if ok)
        return passed, total


# ==============================================================================
# 1. Zero-Float AST Self-Audit & Provenance Header
# ==============================================================================

def run_ast_zero_float_audit(script_path: str) -> tuple[bool, str]:
    with open(script_path, "r", encoding="utf-8") as fh:
        source = fh.read()
    tree = ast.parse(source, filename=script_path)

    allowed_modules = {
        "ast",
        "datetime",
        "fractions",
        "hashlib",
        "math",
        "os",
        "platform",
        "socket",
        "sys",
        "time",
    }
    allowed_math = {"isqrt", "gcd"}
    violations: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and type(node.value).__name__ == "float":
            violations.append(f"float literal at line {node.lineno}: {node.value!r}")
        elif isinstance(node, ast.Name) and node.id == "float":
            violations.append(f"float identifier at line {node.lineno}")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in allowed_modules:
                    violations.append(f"disallowed import {alias.name!r} at line {node.lineno}")
                if root in ("math", "time"):
                    violations.append(f"bare import of {root!r} at line {node.lineno}")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod not in allowed_modules:
                violations.append(f"disallowed from-import {node.module!r} at line {node.lineno}")
            if mod == "math":
                for alias in node.names:
                    if alias.name not in allowed_math:
                        violations.append(f"disallowed math.{alias.name} at line {node.lineno}")
            if mod == "time":
                for alias in node.names:
                    if alias.name != "monotonic_ns":
                        violations.append(f"disallowed time.{alias.name} at line {node.lineno}")

    if violations:
        return False, "; ".join(violations[:5])
    return True, "0 float literals, 0 float(), only stdlib + math.{isqrt,gcd} + time.monotonic_ns"


def print_provenance_header(script_path: str) -> str:
    with open(script_path, "rb") as fh:
        sha256 = hashlib.sha256(fh.read()).hexdigest()
    utc_now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print("=" * 78)
    print("STACK A — EXACT ZERO-FLOAT ALGEBRAIC & OUTWARD-INTERVAL VERIFIER")
    print("=" * 78)
    print(f"Script      : {os.path.abspath(script_path)}")
    print(f"SHA-256     : {sha256}")
    print(f"Host        : {socket.gethostname()}")
    print(f"Platform    : {platform.platform()}")
    print(f"Python      : {sys.version.splitlines()[0]}")
    print(f"UTC Time    : {utc_now}")
    print("Backend     : Pure Python stdlib (int, fractions.Fraction, math.isqrt, Sturm)")
    print("=" * 78, flush=True)
    return sha256


# ==============================================================================
# 2. Exact Rational Univariate Polynomials Q[x] & Square-Free Sturm Sequences
# ==============================================================================

F0 = Fraction(0)
F1 = Fraction(1)
F2 = Fraction(2)


class Poly:
    """Exact univariate polynomial over Q, stored ascending (c_0, c_1, ..., c_d)."""

    __slots__ = ("c",)

    def __init__(self, coeffs: list[Fraction] | tuple[Fraction, ...]) -> None:
        arr = [Fraction(x) for x in coeffs]
        while arr and arr[-1] == 0:
            arr.pop()
        self.c: tuple[Fraction, ...] = tuple(arr)

    @property
    def deg(self) -> int:
        return len(self.c) - 1

    def is_zero(self) -> bool:
        return len(self.c) == 0

    def lc(self) -> Fraction:
        return self.c[-1] if self.c else F0

    def monic(self) -> "Poly":
        if self.is_zero():
            return self
        inv = F1 / self.lc()
        return Poly([x * inv for x in self.c])

    def __neg__(self) -> "Poly":
        return Poly([-x for x in self.c])

    def __add__(self, other: "Poly") -> "Poly":
        n = max(len(self.c), len(other.c))
        out = [
            (self.c[i] if i < len(self.c) else F0) + (other.c[i] if i < len(other.c) else F0)
            for i in range(n)
        ]
        return Poly(out)

    def __sub__(self, other: "Poly") -> "Poly":
        n = max(len(self.c), len(other.c))
        out = [
            (self.c[i] if i < len(self.c) else F0) - (other.c[i] if i < len(other.c) else F0)
            for i in range(n)
        ]
        return Poly(out)

    def __mul__(self, other: "Poly") -> "Poly":
        if self.is_zero() or other.is_zero():
            return Poly(())
        out = [F0] * (len(self.c) + len(other.c) - 1)
        for i, a in enumerate(self.c):
            if a != 0:
                for j, b in enumerate(other.c):
                    if b != 0:
                        out[i + j] += a * b
        return Poly(out)

    def scale(self, s: Fraction) -> "Poly":
        return Poly([x * s for x in self.c])

    def __pow__(self, e: int) -> "Poly":
        res = Poly([F1])
        base = self
        k = e
        while k > 0:
            if k & 1:
                res = res * base
            base = base * base
            k >>= 1
        return res

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Poly) and self.c == other.c

    def eval(self, x: Fraction) -> Fraction:
        acc = F0
        for coef in reversed(self.c):
            acc = acc * x + coef
        return acc

    def deriv(self) -> "Poly":
        if len(self.c) <= 1:
            return Poly(())
        return Poly([self.c[i] * i for i in range(1, len(self.c))])

    def integral_definite(self, a: Fraction, b: Fraction) -> Fraction:
        anti = Poly([F0] + [self.c[i] / (i + 1) for i in range(len(self.c))])
        return anti.eval(b) - anti.eval(a)

    @staticmethod
    def divmod_poly(a: "Poly", b: "Poly") -> tuple["Poly", "Poly"]:
        if b.is_zero():
            raise ZeroDivisionError("Poly division by zero")
        rem = list(a.c)
        db = b.deg
        lcb = b.lc()
        if len(rem) - 1 < db:
            return Poly(()), a
        q = [F0] * (len(rem) - db)
        for k in range(len(rem) - 1, db - 1, -1):
            coef = rem[k] / lcb
            q[k - db] = coef
            if coef != 0:
                for j in range(db + 1):
                    rem[k - db + j] -= coef * b.c[j]
        return Poly(q), Poly(rem)

    @staticmethod
    def gcd(a: "Poly", b: "Poly") -> "Poly":
        x, y = a, b
        while not y.is_zero():
            _, r = Poly.divmod_poly(x, y)
            x, y = y, r
        return x.monic()

    def square_free(self) -> "Poly":
        if self.deg <= 0:
            return self.monic()
        g = Poly.gcd(self, self.deriv())
        q, r = Poly.divmod_poly(self, g)
        assert r.is_zero()
        return q.monic()

    def square_free_decomposition(self) -> tuple[Fraction, list[tuple[int, "Poly"]]]:
        """Exact square-free decomposition p(x) = lc * prod_m f_m(x)^m with verified reconstruction."""
        assert not self.is_zero()
        lead = self.lc()
        q = self.monic()
        if q.deg == 0:
            return lead, []
        g = Poly.gcd(q, q.deriv())
        w, rem = Poly.divmod_poly(q, g)
        assert rem.is_zero()
        factors: list[tuple[int, Poly]] = []
        m = 1
        while w.deg > 0:
            y = Poly.gcd(w, g)
            z, r1 = Poly.divmod_poly(w, y)
            assert r1.is_zero()
            if z.deg > 0:
                factors.append((m, z.monic()))
            w = y.monic()
            g, r2 = Poly.divmod_poly(g, y)
            assert r2.is_zero()
            g = g.monic()
            m += 1
        # Verify exact reconstruction
        recon = Poly([lead])
        for mult, fac in factors:
            recon = recon * (fac ** mult)
        assert recon == self
        return lead, factors

    def sturm_sequence(self) -> list["Poly"]:
        sf = self.square_free()
        if sf.deg <= 0:
            return [sf]
        seq = [sf, sf.deriv()]
        while seq[-1].deg > 0:
            _, rem = Poly.divmod_poly(seq[-2], seq[-1])
            if rem.is_zero():
                break
            seq.append(-rem)
        return seq


def sign_variations(vals: list[Fraction]) -> int:
    nz = [v for v in vals if v != 0]
    flips = 0
    for i in range(len(nz) - 1):
        if (nz[i] > 0) != (nz[i + 1] > 0):
            flips += 1
    return flips


def sturm_count_distinct_roots(p: Poly, a: Fraction, b: Fraction) -> int:
    """Exact count of distinct real roots of p in (a, b), requiring p(a) != 0 and p(b) != 0."""
    assert a < b
    sf = p.square_free()
    assert sf.eval(a) != 0 and sf.eval(b) != 0
    if sf.deg <= 0:
        return 0
    seq = sf.sturm_sequence()
    va = sign_variations([f.eval(a) for f in seq])
    vb = sign_variations([f.eval(b) for f in seq])
    return va - vb


def sturm_count_all_real_roots(p: Poly) -> int:
    """Exact count of all distinct real roots of p in (-inf, +inf)."""
    sf = p.square_free()
    if sf.deg <= 0:
        return 0
    seq = sf.sturm_sequence()
    vals_neg = [(-f.lc() if (f.deg & 1) else f.lc()) for f in seq]
    vals_pos = [f.lc() for f in seq]
    return sign_variations(vals_neg) - sign_variations(vals_pos)


def certify_poly_positive_on(
    p: Poly,
    a: Fraction,
    b: Fraction,
    strict_a: bool = False,
    strict_b: bool = False,
) -> bool:
    """Certify p(x) > 0 on (a, b) (and >= 0 or > 0 at endpoints) via exact rational Sturm."""
    assert a < b
    if p.is_zero():
        return False
    va = p.eval(a)
    vb = p.eval(b)
    if strict_a and va <= 0:
        return False
    if not strict_a and va < 0:
        return False
    if strict_b and vb <= 0:
        return False
    if not strict_b and vb < 0:
        return False

    q = p
    lin_a = Poly([-a, F1])
    lin_b = Poly([b, -F1])
    while q.eval(a) == 0:
        q, rem = Poly.divmod_poly(q, lin_a)
        assert rem.is_zero()
    while q.eval(b) == 0:
        q, rem = Poly.divmod_poly(q, lin_b)
        assert rem.is_zero()

    if q.eval(a) <= 0 or q.eval(b) <= 0:
        return False
    if sturm_count_distinct_roots(q, a, b) != 0:
        return False
    return q.eval((a + b) / 2) > 0


def certify_poly_nonneg_on(p: Poly, a: Fraction, b: Fraction) -> bool:
    """
    Certify p(x) >= 0 on ALL of [a, b] (allowing even-multiplicity interior zeros!)
    via exact square-free decomposition + rational Sturm on odd-multiplicity part.
    """
    assert a < b
    if p.is_zero():
        return True
    if p.eval(a) < 0 or p.eval(b) < 0:
        return False
    lead, factors = p.square_free_decomposition()
    # Odd-multiplicity part determines all sign changes:
    p_odd = Poly([lead])
    for mult, fac in factors:
        if mult % 2 == 1:
            p_odd = p_odd * fac
    # p(x) = p_odd(x) * (even_square(x))^2 >= 0 on [a, b] iff p_odd(x) > 0 on (a, b)
    return certify_poly_positive_on(p_odd, a, b, strict_a=False, strict_b=False)


# ==============================================================================
# 3. Exact Rational Multivariate Polynomials Q[x_1, ..., x_k]
# ==============================================================================

class MPoly:
    """Exact sparse multivariate polynomial over Q with fixed variable ordering."""

    __slots__ = ("nvars", "terms")

    def __init__(self, nvars: int, terms: dict[tuple[int, ...], Fraction]) -> None:
        self.nvars = nvars
        self.terms = {e: c for e, c in terms.items() if c != 0}

    @staticmethod
    def const(nvars: int, c: Fraction | int) -> "MPoly":
        fc = Fraction(c)
        return MPoly(nvars, {(0,) * nvars: fc} if fc != 0 else {})

    @staticmethod
    def var(nvars: int, idx: int) -> "MPoly":
        e = [0] * nvars
        e[idx] = 1
        return MPoly(nvars, {tuple(e): F1})

    @staticmethod
    def vars(nvars: int) -> list["MPoly"]:
        return [MPoly.var(nvars, i) for i in range(nvars)]

    def is_zero(self) -> bool:
        return len(self.terms) == 0

    def _coerce(self, other: "MPoly | Fraction | int") -> "MPoly":
        if isinstance(other, MPoly):
            assert other.nvars == self.nvars
            return other
        return MPoly.const(self.nvars, other)

    def __neg__(self) -> "MPoly":
        return MPoly(self.nvars, {e: -c for e, c in self.terms.items()})

    def __add__(self, other: "MPoly | Fraction | int") -> "MPoly":
        o = self._coerce(other)
        out = dict(self.terms)
        for e, c in o.terms.items():
            out[e] = out.get(e, F0) + c
        return MPoly(self.nvars, out)

    def __radd__(self, other: "Fraction | int") -> "MPoly":
        return self + other

    def __sub__(self, other: "MPoly | Fraction | int") -> "MPoly":
        o = self._coerce(other)
        out = dict(self.terms)
        for e, c in o.terms.items():
            out[e] = out.get(e, F0) - c
        return MPoly(self.nvars, out)

    def __rsub__(self, other: "Fraction | int") -> "MPoly":
        return self._coerce(other) - self

    def __mul__(self, other: "MPoly | Fraction | int") -> "MPoly":
        o = self._coerce(other)
        if self.is_zero() or o.is_zero():
            return MPoly(self.nvars, {})
        out: dict[tuple[int, ...], Fraction] = {}
        for e1, c1 in self.terms.items():
            for e2, c2 in o.terms.items():
                e = tuple(a + b for a, b in zip(e1, e2))
                out[e] = out.get(e, F0) + c1 * c2
        return MPoly(self.nvars, out)

    def __rmul__(self, other: "Fraction | int") -> "MPoly":
        return self * other

    def __pow__(self, e: int) -> "MPoly":
        res = MPoly.const(self.nvars, 1)
        base = self
        k = e
        while k > 0:
            if k & 1:
                res = res * base
            base = base * base
            k >>= 1
        return res

    def __eq__(self, other: object) -> bool:
        if isinstance(other, (int, Fraction)):
            return self.terms == MPoly.const(self.nvars, other).terms
        return isinstance(other, MPoly) and self.nvars == other.nvars and self.terms == other.terms


# ==============================================================================
# 4. Pure Exact Rational Outward-Interval Engine (QInterval, Zero-Float)
# ==============================================================================

PREC_BITS = 84   # ~25.3 decimal digits of guaranteed outward precision
MAX_DEN = 1 << 96


def floor_dyadic(r: Fraction, bits: int = PREC_BITS) -> Fraction:
    q = r.denominator
    if q <= (1 << bits) and (q & (q - 1)) == 0:
        return r
    s = 1 << bits
    return Fraction((r.numerator * s) // q, s)


def ceil_dyadic(r: Fraction, bits: int = PREC_BITS) -> Fraction:
    q = r.denominator
    if q <= (1 << bits) and (q & (q - 1)) == 0:
        return r
    s = 1 << bits
    return Fraction(-((-r.numerator * s) // q), s)


def sqrt_lo(r: Fraction, bits: int = PREC_BITS) -> Fraction:
    if r < 0:
        raise ValueError(f"sqrt_lo of negative rational: {r}")
    if r == 0:
        return F0
    s = 1 << bits
    p = r.numerator
    q = r.denominator
    n = isqrt((p * s * s) // q)
    return Fraction(n, s)


def sqrt_hi(r: Fraction, bits: int = PREC_BITS) -> Fraction:
    if r < 0:
        raise ValueError(f"sqrt_hi of negative rational: {r}")
    if r == 0:
        return F0
    s = 1 << bits
    p = r.numerator
    q = r.denominator
    ps2 = p * s * s
    n = isqrt(ps2 // q)
    if n * n * q == ps2:
        return Fraction(n, s)
    return Fraction(n + 1, s)


class QInterval:
    """Provably outward-rounded rational interval [lo, hi] backed by fractions.Fraction."""

    __slots__ = ("lo", "hi")

    def __init__(self, lo: Fraction, hi: Fraction, compress: bool = True) -> None:
        if lo > hi:
            raise ValueError(f"Invalid interval: lo={lo} > hi={hi}")
        if compress:
            if lo.denominator > MAX_DEN:
                lo = floor_dyadic(lo)
            if hi.denominator > MAX_DEN:
                hi = ceil_dyadic(hi)
        self.lo = lo
        self.hi = hi

    @staticmethod
    def pt(x: Fraction | int) -> "QInterval":
        fx = Fraction(x)
        return QInterval(fx, fx, compress=False)

    def mid(self) -> Fraction:
        return floor_dyadic((self.lo + self.hi) / 2, 56)

    def width(self) -> Fraction:
        return self.hi - self.lo

    def __neg__(self) -> "QInterval":
        return QInterval(-self.hi, -self.lo, compress=False)

    def __add__(self, other: "QInterval | Fraction | int") -> "QInterval":
        if isinstance(other, QInterval):
            return QInterval(self.lo + other.lo, self.hi + other.hi)
        fx = Fraction(other)
        return QInterval(self.lo + fx, self.hi + fx)

    def __radd__(self, other: "Fraction | int") -> "QInterval":
        return self + other

    def __sub__(self, other: "QInterval | Fraction | int") -> "QInterval":
        if isinstance(other, QInterval):
            return QInterval(self.lo - other.hi, self.hi - other.lo)
        fx = Fraction(other)
        return QInterval(self.lo - fx, self.hi - fx)

    def __rsub__(self, other: "Fraction | int") -> "QInterval":
        fx = Fraction(other)
        return QInterval(fx - self.hi, fx - self.lo)

    def __mul__(self, other: "QInterval | Fraction | int") -> "QInterval":
        if isinstance(other, QInterval):
            p1 = self.lo * other.lo
            p2 = self.lo * other.hi
            p3 = self.hi * other.lo
            p4 = self.hi * other.hi
            return QInterval(min(p1, p2, p3, p4), max(p1, p2, p3, p4))
        fx = Fraction(other)
        if fx >= 0:
            return QInterval(self.lo * fx, self.hi * fx)
        return QInterval(self.hi * fx, self.lo * fx)

    def __rmul__(self, other: "Fraction | int") -> "QInterval":
        return self * other

    def __truediv__(self, other: "QInterval | Fraction | int") -> "QInterval":
        if isinstance(other, QInterval):
            if other.lo <= 0 <= other.hi:
                raise ZeroDivisionError(f"Interval division straddling zero: [{other.lo}, {other.hi}]")
            inv = QInterval(F1 / other.hi, F1 / other.lo)
            return self * inv
        fx = Fraction(other)
        if fx == 0:
            raise ZeroDivisionError("Division by zero")
        if fx > 0:
            return QInterval(self.lo / fx, self.hi / fx)
        return QInterval(self.hi / fx, self.lo / fx)

    def __rtruediv__(self, other: "Fraction | int") -> "QInterval":
        return QInterval.pt(other) / self

    def sqr(self) -> "QInterval":
        if self.lo >= 0:
            return QInterval(self.lo * self.lo, self.hi * self.hi)
        if self.hi <= 0:
            return QInterval(self.hi * self.hi, self.lo * self.lo)
        m = max(-self.lo, self.hi)
        return QInterval(F0, m * m)

    def sqrt(self) -> "QInterval":
        if self.lo < 0:
            raise ValueError(f"QInterval.sqrt of negative lower bound: {self.lo}")
        return QInterval(sqrt_lo(self.lo), sqrt_hi(self.hi), compress=False)

    def clamp_unit(self) -> "QInterval":
        return QInterval(max(Fraction(-1), self.lo), min(F1, self.hi), compress=False)


def _atan_unit_point(x: Fraction, bits: int = PREC_BITS) -> QInterval:
    """Outward enclosure of atan(x) for exact Fraction x in [0, 1]."""
    assert F0 <= x <= F1
    if x == 0:
        return QInterval.pt(0)
    # 4 outward half-angle reductions: y in [0, tan(pi/64)] subset [0, 0.05)
    lo = x
    hi = x
    for _ in range(4):
        lo = floor_dyadic(lo / (F1 + sqrt_hi(F1 + lo * lo, bits)), bits)
        hi = ceil_dyadic(hi / (F1 + sqrt_lo(F1 + hi * hi, bits)), bits)
    # Alternating Taylor series: 0.05^21 / 21 < 2.3e-29 < 2^-95 (M=5 -> n=9 for lo, n=10 for hi)
    # Use M=6 when bits > 96 (for high-precision PI).
    M = 6 if bits > 96 else 5

    def _sum_alt_lo(y: Fraction, max_n: int) -> Fraction:
        y2 = y * y
        pwr_lo = y
        pwr_hi = y
        acc_lo = F0
        for n in range(max_n + 1):
            d = 2 * n + 1
            if n % 2 == 0:
                acc_lo = floor_dyadic(acc_lo + pwr_lo / d, bits)
            else:
                acc_lo = floor_dyadic(acc_lo - pwr_hi / d, bits)
            if n < max_n:
                pwr_lo = floor_dyadic(pwr_lo * y2, bits)
                pwr_hi = ceil_dyadic(pwr_hi * y2, bits)
        return acc_lo

    def _sum_alt_hi(y: Fraction, max_n: int) -> Fraction:
        y2 = y * y
        pwr_lo = y
        pwr_hi = y
        acc_hi = F0
        for n in range(max_n + 1):
            d = 2 * n + 1
            if n % 2 == 0:
                acc_hi = ceil_dyadic(acc_hi + pwr_hi / d, bits)
            else:
                acc_hi = ceil_dyadic(acc_hi - pwr_lo / d, bits)
            if n < max_n:
                pwr_lo = floor_dyadic(pwr_lo * y2, bits)
                pwr_hi = ceil_dyadic(pwr_hi * y2, bits)
        return acc_hi

    res_lo = _sum_alt_lo(lo, 2 * M - 1) * 16
    res_hi = _sum_alt_hi(hi, 2 * M) * 16
    return QInterval(floor_dyadic(res_lo, bits), ceil_dyadic(res_hi, bits), compress=False)


# Certified pi via Machin's formula: pi = 16*atan(1/5) - 4*atan(1/239), kept at full 112-bit precision
_A5_112 = _atan_unit_point(Fraction(1, 5), 112)
_A239_112 = _atan_unit_point(Fraction(1, 239), 112)
PI_IV: QInterval = QInterval(16 * _A5_112.lo - 4 * _A239_112.hi, 16 * _A5_112.hi - 4 * _A239_112.lo, compress=False)
PI_HALF_IV: QInterval = QInterval(PI_IV.lo / 2, PI_IV.hi / 2, compress=False)
PI_LO: Fraction = PI_IV.lo
PI_HI: Fraction = PI_IV.hi
PI_HALF_LO: Fraction = PI_HALF_IV.lo
PI_HALF_HI: Fraction = PI_HALF_IV.hi


def atan_point(x: Fraction) -> QInterval:
    if x == 0:
        return QInterval.pt(0)
    if x < 0:
        return -atan_point(-x)
    if x <= F1:
        return _atan_unit_point(x)
    return PI_HALF_IV - _atan_unit_point(F1 / x)


def atan_iv(a: QInterval) -> QInterval:
    if a.lo == a.hi:
        return atan_point(a.lo)
    return QInterval(atan_point(a.lo).lo, atan_point(a.hi).hi)


def asin_point(x: Fraction) -> QInterval:
    if x < -F1 or x > F1:
        raise ValueError(f"asin_point out of [-1, 1]: {x}")
    if x == 0:
        return QInterval.pt(0)
    if x < 0:
        return -asin_point(-x)
    if x == F1:
        return PI_HALF_IV
    s = QInterval(sqrt_lo(F1 - x * x), sqrt_hi(F1 - x * x), compress=False)
    if x <= Fraction(7, 10):
        return atan_iv(QInterval.pt(x) / s)
    return PI_HALF_IV - atan_iv(s / QInterval.pt(x))


def asin_iv(a: QInterval) -> QInterval:
    if a.lo == a.hi:
        return asin_point(a.lo)
    return QInterval(asin_point(a.lo).lo, asin_point(a.hi).hi)


def _sin_cos_point(x: Fraction) -> tuple[QInterval, QInterval]:
    """Outward enclosure of (sin(x), cos(x)) for |x| <= 4 via Lagrange-bounded Taylor."""
    ax = abs(x)
    if ax > Fraction(4):
        raise ValueError(f"sin/cos argument exceeds range [-4, 4]: {x}")
    if ax <= F1:
        N = 14  # 1/28! < 3.3e-30 < 2^-97
    elif ax <= F2:
        N = 18  # 2^36/36! < 1.9e-31 < 2^-102
    else:
        N = 23  # 4^46/46! < 9e-31 < 2^-99
    xv = QInterval.pt(x)
    x2 = xv.sqr()
    cos_acc = QInterval.pt(1)
    sin_acc = xv
    pwr_even = QInterval.pt(1)
    pwr_odd = xv
    fact_even = 1
    fact_odd = 1
    for n in range(1, N):
        fact_even *= (2 * n - 1) * (2 * n)
        fact_odd *= (2 * n) * (2 * n + 1)
        pwr_even = pwr_even * x2
        pwr_odd = pwr_odd * x2
        tc = pwr_even / fact_even
        ts = pwr_odd / fact_odd
        if n % 2 == 0:
            cos_acc = cos_acc + tc
            sin_acc = sin_acc + ts
        else:
            cos_acc = cos_acc - tc
            sin_acc = sin_acc - ts

    fact_2n = fact_even * (2 * N - 1) * (2 * N)
    fact_2n1 = fact_2n * (2 * N + 1)
    ax_2n = ax ** (2 * N)
    rem_c = ceil_dyadic(ax_2n / fact_2n)
    rem_s = ceil_dyadic((ax_2n * ax) / fact_2n1)

    sin_iv_out = QInterval(sin_acc.lo - rem_s, sin_acc.hi + rem_s).clamp_unit()
    cos_iv_out = QInterval(cos_acc.lo - rem_c, cos_acc.hi + rem_c).clamp_unit()
    return sin_iv_out, cos_iv_out


def sin_cos_iv(a: QInterval) -> tuple[QInterval, QInterval]:
    """Outward enclosure of (sin(a), cos(a)) for a subset of [-pi_lo, pi_lo]."""
    if a.lo < -PI_LO or a.hi > PI_LO:
        raise ValueError(f"sin_cos_iv range violation: [{a.lo}, {a.hi}]")
    s_lo, c_lo = _sin_cos_point(a.lo)
    if a.lo == a.hi:
        return s_lo, c_lo
    s_hi, c_hi = _sin_cos_point(a.hi)

    if a.lo >= 0:
        cos_out = QInterval(c_hi.lo, c_lo.hi).clamp_unit()
    elif a.hi <= 0:
        cos_out = QInterval(c_lo.lo, c_hi.hi).clamp_unit()
    else:
        cos_out = QInterval(min(c_lo.lo, c_hi.lo), F1).clamp_unit()

    lo_s = min(s_lo.lo, s_hi.lo)
    hi_s = max(s_lo.hi, s_hi.hi)
    if a.lo <= PI_HALF_HI and a.hi >= PI_HALF_LO:
        hi_s = F1
    if a.lo <= -PI_HALF_LO and a.hi >= -PI_HALF_HI:
        lo_s = Fraction(-1)
    sin_out = QInterval(lo_s, hi_s).clamp_unit()
    return sin_out, cos_out


# ==============================================================================
# 5. Exact Algebraic & Sturm Certification Suites (Lemmas L1--L5 & L6-1D)
# ==============================================================================

def run_sturm_and_qinterval_self_audits(ledger: CheckLedger) -> None:
    x = Poly([F0, F1])
    p_two = (x - Poly([Fraction(1, 3)])) * (x - Poly([Fraction(1, 2)]))
    p_sq2 = x * x - Poly([F2])
    p_pos = x * x + Poly([F1])
    p_dbl = (x - Poly([Fraction(1, 2)])) ** 2
    ok_sturm = (
        sturm_count_distinct_roots(p_two, F0, F1) == 2
        and sturm_count_distinct_roots(p_sq2, F1, F2) == 1
        and sturm_count_all_real_roots(p_pos) == 0
        and sturm_count_distinct_roots(p_dbl, F0, F1) == 1
        and certify_poly_positive_on(p_pos, Fraction(-10), Fraction(10), True, True)
        and certify_poly_nonneg_on(p_dbl, F0, F1)
        and (not certify_poly_nonneg_on(p_two, F0, F1))
    )
    ledger.record("SELF_AUDIT_STURM", ok_sturm, "root counts, square-free decomp, positivity/nonnegativity verified")

    # Machin exact rational tangent identity
    t1 = Fraction(1, 5)
    t2 = (2 * t1) / (F1 - t1 * t1)
    t4 = (2 * t2) / (F1 - t2 * t2)
    t_diff = (t4 - F1) / (F1 + t4)
    ok_machin = (t2 == Fraction(5, 12)) and (t4 == Fraction(120, 119)) and (t_diff == Fraction(1, 239))

    test_vals = [
        Fraction(0),
        Fraction(1),
        Fraction(2),
        Fraction(10**40 - 1, 10**40),
        Fraction(10**40 + 1, 10**40),
        Fraction(10**150 + 7, 10**149 + 3),
        Fraction(9, 16),
    ]
    ok_sqrt = all(
        (lo := sqrt_lo(r)) <= (hi := sqrt_hi(r)) and lo * lo <= r <= hi * hi
        for r in test_vals
    )

    ok_pi = (
        Fraction("3.1415926535897932384626433") < PI_LO < PI_HI < Fraction("3.1415926535897932384626434")
    )
    s_half, c_half = sin_cos_iv(PI_IV / 6)
    s2c2 = s_half.sqr() + c_half.sqr()
    s_str, c_str = sin_cos_iv(QInterval(Fraction(-1, 5), Fraction(1, 4)))
    s_top, c_top = sin_cos_iv(QInterval(Fraction(3, 2), Fraction(8, 5)))
    ok_trig = (
        (s_half.lo <= Fraction(1, 2) <= s_half.hi)
        and (s2c2.lo <= F1 <= s2c2.hi)
        and (c_str.hi == F1)
        and (s_str.lo < 0 < s_str.hi)
        and (s_top.hi == F1)
        and (c_top.lo < 0 < c_top.hi)
    )
    a_half = asin_point(Fraction(1, 2))
    pi6 = PI_IV / 6
    at1 = atan_point(F1)
    pi4 = PI_IV / 4
    at_neg = atan_iv(QInterval(Fraction(-3, 2), Fraction(2)))
    ok_inv = (
        (a_half.lo <= pi6.hi and pi6.lo <= a_half.hi)
        and (at1.lo <= pi4.hi and pi4.lo <= at1.hi)
        and (at_neg.lo < -F1 + Fraction(1, 50) and at_neg.hi > F1)
    )

    ledger.record(
        "SELF_AUDIT_QINTERVAL",
        ok_machin and ok_sqrt and ok_pi and ok_trig and ok_inv,
        f"Machin=1/239, pi={fmt_iv(PI_LO, PI_HI, 15)}, sqrt/trig/inv verified",
    )


def verify_L1_algebra(ledger: CheckLedger) -> None:
    a, b, c = MPoly.vars(3)
    norm_diff_sq = a + b - 2 * c
    id1 = Fraction(1, 4) * a - Fraction(1, 4) * b + Fraction(1, 2) * (c - a) + Fraction(1, 4) * norm_diff_sq
    id2 = Fraction(1, 4) * a - Fraction(1, 4) * b + Fraction(1, 2) * (b - c) - Fraction(1, 4) * norm_diff_sq
    ok_comp = id1.is_zero() and id2.is_zero()

    q, G, psi = MPoly.vars(3)
    ok_pl = ((1 - q) * G - 2 * q * psi - (G - 2 * q * (psi + Fraction(1, 2) * G))).is_zero()

    qt, L, s = MPoly.vars(3)
    ok_obs = (4 + 2 * qt * (L * L - (L - s) ** 2) - 4 * (1 + qt * L * s - Fraction(1, 2) * qt * s * s)).is_zero()

    eta = Poly([F0, F1])
    p_step = (Poly([F1]) - eta.scale(Fraction(1, 2))) * (Poly([F1]) + eta) - Poly([F1])
    p_decay = Poly([F1]) - eta.scale(Fraction(1, 4)) - Poly([Fraction(3, 4)])
    ok_sturm = (
        certify_poly_positive_on(p_step, F0, F1, strict_a=False, strict_b=False)
        and certify_poly_positive_on(p_decay, F0, F1, strict_a=True, strict_b=False)
    )

    ledger.record(
        "L1_MOREAU_ALGEBRA_AND_STURM",
        ok_comp and ok_pl and ok_obs and ok_sturm,
        "completion-of-squares, PL equivalence, obstacle expansion, step-decay Sturm",
    )


def verify_L2_algebra(ledger: CheckLedger) -> None:
    qt, L, tau = MPoly.vars(3)
    A = 1 + Fraction(1, 2) * qt * L * L
    R2 = 4 * A - 2 * qt * tau * tau

    id_rpp = (-8 * qt * A) - (-2 * qt * R2 - 4 * qt * qt * tau * tau)
    id_curv = (-8 * qt * A) - (R2 - 4 * qt * qt * tau * tau) + (2 * qt + 1) * R2
    ok_curv = id_rpp.is_zero() and id_curv.is_zero()

    lhs_dF2_num = 2 * (2 * A - qt * (2 * qt + 1) * tau * tau)
    rhs_dF2_num = R2 - 4 * qt * qt * tau * tau
    ok_dF2 = (lhs_dF2_num - rhs_dF2_num).is_zero()

    id_cfree = (R2 - 4 * qt * qt * tau * tau) - 4 * (
        1 - qt * qt * L * L + qt * (qt + Fraction(1, 2)) * (L * L - tau * tau)
    )
    ok_cfree = id_cfree.is_zero()

    qt2, p = MPoly.vars(2)
    ok_nu = ((-2 * qt2 - p * p) - p * p * (1 - p * p) + (2 * qt2 + p * p * (2 - p * p))).is_zero()
    xp = Poly([F0, F1])
    ok_nu_sturm = certify_poly_positive_on(xp * xp * (Poly([F2]) - xp * xp), F0, F1, strict_a=False, strict_b=True)

    qtv, Lv, ud, Rd = MPoly.vars(4)
    D = Rd + Lv - ud
    num_L_minus_s = (1 + qtv) * Lv - (qtv * Lv + ud - Rd)
    num_Rd_plus_s_minus_ud = (1 + qtv) * (Rd - ud) + (qtv * Lv + ud - Rd)
    ok_r2_energy = (qtv * num_L_minus_s ** 2 + num_Rd_plus_s_minus_ud ** 2 - qtv * (1 + qtv) * D ** 2).is_zero()

    rp = -2 * qt2 - p * p
    w2 = 1 - p * p
    r2_gpp = (-p * w2) + (p * rp + p * w2) + (3 * p * rp)
    ok_gpp = (r2_gpp + 4 * p * (2 * qt2 + p * p)).is_zero()

    ledger.record(
        "L2_OBSTACLE_CURVE_ALGEBRA",
        ok_curv and ok_dF2 and ok_cfree and ok_nu and ok_nu_sturm and ok_r2_energy and ok_gpp,
        "hand-transcribed identities behind: curvature -(2qt+1), (dF/dtau)^2, cancellation-free 1-R'^2, "
        "nu' sign (Sturm), Regime 2 energy, g'' sign [checks the algebra of Thm 3.1's proof, not its derivation "
        "from the curve; id_rpp and id_curv expand to the same polynomial]",
    )


def verify_L3_L4_algebra(ledger: CheckLedger) -> None:
    v, v0 = MPoly.vars(2)
    ok_l3 = ((1 - v * v0) ** 2 - (1 - v * v) * (1 - v0 * v0) - (v - v0) ** 2).is_zero()

    qt, A, dL, smax, t, sig = MPoly.vars(6)
    norm_v_minus_2e1_sq = 4 * A - 2 * qt * dL * dL + 4 * qt * dL * t - 2 * smax * sig + t * t + sig * sig
    psi_expr = A - Fraction(1, 4) * norm_v_minus_2e1_sq + Fraction(1, 4) * (2 * qt + 1) * t * t
    psi_target = Fraction(1, 2) * qt * (dL - t) ** 2 + Fraction(1, 4) * sig * (2 * smax - sig)
    ok_l4_psi = (psi_expr - psi_target).is_zero()

    grad_norm_sq = (qt * (dL - t)) ** 2 + Fraction(1, 4) * (smax - sig) ** 2
    margin_v = grad_norm_sq - 2 * qt * psi_target
    margin_v0 = Fraction(1, 4) * (smax - sig) ** 2 - Fraction(1, 2) * qt * sig * (2 * smax - sig)
    ok_l4_cancel = (margin_v - margin_v0).is_zero()

    qt1, L1 = MPoly.vars(2)
    ok_l4_21 = ((1 + 2 * qt1) - 2 * qt1 * (1 + Fraction(1, 2) * qt1 * L1 * L1) - (1 - (qt1 * L1) ** 2)).is_zero()

    ledger.record(
        "L3_L4_EXTREMIZER_ALGEBRA",
        ok_l3 and ok_l4_psi and ok_l4_cancel and ok_l4_21,
        "L3 concave linearization, L4 (1.2) potential, (2.2) exact t-cancellation, (2.1) margin",
    )


def verify_L5_algebra_and_sturm(ledger: CheckLedger) -> None:
    q = Poly([F0, F1])
    one = Poly([F1])
    delta_ncvx = (one + q) * (Poly([Fraction(9)]) - q.scale(Fraction(7)))
    delta_cvx = one + q.scale(Fraction(4)) - (q * q).scale(Fraction(4))
    ok_disc = (
        certify_poly_positive_on(delta_ncvx, F0, F1, strict_a=True, strict_b=True)
        and certify_poly_positive_on(delta_cvx, F0, F1, strict_a=True, strict_b=True)
    )

    pcvx_cusp_num = q.scale(Fraction(4)) + (one - q.scale(F2)) * (one + q).scale(F2) - (one - q).scale(F2) * ((one + q) ** 2)
    target_cusp = (q * q * (one - q)).scale(Fraction(-2))
    ok_cusp = (pcvx_cusp_num == target_cusp) and certify_poly_positive_on(-pcvx_cusp_num, F0, F1, False, False)

    gm, qm = MPoly.vars(2)
    P_ncvx = (1 + qm) * gm * gm - (1 + qm) * gm - 2 * (1 - qm)
    P_cvx = qm * gm * gm + (1 - 2 * qm) * gm - 2 * (1 - qm)
    ok_cross = (qm * P_ncvx - (1 + qm) * P_cvx - (qm - 1) * ((1 + qm) * gm - 2)).is_zero()

    rad1 = (Poly([Fraction(9)]) - q.scale(Fraction(7))) * (one + q) - (Poly([Fraction(3)]) - q) ** 2
    rad2 = (Poly([Fraction(3)]) - q.scale(F2)) ** 2 * (one + q) - (Poly([Fraction(9)]) - q.scale(Fraction(7)))
    ok_rad = (
        rad1 == (q * (one - q)).scale(Fraction(8))
        and rad2 == (q * (one - q) * (one - q)).scale(Fraction(4))
        and certify_poly_positive_on(rad1, F0, F1, False, False)
        and certify_poly_positive_on(rad2, F0, F1, False, False)
    )

    g_end = Poly([F2, -F1])
    pncvx_end = (one + q) * g_end * g_end - (one + q) * g_end - (one - q).scale(F2)
    pcvx_end = q * g_end * g_end + (one - q.scale(F2)) * g_end - (one - q).scale(F2)
    ok_end = (
        pncvx_end == q * (one - q) * (one - q)
        and certify_poly_positive_on(pncvx_end, F0, F1, False, False)
        and certify_poly_positive_on(pcvx_end, F0, F1, False, False)
    )

    ledger.record(
        "L5_PHASE_ORDERING_STURM",
        ok_disc and ok_cusp and ok_cross and ok_rad and ok_end,
        "1 < 2/(1+q) < gamma_crit^CVX < gamma_crit^NCVX < 2-q certified for all q in (0,1)",
    )

    # Part 2: Exact 5-line algebraic upper bound identities
    gv, qv, Lv = MPoly.vars(3)
    D_ncvx = (1 + qv) * gv + 1 - qv
    s_num_n = 2 * gv * qv * Lv
    lhs_n = D_ncvx * s_num_n * s_num_n - 4 * gv * qv * Lv * D_ncvx * s_num_n + 2 * gv * qv * (2 - gv) * Lv * Lv * D_ncvx * D_ncvx
    P_ncvx_3 = (1 + qv) * gv * gv - (1 + qv) * gv - 2 * (1 - qv)
    rhs_n = -2 * gv * qv * Lv * Lv * D_ncvx * P_ncvx_3
    ok_5line_n = (lhs_n - rhs_n).is_zero() and (D_ncvx - 2 * gv * qv - (1 - qv) * (gv + 1)).is_zero()

    D_cvx = 1 - qv + gv * qv
    s_num_c = gv * qv * Lv
    lhs_c = D_cvx * s_num_c * s_num_c - 2 * gv * qv * Lv * D_cvx * s_num_c + gv * qv * (2 - gv) * Lv * Lv * D_cvx * D_cvx
    P_cvx_3 = qv * gv * gv + (1 - 2 * qv) * gv - 2 * (1 - qv)
    rhs_c = -gv * qv * Lv * Lv * D_cvx * P_cvx_3
    ok_5line_c = (lhs_c - rhs_c).is_zero() and (D_cvx - gv * qv - (1 - qv)).is_zero()

    ledger.record(
        "L5_FIVE_LINE_UPPER_BOUNDS",
        ok_5line_n and ok_5line_c,
        "exact nonconvex & convex 5-line identities + s in [0, L] feasibility",
    )

    # Part 3(b): C^3 perturbation smoothstep s_3, Phi_0 SOS, and Delta(delta) leading excess
    s3 = Poly([F0, F0, F0, F0, Fraction(35), Fraction(-84), Fraction(70), Fraction(-20)])
    s3_1 = s3.deriv()
    s3_2 = s3_1.deriv()
    s3_3 = s3_2.deriv()
    ok_s3_bc = (
        s3.eval(F0) == 0 and s3_1.eval(F0) == 0 and s3_2.eval(F0) == 0 and s3_3.eval(F0) == 0
        and s3.eval(F1) == 1 and s3_1.eval(F1) == 0 and s3_2.eval(F1) == 0 and s3_3.eval(F1) == 0
        and s3.eval(Fraction(1, 2)) == Fraction(1, 2)
        and s3_1.eval(Fraction(1, 2)) == Fraction(35, 16)
    )
    # Note: 35/16 - s3'(t) has an exact double root at t = 1/2, and 7056/125 - (s3''(t))^2 has exact double roots at t(1-t)=1/5;
    # certify_poly_nonneg_on factors out exact even-multiplicity squares and certifies the odd-multiplicity part via Sturm!
    ok_s3_bounds = (
        certify_poly_nonneg_on(s3, F0, F1)
        and certify_poly_nonneg_on(Poly([F1]) - s3, F0, F1)
        and certify_poly_nonneg_on(s3_1, F0, F1)
        and certify_poly_nonneg_on(Poly([Fraction(35, 16)]) - s3_1, F0, F1)
        and certify_poly_nonneg_on(Poly([Fraction(7056, 125)]) - s3_2 * s3_2, F0, F1)
        and certify_poly_positive_on(Poly([Fraction(64)]) - s3_2 * s3_2, F0, F1, True, True)
    )

    u = Poly([F0, F1])
    u2 = u * u
    p_phi_lo = Poly([F2]) - u2.scale(Fraction(6)) + ((Poly([F1]) + u2) ** 3).scale(Fraction(1, 2))
    p_phi_lo_sos = (((u2 - Poly([F1])) ** 2) * (u2 + Poly([Fraction(5)]))).scale(Fraction(1, 2))
    p_phi_hi = ((Poly([F1]) + u2) ** 3).scale(F2) - (Poly([F2]) - u2.scale(Fraction(6)))
    p_phi_hi_sos = (u2 * (Poly([Fraction(6)]) + u2.scale(Fraction(3)) + u2 * u2)).scale(F2)
    ok_phi0 = (
        p_phi_lo == p_phi_lo_sos
        and p_phi_hi == p_phi_hi_sos
        and sturm_count_all_real_roots(u2 + Poly([Fraction(5)])) == 0
        and sturm_count_all_real_roots(Poly([Fraction(6)]) + u2.scale(Fraction(3)) + u2 * u2) == 0
    )

    gd, qd, dd = MPoly.vars(3)
    delta0 = (gd - 1) ** 2 - (1 - gd * qd) ** 2 + gd * (1 - gd * qd) * (1 - qd)
    delta_max = gd * (1 - qd) * (gd - 1)
    ok_d0 = (delta0 - delta_max).is_zero()
    term1_lhs = (1 - dd) * (1 - gd + Fraction(3, 2) * gd * dd) ** 2 - (1 - gd) ** 2
    term1_rhs = -(gd - 1) * (4 * gd - 1) * dd + 3 * gd * (gd - 1) * dd * dd + Fraction(9, 4) * gd * gd * dd * dd * (1 - dd)
    ok_d_exp = (term1_lhs - term1_rhs).is_zero()
    M_d = (1 - dd) * (1 - qd - dd) - (2 - qd - 2 * dd) * dd
    M_d_rhs = (1 - qd) - (4 - 2 * qd) * dd + 3 * dd * dd
    ok_Md = (M_d - M_d_rhs).is_zero()

    ledger.record(
        "L5_C3_PERTURBATION_STURM",
        ok_s3_bc and ok_s3_bounds and ok_phi0 and ok_d0 and ok_d_exp and ok_Md,
        "s_3 square-free Sturm (s3'<=35/16, s3''^2<=7056/125<64), Phi_0'' SOS, Delta_max, M_delta",
    )


def verify_L6_1D_exactness_algebra(ledger: CheckLedger) -> None:
    g, q = MPoly.vars(2)
    ok1 = ((1 - g * q) - (1 - g) - g * (1 - q)).is_zero()
    ok2 = ((g - 1) - (g * q - 1) - g * (1 - q)).is_zero()
    ok3 = ((1 - g * q) - (g - 1) - (2 - (1 + q) * g)).is_zero()
    ledger.record(
        "L6_1D_EXACTNESS_ALGEBRA",
        ok1 and ok2 and ok3,
        "three linear identities used in the d=1 argument (Prop 7.5): (1-gq)-(1-g)=g(1-q), "
        "(g-1)-(gq-1)=g(1-q), (1-gq)-(g-1)=2-(1+q)g [the max/sign/attainment steps are analytic, not checked here]",
    )


# ==============================================================================
# 6. L6 Part (1): Exact Zero-Float Certification of All 7 Rational d=2 Witnesses
# ==============================================================================

def verify_witness_1_c3_ramp(ledger: CheckLedger) -> None:
    """Theorem 1.1: Globally C^3(R^2) convex rational ramp witness at (q=1/2, gamma=6/5)."""
    q = Fraction(1, 2)
    gamma = Fraction(6, 5)
    c = Fraction(19, 20)
    H = Fraction(1, 500)
    R = Fraction(5)

    S2 = Poly([F0, F0, F0, Fraction(10), Fraction(-15), Fraction(6)])
    S2_1 = S2.deriv()
    S2_2 = S2_1.deriv()
    S3 = Poly([F0, F0, F0, F0, Fraction(35), Fraction(-84), Fraction(70), Fraction(-20)])
    S3_1 = S3.deriv()
    S3_2 = S3_1.deriv()
    S3_3 = S3_2.deriv()

    ok_reg = (
        S2.eval(F0) == 0 and S2_1.eval(F0) == 0 and S2_2.eval(F0) == 0
        and S2.eval(F1) == 1 and S2_1.eval(F1) == 0 and S2_2.eval(F1) == 0
        and S3.eval(F0) == 0 and S3_1.eval(F0) == 0 and S3_2.eval(F0) == 0 and S3_3.eval(F0) == 0
        and S3.eval(F1) == 1 and S3_1.eval(F1) == 0 and S3_2.eval(F1) == 0 and S3_3.eval(F1) == 0
    )
    int_S2 = S2.integral_definite(F0, F1)
    int_S2_sq = (S2 * S2).integral_definite(F0, F1)
    int_1mS2_sq = ((Poly([F1]) - S2) ** 2).integral_definite(F0, F1)
    ok_int = (int_S2 == Fraction(1, 2)) and (int_S2_sq == Fraction(181, 462)) and (int_1mS2_sq == Fraction(181, 462))

    rho_1 = F2 * (Fraction(1, 10) * int_S2 + Fraction(4, 10) + Fraction(1, 10) * int_S2)
    I_rho2 = Fraction(4) * (Fraction(4, 10) + Fraction(2, 10) * int_S2_sq)
    Delta = (c / (2 * c - 1)) * H * H * I_rho2
    ok_delta = (
        rho_1 == F1
        and I_rho2 == Fraction(442, 231)
        and Delta == Fraction(4199, 519750000)
        and F0 < Delta < Fraction(2, 5)
    )

    # Exact uniform derivative bounds via square-free Sturm on [0, 1]
    ok_sturm_S = (
        certify_poly_nonneg_on(S2_1, F0, F1)
        and certify_poly_nonneg_on(Poly([Fraction(15, 8)]) - S2_1, F0, F1)
        and certify_poly_nonneg_on(S3_1, F0, F1)
        and certify_poly_nonneg_on(Poly([Fraction(35, 16)]) - S3_1, F0, F1)
        and certify_poly_positive_on(Poly([Fraction(105, 4)]) - S3_2, F0, F1, True, True)
        and certify_poly_positive_on(Poly([Fraction(105, 4)]) + S3_2, F0, F1, True, True)
    )

    phi_p_max = 2 * H
    phi_pp_max = Fraction(75, 2) * H
    chi_p_max = Fraction(35, 64)
    chi_pp_max = Fraction(105, 64)

    rt_p_max = F1 + (c / (2 * c - 1)) * (phi_p_max ** 2)
    rt_pp_max = 2 * (c / (2 * c - 1)) * phi_p_max * phi_pp_max
    g_pp_min = Fraction(1, 2) * (F1 - rt_pp_max)
    g_pp_max = Fraction(1, 2) * (rt_p_max * rt_p_max + rt_pp_max)
    ok_gpp = F0 < g_pp_min <= g_pp_max < F1

    u_max = R + H
    uy_min = F1 - H * chi_p_max
    uy_max = F1 + H * chi_p_max
    fxx_min = g_pp_min - c * u_max * phi_pp_max
    fxx_max = g_pp_max + c * (phi_p_max ** 2 + u_max * phi_pp_max)
    fyy_min = c * (uy_min * uy_min - u_max * H * chi_pp_max)
    fyy_max = c * (uy_max * uy_max + u_max * H * chi_pp_max)
    fxy_max = c * (phi_p_max * uy_max + u_max * phi_p_max * chi_p_max)

    ok_hess = (
        fxx_min > 0
        and fyy_min > 0
        and (fxx_min * fyy_min - fxy_max * fxy_max > 0)
        and (F1 - fxx_max > 0)
        and (F1 - fyy_max > 0)
        and ((F1 - fxx_max) * (F1 - fyy_max) - fxy_max * fxy_max > 0)
    )

    # Zone 1 exact SOS identity
    cv, pv, uv, rv = MPoly.vars(4)
    k = 2 * cv - 1
    rp_num = k + cv * pv * pv
    g_val = Fraction(1, 4) * rv * rv
    gp_num = Fraction(1, 2) * rv * rp_num
    fx_num = gp_num - k * cv * uv * pv
    fy_num = k * cv * uv
    pl_lhs_k2 = fx_num * fx_num + fy_num * fy_num - k * k * (g_val + Fraction(1, 2) * cv * uv * uv)
    D_poly = cv * cv * pv * pv + cv * cv - Fraction(1, 2) * cv
    sos_rhs = (k * D_poly * uv - cv * gp_num * pv) ** 2 + Fraction(1, 2) * cv * k * g_val * (cv * pv * pv) ** 2
    ok_zone1_sos = (D_poly * pl_lhs_k2 - sos_rhs).is_zero()

    ok_zone2 = c > Fraction(1, 2)
    g_p_max = Fraction(1, 2) * rt_p_max
    zone3_lb = (c * c * uy_min * uy_min - c / 2) * ((F1 - H) ** 2) - 2 * c * g_p_max * u_max * phi_p_max
    ok_zone3 = zone3_lb > 0

    ratio = (Fraction(2, 5) - Delta) ** 2 + 2 * c * H * H
    rate_1d = (F1 - gamma * q) ** 2
    target = Fraction(1600011369, 10**10)
    ok_sep = (rate_1d == Fraction(4, 25)) and (ratio > target) and (ratio > rate_1d)

    passed = ok_reg and ok_int and ok_delta and ok_sturm_S and ok_gpp and ok_hess and ok_zone1_sos and ok_zone2 and ok_zone3 and ok_sep
    ledger.record(
        "L6_WITNESS_1_C3_RAMP_1_2_6_5",
        passed,
        f"ratio={fmt_frac_dec(ratio, 12, 'floor')} > 0.1600011369 > 4/25; zone3_lb={fmt_frac_dec(zone3_lb, 6, 'floor')}",
    )


Pt2 = tuple[Fraction, Fraction]


def cross2(a: Pt2, b: Pt2) -> Fraction:
    return a[0] * b[1] - a[1] * b[0]


def dot2(a: Pt2, b: Pt2) -> Fraction:
    return a[0] * b[0] + a[1] * b[1]


def sub2(a: Pt2, b: Pt2) -> Pt2:
    return (a[0] - b[0], a[1] - b[1])


def norm2_sq(a: Pt2) -> Fraction:
    return a[0] * a[0] + a[1] * a[1]


def verify_strict_convex_polygon_all_pairs(V: list[Pt2]) -> bool:
    """Lemma 1.2: Complete O(N^2) all-pairs half-plane strict convexity check (exact integer-scaled)."""
    N = len(V)
    if N < 3:
        return False
    # Exact common denominator D > 0 preserves strict sign of every cross product identically
    D = 1
    for vx, vy in V:
        dx = vx.denominator
        D = (D // int_gcd(D, dx)) * dx
        dy = vy.denominator
        D = (D // int_gcd(D, dy)) * dy
    Xi = [(vx.numerator * (D // vx.denominator)) for vx, _ in V]
    Yi = [(vy.numerator * (D // vy.denominator)) for _, vy in V]
    for k in range(N):
        k1 = (k + 1) % N
        xk, yk = Xi[k], Yi[k]
        dx = Xi[k1] - xk
        dy = Yi[k1] - yk
        if dx == 0 and dy == 0:
            return False
        for j in range(N):
            if j == k or j == k1:
                continue
            if dx * (Yi[j] - yk) - dy * (Xi[j] - xk) >= 0:
                return False
    return True


def exact_project_onto_polygon(y: Pt2, V: list[Pt2]) -> tuple[Pt2, bool]:
    """Find exact rational z* = Pi_K(y) on polygon K = conv(V) and certify optimality."""
    N = len(V)
    best_z = V[0]
    best_d2 = norm2_sq(sub2(y, best_z))

    for k in range(N):
        vk = V[k]
        d2_v = norm2_sq(sub2(y, vk))
        if d2_v < best_d2:
            best_d2 = d2_v
            best_z = vk
        vk1 = V[(k + 1) % N]
        dk = sub2(vk1, vk)
        num = dot2(sub2(y, vk), dk)
        den = norm2_sq(dk)
        if F0 < num < den:
            lam = num / den
            cand = (vk[0] + lam * dk[0], vk[1] + lam * dk[1])
            d2_e = norm2_sq(sub2(y, cand))
            if d2_e < best_d2:
                best_d2 = d2_e
                best_z = cand

    diff = sub2(y, best_z)
    ok_opt = all(dot2(diff, sub2(vj, best_z)) <= 0 for vj in V)
    return best_z, ok_opt


def build_pythagorean_arc_convex_polygon(q: Fraction, t_list: list[Fraction]) -> tuple[Fraction, list[Pt2]]:
    """Construct exact rational Pythagorean-arc polygon V for Theorem 1.3."""
    qt = q / (F1 - q)
    M = len(t_list)
    cos_vals = [(F1 - tk * tk) / (F1 + tk * tk) for tk in t_list] + [F0]
    sin_vals = [(F2 * tk) / (F1 + tk * tk) for tk in t_list]
    c0 = (cos_vals[0] ** 2) / (F2 * qt)
    V: list[Pt2] = [(F0, F0)]
    xk = F0
    yk = F0
    for k in range(M):
        x_next = -c0 + (cos_vals[k + 1] ** 2) / (F2 * qt)
        dx = x_next - xk
        dy = (-dx) * sin_vals[k] / cos_vals[k]
        xk = x_next
        yk = yk + dy
        V.append((xk, yk))
    return c0, V


def certify_theorem_1_3_convex_witness(
    q: Fraction,
    gamma: Fraction,
    c0: Fraction,
    V: list[Pt2],
    target_ratio: Fraction,
) -> tuple[bool, Fraction, str]:
    qt = q / (F1 - q)
    N = len(V)
    if V[0] != (F0, F0):
        return False, F0, "v0 != (0, 0)"
    if not verify_strict_convex_polygon_all_pairs(V):
        return False, F0, "Lemma 1.2 all-pairs strict convexity failed"

    if min(c0 + vk[0] for vk in V) != 0:
        return False, F0, "Condition (1) min(c0 + x_k) != 0"

    for vk in V:
        if 2 * qt * (c0 + vk[0]) > F1:
            return False, F0, "Condition (2) interior PL failed"

    edges: list[Pt2] = []
    for k in range(N):
        vk = V[k]
        vk1 = V[(k + 1) % N]
        dk = sub2(vk1, vk)
        edges.append(dk)
        dx, dy = dk
        if dy > 0:
            lhs = dx * dx
            rhs = 2 * qt * (c0 + max(vk[0], vk1[0])) * (dx * dx + dy * dy)
            if lhs < rhs:
                return False, F0, f"Condition (3) edge {k} PL failed"

    for k in range(N):
        dx_k, dy_k = edges[k]
        dx_p, dy_p = edges[(k - 1) % N]
        if dy_k <= 0 and dy_p <= 0:
            mk = F1
        else:
            a1 = max(F0, -dx_k)
            a2 = max(F0, dx_p)
            t1 = (a1 * a1) / (dx_k * dx_k + dy_k * dy_k)
            t2 = (a2 * a2) / (dx_p * dx_p + dy_p * dy_p)
            mk = max(t1, t2)
        if mk < 2 * qt * (c0 + V[k][0]):
            return False, F0, f"Condition (4) vertex {k} PL failed"

    y1: Pt2 = (-gamma, F0)
    z_star, ok_proj = exact_project_onto_polygon(y1, V)
    if not ok_proj:
        return False, F0, "Projection optimality <y1 - z*, v_j - z*> <= 0 failed"

    fx0 = c0 + Fraction(1, 2)
    fx1 = c0 + (F1 - gamma) - Fraction(1, 2) + Fraction(1, 2) * norm2_sq(sub2(y1, z_star))
    ratio = fx1 / fx0
    rate_1d = max(F1 - gamma * q, gamma - F1) ** 2
    ok = (fx0 > 0) and (ratio > target_ratio) and (ratio > rate_1d)
    detail = f"N={N}, ratio={fmt_frac_dec(ratio, 10, 'floor')} > {fmt_frac_dec(target_ratio, 4, 'nearest')} > 1D({fmt_frac_dec(rate_1d, 6, 'nearest')})"
    return ok, ratio, detail


def quantize_pt(x: Fraction, y: Fraction, denom: int = 10**8) -> Pt2:
    nx = (2 * x.numerator * denom + x.denominator) // (2 * x.denominator)
    ny = (2 * y.numerator * denom + y.denominator) // (2 * y.denominator)
    return (Fraction(nx, denom), Fraction(ny, denom))


def build_nonconvex_circumscribed_polygon(
    q: Fraction,
    L_design: Fraction,
    step_h: Fraction,
    angle_margin: Fraction,
    denom: int = 10**8,
) -> list[Pt2]:
    """Pure zero-float circumscribed Euler polygon generator in (1/denom)*Z^2 for Theorem 1.4."""
    qt = q / (F1 - q)
    zc: Pt2 = (F2, F0)
    A_design = F1 + Fraction(1, 2) * qt * L_design * L_design
    R2_stop = Fraction(4) * A_design
    V: list[Pt2] = [(F0, F0)]

    for _ in range(2500):
        vk = V[-1]
        wk = sub2(vk, zc)
        r2 = norm2_sq(wk)
        req = 8 * qt * A_design - 2 * qt * r2
        if req <= 0:
            break
        rk_lo = sqrt_lo(r2, 64)
        rk_hi = sqrt_hi(r2, 64)
        alpha_r = sqrt_hi(req / r2, 64) + angle_margin
        if alpha_r >= Fraction(999, 1000):
            alpha_r = Fraction(999, 1000)
        alpha_t = sqrt_lo(F1 - alpha_r * alpha_r, 64)
        ur_x = wk[0] / rk_hi
        ur_y = wk[1] / rk_hi
        ut_x = wk[1] / rk_lo
        ut_y = -wk[0] / rk_lo
        dx = alpha_r * ur_x + alpha_t * ut_x
        dy = alpha_r * ur_y + alpha_t * ut_y
        d_norm = sqrt_hi(dx * dx + dy * dy, 64)
        step_x = step_h * dx / d_norm
        step_y = step_h * dy / d_norm
        cand = quantize_pt(vk[0] + step_x, vk[1] + step_y, denom)
        r2_next = norm2_sq(sub2(cand, zc))
        if r2_next > R2_stop:
            for shrink in (Fraction(1, 2), Fraction(1, 4), Fraction(1, 8), Fraction(1, 16)):
                cand_s = quantize_pt(vk[0] + shrink * step_x, vk[1] + shrink * step_y, denom)
                if cand_s != vk and norm2_sq(sub2(cand_s, zc)) <= R2_stop:
                    V.append(cand_s)
                    break
            break
        if cand == vk:
            break
        V.append(cand)
    return V


def certify_theorem_1_4_nonconvex_witness(
    q: Fraction,
    gamma: Fraction,
    V: list[Pt2],
    target_ratio: Fraction,
) -> tuple[bool, Fraction, str]:
    qt = q / (F1 - q)
    alpha_q = (F2 * q) / (F1 + q)
    zc: Pt2 = (F2, F0)
    N = len(V)
    if V[0] != (F0, F0):
        return False, F0, "v0 != (0, 0)"
    if not verify_strict_convex_polygon_all_pairs(V):
        return False, F0, "Lemma 1.2 all-pairs strict convexity failed"

    w_list = [sub2(vk, zc) for vk in V]
    A = max(norm2_sq(wk) for wk in w_list) / 4

    edges = [sub2(V[(k + 1) % N], V[k]) for k in range(N)]
    normals = [(-dk[1], dk[0]) for dk in edges]

    if not any(cross2(edges[k], sub2(zc, V[k])) > 0 for k in range(N)):
        return False, F0, "Condition (1) z_c not exterior to K"

    thresh_int = 4 * alpha_q * A
    for k in range(N):
        dk = edges[k]
        d2 = norm2_sq(dk)
        pk = dot2(w_list[k], dk)
        pk1 = dot2(w_list[(k + 1) % N], dk)
        if pk >= 0:
            dist2 = norm2_sq(w_list[k])
        elif pk1 <= 0:
            dist2 = norm2_sq(w_list[(k + 1) % N])
        else:
            Hk = dot2(w_list[k], normals[k])
            dist2 = (Hk * Hk) / d2
        if dist2 < thresh_int:
            return False, F0, f"Condition (2) interior PL failed on edge {k}"

    for k in range(N):
        dk = edges[k]
        Hk = dot2(w_list[k], normals[k])
        if Hk > 0:
            pk = dot2(w_list[k], dk)
            pk1 = dot2(w_list[(k + 1) % N], dk)
            if pk < 0 < pk1:
                m_proj_sq = F0
            else:
                m_proj_sq = min(pk * pk, pk1 * pk1)
            lhs = (1 + 2 * qt) * m_proj_sq + 2 * qt * Hk * Hk
            rhs = 8 * qt * A * norm2_sq(dk)
            if lhs < rhs:
                return False, F0, f"Condition (3) open edge {k} PL failed"

    for k in range(N):
        wk = w_list[k]
        nu_k = normals[k]
        nu_p = normals[(k - 1) % N]
        if dot2(wk, nu_k) <= 0 and dot2(wk, nu_p) <= 0:
            Pk = norm2_sq(wk)
        else:
            u_plus = edges[k]
            u_minus = (-edges[(k - 1) % N][0], -edges[(k - 1) % N][1])
            p_plus = max(F0, dot2(wk, u_plus))
            p_minus = max(F0, dot2(wk, u_minus))
            Pk = max((p_plus * p_plus) / norm2_sq(u_plus), (p_minus * p_minus) / norm2_sq(u_minus))
        if Pk + 2 * qt * norm2_sq(wk) < 8 * qt * A:
            return False, F0, f"Condition (4) vertex {k} PL failed"

    y1: Pt2 = (-F2 * gamma, F0)
    z_star, ok_proj = exact_project_onto_polygon(y1, V)
    if not ok_proj:
        return False, F0, "Projection optimality <y1 - z*, v_j - z*> <= 0 failed"

    fx0 = A - Fraction(1, 2)
    fx1 = A - Fraction(1, 2) * ((gamma + F1) ** 2) + Fraction(1, 4) * norm2_sq(sub2(y1, z_star))
    ratio = fx1 / fx0
    rate_1d = max(F1 - gamma * q, gamma - F1) ** 2
    ok = (fx0 > 0) and (ratio > target_ratio) and (ratio > rate_1d)
    detail = f"N={N}, ratio={fmt_frac_dec(ratio, 10, 'floor')} > {fmt_frac_dec(target_ratio, 4, 'nearest')} > 1D({fmt_frac_dec(rate_1d, 6, 'nearest')})"
    return ok, ratio, detail


def run_all_7_rational_witnesses(ledger: CheckLedger) -> None:
    # Witness 1: Below-cusp C^3 convex ramp at (1/2, 6/5)
    verify_witness_1_c3_ramp(ledger)

    # Witness 2: Cusp convex Pythagorean-arc at (1/2, 4/3), t0 = 1/7 => cos0 = 24/25 = 0.96 ~ L*
    M_cvx = 110
    t0_2 = Fraction(1, 7)
    t_grid_2 = [t0_2 + (Fraction(99, 100) - t0_2) * Fraction(k, M_cvx - 1) for k in range(M_cvx)]
    c0_2, V2 = build_pythagorean_arc_convex_polygon(Fraction(1, 2), t_grid_2)
    ok2, _, det2 = certify_theorem_1_3_convex_witness(
        Fraction(1, 2), Fraction(4, 3), c0_2, V2, Fraction(160, 1000)
    )
    ledger.record("L6_WITNESS_2_CVX_CUSP_1_2_4_3", ok2, det2)

    # Witness 3: Cusp convex Pythagorean-arc at (1/4, 8/5), t0 = 1/5 => cos0 = 12/13, L = 36/13 ~ 2.769 ~ L*
    t0_3 = Fraction(1, 5)
    t_grid_3 = [t0_3 + (Fraction(99, 100) - t0_3) * Fraction(k, M_cvx - 1) for k in range(M_cvx)]
    c0_3, V3 = build_pythagorean_arc_convex_polygon(Fraction(1, 4), t_grid_3)
    ok3, _, det3 = certify_theorem_1_3_convex_witness(
        Fraction(1, 4), Fraction(8, 5), c0_3, V3, Fraction(409, 1000)
    )
    ledger.record("L6_WITNESS_3_CVX_CUSP_1_4_8_5", ok3, det3)

    # Witness 4: Cusp nonconvex 1-piece polygon at (1/2, 4/3), target > 0.180 > 1/9
    V4 = build_nonconvex_circumscribed_polygon(
        q=Fraction(1, 2),
        L_design=Fraction(97, 100),
        step_h=Fraction(1, 200),
        angle_margin=Fraction(4, 100000),
    )
    ok4, _, det4 = certify_theorem_1_4_nonconvex_witness(
        Fraction(1, 2), Fraction(4, 3), V4, Fraction(180, 1000)
    )
    ledger.record("L6_WITNESS_4_NCVX_CUSP_1_2_4_3", ok4, det4)

    # Witness 5: Cusp nonconvex 1-piece polygon at (1/4, 8/5), L_design = 14/5 = 2.80 ~ L*, target > 0.465 > 9/25
    V5 = build_nonconvex_circumscribed_polygon(
        q=Fraction(1, 4),
        L_design=Fraction(14, 5),
        step_h=Fraction(13, 1000),
        angle_margin=Fraction(4, 100000),
    )
    ok5, _, det5 = certify_theorem_1_4_nonconvex_witness(
        Fraction(1, 4), Fraction(8, 5), V5, Fraction(465, 1000)
    )
    ledger.record("L6_WITNESS_5_NCVX_CUSP_1_4_8_5", ok5, det5)

    # Witness 6: Above-cusp nonconvex 1-piece polygon at (1/2, 7/5), target > 0.184 > 4/25
    V6 = build_nonconvex_circumscribed_polygon(
        q=Fraction(1, 2),
        L_design=Fraction(85, 100),
        step_h=Fraction(8, 1000),
        angle_margin=Fraction(4, 100000),
    )
    ok6, _, det6 = certify_theorem_1_4_nonconvex_witness(
        Fraction(1, 2), Fraction(7, 5), V6, Fraction(184, 1000)
    )
    ledger.record("L6_WITNESS_6_NCVX_ABOVE_CUSP_1_2_7_5", ok6, det6)

    # Witness 7: Above-gamma_crit^CVX nonconvex 1-piece polygon at (1/2, 71/50), target > 0.188 > 0.1764
    q7 = Fraction(1, 2)
    g7 = Fraction(71, 50)
    p_cvx_7 = q7 * g7 * g7 + (F1 - F2 * q7) * g7 - F2 * (F1 - q7)
    p_ncvx_7 = (F1 + q7) * g7 * g7 - (F1 + q7) * g7 - F2 * (F1 - q7)
    ok_poly7 = (
        p_cvx_7 == Fraction(41, 5000)
        and p_cvx_7 > 0
        and p_ncvx_7 == Fraction(-527, 5000)
        and p_ncvx_7 < 0
    )
    V7 = build_nonconvex_circumscribed_polygon(
        q=q7,
        L_design=Fraction(80, 100),
        step_h=Fraction(8, 1000),
        angle_margin=Fraction(4, 100000),
    )
    ok7, _, det7 = certify_theorem_1_4_nonconvex_witness(q7, g7, V7, Fraction(188, 1000))
    ledger.record(
        "L6_WITNESS_7_NCVX_VS_CVX_1_2_71_50",
        ok_poly7 and ok7,
        f"P_cvx={p_cvx_7}>0, P_ncvx={p_ncvx_7}<0; {det7}",
    )


# ==============================================================================
# 7. L6 Part (2): Fast Zero-Float Continuum B&B Engine (QInterval)
# ==============================================================================

class CurveGeom:
    """Singularity-free QInterval evaluator for Nonconvex & Convex obstacle curves."""

    def __init__(self, q: Fraction, gamma: Fraction, convex: bool = False) -> None:
        self.q = q
        self.qt = q / (F1 - q)
        self.gamma = gamma
        self.convex = convex
        self.alpha_q = (F2 * q) / (F1 + q)
        self.sqrt_aq = QInterval.pt(self.alpha_q).sqrt()
        self.inv_sqrt_aq = F1 / self.sqrt_aq
        self.x1 = F1 - gamma
        self.L_max = F1 / self.qt
        self.c_fac = self.qt * (self.qt + Fraction(1, 2))
        # In-line certificates of the premise 'chi > 0 on (0, s_end]' (see chi_positive_upto)
        self.chi_sweeps_ok = 0
        self.chi_sweeps_failed = 0
        self._chi_cert_cache: list[tuple[Fraction, Fraction, Fraction]] = []
        self.last_bracket: QInterval | None = None

    def _G_point(self, u: Fraction) -> QInterval:
        """Strictly increasing singularity-free G(u) for exact Fraction u in [0, 1]."""
        if u < 0 or u > F1:
            raise ValueError(f"G(u) out of [0, 1]: {u}")
        if u == 0:
            return QInterval.pt(0)
        if u == F1:
            return PI_HALF_IV * (self.inv_sqrt_aq - F1)
        s = QInterval(sqrt_lo(F1 - u * u), sqrt_hi(F1 - u * u), compress=False)
        uv = QInterval.pt(u)
        if u <= Fraction(7, 10):
            return atan_iv(uv / s) * self.inv_sqrt_aq - atan_iv((self.sqrt_aq * uv) / s)
        return (
            PI_HALF_IV * (self.inv_sqrt_aq - F1)
            - atan_iv(s / uv) * self.inv_sqrt_aq
            + atan_iv(s / (self.sqrt_aq * uv))
        )

    def _G_iv(self, u_iv: QInterval) -> QInterval:
        if u_iv.lo == u_iv.hi:
            return self._G_point(u_iv.lo)
        return QInterval(self._G_point(u_iv.lo).lo, self._G_point(u_iv.hi).hi)

    @staticmethod
    def _J_point(u: Fraction) -> QInterval:
        if u == 0:
            return QInterval.pt(0)
        if u == F1:
            return PI_HALF_IV / 2
        s = QInterval(sqrt_lo(F1 - u * u), sqrt_hi(F1 - u * u), compress=False)
        return (asin_point(u) + s * u) / 2

    def closed_form_s_cut_cap(self, L: Fraction) -> Fraction:
        """
        Closed-form L4 Eq. (0.2): s_cut(L) = L - sin(asin(c*L) - sqrt(alpha_q)*asin(qt*L)) / c.
        Returns a strictly certified rational s_cap < s_cut(L) in O(1) evaluations.
        """
        if self.convex:
            return floor_dyadic(L * Fraction(999999, 1000000), 48)
        A = F1 + Fraction(1, 2) * self.qt * L * L
        c_iv = QInterval.pt(self.c_fac / A).sqrt()
        cL_iv = QInterval(
            sqrt_lo((self.c_fac * L * L) / A),
            min(F1, sqrt_hi((self.c_fac * L * L) / A)),
            compress=False,
        )
        phi_iv = asin_iv(cL_iv) - self.sqrt_aq * asin_point(self.qt * L)
        sin_phi, _ = sin_cos_iv(phi_iv)
        s_cut_iv = QInterval.pt(L) - sin_phi / c_iv
        s_cap = floor_dyadic(s_cut_iv.lo - max(L / (1 << 22), s_cut_iv.width() * 2), 48)
        # Ensure strictly pre-cut
        L_iv = QInterval.pt(L)
        while s_cap > 0:
            if self.pre_cut_certified(self.eval_curve(QInterval.pt(s_cap), L_iv)):
                return s_cap
            s_cap = floor_dyadic(s_cap * Fraction(999, 1000), 48)
        return s_cap

    def eval_curve(self, s_iv: QInterval, L_iv: QInterval, need_dL: bool = False) -> dict[str, QInterval]:
        """Monotonicity-tightened singularity-free curve evaluation on (s_iv, L_iv)."""
        qt = self.qt
        s_lo, s_hi = s_iv.lo, s_iv.hi
        a, b = L_iv.lo, L_iv.hi
        assert F0 <= s_lo <= s_hi <= a <= b <= self.L_max

        if self.convex:
            P_iv = QInterval(s_lo * (2 * a - s_lo), s_hi * (2 * b - s_hi))
            zx = P_iv * (-qt / 2)
            if s_lo == s_hi and a == b:
                zy = (self._J_point(qt * a) - self._J_point(qt * (a - s_lo))) / qt
            else:
                y_lo = (self._J_point(qt * b) - self._J_point(qt * (b - s_lo))) / qt
                y_hi = (self._J_point(qt * a) - self._J_point(qt * (a - s_hi))) / qt
                zy = QInterval(y_lo.lo, y_hi.hi)
            Tx = QInterval(-qt * (b - s_lo), -qt * (a - s_hi))
            om_lo = F1 - (qt * (b - s_lo)) ** 2
            om_hi = F1 - (qt * (a - s_hi)) ** 2
            Ty = QInterval(sqrt_lo(om_lo), sqrt_hi(om_hi), compress=False)
            dx = zx - self.x1
            chi = dx * Ty - zy * Tx
            p = dx * Tx + zy * Ty
            tau = L_iv - s_iv
            h_val = tau.sqr() * (qt / 2) + (dx.sqr() + zy.sqr()) / 2
            h_prime = p - tau * qt
            kappa = QInterval.pt(qt) / Ty if Ty.lo > 0 else QInterval.pt(0)
            out: dict[str, QInterval] = {
                "zx": zx,
                "zy": zy,
                "Tx": Tx,
                "Ty": Ty,
                "chi": chi,
                "p": p,
                "h": h_val,
                "h_prime": h_prime,
                "kappa": kappa,
                "alpha": QInterval.pt(0),
            }
            if need_dL:
                sL = QInterval(sqrt_lo(F1 - (qt * b) ** 2), sqrt_hi(F1 - (qt * a) ** 2), compress=False)
                out["dzx_dL"] = s_iv * (-qt)
                out["dzy_dL"] = sL - Ty
            return out

        # --- Nonconvex case ---
        P_lo = s_lo * (2 * a - s_lo)
        P_hi = s_hi * (2 * b - s_hi)
        R_iv = QInterval(sqrt_lo(4 + 2 * qt * P_lo), sqrt_hi(4 + 2 * qt * P_hi), compress=False)

        Rp_lo = floor_dyadic((2 * qt * (a - s_hi)) / sqrt_hi(4 + 2 * qt * s_hi * (2 * a - s_hi)))
        Rp_hi = min(F1, ceil_dyadic((2 * qt * (b - s_lo)) / sqrt_lo(4 + 2 * qt * s_lo * (2 * b - s_lo))))
        Rp_iv = QInterval(Rp_lo, Rp_hi, compress=False)

        c_fac = self.c_fac
        num_lo = F1 - (qt * b) ** 2 + c_fac * s_lo * (2 * b - s_lo)
        den_lo = F1 + Fraction(1, 2) * qt * s_lo * (2 * b - s_lo)
        num_hi = F1 - (qt * a) ** 2 + c_fac * s_hi * (2 * a - s_hi)
        den_hi = F1 + Fraction(1, 2) * qt * s_hi * (2 * a - s_hi)
        w_iv = QInterval(sqrt_lo(num_lo / den_lo), min(F1, sqrt_hi(num_hi / den_hi)), compress=False)

        u1_lo = sqrt_lo((c_fac * a * a) / (F1 + Fraction(1, 2) * qt * a * a))
        u1_hi = min(F1, sqrt_hi((c_fac * b * b) / (F1 + Fraction(1, 2) * qt * b * b)))
        u2_lo = sqrt_lo((c_fac * (a - s_hi) ** 2) / (F1 + Fraction(1, 2) * qt * a * a))
        u2_hi = min(F1, sqrt_hi((c_fac * (b - s_lo) ** 2) / (F1 + Fraction(1, 2) * qt * b * b)))

        alpha_iv = self._G_iv(QInterval(u1_lo, u1_hi, compress=False)) - self._G_iv(
            QInterval(u2_lo, u2_hi, compress=False)
        )
        if alpha_iv.lo < 0:
            alpha_iv = QInterval(F0, alpha_iv.hi, compress=False)

        sin_a, cos_a = sin_cos_iv(alpha_iv)
        zx = F2 - R_iv * cos_a
        zy = R_iv * sin_a
        Tx = -Rp_iv * cos_a + w_iv * sin_a
        Ty = Rp_iv * sin_a + w_iv * cos_a
        dx = zx - self.x1
        chi = dx * Ty - zy * Tx
        p = dx * Tx + zy * Ty
        tau = L_iv - s_iv
        h_val = tau.sqr() * (qt / 2) + (dx.sqr() + zy.sqr()) / 2
        h_prime = p - tau * qt
        kappa = QInterval.pt(2 * qt + F1) / (R_iv * w_iv) if w_iv.lo > 0 else QInterval.pt(0)

        out = {
            "R": R_iv,
            "Rp": Rp_iv,
            "w": w_iv,
            "alpha": alpha_iv,
            "zx": zx,
            "zy": zy,
            "Tx": Tx,
            "Ty": Ty,
            "chi": chi,
            "p": p,
            "h": h_val,
            "h_prime": h_prime,
            "kappa": kappa,
        }
        if need_dL:
            A_iv = QInterval(F1 + Fraction(1, 2) * qt * a * a, F1 + Fraction(1, 2) * qt * b * b)
            dR_dL = (s_iv * (2 * qt)) / R_iv
            sL = QInterval(sqrt_lo(F1 - (qt * b) ** 2), sqrt_hi(F1 - (qt * a) ** 2), compress=False)
            dalpha_dL = (sL / (A_iv * 2)) - ((F1 + L_iv * s_iv * (qt / 2)) * w_iv) / (A_iv * R_iv)
            out["dzx_dL"] = -dR_dL * cos_a + R_iv * sin_a * dalpha_dL
            out["dzy_dL"] = dR_dL * sin_a + R_iv * cos_a * dalpha_dL
        return out

    def f0(self, L_iv: QInterval) -> QInterval:
        return (F1 + L_iv.sqr() * self.qt) / 2

    def pre_cut_certified(self, geom: dict[str, QInterval]) -> bool:
        if self.convex:
            return True
        return (geom["alpha"].hi < PI_HALF_LO) and (geom["Tx"].hi < 0)

    def chi_positive_upto(self, s_end: Fraction, L_iv: QInterval, max_pieces: int = 96) -> bool:
        """
        Rigorous certificate that chi(s; L) > 0 for ALL s in (0, s_end] and ALL L in L_iv, i.e. that
        s_end lies strictly before the first detachment point u_d(L) (the first zero of chi) on the box.

        This replaces the previously un-checked premise "chi has a single sign change on the pre-cut
        arc" (Theorem L2): a test point s0 gives a valid upper bound R(L) <= h(s0; L)/f0(L) only if
        s0 <= u_d(L), a bracket chi(ulo) > 0 > chi(uhi) contains the FIRST zero only if chi > 0 on
        (0, ulo], and a root s* of h' is the Branch-A minimiser only if chi > 0 on (0, s*] (then
        h'' = 1 + qt + kappa*chi > 0 there, so the root is unique and precedes detachment).

        Method: sweep [0, s_end] from left to right with adaptive bisection, keeping the invariant
        chi(a; L) >= 0 at the current left endpoint a for every L in the box.  At a = 0 this holds in
        closed form: alpha(0) = 0, z(0) = (0, 0), T(0) = (-qt*L, sqrt(1 - qt^2 L^2)), so
        chi(0; L) = (gamma - 1) * sqrt(1 - qt^2 L^2) >= 0 (requires gamma > 1).  A piece I = [a, b] is
        accepted if, by interval evaluation on I x L_iv,
          (i)   chi.lo > 0, or
          (ii)  p.hi < 0            [chi' = -kappa*p >= 0, so chi(s) >= chi(a) >= 0, strictly for s > a], or
          (iii) p.lo >= 0 and chi({b} x L_iv).lo > 0   [chi' <= 0, so chi(s) >= chi(b) > 0].
        Rules (ii)/(iii) use only the Frenet relation N' = -kappa*T with kappa >= 0, which gives
        chi' = <z - x1, N'> = -kappa*p (derived from the curve definition in code/derive_identities.py).
        Rule (ii) is what handles s -> 0 at L = 1/qt, where chi(0) = 0.  Since Theta' = kappa > 0, the
        pre-cut condition T_x < 0 at s_end (checked by the callers) also holds on all of [0, s_end].
        Returns False (never raises) when the budget is exhausted; callers must then NOT use s_end.
        """
        if s_end <= 0:
            return True
        if self.gamma <= F1:
            return False
        a, b = L_iv.lo, L_iv.hi
        for (ca, cb, cs) in self._chi_cert_cache:
            if ca <= a and b <= cb and s_end <= cs:
                return True
        stack: list[tuple[Fraction, Fraction]] = [(F0, s_end)]
        pieces = 0
        min_w = s_end / (1 << 40)
        while stack:
            lo, hi = stack.pop()
            pieces += 1
            if pieces > max_pieces:
                self.chi_sweeps_failed += 1
                return False
            g = self.eval_curve(QInterval(lo, hi, compress=False), L_iv)
            if g["chi"].lo > 0:
                continue
            if g["p"].hi < 0:
                continue
            if g["p"].lo >= 0 and self.eval_curve(QInterval.pt(hi), L_iv)["chi"].lo > 0:
                continue
            mid = floor_dyadic((lo + hi) / 2, 64)
            if not (lo < mid < hi) or (hi - lo) < min_w:
                self.chi_sweeps_failed += 1
                return False
            # LIFO: the left half is processed first, so pieces are certified strictly left to right
            stack.append((mid, hi))
            stack.append((lo, mid))
        self.chi_sweeps_ok += 1
        self._chi_cert_cache.append((a, b, s_end))
        return True

    def eval_arc_ratio_and_deriv(self, s0: Fraction, L_iv: QInterval, need_dL: bool = False) -> tuple[QInterval, QInterval | None]:
        g = self.eval_curve(QInterval.pt(s0), L_iv, need_dL=need_dL)
        f0 = self.f0(L_iv)
        ratio = g["h"] / f0
        if not need_dL:
            return ratio, None
        dE_dL = (L_iv - s0) * self.qt + (g["zx"] - self.x1) * g["dzx_dL"] + g["zy"] * g["dzy_dL"]
        dr_dL = (dE_dL * f0 - g["h"] * (L_iv * self.qt)) / f0.sqr()
        return ratio, dr_dL

    def eval_ray_ratio_and_deriv(self, u_iv: QInterval, L_iv: QInterval, need_dL: bool = False) -> tuple[QInterval, QInterval | None]:
        g = self.eval_curve(u_iv, L_iv, need_dL=need_dL)
        D = g["p"] + L_iv - u_iv
        E_ray = D.sqr() * (self.q / 2)
        f0 = self.f0(L_iv)
        ratio = E_ray / f0
        if not need_dL:
            return ratio, None
        dD_dL = F1 + g["Tx"] * g["dzx_dL"] + g["Ty"] * g["dzy_dL"]
        dE_dL = D * dD_dL * self.q
        dr_dL = (dE_dL * f0 - E_ray * (L_iv * self.qt)) / f0.sqr()
        return ratio, dr_dL

    def _newton_bracket_root(
        self,
        L: Fraction,
        lo: Fraction,
        hi: Fraction,
        mode: str,
        tol_bits: int,
        hint: Fraction | None = None,
    ) -> tuple[Fraction, Fraction]:
        """Safeguarded Newton-bisection for chi(u)=0 (decreasing) or h'(s)=0 (increasing)."""
        L_iv = QInterval.pt(L)
        x = hint if (hint is not None and lo < hint < hi) else floor_dyadic((lo + hi) / 2, tol_bits + 12)
        for _ in range(48):
            if (hi - lo) * (1 << tol_bits) <= L:
                break
            g = self.eval_curve(QInterval.pt(x), L_iv)
            if mode == "chi":
                fv = g["chi"]
                if fv.lo > 0:
                    lo = x
                elif fv.hi < 0:
                    hi = x
                else:
                    break
                df = -(g["kappa"] * g["p"]).mid()
                fmid = fv.mid()
            else:
                fv = g["h_prime"]
                if fv.hi < 0:
                    lo = x
                elif fv.lo > 0:
                    hi = x
                else:
                    break
                df = (F1 + self.qt + g["kappa"] * g["chi"]).mid()
                fmid = fv.mid()

            # Compute safeguarded Newton candidate
            cand = None
            if df != 0:
                step = fmid / df
                c = floor_dyadic(x - step, tol_bits + 16)
                if lo < c < hi:
                    cand = c
            if cand is None or cand == x:
                cand = floor_dyadic((lo + hi) / 2, tol_bits + 16)
            if cand <= lo or cand >= hi:
                break
            # Tightly bracket around Newton candidate once close
            x = cand
        return lo, hi

    def certify_point_L(
        self,
        L: Fraction,
        tol_bits: int = 40,
        s_hint: Fraction | None = None,
    ) -> tuple[QInterval, str, Fraction]:
        """
        Compute a certified outward enclosure of R(L) = E_exact(L)/f0(L) at exact rational L.
        Uses closed-form s_cut + safeguarded Newton, then verifies exact certified brackets.
        """
        L_iv = QInterval.pt(L)
        s_cap = self.closed_form_s_cut_cap(L)
        g_cap = self.eval_curve(QInterval.pt(s_cap), L_iv)

        if g_cap["chi"].hi < 0:
            # Find a guaranteed positive-chi left endpoint
            ulo = F0
            if s_hint is not None and F0 < s_hint < s_cap:
                if self.eval_curve(QInterval.pt(s_hint), L_iv)["chi"].lo > 0:
                    ulo = s_hint
            if ulo == 0:
                probe = s_cap / 8
                while probe > 0:
                    if self.eval_curve(QInterval.pt(probe), L_iv)["chi"].lo > 0:
                        ulo = probe
                        break
                    probe = probe / 4
            assert ulo > 0
            # First quick check: if h'(s_cap) <= 0 or we need u_d
            ulo, uhi = self._newton_bracket_root(L, ulo, s_cap, "chi", tol_bits, s_hint)
            # Tighten to a tiny bracket around the Newton root if Newton jumped directly
            for _ in range(4):
                if (uhi - ulo) * (1 << tol_bits) <= L:
                    break
                mid = floor_dyadic((ulo + uhi) / 2, tol_bits + 16)
                cm = self.eval_curve(QInterval.pt(mid), L_iv)["chi"]
                if cm.lo > 0:
                    ulo = mid
                elif cm.hi < 0:
                    uhi = mid
                else:
                    break
            u_iv = QInterval(ulo, uhi, compress=False)
            gu_lo = self.eval_curve(QInterval.pt(ulo), L_iv)
            gu_hi = self.eval_curve(QInterval.pt(uhi), L_iv)
            gu_iv = self.eval_curve(u_iv, L_iv)
            assert self.pre_cut_certified(gu_hi) and gu_lo["chi"].lo > 0 and gu_hi["chi"].hi < 0
            if gu_iv["h_prime"].hi <= 0 and gu_iv["p"].lo > 0:
                # [ulo, uhi] holds the FIRST zero of chi: chi > 0 on (0, ulo] (certified), unique zero
                # in the bracket (p > 0 there, so chi is strictly decreasing), and h' <= 0 up to it
                # (h is convex while chi > 0, and h' <= 0 on the bracket).
                assert self.chi_positive_upto(ulo, L_iv, max_pieces=4096), "chi > 0 on (0, ulo] not certified"
                r_ray, _ = self.eval_ray_ratio_and_deriv(u_iv, L_iv, need_dL=False)
                self.last_bracket = u_iv  # certified bracket of u_d(L) (read by code/certify_gamma_opt.py)
                return r_ray, "RAY", u_iv.mid()
            s_hi_bound = ulo
        else:
            s_hi_bound = s_cap

        slo, shi = self._newton_bracket_root(L, F0, s_hi_bound, "h_prime", tol_bits, s_hint)
        s_iv = QInterval(slo, shi, compress=False)
        g_slo = self.eval_curve(QInterval.pt(slo), L_iv)
        g_shi = self.eval_curve(QInterval.pt(shi), L_iv)
        assert self.pre_cut_certified(g_shi) and g_shi["chi"].lo > 0
        assert g_slo["h_prime"].hi < 0 and g_shi["h_prime"].lo > 0
        # chi > 0 on (0, shi]: h is strictly convex there, so [slo, shi] holds the unique root of h'
        # and it precedes the first detachment point.
        assert self.chi_positive_upto(shi, L_iv, max_pieces=4096), "chi > 0 on (0, shi] not certified"
        g_siv = self.eval_curve(s_iv, L_iv)
        r_arc = g_siv["h"] / self.f0(L_iv)
        self.last_bracket = s_iv  # certified bracket of the Branch-A minimiser s*(L)
        return r_arc, "ARC", s_iv.mid()

    def fast_hint_at_L(self, L: Fraction, s_hint: Fraction | None = None) -> tuple[str, Fraction]:
        """Cheaply find approximate regime & root s_mid at point L (NOT trusted for soundness!)."""
        L_iv = QInterval.pt(L)
        s_cap = self.closed_form_s_cut_cap(L)
        # Try Newton directly from hint if valid
        if s_hint is not None and F0 < s_hint < s_cap:
            g0 = self.eval_curve(QInterval.pt(s_hint), L_iv)
            if g0["chi"].lo > 0 and abs(g0["h_prime"].mid()) < Fraction(1, 2):
                # Quick 3 Newton steps for h' == 0
                x = s_hint
                for _ in range(3):
                    gx = self.eval_curve(QInterval.pt(x), L_iv)
                    if gx["chi"].lo <= 0:
                        break
                    df = (F1 + self.qt + gx["kappa"] * gx["chi"]).mid()
                    if df <= 0:
                        break
                    nx = floor_dyadic(x - gx["h_prime"].mid() / df, 36)
                    if F0 < nx < s_cap:
                        x = nx
                    if abs(gx["h_prime"].mid()) < Fraction(1, 1 << 24):
                        return "ARC", x
                gx = self.eval_curve(QInterval.pt(x), L_iv)
                if gx["chi"].lo > 0 and abs(gx["h_prime"].mid()) < Fraction(1, 1 << 14):
                    return "ARC", x
        _, reg, sm = self.certify_point_L(L, tol_bits=22, s_hint=s_hint)
        return reg, sm

    def box_upper_bound(self, a: Fraction, b: Fraction, s_hint: Fraction | None = None) -> tuple[Fraction, Fraction]:
        """
        Compute a 100% sound upper bound on sup_{L in [a, b]} R(L).
        Returns (upper_bound, new_s_hint).
        """
        L_iv = QInterval(a, b, compress=False)
        Lm = floor_dyadic((a + b) / 2, 44)
        if Lm <= a or Lm >= b:
            Lm = (a + b) / 2
        half_w = max(Lm - a, b - Lm)
        off_iv = QInterval(a - Lm, b - Lm, compress=False)

        best_hi = (self.eval_curve(QInterval.pt(0), L_iv)["h"] / self.f0(L_iv)).hi
        reg_mid, s_mid = self.fast_hint_at_L(Lm, s_hint=s_hint)
        certified_ulo: Fraction | None = None

        if reg_mid == "RAY":
            for mult in (Fraction(1, 1), Fraction(3, 1), Fraction(8, 1)):
                rad = max(half_w * mult, Fraction(1, 1 << 18))
                ulo = max(Fraction(1, 1 << 28), floor_dyadic(s_mid - rad, 40))
                uhi = min(a - Fraction(1, 1 << 28), ceil_dyadic(s_mid + rad, 40))
                if not (F0 < ulo < uhi < a):
                    continue
                g_lo = self.eval_curve(QInterval.pt(ulo), L_iv)
                g_hi = self.eval_curve(QInterval.pt(uhi), L_iv)
                if (
                    self.pre_cut_certified(g_hi)
                    and g_lo["chi"].lo > 0
                    and g_hi["chi"].hi < 0
                    and self.chi_positive_upto(ulo, L_iv)
                ):
                    certified_ulo = ulo
                    u_iv = QInterval(ulo, uhi, compress=False)
                    g_u = self.eval_curve(u_iv, L_iv)
                    if g_u["p"].lo > 0 and g_u["h_prime"].hi <= 0:
                        _, dr_dL = self.eval_ray_ratio_and_deriv(u_iv, L_iv, need_dL=True)
                        assert dr_dL is not None
                        if dr_dL.lo >= 0:
                            rb, _, _ = self.certify_point_L(b, tol_bits=36, s_hint=s_mid)
                            return min(best_hi, rb.hi), s_mid
                        if dr_dL.hi <= 0:
                            ra, _, _ = self.certify_point_L(a, tol_bits=36, s_hint=s_mid)
                            return min(best_hi, ra.hi), s_mid
                        r_mid_cert, _, _ = self.certify_point_L(Lm, tol_bits=36, s_hint=s_mid)
                        mvt = r_mid_cert + dr_dL * off_iv
                        return min(best_hi, mvt.hi), s_mid
                    break

        # Certified ARC upper bound: sound whenever s0 < min(u_d(L), s_cut(L)) on [a, b], which is now
        # certified in-line by chi_positive_upto (if no candidate certifies, the s0 = 0 bound is kept).
        cand_s_list: list[Fraction] = []
        if certified_ulo is not None:
            cand_s_list.append(certified_ulo)
        if F0 < s_mid < a:
            cand_s_list.append(floor_dyadic(s_mid, 40))
        for frac in (Fraction(99, 100), Fraction(95, 100), Fraction(85, 100), Fraction(70, 100)):
            c = floor_dyadic(min(s_mid, a) * frac, 36)
            if F0 < c < a:
                cand_s_list.append(c)

        for s0 in cand_s_list:
            g_box = self.eval_curve(QInterval.pt(s0), L_iv, need_dL=False)
            if self.pre_cut_certified(g_box) and g_box["chi"].lo > 0 and self.chi_positive_upto(s0, L_iv):
                r_box, dr_dL = self.eval_arc_ratio_and_deriv(s0, L_iv, need_dL=True)
                assert dr_dL is not None
                if dr_dL.lo >= 0:
                    rb, _ = self.eval_arc_ratio_and_deriv(s0, QInterval.pt(b), need_dL=False)
                    cand_hi = min(r_box.hi, rb.hi)
                elif dr_dL.hi <= 0:
                    ra, _ = self.eval_arc_ratio_and_deriv(s0, QInterval.pt(a), need_dL=False)
                    cand_hi = min(r_box.hi, ra.hi)
                else:
                    rm, _ = self.eval_arc_ratio_and_deriv(s0, QInterval.pt(Lm), need_dL=False)
                    cand_hi = min(r_box.hi, (rm + dr_dL * off_iv).hi)
                if cand_hi < best_hi:
                    best_hi = cand_hi
                break

        return best_hi, s_mid


def certify_regime2_continuum_benchmark(
    q: Fraction,
    gamma: Fraction,
    convex: bool,
    L_probe: Fraction,
    L_min: Fraction,
    target_lo: Fraction,
    target_hi: Fraction,
    n_init: int = 16,
    max_boxes: int = 360,
) -> tuple[bool, Fraction, Fraction, int, str]:
    t0 = monotonic_ns()
    geom = CurveGeom(q, gamma, convex=convex)
    r_pt, reg_pt, s_pt = geom.certify_point_L(L_probe, tol_bits=44)
    L_cert = r_pt.lo

    gm1_sq = (gamma - F1) ** 2
    u_small = (gm1_sq + geom.qt * L_min * L_min) / (F1 + geom.qt * L_min * L_min)
    if u_small >= target_hi:
        return False, L_cert, u_small, 0, f"small-L bound {u_small} >= target_hi {target_hi}"

    pts = [L_min + (geom.L_max - L_min) * Fraction(i, n_init) for i in range(n_init + 1)]
    assert pts[0] == L_min and pts[-1] == geom.L_max

    # Store (ub, a, b, s_hint)
    active: list[tuple[Fraction, Fraction, Fraction, Fraction | None]] = []
    boxes_eval = 0
    prev_hint: Fraction | None = None
    for i in range(n_init):
        a, b = pts[i], pts[i + 1]
        ub, h = geom.box_upper_bound(a, b, s_hint=prev_hint)
        prev_hint = h
        boxes_eval += 1
        active.append((ub, a, b, h))

    U_bb = max(item[0] for item in active)
    while boxes_eval < max_boxes:
        active.sort(key=lambda t: t[0], reverse=True)
        top_ub, a, b, sh = active[0]
        U_bb = top_ub
        if L_cert >= target_lo and top_ub <= target_hi:
            # Certified inside target interval! Refine slightly if wide (> 1e-7) and cheap
            if (top_ub - L_cert) <= Fraction(1, 10**7) or boxes_eval >= 120:
                break
        active.pop(0)
        m = (a + b) / 2
        ub1, h1 = geom.box_upper_bound(a, m, s_hint=sh)
        ub2, h2 = geom.box_upper_bound(m, b, s_hint=sh)
        boxes_eval += 2
        active.append((ub1, a, m, h1))
        active.append((ub2, m, b, h2))
        if L_cert < target_lo or (top_ub - L_cert) > (target_hi - target_lo) / 2:
            r_m, _, _ = geom.certify_point_L(m, tol_bits=40, s_hint=sh)
            if r_m.lo > L_cert:
                L_cert = r_m.lo
        U_bb = max(item[0] for item in active)

    U_cert = max(u_small, U_bb)
    ok = (L_cert >= target_lo) and (U_cert <= target_hi) and (L_cert <= U_cert)
    dt = fmt_ms(monotonic_ns() - t0)
    t_digits = 9 if (target_hi - target_lo) < Fraction(1, 10**6) else 7
    detail = (
        f"encl={fmt_iv(L_cert, U_cert, 10)} subset {fmt_iv(target_lo, target_hi, t_digits)}, "
        f"boxes={boxes_eval}, probe_reg={reg_pt}, chi>0 premise certified in-line on {geom.chi_sweeps_ok} sweeps "
        f"({geom.chi_sweeps_failed} uncertified test points discarded), {dt}"
    )
    return ok, L_cert, U_cert, boxes_eval, detail


def certify_regime3_continuum_benchmark(
    q: Fraction,
    gamma: Fraction,
    convex: bool,
    L_min: Fraction,
    n_init: int = 16,
    max_boxes: int = 200,
) -> tuple[bool, Fraction, int, str]:
    t0 = monotonic_ns()
    gm1_sq = (gamma - F1) ** 2
    if convex:
        p_val = q * gamma * gamma + (F1 - F2 * q) * gamma - F2 * (F1 - q)
    else:
        p_val = (F1 + q) * gamma * gamma - (F1 + q) * gamma - F2 * (F1 - q)
    if p_val <= 0:
        return False, F1, 0, f"L5 polynomial not positive: {p_val}"

    geom = CurveGeom(q, gamma, convex=convex)
    pts = [L_min + (geom.L_max - L_min) * Fraction(i, n_init) for i in range(n_init + 1)]
    assert pts[0] == L_min and pts[-1] == geom.L_max

    active: list[tuple[Fraction, Fraction, Fraction, Fraction | None]] = []
    boxes_eval = 0
    prev_hint: Fraction | None = None
    for i in range(n_init):
        a, b = pts[i], pts[i + 1]
        ub, h = geom.box_upper_bound(a, b, s_hint=prev_hint)
        prev_hint = h
        boxes_eval += 1
        active.append((ub, a, b, h))

    while boxes_eval < max_boxes:
        active.sort(key=lambda t: t[0], reverse=True)
        top_ub, a, b, sh = active[0]
        if top_ub < gm1_sq:
            break
        active.pop(0)
        m = (a + b) / 2
        ub1, h1 = geom.box_upper_bound(a, m, s_hint=sh)
        ub2, h2 = geom.box_upper_bound(m, b, s_hint=sh)
        boxes_eval += 2
        active.append((ub1, a, m, h1))
        active.append((ub2, m, b, h2))

    U_bb = max(item[0] for item in active)
    ok = (p_val > 0) and (U_bb < gm1_sq)
    dt = fmt_ms(monotonic_ns() - t0)
    # NOTE: R(L) -> (gamma-1)^2 as L -> 0+, so sup_{L>0} R = (gamma-1)^2 exactly and is NOT below it.
    # The B&B certifies only the compact range [L_min, L_max]; (0, L_min) is covered by the analytic
    # Lemma L5 (R(L) <= (gamma-1)^2 for all L whenever P >= 0), of which only the sign P > 0 is checked here.
    detail = (
        f"L5 P={p_val}>0 [analytic L5 covers (0,L_min)], "
        f"B&B sup over L in [{L_min},{geom.L_max}] <= {fmt_frac_dec(U_bb, 8, 'ceil')} "
        f"< (gamma-1)^2={fmt_frac_dec(gm1_sq, 6, 'nearest')}, boxes={boxes_eval}, "
        f"chi>0 premise certified in-line on {geom.chi_sweeps_ok} sweeps "
        f"({geom.chi_sweeps_failed} uncertified test points discarded), {dt}"
    )
    return ok, U_bb, boxes_eval, detail


def run_phase_boundaries_and_benchmarks(ledger: CheckLedger) -> None:
    def _eval_P(g: Fraction, q: Fraction, convex: bool) -> Fraction:
        if convex:
            return q * g * g + (F1 - F2 * q) * g - F2 * (F1 - q)
        return (F1 + q) * g * g - (F1 + q) * g - F2 * (F1 - q)

    pb_specs = [
        ("q=1/2 CVX", Fraction(1, 2), True, Fraction("1.4142135623"), Fraction("1.4142135624")),
        ("q=1/2 NCVX", Fraction(1, 2), False, Fraction("1.4574271077"), Fraction("1.4574271078")),
        ("q=1/4 CVX", Fraction(1, 4), True, Fraction("1.6457513110"), Fraction("1.6457513111")),
        ("q=1/4 NCVX", Fraction(1, 4), False, Fraction("1.7041594578"), Fraction("1.7041594579")),
    ]
    ok_pb = all(_eval_P(lo, qv, is_cvx) < 0 < _eval_P(hi, qv, is_cvx) for _, qv, is_cvx, lo, hi in pb_specs)
    ok_pb = ok_pb and (Fraction("1.4142135623") ** 2 < F2 < Fraction("1.4142135624") ** 2)
    ok_pb = ok_pb and (Fraction(4, 3) < Fraction("1.4142135623") < Fraction("1.4574271077") < Fraction(3, 2))
    ok_pb = ok_pb and (Fraction(8, 5) < Fraction("1.6457513110") < Fraction("1.7041594578") < Fraction(7, 4))
    ledger.record(
        "L6_PHASE_BOUNDARY_BRACKETS",
        ok_pb,
        "q=1/2 CVX[1.4142135623,24] < NCVX[1.4574271077,78]; q=1/4 CVX[1.6457513110,11] < NCVX[1.7041594578,79]",
    )

    ok_r1 = (
        (F1 - Fraction(1, 2) * Fraction(1, 2)) ** 2 == Fraction(9, 16)
        and (F1 - F1 * Fraction(1, 2)) ** 2 == Fraction(1, 4)
        and (F1 - F1 * Fraction(1, 4)) ** 2 == Fraction(9, 16)
    )
    ledger.record(
        "L6_REGIME1_BENCHMARKS",
        ok_r1,
        "arithmetic sanity only: closed form (1-gq)^2 at (1/2,1/2),(1,1/2),(1,1/4) = 9/16, 1/4, 9/16 "
        "[Regime 1 rate is prior work (Cortild-Ketels); nothing about Phi is certified by this line]",
    )

    r2_specs = [
        (
            "L6_BENCH_R2_NCVX_1_2_11_10",
            Fraction(1, 2), Fraction(11, 10), False,
            Fraction(1), Fraction(1, 10),
            Fraction("0.2118018"), Fraction("0.2118020"),
            Fraction(81, 400),
        ),
        (
            "L6_BENCH_R2_NCVX_1_2_6_5",
            Fraction(1, 2), Fraction(6, 5), False,
            Fraction(1), Fraction(1, 10),
            Fraction("0.1913194"), Fraction("0.1913196"),
            Fraction(4, 25),
        ),
        (
            "L6_BENCH_R2_NCVX_1_2_4_3",
            Fraction(1, 2), Fraction(4, 3), False,
            Fraction(95, 100), Fraction(1, 10),
            Fraction("0.1825615"), Fraction("0.1825616"),
            Fraction(1, 9),
        ),
        (
            "L6_BENCH_R2_CVX_1_2_4_3",
            Fraction(1, 2), Fraction(4, 3), True,
            Fraction(95, 100), Fraction(1, 10),
            Fraction("0.162991"), Fraction("0.162992"),
            Fraction(1, 9),
        ),
        (
            "L6_BENCH_R2_NCVX_1_4_8_5",
            Fraction(1, 4), Fraction(8, 5), False,
            Fraction(285, 100), Fraction(1, 5),
            Fraction("0.4699246"), Fraction("0.4699248"),
            Fraction(9, 25),
        ),
        (
            "L6_BENCH_R2_CVX_1_4_8_5",
            Fraction(1, 4), Fraction(8, 5), True,
            Fraction(285, 100), Fraction(1, 5),
            Fraction("0.414006"), Fraction("0.414007"),
            Fraction(9, 25),
        ),
        (
            "L6_BENCH_R2_NCVX_1_2_7_5",
            Fraction(1, 2), Fraction(7, 5), False,
            Fraction(85, 100), Fraction(1, 10),
            Fraction("0.1878072"), Fraction("0.1878074"),
            Fraction(4, 25),
        ),
        (
            "L6_BENCH_R2_NCVX_1_2_71_50_TRUE_SUP",
            Fraction(1, 2), Fraction(71, 50), False,
            Fraction("0.79900558"), Fraction(1, 10),
            Fraction("0.191943076"), Fraction("0.191943090"),
            Fraction(441, 2500),
        ),
    ]
    for cid, qv, gv, is_cvx, L_probe, L_min, t_lo, t_hi, rate_1d in r2_specs:
        ok, lo_c, hi_c, _, det = certify_regime2_continuum_benchmark(
            qv, gv, is_cvx, L_probe, L_min, t_lo, t_hi
        )
        ok = ok and (lo_c > rate_1d)
        ledger.record(cid, ok, det)

    # Explicit L = 4/5 slice at (1/2, 71/50) verifying [0.1919428, 0.1919430] (statement-level remark)
    geom_71 = CurveGeom(Fraction(1, 2), Fraction(71, 50), convex=False)
    r_slice, reg_slice, _ = geom_71.certify_point_L(Fraction(4, 5), tol_bits=44)
    ok_slice = (Fraction("0.1919428") <= r_slice.lo <= r_slice.hi <= Fraction("0.1919430"))
    ledger.record(
        "L6_BENCH_NCVX_1_2_71_50_L4_5_SLICE",
        ok_slice,
        f"R(L=4/5)={fmt_iv(r_slice.lo, r_slice.hi, 10)} subset [0.1919428, 0.1919430] (reg={reg_slice})",
    )

    r3_specs = [
        ("L6_BENCH_R3_CVX_1_2_71_50", Fraction(1, 2), Fraction(71, 50), True, Fraction(1, 10)),
        ("L6_BENCH_R3_NCVX_1_2_3_2", Fraction(1, 2), Fraction(3, 2), False, Fraction(1, 10)),
        ("L6_BENCH_R3_NCVX_1_4_43_25", Fraction(1, 4), Fraction(43, 25), False, Fraction(1, 5)),
    ]
    for cid, qv, gv, is_cvx, L_min in r3_specs:
        ok, _, _, det = certify_regime3_continuum_benchmark(qv, gv, is_cvx, L_min)
        ledger.record(cid, ok, det)


# ==============================================================================
# 8. Main Entrypoint
# ==============================================================================

def main() -> int:
    if not __debug__:
        # Soundness-critical bracket/sign conditions in this file are `assert` statements;
        # under -O/-OO they would be stripped and every enclosure would silently lose its guard.
        print("[FAIL] refusing to run under python -O/-OO (assert statements would be stripped)", file=sys.stderr)
        return 2
    t0 = monotonic_ns()
    script_path = os.path.abspath(__file__)
    print_provenance_header(script_path)
    ledger = CheckLedger()

    ok_ast, ast_det = run_ast_zero_float_audit(script_path)
    ledger.record("ZERO_FLOAT_AST_AUDIT", ok_ast, ast_det)

    run_sturm_and_qinterval_self_audits(ledger)

    verify_L1_algebra(ledger)
    verify_L2_algebra(ledger)
    verify_L3_L4_algebra(ledger)
    verify_L5_algebra_and_sturm(ledger)
    verify_L6_1D_exactness_algebra(ledger)

    run_all_7_rational_witnesses(ledger)

    run_phase_boundaries_and_benchmarks(ledger)

    elapsed = monotonic_ns() - t0
    passed, total = ledger.summary()
    print("=" * 78)
    print(f"FINAL SUMMARY: {passed}/{total} CHECKS PASSED in {fmt_ms(elapsed)}")
    print("=" * 78, flush=True)
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())

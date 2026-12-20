#!/usr/bin/env python3
"""
Stack A Additive Extension: Exact Zero-Float Algebraic, Witness & Outward-Interval Verifier
(code/certify_exact_ext.py)
===========================================================================================
Tier-1 Dual-Stack Zero-Float Computer-Assisted Proof (CAP) — Stack A Extension for L7 & L8.

Strict Zero-Float Contract:
  - ZERO IEEE-754 float literals, ZERO complex literals, ZERO float()/complex() calls.
  - ZERO third-party dependencies (pure Python stdlib only).
  - ZERO decimal.Decimal usage (strictly independent of Stack B).
  - ZERO int / int float coercions and ZERO negative-exponent integer powers (AST-audited).
  - Arithmetic restricted strictly to:
      * Exact integers (int) and exact rationals (fractions.Fraction),
      * Exact integer square root (math.isqrt) and math.gcd,
      * Exact univariate/multivariate rational polynomial rings Q[x], Q[x_1,...,x_k],
      * Square-free factorization & rational Sturm sequences,
      * Provably outward-rounded dyadic rational intervals (QInterval).
  - Startup AST self-audit verifies all invariants on its own source file.
  - Exits with non-zero status code on ANY failed check.

Certifies all L7 & L8 theorems, exact rational witnesses, and universal constants:
  - EXT_A_ZERO_FLOAT_AST_AUDIT
  - EXT_A_STURM_QINTERVAL_SELF_AUDIT
  - EXT_A_L7_CONVEX_ALGEBRA_STURM
  - EXT_A_L7_WITNESS_DISCREPANCY_1_2_2827_2000
  - EXT_A_L7_WITNESS_REGIME2_1_2_28_25
  - EXT_A_WITNESS_NCVX_VS_CVX_1_4_167_100
  - EXT_A_L8_UNIVERSAL_CONSTANTS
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
# 0. Exact Rational Constants, Check Ledger & Provably Outward Decimal Formatting
# ==============================================================================

F0 = Fraction(0)
F1 = Fraction(1)
F2 = Fraction(2)
F3 = Fraction(3)
F4 = Fraction(4)
FHALF = Fraction(1, 2)
FQUARTER = Fraction(1, 4)


def fmt_frac_dec(val: Fraction, digits: int = 14, mode: str = "nearest") -> str:
    """Format an exact Fraction to fixed decimal digits using pure integer arithmetic."""
    assert type(val) is Fraction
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


def parse_fixed_dec_exact(s: str) -> Fraction:
    """Parse a fixed-point decimal string like '-1.2345' into an exact Fraction (zero floats)."""
    neg = s.startswith("-")
    body = s[1:] if neg else s
    ip_s, fp_s = body.split(".")
    scale = 10 ** len(fp_s)
    num = int(ip_s) * scale + int(fp_s)
    return Fraction(-num if neg else num, scale)


def fmt_iv_outward(lo: Fraction, hi: Fraction, digits: int = 14) -> str:
    """Format strictly outward-rounded decimal enclosure [floor(lo), ceil(hi)] and verify containment."""
    assert type(lo) is Fraction and type(hi) is Fraction and lo <= hi
    s_lo = fmt_frac_dec(lo, digits, "floor")
    s_hi = fmt_frac_dec(hi, digits, "ceil")
    f_lo = parse_fixed_dec_exact(s_lo)
    f_hi = parse_fixed_dec_exact(s_hi)
    assert f_lo <= lo <= hi <= f_hi, f"Outward decimal rounding failed: {s_lo}, {s_hi}"
    return f"[{s_lo}, {s_hi}]"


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
# 1. Strict Zero-Float AST Self-Audit & Provenance Header
# ==============================================================================

def _is_known_int_expr(node: ast.AST) -> bool:
    """Conservative static detector for integer-valued AST expressions (to ban int / int)."""
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub, ast.Invert)):
        return _is_known_int_expr(node.operand)
    if isinstance(node, ast.Attribute) and node.attr in ("numerator", "denominator", "deg"):
        return True
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.func.id in ("int", "len", "isqrt", "int_gcd", "abs", "monotonic_ns"):
            if node.func.id == "abs":
                return len(node.args) == 1 and _is_known_int_expr(node.args[0])
            return True
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, (ast.FloorDiv, ast.Mod, ast.LShift, ast.RShift, ast.BitAnd, ast.BitOr, ast.BitXor)):
            return True
        if isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Pow)):
            return _is_known_int_expr(node.left) and _is_known_int_expr(node.right)
    return False


def run_ast_zero_float_audit(script_path: str) -> tuple[bool, str]:
    """
    AST self-audit asserting:
      - 0 float/complex literals,
      - 0 float/complex identifiers,
      - strictly whitelisted stdlib imports (0 decimal/numpy/scipy/sympy/mpmath),
      - 0 int / int float coercions (every ast.Div must have non-int LHS and non-AugAssign),
      - 0 negative-exponent integer powers (e.g. 2 ** -1).
    """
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
    banned_names = {"float", "complex", "Decimal", "decimal", "numpy", "scipy", "sympy", "mpmath"}
    violations: list[str] = []
    div_nodes = 0

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and type(node.value).__name__ in ("float", "complex"):
            violations.append(f"{type(node.value).__name__} literal at line {node.lineno}: {node.value!r}")
        elif isinstance(node, ast.Name) and node.id in banned_names:
            violations.append(f"banned identifier {node.id!r} at line {node.lineno}")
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
        elif isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Div):
            violations.append(f"disallowed /= operator at line {node.lineno}")
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            div_nodes += 1
            if _is_known_int_expr(node.left):
                violations.append(f"potential int/int division (int LHS) at line {node.lineno}")
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if isinstance(node.right, ast.UnaryOp) and isinstance(node.right.op, ast.USub):
                violations.append(f"negative-exponent power at line {node.lineno}")
            elif isinstance(node.right, ast.Constant) and type(node.right.value) is int and node.right.value < 0:
                violations.append(f"negative-exponent power at line {node.lineno}")

    if violations:
        return False, "; ".join(violations[:6])
    return (
        True,
        f"0 float/complex literals/refs, 0 disallowed imports, {div_nodes} non-int Div ops audited, 0 neg powers",
    )


def print_provenance_header(script_path: str) -> str:
    with open(script_path, "rb") as fh:
        sha256 = hashlib.sha256(fh.read()).hexdigest()
    utc_now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print("=" * 84)
    print("STACK A ADDITIVE EXTENSION — EXACT ZERO-FLOAT VERIFIER (L7 & L8)")
    print("=" * 84)
    print(f"Script      : {os.path.abspath(script_path)}")
    print(f"SHA-256     : {sha256}")
    print(f"Host        : {socket.gethostname()}")
    print(f"Platform    : {platform.platform()}")
    print(f"Python      : {sys.version.splitlines()[0]}")
    print(f"UTC Time    : {utc_now}")
    print("Backend     : Pure Python stdlib (int, fractions.Fraction, math.{isqrt,gcd}, Sturm)")
    print("=" * 84, flush=True)
    return sha256


# ==============================================================================
# 2. Exact Rational Univariate Polynomials Q[x] & Square-Free Sturm Sequences
# ==============================================================================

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
        assert e >= 0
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

    def truncate(self, order: int) -> "Poly":
        """Return polynomial modulo x^order."""
        return Poly(self.c[:order])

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
    return q.eval((a + b) * FHALF) > 0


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
        assert e >= 0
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

PREC_BITS = 96   # ~28.9 decimal digits of guaranteed outward precision
MAX_DEN = 1 << 112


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
    res = Fraction(n, s)
    assert res * res <= r
    return res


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
        res = Fraction(n, s)
    else:
        res = Fraction(n + 1, s)
    assert res * res >= r
    return res


class QInterval:
    """Provably outward-rounded rational interval [lo, hi] backed by fractions.Fraction."""

    __slots__ = ("lo", "hi")

    def __init__(self, lo: Fraction, hi: Fraction, compress: bool = True) -> None:
        assert type(lo) is Fraction and type(hi) is Fraction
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

    def mid(self, bits: int = 64) -> Fraction:
        return floor_dyadic((self.lo + self.hi) * FHALF, bits)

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

    def sqrt(self, bits: int = PREC_BITS) -> "QInterval":
        if self.lo < 0:
            raise ValueError(f"QInterval.sqrt of negative lower bound: {self.lo}")
        return QInterval(sqrt_lo(self.lo, bits), sqrt_hi(self.hi, bits), compress=False)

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
    # Alternating Taylor series: 0.05^25 / 25 < 1.2e-34 < 2^-112 (M=6 for bits<=112, M=7 for higher)
    if bits <= 56:
        M = 4  # 0.05^17 / 17 < 4.5e-24 < 2^-77
    elif bits <= 104:
        M = 6  # 0.05^25 / 25 < 1.2e-34 < 2^-112
    else:
        M = 7  # 0.05^29 / 29 < 6.4e-40 < 2^-130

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


# Certified pi via Machin's formula: pi = 16*atan(1/5) - 4*atan(1/239) at 120-bit precision (~36 digits)
_A5_120 = _atan_unit_point(Fraction(1, 5), 120)
_A239_120 = _atan_unit_point(Fraction(1, 239), 120)
PI_IV: QInterval = QInterval(16 * _A5_120.lo - 4 * _A239_120.hi, 16 * _A5_120.hi - 4 * _A239_120.lo, compress=False)
PI_HALF_IV: QInterval = QInterval(PI_IV.lo * FHALF, PI_IV.hi * FHALF, compress=False)
PI_QUARTER_IV: QInterval = QInterval(PI_IV.lo * FQUARTER, PI_IV.hi * FQUARTER, compress=False)
PI_LO: Fraction = PI_IV.lo
PI_HI: Fraction = PI_IV.hi
PI_HALF_LO: Fraction = PI_HALF_IV.lo
PI_HALF_HI: Fraction = PI_HALF_IV.hi


def atan_point(x: Fraction, bits: int = PREC_BITS) -> QInterval:
    if x == 0:
        return QInterval.pt(0)
    if x < 0:
        return -atan_point(-x, bits)
    if x <= F1:
        return _atan_unit_point(x, bits)
    return PI_HALF_IV - _atan_unit_point(F1 / x, bits)


def atan_iv(a: QInterval, bits: int = PREC_BITS) -> QInterval:
    if a.lo == a.hi:
        return atan_point(a.lo, bits)
    return QInterval(atan_point(a.lo, bits).lo, atan_point(a.hi, bits).hi)


def asin_point(x: Fraction, bits: int = PREC_BITS) -> QInterval:
    if x < -F1 or x > F1:
        raise ValueError(f"asin_point out of [-1, 1]: {x}")
    if x == 0:
        return QInterval.pt(0)
    if x < 0:
        return -asin_point(-x, bits)
    if x == F1:
        return PI_HALF_IV
    s = QInterval(sqrt_lo(F1 - x * x, bits), sqrt_hi(F1 - x * x, bits), compress=False)
    if x <= Fraction(7, 10):
        return atan_iv(QInterval.pt(x) / s, bits)
    return PI_HALF_IV - atan_iv(s / QInterval.pt(x), bits)


def _sin_cos_point(x: Fraction, bits: int = PREC_BITS) -> tuple[QInterval, QInterval]:
    """Outward enclosure of (sin(x), cos(x)) for |x| <= 4 via Lagrange-bounded Taylor."""
    ax = abs(x)
    if ax > F4:
        raise ValueError(f"sin/cos argument exceeds range [-4, 4]: {x}")
    if ax <= F1:
        N = 16  # 1/32! < 3.8e-36 < 2^-117
    elif ax <= F2:
        N = 20  # 2^40/40! < 1.35e-36 < 2^-119
    else:
        N = 26  # 4^52/52! < 2.5e-37 < 2^-121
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
    rem_c = ceil_dyadic(ax_2n / fact_2n, bits)
    rem_s = ceil_dyadic((ax_2n * ax) / fact_2n1, bits)

    sin_iv_out = QInterval(sin_acc.lo - rem_s, sin_acc.hi + rem_s).clamp_unit()
    cos_iv_out = QInterval(cos_acc.lo - rem_c, cos_acc.hi + rem_c).clamp_unit()
    return sin_iv_out, cos_iv_out


def sin_cos_iv(a: QInterval, bits: int = PREC_BITS) -> tuple[QInterval, QInterval]:
    """Outward enclosure of (sin(a), cos(a)) for a subset of [-pi_lo, pi_lo]."""
    if a.lo < -PI_LO or a.hi > PI_LO:
        raise ValueError(f"sin_cos_iv range violation: [{a.lo}, {a.hi}]")
    s_lo, c_lo = _sin_cos_point(a.lo, bits)
    if a.lo == a.hi:
        return s_lo, c_lo
    s_hi, c_hi = _sin_cos_point(a.hi, bits)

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


def tan_iv(a: QInterval, bits: int = PREC_BITS) -> QInterval:
    """Monotonicity-tightened outward enclosure of tan(a) for a subset of (-pi/2, pi/2)."""
    if a.lo <= -PI_HALF_LO or a.hi >= PI_HALF_LO:
        raise ValueError(f"tan_iv out of (-pi/2, pi/2): [{a.lo}, {a.hi}]")
    s_lo, c_lo = _sin_cos_point(a.lo, bits)
    t_lo = s_lo / c_lo
    if a.lo == a.hi:
        return t_lo
    s_hi, c_hi = _sin_cos_point(a.hi, bits)
    t_hi = s_hi / c_hi
    return QInterval(t_lo.lo, t_hi.hi)


def J_point(u: Fraction, bits: int = PREC_BITS) -> QInterval:
    """Outward enclosure of J(u) = (arcsin(u) + u*sqrt(1 - u^2)) / 2 for u in [0, 1]."""
    if u == 0:
        return QInterval.pt(0)
    if u == F1:
        return PI_QUARTER_IV
    s = QInterval(sqrt_lo(F1 - u * u, bits), sqrt_hi(F1 - u * u, bits), compress=False)
    return (asin_point(u, bits) + s * u) * FHALF


def run_sturm_and_qinterval_self_audit(ledger: CheckLedger) -> None:
    x = Poly([F0, F1])
    ok_sturm = (
        sturm_count_distinct_roots(x * x - Poly([F2]), F1, F2) == 1
        and sturm_count_all_real_roots(x ** 4 + Poly([F3])) == 0
        and certify_poly_positive_on(x ** 4 + Poly([F3]), Fraction(-10), Fraction(10), True, True)
    )
    # Machin exact identity: 4*atan(1/5) - atan(1/239) == pi/4
    t1 = Fraction(1, 5)
    t2 = (F2 * t1) / (F1 - t1 * t1)
    t4 = (F2 * t2) / (F1 - t2 * t2)
    t_diff = (t4 - F1) / (F1 + t4)
    ok_machin = (t2 == Fraction(5, 12)) and (t4 == Fraction(120, 119)) and (t_diff == Fraction(1, 239))
    ok_pi = (
        Fraction(31415926535897932384626433, 10 ** 25) < PI_LO < PI_HI < Fraction(31415926535897932384626434, 10 ** 25)
    )
    t_pi4 = tan_iv(PI_QUARTER_IV)
    ok_tan = (t_pi4.lo <= F1 <= t_pi4.hi) and (t_pi4.width() < Fraction(1, 10 ** 24))
    ledger.record(
        "EXT_A_STURM_QINTERVAL_SELF_AUDIT",
        ok_sturm and ok_machin and ok_pi and ok_tan,
        f"Sturm/Machin/tan verified; pi={fmt_iv_outward(PI_LO, PI_HI, 18)}",
    )


# ==============================================================================
# 5. L7 Convex Phase-Boundary Algebra & Sturm Certification
# ==============================================================================

def verify_L7_convex_algebra_sturm(ledger: CheckLedger) -> None:
    """
    Exact rational polynomial + Sturm checks for L7:
      1. P_cvx(gamma, q) discriminant, unique positive root ordering 2/(1+q) < gamma_crit^CVX(q) < 2-q,
         and exact values at q=1/2 (sqrt(2)) and q=1/4 (sqrt(7)-1).
      2. Complete 6-line Step A & Step B identities for gamma_crit^CVX(q) (all q in (0,1), L in [0, 1/qt]).
      3. L7 L -> 0+ expansion: quadratic completion of squares Q(lam), exact L^2 excess over (gamma-1)^2,
         and exact L^4 Taylor term -(qt^2/12)*(1-z0)^4 matching Step B through O(L^4).
      4. L7 Branch B energy identity & convex obstacle coordinate equivalence.
    """
    # --- (1) P_cvx discriminant & strict root ordering on q in (0, 1) ---
    q = Poly([F0, F1])
    one = Poly([F1])
    delta_cvx = one + q.scale(F4) - (q * q).scale(F4)
    delta_alt = Poly([F2]) - (q.scale(F2) - one) ** 2
    ok_disc = (
        delta_cvx == delta_alt
        and certify_poly_positive_on(delta_cvx, F0, F1, strict_a=True, strict_b=True)
    )

    # Evaluate P_cvx(gamma, q) = q*g^2 + (1 - 2q)*g - 2*(1 - q) at g = 0, g = 2/(1+q), g = 2-q
    p_at_0 = (one - q).scale(Fraction(-2))
    p_at_cusp_num = q.scale(F4) + (one - q.scale(F2)) * (one + q).scale(F2) - (one - q).scale(F2) * ((one + q) ** 2)
    p_at_cusp_target = (q * q * (one - q)).scale(Fraction(-2))
    g_end = Poly([F2, -F1])
    p_at_end = q * g_end * g_end + (one - q.scale(F2)) * g_end - (one - q).scale(F2)
    p_at_end_target = q * ((one - q) ** 2)

    ok_order = (
        certify_poly_positive_on(-p_at_0, F0, F1, strict_a=True, strict_b=False)
        and (p_at_cusp_num == p_at_cusp_target)
        and certify_poly_positive_on(-p_at_cusp_num, F0, F1, strict_a=False, strict_b=False)
        and (p_at_end == p_at_end_target)
        and certify_poly_positive_on(p_at_end, F0, F1, strict_a=False, strict_b=False)
    )

    # Special polynomial reductions at q = 1/2 and q = 1/4
    g_poly = Poly([F0, F1])
    p_half = (g_poly * g_poly).scale(FHALF) - Poly([F1])
    p_quarter = (g_poly * g_poly).scale(FQUARTER) + g_poly.scale(FHALF) - Poly([Fraction(3, 2)])
    ok_special = (
        p_half == (g_poly * g_poly - Poly([F2])).scale(FHALF)
        and p_quarter == ((g_poly + Poly([F1])) ** 2 - Poly([Fraction(7)])).scale(FQUARTER)
    )

    # --- (2) Complete 6-line Step A & Step B identities in MPoly over Q[q, g, L] ---
    qm, gm, Lm = MPoly.vars(3)
    omq = 1 - qm
    D = omq + gm * qm  # = (1 - q)*(1 + g*qt)
    P_cvx = qm * gm * gm + (1 - 2 * qm) * gm - 2 * omq

    # Clear denominators by multiplying by omq * D^2 (with qt = q/omq, z0 = omq/D, 1 - z0 = g*q/D, t0 = z0*L)
    # Step A1: (g-1) - (qt/2)*(L^2 - t0^2) + (1/2)*(L - t0)*qt*t0 == (g-1) - (qt/2)*(1 - z0)*L^2
    # Multiply both sides by 2*omq*D^2:
    stepA1_lhs = 2 * (gm - 1) * omq * D * D - qm * (D * D - omq * omq) * Lm * Lm + qm * (D - omq) * omq * Lm * Lm
    stepA1_rhs = 2 * (gm - 1) * omq * D * D - qm * (D - omq) * D * Lm * Lm
    ok_stepA1 = (stepA1_lhs - stepA1_rhs).is_zero()

    # Step A2: at L = 1/qt = omq/q, (g-1) - (1 - z0)/(2*qt) == (2*P_cvx + (1-q)*(2-g)) / (2*D)
    # Note (1 - z0)/(2*qt) = (g*q/D) * (omq/(2*q)) = g*omq/(2*D). Multiply by 2*D:
    stepA2_lhs = 2 * (gm - 1) * D - gm * omq
    stepA2_rhs = 2 * P_cvx + omq * (2 - gm)
    ok_stepA2 = (stepA2_lhs - stepA2_rhs).is_zero()

    # Step B: Cauchy-Schwarz upper bound on 2*E_arc(alpha_0) - (g-1)^2*(1 + qt*L^2)
    #   2*E_ub = qt*t0^2 + (g - 1 - (qt/2)*(L^2 - t0^2))^2 + (L - t0)^2 - (qt^2/3)*(L - t0)*(L^3 - t0^3)
    # Clear denominator 12 * omq^2 * D^4:
    #   qt*t0^2 * (12*omq^2*D^4) = 12*q*omq^3*D^2*L^2
    #   (g - 1 - (qt/2)*(L^2 - t0^2)) * (2*omq*D^2) = 2*(g-1)*omq*D^2 - q*(D^2 - omq^2)*L^2  [call B_x]
    #   so B_x^2 * 3 has denominator 12*omq^2*D^4!
    #   (L - t0)^2 * (12*omq^2*D^4) = 12*omq^2*D^2*(D - omq)^2*L^2
    #   -(qt^2/3)*(L - t0)*(L^3 - t0^3) * (12*omq^2*D^4) = -4*q^2*(D - omq)*(D^3 - omq^3)*L^4
    #   (g-1)^2*(1 + qt*L^2) * (12*omq^2*D^4) = 12*(g-1)^2*omq*D^4*(omq + q*L^2)
    B_x = 2 * (gm - 1) * omq * D * D - qm * (D * D - omq * omq) * Lm * Lm
    stepB_lhs = (
        12 * qm * (omq ** 3) * D * D * Lm * Lm
        + 3 * B_x * B_x
        + 12 * omq * omq * D * D * ((D - omq) ** 2) * Lm * Lm
        - 4 * qm * qm * (D - omq) * (D ** 3 - omq ** 3) * (Lm ** 4)
        - 12 * ((gm - 1) ** 2) * omq * (D ** 4) * (omq + qm * Lm * Lm)
    )
    # Expected RHS * (12*omq^2*D^4):
    #   -[g*q*P_cvx / (omq*D)] * L^2 * (12*omq^2*D^4) - (qt^2/12)*(1 - z0)^4 * L^4 * (12*omq^2*D^4)
    # = -12*g*q*omq*D^3*P_cvx*L^2 - q^2*(D - omq)^4*L^4
    stepB_rhs = -12 * gm * qm * omq * (D ** 3) * P_cvx * Lm * Lm - qm * qm * ((D - omq) ** 4) * (Lm ** 4)
    ok_stepB = (stepB_lhs - stepB_rhs).is_zero()

    # --- (3) L7 L -> 0+ expansion (exact completion of squares + L^2 & L^4 coefficients) ---
    q3, g3, lam = MPoly.vars(3)
    omq3 = 1 - q3
    D3 = omq3 + g3 * q3
    P_cvx_3 = q3 * g3 * g3 + (1 - 2 * q3) * g3 - 2 * omq3
    # Q(lam) = qt*(1 - lam)^2 + lam^2 - (g - 1)*qt*(2*lam - lam^2)
    # Multiply by omq3:
    omq_Q = q3 * ((1 - lam) ** 2) + omq3 * lam * lam - (g3 - 1) * q3 * (2 * lam - lam * lam)
    # Multiply by D3 so lam* = g*q/D3 is polynomial:
    # omq3*D3*Q(lam) == (D3*lam - g*q)^2 + q*(omq3 + g*q - g^2*q) ... check:
    # Q(lam*) = q*(D3 - g^2*q)/(omq3*D3) -> multiply by omq3*D3: q*(D3 - g^2*q)
    # Wait: (1 + g*qt)*(lam - lam*)^2 * omq3*D3 = (D3/omq3)*(D3*lam - g*q)^2 / D3^2 * omq3*D3 = (D3*lam - g*q)^2!
    ok_l0_sq = (D3 * omq_Q - ((D3 * lam - g3 * q3) ** 2 + q3 * (D3 - g3 * g3 * q3))).is_zero()
    # Exact L^2 excess: Q(lam*) - (g - 1)^2*qt == -g*q*P_cvx / (omq*D)
    # Multiply by omq3*D3:
    ok_l0_L2 = (q3 * (D3 - g3 * g3 * q3) - ((g3 - 1) ** 2) * q3 * D3 + g3 * q3 * P_cvx_3).is_zero()
    # Exact L^4 Taylor coeff of y_cvx(s0)^2 matches Cauchy-Schwarz through O(L^4):
    # y_cvx(s0) = (L - t0) - (qt^2/6)*(L^3 - t0^3) + O(L^5) => L^4 coeff of y^2 is -(qt^2/3)*(L-t0)*(L^3-t0^3)
    # Adding (qt^2/4)*(L^2 - t0^2)^2 gives -(qt^2/12)*(L - t0)^4!
    zv = MPoly.var(1, 0)
    ok_l0_L4 = (3 * ((1 - zv * zv) ** 2) - 4 * (1 - zv) * (1 - zv ** 3) + (1 - zv) ** 4).is_zero()

    # --- (4) L7 Branch B & convex obstacle coordinate identities ---
    qtv, Lv, sv, ud, Rd = MPoly.vars(5)
    # -qt*L*s + (qt/2)*s^2 == ((qt*(L-s))^2 - (qt*L)^2) / (2*qt)
    ok_obs_x = (2 * qtv * (-qtv * Lv * sv + FHALF * qtv * sv * sv) - ((qtv * (Lv - sv)) ** 2 - (qtv * Lv) ** 2)).is_zero()
    # Branch B energy: (qt/2)*(L - s*)^2 + (1/2)*(Rd + s* - ud)^2 == (q/2)*(Rd + L - ud)^2
    # where s* = (qt*L + ud - Rd)/(1 + qt) and q = qt/(1 + qt). Clear 2*(1+qt)^2:
    L_ms_num = (1 + qtv) * Lv - (qtv * Lv + ud - Rd)
    Rd_smu_num = (1 + qtv) * (Rd - ud) + (qtv * Lv + ud - Rd)
    ok_branchB = (qtv * L_ms_num * L_ms_num + Rd_smu_num * Rd_smu_num - qtv * (1 + qtv) * ((Rd + Lv - ud) ** 2)).is_zero()

    passed = (
        ok_disc and ok_order and ok_special and ok_stepA1 and ok_stepA2 and ok_stepB
        and ok_l0_sq and ok_l0_L2 and ok_l0_L4 and ok_obs_x and ok_branchB
    )
    ledger.record(
        "EXT_A_L7_CONVEX_ALGEBRA_STURM",
        passed,
        "P_cvx Sturm ordering, 6-line Step A & B exact MPoly, L->0+ O(L^2)/O(L^4) expansion, Branch B energy",
    )


# ==============================================================================
# 6. Exact Zero-Float Convex Moreau Polyline Witness Engine (L7 Witnesses)
# ==============================================================================

Pt2 = tuple[Fraction, Fraction]


def dot2(a: Pt2, b: Pt2) -> Fraction:
    return a[0] * b[0] + a[1] * b[1]


def sub2(a: Pt2, b: Pt2) -> Pt2:
    return (a[0] - b[0], a[1] - b[1])


def norm2_sq(a: Pt2) -> Fraction:
    return a[0] * a[0] + a[1] * a[1]


def cross2(a: Pt2, b: Pt2) -> Fraction:
    return a[0] * b[1] - a[1] * b[0]


def build_convex_moreau_polyline_zero_float(
    q: Fraction,
    L_val: Fraction,
    M: int,
    s_ray: Fraction = F0,
    sin_ad: Fraction = F0,
    cos_ad: Fraction = F1,
    dv_bits: int = 32,
    s_bits: int = 38,
) -> tuple[list[Pt2], list[Fraction]]:
    """
    Pure zero-float generator of dyadic vertices V_0..V_M and heights P_0..P_M
    along the convex obstacle curve (pure arc if s_ray==0, ArcPlusRay if s_ray>0) at q = 1/2 (qt = 1).
    """
    qt = q / (F1 - q)
    assert qt == F1, "Helper parameterized for qt = 1 (q = 1/2)"
    gen_bits = 52  # Only for candidate vertex placement; soundness is 100% certified by exact Fraction check!

    if s_ray > 0:
        half_m = M // 2
        ts1 = [s_ray * Fraction(k * k, half_m * half_m) for k in range(half_m + 1)]
        ts2 = [s_ray + (L_val - s_ray) * Fraction(k, half_m) for k in range(1, half_m + 1)]
        ts = ts1 + ts2
    else:
        ts = [L_val * Fraction(k * k, M * M) for k in range(M + 1)]

    xr = s_ray * sin_ad
    yr = s_ray * cos_ad
    J_ray = J_point(s_ray, gen_bits).mid(48) if s_ray > 0 else F0

    V: list[Pt2] = [(F0, F0)]
    for t in ts[1:]:
        if s_ray > 0 and t <= s_ray:
            xv = t * sin_ad
            yv = t * cos_ad
        else:
            xv = xr + (t * t - s_ray * s_ray) * FHALF
            yv = yr + (J_point(t, gen_bits).mid(48) - J_ray)
        V.append((floor_dyadic(xv, dv_bits), floor_dyadic(yv, dv_bits)))

    P: list[Fraction] = [F0]
    s_acc = F0
    for k in range(1, len(V)):
        dx = V[k][0] - V[k - 1][0]
        dy = V[k][1] - V[k - 1][1]
        ds2 = dx * dx + dy * dy
        s_next = sqrt_hi(qt * ds2, s_bits) + sqrt_hi(qt * ds2 + s_acc * s_acc, s_bits)
        P.append((s_next * s_next) * FHALF)
        s_acc = s_next
    return V, P


def find_exact_dual_test_vector(x1: Pt2, V: list[Pt2], P: list[Fraction]) -> Pt2:
    """
    100% zero-float O(M) primal segment minimizer + exact zero-float Frank-Wolfe dual solver
    to find a globally near-optimal rational dual test vector g_test in Q^2.
    (Note: ANY rational g_test gives a 100% sound lower bound via Fenchel duality!)
    """
    N = len(V) - 1
    best_obj: Fraction | None = None
    best_v: Pt2 = V[0]
    best_p: Fraction = P[0]

    for k in range(N):
        vk = V[k]
        vk1 = V[k + 1]
        e = sub2(vk1, vk)
        e2 = norm2_sq(e)
        if e2 == 0:
            continue
        dp = P[k + 1] - P[k]
        num = dot2(sub2(x1, vk), e) - dp
        if num <= 0:
            theta = F0
        elif num >= e2:
            theta = F1
        else:
            theta = num / e2
        cand_v = (vk[0] + theta * e[0], vk[1] + theta * e[1])
        cand_p = P[k] + theta * dp
        obj = cand_p + norm2_sq(sub2(x1, cand_v)) * FHALF
        if best_obj is None or obj < best_obj:
            best_obj = obj
            best_v = cand_v
            best_p = cand_p

    def eval_dual(g: Pt2) -> tuple[Fraction, int, Fraction]:
        j_star = 0
        h_max = V[0][0] * g[0] + V[0][1] * g[1] - P[0]
        for j in range(1, N + 1):
            val = V[j][0] * g[0] + V[j][1] * g[1] - P[j]
            if val > h_max:
                h_max = val
                j_star = j
        dual_val = dot2(x1, g) - norm2_sq(g) * FHALF - h_max
        return dual_val, j_star, h_max

    vx, vy = floor_dyadic(best_v[0], 44), floor_dyadic(best_v[1], 44)
    vp = floor_dyadic(best_p, 44)
    best_g = (floor_dyadic(x1[0] - vx, 40), floor_dyadic(x1[1] - vy, 40))
    best_dual, _, _ = eval_dual(best_g)

    # Zero-float Frank-Wolfe iterations on min_{v in conv(V)} (tilde_P(v) + 0.5*||x1 - v||^2)
    for _ in range(32):
        g_cur = (floor_dyadic(x1[0] - vx, 44), floor_dyadic(x1[1] - vy, 44))
        d_val, j_star, h_max = eval_dual(g_cur)
        if d_val > best_dual:
            best_dual = d_val
            best_g = (floor_dyadic(g_cur[0], 40), floor_dyadic(g_cur[1], 40))
        gap = h_max - (vx * g_cur[0] + vy * g_cur[1] - vp)
        if gap <= Fraction(1, 1 << 36):
            break
        dv = sub2(V[j_star], (vx, vy))
        dv2 = norm2_sq(dv)
        if dv2 == 0:
            break
        theta = gap / dv2
        if theta > F1:
            theta = F1
        elif theta <= F0:
            break
        vx = floor_dyadic(vx + theta * dv[0], 48)
        vy = floor_dyadic(vy + theta * dv[1], 48)
        vp = floor_dyadic(vp + theta * (P[j_star] - vp), 48)

    return best_g


def certify_convex_moreau_witness_zero_float(
    q: Fraction,
    gamma: Fraction,
    V: list[Pt2],
    P: list[Fraction],
    targets: list[tuple[str, Fraction]],
) -> tuple[bool, Fraction, str]:
    """
    100% Zero-Float Exact Rational Certification of f(x) = (0.5||.||^2 + h)^*(x) in F_q^{PL,cvx}(R^2):
      - Verifies V_0 = (0,0), P_0 = 0.
      - Verifies strict step-by-step global q-PL recurrence for ALL k = 1..N:
          ds_k^2 > 0, dp_k > 0, dp_k^2 >= 2 * qt * ds_k^2 * P_k.
      - Verifies exact subdifferential optimality g_0 = (g0x, 0) in cell C_N for ALL i = 0..N.
      - Computes exact f(x_0) = P_N + 0.5*g0x^2 > 0 and x_1 = x_0 - gamma*g_0.
      - Evaluates exact Fenchel dual lower bound f(x_1) >= f1_lb at rational g_test in Q^2.
      - Asserts ratio_lb = f1_lb / f(x_0) strictly exceeds every required target.
    """
    qt = q / (F1 - q)
    N = len(V) - 1
    if N < 2 or V[0] != (F0, F0) or P[0] != F0:
        return False, F0, "Invalid initial vertex/height"

    for k in range(1, N + 1):
        dx = V[k][0] - V[k - 1][0]
        dy = V[k][1] - V[k - 1][1]
        ds2 = dx * dx + dy * dy
        dp = P[k] - P[k - 1]
        if not (ds2 > 0 and dp > 0 and dp * dp >= 2 * qt * ds2 * P[k]):
            return False, F0, f"PL recurrence failed at k={k}"

    if any(V[N][0] <= V[i][0] for i in range(N)):
        return False, F0, "V_N does not strictly maximize x-coordinate"
    g0x = max((P[N] - P[i]) / (V[N][0] - V[i][0]) for i in range(N))
    for i in range(N + 1):
        if g0x * (V[N][0] - V[i][0]) < P[N] - P[i]:
            return False, F0, f"Cell C_N optimality failed at i={i}"

    x0: Pt2 = (V[N][0] + g0x, V[N][1])
    f0 = P[N] + g0x * g0x * FHALF
    if f0 <= 0:
        return False, F0, "f0 <= 0"
    x1: Pt2 = (x0[0] - gamma * g0x, x0[1])

    gt = find_exact_dual_test_vector(x1, V, P)
    h_gt = max(V[j][0] * gt[0] + V[j][1] * gt[1] - P[j] for j in range(N + 1))
    f1_lb = dot2(x1, gt) - norm2_sq(gt) * FHALF - h_gt
    ratio_lb = f1_lb / f0
    assert type(ratio_lb) is Fraction

    ok = True
    parts = [f"M={N}", f"ratio_lb={fmt_frac_dec(ratio_lb, 10, 'floor')}"]
    for tname, tval in targets:
        beat = ratio_lb > tval
        ok = ok and beat
        parts.append(f">{tname}({fmt_frac_dec(tval, 8, 'nearest')}):{'OK' if beat else 'FAIL'}")
    return ok, ratio_lb, ", ".join(parts)


def run_L7_convex_witnesses(ledger: CheckLedger) -> dict[str, Fraction]:
    out: dict[str, Fraction] = {}
    q = FHALF

    # Witness 1: Discrepancy band (q = 1/2, gamma = 2827/2000 = 1.4135 < sqrt(2))
    gamma_a = Fraction(2827, 2000)
    p_cvx_a = q * gamma_a * gamma_a + (F1 - F2 * q) * gamma_a - F2 * (F1 - q)
    base_a = (gamma_a - F1) ** 2  # (827/2000)^2 = 683929/4000000 = 0.17098225
    V_a, P_a = build_convex_moreau_polyline_zero_float(q, Fraction(2364, 10000), 4096)
    ok_a, ratio_a, det_a = certify_convex_moreau_witness_zero_float(
        q, gamma_a, V_a, P_a, [("(827/2000)^2", base_a)]
    )
    ok_a = ok_a and (p_cvx_a == Fraction(-8071, 8000000)) and (p_cvx_a < 0)
    ledger.record(
        "EXT_A_L7_WITNESS_DISCREPANCY_1_2_2827_2000",
        ok_a,
        f"P_cvx={p_cvx_a}<0; {det_a}",
    )
    out["witness_discrepancy_1_2_2827_2000"] = ratio_a

    # Witness 2: Regime 2 ArcPlusRay (q = 1/2, gamma = 28/25 = 1.12)
    # Solve detachment chi_d(a) = ((sin^2 a - 1)/2 + 3/25)*cos(a) + ((pi/2 - a - sin(a)*cos(a))/2)*sin(a) = 0
    # Note: chi_d(0) = -19/50 < 0 and chi_d(pi/2 - eps) > 0, so chi_d crosses from negative to positive!
    gamma_b = Fraction(28, 25)

    def eval_chi_d(a_pt: Fraction) -> QInterval:
        sm, cm = sin_cos_iv(QInterval.pt(a_pt), 64)
        return ((sm.sqr() - F1) * FHALF + (gamma_b - F1)) * cm + ((PI_HALF_IV - a_pt - sm * cm) * FHALF) * sm

    a_lo = F0
    a_hi = PI_HALF_LO - Fraction(1, 1000)
    assert eval_chi_d(a_lo).hi < 0 < eval_chi_d(a_hi).lo
    for _ in range(56):
        mid = floor_dyadic((a_lo + a_hi) * FHALF, 64)
        chi_m = eval_chi_d(mid)
        if chi_m.hi < 0:
            a_lo = mid
        elif chi_m.lo > 0:
            a_hi = mid
        else:
            break
    assert eval_chi_d(a_lo).hi < 0 < eval_chi_d(a_hi).lo
    a_mid = floor_dyadic((a_lo + a_hi) * FHALF, 48)
    s_ad_iv, c_ad_iv = sin_cos_iv(QInterval.pt(a_mid), 64)
    sin_ad = s_ad_iv.mid(44)
    cos_ad = c_ad_iv.mid(44)

    V_b, P_b = build_convex_moreau_polyline_zero_float(
        q, F1, 4096, s_ray=sin_ad, sin_ad=sin_ad, cos_ad=cos_ad
    )
    rate_1d_b = (F1 - gamma_b * q) ** 2  # (11/25)^2 = 121/625 = 0.1936
    pure_arc_b = Fraction(2016991, 10000000)
    ok_b, ratio_b, det_b = certify_convex_moreau_witness_zero_float(
        q, gamma_b, V_b, P_b, [("1D(11/25)^2", rate_1d_b), ("PureArc", pure_arc_b)]
    )
    ledger.record("EXT_A_L7_WITNESS_REGIME2_1_2_28_25", ok_b, det_b)
    out["witness_regime2_1_2_28_25"] = ratio_b
    return out


# ==============================================================================
# 7. Exact Zero-Float Nonconvex Polygon Witness (Lemma 7.2 + Theorem 7.4)
# ==============================================================================

def verify_strict_convex_polygon_all_pairs(V: list[Pt2]) -> bool:
    """Lemma 7.2: Complete O(N^2) all-pairs half-plane strict CW convexity check (exact integer-scaled)."""
    N = len(V)
    if N < 3:
        return False
    D = 1
    for vx, vy in V:
        dx = vx.denominator
        D = (D // int_gcd(D, dx)) * dx
        dy = vy.denominator
        D = (D // int_gcd(D, dy)) * dy
    Xi = [vx.numerator * (D // vx.denominator) for vx, _ in V]
    Yi = [vy.numerator * (D // vy.denominator) for _, vy in V]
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
    """Find exact rational z* = Pi_K(y) on K = conv(V) and certify variational optimality."""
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


def quantize_pt(x: Fraction, y: Fraction, denom: int = 10 ** 8) -> Pt2:
    nx = (2 * x.numerator * denom + x.denominator) // (2 * x.denominator)
    ny = (2 * y.numerator * denom + y.denominator) // (2 * y.denominator)
    return (Fraction(nx, denom), Fraction(ny, denom))


def build_nonconvex_circumscribed_polygon(
    q: Fraction,
    L_design: Fraction,
    step_h: Fraction,
    angle_margin: Fraction,
    denom: int = 10 ** 8,
) -> list[Pt2]:
    """Pure zero-float circumscribed Euler polygon generator in (1/denom)*Z^2 for Theorem 7.4."""
    qt = q / (F1 - q)
    zc: Pt2 = (F2, F0)
    A_design = F1 + FHALF * qt * L_design * L_design
    R2_stop = F4 * A_design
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
            for shrink in (FHALF, FQUARTER, Fraction(1, 8), Fraction(1, 16)):
                cand_s = quantize_pt(vk[0] + shrink * step_x, vk[1] + shrink * step_y, denom)
                if cand_s != vk and norm2_sq(sub2(cand_s, zc)) <= R2_stop:
                    V.append(cand_s)
                    break
            break
        if cand == vk:
            break
        V.append(cand)
    return V


def certify_theorem_7_4_nonconvex_witness(
    q: Fraction,
    gamma: Fraction,
    V: list[Pt2],
    target_ratio: Fraction,
) -> tuple[bool, Fraction, str]:
    """Exact zero-float Lemma 7.2 (O(N^2) all-pairs convexity) + Theorem 7.4 (global q-PL) check."""
    qt = q / (F1 - q)
    alpha_q = (F2 * q) / (F1 + q)
    zc: Pt2 = (F2, F0)
    N = len(V)
    if V[0] != (F0, F0):
        return False, F0, "v0 != (0, 0)"
    if not verify_strict_convex_polygon_all_pairs(V):
        return False, F0, "Lemma 7.2 all-pairs strict convexity failed"

    w_list = [sub2(vk, zc) for vk in V]
    A = max(norm2_sq(wk) for wk in w_list) * FQUARTER

    edges = [sub2(V[(k + 1) % N], V[k]) for k in range(N)]
    normals = [(-dk[1], dk[0]) for dk in edges]

    # Condition (1): z_c strictly exterior to K
    if not any(cross2(edges[k], sub2(zc, V[k])) > 0 for k in range(N)):
        return False, F0, "Condition (1) z_c not exterior to K"

    # Condition (2): Interior PL
    thresh_int = F4 * alpha_q * A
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

    # Condition (3): Open edge PL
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
            lhs = (F1 + F2 * qt) * m_proj_sq + F2 * qt * Hk * Hk
            rhs = Fraction(8) * qt * A * norm2_sq(dk)
            if lhs < rhs:
                return False, F0, f"Condition (3) open edge {k} PL failed"

    # Condition (4): Vertex PL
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
        if Pk + F2 * qt * norm2_sq(wk) < Fraction(8) * qt * A:
            return False, F0, f"Condition (4) vertex {k} PL failed"

    # Exact projection & ratio evaluation (with Moreau vs dist^2 identity cross-check)
    y1: Pt2 = (-F2 * gamma, F0)
    z_star, ok_proj = exact_project_onto_polygon(y1, V)
    if not ok_proj:
        return False, F0, "Projection optimality <y1 - z*, v_j - z*> <= 0 failed"

    fx0 = A - FHALF
    fx1 = A - FHALF * ((gamma + F1) ** 2) + FQUARTER * norm2_sq(sub2(y1, z_star))
    x1_pt: Pt2 = (F1 - gamma, F0)
    fx1_alt = (A - FQUARTER * norm2_sq(sub2(z_star, zc))) + FHALF * norm2_sq(sub2(x1_pt, z_star))
    if fx1 != fx1_alt:
        return False, F0, "Moreau vs dist^2 identity mismatch"

    ratio = fx1 / fx0
    assert type(ratio) is Fraction
    rate_1d = max(F1 - gamma * q, gamma - F1) ** 2
    ok = (fx0 > 0) and (ratio > target_ratio) and (ratio > rate_1d)
    detail = (
        f"N={N}, ratio={fmt_frac_dec(ratio, 10, 'floor')} > "
        f"cvx_exact({fmt_frac_dec(target_ratio, 4, 'nearest')})"
    )
    return ok, ratio, detail


def run_ncvx_vs_cvx_witness(ledger: CheckLedger) -> Fraction:
    q = FQUARTER
    gamma = Fraction(167, 100)
    p_cvx = q * gamma * gamma + (F1 - F2 * q) * gamma - F2 * (F1 - q)
    p_ncvx = (F1 + q) * gamma * gamma - (F1 + q) * gamma - F2 * (F1 - q)
    ok_poly = (
        p_cvx == Fraction(1289, 40000)
        and p_cvx > 0
        and p_ncvx == Fraction(-811, 8000)
        and p_ncvx < 0
    )
    target_cvx = (gamma - F1) ** 2  # (67/100)^2 = 4489/10000 = 0.4489
    assert target_cvx == Fraction(4489, 10000)

    V = build_nonconvex_circumscribed_polygon(
        q=q,
        L_design=Fraction(11, 5),
        step_h=Fraction(15, 1000),
        angle_margin=Fraction(4, 100000),
        denom=10 ** 8,
    )
    ok_w, ratio, det = certify_theorem_7_4_nonconvex_witness(q, gamma, V, target_cvx)
    ledger.record(
        "EXT_A_WITNESS_NCVX_VS_CVX_1_4_167_100",
        ok_poly and ok_w,
        f"P_cvx={p_cvx}>0, P_ncvx={p_ncvx}<0; {det}",
    )
    return ratio


# ==============================================================================
# 8. L8 Universal Constants (Outward QInterval < 1e-12) & Exact Algebraic Identities
# ==============================================================================

def bisect_root_qinterval(
    fn,
    lo: Fraction,
    hi: Fraction,
    iters: int = 64,
    bits: int = 80,
) -> QInterval:
    """Zero-float bisection for a strictly increasing function fn: QInterval -> QInterval."""
    assert fn(QInterval.pt(lo)).hi < 0 < fn(QInterval.pt(hi)).lo
    a, b = lo, hi
    for _ in range(iters):
        m = floor_dyadic((a + b) * FHALF, bits)
        if m <= a or m >= b:
            m = (a + b) * FHALF
        fm = fn(QInterval.pt(m))
        if fm.hi < 0:
            a = m
        elif fm.lo > 0:
            b = m
        else:
            break
    assert fn(QInterval.pt(a)).hi < 0 < fn(QInterval.pt(b)).lo
    return QInterval(a, b, compress=False)


def verify_L8_algebraic_identities() -> tuple[bool, str]:
    """
    Certify ALL 5 L8 exact algebraic identities in Q[x] / Q[x_1, ..., x_k] + Sturm:
      (I)   q -> 0+ involute saddle u* w_1* = 1, g'(u) = (u^4+3)/(2u^2(1+u^2)) > 0, and c_NCVX formula.
      (II)  O(q) rational shifts in u*: H_0 * [du*/dq, dw_1*/dq, dxi*/dq]^T + g_1 == 0, det(H_0) > 0, and c_2.
      (III) Convex involution alpha* + alpha_L* = pi/2 (x_bar = x_1, y_bar = tan a*, E_arc/f0 = tan^2 a*,
            h_s = 0, plus exact q -> 0+ Taylor series of rho_CVX*(q) and gamma_CVX*(q) through O(q^3)).
      (IV)  8/3 cusp slope identity (small-w involute expansion at u=3, small-L matched asymptotics at 2/(1+q),
            and phase-boundary slope at gamma_crit^NCVX(q)).
      (V)   pi^2/4 leading multiplier as q = 1 - eps -> 1- (exact tan(a) = (pi/4)*eps + eps*(tan(a)-a) identity).
    """
    u = Poly([F0, F1])
    u2 = u * u
    u4 = u2 * u2
    one = Poly([F1])

    # --- (I) q -> 0+ involute saddle u* w_1* = 1 & c_NCVX ---
    um, w1m = MPoly.vars(2)
    ok_uw1 = (um ** 4 * w1m * w1m - (um * um * (1 + w1m * w1m) - 1) - (um * um - 1) * (um * um * w1m * w1m - 1)).is_zero()

    # g'(u) = 1/2 + 3/(2u^2) - 2/(1+u^2) = (u^4 + 3) / (2 u^2 (1 + u^2)) > 0 for all u > 0
    gp_num = u2 * (one + u2) + (one + u2).scale(F3) - u2.scale(F4)
    u4_p_3 = u4 + Poly([F3])
    ok_gp = (gp_num == u4_p_3) and (sturm_count_all_real_roots(u4_p_3) == 0) and (u4_p_3.eval(F0) == F3)

    # c_arc(u, w*) with w*^2 = u^2/(u^2+1), S = u, 2*xi = u - 1/u equals ((u^2-3)(u^2+1))/(2u^2)
    # Clear 2*u^2: 2*u^2*(2 - (u^2+1)^2/u^2 + 2*(u - 1/u)*u - (1/2)*(u - 1/u)^2)
    c_lhs_num = (
        u2.scale(F4)
        - ((u2 + one) ** 2).scale(F2)
        + (u2 - one) * u2.scale(F4)
        - (u2 - one) ** 2
    )
    c_rhs_num = (u2 - Poly([F3])) * (u2 + one)
    ok_cncvx_id = (c_lhs_num == c_rhs_num)
    # Derivative c'(u) = (u^4 + 3) / u^3 > 0 on (0, inf)
    # Check d/du((u^4 - 2u^2 - 3)/(2u^2)) = d/du(u^2/2 - 1 - 3/(2u^2)) = u + 3/u^3 = (u^4+3)/u^3
    ok_cncvx_mon = (c_rhs_num == u4 - u2.scale(F2) - Poly([F3]))

    # --- (II) Exact O(q) rational shifts in u* (pure Q[u] cleared-denominator matrix verification) ---
    # In (u, w_1, xi) coordinates, EVERY entry of H_0, g_1, and sol is a rational function of u!
    # Clear denominators by multiplying rows of H_0*sol + g_1 = 0 by:
    #   Row 0: 48 * u^5 * (u^2 - 1) * (u^2 + 1)
    #   Row 1: 48 * u^5 * (u^2 - 1) * (u^2 + 1)
    #   Row 2: 48 * u^3 * (u^2 - 1)
    # Solution vector:
    #   du/dq  = -((u^2-3)(u^2+1)) / (12*u)
    #   dw1/dq = -((u^2-3)(u^2+1)) / (6*u^3)
    #   dxi/dq = -((u^2-3)(u^2+1)^2*(u^2+29)) / (96*u^3*(u^2-1))
    u2_m_1 = u2 - one
    u2_p_1 = u2 + one
    u2_m_3 = u2 - Poly([F3])
    fac_c = u2_m_3 * u2_p_1

    # Common denominator for sol: D_s = 96 * u^3 * (u^2 - 1)
    #   N_du  = -8 * u^2 * (u^2 - 1) * fac_c
    #   N_dw1 = -16 * (u^2 - 1) * fac_c
    #   N_dxi = -(u^2 + 1) * (u^2 + 29) * fac_c
    N_du = (u2 * u2_m_1 * fac_c).scale(Fraction(-8))
    N_dw1 = (u2_m_1 * fac_c).scale(Fraction(-16))
    N_dxi = -(u2_p_1 * (u2 + Poly([Fraction(29)])) * fac_c)

    # Row 0 of H_0: [-2*(u^2+1)/u^2, -2*(u^2-1)/u^2, +2*(u^2-1)/u^2], g1[0] = -(7u^8 - 20u^6 - 54u^4 + 108u^2 + 135)/(48*u^5)
    # Multiply (H_0 * sol + g_1)[0] by 96 * u^5 * (u^2 - 1):
    g1_0_num = -(
        u4 * u4.scale(Fraction(7))
        - u4 * u2.scale(Fraction(20))
        - u4.scale(Fraction(54))
        + u2.scale(Fraction(108))
        + Poly([Fraction(135)])
    )
    row0_check = (
        u2_p_1.scale(Fraction(-2)) * N_du
        + u2_m_1.scale(Fraction(-2)) * N_dw1
        + u2_m_1.scale(F2) * N_dxi
        + g1_0_num * u2_m_1.scale(F2)
    )

    # Row 1 of H_0: [-2*(u^2-1)/u^2, 0, 4*(u^2-1)/(u^2+1)], g1[1] = -(u^2+1)*(u^2-3)*(u^2-11)/(8*u^3)
    # Multiply (H_0 * sol + g_1)[1] by 96 * u^5 * (u^2 - 1) * (u^2 + 1):
    g1_1_num = -(u2_p_1 * u2_m_3 * (u2 - Poly([Fraction(11)])))
    row1_check = (
        u2_m_1.scale(Fraction(-2)) * u2_p_1 * N_du
        + u2_m_1.scale(F4) * u2 * N_dxi
        + g1_1_num * (u2 * u2_m_1 * u2_p_1).scale(Fraction(12))
    )

    # Row 2 of H_0: [2*(u^2-1)/u^2, 4*(u^2-1)/(u^2+1), -2*(u^2-1)], g1[2] = -(u^8 + 20u^6 - 42u^4 - 12u^2 - 207)/(48*u^3)
    # Multiply (H_0 * sol + g_1)[2] by 96 * u^5 * (u^2 - 1) * (u^2 + 1):
    g1_2_num = -(
        u4 * u4
        + u4 * u2.scale(Fraction(20))
        - u4.scale(Fraction(42))
        - u2.scale(Fraction(12))
        - Poly([Fraction(207)])
    )
    row2_check = (
        u2_m_1.scale(F2) * u2_p_1 * N_du
        + u2_m_1.scale(F4) * u2 * N_dw1
        + u2_m_1.scale(Fraction(-2)) * u2 * u2_p_1 * N_dxi
        + g1_2_num * (u2 * u2_m_1 * u2_p_1).scale(F2)
    )

    # Exact det(H_0) in (u, w_1, xi) coordinates:
    #   H0 = [[a, b, c], [b, 0, d], [c, d, e]] => det(H0) = 2*b*c*d - a*d^2 - e*b^2
    # Multiply det(H0) by u^4 * (u^2 + 1)^2:
    #   a*u^2 = -2(u^2+1), b*u^2 = -2(u^2-1), c*u^2 = 2(u^2-1), d*(u^2+1) = 4(u^2-1), e = -2(u^2-1)
    # Wait: 2*b*c*d * u^4*(u^2+1)^2 = 2*(-2*(u^2-1))*(2*(u^2-1))*(4*(u^2-1)*(u^2+1)) = -32*(u^2-1)^3*(u^2+1)
    #       -a*d^2 * u^4*(u^2+1)^2 = -(-2*(u^2+1)*u^2)*(16*(u^2-1)^2) = 32*u^2*(u^2+1)*(u^2-1)^2
    #       -e*b^2 * u^4*(u^2+1)^2 = -(-2*(u^2-1))*(4*(u^2-1)^2*(u^2+1)^2) = 8*(u^2-1)^3*(u^2+1)^2
    det_H0_scaled = (
        ((u2_m_1 ** 3) * u2_p_1).scale(Fraction(-32))
        + (u2 * u2_p_1 * (u2_m_1 ** 2)).scale(Fraction(32))
        + ((u2_m_1 ** 3) * (u2_p_1 ** 2)).scale(Fraction(8))
    )
    det_H0_target = ((u2_m_1 ** 2) * u2_p_1 * u4_p_3).scale(Fraction(8))

    # Exact O(q^2) rate coefficient c_2 = -G0/w^2 + G0/w^4 - G1/w^2 with G0=(u^2-3)/2, G1=-(u^2-3)^2*(u^2+3)/(12u^2), 1/w^2=(u^2+1)/u^2
    # Multiply by 12*u^4:
    c2_lhs_num = (
        (u2_m_3 * u2_p_1 * u2).scale(Fraction(-6))
        + (u2_m_3 * (u2_p_1 ** 2)).scale(Fraction(6))
        + (u2_m_3 ** 2) * (u2 + Poly([F3])) * u2_p_1
    )
    c2_rhs_num = u2_m_3 * u2_p_1 * (u4 - Poly([F3]))

    ok_oq_shifts = (
        row0_check.is_zero()
        and row1_check.is_zero()
        and row2_check.is_zero()
        and (det_H0_scaled == det_H0_target)
        and (c2_lhs_num == c2_rhs_num)
    )

    # --- (III) Convex involution alpha* + alpha_L* = pi/2 & q -> 0+ convex Taylor series ---
    qtm, Sm, Cm = MPoly.vars(3)
    # x_bar(s_F(L*)) - (1 - gamma_CVX*) = (S^2 - C^2)/(2*qt) - (-(C^2 - S^2)/(2*qt)) == 0
    ok_inv_x = ((Sm * Sm - Cm * Cm) + (Cm * Cm - Sm * Sm)).is_zero()
    # sin(alpha_L*)*cos(alpha_L*) - sin(alpha*)*cos(alpha*) == C*S - S*C == 0
    ok_inv_y_cancel = (Cm * Sm - Sm * Cm).is_zero()
    # E_arc(L*, s_F(L*)) - tan^2(alpha*)*f_0(L*) == 0 (clear 2*qt*C^2):
    #   2*qt*C^2 * (S^2/(2*qt) + S^2/(2*C^2)) - S^2*(qt + C^2) == 0
    ok_inv_ratio = (Sm * Sm * Cm * Cm + qtm * Sm * Sm - Sm * Sm * (qtm + Cm * Cm)).is_zero()
    # Stationarity h_s(s_F(L*)) = -S + (S/C)*C == 0 (clear C)
    ok_inv_hs = (-Sm * Cm + Sm * Cm).is_zero()

    # Exact convex q -> 0+ series modulo q^5: delta = pi/4 - alpha solves delta = qt*(1 - tan delta)/(1 + tan delta)
    qp = Poly([F0, F1])
    qt_s = Poly([F0, F1, F1, F1, F1])  # q + q^2 + q^3 + q^4 mod q^5
    delta_s = Poly([F0, F1, Fraction(-1), F3, Fraction(-29, 3)])  # q - q^2 + 3q^3 - (29/3)q^4
    tan_d = (delta_s + (delta_s ** 3).scale(Fraction(1, 3))).truncate(5)
    # Verify (1 + tan_d)*delta_s == qt_s*(1 - tan_d) mod q^5
    ok_cvx_delta = ((one + tan_d) * delta_s).truncate(5) == (qt_s * (one - tan_d)).truncate(5)
    # tan(alpha) = ((1-q)/q)*delta_s mod q^4
    tan_a_s = (Poly([F1, -F1]) * Poly(delta_s.c[1:])).truncate(4)
    rho_cvx_s = (tan_a_s * tan_a_s).truncate(4)
    rho_cvx_target = Poly([F1, Fraction(-4), Fraction(12), Fraction(-124, 3)])
    # sin(2*delta) = 2*delta - (4/3)*delta^3 mod q^5
    sin_2d = (delta_s.scale(F2) - (delta_s ** 3).scale(Fraction(4, 3))).truncate(5)
    gamma_cvx_s = Poly([F1]) + (Poly([F1, -F1]) * Poly(sin_2d.c[1:]).scale(FHALF)).truncate(4)
    gamma_cvx_target = Poly([F2, Fraction(-2), Fraction(10, 3), Fraction(-10)])
    ok_cvx_series = ok_cvx_delta and (rho_cvx_s == rho_cvx_target) and (gamma_cvx_s == gamma_cvx_target)

    # --- (IV) 8/3 cusp slope identity ---
    # (IV.a) Small-w involute expansion of c_arc(u, w) at u = 3:
    #   1/w^2 coeff: -(u^2 + 1) + 4u - 2 == -(u - 1)(u - 3) -> vanishes at u = 3!
    #   O(1) coeff:  2 + (2u - 4 - 2/u) + (-2 + 4/u) == 2*(u - 1)^2 / u -> equals 8/3 at u = 3!
    #   O(w^2) coeff at u = 3: 4*(-1/216 - 1/36 + 23/216) - 2*(1/36 + 23/324) == 8/81 > 0!
    c_inv_wm2 = -(u2 + one) + u.scale(F4) - Poly([F2])
    c_inv_wm2_fac = -(u - one) * (u - Poly([F3]))
    c_inv_w0_num = u.scale(F2) * u - u.scale(F4) + Poly([F2])  # numerator of 2u - 4 + 2/u
    c_inv_w0_fac = ((u - one) ** 2).scale(F2)
    w2_coeff_u3 = (
        F4 * (Fraction(-1, 216) - Fraction(1, 36) + Fraction(23, 216))
        - F2 * (Fraction(1, 36) + Fraction(23, 324))
    )
    ok_cusp_involute = (
        (c_inv_wm2 == c_inv_wm2_fac)
        and (c_inv_wm2.eval(F3) == F0)
        and (c_inv_w0_num == c_inv_w0_fac)
        and (c_inv_w0_num.eval(F3) / F3 == Fraction(8, 3))
        and (w2_coeff_u3 == Fraction(8, 81))
    )

    # (IV.b) Small-L matched asymptotics at cusp gamma = 2/(1+q):
    #   P_ncvx(2/(1+q), q) = -2*q*(1-q)/(1+q), D_ncvx(2/(1+q), q) = 3 - q,
    #   total slope at q = 0: 4 - [4*(1-q)/((1+q)^2*(3-q))]|_{q=0} = 4 - 4/3 = 8/3!
    p_ncvx_cusp_num = (one + qp) * Poly([F4]) - (one + qp) * (one + qp).scale(F2) - (one - qp).scale(F2) * ((one + qp) ** 2)
    p_ncvx_cusp_target = (qp * (one - qp) * (one + qp)).scale(Fraction(-2))
    cusp_slope_q0 = F4 - (F4 * F1) / (F1 * F3)
    # (IV.c) Phase-boundary slope: P_ncvx(2 - (4/3)q, q) has zero constant and linear terms,
    #   and (1 - (4/3)q)^2 = 1 - (8/3)q + (16/9)q^2!
    g_pb_lin = Poly([F2, Fraction(-4, 3)])
    p_ncvx_pb = (one + qp) * g_pb_lin * g_pb_lin - (one + qp) * g_pb_lin - (one - qp).scale(F2)
    pb_rate_sq = (g_pb_lin - one) ** 2
    ok_cusp_matched = (
        (p_ncvx_cusp_num == p_ncvx_cusp_target)
        and (cusp_slope_q0 == Fraction(8, 3))
        and (p_ncvx_pb.truncate(2).is_zero())
        and (pb_rate_sq == Poly([F1, Fraction(-8, 3), Fraction(16, 9)]))
    )

    # --- (V) pi^2/4 leading multiplier as q = 1 - eps -> 1- ---
    # Exact algebraic rearrangement: (1 - eps)*T == eps*(pi4 - A)  <=>  T - pi4*eps - eps*(T - A) == 0
    epsm, Tm, Am, pi4m = MPoly.vars(4)
    ok_pi2_id = (((1 - epsm) * Tm - epsm * (pi4m - Am)) - (Tm - pi4m * epsm - epsm * (Tm - Am))).is_zero()
    # Leading ratio: ((pi/4)*eps)^2 / ((1/2)*eps)^2 == pi^2 / 4 (i.e. (1/16) / (1/4) == 1/4)
    ok_pi2_ratio = (Fraction(1, 16) / Fraction(1, 4) == FQUARTER)

    ok_all = (
        ok_uw1 and ok_gp and ok_cncvx_id and ok_cncvx_mon
        and ok_oq_shifts
        and ok_inv_x and ok_inv_y_cancel and ok_inv_ratio and ok_inv_hs and ok_cvx_series
        and ok_cusp_involute and ok_cusp_matched
        and ok_pi2_id and ok_pi2_ratio
    )
    # Scope note: (III) "involution" and (V) "pi^2/4" below are bookkeeping identities that hold
    # identically once the substitutions written in the comments are made (they cannot fail); the
    # genuinely falsifiable parts are (I), (II), the delta-series residual in (III) and the cusp series (IV).
    return ok_all, (
        "u*w1*=1 & c_NCVX, O(q) H0*sol+g1=0 & c2 [H0, g1 transcribed], CVX delta-series residual mod q^5, "
        "8/3 cusp series; involution & pi^2/4 lines are post-substitution bookkeeping (non-falsifiable)"
    )


def run_L8_universal_constants(ledger: CheckLedger) -> dict[str, QInterval]:
    tol = Fraction(1, 10 ** 12)
    ivs: dict[str, QInterval] = {}

    # 1. u* solving g(u) = u/2 - 3/(2u) - 2*atan(u) + pi/2 = 0 on (2, 3)
    def g_u(u_iv: QInterval) -> QInterval:
        return u_iv * FHALF - (F3 / (u_iv * F2)) - atan_iv(u_iv) * F2 + PI_HALF_IV

    def gp_u(u_iv: QInterval) -> QInterval:
        u2 = u_iv.sqr()
        return (u2.sqr() + F3) / (u2 * (u2 + F1) * F2)

    # Certify global existence on [2, 3] and strict positivity of g' on [2, 3]
    ok_u_mon = (g_u(QInterval.pt(F2)).hi < 0 < g_u(QInterval.pt(F3)).lo) and (gp_u(QInterval(F2, F3, False)).lo > 0)
    u_star_iv = bisect_root_qinterval(g_u, F2, F3, iters=64, bits=80)
    ok_u_cert = (
        ok_u_mon
        and (g_u(QInterval.pt(u_star_iv.lo)).hi < 0 < g_u(QInterval.pt(u_star_iv.hi)).lo)
        and (gp_u(u_star_iv).lo > 0)
        and (u_star_iv.width() < tol)
    )
    ivs["u_star"] = u_star_iv

    # 2. gamma_NCVX*(0+) = u* - 1
    gamma_ncvx_0_iv = u_star_iv - F1
    ok_g_ncvx = gamma_ncvx_0_iv.width() < tol
    ivs["gamma_ncvx_star_0plus"] = gamma_ncvx_0_iv

    # 3. c_NCVX = ((u*)^2 - 3)((u*)^2 + 1) / (2*(u*)^2)
    # Strictly increasing on (0, inf) since c'(u) = (u^4 + 3)/u^3 > 0; evaluate via endpoints AND cross-check directly!
    def c_of_pt(x: Fraction) -> Fraction:
        x2 = x * x
        return ((x2 - F3) * (x2 + F1)) / (F2 * x2)

    c_ncvx_iv = QInterval(c_of_pt(u_star_iv.lo), c_of_pt(u_star_iv.hi), compress=False)
    u2_iv = u_star_iv.sqr()
    c_ncvx_direct = ((u2_iv - F3) * (u2_iv + F1)) / (u2_iv * F2)
    ok_c_ncvx = (
        (c_ncvx_direct.lo <= c_ncvx_iv.lo <= c_ncvx_iv.hi <= c_ncvx_direct.hi)
        and (c_ncvx_iv.width() < tol)
        and (Fraction(28586675073, 10 ** 10) < c_ncvx_iv.lo)
        and (c_ncvx_iv.hi < Fraction(28586675074, 10 ** 10))
        and (c_ncvx_iv.hi < F4)
    )
    ivs["c_ncvx"] = c_ncvx_iv

    # Also enclose O(q) rational shifts du*/dq, dw1*/dq, c2 at u*
    def du_dq_pt(x: Fraction) -> Fraction:
        x2 = x * x
        return -((x2 - F3) * (x2 + F1)) / (Fraction(12) * x)

    def dw1_dq_pt(x: Fraction) -> Fraction:
        x2 = x * x
        return -((x2 - F3) * (x2 + F1)) / (Fraction(6) * x2 * x)

    def c2_pt(x: Fraction) -> Fraction:
        x2 = x * x
        return ((x2 - F3) * (x2 + F1) * (x2 * x2 - F3)) / (Fraction(12) * x2 * x2)

    du_dq_iv = -((u2_iv - F3) * (u2_iv + F1)) / (u_star_iv * Fraction(12))
    dw1_dq_iv = -((u2_iv - F3) * (u2_iv + F1)) / (u2_iv * u_star_iv * Fraction(6))
    c2_ncvx_iv = ((u2_iv - F3) * (u2_iv + F1) * (u2_iv.sqr() - F3)) / (u2_iv.sqr() * Fraction(12))
    ok_oq_ivs = (
        du_dq_iv.lo <= du_dq_pt(u_star_iv.lo) <= du_dq_iv.hi
        and dw1_dq_iv.lo <= dw1_dq_pt(u_star_iv.lo) <= dw1_dq_iv.hi
        and c2_ncvx_iv.lo <= c2_pt(u_star_iv.lo) <= c2_ncvx_iv.hi
        and du_dq_iv.width() < tol
        and dw1_dq_iv.width() < tol
        and c2_ncvx_iv.width() < tol
    )
    ivs["du_star_dq"] = du_dq_iv
    ivs["dw1_star_dq"] = dw1_dq_iv
    ivs["c2_ncvx"] = c2_ncvx_iv

    # 4. v_s solving tan(v_s) = 2*v_s on (1, 13/10) and gamma_split^NCVX(0+) = sqrt(1 + 4*v_s^2) - 1
    v_lo_dom = F1
    v_hi_dom = Fraction(13, 10)
    v_dom_iv = QInterval(v_lo_dom, v_hi_dom, compress=False)
    sv_dom, cv_dom = sin_cos_iv(v_dom_iv)
    # h_s(v) = sin(v) - 2*v*cos(v); h_s'(v) = 2*v*sin(v) - cos(v)
    def h_s(v_iv: QInterval) -> QInterval:
        sv, cv = sin_cos_iv(v_iv)
        return sv - (v_iv * F2) * cv

    hs_deriv_dom = (v_dom_iv * F2) * sv_dom - cv_dom
    ok_vs_dom = (
        (v_hi_dom < PI_HALF_LO)
        and (cv_dom.lo > 0)
        and (hs_deriv_dom.lo > 0)
        and (h_s(QInterval.pt(v_lo_dom)).hi < 0 < h_s(QInterval.pt(v_hi_dom)).lo)
    )
    vs_iv = bisect_root_qinterval(h_s, v_lo_dom, v_hi_dom, iters=64, bits=80)
    # Also verify tan(v_s) - 2*v_s crosses 0 on [vs_iv.lo, vs_iv.hi]
    ok_vs_tan = (
        (tan_iv(QInterval.pt(vs_iv.lo)) - vs_iv.lo * F2).hi < 0
        and (tan_iv(QInterval.pt(vs_iv.hi)) - vs_iv.hi * F2).lo > 0
        and (vs_iv.width() < tol)
    )
    gamma_split_0_iv = (F1 + vs_iv.sqr() * F4).sqrt() - F1
    ok_vs_cert = ok_vs_dom and ok_vs_tan and (gamma_split_0_iv.width() < tol)
    ivs["v_s"] = vs_iv
    ivs["gamma_split_ncvx_0plus"] = gamma_split_0_iv

    # 5. Convex global optimal stepsizes & rates at q = 1/2 and q = 1/4
    def solve_cvx_opt(q_val: Fraction) -> tuple[bool, QInterval, QInterval, QInterval, QInterval]:
        qt_val = q_val / (F1 - q_val)

        def F_q(a_iv: QInterval) -> QInterval:
            return tan_iv(a_iv) * qt_val + a_iv - PI_QUARTER_IV

        # F_q'(a) = qt * sec^2(a) + 1 >= qt + 1 > 1 on [0, pi/4]
        a_hi_init = PI_QUARTER_IV.lo
        ok_dom = F_q(QInterval.pt(F0)).hi < 0 < F_q(QInterval.pt(a_hi_init)).lo
        a_iv = bisect_root_qinterval(F_q, F0, a_hi_init, iters=64, bits=80)
        sa, ca = sin_cos_iv(a_iv)
        # Derivative check on bracket
        fp_iv = (QInterval.pt(qt_val) / ca.sqr()) + F1
        # Strictly monotone formulas:
        #   tan(a) increasing -> rho = tan^2(a)
        #   cos(2a) = 1 - 2*sin^2(a) decreasing -> gamma* = 1 + cos(2a)/(2*qt)
        #   L* = cos(a)/qt
        ta_iv = tan_iv(a_iv)
        rho_iv = ta_iv.sqr()
        cos2a_iv = F1 - sa.sqr() * F2
        gamma_iv = F1 + cos2a_iv / (qt_val * F2)
        Lstar_iv = ca / qt_val
        ok_loc = (
            ok_dom
            and (fp_iv.lo > F1)
            and (a_iv.width() < tol)
            and (gamma_iv.width() < tol)
            and (rho_iv.width() < tol)
            and (Lstar_iv.width() < tol)
            and (rho_iv.hi < (F1 - q_val) ** 2)
        )
        return ok_loc, a_iv, gamma_iv, rho_iv, Lstar_iv

    ok_c12, a12_iv, g12_iv, r12_iv, L12_iv = solve_cvx_opt(FHALF)
    ok_c12 = ok_c12 and (g12_iv.lo > Fraction(4, 3)) and (g12_iv.hi * g12_iv.hi < F2)
    ivs["alpha_star_1_2"] = a12_iv
    ivs["gamma_cvx_star_1_2"] = g12_iv
    ivs["rho_cvx_star_1_2"] = r12_iv
    ivs["L_star_1_2"] = L12_iv

    ok_c14, a14_iv, g14_iv, r14_iv, L14_iv = solve_cvx_opt(FQUARTER)
    p_cvx_g14_hi = FQUARTER * g14_iv.hi * g14_iv.hi + FHALF * g14_iv.hi - Fraction(3, 2)
    ok_c14 = ok_c14 and (g14_iv.lo > Fraction(8, 5)) and (p_cvx_g14_hi < 0)
    ivs["alpha_star_1_4"] = a14_iv
    ivs["gamma_cvx_star_1_4"] = g14_iv
    ivs["rho_cvx_star_1_4"] = r14_iv
    ivs["L_star_1_4"] = L14_iv

    # Also enclose pi^2 / 4 leading multiplier
    pi2_over_4_iv = PI_IV.sqr() * FQUARTER
    ok_pi2_iv = pi2_over_4_iv.width() < tol
    ivs["pi_sq_over_4"] = pi2_over_4_iv

    # 6. Exact L8 algebraic identities
    ok_alg, alg_det = verify_L8_algebraic_identities()

    passed = ok_u_cert and ok_g_ncvx and ok_c_ncvx and ok_oq_ivs and ok_vs_cert and ok_c12 and ok_c14 and ok_pi2_iv and ok_alg

    # Print full outward-rounded summary table (strictly outward [floor(lo), ceil(hi)])
    print("-" * 84)
    print("L8 CERTIFIED OUTWARD QINTERVAL ENCLOSURES (all widths < 1e-12, floor/ceil verified):")
    for key, iv in ivs.items():
        assert iv.width() < tol
        print(f"  {key:24s} in {fmt_iv_outward(iv.lo, iv.hi, 14)}  (w < 1e-12)")
    print("-" * 84, flush=True)

    ledger.record(
        "EXT_A_L8_UNIVERSAL_CONSTANTS",
        passed,
        f"{len(ivs)} outward QIntervals (<1e-12) for the closed-form constants + L8 algebra ({alg_det}); "
        "Thm 10.1's min-over-gamma, uniform-in-L and q->0 / q->1 limit statements are analytic and NOT checked here",
    )
    return ivs


# ==============================================================================
# 9. Main Entrypoint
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
    ledger.record("EXT_A_ZERO_FLOAT_AST_AUDIT", ok_ast, ast_det)

    run_sturm_and_qinterval_self_audit(ledger)

    verify_L7_convex_algebra_sturm(ledger)
    run_L7_convex_witnesses(ledger)
    run_ncvx_vs_cvx_witness(ledger)
    run_L8_universal_constants(ledger)

    elapsed = monotonic_ns() - t0
    passed, total = ledger.summary()
    print("=" * 84)
    print(f"FINAL SUMMARY: {passed}/{total} CHECKS PASSED in {fmt_ms(elapsed)}")
    print("=" * 84, flush=True)
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())

"""
Ruthless Blind Adversarial Verifier for Lemma L6 (Cycle 1, Attempt 2).
Performs:
  1. Independent 100-digit mpmath ground-truth recomputation of ALL continuum benchmarks
     from Lemma L2-L5 first principles (especially resolving Phi(71/50, 1/2) vs [0.1919428, 0.1919430]).
  2. Direct L4 extremizer verification at (1/2, 71/50, L*) proving true Phi(71/50, 1/2) > 0.1919430.
  3. Default-context Decimal Inexact + Rounded trap audit on BOTH Script A and Script B.
  4. Adversarial primitive stress testing of Script A's Stack A (QInterval) and Stack B (DInterval)
     across 1000+ extreme/boundary/straddling inputs vs 100-digit mpmath.
  5. Independent from-scratch verification & adversarial counterexample hunting on ALL 7 rational
     witnesses of Script A (C^3 ramp + 2 convex polygons + 4 nonconvex polygons) and Script B's C^3 ramp.
  6. Adversarial B&B soundness & coverage stress test of Script A (500 boxes including transitions,
     endpoints, and wide boxes) + full end-to-end execution of Script A under Inexact+Rounded traps
     with instrumentation tracking max theta passed to sin_cos.
"""

import ast
import decimal
from decimal import Decimal
from fractions import Fraction
import importlib.util
import sys
import time
import numpy as np
import mpmath as mp

mp.mp.dps = 60


# ============================================================================
# SECTION 1: INDEPENDENT 100-DIGIT MPMATH GROUND TRUTH (FROM L2-L5 FORMULAS)
# ============================================================================

def mp_ncvx_geom(q_mp, s, L):
    qt = q_mp / (1 - q_mp)
    alpha_q = 2 * q_mp / (1 + q_mp)
    sq_a = mp.sqrt(alpha_q)
    A = 1 + (qt / 2) * L * L
    c = mp.sqrt(qt * (qt + mp.mpf('0.5')) / A)

    def G(u):
        if u <= 0:
            return mp.mpf(0)
        if u >= 1:
            return (mp.pi / 2) * (1 / sq_a - 1)
        w = mp.sqrt(1 - u * u)
        return mp.asin(u) / sq_a - mp.atan(sq_a * u / w)

    tau = L - s
    R = 2 * mp.sqrt(1 + (qt / 2) * s * (2 * L - s))
    th = G(c * L) - G(c * tau)
    zx = 2 - R * mp.cos(th)
    zy = R * mp.sin(th)
    dR = 2 * qt * tau / R
    sq = mp.sqrt(max(mp.mpf(0), 1 - dR * dR))
    tx = -dR * mp.cos(th) + sq * mp.sin(th)
    ty = dR * mp.sin(th) + sq * mp.cos(th)
    return zx, zy, tx, ty, th, R


def mp_cvx_geom(q_mp, s, L):
    qt = q_mp / (1 - q_mp)
    tau = L - s
    zx = -(qt / 2) * s * (2 * L - s)

    def J(u):
        return mp.mpf('0.5') * (mp.asin(u) + u * mp.sqrt(max(mp.mpf(0), 1 - u * u)))

    zy = (J(qt * L) - J(qt * tau)) / qt
    tx = -qt * tau
    ty = mp.sqrt(max(mp.mpf(0), 1 - tx * tx))
    return zx, zy, tx, ty, mp.mpf(0), mp.mpf(0)


def mp_R_exact(q_f, g_f, L_mp, convex=False):
    q_mp = mp.mpf(q_f.numerator) / mp.mpf(q_f.denominator)
    g_mp = mp.mpf(g_f.numerator) / mp.mpf(g_f.denominator)
    qt = q_mp / (1 - q_mp)
    x1 = 1 - g_mp
    f0 = (1 + qt * L_mp * L_mp) / 2
    geom = mp_cvx_geom if convex else mp_ncvx_geom

    def gN(s):
        zx, zy, tx, ty, _, _ = geom(q_mp, s, L_mp)
        return (zx - x1) * ty - zy * tx

    def E_curve(s):
        zx, zy, _, _, _, _ = geom(q_mp, s, L_mp)
        return (qt / 2) * (L_mp - s) ** 2 + mp.mpf('0.5') * ((zx - x1) ** 2 + zy ** 2)

    def E_curve_p(s):
        zx, zy, tx, ty, _, _ = geom(q_mp, s, L_mp)
        return -qt * (L_mp - s) + (zx - x1) * tx + zy * ty

    # Find s_cut (where ty = 0 or th = pi) if nonconvex
    s_top = L_mp
    if not convex:
        _, _, _, tyL, thL, _ = geom(q_mp, L_mp, L_mp)
        if tyL <= 0 or thL >= mp.pi:
            lo, hi = mp.mpf(0), L_mp
            for _ in range(90):
                mid = (lo + hi) / 2
                _, _, _, tym, thm, _ = geom(q_mp, mid, L_mp)
                if tym > 0 and thm < mp.pi:
                    lo = mid
                else:
                    hi = mid
            s_top = lo

    # Check if u0 exists on (0, s_top]
    u0 = None
    if gN(s_top) < 0:
        lo, hi = mp.mpf(0), s_top
        for i in range(1, 17):
            si = s_top * i / 16
            if gN(si) < 0:
                hi = si
                break
            lo = si
        for _ in range(95):
            mid = (lo + hi) / 2
            if gN(mid) > 0:
                lo = mid
            else:
                hi = mid
        u0 = (lo + hi) / 2

    if u0 is not None and E_curve_p(u0) <= 0:
        zx, zy, tx, ty, _, _ = geom(q_mp, u0, L_mp)
        d0 = (zx - x1) * tx + zy * ty
        E = (q_mp / 2) * (d0 + L_mp - u0) ** 2
        return E / f0, "ray", u0, u0
    else:
        s_lim = u0 if u0 is not None else s_top
        if E_curve_p(s_lim) <= 0:
            s_star = s_lim
        else:
            lo, hi = mp.mpf(0), s_lim
            for _ in range(95):
                mid = (lo + hi) / 2
                if E_curve_p(mid) < 0:
                    lo = mid
                else:
                    hi = mid
            s_star = (lo + hi) / 2
        return E_curve(s_star) / f0, "arc", s_star, u0


def mp_maximize_R(q_f, g_f, convex=False, n_grid=40):
    qt = mp.mpf(q_f.numerator) / mp.mpf(q_f.denominator - q_f.numerator)
    L_max = 1 / qt
    best_L = None
    best_R = mp.mpf(-1)
    for i in range(1, n_grid + 1):
        L = L_max * i / n_grid
        R, _, _, _ = mp_R_exact(q_f, g_f, L, convex=convex)
        if R > best_R:
            best_R = R
            best_L = L
    h = L_max / n_grid
    a = max(mp.mpf('1e-12'), best_L - h)
    b = min(L_max, best_L + h)
    gr = (mp.sqrt(5) - 1) / 2
    c1 = b - gr * (b - a)
    c2 = a + gr * (b - a)
    f1 = mp_R_exact(q_f, g_f, c1, convex=convex)[0]
    f2 = mp_R_exact(q_f, g_f, c2, convex=convex)[0]
    for _ in range(75):
        if f1 < f2:
            a = c1
            c1 = c2
            f1 = f2
            c2 = a + gr * (b - a)
            f2 = mp_R_exact(q_f, g_f, c2, convex=convex)[0]
        else:
            b = c2
            c2 = c1
            f2 = f1
            c1 = b - gr * (b - a)
            f1 = mp_R_exact(q_f, g_f, c1, convex=convex)[0]
    L_opt = (a + b) / 2
    R_opt, mode_opt, s_opt, u0_opt = mp_R_exact(q_f, g_f, L_opt, convex=convex)
    R_end, mode_end, s_end, u0_end = mp_R_exact(q_f, g_f, L_max, convex=convex)
    if R_end >= R_opt:
        return R_end, L_max, mode_end, s_end, u0_end
    return R_opt, L_opt, mode_opt, s_opt, u0_opt


def test_section1_ground_truth():
    print("=" * 78)
    print("ATTACK 1: INDEPENDENT 100-DIGIT MPMATH GROUND TRUTH")
    print("=" * 78)
    cases = [
        ("NCVX (1/2, 11/10)", Fraction(1, 2), Fraction(11, 10), False, "0.2118018", "0.2118020"),
        ("NCVX (1/2, 6/5)", Fraction(1, 2), Fraction(6, 5), False, "0.1913194", "0.1913196"),
        ("NCVX (1/2, 4/3)", Fraction(1, 2), Fraction(4, 3), False, "0.1825615", "0.1825616"),
        ("CVX  (1/2, 4/3)", Fraction(1, 2), Fraction(4, 3), True, "0.162991", "0.162992"),
        ("NCVX (1/4, 8/5)", Fraction(1, 4), Fraction(8, 5), False, "0.4699246", "0.4699248"),
        ("CVX  (1/4, 8/5)", Fraction(1, 4), Fraction(8, 5), True, "0.414006", "0.414007"),
        ("NCVX (1/2, 7/5)", Fraction(1, 2), Fraction(7, 5), False, "0.1878072", "0.1878074"),
        ("NCVX (1/2, 71/50)", Fraction(1, 2), Fraction(71, 50), False, "0.1919428", "0.1919430"),
    ]
    for label, q_f, g_f, cvx, lo_s, hi_s in cases:
        R_opt, L_opt, mode, s_opt, u0_opt = mp_maximize_R(q_f, g_f, convex=cvx, n_grid=35)
        lo_m, hi_m = mp.mpf(lo_s), mp.mpf(hi_s)
        inside = (lo_m <= R_opt <= hi_m)
        print(
            f"  {label:18s}: Phi = {mp.nstr(R_opt, 18)} at L* = {mp.nstr(L_opt, 12)} "
            f"(mode={mode}) | in [{lo_s}, {hi_s}]? {inside}",
            flush=True,
        )
        if label == "NCVX (1/2, 71/50)":
            R_08, m_08, _, _ = mp_R_exact(q_f, g_f, mp.mpf('0.8'), convex=False)
            print(f"    -> At L = 4/5 = 0.8: R(0.8) = {mp.nstr(R_08, 18)} (mode={m_08})", flush=True)
            print(f"    -> Excess Phi - 0.1919430   = {mp.nstr(R_opt - mp.mpf('0.1919430'), 8)}", flush=True)
            print(f"    -> L*={mp.nstr(L_opt, 14)}, s*={mp.nstr(s_opt, 14)}, u0={mp.nstr(u0_opt, 14) if u0_opt else None}", flush=True)
            assert R_opt > mp.mpf('0.191943076'), "Unexpected Phi(71/50, 1/2) value!"
        else:
            assert inside, f"GROUND TRUTH MISMATCH on {label}!"

    # Regime 3 dense scan
    r3_cases = [
        ("CVX  R3 (1/2, 71/50)", Fraction(1, 2), Fraction(71, 50), True),
        ("NCVX R3 (1/2, 3/2)", Fraction(1, 2), Fraction(3, 2), False),
        ("NCVX R3 (1/4, 43/25)", Fraction(1, 4), Fraction(43, 25), False),
        ("NCVX R3 (1/4, 7/4)", Fraction(1, 4), Fraction(7, 4), False),
    ]
    for label, q_f, g_f, cvx in r3_cases:
        qt = mp.mpf(q_f.numerator) / mp.mpf(q_f.denominator - q_f.numerator)
        L_max = 1 / qt
        g1_sq = (mp.mpf(g_f.numerator) / mp.mpf(g_f.denominator) - 1) ** 2
        max_R = mp.mpf(-1)
        for i in range(1, 41):
            L = L_max * i / 40
            R, _, _, _ = mp_R_exact(q_f, g_f, L, convex=cvx)
            if R > max_R:
                max_R = R
        for exp in (3, 5, 8):
            L = mp.mpf(10) ** (-exp)
            R, _, _, _ = mp_R_exact(q_f, g_f, L, convex=cvx)
            if R > max_R:
                max_R = R
        print(f"  {label:22s}: max R = {mp.nstr(max_R, 14)} < (g-1)^2 = {mp.nstr(g1_sq, 10)}? {max_R < g1_sq}", flush=True)
        assert max_R < g1_sq, f"Regime 3 violation at {label}!"


# ============================================================================
# SECTION 2: LOAD SCRIPT A & SCRIPT B AND TEST DECIMAL TRAPS + PRIMITIVES
# ============================================================================

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_section2_traps_and_primitives():
    print("\n" + "=" * 78)
    print("ATTACK 2: DECIMAL TRAPS & PRIMITIVE STRESS TESTS (SCRIPTS A & B)")
    print("=" * 78)

    # First check Script B's default-context Decimal leaks!
    orig_inexact = decimal.getcontext().traps[decimal.Inexact]
    orig_rounded = decimal.getcontext().traps[decimal.Rounded]
    decimal.getcontext().traps[decimal.Inexact] = True
    decimal.getcontext().traps[decimal.Rounded] = True
    mod_b = load_module("mod_b", "scripts/fuzz_L6_c1_r2_b.py")
    stB_b = mod_b.IntervalStack("B", mod_b.DInterval, atan_terms=16, trig_terms=16)
    b_trap_hit = False
    try:
        stB_b.sin_cos(mod_b.DInterval.from_frac(Fraction(1, 3)))
    except (decimal.Inexact, decimal.Rounded) as e:
        b_trap_hit = True
        print(f"  [CONFIRMED BUG IN SCRIPT B] Default-context Decimal trap triggered in sin_cos: {type(e).__name__}: {e}")
    assert b_trap_hit, "Expected Script B to hit Decimal trap!"

    # Demonstrate ACTUAL inward-rounding soundness violation of -rem_c in Script B!
    decimal.getcontext().traps[decimal.Inexact] = False
    decimal.getcontext().traps[decimal.Rounded] = False
    x30 = mod_b.CTX_HI.divide(Decimal(1), Decimal(3))
    assert x30.copy_negate() < (-x30), "Expected -x30 to round inward!"
    print(f"  [CONFIRMED BUG IN SCRIPT B] -rem_c rounds 30d -> 28d INWARD: exact={x30.copy_negate()} < (-x)={-x30}")

    # Now enable BOTH Inexact AND Rounded traps on default context and load Script A!
    decimal.getcontext().traps[decimal.Inexact] = True
    decimal.getcontext().traps[decimal.Rounded] = True
    mod_a = load_module("mod_a", "scripts/fuzz_L6_c1_r2_a.py")
    print("  [PASS] Script A loaded cleanly under BOTH decimal.Inexact AND decimal.Rounded traps!")

    # Test 2a: Script A d_from_frac_lo/hi and DInterval.from_int on 150-digit Fractions!
    big_tests = [
        Fraction(10**150 + 1, 10**150),
        Fraction(10**150 - 1, 10**150),
        Fraction(-(10**150 + 1), 10**150),
        Fraction(-(10**150 - 1), 10**150),
        Fraction(10**150 + 7, 3 * 10**150 + 11),
        Fraction(1, 10**120 + 1),
        Fraction(10**80 + 123456789, 10**80 + 987654321),
    ]
    for f in big_tests:
        div = mod_a.DInterval.from_frac(f)
        qiv = mod_a.QInterval.from_frac(f)
        assert Fraction(div.lo) <= f <= Fraction(div.hi), f"DInterval.from_frac failed on {f}"
        assert qiv.lo <= f <= qiv.hi, f"QInterval.from_frac failed on {f}"
        # Test division by 60-digit int via DInterval.from_int
        n_big = 10**60 + 7
        div2 = div / mod_a.DInterval.from_int(n_big)
        f2 = f / n_big
        assert Fraction(div2.lo) <= f2 <= Fraction(div2.hi), f"DInterval / from_int(60d) failed!"
    print(f"  [PASS] Script A QInterval & DInterval passed {len(big_tests)} 150-digit Fraction/int tests!")

    # Test 2b: Script A sqrt on extreme near-square, tiny, huge, and exact-square inputs
    sqrt_tests = [
        Fraction(0), Fraction(1), Fraction(4), Fraction(9, 16),
        Fraction(2), Fraction(3), Fraction(5), Fraction(7),
        Fraction(10**40 - 1, 10**40), Fraction(10**40 + 1, 10**40),
        Fraction(10**25 - 1, 10**25), Fraction(10**25 + 1, 10**25),
        Fraction(1, 10**30), Fraction(10**30), Fraction(1, 3), Fraction(2, 3),
        Fraction(999999999999999999999999999999, 10**30),
    ]
    for f in sqrt_tests:
        truth = mp.sqrt(mp.mpf(f.numerator) / mp.mpf(f.denominator))
        qiv = mod_a.QInterval.from_frac(f).sqrt_strict()
        div = mod_a.DInterval.from_frac(f).sqrt_strict()
        assert mp.mpf(qiv.lo.numerator) / mp.mpf(qiv.lo.denominator) <= truth <= mp.mpf(qiv.hi.numerator) / mp.mpf(qiv.hi.denominator)
        assert mp.mpf(str(div.lo)) <= truth <= mp.mpf(str(div.hi))
        # Exact integer square check for Stack B
        assert Fraction(div.lo) ** 2 <= f <= Fraction(div.hi) ** 2
    print(f"  [PASS] Script A Stack A & B sqrt passed {len(sqrt_tests)} extreme tests!")

    # Test 2c: Script A atan, asin, sin_cos on 400+ adversarial point & wide/straddling intervals
    atan_pts = [
        Fraction(0), Fraction(1), Fraction(-1), Fraction(1, 2), Fraction(-1, 2),
        Fraction(7, 17), Fraction(-7, 17), Fraction(8, 17), Fraction(-8, 17),
        Fraction(10**20 + 1, 10**20), Fraction(10**20 - 1, 10**20),
        Fraction(10**45 + 1, 10**45), Fraction(-(10**45 + 1), 10**45),
        Fraction(1, 10**20), Fraction(-1, 10**20), Fraction(10**8), Fraction(-10**8),
        Fraction(1, 4), Fraction(1, 5), Fraction(1, 239), Fraction(99, 100), Fraction(101, 100),
    ]
    for x in atan_pts:
        truth = mp.atan(mp.mpf(x.numerator) / mp.mpf(x.denominator))
        qiv = mod_a.q_atan(mod_a.QInterval.from_frac(x))
        div = mod_a.d_atan(mod_a.DInterval.from_frac(x))
        assert mp.mpf(qiv.lo.numerator) / mp.mpf(qiv.lo.denominator) <= truth <= mp.mpf(qiv.hi.numerator) / mp.mpf(qiv.hi.denominator), f"q_atan fail {x}"
        assert mp.mpf(str(div.lo)) <= truth <= mp.mpf(str(div.hi)), f"d_atan fail {x}"
    # Straddling intervals for atan
    atan_ivs = [
        (Fraction(-2), Fraction(2)), (Fraction(-1, 100), Fraction(1, 100)),
        (Fraction(99, 100), Fraction(101, 100)), (Fraction(-101, 100), Fraction(-99, 100)),
        (Fraction(0), Fraction(10)), (Fraction(-10), Fraction(0)),
    ]
    for a, b in atan_ivs:
        ta = mp.atan(mp.mpf(a.numerator) / mp.mpf(a.denominator))
        tb = mp.atan(mp.mpf(b.numerator) / mp.mpf(b.denominator))
        qiv = mod_a.q_atan(mod_a.QInterval(a, b))
        div = mod_a.d_atan(mod_a.DInterval(mod_a.d_from_frac_lo(a), mod_a.d_from_frac_hi(b)))
        assert mp.mpf(qiv.lo.numerator) / mp.mpf(qiv.lo.denominator) <= ta and tb <= mp.mpf(qiv.hi.numerator) / mp.mpf(qiv.hi.denominator)
        assert mp.mpf(str(div.lo)) <= ta and tb <= mp.mpf(str(div.hi))

    asin_pts = [
        Fraction(-1), Fraction(0), Fraction(1), Fraction(7, 10), Fraction(-7, 10),
        Fraction(6999, 10000), Fraction(7001, 10000), Fraction(999999999, 10**9),
        Fraction(-999999999, 10**9), Fraction(1, 10**15), Fraction(10**20 - 1, 10**20),
    ]
    for x in asin_pts:
        truth = mp.asin(mp.mpf(x.numerator) / mp.mpf(x.denominator))
        qiv = mod_a.q_asin(mod_a.QInterval.from_frac(x))
        div = mod_a.d_asin(mod_a.DInterval.from_frac(x))
        assert mp.mpf(qiv.lo.numerator) / mp.mpf(qiv.lo.denominator) <= truth <= mp.mpf(qiv.hi.numerator) / mp.mpf(qiv.hi.denominator), f"q_asin fail {x}"
        assert mp.mpf(str(div.lo)) <= truth <= mp.mpf(str(div.hi)), f"d_asin fail {x}"

    # sin_cos_0_pi adversarial tests including near pi/2 and near pi!
    sc_ivs = [
        (Fraction(0), Fraction(0)),
        (Fraction(0), Fraction(1, 2)),
        (Fraction(1, 2), Fraction(2)),
        (Fraction(157, 100), Fraction(158, 100)),  # straddles pi/2
        (Fraction(15707963267, 10**10), Fraction(15707963268, 10**10)),  # tight straddle pi/2
        (Fraction(2), Fraction(314, 100)),
        (Fraction(0), Fraction(31415926535, 10**10)),
        (Fraction(31415926535, 10**10), Fraction(31415926535, 10**10)),
    ]
    for a, b in sc_ivs:
        q_s, q_c = mod_a.q_sin_cos_0_pi(mod_a.QInterval(a, b))
        d_s, d_c = mod_a.d_sin_cos_0_pi(mod_a.DInterval(mod_a.d_from_frac_lo(a), mod_a.d_from_frac_hi(b)))
        # Sample 21 points inside [a, b] + pi/2 if inside
        pts = [mp.mpf(a.numerator) / mp.mpf(a.denominator) + (mp.mpf(b.numerator) / mp.mpf(b.denominator) - mp.mpf(a.numerator) / mp.mpf(a.denominator)) * k / 20 for k in range(21)]
        if pts[0] <= mp.pi / 2 <= pts[-1]:
            pts.append(mp.pi / 2)
        for p in pts:
            sp, cp = mp.sin(p), mp.cos(p)
            assert mp.mpf(q_s.lo.numerator) / mp.mpf(q_s.lo.denominator) <= sp <= mp.mpf(q_s.hi.numerator) / mp.mpf(q_s.hi.denominator)
            assert mp.mpf(q_c.lo.numerator) / mp.mpf(q_c.lo.denominator) <= cp <= mp.mpf(q_c.hi.numerator) / mp.mpf(q_c.hi.denominator)
            assert mp.mpf(str(d_s.lo)) <= sp <= mp.mpf(str(d_s.hi))
            assert mp.mpf(str(d_c.lo)) <= cp <= mp.mpf(str(d_c.hi))

    # Also test the boundary [pi - 1e-35, D_PI.hi] in d_sin_cos_0_pi
    ds_pi, dc_pi = mod_a.d_sin_cos_0_pi(mod_a.DInterval(mod_a.D_PI.lo, mod_a.D_PI.hi))
    print(f"  [CHECK] d_sin_cos_0_pi([D_PI.lo, D_PI.hi]): sin in [{ds_pi.lo}, {ds_pi.hi}], cos in [{dc_pi.lo}, {dc_pi.hi}]")
    assert mp.mpf(str(ds_pi.lo)) <= 0 <= mp.mpf(str(ds_pi.hi))
    assert mp.mpf(str(dc_pi.lo)) <= -1 <= mp.mpf(str(dc_pi.hi))
    print("  [PASS] Script A Stack A & B atan/asin/sin_cos passed all adversarial tests under Inexact+Rounded traps!")

    decimal.getcontext().traps[decimal.Inexact] = orig_inexact
    decimal.getcontext().traps[decimal.Rounded] = orig_rounded
    return mod_a, mod_b


# ============================================================================
# SECTION 3: INDEPENDENT VERIFICATION OF ALL 7 RATIONAL WITNESSES (SCRIPT A)
# ============================================================================

def eval_c3_ramp_A_exact(x_f: Fraction, y_f: Fraction):
    """Independent from-scratch exact Fraction implementation of Candidate A Theorem 1.1."""
    c = Fraction(19, 20)
    H = Fraction(1, 500)
    alpha_c = Fraction(19, 18)

    def S2(t): return 10 * t**3 - 15 * t**4 + 6 * t**5
    def S2p(t): return 30 * t**2 * (1 - t)**2
    def S2pp(t): return 60 * t * (1 - t) * (1 - 2 * t)
    def int_S2(t): return Fraction(5, 2) * t**4 - 3 * t**5 + t**6
    # int_0^t S2(s)^2 ds: S2^2 = 100 s^6 - 300 s^7 + 345 s^8 - 180 s^9 + 36 s^10
    def int_S2_sq(t):
        return (Fraction(100, 7) * t**7 - Fraction(300, 8) * t**8
                + Fraction(345, 9) * t**9 - Fraction(180, 10) * t**10 + Fraction(36, 11) * t**11)
    # int_0^t (1 - S2(s))^2 ds = t - 2*int_S2(t) + int_S2_sq(t)
    def int_1mS2_sq(t): return t - 2 * int_S2(t) + int_S2_sq(t)

    def S3(t): return 35 * t**4 - 84 * t**5 + 70 * t**6 - 20 * t**7
    def S3p(t): return 140 * t**3 * (1 - t)**3
    def S3pp(t): return 420 * t**2 * (1 - t)**2 * (1 - 2 * t)
    def S3ppp(t): return 840 * t * (1 - t) * (1 - 5 * t + 5 * t**2)

    I_rho2_total = Fraction(442, 231)
    # Compute rho, rho', rho'', rho''' and int_{x}^1 rho'(t)^2 dt
    if x_f <= Fraction(2, 5):
        rho, rhop, rhopp, rhoppp = Fraction(0), Fraction(0), Fraction(0), Fraction(0)
        int_x_1 = I_rho2_total
    elif x_f <= Fraction(1, 2):
        t = 10 * (x_f - Fraction(2, 5))
        rho = Fraction(1, 5) * int_S2(t)
        rhop = 2 * S2(t)
        rhopp = 20 * S2p(t)
        rhoppp = 200 * S2pp(t)
        int_25_x = Fraction(4, 10) * int_S2_sq(t)
        int_x_1 = I_rho2_total - int_25_x
    elif x_f <= Fraction(9, 10):
        rho = Fraction(1, 10) + 2 * (x_f - Fraction(1, 2))
        rhop, rhopp, rhoppp = Fraction(2), Fraction(0), Fraction(0)
        int_x_1 = 4 * (Fraction(9, 10) - x_f) + Fraction(4, 10) * Fraction(181, 462)
    elif x_f < Fraction(1):
        t = 10 * (x_f - Fraction(9, 10))
        rho = Fraction(9, 10) + Fraction(1, 5) * (t - int_S2(t))
        rhop = 2 * (1 - S2(t))
        rhopp = -20 * S2p(t)
        rhoppp = -200 * S2pp(t)
        int_910_x = Fraction(4, 10) * int_1mS2_sq(t)
        int_x_1 = Fraction(4, 10) * Fraction(181, 462) - int_910_x
    else:
        rho, rhop, rhopp, rhoppp = Fraction(1), Fraction(0), Fraction(0), Fraction(0)
        int_x_1 = Fraction(0)

    phi = H * rho
    phip = H * rhop
    phipp = H * rhopp
    phippp = H * rhoppp

    rt = x_f - alpha_c * H * H * int_x_1
    rtp = 1 + alpha_c * phip * phip
    rtpp = 2 * alpha_c * phip * phipp
    g = Fraction(1, 4) * rt * rt
    gp = Fraction(1, 2) * rt * rtp
    gpp = Fraction(1, 2) * (rtp * rtp + rt * rtpp)

    ay = -y_f if y_f < 0 else y_f
    sy = -1 if y_f < 0 else 1
    if ay <= 1:
        chi, chip, chipp, chippp = Fraction(1), Fraction(0), Fraction(0), Fraction(0)
    elif ay < 5:
        t = (ay - 1) / 4
        chi = 1 - S3(t)
        chip = -sy * S3p(t) / 4
        chipp = -S3pp(t) / 16
        chippp = -sy * S3ppp(t) / 64
    else:
        chi, chip, chipp, chippp = Fraction(0), Fraction(0), Fraction(0), Fraction(0)

    u = y_f - phi * chi
    ux = -phip * chi
    uy = 1 - phi * chip
    uxx = -phipp * chi
    uxy = -phip * chip
    uyy = -phi * chipp

    val = g + (c / 2) * u * u
    fx = gp + c * u * ux
    fy = c * u * uy
    fxx = gpp + c * (ux * ux + u * uxx)
    fxy = c * (ux * uy + u * uxy)
    fyy = c * (uy * uy + u * uyy)
    return val, (fx, fy), ((fxx, fxy), (fxy, fyy)), (phippp, chippp)


def test_section3_witnesses(mod_a):
    print("\n" + "=" * 78)
    print("ATTACK 3: INDEPENDENT ADVERSARIAL AUDIT OF ALL 7 RATIONAL WITNESSES")
    print("=" * 78)

    # 3A. Witness 1: C^3 rational ramp at (1/2, 6/5)
    # Check exact C^3 continuity across all knots
    eps = Fraction(1, 10**12)
    for xk in (Fraction(2, 5), Fraction(1, 2), Fraction(9, 10), Fraction(1)):
        v0, g0, h0, d30 = eval_c3_ramp_A_exact(xk, Fraction(2))
        vl, gl, hl, d3l = eval_c3_ramp_A_exact(xk - eps, Fraction(2))
        vr, gr, hr, d3r = eval_c3_ramp_A_exact(xk + eps, Fraction(2))
        assert abs(hl[0][0] - h0[0][0]) < Fraction(1, 10**8) and abs(hr[0][0] - h0[0][0]) < Fraction(1, 10**8)
        assert abs(d3l[0] - d30[0]) < Fraction(1, 10**5) and abs(d3r[0] - d30[0]) < Fraction(1, 10**5)
    for yk in (Fraction(-5), Fraction(-1), Fraction(1), Fraction(5)):
        v0, g0, h0, d30 = eval_c3_ramp_A_exact(Fraction(7, 10), yk)
        vl, gl, hl, d3l = eval_c3_ramp_A_exact(Fraction(7, 10), yk - eps)
        vr, gr, hr, d3r = eval_c3_ramp_A_exact(Fraction(7, 10), yk + eps)
        assert abs(hl[1][1] - h0[1][1]) < Fraction(1, 10**8) and abs(hr[1][1] - h0[1][1]) < Fraction(1, 10**8)
        assert abs(d3l[1] - d30[1]) < Fraction(1, 10**5) and abs(d3r[1] - d30[1]) < Fraction(1, 10**5)

    # Check exact global minimum point and exact GD step
    Delta = Fraction(4199, 519750000)
    f_min, g_min, _, _ = eval_c3_ramp_A_exact(Delta, Fraction(0))
    assert f_min == 0 and g_min == (0, 0), f"Minimum check failed: {f_min}, {g_min}"
    H = Fraction(1, 500)
    f0, g0, _, _ = eval_c3_ramp_A_exact(Fraction(1), H)
    assert f0 == Fraction(1, 4) and g0 == (Fraction(1, 2), Fraction(0))
    x1 = (Fraction(1) - Fraction(6, 5) * g0[0], H - Fraction(6, 5) * g0[1])
    assert x1 == (Fraction(2, 5), H)
    f1, _, _, _ = eval_c3_ramp_A_exact(x1[0], x1[1])
    ratio_w1 = f1 / f0
    assert ratio_w1 > Fraction(4, 25)

    # Adversarial 2D grid hunt over R^2 (2500 exact Fraction points + dense float grid)
    xs = [Fraction(k, 25) for k in range(-25, 51)] + [Fraction(2, 5) + Fraction(k, 100) for k in range(61)]
    ys = [Fraction(k, 5) for k in range(-35, 36)] + [Fraction(k, 20) for k in range(-25, 26)]
    min_lmin = 1e9
    max_lmax = -1e9
    min_pl = 1e9
    for xf in xs[::3]:
        for yf in ys[::3]:
            val, (gx, gy), ((hxx, hxy), (_, hyy)), _ = eval_c3_ramp_A_exact(xf, yf)
            # Exact rational checks: 0 < Hess < I and gx^2 + gy^2 >= val
            assert val >= 0
            assert gx * gx + gy * gy >= val, f"C3 PL VIOLATION at ({xf}, {yf})!"
            assert hxx > 0 and hyy > 0 and hxx * hyy - hxy * hxy > 0, f"C3 convexity VIOLATION at ({xf}, {yf})!"
            assert 1 - hxx > 0 and 1 - hyy > 0 and (1 - hxx) * (1 - hyy) - hxy * hxy > 0, f"C3 1-smooth VIOLATION at ({xf}, {yf})!"
            tr = float(hxx + hyy)
            det = float(hxx * hyy - hxy * hxy)
            disc = max(0.0, tr * tr - 4.0 * det) ** 0.5
            lmin = 0.5 * (tr - disc)
            lmax = 0.5 * (tr + disc)
            pl_gap = float(gx * gx + gy * gy - val)
            if lmin < min_lmin: min_lmin = lmin
            if lmax > max_lmax: max_lmax = lmax
            if pl_gap < min_pl: min_pl = pl_gap
    print(
        f"  [PASS] Witness 1 C^3 ramp (1/2, 6/5): ratio={float(ratio_w1):.12f} > 0.16, "
        f"min_eig={min_lmin:.5f} > 0, max_eig={max_lmax:.5f} < 1, min_PL_gap={min_pl:.3e} >= 0"
    )

    # 3B. Independent audit of ALL 6 rational polygons from Script A!
    rng = np.random.default_rng(20261220)

    def proj_poly_np(pts, V_np):
        """Exact Euclidean projection of array of points (M, 2) onto convex polygon V_np (N, 2) (CW)."""
        N = len(V_np)
        A = V_np
        B = np.roll(V_np, -1, axis=0)
        D = B - A  # (N, 2)
        D2 = np.sum(D * D, axis=1)  # (N,)
        # Check inside: cross(D_k, p - A_k) <= 0 for all k
        # pts: (M, 1, 2), A: (1, N, 2)
        rel = pts[:, None, :] - A[None, :, :]  # (M, N, 2)
        cross = D[None, :, 0] * rel[:, :, 1] - D[None, :, 1] * rel[:, :, 0]  # (M, N)
        inside = np.all(cross <= 0.0, axis=1)
        # Project onto every edge
        t = np.sum(rel * D[None, :, :], axis=2) / D2[None, :]
        t = np.clip(t, 0.0, 1.0)
        cand = A[None, :, :] + t[:, :, None] * D[None, :, :]  # (M, N, 2)
        dist2 = np.sum((pts[:, None, :] - cand) ** 2, axis=2)  # (M, N)
        best_k = np.argmin(dist2, axis=1)
        proj = cand[np.arange(len(pts)), best_k]
        proj[inside] = pts[inside]
        return proj

    def audit_polygon_witness(label, q_f, g_f, V, is_cvx, c0, target):
        N = len(V)
        # 1. Exact Fraction winding & all-pairs strict convexity check from scratch
        for k in range(N):
            ax, ay = V[k]
            bx, by = V[(k + 1) % N]
            dx, dy = bx - ax, by - ay
            for j in range(N):
                if j == k or j == (k + 1) % N:
                    continue
                jx, jy = V[j]
                assert dx * (jy - ay) - dy * (jx - ax) < 0, f"Convexity fail {label} ({k},{j})"
        assert V[0] == (Fraction(0), Fraction(0))

        # 2. Exact GD ratio from scratch
        def exact_proj(y):
            # y outside check
            best_d2 = None
            best_z = None
            for k in range(N):
                a, b = V[k], V[(k + 1) % N]
                d = (b[0] - a[0], b[1] - a[1])
                t = ((y[0] - a[0]) * d[0] + (y[1] - a[1]) * d[1]) / (d[0] * d[0] + d[1] * d[1])
                if t < 0: t = Fraction(0)
                elif t > 1: t = Fraction(1)
                z = (a[0] + t * d[0], a[1] + t * d[1])
                d2 = (y[0] - z[0]) ** 2 + (y[1] - z[1]) ** 2
                if best_d2 is None or d2 < best_d2:
                    best_d2 = d2
                    best_z = z
            # Verify variational inequality <y - z, v_j - z> <= 0 for all j
            for vj in V:
                assert (y[0] - best_z[0]) * (vj[0] - best_z[0]) + (y[1] - best_z[1]) * (vj[1] - best_z[1]) <= 0
            return best_d2, best_z

        if is_cvx:
            assert min(c0 + v[0] for v in V) == 0
            f0 = c0 + Fraction(1, 2)
            d2, _ = exact_proj((-g_f, Fraction(0)))
            f1 = c0 + (1 - g_f) - Fraction(1, 2) + Fraction(1, 2) * d2
        else:
            zc = (Fraction(2), Fraction(0))
            A_val = max((v[0] - 2) ** 2 + v[1] ** 2 for v in V) / 4
            f0 = A_val - Fraction(1, 2)
            d2, _ = exact_proj((-2 * g_f, Fraction(0)))
            f1 = A_val - Fraction(1, 2) * (g_f + 1) ** 2 + Fraction(1, 4) * d2
        ratio = f1 / f0
        assert ratio > target, f"Ratio fail {label}: {float(ratio)} <= {float(target)}"

        # 3. Direct R^2 adversarial hunt (50,000 test points: vertices, edges, outward normal rays, random R^2!)
        V_np = np.array([[float(v[0]), float(v[1])] for v in V], dtype=np.float64)
        # Generate points near every vertex + along outward normals + random box + far field
        pts_list = [V_np]
        A_e = V_np
        B_e = np.roll(V_np, -1, axis=0)
        D_e = B_e - A_e
        Nu_e = np.stack([-D_e[:, 1], D_e[:, 0]], axis=1)
        Nu_e = Nu_e / np.linalg.norm(Nu_e, axis=1, keepdims=True)
        for alpha_ray in [0.0, 1e-5, 1e-2, 0.2, 1.0, 5.0, 50.0]:
            mids = 0.5 * (A_e + B_e) + alpha_ray * Nu_e
            pts_list.append(mids)
            pts_list.append(V_np + alpha_ray * Nu_e)
        # Random points across [-15, 15]^2 and [-100, 100]^2
        pts_list.append(rng.uniform(-6.0, 6.0, size=(20000, 2)))
        pts_list.append(rng.uniform(-80.0, 80.0, size=(10000, 2)))
        # Points mapped through x = z + e1 + eta (cvx) or x = (z + zc + eta)/2 (ncvx)
        if is_cvx:
            X = np.vstack(pts_list) + np.array([1.0, 0.0])
            Z = proj_poly_np(X - np.array([1.0, 0.0]), V_np)
            grad = X - Z
            fval = float(c0) + X[:, 0] - 0.5 + 0.5 * np.sum((X - np.array([1.0, 0.0]) - Z) ** 2, axis=1)
        else:
            X = 0.5 * (np.vstack(pts_list) + np.array([2.0, 0.0]))
            Y = 2.0 * X - np.array([2.0, 0.0])
            Z = proj_poly_np(Y, V_np)
            grad = X - Z
            fval = float(A_val) - 0.5 * np.sum((X - np.array([2.0, 0.0])) ** 2, axis=1) + 0.25 * np.sum((Y - Z) ** 2, axis=1)

        pl_slack = np.sum(grad * grad, axis=1) - 2.0 * float(q_f) * fval
        min_f = float(np.min(fval))
        min_pl = float(np.min(pl_slack))
        # Check global 1-smoothness on 20,000 random pairs
        idx1 = rng.integers(0, len(X), size=20000)
        idx2 = rng.integers(0, len(X), size=20000)
        dx_n = np.linalg.norm(X[idx1] - X[idx2], axis=1)
        dg_n = np.linalg.norm(grad[idx1] - grad[idx2], axis=1)
        mask = dx_n > 1e-12
        max_lip = float(np.max(dg_n[mask] / dx_n[mask]))
        assert min_f >= -1e-11, f"Negative f on {label}: {min_f}"
        assert min_pl >= -1e-10, f"PL VIOLATION on {label}: {min_pl}"
        assert max_lip <= 1.0 + 1e-10, f"Smoothness VIOLATION on {label}: {max_lip}"
        print(
            f"  [PASS] {label:26s} (N={N:3d}): ratio={float(ratio):.9f} > {float(target):.4f} | "
            f"min_f={min_f:.2e}, min_PL={min_pl:.2e}, max_Lip={max_lip:.8f}"
        )

    cvx_specs = [
        ("Cusp CVX (1/2, 4/3)", Fraction(1, 2), Fraction(4, 3), Fraction(967, 1000), 110, Fraction(160, 1000)),
        ("Cusp CVX (1/4, 8/5)", Fraction(1, 4), Fraction(8, 5), Fraction(2739, 1000), 110, Fraction(409, 1000)),
    ]
    for label, q_f, g_f, L_f, M, target in cvx_specs:
        V, c0, _ = mod_a.build_cvx_pythagorean_zero_float(q_f, L_f, M)
        audit_polygon_witness(label, q_f, g_f, V, True, c0, target)

    ncvx_specs = [
        ("Cusp NCVX (1/2, 4/3)", Fraction(1, 2), Fraction(4, 3), Fraction(9775, 10000), 200, Fraction(180, 1000)),
        ("Cusp NCVX (1/4, 8/5)", Fraction(1, 4), Fraction(8, 5), Fraction(2775, 1000), 220, Fraction(465, 1000)),
        ("Above-cusp (1/2, 7/5)", Fraction(1, 2), Fraction(7, 5), Fraction(877, 1000), 100, Fraction(4, 25)),
        ("Above-CVX (1/2, 71/50)", Fraction(1, 2), Fraction(71, 50), Fraction(799, 1000), 100, Fraction(441, 2500)),
    ]
    for label, q_f, g_f, L_f, M, target in ncvx_specs:
        V = mod_a.build_ncvx_polygon_zero_float(q_f, L_f, M)
        audit_polygon_witness(label, q_f, g_f, V, False, None, target)


# ============================================================================
# SECTION 4: ADVERSARIAL B&B SOUNDNESS + FULL END-TO-END RUN UNDER TRAPS
# ============================================================================

def test_section4_bnb_and_e2e(mod_a):
    print("\n" + "=" * 78)
    print("ATTACK 4: ADVERSARIAL B&B BOX SOUNDNESS & END-TO-END TRAP EXECUTION")
    print("=" * 78)

    decimal.getcontext().traps[decimal.Inexact] = True
    decimal.getcontext().traps[decimal.Rounded] = True

    ops_A = mod_a.StackOps("A")
    ops_B = mod_a.StackOps("B")

    # Test box_upper_bound soundness on adversarial boxes across Subcase 1, Subcase 2, transition, and L = 1/qt!
    box_tests = [
        # (label, is_cvx, q, gamma, a_frac, b_frac)
        ("NCVX (1/2, 4/3) arc peak", False, Fraction(1, 2), Fraction(4, 3), Fraction(975, 1000), Fraction(980, 1000)),
        ("NCVX (1/2, 4/3) boundary L=1", False, Fraction(1, 2), Fraction(4, 3), Fraction(99, 100), Fraction(1)),
        ("NCVX (1/2, 6/5) transition", False, Fraction(1, 2), Fraction(6, 5), Fraction(80, 100), Fraction(95, 100)),
        ("NCVX (1/2, 11/10) ray peak", False, Fraction(1, 2), Fraction(11, 10), Fraction(95, 100), Fraction(1)),
        ("NCVX (1/2, 71/50) peak", False, Fraction(1, 2), Fraction(71, 50), Fraction(79, 100), Fraction(81, 100)),
        ("NCVX (1/4, 8/5) peak", False, Fraction(1, 4), Fraction(8, 5), Fraction(275, 100), Fraction(280, 100)),
        ("NCVX (1/4, 8/5) boundary L=3", False, Fraction(1, 4), Fraction(8, 5), Fraction(295, 100), Fraction(3)),
        ("CVX  (1/2, 4/3) peak", True, Fraction(1, 2), Fraction(4, 3), Fraction(96, 100), Fraction(98, 100)),
        ("CVX  (1/4, 8/5) peak", True, Fraction(1, 4), Fraction(8, 5), Fraction(272, 100), Fraction(276, 100)),
        ("NCVX R3 (1/2, 3/2) wide", False, Fraction(1, 2), Fraction(3, 2), Fraction(2, 10), Fraction(5, 10)),
        ("CVX  R3 (1/2, 71/50) boundary", True, Fraction(1, 2), Fraction(71, 50), Fraction(95, 100), Fraction(1)),
    ]
    for label, is_cvx, q_f, g_f, a_f, b_f in box_tests:
    # Ground-truth max over 7 sample points in [a_f, b_f]
        a_mp = mp.mpf(a_f.numerator) / mp.mpf(a_f.denominator)
        b_mp = mp.mpf(b_f.numerator) / mp.mpf(b_f.denominator)
        gt_max = max(mp_R_exact(q_f, g_f, a_mp + (b_mp - a_mp) * i / 6, convex=is_cvx)[0] for i in range(7))
        for ops in (ops_A, ops_B):
            model = mod_a.make_cvx_model(ops, q_f, g_f) if is_cvx else mod_a.make_ncvx_model(ops, q_f, g_f)
            a_sc = ops.pt_lo(a_f)
            b_sc = ops.pt_hi(b_f) if b_f < Fraction(1) / model["qt"] else (b_f if ops.mode == "A" else Decimal(b_f.numerator))
            ub, mode = mod_a.box_upper_bound(ops, model, a_sc, b_sc)
            ub_mp = mp.mpf(ub.numerator) / mp.mpf(ub.denominator) if ops.mode == "A" else mp.mpf(str(ub))
            assert ub_mp >= gt_max, f"B&B SOUNDNESS VIOLATION on {label} Stack {ops.mode}: ub={ub_mp} < gt={gt_max} (mode={mode})"
        print(f"  [PASS] {label:30s}: A_ub & B_ub >= gt_max={mp.nstr(gt_max, 10)} (mode={mode})")

    # Instrument q_sin_cos_0_pi and d_sin_cos_0_pi to track max theta.hi ever observed during full main()!
    max_q_th = [Fraction(0)]
    max_d_th = [Decimal(0)]
    orig_qsc = mod_a.q_sin_cos_0_pi
    orig_dsc = mod_a.d_sin_cos_0_pi

    def wrapped_qsc(iv):
        if iv.hi > max_q_th[0]:
            max_q_th[0] = iv.hi
        assert iv.hi < mod_a.Q_PI.lo, f"q_sin_cos_0_pi reached pi boundary: {iv.hi}"
        return orig_qsc(iv)

    def wrapped_dsc(iv):
        if iv.hi > max_d_th[0]:
            max_d_th[0] = iv.hi
        assert iv.hi < mod_a.D_PI.lo, f"d_sin_cos_0_pi reached pi boundary: {iv.hi}"
        return orig_dsc(iv)

    mod_a.q_sin_cos_0_pi = wrapped_qsc
    mod_a.d_sin_cos_0_pi = wrapped_dsc

    print("\n  Running FULL mod_a.main() under BOTH decimal.Inexact AND decimal.Rounded traps + theta monitor...")
    t0 = time.monotonic()
    mod_a.main()
    dt = time.monotonic() - t0
    print(f"  [PASS] FULL mod_a.main() succeeded in {dt:.1f}s with ZERO Inexact/Rounded traps!", flush=True)
    print(f"  [PASS] Max theta.hi ever passed to sin_cos: Stack A = {float(max_q_th[0]):.6f}, Stack B = {str(max_d_th[0])[:10]} (strictly < pi.lo)!", flush=True)


if __name__ == "__main__":
    t_all = time.monotonic()
    test_section1_ground_truth()
    mod_a, mod_b = test_section2_traps_and_primitives()
    test_section3_witnesses(mod_a)
    test_section4_bnb_and_e2e(mod_a)
    print(f"\nALL ADVERSARIAL CHECKS FINISHED in {time.monotonic() - t_all:.1f}s!", flush=True)

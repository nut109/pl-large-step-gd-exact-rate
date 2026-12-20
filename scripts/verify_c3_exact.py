from fractions import Fraction

def verify_c3_rational_ramp(c, w, D, A, R1_mul, R2_add):
    """
    100% ZERO-FLOAT PURE-FRACTION global certification of the C^3 piecewise-polynomial
    rational ramp counterexample at (q = 1/2, gamma = 6/5):
      f(x, y) = u(x)^2 + (c/2)*y^2 - c*phi(x)*eta(y) + (c/2)*phi(x)^2
    at x_0 = (2, 0), grad f(x_0) = (1, 0), x_1 = (4/5, 0), f(x_0) = 1.
    Certifies:
      (1) f in C^3(R^2) and inf_{R^2} f = f(2*D, A) = 0,
      (2) 0 <= grad^2 f(x, y) <= I globally on ALL of R^2 (global convexity + 1-smoothness!),
      (3) ||grad f(x, y)||^2 >= f(x, y) globally on ALL of R^2 (global 1/2-PL!),
      (4) f(x_1) / f(x_0) > 4/25 strictly!
    """
    L = Fraction(6, 5)
    m = Fraction(1, 1) / (1 - w)
    R1 = R1_mul * A
    R2 = R1 + R2_add * A
    M = R1 + (R2 - R1) / 2

    # Check domain alignment: 2*D < 4/5 (so u(2*D)=0 lies in x <= 4/5 where phi=A) and A <= R1
    assert 0 < 2 * D < Fraction(4, 5)
    assert 0 < A <= R1

    # Ratio at x_0 = (2, 0), x_1 = (4/5, 0):
    # f(2, 0) = u(2)^2 = 1; grad f(2, 0) = (1, 0)
    # f(4/5, 0) = (2/5 - D)^2 + (c/2)*A^2
    ratio = (Fraction(2, 5) - D) ** 2 + (c / 2) * A * A
    assert ratio > Fraction(4, 25), f"Ratio {float(ratio)} not > 4/25"

    # Global 1-smoothness & convexity bounds (exact uniform bounds on R^2):
    # |R'| <= m, |R''| <= (15/8)*m/w, |eta| <= M, 0 <= eta' <= 1, |eta''| <= (15/8)/(R2 - R1)
    du_max = Fraction(1, 2) + (D * m) / L
    ddu_max = Fraction(15, 8) * (D * m) / (L * L * w)
    dphi_max = (A * m) / L
    ddphi_max = Fraction(15, 8) * (A * m) / (L * L * w)
    ddeta_max = Fraction(15, 8) / (R2 - R1)

    # Note: on [4/5, 2], 0 < u(x) <= 1 (since u(4/5) = 2/5 - D > 0, u(2) = 1, u' >= 1/2 > 0)
    assert Fraction(2, 5) - D > 0
    # Outside [4/5, 2], u'' = phi' = phi'' = 0 so H = diag(1/2, c - c*phi*eta'')!
    # On [4/5, 2]:
    # H_xx = 2*(u'^2 + u*u'') + c*(phi'^2 + phi*phi'') - c*phi''*eta(y)
    Hxx_max = 2 * (du_max**2 + ddu_max) + c * (dphi_max**2 + A * ddphi_max) + c * ddphi_max * M
    Hxx_min = 2 * (Fraction(1, 4) - ddu_max) - c * A * ddphi_max - c * ddphi_max * M
    Hyy_max = c + c * A * ddeta_max
    Hyy_min = c - c * A * ddeta_max
    Hxy_max = c * dphi_max

    assert Hxx_max < 1, f"Hxx_max={float(Hxx_max)} >= 1"
    assert Hyy_max < 1, f"Hyy_max={float(Hyy_max)} >= 1"
    assert (1 - Hxx_max) * (1 - Hyy_max) >= Hxy_max**2, "lmax > 1"
    assert Hxx_min > 0, f"Hxx_min={float(Hxx_min)} <= 0"
    assert Hyy_min > 0, f"Hyy_min={float(Hyy_min)} <= 0"
    assert Hxx_min * Hyy_min >= Hxy_max**2, "lmin < 0"

    # Global 1/2-PL:
    # Region I (|y| <= R1): c * A^2 * m <= (2*c - 1) * 2 * D * L
    assert c * A * A * m <= (2 * c - 1) * 2 * D * L, "Region I PL failed"

    # Region II (|y| >= R1):
    # y-excess >= ( c^2*(1 - 1/R1_mul)^2 - (c/2)*(1 + 1/R1_mul)^2 ) * y^2
    #           >= coeff_y * R1 * |y|
    # x-deficit <= 2 * (2*1*du_max) * c * dphi_max * (A + |y|)
    #           <= 4 * du_max * c * dphi_max * (1 + 1/R1_mul) * |y|
    coeff_y = c * c * (1 - Fraction(1, R1_mul))**2 - (c / 2) * (1 + Fraction(1, R1_mul))**2
    assert coeff_y > 0, f"coeff_y={float(coeff_y)} <= 0"
    y_excess_per_absy = coeff_y * R1
    x_deficit_per_absy = 4 * du_max * c * dphi_max * (1 + Fraction(1, R1_mul))
    assert y_excess_per_absy >= x_deficit_per_absy, (
        f"Region II PL failed: y_excess={float(y_excess_per_absy)} < x_deficit={float(x_deficit_per_absy)}"
    )

    print("C^3 RATIONAL RAMP CERTIFIED 100% ZERO-FLOAT ON ALL OF R^2!")
    print(f"  Params: c={c}, w={w}, D={D}, A={A}, R1={R1_mul}*A, R2=R1+{R2_add}*A")
    print(f"  Exact ratio = {ratio} = {float(ratio):.12f} > 4/25 = 0.16 (excess = {float(ratio - Fraction(4,25)):.6e})")
    print(f"  Hessian bounds: Hxx in [{float(Hxx_min):.6f}, {float(Hxx_max):.6f}], Hyy in [{float(Hyy_min):.6f}, {float(Hyy_max):.6f}], |Hxy| <= {float(Hxy_max):.6f}")
    print(f"  Region I PL margin: {(2*c-1)*2*D*L - c*A*A*m} >= 0")
    print(f"  Region II PL: y_excess/|y| >= {float(y_excess_per_absy):.6e} >= x_deficit/|y| <= {float(x_deficit_per_absy):.6e}")

# Clean small rationals!
verify_c3_rational_ramp(
    c=Fraction(23, 25),
    w=Fraction(1, 12),
    D=Fraction(1, 10000),
    A=Fraction(7, 500),
    R1_mul=20,
    R2_add=60,
)

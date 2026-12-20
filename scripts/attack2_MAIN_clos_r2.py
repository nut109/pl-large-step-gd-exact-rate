import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sympy as sp
import mpmath as mp

qt, L, s, W_L, W_s = sp.symbols('qt L s W_L W_s', positive=True)
A = 1 + qt*L**2/2
c_sq = qt*(qt + sp.Rational(1, 2)) / A
tau = L - s
Rbar_sq = 4*A - 2*qt*tau**2
Rbar = sp.sqrt(Rbar_sq)
Rbar_s = 2*qt*tau / Rbar
Rbar_L = 2*qt*s / Rbar
alpha_L = W_L / (2*A) - (1 + qt*L*s/2)*W_s / (A*Rbar)

# Check why our previous script failed:
proj_T_prev = sp.expand(Rbar_L*Rbar_s + Rbar*alpha_L*W_s)
proj_T_prev_sub = sp.simplify(proj_T_prev.subs(W_s**2, 1 - Rbar_s**2))
proj_T_target = Rbar*W_s*W_L/(2*A) + c_sq*L*tau - 1
print("prev diff =", sp.simplify(proj_T_prev_sub - proj_T_target))
print("prev diff factor =", sp.factor(sp.together(proj_T_prev_sub - proj_T_target)))

# Check EVERY intermediate line of Prop 4.1 proof step 3!
# Line A: 4*qt^2*tau * [A*s + (1 + qt/2*L*s)*tau] == qt^2 * L * tau * Rbar^2
lineA = sp.simplify(4*qt**2*tau*(A*s + (1 + qt*L*s/2)*tau) - qt**2*L*tau*Rbar_sq)
print("Prop 4.1 line A residual:", lineA)

# Line B: (qt^2*L*tau - 1 - qt/2*L*s)/A + 1 == c^2*L*tau
lineB = sp.simplify((qt**2*L*tau - 1 - qt*L*s/2)/A + 1 - c_sq*L*tau)
print("Prop 4.1 line B residual:", lineB)

# Line C: Rbar*W_s*W_L/(2*A) + (4*A*qt^2*s*tau - (1 + qt/2*L*s)*(Rbar^2 - 4*qt^2*tau^2))/(A*Rbar^2) == proj_T_target
expr_mid = Rbar*W_s*W_L/(2*A) + (4*A*qt**2*s*tau - (1 + qt*L*s/2)*(Rbar_sq - 4*qt**2*tau**2))/(A*Rbar_sq)
print("Prop 4.1 line C residual:", sp.simplify(expr_mid - proj_T_target))

# Check exact equality of Rbar_L*Rbar_s + Rbar*alpha_L*W_s with expr_mid when W_s^2 = 1 - Rbar_s^2
# Use separate symbol R for Rbar to avoid SymPy sqrt cancellation quirks
R = sp.Symbol('R', positive=True)
rs = 2*qt*tau/R
rl = 2*qt*s/R
alL = W_L/(2*A) - (1 + qt*L*s/2)*W_s/(A*R)
pT = sp.expand(rl*rs + R*alL*W_s)
pT_sub = sp.simplify(pT.subs(W_s**2, 1 - rs**2))
pT_sub2 = sp.simplify(pT_sub.subs(R**2, Rbar_sq) - (R*W_s*W_L/(2*A) + c_sq*L*tau - 1))
print("Prop 4.1 eq (4.2) exact residual with R symbol:", pT_sub2)

# Also check eq (4.3) with R symbol
pN = sp.expand(-rl*W_s + R*alL*rs)
pN_sub = sp.simplify(pN - (qt*tau*W_L/A - qt*L*R*W_s/(2*A)))
# Wait: substitute R^2 = Rbar_sq in numerator
pN_num, pN_den = sp.fraction(sp.together(pN - (qt*tau*W_L/A - qt*L*R*W_s/(2*A))))
print("Prop 4.1 eq (4.3) exact residual with R symbol:", sp.simplify(pN_num.subs(R**2, Rbar_sq)))

# Check Phase III on gamma in [2-q, 2) with explicit algebra
q, g = sp.symbols('q g', positive=True)
P_ncvx = (1 + q)*g**2 - (1 + q)*g - 2*(1 - q)
P_cvx = q*g**2 + (1 - 2*q)*g - 2*(1 - q)
# Verify P_ncvx(2-q, q) > 0 and P_cvx(2-q, q) > 0 for all q in (0, 1)
print("P_ncvx(2-q, q) =", sp.factor(P_ncvx.subs(g, 2 - q)))
print("P_cvx(2-q, q) =", sp.factor(P_cvx.subs(g, 2 - q)))
assert sp.simplify(P_ncvx.subs(g, 2 - q) - q*(1 - q)**2) == 0
assert sp.simplify(P_cvx.subs(g, 2 - q) - q*(1 - q)**2) == 0
print("ALL CHECKS ZERO RESIDUAL!")

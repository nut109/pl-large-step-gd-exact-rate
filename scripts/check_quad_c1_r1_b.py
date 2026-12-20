import mpmath as mp
mp.mp.dps = 50

# Independently verify theta(s) = integral_0^s sqrt(1 - R'(u)^2) / R(u) du by mp.quad!
def check_ode_vs_F(gamma, q, L):
    gamma, q, L = mp.mpf(gamma), mp.mpf(q), mp.mpf(L)
    qt = q / (1 - q)
    A = 1 + (qt / 2) * L**2
    alpha_q = 2 * q / (1 + q)
    c = mp.sqrt(qt * (qt + mp.mpf('0.5')) / A)
    def R_bar(s):
        return 2 * mp.sqrt(A - (qt / 2) * (L - s)**2)
    def F(tau):
        ct = c * tau
        rad = mp.sqrt(max(mp.mpf(0), 1 - ct**2))
        return mp.asin(min(mp.mpf(1), ct)) / mp.sqrt(alpha_q) - mp.atan2(mp.sqrt(alpha_q) * ct, rad)
    def dtheta(s):
        r = R_bar(s)
        dr = 2 * qt * (L - s) / r
        return mp.sqrt(1 - dr**2) / r
    s_test = L * mp.mpf('0.56')
    th_F = F(L) - F(L - s_test)
    th_quad = mp.quad(dtheta, [0, s_test])
    print(f"(gamma={mp.nstr(gamma,6)}, q={mp.nstr(q,6)}, L={mp.nstr(L,8)}): |th_F - th_quad| = {mp.nstr(abs(th_F - th_quad), 6)}")

check_ode_vs_F(mp.mpf(71)/50, mp.mpf(1)/2, mp.mpf('0.799005578877'))
check_ode_vs_F(mp.mpf(4)/3, mp.mpf(1)/2, mp.mpf('0.977507698269'))
check_ode_vs_F(mp.mpf(8)/5, mp.mpf(1)/4, mp.mpf('2.77551131261'))
check_ode_vs_F(mp.mpf(11)/10, mp.mpf(1)/2, mp.mpf('1.0'))

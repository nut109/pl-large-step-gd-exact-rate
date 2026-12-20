import mpmath as mp
mp.mp.dps = 50

q = mp.mpf(1) / 2
qt = q / (1 - q)  # = 1
gamma = mp.mpf(71) / 50
L = mp.mpf('0.7990055788775')
A = 1 + (qt / 2) * L**2
alpha_q = 2 * q / (1 + q)  # = 2/3
sa = mp.sqrt(alpha_q)
c = mp.sqrt(qt * (qt + mp.mpf('0.5')) / A)

def R_bar(s):
    tau = L - s
    return 2 * mp.sqrt(A - (qt / 2) * tau**2)

def theta_prime(s):
    tau = L - s
    R = R_bar(s)
    Rp = 2 * qt * tau / R
    return mp.sqrt(1 - Rp**2) / R

def F(tau):
    ct = c * tau
    return mp.asin(ct) / sa - mp.atan2(sa * ct, mp.sqrt(1 - ct**2))

# Check F(L) - F(L - s) vs mp.quad(theta_prime, [0, s])
for s_val in ['0.1', '0.3', '0.448950778734', '0.7990055788775']:
    s = mp.mpf(s_val)
    th_closed = F(L) - F(L - s)
    th_quad = mp.quad(theta_prime, [0, s])
    print(f"s={s_val}: |th_closed - th_quad| = {mp.nstr(abs(th_closed - th_quad), 5)}")

# Check arclength of z_bar from 0 to s*
def z_bar(s):
    R = R_bar(s)
    th = F(L) - F(L - s)
    return (2 - R * mp.cos(th), R * mp.sin(th))

def speed(s):
    h = mp.mpf('1e-18')
    x1, y1 = z_bar(s - h)
    x2, y2 = z_bar(s + h)
    return mp.hypot((x2 - x1) / (2 * h), (y2 - y1) / (2 * h))

print("speed at s=0.2:", mp.nstr(speed(mp.mpf('0.2')), 30))
print("speed at s=0.45:", mp.nstr(speed(mp.mpf('0.45')), 30))

# Check E_curve(s) = (qt/2)*(L-s)^2 + 0.5*||z_bar(s) - (1-gamma, 0)||^2
x1 = 1 - gamma
def E_curve(s):
    zx, zy = z_bar(s)
    return (qt / 2) * (L - s)**2 + mp.mpf('0.5') * ((zx - x1)**2 + zy**2)

# Find exact min of E_curve(s) on [0, L]
def E_curve_deriv(s):
    h = mp.mpf('1e-20')
    return (E_curve(s + h) - E_curve(s - h)) / (2 * h)

lo, hi = mp.mpf('0.4'), mp.mpf('0.5')
for _ in range(150):
    mid = (lo + hi) / 2
    if E_curve_deriv(mid) < 0:
        lo = mid
    else:
        hi = mid
s_star = (lo + hi) / 2
f0 = mp.mpf('0.5') * (1 + qt * L**2)
ratio = E_curve(s_star) / f0
print(f"Exact ratio at L={mp.nstr(L,15)}, s*={mp.nstr(s_star,15)}: {mp.nstr(ratio, 25)}")

# Check psi(z_bar(s)) = (qt/2)*L^2 + z_x - 0.25*(z_x^2 + z_y^2) vs (qt/2)*(L-s)^2
zx, zy = z_bar(s_star)
psi_from_aff = (qt / 2) * L**2 + zx - mp.mpf('0.25') * (zx**2 + zy**2)
psi_target = (qt / 2) * (L - s_star)**2
print("psi_from_aff - psi_target:", mp.nstr(psi_from_aff - psi_target, 5))

# Now optimize L to 25 digits!
def ratio_of_L(Lv):
    Av = 1 + (qt / 2) * Lv**2
    cv = mp.sqrt(qt * (qt + mp.mpf('0.5')) / Av)
    def Fv(tau):
        ct = cv * tau
        return mp.asin(ct) / sa - mp.atan2(sa * ct, mp.sqrt(1 - ct**2))
    FLv = Fv(Lv)
    def E_v(s):
        tau = Lv - s
        R = 2 * mp.sqrt(Av - (qt / 2) * tau**2)
        th = FLv - Fv(tau)
        zx, zy = 2 - R * mp.cos(th), R * mp.sin(th)
        return (qt / 2) * tau**2 + mp.mpf('0.5') * ((zx - x1)**2 + zy**2)
    def Ep_v(s):
        tau = Lv - s
        R = 2 * mp.sqrt(Av - (qt / 2) * tau**2)
        th = FLv - Fv(tau)
        cth, sth = mp.cos(th), mp.sin(th)
        zx, zy = 2 - R * cth, R * sth
        Rp = 2 * qt * tau / R
        Rthp = mp.sqrt(1 - Rp**2)
        tx = -Rp * cth + Rthp * sth
        ty = Rp * sth + Rthp * cth
        return -qt * tau + (zx - x1) * tx + zy * ty
    lo, hi = mp.mpf(0), Lv
    for _ in range(150):
        mid = (lo + hi) / 2
        if Ep_v(mid) < 0:
            lo = mid
        else:
            hi = mid
    ss = (lo + hi) / 2
    return E_v(ss) / (mp.mpf('0.5') * (1 + qt * Lv**2))

a, b = mp.mpf('0.798'), mp.mpf('0.800')
gr = (mp.sqrt(5) - 1) / 2
for _ in range(120):
    c1 = b - gr * (b - a)
    c2 = a + gr * (b - a)
    if ratio_of_L(c1) < ratio_of_L(c2):
        a = c1
    else:
        b = c2
Lopt = (a + b) / 2
print("Optimal L (25 digits):", mp.nstr(Lopt, 25))
print("Optimal Phi(71/50, 1/2) (25 digits):", mp.nstr(ratio_of_L(Lopt), 25))
print("Compare L=0.80 exact:", mp.nstr(ratio_of_L(mp.mpf('0.8')), 25))

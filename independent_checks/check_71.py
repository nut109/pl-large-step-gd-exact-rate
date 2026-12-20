import numpy as np
from numpy.polynomial import Polynomial as Pl
S2 = Pl([0,0,0,10,-15,6]); S3 = Pl([0,0,0,0,35,-84,70,-20])
I1 = S2.integ(); I2 = (S2*S2).integ(); J2 = ((1-S2)*(1-S2)).integ(); J1=(1-S2).integ()
H, c = 1/500, 19/20
def ramp(x):
    """returns rho, rho', rho'', int_x^1 rho'^2"""
    x = np.asarray(x, float)
    r = np.zeros_like(x); r1 = np.zeros_like(x); r2 = np.zeros_like(x); P = np.zeros_like(x)
    A = 0.4*I2(1); B = 1.6; C = 0.4*J2(1)          # integrals of rho'^2 over the 3 pieces
    m = x < 0.4; P[m] = A+B+C
    m = (x >= 0.4) & (x < 0.5); t = 10*(x[m]-0.4)
    r[m] = 0.2*I1(t); r1[m] = 2*S2(t); r2[m] = 20*S2.deriv()(t); P[m] = A - 0.4*I2(t) + B + C
    m = (x >= 0.5) & (x < 0.9)
    r[m] = 0.1 + 2*(x[m]-0.5); r1[m] = 2; P[m] = 4*(0.9-x[m]) + C
    m = (x >= 0.9) & (x < 1.0); t = 10*(x[m]-0.9)
    r[m] = 0.9 + 0.2*J1(t); r1[m] = 2*(1-S2(t)); r2[m] = -20*S2.deriv()(t); P[m] = C - 0.4*J2(t)
    m = x >= 1.0; r[m] = 1.0
    return r, r1, r2, P
print('rho(1)=%.15f  int rho\'^2=%.15f  442/231=%.15f' % (ramp([1.0])[0][0], ramp([0.0])[3][0], 442/231))
def f_all(x, y):
    r_, r1_, r2_, P = ramp(x)
    ph, php, phpp = H*r_, H*r1_, H*r2_
    r = x - 19/18*H*H*P; r1 = 1 + 19/18*php**2; r2 = 19/9*php*phpp
    g, g1, g2 = r*r/4, r*r1/2, (r1*r1 + r*r2)/2
    ay = np.abs(y); sg = np.sign(y); u = np.clip((ay-1)/4, 0, 1)
    z = 1 - S3(u); z1 = -S3.deriv()(u)/4*sg; z2 = -S3.deriv(2)(u)/16
    e = y - ph*z
    f = g + c/2*e*e
    fx = g1 - c*e*php*z; fy = c*e*(1 - ph*z1)
    fxx = g2 + c*(php*z)**2 - c*e*phpp*z
    fxy = -c*php*z*(1 - ph*z1) - c*e*php*z1
    fyy = c*(1 - ph*z1)**2 - c*e*ph*z2
    return f, fx, fy, fxx, fxy, fyy
# derivative self-test by finite differences
x = np.array([0.43, 0.7, 0.95, 0.2]); y = np.array([0.3, -2.0, 4.0, 0.001]); h=1e-6
f, fx, fy, fxx, fxy, fyy = f_all(x, y)
print('FD check fx,fy,fxx,fxy,fyy errs:',
      np.abs((f_all(x+h,y)[0]-f_all(x-h,y)[0])/(2*h)-fx).max(), np.abs((f_all(x,y+h)[0]-f_all(x,y-h)[0])/(2*h)-fy).max(),
      np.abs((f_all(x+h,y)[1]-f_all(x-h,y)[1])/(2*h)-fxx).max(), np.abs((f_all(x,y+h)[1]-f_all(x,y-h)[1])/(2*h)-fxy).max(),
      np.abs((f_all(x,y+h)[2]-f_all(x,y-h)[2])/(2*h)-fyy).max())
for (xr, yr, nx, ny, name) in [((-3,4),(-9,9),2801,2881,'global'), ((0.35,1.05),(-0.02,0.02),2801,2001,'ramp zoom'),
                                ((0.35,1.05),(-6,6),1401,4801,'ramp strip')]:
    X, Y = np.meshgrid(np.linspace(*xr, nx), np.linspace(*yr, ny))
    f, fx, fy, fxx, fxy, fyy = f_all(X, Y)
    pl = fx**2 + fy**2 - f
    tr, det = fxx+fyy, fxx*fyy-fxy**2
    lmin = tr/2 - np.sqrt(np.maximum(tr*tr/4-det, 0)); lmax = tr - lmin
    i = np.unravel_index(np.argmin(pl), pl.shape)
    print('%-10s min PL margin %.3e at (x,y)=(%.4f,%.4f) [f there %.3e]; #neg=%d; Hess eig in [%.6f, %.6f]' % (
        name, pl.min(), X[i], Y[i], f[i], (pl < -1e-15).sum(), lmin.min(), lmax.max()))
a = np.array([1.0]); b = np.array([H])
f0, fx0, fy0, *_ = f_all(a, b)
f1 = f_all(a - 1.2*fx0, b - 1.2*fy0)[0]
print('f(x0)=%.15f grad=(%.15f, %.2e)  ratio=%.15f  (paper > 0.160001136958 > 0.16)' % (f0[0], fx0[0], fy0[0], f1[0]/f0[0]))

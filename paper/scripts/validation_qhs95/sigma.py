import numpy as np, json
from scipy.integrate import quad
from scipy.interpolate import PchipInterpolator
a=1/3.
def rhoH(r): return 1/(2*np.pi)*a/(r*(r+a)**3)
def sigH(R):
    s=R/a
    X = np.arccosh(1/s)/np.sqrt(1-s*s) if s<1 else (np.arccos(1/s)/np.sqrt(s*s-1) if s>1 else 1.0)
    return 1/(2*np.pi*a*a*(1-s*s)**2)*((2+s*s)*X-3)
def make_rho(r,rho):
    # ratio interpolation in log r, ratio->1 outside grid outward; inner: power-law extrapolation
    lr=np.log(r); lq=np.log(rho)
    f=PchipInterpolator(lr,lq,extrapolate=False)
    s_in=(lq[1]-lq[0])/(lr[1]-lr[0])
    def g(x):
        if x<r[0]: return np.exp(lq[0]+s_in*(np.log(x)-lr[0]))
        if x>r[-1]: return rho[-1]/rhoH(r[-1])*rhoH(x)
        return float(np.exp(f(np.log(x))))
    return g
def project(g,R,rmax=1e4):
    # Sigma = 2 int_R^inf rho r dr/sqrt(r^2-R^2); substitute r=R cosh u
    f=lambda u: 2*g(R*np.cosh(u))*R*np.cosh(u)
    umax=np.arccosh(rmax/R)
    pts=np.linspace(0,umax,8)[1:-1]
    return quad(f,0,umax,limit=400,points=pts,epsrel=1e-6)[0]

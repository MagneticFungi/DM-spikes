import numpy as np
from scipy.integrate import quad
Msun=1.115e57; pc=3.0857e18; conv=Msun**2/pc**5
D=8500.; rhoD=0.0062*2/3; M=2.6e6
def los(b,rho,rmin):
    # int rho^2 dl over r>rmin along line of sight at impact b (pc)
    if b>=rmin: lmin=0.
    else: lmin=np.sqrt(rmin**2-b**2)
    f=lambda l: rho(np.hypot(b,l))**2
    return 2*quad(f,lmin,np.inf,limit=400,points=None)[0]
def Jhalo(th_deg,rho,rmin):
    th=np.radians(th_deg)
    g=lambda psi: 2*np.pi*np.sin(psi)*los(D*np.tan(psi),rho,rmin)
    pts=[np.arctan(rmin/D)] if np.arctan(rmin/D)<th else None
    return quad(g,0,th,limit=400,points=pts)[0]*conv
K_pl=rhoD*D; rhos=4*rhoD; Mh=16*np.pi*D**3*rhoD
pl=lambda r:K_pl/r
nfw=lambda r:rhos/((r/D)*(1+r/D)**2)
her=lambda r:Mh/(2*np.pi)*D/(r*(r+D)**3)
print('K',K_pl,rhos*D,Mh/(2*np.pi*D**2),'Mh %.4g'%Mh)
def Rsp(K,a=0.1219): return a*np.sqrt(M/K)
JGS=8.326e25
for name,rho,K,a in [('PL-GS',pl,K_pl,0.1219),('NFW',nfw,rhos*D,0.1234),('Hern',her,Mh/(2*np.pi*D**2),0.1234)]:
    R=Rsp(K,a); Jsp=JGS*(K/K_pl)**(3/7)*(1.022 if a>0.122 else 1)
    print(name,'Rsp %.2f thsp %.4f Jsp(pred) %.3g'%(R,np.degrees(np.arctan(R/D)),Jsp))
    for th in [1e-4,1e-3,1e-2,0.1,0.2,1.0]:
        Jc=2*np.pi**2*K**2*np.radians(th)/D*conv
        Je=Jhalo(th,rho,R)
        print('  th %-7g B_cusp %.3g  B_excised(r>Rsp) %.3g'%(th,Jsp/Jc,Jsp/Je))

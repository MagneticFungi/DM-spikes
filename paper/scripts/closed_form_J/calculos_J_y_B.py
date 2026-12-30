import math
Msun_GeV=1.115e57; pc_cm=3.0857e18; yr=3.156e7
def J(m,sv,rho0r0,M,D,alpha=0.1219):
    Rsp=alpha*math.sqrt(M/rho0r0); rhoR=rho0r0/Rsp
    rhosat=m/(sv*1e10*yr)/Msun_GeV*pc_cm**3
    rcut=Rsp*(rhoR/rhosat)**(3/7)
    return rcut,4*math.pi/D**2*0.492*rhosat**2*rcut**3*Msun_GeV**2/pc_cm**5,Rsp
tab={'GS':[(8.174e-3,1.608e25),(3.047e-3,8.326e25),(1.136e-3,4.307e26)],
'NFW':[(9.117e-3,2.240e25),(3.397e-3,1.156e26),(1.265e-3,5.978e26)],
'Hern':[(8.899e-3,2.082e25),(3.316e-3,1.075e26),(1.235e-3,5.560e26)],
'Cerr':[(8.231e-3,1.643e25),(3.068e-3,8.508e25),(1.143e-3,4.405e26)]}
norm={'GS':0.0062*2/3*8500,'Cerr':0.0062*2/3*8500,'NFW':0.003568*20000,'Hern':6.06e11/(2*math.pi*40000**2)}
B=[(100,3e-26),(1000,3e-26),(100,3e-28)]
for k in tab:
  for i,(m,sv) in enumerate(B):
    rc,j,R=J(m,sv,norm[k],2.6e6,8500.)
    print(k,i+1,'pred rcut %.4g J %.4g | table rcut %.4g J %.4g | ratio rcut %.4f J %.4f'%(rc,j,tab[k][i][0],tab[k][i][1],tab[k][i][0]/rc,tab[k][i][1]/j), 'Rsp %.2f'%R)
import math, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
Msun_GeV=1.115e57; pc_cm=3.0857e18; D=8500.
conv=Msun_GeV**2/pc_cm**5
prof=[('Gondolo–Silk (interpolated action)',35.13,8.326e25,0.1219,'#1b6ca8','-'),
      ('Kepler, numerical action',35.13,8.508e25,0.1234,'#e07b00','--'),
      ('Self-consistent NFW',71.36,1.156e26,0.1234,'#2a9d5c','-.'),
      ('Self-consistent Hernquist',60.28,1.075e26,0.1234,'#b5338a',':')]
th=np.logspace(-3,0,300); thr=np.radians(th)
fig,ax=plt.subplots(figsize=(6.4,4.2))
for n,r,J,a,c,ls in prof:
    Jh=2*math.pi**2*r**2*thr/D*conv
    ax.loglog(th,J/Jh,color=c,ls=ls,lw=1.8,label=n)
    Rsp=a*math.sqrt(2.6e6/r); ax.axvline(math.degrees(Rsp/D),color=c,ls=ls,lw=0.8,alpha=0.7)
    i=np.argmin(abs(th-0.2)); print(n,'B(0.2deg)=%.3g'%(J/Jh[i]),'theta_sp=%.4f deg'%math.degrees(Rsp/D))
ax.set_xlabel(r'cone radius $\theta$ [deg]'); ax.set_ylabel(r'$B(\theta)=J_{\rm sp}/J_{\rm halo}(\theta)$')
ax.legend(fontsize=8,frameon=False); ax.grid(which='major',alpha=0.25)
fig.tight_layout(); fig.savefig('Beta_v2.png',dpi=200)

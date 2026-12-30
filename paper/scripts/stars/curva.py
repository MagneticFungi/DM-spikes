"""Curva de supresión del spike vs masa estelar (NFW, Sgr A*, M=4.3e6, D=8.28 kpc).
Datos: ../perfiles_sens_nfw.txt y ../perfil_nscsteep_nfw.txt (73 radios). J como j_sgra.py."""
import sys, numpy as np
GEV=1.11543e57; CM=3.08568e18; RU=GEV/CM**3; YR=3.15576e7; T=1e10*YR; D=8280.0
B={"B1":(100.,3e-26),"B2":(1000.,3e-26),"B3":(100.,3e-28)}
def J(r,rho,m,sv,rmax=20.):
    rs_=m/(sv*T)/RU; lr,lp=np.log(r),np.log(rho)
    x=np.linspace(lr[0],np.log(rmax),200001); rp=np.exp(np.interp(x,lr,lp))
    s=rp*rs_/(rp+rs_); f=s**2*np.exp(3*x)
    return 4*np.pi/(D*CM)**2*np.sum(0.5*(f[1:]+f[:-1])*np.diff(x))*RU**2*CM**3
a=np.loadtxt('../../data/stars/perfiles_sens_nfw.txt',skiprows=1); st=np.loadtxt('../../data/stars/perfil_nscsteep_nfw.txt',skiprows=1)
r=a[:,0]; cols=dict(none=a[:,1],nsc=a[:,2],nscgrow=a[:,3],x001=a[:,4],x05=a[:,5],x2=a[:,6],steep=st[:,1])
Mbh=4.3e6
def mstar(scale=1.0,g=0.51,rr=2.4):
    # misma normalización que dm_spikes.stellar.chatzopoulos2015_nsc
    pc=8270.0*np.pi/(180*3600); a1,a2,g2,q=99*pc,2376*pc,0.07,105.45; rn=100*pc; mn=8.94e6
    m1=mn/((rn/(rn+a1))**(3-0.51)+q*(rn/(rn+a2))**(3-g2)); m2=q*m1
    if g!=0.51: m1=(mn-m2*(rn/(rn+a2))**(3-g2))/(rn/(rn+a1))**(3-g)
    return scale*(m1*(rr/(rr+a1))**(3-g)+m2*(rr/(rr+a2))**(3-g2))
cases=[("x001",0.01,0.51),("x05",0.5,0.51),("nsc",1.0,0.51),("x2",2.0,0.51),("steep",1.0,1.23)]
Jn={k:J(r,cols['none'],*v) for k,v in B.items()}
print("J none:",{k:f"{v:.3e}" for k,v in Jn.items()})
rows=[]
for name,sc,g in cases:
    ms=mstar(sc,g); rho=cols[name]
    d01=np.exp(np.interp(np.log(0.1),np.log(r),np.log(cols['none']/rho)))
    d001=np.exp(np.interp(np.log(1e-3),np.log(r),np.log(cols['none']/rho)))
    jr={k:Jn[k]/J(r,rho,*v) for k,v in B.items()}
    rows.append((name,ms/Mbh,d01,d001,jr['B1'],jr['B2'],jr['B3']))
    print(f"{name:6s} M*(<2.4pc)/M={ms/Mbh:.3g}  rho drop 0.1pc {d01:.1f}  1e-3pc {d001:.1f}  J drop B1/B2/B3 {jr['B1']:.0f}/{jr['B2']:.0f}/{jr['B3']:.0f}")
np.savetxt('curva_supresion.txt',np.array([r_[1:] for r_ in rows]),header="Mstar(<2.4pc)/Mbh  rho_drop_0.1pc rho_drop_1e-3pc Jdrop_B1 Jdrop_B2 Jdrop_B3 ; filas: x0.01,x0.5,x1,x2,steep",fmt="%.4g")
# ajuste de ley de potencias (sin steep)
X=np.array([x[1] for x in rows[:4]]); Y=np.array([x[2] for x in rows[:4]]); YJ=np.array([x[4] for x in rows[:4]])
print("pendiente log rho_drop vs log M* (0.5-2):",np.polyfit(np.log(X[1:]),np.log(Y[1:]),1)[0], " J:",np.polyfit(np.log(X[1:]),np.log(YJ[1:]),1)[0])
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(5.2,3.9))
series=[(2,'o','#1f77b4',r'$\rho$ at 0.1 pc'),(3,'s','#2ca02c',r'$\rho$ at $10^{-3}$ pc'),(4,'^','#d62728',r'$J_{\rm sp}$ (B1)')]
for k,mk,c,lab in series:
    ax.loglog(X,[x[k] for x in rows[:4]],marker=mk,color=c,ls=':',lw=1,label=lab)
ax.axhline(1,color='gray',lw=0.8,ls=':')
ax.text(0.012,1.15,r'stars growing with the black hole: $\simeq1$',fontsize=8,color='gray')
ax.set_xlim(7e-3,3); ax.set_ylim(0.7,1.5e3)
ax.set_xlabel(r'$M_\star(<2.4\,{\rm pc})/M_\bullet$'); ax.set_ylabel('suppression (no stars / stars before)')
ax.legend(fontsize=8,frameon=False,loc='upper left'); fig.tight_layout(); fig.savefig('suppression_vs_mstar.png',dpi=200)

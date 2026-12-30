import numpy as np, math, matplotlib, glob, sys
matplotlib.use('Agg'); import matplotlib.pyplot as plt
G=4.30091e-3; C=299792.458; M=2.6e6; RS=2*G*M/C**2
gs=['0p05','0p2','0p4','0p6','0p8','1','1p2','1p4']
cmap=plt.get_cmap('viridis')
fig,(a1,a2)=plt.subplots(2,1,figsize=(6.4,6.2),sharex=True,gridspec_kw={'height_ratios':[2,1.2]})
out=[]
for k,g in enumerate(gs):
    gam=float(g.replace('p','.'))
    sc=np.load(f'results/SC_PL/convergidos/power_law_gamma_{g}.npz',allow_pickle=True)
    ke=np.load(f'results/power_law_kepler/power_law_gamma_{g}.npz',allow_pickle=True)
    rk,pk=ke['radii'],ke['rho_prime']; rs_,ps=sc['radii'],sc['rho_prime']
    ok=(pk>0); rk,pk=rk[ok],pk[ok]
    s=(rs_>=rk.min())&(rs_<=rk.max())&(ps>0)
    pki=np.exp(np.interp(np.log(rs_[s]),np.log(rk),np.log(pk)))
    c=cmap(k/(len(gs)-1))
    m=(rs_<1e5)&(ps>0)
    a1.loglog(rs_[m]/RS,ps[m],color=c,lw=1.4,label=f'$\\gamma={gam:g}$')
    a1.loglog(rk/RS,pk,color=c,lw=1.0,ls='--')
    x=rs_[s]; rat=ps[s]/pki-1
    a2.semilogx(x/RS,100*rat,color=c,lw=1.3)
    Rsp=rk.max()
    def at(f): i=np.argmin(abs(np.log(x/(f*Rsp)))); return rat[i]
    out.append((gam,Rsp,at(1e-4),at(1e-2),at(0.1),at(0.5)))
a1.set_ylabel(r'$\rho^\prime\ [M_\odot\,{\rm pc}^{-3}]$'); a1.legend(fontsize=7,ncol=2,frameon=False)
a1.text(0.98,0.95,'solid: self-consistent\ndashed: Keplerian',transform=a1.transAxes,ha='right',va='top',fontsize=8)
a2.set_ylabel(r'$\rho^\prime_{\rm SC}/\rho^\prime_{\rm K}-1$ [%]'); a2.set_xlabel(r'$r/R_S$')
a2.set_xlim(5,3e8); a2.set_ylim(-1,30); a2.axhline(0,color='0.5',lw=0.7)
for a in (a1,a2): a.grid(alpha=0.25)
fig.tight_layout(); fig.savefig(sys.argv[1],dpi=200)
for o in out: print('gamma %.2f Rsp %.2f pc  SC/K-1 at 1e-4Rsp %.2e, 1e-2Rsp %.2e, 0.1Rsp %.3f, 0.5Rsp %.3f'%o)

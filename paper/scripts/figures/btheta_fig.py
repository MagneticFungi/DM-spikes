import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
exec(open('b.py').read().split("K_pl=rhoD")[0])
K_pl=rhoD*D; rhos=4*rhoD
pl=lambda r:K_pl/r; nfw=lambda r:rhos/((r/D)*(1+r/D)**2)
th=np.logspace(-4,0,40)
fig,ax=plt.subplots(figsize=(7,4.5))
for name,rho,K,a,Jsp,c in [('GS, ley de potencia',pl,K_pl,0.1219,8.326e25,'#1b6ca8'),('NFW (J_sp escalado, inicial)',nfw,rhos*D,0.1234,8.326e25*4**(3/7)*1.022,'#0b7a5c')]:
    R=a*np.sqrt(M/K)
    Be=[Jsp/Jhalo(t,rho,R) for t in th]
    Bc=[Jsp/(2*np.pi**2*K**2*np.radians(t)/D*conv) for t in th]
    ax.loglog(th,Be,color=c,lw=2,label=name+r': halo inicial con $r>R_{\rm sp}$')
    ax.loglog(th,Bc,color=c,lw=1.2,ls='--',label=name+r': cúspide $r^{-1}$ completa')
    ax.axvline(np.degrees(R/D),color=c,lw=0.7,ls=':')
ax.set_xlabel(r'$\theta$ [grados]'); ax.set_ylabel(r'$B(\theta)=J_{\rm sp}/J_{\rm halo}(\theta)$')
ax.set_title(r'Referencia: $M_\bullet=2.6\times10^6M_\odot$, $D=8.5$ kpc, $m=1$ TeV, $\langle\sigma v\rangle=3\times10^{-26}$',fontsize=9)
ax.grid(which='major',alpha=.3); ax.legend(fontsize=7.5); fig.tight_layout()
fig.savefig('B_referencia.png',dpi=160)

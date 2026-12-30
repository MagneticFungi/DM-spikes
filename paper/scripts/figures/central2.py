import sys, math, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from dm_spikes import g_gamma
G=4.30091e-3; C=299792.458
runs=[('Self-consistent NFW','results/NFW_selfconsistent_1200/nfw_380mpc.npz',71.34,2.6e6,'#1b7f4b','-',2.0),
 ('Self-consistent Hernquist','results/Hernquist_test_1200/hernquist_380mpc_20261007_223006_final.npz',60.28,2.6e6,'#b5338a','--',1.8),
 ('Keplerian NFW (no self-gravity)','results/nfw.npz',0.00356713*20000,4e6,'#3a6fd8','-.',1.6),
 ('Keplerian power law $\\gamma=1$','results/power_law_gamma_1.npz',0.0041333*8500,4e6,'#e07b00',':',1.8)]
fig,ax=plt.subplots(figsize=(6.4,4.0))
for lab,p,K,M,c,ls,lw in runs:
    d=np.load(p); r=d['radii']; rho=d['rho_prime']; RS=2*G*M/C**2
    Rsp=0.1219*math.sqrt(M/K); rhoR=K/Rsp
    s=(r>1e2*RS)&(r<0.6*Rsp)&(rho>0)
    g=np.array([g_gamma(4*RS/x,1.0) for x in r[s]])
    ax.semilogx(r[s]/Rsp, rho[s]/(rhoR*g*(Rsp/r[s])**(7/3)), color=c, ls=ls, lw=lw, label=lab)
ax.axvspan(3e-5,4e-4,color='0.85',alpha=0.6,lw=0); ax.text(1.1e-4,0.985,'$r_{\\rm cut}$',fontsize=8,ha='center')
ax.axhline(1,color='0.5',lw=0.8)
ax.set_xlabel('$r/R_{\\rm sp}$'); ax.set_ylabel(r'$\rho^\prime/\rho^\prime_{\rm GS}$ (same $K=\rho_0r_0$)')
ax.set_xlim(1e-6,0.6); ax.set_ylim(0.98,1.32); ax.legend(fontsize=7.5,frameon=False,loc='upper left'); ax.grid(alpha=0.25)
fig.tight_layout(); fig.savefig(sys.argv[1],dpi=200)

import sys, math, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from dm_spikes import g_gamma
G=4.30091e-3; C=299792.458; M=2.6e6; rhoD=0.0062*(2/3); D=8500.
Kn=4*rhoD*D; Kh=16*math.pi*D**3*rhoD/(2*math.pi*D**2); Kp=rhoD*D
runs=[('Self-consistent NFW','NFW_380Mpc_1200_rhoD_results/nfw_rhod_380mpc_20261221_201543_final.npz',Kn,'#1b7f4b','-',2.0),
 ('Self-consistent Hernquist','H_380Mpc_1200_results/hernquist_rhod_380mpc_20261221_190358_final.npz',Kh,'#b5338a','--',1.8),
 ('Keplerian NFW','20261221_211034_kepler_nfw_hernquist_rhod/perfiles/nfw_rhod_380mpc.npz',Kn,'#3a6fd8','-.',1.5),
 ('Keplerian Hernquist','20261221_211034_kepler_nfw_hernquist_rhod/perfiles/hernquist_rhod_380mpc.npz',Kh,'#8e44ad',(0,(5,2,1,2)),1.3),
 ('Keplerian power law $\\gamma=1$','results/power_law_kepler/power_law_gamma_1.npz',Kp,'#e07b00',':',1.8)]
fig,ax=plt.subplots(figsize=(6.4,4.0)); RS=2*G*M/C**2; out={}
for lab,p,K,c,ls,lw in runs:
    d=np.load(p,allow_pickle=True); r=d['radii']; rho=d['rho_prime']
    Rsp=0.1219*math.sqrt(M/K); rhoR=K/Rsp
    s=(r>1e2*RS)&(r<0.6*Rsp)&(rho>0)
    g=np.array([g_gamma(4*RS/x,1.0) for x in r[s]])
    y=rho[s]/(rhoR*g*(Rsp/r[s])**(7/3)); x=r[s]/Rsp; out[lab]=(x,y)
    ax.semilogx(x,y, color=c, ls=ls, lw=lw, label=lab)
    print(lab,'K=%.1f Rsp=%.2f pc'%(K,Rsp),' '.join('%g:%.4f'%(q,np.interp(np.log(q),np.log(x),y)) for q in [1e-5,1e-4,3e-4,1e-3,1e-2,0.1,0.3,0.5]))
ax.axvspan(8e-5,6.5e-4,color='0.85',alpha=0.6,lw=0); ax.text(2.3e-4,0.985,'$r_{\\rm cut}$',fontsize=8,ha='center')
ax.axhline(1,color='0.5',lw=0.8)
ax.set_xlabel('$r/R_{\\rm sp}$'); ax.set_ylabel(r'$\rho^\prime/\rho^\prime_{\rm GS}$ (same $K=\rho_0r_0$)')
ax.set_xlim(1e-6,0.6); ax.set_ylim(0.98,1.32); ax.legend(fontsize=7.5,frameon=False,loc='upper left'); ax.grid(alpha=0.25)
fig.tight_layout(); fig.savefig(sys.argv[1],dpi=200)
xs=np.logspace(-5,np.log10(0.5),200)
a=np.interp(np.log(xs),np.log(out['Self-consistent NFW'][0]),out['Self-consistent NFW'][1]); b=np.interp(np.log(xs),np.log(out['Self-consistent Hernquist'][0]),out['Self-consistent Hernquist'][1])
print('max |NFW/H-1| to 0.3', np.max(np.abs(a/b-1)[xs<0.3]), 'to 0.5',np.max(np.abs(a/b-1)))
k=np.interp(np.log(xs),np.log(out['Keplerian NFW'][0]),out['Keplerian NFW'][1])
for q in [3e-5,4e-4,1e-2,0.1,0.3]: print('SC/K NFW',q,np.interp(np.log(q),np.log(xs),a/k))

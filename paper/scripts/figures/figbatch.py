import numpy as np, matplotlib, glob, re, sys
matplotlib.use('Agg'); import matplotlib.pyplot as plt
G=4.30091e-3; C=299792.458; M=2.6e6; RS=2*G*M/C**2
fs=glob.glob('results/SC_PL/convergidos/power_law_gamma_*.npz')
def gam(f): return float(re.search(r'gamma_(.*)\.npz',f).group(1).replace('p','.'))
fs=sorted(fs,key=gam); sel=[f for f in fs if abs(gam(f)*20-round(gam(f)*20))<1e-6 or gam(f) in (0.01,1.99)]
print(len(fs),[gam(f) for f in sel])
cmap=plt.get_cmap('plasma'); gmax=max(gam(f) for f in sel)
fig,ax=plt.subplots(figsize=(6.4,4.4))
for f in sel:
    d=np.load(f,allow_pickle=True); r=d['radii']; p=d['rho_prime']; m=(p>0)&(r<1e5)
    ax.loglog(r[m],p[m],color=cmap(0.9*gam(f)/gmax),lw=1.1)
sm=plt.cm.ScalarMappable(cmap=matplotlib.colors.ListedColormap(cmap(np.linspace(0,0.9,256))),norm=plt.Normalize(min(gam(f) for f in sel),gmax))
cb=fig.colorbar(sm,ax=ax); cb.set_label(r'initial slope $\gamma$')
ax.set_xlabel(r'$r$ [pc]'); ax.set_ylabel(r'$\rho^\prime\ [M_\odot\,{\rm pc}^{-3}]$'); ax.set_xlim(4*RS,1e5); ax.grid(alpha=0.25)
sec=ax.secondary_xaxis('top',functions=(lambda x:x/RS,lambda x:x*RS)); sec.set_xlabel(r'$r/R_S$')
fig.tight_layout(); fig.savefig(sys.argv[1],dpi=200)

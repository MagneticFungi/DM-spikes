import sys, json, glob, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0,'/tmp/w/scripts'); from sigma import make_rho, project
ramp=['#9dc8f7','#6aabf1','#338ced','#2370cd','#0f4a96']
masses=[0.001,0.003,0.01,0.03,0.1]
def load(fig): return sorted([np.array(x) for x in json.load(open(f'/tmp/w/papers/{fig}.json')) if len(x)>100],key=lambda c:c[0,1])
sets=[('Hernquist (γ = 1), QHS95 Fig. 4a','fig4a','m',masses),('Isochrone (analytic core), QHS95 Fig. 2a','fig2a','iso',masses)]
fig,ax=plt.subplots(2,2,figsize=(10,7),sharex=True,gridspec_kw=dict(height_ratios=[3,1.3],hspace=0.06,wspace=0.25))
lR=np.linspace(-4,0.5,19); rows=[]
for j,(title,fn,pre,ms) in enumerate(sets):
    curves=load(fn); a=ax[0,j]; b=ax[1,j]
    init=json.load(open(f'/tmp/w/papers/{fn}_init.json')); init=np.array(max(init,key=len))
    a.plot(init[:,0],init[:,1],color='#9c9c9c',lw=1.2,ls=':',label='initial (QHS95)')
    for k,m in enumerate(ms):
        c=curves[k]; a.plot(c[:,0],c[:,1],color=ramp[k],lw=2)
        fs=sorted(glob.glob(f'/tmp/w/runs/{pre}{m:g}_it*.npz'))
        if not fs: continue
        d=np.load(fs[-1]); g=make_rho(d['r'],d['rho'])
        ours=np.array([np.log10(project(g,10**x)) for x in lR]); pub=np.interp(lR,c[:,0],c[:,1])
        a.plot(lR,ours,'o',mfc='none',mec=ramp[k],mew=1.5,ms=7)
        b.plot(lR,ours-pub,'o-',color=ramp[k],lw=1.5,ms=4)
        d1=np.load(fs[0]); g1=make_rho(d1['r'],d1['rho'])
        o1=np.array([np.log10(project(g1,10**x)) for x in lR]); b.plot(lR,o1-pub,'--',color=ramp[k],lw=1.2)
        a.text(-4.12,c[0,1],f'{m:g}',ha='right',va='center',fontsize=9,color='#333')
        rows.append((pre,m,len(fs),float(np.max(np.abs(ours-pub)))))
    a.set_title(title,fontsize=11); a.set_ylim(-1.6,4.4 if j==0 else 2.8); a.set_xlim(-4.7,0.6)
    a.grid(alpha=0.25,lw=0.5); b.grid(alpha=0.25,lw=0.5)
    b.axhline(0,color='#555',lw=0.8); b.set_ylim(-0.16,0.06)
    b.set_xlabel('log$_{10}$ R  (G = M = 1, E = −1/4)')
    a.set_ylabel('log$_{10}$ Σ'); b.set_ylabel('Δ log Σ (ours − QHS)')
ax[0,0].plot([],[],color='#555',lw=2,label='QHS95, extracted from vector PDF')
ax[0,0].plot([],[],'o',mfc='none',mec='#555',label='dm_spikes (40 radii, no capture)')
ax[1,0].plot([],[],'o-',color='#555',ms=4,label='converged');ax[1,0].plot([],[],'--',color='#555',label='iteration 1 (no halo back-reaction)');ax[1,0].legend(loc='lower left',fontsize=8,frameon=False)
ax[0,0].legend(loc='lower left',fontsize=8.5,frameon=False)
ax[0,0].text(-4.12,4.25,'M•/M',ha='right',fontsize=9,color='#333')
plt.savefig(sys.argv[1],dpi=150,bbox_inches='tight')
for r in rows: print(r)

"""Supresion de J_sp(B1) vs M*(<2.4 pc)/M_bh, un panel por pendiente interna del NSC.
J_B1(<2 pc) de las corridas del servidor (30 dic 2026; gamma1=0.51 de curva_supresion.txt / tab:Jstars)."""
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
Mbh=4.3e6
def mstar(scale=1.0,g=0.51,rr=2.4):
    pc=8270.0*np.pi/(180*3600); a1,a2,g2,q=99*pc,2376*pc,0.07,105.45; rn=100*pc; mn=8.94e6
    m1=mn/((rn/(rn+a1))**(3-0.51)+q*(rn/(rn+a2))**(3-g2)); m2=q*m1
    if g!=0.51: m1=(mn-m2*(rn/(rn+a2))**(3-g2))/(rn/(rn+a1))**(3-g)
    return scale*(m1*(rr/(rr+a1))**(3-g)+m2*(rr/(rr+a2))**(3-g2))
Jnone={'NFW':4.865e25,'Hernquist':6.565e25}
J={('NFW',0.51):{0.01:8.164e24,0.5:2.380e23,1:1.377e23,2:8.070e22},
   ('NFW',1.23):{0.01:7.6532e24,0.5:8.9722e22,1:4.459e22,2:2.2427e22},
   ('Hernquist',1.23):{0.01:1.7863e25,0.5:2.2760e23,1:1.126e23,2:5.6499e22},
   ('Hernquist',0.51):{1:3.300e23}}
rows=[]
for (h,g),d in J.items():
    for s,j in d.items(): rows.append((h,g,s,mstar(s,g)/Mbh,Jnone[h]/j))
with open('curva_dos_gamma.txt','w') as f:
    f.write('halo gamma1 mass_scale Mstar(<2.4pc)/Mbh Jdrop_B1\n')
    for r in rows: f.write(f'{r[0]} {r[1]} {r[2]} {r[3]:.4g} {r[4]:.4g}\n'); print(*r)
for (h,g) in [('NFW',0.51),('NFW',1.23),('Hernquist',1.23)]:
    X=[r[3] for r in rows if r[0]==h and r[1]==g and r[2]>=0.5]; Y=[r[4] for r in rows if r[0]==h and r[1]==g and r[2]>=0.5]
    print(h,g,'slope 0.5-2:',np.polyfit(np.log(X),np.log(Y),1)[0])
fig,axs=plt.subplots(1,2,figsize=(7.2,3.4),sharey=True)
sty={'NFW':('o','#1f77b4'),'Hernquist':('s','#d62728')}
for ax,g in zip(axs,[0.51,1.23]):
    for h in ['NFW','Hernquist']:
        pts=sorted((r[3],r[4]) for r in rows if r[0]==h and r[1]==g)
        if not pts: continue
        mk,c=sty[h]; ax.loglog(*zip(*pts),marker=mk,color=c,ls=':' if len(pts)>1 else 'none',lw=1,label=f'{h} halo')
    ax.axhline(1,color='gray',lw=0.8,ls=':')
    ax.set_title(rf'inner stellar slope $\gamma_1={g}$',fontsize=10)
    ax.set_xlabel(r'$M_\star(<2.4\,{\rm pc})/M_\bullet$'); ax.set_xlim(7e-3,4); ax.set_ylim(0.7,4e3)
    ax.legend(fontsize=8,frameon=False,loc='upper left')
axs[0].set_ylabel(r'$J_{\rm sp}$ suppression (B1)')
axs[0].text(0.01,1.15,'stars growing with the black hole: $\\simeq1$',fontsize=7,color='gray')
fig.tight_layout(); fig.savefig('suppression_vs_mstar_2g.png',dpi=200)

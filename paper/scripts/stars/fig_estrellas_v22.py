import sys, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, '/tmp/w/stellar/mod')
from dm_spikes.stellar import chatzopoulos2015_nsc
D = '../../data/stars/'
r, n1, nf, s1, sf = np.loadtxt(D+'perfiles_nfw_sgra.txt', skiprows=1).T
_, none, nsc, grow, x001, x05, x2 = np.loadtxt(D+'perfiles_sens_nfw.txt', skiprows=1).T
steep = np.loadtxt(D+'perfil_nscsteep_nfw.txt', skiprows=1)[:,1]
rhoD = 0.0062*(2/3); rs_, rhos = 8500., 4*rhoD
nfw = rhos/((r/rs_)*(1+r/rs_)**2)
st = chatzopoulos2015_nsc(); rstar = np.array([st.density(x) for x in r])
Rsp, rM = 21.3, 2.41
fig, (a, b, c) = plt.subplots(3, 1, figsize=(6.4, 8.6), sharex=True, gridspec_kw={'height_ratios': [2, 1.3, 1.0]})
a.loglog(r, nf, color='#1f4e9c', lw=2, label='DM, no stars')
a.loglog(r, sf, color='#c2571a', lw=2, label='DM, stars present before the black hole')
a.loglog(r, grow, color='#2a8c55', lw=1.8, ls='--', label='DM, stars grow with the black hole')
a.loglog(r, nfw, color='0.4', ls=':', lw=1.5, label='initial NFW')
a.loglog(r, rstar, color='0.55', ls='-.', lw=1.1, label='stars (NSC model)')
for ax in (a, b, c):
    ax.axvline(Rsp, color='0.75', lw=0.8); ax.axvline(rM, color='0.75', lw=0.8, ls='--')
a.text(Rsp*1.1, 1e13, r'$R_{\rm sp}$', color='0.4'); a.text(rM*0.45, 1e13, r'$M_\star\!=\!M_\bullet$', color='0.4', ha='right')
a.set_ylabel(r"$\rho'\ [M_\odot\,{\rm pc}^{-3}]$"); a.set_ylim(1e-3, 1e16); a.legend(fontsize=7.5, frameon=False, loc='lower left')
b.semilogx(r, sf/nf, color='#c2571a', lw=2, label=r'stars before, $M_\star\times1$')
for y, ls, lab in [(x001, (0,(1,1)), r'$\times0.01$'), (x05, (0,(4,1.5)), r'$\times0.5$'), (x2, (0,(6,1,1,1)), r'$\times2$')]:
    b.semilogx(r, y/none, color='#c2571a', lw=1.1, ls=ls, label=lab)
b.semilogx(r, steep/none, color='#7b3294', lw=1.5, label=r'inner stellar slope 1.23')
b.semilogx(r, grow/none, color='#2a8c55', lw=1.8, ls='--', label='stars grow with the black hole')
b.set_yscale('log'); b.set_ylim(1.5e-3, 300); b.axhline(1, color='0.8', lw=0.8)
b.set_ylabel('with / without stars'); b.legend(fontsize=7, frameon=False, loc='upper left', ncol=3)
c.semilogx(r, nf/n1, color='#1f4e9c', lw=1.6, label='no stars')
c.semilogx(r, sf/s1, color='#c2571a', lw=1.6, label='stars before the black hole')
c.axhline(1, color='0.8', lw=0.8); c.set_ylim(0.98, 1.25)
c.set_ylabel('converged / first iterate'); c.legend(fontsize=7.5, frameon=False, loc='upper left')
c.set_xlabel('r [pc]'); c.set_xlim(1e-5, 1e4)
fig.tight_layout(); fig.savefig('stars_sgra_v22.png', dpi=200)

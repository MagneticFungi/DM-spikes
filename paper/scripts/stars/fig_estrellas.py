import sys, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, '/tmp/w/stellar/mod')
from dm_spikes.stellar import chatzopoulos2015_nsc
d = np.loadtxt('../../data/stars/perfiles_nfw_sgra.txt', skiprows=1)
r, n1, nf, s1, sf = d.T
rhoD = 0.0062*(2/3); rs_, rhos = 8500., 4*rhoD
nfw = rhos/((r/rs_)*(1+r/rs_)**2)
st = chatzopoulos2015_nsc(); rstar = np.array([st.density(x) for x in r])
Rsp = 21.3
fig, (a, b) = plt.subplots(2, 1, figsize=(6.4, 6.6), sharex=True, gridspec_kw={'height_ratios': [2, 1.3]})
a.loglog(r, nf, color='#1f4e9c', lw=2, label='DM, no stars')
a.loglog(r, sf, color='#c2571a', lw=2, label='DM, fixed NSC potential')
a.loglog(r, nfw, color='0.4', ls=':', lw=1.5, label='initial NFW')
a.loglog(r, rstar, color='0.55', ls='--', lw=1.2, label='stars (NSC model)')
a.axvline(Rsp, color='0.7', lw=0.8); a.text(Rsp*1.1, 1e12, r'$R_{\rm sp}$', color='0.4')
a.set_ylabel(r"$\rho'\ [M_\odot\,{\rm pc}^{-3}]$"); a.set_ylim(1e-3, 1e16); a.legend(fontsize=8, frameon=False)
b.semilogx(r, sf/nf, color='#c2571a', lw=2, label='with / without stars')
b.semilogx(r, nf/n1, color='#1f4e9c', lw=1.6, ls='-.', label='converged / first iterate, no stars')
b.semilogx(r, sf/s1, color='#c2571a', lw=1.6, ls='-.', label='converged / first iterate, stars')
b.set_yscale('log'); b.set_ylim(5e-3, 2); b.axhline(1, color='0.8', lw=0.8); b.axvline(Rsp, color='0.7', lw=0.8)
b.set_xlabel('r [pc]'); b.set_ylabel('ratio'); b.legend(fontsize=7.5, frameon=False, loc='lower right')
b.set_xlim(1e-5, 1e4)
fig.tight_layout(); fig.savefig('stars_sgra.png', dpi=200)

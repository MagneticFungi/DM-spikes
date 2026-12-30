"""Eddington DF in halo+stars reproduces the DM density (initial state check)."""
import sys, math, numpy as np
from scipy.integrate import quad
from dm_spikes.profile_jobs import _direct_initial_state, _density_from_spec
D=8500.0; rhoD=0.004133
for mode in ['none','full']:
    cfg={"M_bh":4.3e6,"G":0.00430091,"boundary":"finite_escape",
         "density":{"factory":"dm_spikes.density_models:nfw","parameters":{"rho_s":4*rhoD,"r_s":D}}}
    if mode!='none': cfg["stellar"]={"factory":"dm_spikes.stellar:chatzopoulos2015_nsc","parameters":{}}
    dens=_density_from_spec(cfg["density"])
    phi,df,central=_direct_initial_state(cfg,dens)
    out=[]
    for r in [1e-4,1e-2,0.3,3.0,30.,300.,3e3,3e4]:
        psi=-phi(r)
        # substitute E = -psi + (psi)*u^2 ... integrate over binding eps in (0, psi)
        f=lambda s: df(-psi*(1-s*s))*math.sqrt(2*psi)*s*(psi*2*s)  # eps=psi(1-s^2); sqrt(2(psi-eps))=sqrt(2psi)s; deps=2psi s ds
        val,err=quad(f,0,1,epsabs=0,epsrel=1e-9,limit=400)
        rho=4*math.pi*val
        out.append((r,rho/dens(r)-1))
    print(mode,' '.join('r=%g:%.1e'%x for x in out))

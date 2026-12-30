import sys, time, numpy as np
from dm_spikes import solve_self_consistent
from dm_spikes.density_models import hernquist
mbh=float(sys.argv[1]); N=int(sys.argv[2]); out=sys.argv[3]
rmin=float(sys.argv[4]) if len(sys.argv)>4 else 1e-5
rho_i=hernquist(total_mass=1.0, scale_radius=1.0/3.0)
radii=np.geomspace(rmin,1e3,N)
t=time.time()
def cb(res): 
    print('iter', len(res.history), res.history[-1] if len(res.history) else None, time.time()-t, flush=True)
res=solve_self_consistent(rho_i, radii, M_bh=mbh, G=1.0, clight=1e12, boundary="finite_escape",
    iteration_callback=cb, return_on_max_iterations=True, max_iterations=30,
    progress_callback=lambda m: print("P",time.time()-t,m,flush=True))
np.savez(out, r=radii, rho=res.density, rho_i=rho_i(radii), hist=np.array(res.history), conv=res.converged)
print('done', res.converged, res.history, time.time()-t)

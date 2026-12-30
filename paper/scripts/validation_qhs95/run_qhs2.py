import sys, time, json, numpy as np
from dm_spikes.profile_jobs import run_profile
if len(sys.argv)>7 and sys.argv[7]=="isochrone":
    import qmodels; qmodels.patch_profile_jobs()
mbh=float(sys.argv[1]); N=int(sys.argv[2]); out=sys.argv[3]
rmin=float(sys.argv[4]); rmax=float(sys.argv[5]); W=int(sys.argv[6]); model=sys.argv[7] if len(sys.argv)>7 else "hernquist"
cfg={"id":f"qhs_{mbh:g}","engine":"numerical","M_bh":mbh,"G":1.0,"clight":1e12,
 "radii":np.geomspace(rmin,rmax,N).tolist(),
 "density":({"factory":"dm_spikes.density_models:hernquist","parameters":{"total_mass":1.0,"scale_radius":1/3}} if model=="hernquist" else {"factory":"qmodels:isochrone","parameters":{"total_mass":1.0,"b":(3*3.141592653589793-8)/6}}),
 "boundary":"finite_escape","eddington":{"central_potential":(-3.0 if model=="hernquist" else -1/(2*(3*3.141592653589793-8)/6))},
 "tabulation":{"initial_df_rtol":1e-6,"initial_action":True,"final_potential":True,"potential_rtol":1e-7},
 "solver":{"rtol":1e-4,"epsrel":1e-5,"max_iterations":25}}
t=time.time()
def on_it(state):
    rec=state.history[-1]
    np.savez(out.replace('.npz',f'_it{rec["iteration"]:02d}.npz'), r=np.asarray(state.radii), rho=np.asarray(state.density))
    print('ITER',rec['iteration'],rec['max_relative_density_change'],round(time.time()-t),flush=True)
if __name__=="__main__":
    res=run_profile(cfg,max_workers=W,block_size=1,inner_threads=1,on_iteration=on_it,return_on_max_iterations=True,on_progress=lambda m:None,diagnostics=False,progress_interval=60)
    print('DONE',type(res),round(time.time()-t),flush=True)

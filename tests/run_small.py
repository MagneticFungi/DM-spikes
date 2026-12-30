"""Small-grid solver checks with/without the fixed stellar potential.
usage: run_small.py SRC TAG M_BH STARS(none|full|tiny) NRAD ITERS"""
import sys, json, time, math
import numpy as np
from dm_spikes.profile_jobs import run_profile
from dm_spikes.final_profile import schwarzschild_radius
from dm_spikes.constants import G, C_LIGHT
def main():
    tag, mbh, stars, nrad, iters = sys.argv[2], float(sys.argv[3]), sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
    D = 8500.0; rhoD = 0.004133
    rs_scale = schwarzschild_radius(4.3e6, G=G, clight=C_LIGHT)
    inner = 4.001 * schwarzschild_radius(max(mbh, 4.3e6), G=G, clight=C_LIGHT)
    radii = np.geomspace(inner, 3.8e8, nrad).tolist()
    cfg = {"id": tag, "engine": "numerical", "M_bh": mbh, "G": G, "clight": C_LIGHT, "radii": radii,
           "density": {"factory": "dm_spikes.density_models:nfw", "parameters": {"rho_s": 4 * rhoD, "r_s": D}},
           "boundary": "finite_escape",
           "tabulation": {"initial_df_rtol": 1e-6, "initial_df_max_points": 8193, "initial_action": True, "final_potential": True, "potential_rtol": 1e-7},
           "solver": {"rtol": 1e-4, "epsrel": 1e-5, "max_iterations": iters}}
    if stars != "none":
        cfg["stellar"] = {"factory": "dm_spikes.stellar:chatzopoulos2015_nsc",
                          "parameters": {"mass_scale": 1.0 if stars == "full" else 1e-12}}
    dens = []
    def on_iter(state):
        dens.append(np.asarray(state.density).copy())
        print(f"[{tag}] iter {len(dens)} change={state.history[-1]['max_relative_density_change']:.3g}", flush=True)
    t = time.time()
    res = run_profile(cfg, max_workers=4, on_iteration=on_iter, return_on_max_iterations=True)
    np.savez(f"/tmp/w/stellar/tests/out_{tag}.npz", radii=np.array(res["self_consistent"]["radial_grid"]),
             dens=np.array(dens))
    print(f"[{tag}] done in {time.time()-t:.0f}s")

if __name__ == "__main__":
    main()

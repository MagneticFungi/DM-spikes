"""Tres corridas para el paper (ejecutar desde la raíz del repo DM-spikes).

  python corridas_paper.py hernquist 1e-3  --workers 32
  python corridas_paper.py hernquist 1e-2  --workers 32
  python corridas_paper.py nfw       1e-3  --workers 32

Halo fijo (el acordado): Hernquist a = D, M_halo = 16 pi D^3 rho_D = 1.276e11 Msun;
NFW r_s = D, rho_s = 4 rho_D, de modo que m_bh = M_bh / (4 pi rho_s r_s^3) = ratio.
Solo cambia M_bh; 1200 radios; rtol = 1e-4; se guarda cada iteración.
"""
import sys, importlib.util, math
from pathlib import Path

def load(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

def main():
    model, ratio = sys.argv[1], float(sys.argv[2]); rest = sys.argv[3:]
    if model == "hernquist":
        H = load("H_380Mpc_1200.py"); H.M_BH = ratio * H.M_HALO
    elif model == "nfw":
        H = load("NFW_380Mpc_1200_rhoD.py")
        rho_s = H.NFW_RHO_S; r_s = H.NFW_R_S
        H.M_BH = ratio * 4.0 * math.pi * rho_s * r_s**3
    else:
        raise SystemExit("model must be hernquist or nfw")
    print(f"{model}: M_bh = {H.M_BH:.6g} Msun (ratio {ratio:g})", flush=True)
    out = Path("results/paper") / f"{model}_ratio_{ratio:g}"
    H.main(["--radii-count", "1200", "--output-dir", str(out)] + rest)

if __name__ == "__main__":   # necesario: los workers se lanzan con spawn
    main()
